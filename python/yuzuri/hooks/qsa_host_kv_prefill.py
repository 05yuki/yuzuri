"""Pack QSA prefill K/V once into contiguous GPU scratch when an extend reads host-mapped KV rows.

Upstream SGLang #56491 switched cached-prefix QSA extend from `pack_qsa_prefill_kv` +
`sparse_gqa_fwd_interface_triton_ck` to in-place `sparse_gqa_paged_prefill_triton`. When all KV pages
reside in GPU memory, reading in place avoids the pack copy. When `kt_kv_vmm` holds part of the sequence's
KV rows in host memory over PCIe, in-place sparse gather re-reads `total_q * topk` K/V vectors across PCIe
(hundreds of gigabytes per chunk on 131K prefills) instead of packing `total_k` rows once (`< 0.3 GiB`).
"""
import torch
import torch.nn.functional as F

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = []


def _make_wrapper(sa_mod, orig):
    if getattr(orig, "_yuzuri_qsa_host_kv", False):
        return orig

    def sparse_gqa_paged_prefill_triton(
        q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
    ):
        from sglang.srt.layers.moe import kt_kv_vmm

        has_host = getattr(kt_kv_vmm, "extend_has_host_rows", None)
        if has_host is not None and has_host():
            total_q = int(q.shape[0])
            num_entries = int(cu_q.shape[0]) - 1
            if total_q > 0 and num_entries > 0 and num_entries == int(slot_table.shape[0]):
                topk = int(indices.shape[-1])
                cu_k = F.pad(kv_lens.cumsum(0), (1, 0)).contiguous()
                total_k = int(cu_k[-1].item())
                if total_k > 0 and total_q * topk > total_k:
                    elem = int(q.element_size())
                    pack_bytes = 2 * total_k * int(k_cache.shape[1]) * int(k_cache.shape[2]) * elem
                    out_bytes = total_q * int(q.shape[1]) * int(q.shape[2]) * elem
                    dev = q.device
                    if dev.type == "cuda" and torch.cuda.is_available():
                        free_bytes = (
                            int(torch.cuda.mem_get_info(dev)[0])
                            + int(torch.cuda.memory_reserved(dev))
                            - int(torch.cuda.memory_allocated(dev))
                        )
                    else:
                        free_bytes = pack_bytes + out_bytes
                    if free_bytes >= pack_bytes + out_bytes:
                        req_indices = torch.arange(num_entries, dtype=torch.int32, device=dev)
                        packed_k, packed_v = sa_mod.pack_qsa_prefill_kv(
                            k=k_cache,
                            v=v_cache,
                            req_to_token=slot_table,
                            req_indices=req_indices,
                            cu_k=cu_k,
                            total_k=total_k,
                            max_k=int(slot_table.shape[1]),
                            output_dtype=q.dtype,
                        )
                        return sa_mod.sparse_gqa_fwd_interface_triton_ck(
                            q,
                            packed_k,
                            packed_v,
                            indices[:total_q],
                            cu_q,
                            cu_k,
                            kv_lens,
                            scale,
                            max_q=max_q,
                        )
        return orig(q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, max_q=max_q)

    sparse_gqa_paged_prefill_triton._yuzuri_qsa_host_kv = True
    return sparse_gqa_paged_prefill_triton


def _install_sparse_attn(m):
    if not hasattr(m, "sparse_gqa_paged_prefill_triton"):
        return
    wrap(
        m,
        "sparse_gqa_paged_prefill_triton",
        ["q", "k_cache", "v_cache", "slot_table", "indices", "cu_q", "kv_lens", "scale", "max_q"],
        lambda orig: _make_wrapper(m, orig),
        adds=("kt_kv_vmm",),
    )


def _install_qsa_backend(m):
    if not hasattr(m, "sparse_gqa_paged_prefill_triton"):
        return
    import importlib

    sa_mod = importlib.import_module("sglang.srt.layers.attention.qsa.sparse_attn")
    wrap(
        m,
        "sparse_gqa_paged_prefill_triton",
        ["q", "k_cache", "v_cache", "slot_table", "indices", "cu_q", "kv_lens", "scale", "max_q"],
        lambda orig: _make_wrapper(sa_mod, orig),
        adds=("kt_kv_vmm",),
    )


after_import("sglang.srt.layers.attention.qsa.sparse_attn", _install_sparse_attn)
after_import("sglang.srt.layers.attention.qwen_sparse_attn_backend", _install_qsa_backend)
