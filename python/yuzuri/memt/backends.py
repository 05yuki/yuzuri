"""Structure-driven, model-agnostic MEMT backend abstraction and registry.

Each backend detects applicability strictly by introspecting the live SGLang
token_to_kv_pool / req_to_token_pool / model_config structure (never by
hardcoding model names), and derives arch_signature, block_size, EOS token ID,
quantization mode, and layer geometry directly from the loaded model.

Built-in backends (evaluated in specificity order):
  1. Dsv4CompressedMLABackend  — compressed MLA source layers + DSA indexer pools
  2. QsaGdnBackend             — hybrid GDN/Mamba + sparse QSA-KV pools (e.g. Flash-Next)
  3. StandardMHABackend        — any standard MHA/GQA model with k_buffer/v_buffer pools
"""

from __future__ import annotations

from array import array
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import torch

from yuzuri.memt.format import (
    DEFAULT_ARCH_SIGNATURE,
    DSV41_ARCH_SIGNATURE,
    DSV41_BLOCK_SIZE,
    DSV41_COMPRESS_RATIOS,
    DSV41_EOS_TOKEN_ID,
    DSV41_KV_SOURCE_LAYERS,
    Dsv41LayerState,
    FLASH_NEXT_EOS_TOKEN_ID,
    FLASH_NEXT_QSA_BLOCK_SIZE,
    MHALayerState,
    MemtError,
    MemtV2Meta,
    QSALayerState,
    QSASparseBudget,
    evict_dsv41_layer_state_v2,
    evict_mha_layer_state_v2,
    evict_qsa_layer_state_v2,
    manifest_sparse_kv_meta,
    merge_tp_gdn_shards,
    merge_tp_qsa_shards,
    save_dsv41_memt_v2_snapshot,
    save_memt_v2_snapshot,
    save_mha_memt_v2_snapshot,
    slice_gdn_for_tp_rank,
    slice_qsa_for_tp_rank,
)

logger = logging.getLogger(__name__)


def _tp_cpu_group(size: int):
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group().cpu_group
    if group is None or torch.distributed.get_world_size(group) != size:
        raise MemtError(500, "tp_group_mismatch", "MemT needs the model's full TP CPU group.")
    return group


def _shared_block_scores(controller, scores: torch.Tensor) -> torch.Tensor:
    """Use the same block ranking on every shard, in one collective for all layers."""
    _, size = controller.tp_rank_and_size()
    if size > 1:
        torch.distributed.all_reduce(scores, group=_tp_cpu_group(size))
        scores.div_(size)
    return scores


def _gather_aligned_shards(size, positions, **tensors):
    gathered = [None] * size
    torch.distributed.all_gather_object(
        gathered, dict(tensors, positions=positions.cpu()), group=_tp_cpu_group(size)
    )
    if any(not torch.equal(g["positions"], positions) for g in gathered):
        raise MemtError(500, "tp_position_mismatch", "MemT ranks retained different KV block positions.")
    return gathered


def _hf_cfg(runner: Any) -> Any:
    if runner is None:
        return None
    mc = getattr(runner, "model_config", None)
    return getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)


def derive_eos_token_id(runner: Any, fallback: int = 1) -> int:
    """Derive EOS token ID from loaded model config instead of hardcoding."""
    if runner is not None:
        mc = getattr(runner, "model_config", None)
        for cfg in (getattr(mc, "hf_config", None), getattr(mc, "hf_text_config", None)):
            eos = getattr(cfg, "eos_token_id", None)
            if isinstance(eos, (list, tuple)) and eos:
                return int(eos[0])
            if isinstance(eos, int):
                return int(eos)
    return int(fallback)


def derive_quant_mode(runner: Any, base_id: str) -> str:
    """Derive weight quantization mode from live runner/config."""
    if runner is not None:
        sa = getattr(runner, "server_args", None)
        kt_method = getattr(sa, "kt_method", None) if sa is not None else None
        if kt_method:
            return f"{str(kt_method).lower()}-kt"
        q = getattr(sa, "quantization", None) if sa is not None else None
        if q:
            return str(q).lower()
    return "nvfp4-w4a4" if "nvfp4" in base_id.lower() else "bf16"


def _bind_kv_slots_to_req(
    *,
    req: Any,
    req_pool: Any,
    alloc: Any,
    kv_slots: Optional[torch.Tensor],
    M: int,
    eos_token_id: int,
    kv_pool: Any = None,
    device: Any = None,
) -> bool:
    """Attach pre-allocated KV slots to SGLang Req.kv and prepend placeholder token IDs."""
    owned_by_req_kv = False
    if hasattr(req, "kv") and kv_slots is not None and M > 0:
        kv_info = req.kv
        if hasattr(kv_info, "req_pool_idx") and hasattr(kv_info, "set_row_len") and hasattr(req_pool, "alloc"):
            if kv_info.req_pool_idx is None:
                rows = req_pool.alloc([req])
                if not rows:
                    if hasattr(alloc, "free"):
                        alloc.free(kv_slots)
                    raise MemtError(503, "req_pool_exhausted", "Insufficient ReqToTokenPool rows for memt mount.")
            row_idx = int(kv_info.req_pool_idx)
            req_pool.req_to_token[row_idx, :M] = kv_slots.to(
                device=req_pool.req_to_token.device, dtype=req_pool.req_to_token.dtype
            )
            if kv_pool is not None and getattr(kv_pool, "swa_valid_from", None) is not None and hasattr(kv_pool, "set_swa_valid_from"):
                kv_pool.set_swa_valid_from(
                    torch.tensor([row_idx], dtype=torch.int64, device=device),
                    torch.tensor([M], dtype=torch.int64, device=device),
                )
            kv_info.set_row_len(M)
            kv_info.cache_protected_len = 0
            owned_by_req_kv = True
            orig_ids = getattr(req, "origin_input_ids", None)
            if orig_ids is not None:
                pad_list = [int(eos_token_id)] * M
                if isinstance(orig_ids, array):
                    padded = array(orig_ids.typecode, pad_list) + orig_ids
                else:
                    padded = pad_list + list(orig_ids)
                aliased_unpadded = getattr(req, "origin_input_ids_unpadded", None) is orig_ids
                req.origin_input_ids = padded
                if aliased_unpadded:
                    req.origin_input_ids_unpadded = padded
            req.prefix_len = M
        elif hasattr(kv_info, "prefix_indices") or not hasattr(kv_info, "__slots__"):
            kv_info.prefix_indices = kv_slots

    setattr(req, "skip_radix_cache_insert", True)
    setattr(req, "_yuzuri_memt_mounted", True)
    setattr(req, "_yuzuri_memt_prefix_tokens", M)
    return owned_by_req_kv


def _alloc_prefix_slots(alloc: Any, M: int, device: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate M KV slots from paged/unpaged or SWA-aware SGLang allocator."""
    page_size = int(getattr(alloc, "page_size", 1) or 1)
    if page_size > 1 and hasattr(alloc, "alloc_extend") and hasattr(alloc, "full_attn_allocator"):
        prefix_lens = torch.zeros(1, dtype=torch.int64, device=device)
        prefix_lens_cpu = torch.zeros(1, dtype=torch.int64)
        seq_lens = torch.tensor([M], dtype=torch.int64, device=device)
        seq_lens_cpu = torch.tensor([M], dtype=torch.int64)
        last_loc = torch.full((1,), -1, dtype=torch.int64, device=device)
        raw = alloc.alloc_extend(prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, M)
        if raw is None or int(raw.numel()) < M:
            if raw is not None and hasattr(alloc, "free"):
                alloc.free(raw)
            raise MemtError(503, "kv_pool_exhausted", f"Insufficient KV pool slots for memt prefix M={M}.")
        return raw, raw[:M]
    alloc_size = ((M + page_size - 1) // page_size) * page_size if page_size > 1 else M
    raw = alloc.alloc(alloc_size)
    if raw is None or int(raw.numel()) < M:
        if raw is not None and hasattr(alloc, "free"):
            alloc.free(raw)
        raise MemtError(503, "kv_pool_exhausted", f"Insufficient KV pool slots for memt prefix M={M} (alloc={alloc_size}).")
    return raw, raw[:M]


class MemtBackend:
    """Abstract interface for structure-driven MEMT backends."""

    kind: str = "base"

    @classmethod
    def matches(cls, runner: Any) -> bool:
        return False

    def derive_arch_signature(self, runner: Any) -> str:
        raise NotImplementedError

    def derive_quant_mode(self, runner: Any, base_id: str) -> str:
        return derive_quant_mode(runner, base_id)

    def derive_budget(self, runner: Any) -> QSASparseBudget:
        return QSASparseBudget()

    def derive_eos_token_id(self, runner: Any) -> int:
        return derive_eos_token_id(runner, fallback=1)

    def load_parent_into_session(
        self,
        controller: Any,
        sess: Any,
        manifest: Dict[str, Any],
        gdn_state: Dict[str, torch.Tensor],
        sparse_state: Dict[str, torch.Tensor],
        tp_rank: int,
        tp_size: int,
    ) -> None:
        raise NotImplementedError

    def attach_capture_hooks(self, controller: Any, sess: Any) -> None:
        return

    def detach_capture_hooks(self, sess: Any) -> None:
        return

    def capture_chunk(self, controller: Any, sess: Any, req: Any) -> None:
        raise NotImplementedError

    def inject_session(self, controller: Any, rid: str, req: Any, sess: Any) -> Any:
        raise NotImplementedError

    def inject_snapshot(
        self,
        controller: Any,
        rid: str,
        req: Any,
        manifest: Dict[str, Any],
        gdn_state: Dict[str, torch.Tensor],
        sparse_state: Dict[str, torch.Tensor],
        staged: Dict[str, Any],
    ) -> Any:
        raise NotImplementedError

    def finish_commit(self, controller: Any, sess: Any) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. DeepSeek-V4 / V4.1 Compressed MLA + DSA Indexer Backend
# ---------------------------------------------------------------------------
class Dsv4CompressedMLABackend(MemtBackend):
    kind = "dsv4_compressed_mla"

    @classmethod
    def matches(cls, runner: Any) -> bool:
        if runner is None:
            return False
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        if kv_pool is not None and hasattr(kv_pool, "kv_pools") and hasattr(kv_pool, "index_pools"):
            return True
        cfg = _hf_cfg(runner)
        return bool(getattr(cfg, "kv_source_layer_ids", None))

    def derive_arch_signature(self, runner: Any) -> str:
        from yuzuri.memt.runtime import _derive_dsv41_arch_signature

        return _derive_dsv41_arch_signature(runner)

    def derive_budget(self, runner: Any) -> QSASparseBudget:
        from yuzuri.memt.runtime import _dsv41_kv_source_spec

        _src_ids, ratios = _dsv41_kv_source_spec(runner)
        bs = max(int(r) for r in ratios) if ratios else DSV41_BLOCK_SIZE
        pin_cap = max(1, (1040 // bs) // 4)
        return QSASparseBudget(block_size=bs, max_pin_blocks=pin_cap)

    def derive_eos_token_id(self, runner: Any) -> int:
        return derive_eos_token_id(runner, fallback=DSV41_EOS_TOKEN_ID)

    def load_parent_into_session(
        self, controller, sess, manifest, gdn_state, sparse_state, tp_rank, tp_size
    ) -> None:
        from yuzuri.memt.runtime import _reconstruct_dsv41_layers_from_snapshot

        sess.dsv41_layers = _reconstruct_dsv41_layers_from_snapshot(manifest, sparse_state)

    def attach_capture_hooks(self, controller, sess) -> None:
        controller._attach_dsv41_capture_hooks(sess)

    def detach_capture_hooks(self, sess) -> None:
        from yuzuri.memt.runtime import MemtRuntimeController

        MemtRuntimeController._detach_dsv41_capture_hooks(None, sess)

    def capture_chunk(self, controller, sess, req) -> None:
        from yuzuri.memt.runtime import _dsv41_kv_source_spec

        runner = controller.model_runner
        bs = sess.budget.block_size
        M_prev = sess.active_prefix_len
        chunk_len = sess.active_chunk_len
        aligned_len = (chunk_len // bs) * bs
        nb_chunk = aligned_len // bs
        if nb_chunk > 0:
            src_ids, ratios = _dsv41_kv_source_spec(runner)
            chunk_starts = torch.arange(
                sess.global_cursor, sess.global_cursor + aligned_len, bs, dtype=torch.int64
            )
            agg_counts = torch.zeros(nb_chunk, dtype=torch.float32)
            for idx_lid, hits_t in sess.captured_dsv41_scores.items():
                if hits_t is None or hits_t.numel() == 0:
                    continue
                ratio_idx = 2 if idx_lid < 20 else 1
                prev_b = M_prev // bs
                blk_ids = (hits_t if ratio_idx == 2 else (hits_t // bs)) - prev_b
                in_chunk = blk_ids[(blk_ids >= 0) & (blk_ids < nb_chunk)].to(torch.long)
                if in_chunk.numel() > 0:
                    agg_counts += torch.bincount(in_chunk, minlength=nb_chunk).float()

            new_dsv41_layers: List[Dsv41LayerState] = []
            for li, (lid, ratio) in enumerate(zip(src_ids, ratios)):
                bucket = sess.captured_dsv41_latents.get(lid) or {}
                expected_positions = list(range(M_prev, M_prev + aligned_len, ratio))
                if not bucket:
                    raise MemtError(
                        500,
                        "dsv41_capture_empty",
                        f"Captured no pre-RoPE latents for DSV41 layer {lid} (expected {len(expected_positions)}).",
                    )
                sample_row = next(iter(bucket.values()))
                rows = [bucket.get(p, torch.zeros_like(sample_row)) for p in expected_positions]
                lat_t = torch.stack(rows, dim=0).to(torch.bfloat16).contiguous()
                if ratio == 2:
                    norm_sc = lat_t.float().norm(dim=-1) * 1e-3
                else:
                    norm_sc = lat_t.view(nb_chunk, bs, -1).float().norm(dim=-1).mean(dim=-1) * 1e-3
                chunk_sc = norm_sc + agg_counts / max(float(chunk_len), 1.0)
                cur_state = Dsv41LayerState(
                    layer_id=lid,
                    compress_ratio=ratio,
                    latent_pre=lat_t,
                    orig_block_starts=chunk_starts.clone(),
                    scores=chunk_sc,
                    flags=torch.zeros(nb_chunk, dtype=torch.uint8),
                    pin_terms=[None] * nb_chunk,
                )
                prev_state = sess.dsv41_layers[li] if sess.dsv41_layers else None
                evicted = evict_dsv41_layer_state_v2(
                    prev_state,
                    cur_state,
                    sess.budget,
                    pinned_terms=sess.normalized_pinned,
                    new_chunk_pin_hits=sess.active_pin_hits,
                )
                new_dsv41_layers.append(evicted)
            sess.dsv41_layers = new_dsv41_layers
        sess.global_cursor += ((chunk_len + bs - 1) // bs) * bs
        sess.committed_tokens += chunk_len

    def inject_session(self, controller, rid, req, sess):
        lease = controller._inject_dsv41_state_into_pools(
            rid=rid,
            req=req,
            dsv41_layers=sess.dsv41_layers,
            block_size=sess.budget.block_size,
            snapshot_path=sess.out_key,
            snapshot_sha256="commit-in-flight",
            adapter_sha256=controller.active_adapter_sha256(),
        )
        sess.active_prefix_len = lease.prefix_tokens
        setattr(req, "_yuzuri_memt_commit_session_id", sess.session_id)
        self.attach_capture_hooks(controller, sess)
        return lease

    def inject_snapshot(self, controller, rid, req, manifest, gdn_state, sparse_state, staged):
        from yuzuri.memt.runtime import _reconstruct_dsv41_layers_from_snapshot

        dsv41_layers = _reconstruct_dsv41_layers_from_snapshot(manifest, sparse_state)
        return controller._inject_dsv41_state_into_pools(
            rid=rid,
            req=req,
            dsv41_layers=dsv41_layers,
            block_size=int(manifest["dsv41_sparse_kv"]["block_size"]),
            snapshot_path=staged["snapshot_path"],
            snapshot_sha256=staged["snapshot_sha256"],
            adapter_sha256=staged["adapter_sha256"],
        )

    def finish_commit(self, controller, sess) -> Optional[Dict[str, Any]]:
        if not sess.dsv41_layers:
            raise MemtError(500, "commit_empty_state", "Commit session captured no DSV41 latent state.")
        tp_rank, _tp_size = controller.tp_rank_and_size()
        if tp_rank != 0:
            return None
        meta = MemtV2Meta(
            project_id=sess.project_id,
            chapter_id=sess.chapter_id,
            base_model_id=sess.base_model_id,
            base_model_config_sha256=sess.base_model_config_sha256,
            source_final_sha256=sess.source_final_sha256,
            committed_tokens=sess.committed_tokens,
            arch_signature=sess.arch_signature,
            weight_quant_mode=sess.weight_quant_mode,
            rope_mode="prefix_compact",
            chunk_size=sess.chunk_size,
            parent_snapshot_sha256=sess.parent_snapshot_sha256,
            memt_adapter_id="none",
            memt_adapter_sha256=controller.active_adapter_sha256(),
            pinned_terms=sess.normalized_pinned,
            pinned_terms_sha256=sess.pinned_terms_sha256,
            budget=sess.budget,
        )
        manifest = save_dsv41_memt_v2_snapshot(sess.out_dir, meta, sess.dsv41_layers)
        elapsed_ms = int((time.perf_counter() - sess.started_at) * 1000)
        return {
            "status": "ok",
            "snapshot_path": sess.out_key,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "memt_adapter_sha256": manifest["memt_adapter_sha256"],
            "committed_tokens": manifest["committed_tokens"],
            "prefix_tokens": manifest["dsv41_sparse_kv"]["kept_tokens"],
            "elapsed_ms": elapsed_ms,
            "manifest": manifest,
        }


# ---------------------------------------------------------------------------
# 2. Hybrid QSA + GDN/Mamba Backend (Flash-Next / Qwen4Exp family)
# ---------------------------------------------------------------------------
class QsaGdnBackend(MemtBackend):
    kind = "qsa_gdn"

    @classmethod
    def matches(cls, runner: Any) -> bool:
        if runner is None:
            return False
        req_pool = getattr(runner, "req_to_token_pool", None)
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        if req_pool is not None and getattr(req_pool, "mamba_pool", None) is not None:
            return True
        if kv_pool is not None and hasattr(kv_pool, "get_qsa_compressed_k_buffer"):
            return True
        cfg = _hf_cfg(runner)
        return bool(getattr(cfg, "layer_types", None)) and "linear_attention" in (getattr(cfg, "layer_types", None) or ())

    def derive_arch_signature(self, runner: Any) -> str:
        cfg = _hf_cfg(runner)
        if cfg is None:
            return DEFAULT_ARCH_SIGNATURE
        mt = getattr(cfg, "model_type", "qwen4_exp_text")
        n_layers = int(getattr(cfg, "num_hidden_layers", 48))
        lt = getattr(cfg, "layer_types", None) or []
        n_gdn = sum(1 for t in lt if t == "linear_attention") if lt else 36
        n_qsa = n_layers - n_gdn
        h_v = int(getattr(cfg, "linear_num_value_heads", 48))
        dk = int(getattr(cfg, "linear_key_head_dim", 128))
        dv = int(getattr(cfg, "linear_value_head_dim", 128))
        n_ple = len(getattr(cfg, "ple_layer_ids", None) or [2])
        sc_w = (int(getattr(cfg, "ple_conv_kernel_size", 4)) - 1) * int(getattr(cfg, "ngram_size", 3))
        return f"{mt}:L{n_layers}:gdn{n_gdn}:qsa{n_qsa}:H{h_v}:dk{dk}:dv{dv}:ple{n_ple}:sc{sc_w}"

    def derive_eos_token_id(self, runner: Any) -> int:
        return derive_eos_token_id(runner, fallback=FLASH_NEXT_EOS_TOKEN_ID)

    def load_parent_into_session(
        self, controller, sess, manifest, gdn_state, sparse_state, tp_rank, tp_size
    ) -> None:
        from yuzuri.memt.runtime import _reconstruct_pin_terms_from_snapshot

        t_slice, conv_slice = slice_gdn_for_tp_rank(
            gdn_state["gdn.temporal"], gdn_state["gdn.conv_q"], gdn_state["gdn.conv_k"], gdn_state["gdn.conv_v"], tp_rank, tp_size
        )
        k_local, v_local = slice_qsa_for_tp_rank(sparse_state["qsa.k_pre"], sparse_state["qsa.v"], tp_rank, tp_size)
        bk_pre = sparse_state["qsa.bk_pre"]
        orig_pos = sparse_state["qsa.block_orig_pos"]
        scores = sparse_state["qsa.block_scores"]
        L_qsa = int(k_local.shape[0])
        nb = int(bk_pre.shape[1])

        qsa_layers: List[QSALayerState] = []
        for li in range(L_qsa):
            pos_l = orig_pos[li] if orig_pos.ndim == 2 else orig_pos
            sc_l = scores[li] if scores.ndim == 2 else scores
            fl_l, pt_l = _reconstruct_pin_terms_from_snapshot(manifest, sparse_state, li, nb)
            qsa_layers.append(
                QSALayerState(
                    k_pre=k_local[li].clone(),
                    v=v_local[li].clone(),
                    bk_pre=bk_pre[li].clone(),
                    orig_block_starts=pos_l.clone(),
                    scores=sc_l.clone(),
                    flags=fl_l,
                    pin_terms=pt_l,
                )
            )
        sess.gdn_temporal_local = t_slice
        sess.gdn_conv_local = conv_slice
        sess.ple_short_conv = gdn_state.get("ple.short_conv_state")
        sess.ple_ngram_context = gdn_state.get("ple.ngram_context")
        sess.qsa_layers = qsa_layers

    def attach_capture_hooks(self, controller, sess) -> None:
        controller._attach_indexer_capture_hooks(sess)

    def detach_capture_hooks(self, sess) -> None:
        for h in sess.indexer_hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        sess.indexer_hook_handles.clear()

    def capture_chunk(self, controller, sess, req) -> None:
        controller._capture_qsa_gdn_chunk(sess, req)

    def inject_session(self, controller, rid, req, sess):
        k_pre = torch.stack([ly.k_pre for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
        v_t = torch.stack([ly.v for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
        bk_pre = torch.stack([ly.bk_pre for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
        lease = controller._inject_state_into_pools(
            rid=rid,
            req=req,
            t_slice=sess.gdn_temporal_local,
            conv_slice=sess.gdn_conv_local,
            ple_short_conv=sess.ple_short_conv,
            ple_ngram_context=sess.ple_ngram_context,
            k_pre_local=k_pre,
            v_local=v_t,
            bk_pre=bk_pre,
            block_size=sess.budget.block_size,
            snapshot_path=sess.out_key,
            snapshot_sha256="commit-in-flight",
            adapter_sha256=controller.active_adapter_sha256(),
        )
        sess.active_prefix_len = lease.prefix_tokens
        setattr(req, "_yuzuri_memt_commit_session_id", sess.session_id)
        self.attach_capture_hooks(controller, sess)
        return lease

    def inject_snapshot(self, controller, rid, req, manifest, gdn_state, sparse_state, staged):
        tp_rank, tp_size = controller.tp_rank_and_size()
        t_slice, conv_slice = slice_gdn_for_tp_rank(
            gdn_state["gdn.temporal"],
            gdn_state["gdn.conv_q"],
            gdn_state["gdn.conv_k"],
            gdn_state["gdn.conv_v"],
            tp_rank,
            tp_size,
        )
        k_pre_local, v_local = slice_qsa_for_tp_rank(
            sparse_state["qsa.k_pre"], sparse_state["qsa.v"], tp_rank, tp_size
        )
        return controller._inject_state_into_pools(
            rid=rid,
            req=req,
            t_slice=t_slice,
            conv_slice=conv_slice,
            ple_short_conv=gdn_state.get("ple.short_conv_state"),
            ple_ngram_context=gdn_state.get("ple.ngram_context"),
            k_pre_local=k_pre_local,
            v_local=v_local,
            bk_pre=sparse_state["qsa.bk_pre"],
            block_size=int(manifest["qsa_sparse_kv"]["block_size"]),
            snapshot_path=staged["snapshot_path"],
            snapshot_sha256=staged["snapshot_sha256"],
            adapter_sha256=staged["adapter_sha256"],
        )

    def finish_commit(self, controller, sess) -> Optional[Dict[str, Any]]:
        if sess.gdn_temporal_local is None or sess.gdn_conv_local is None or not sess.qsa_layers:
            raise MemtError(500, "commit_empty_state", "Commit session captured no GDN/QSA state.")
        tp_rank, tp_size = controller.tp_rank_and_size()
        local_qsa_k = torch.stack([ly.k_pre for ly in sess.qsa_layers], dim=0)
        local_qsa_v = torch.stack([ly.v for ly in sess.qsa_layers], dim=0)
        local_qsa_bk = torch.stack([ly.bk_pre for ly in sess.qsa_layers], dim=0)
        local_pos = torch.stack([ly.orig_block_starts for ly in sess.qsa_layers], dim=0)
        local_sc = torch.stack([ly.scores for ly in sess.qsa_layers], dim=0)
        local_fl = torch.stack([ly.flags for ly in sess.qsa_layers], dim=0)

        term_to_idx = {e["term"]: i for i, e in enumerate(sess.normalized_pinned)}
        pin_idx_rows = [
            torch.tensor([term_to_idx.get(t, -1) for t in ly.pin_terms], dtype=torch.int32)
            for ly in sess.qsa_layers
        ]
        local_pin_idx = torch.stack(pin_idx_rows, dim=0)

        if tp_size > 1:
            gathered = _gather_aligned_shards(
                tp_size, local_pos,
                gdn_t=sess.gdn_temporal_local.cpu(), gdn_c=sess.gdn_conv_local.cpu(),
                qsa_k=local_qsa_k.cpu(), qsa_v=local_qsa_v.cpu(),
            )
            if tp_rank != 0:
                return None
            full_t, cq, ck, cv = merge_tp_gdn_shards(
                [g["gdn_t"] for g in gathered],  # type: ignore[index]
                [g["gdn_c"] for g in gathered],  # type: ignore[index]
            )
            full_qk, full_qv = merge_tp_qsa_shards(
                [g["qsa_k"] for g in gathered],  # type: ignore[index]
                [g["qsa_v"] for g in gathered],  # type: ignore[index]
            )
        else:
            full_t, cq, ck, cv = merge_tp_gdn_shards([sess.gdn_temporal_local.cpu()], [sess.gdn_conv_local.cpu()])
            full_qk, full_qv = local_qsa_k.cpu(), local_qsa_v.cpu()

        ple_ng = sess.ple_ngram_context
        if ple_ng is None:
            eos_id = self.derive_eos_token_id(controller.model_runner)
            ple_ng = torch.tensor([eos_id, eos_id], dtype=torch.int64)

        meta = MemtV2Meta(
            project_id=sess.project_id,
            chapter_id=sess.chapter_id,
            base_model_id=sess.base_model_id,
            base_model_config_sha256=sess.base_model_config_sha256,
            source_final_sha256=sess.source_final_sha256,
            committed_tokens=sess.committed_tokens,
            arch_signature=sess.arch_signature,
            weight_quant_mode=sess.weight_quant_mode,
            rope_mode="prefix_compact",
            chunk_size=sess.chunk_size,
            parent_snapshot_sha256=sess.parent_snapshot_sha256,
            memt_adapter_id="none",
            memt_adapter_sha256=controller.active_adapter_sha256(),
            pinned_terms=sess.normalized_pinned,
            pinned_terms_sha256=sess.pinned_terms_sha256,
            budget=sess.budget,
        )
        manifest = save_memt_v2_snapshot(
            sess.out_dir,
            meta,
            gdn_temporal=full_t,
            conv_q=cq,
            conv_k=ck,
            conv_v=cv,
            qsa_k_pre=full_qk,
            qsa_v=full_qv,
            qsa_bk_pre=local_qsa_bk.cpu(),
            qsa_block_orig_pos=local_pos.cpu(),
            qsa_block_scores=local_sc.cpu(),
            qsa_block_flags=local_fl.cpu(),
            qsa_block_pin_term_idx=local_pin_idx.cpu(),
            ple_short_conv=sess.ple_short_conv,
            ple_ngram_context=ple_ng,
        )
        elapsed_ms = int((time.perf_counter() - sess.started_at) * 1000)
        return {
            "status": "ok",
            "snapshot_path": sess.out_key,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "memt_adapter_sha256": manifest["memt_adapter_sha256"],
            "committed_tokens": manifest["committed_tokens"],
            "prefix_tokens": manifest["qsa_sparse_kv"]["kept_tokens"],
            "elapsed_ms": elapsed_ms,
            "manifest": manifest,
        }


# ---------------------------------------------------------------------------
# 3. Generic Standard MHA / GQA Backend (Qwen4-35B-A3B, Llama, Qwen3, Mistral, ...)
# ---------------------------------------------------------------------------
def _apply_mha_rope_keys(
    k: torch.Tensor,
    rotary_fn: Any,
    *,
    offset: int = 0,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate or inverse-rotate [L, H_kv, M, D] keys using the model's own rotary embedding."""
    from yuzuri.memt.runtime import apply_rope_to_key

    M = int(k.shape[2])
    if M == 0:
        return k
    dev = k.device
    pos = torch.arange(offset, offset + M, device=dev, dtype=torch.long)
    cos, sin = rotary_fn(k, pos)
    cos = cos.to(device=dev, dtype=k.dtype)
    sin = sin.to(device=dev, dtype=k.dtype)
    if inverse:
        sin = -sin
    while cos.ndim < 4:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return apply_rope_to_key(k, cos, sin).contiguous()


def _mha_layer_ids(kv_pool: Any) -> List[int]:
    start = int(getattr(kv_pool, "start_layer", 0) or 0)
    k_bufs = getattr(kv_pool, "k_buffer", None)
    if isinstance(k_bufs, (list, tuple)):
        return list(range(start, start + len(k_bufs)))
    layer_num = int(getattr(kv_pool, "layer_num", 0) or 0)
    return list(range(start, start + layer_num))


class StandardMHABackend(MemtBackend):
    """Generic backend for any standard MHA/GQA model backed by k_buffer/v_buffer."""

    kind = "mha_gqa"

    @classmethod
    def matches(cls, runner: Any) -> bool:
        if runner is None:
            return False
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        return kv_pool is not None and hasattr(kv_pool, "k_buffer") and hasattr(kv_pool, "v_buffer")

    def derive_arch_signature(self, runner: Any) -> str:
        cfg = _hf_cfg(runner)
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        mt = str(getattr(cfg, "model_type", "mha_model") or "mha_model") if cfg is not None else "mha_model"
        lids = _mha_layer_ids(kv_pool) if kv_pool is not None else []
        n_layers = int(getattr(cfg, "num_hidden_layers", len(lids) or 32)) if cfg is not None else len(lids)
        tp_size = int(getattr(runner, "tp_size", 1) or 1)
        if kv_pool is not None and lids:
            k0, _ = kv_pool.get_kv_buffer(lids[0])
            h_kv_local = int(k0.shape[-2])
            d_k = int(k0.shape[-1])
        else:
            h_kv_local = int(getattr(cfg, "num_key_value_heads", 8)) if cfg is not None else 8
            d_k = int(getattr(cfg, "head_dim", 128)) if cfg is not None else 128
            tp_size = 1
        h_kv_total = int(getattr(cfg, "num_key_value_heads", h_kv_local * tp_size)) if cfg is not None else (h_kv_local * tp_size)
        return f"{mt}:L{n_layers}:mha:Hkv{h_kv_total}:d{d_k}"

    def derive_budget(self, runner: Any) -> QSASparseBudget:
        return QSASparseBudget(block_size=4, max_pin_blocks=64)

    def load_parent_into_session(
        self, controller, sess, manifest, gdn_state, sparse_state, tp_rank, tp_size
    ) -> None:
        k_local, v_local = slice_qsa_for_tp_rank(
            sparse_state["mha.k_pre"], sparse_state["mha.v"], tp_rank, tp_size
        )
        orig_pos = sparse_state["mha.block_orig_pos"]
        scores = sparse_state["mha.block_scores"]
        flags_t = sparse_state.get("mha.block_flags")
        idx_t = sparse_state.get("mha.block_pin_term_idx")
        pinned_list = manifest_sparse_kv_meta(manifest).get("pinned_terms") or []
        bs = int(manifest_sparse_kv_meta(manifest).get("block_size", sess.budget.block_size))
        L = int(k_local.shape[0])
        nb = int(orig_pos.shape[-1])

        mha_layers: List[MHALayerState] = []
        for li in range(L):
            pos_l = orig_pos[li] if orig_pos.ndim == 2 else orig_pos
            sc_l = scores[li] if scores.ndim == 2 else scores
            fl_l = (flags_t[li].clone() if flags_t.ndim == 2 else flags_t.clone()) if flags_t is not None else torch.zeros(nb, dtype=torch.uint8)
            pin_terms: List[Optional[str]] = [None] * nb
            if idx_t is not None and pinned_list:
                row = idx_t[li].tolist() if idx_t.ndim == 2 else idx_t.tolist()
                for i, ti in enumerate(row[:nb]):
                    if 0 <= int(ti) < len(pinned_list):
                        pin_terms[i] = str(pinned_list[int(ti)]["term"])
            mha_layers.append(
                MHALayerState(
                    k_pre=k_local[li].clone(),
                    v=v_local[li].clone(),
                    orig_block_starts=pos_l.clone(),
                    scores=sc_l.clone(),
                    flags=fl_l,
                    pin_terms=pin_terms,
                    block_size=bs,
                )
            )
        sess.mha_layers = mha_layers

    def capture_chunk(self, controller, sess, req) -> None:
        from yuzuri.memt.runtime import build_sglang_rotary_adapter

        runner = controller.model_runner
        kv_pool = runner.token_to_kv_pool
        req_pool = runner.req_to_token_pool
        bs = sess.budget.block_size
        M_prev = sess.active_prefix_len
        chunk_len = sess.active_chunk_len
        aligned_len = (chunk_len // bs) * bs
        nb_chunk = aligned_len // bs
        if nb_chunk > 0:
            kv_info = getattr(req, "kv", None)
            rpi = getattr(kv_info, "req_pool_idx", None) if kv_info is not None else None
            if rpi is None:
                rpi = getattr(req, "req_pool_idx", 0)
            all_slots = req_pool.req_to_token[int(rpi), M_prev : M_prev + aligned_len].to(runner.device)
            lids = _mha_layer_ids(kv_pool)
            model_dt = controller._model_dtype()
            k_rot_list, v_list = [], []
            for lid in lids:
                k_buf, v_buf = kv_pool.get_kv_buffer(lid)
                k_rot_list.append(k_buf[all_slots].transpose(0, 1).to(model_dt))
                v_list.append(v_buf[all_slots].transpose(0, 1).to(model_dt))
            k_rot_t = torch.stack(k_rot_list, dim=0)
            v_t = torch.stack(v_list, dim=0)
            rotary_fn = build_sglang_rotary_adapter(runner.model)
            k_pre_cpu = _apply_mha_rope_keys(k_rot_t, rotary_fn, offset=M_prev, inverse=True).cpu()
            v_cpu = v_t.cpu()

            chunk_starts = torch.arange(
                sess.global_cursor, sess.global_cursor + aligned_len, bs, dtype=torch.int64
            )
            new_layers: List[MHALayerState] = []
            # Reduce the small score matrix, keeping the full KV tensors sharded.
            scores = torch.stack([
                keys.float().reshape(keys.shape[0], nb_chunk, bs, -1).norm(dim=-1).mean(dim=(0, 2))
                for keys in k_pre_cpu
            ])
            for li, chunk_sc in enumerate(_shared_block_scores(controller, scores)):
                cur_state = MHALayerState(
                    k_pre=k_pre_cpu[li],
                    v=v_cpu[li],
                    orig_block_starts=chunk_starts.clone(),
                    scores=chunk_sc,
                    flags=torch.zeros(nb_chunk, dtype=torch.uint8),
                    pin_terms=[None] * nb_chunk,
                    block_size=bs,
                )
                prev_state = sess.mha_layers[li] if sess.mha_layers else None
                evicted = evict_mha_layer_state_v2(
                    prev_state,
                    cur_state,
                    sess.budget,
                    pinned_terms=sess.normalized_pinned,
                    new_chunk_pin_hits=sess.active_pin_hits,
                )
                new_layers.append(evicted)
            sess.mha_layers = new_layers
        sess.global_cursor += ((chunk_len + bs - 1) // bs) * bs
        sess.committed_tokens += chunk_len

    def _inject_mha_tensors(
        self,
        controller,
        *,
        rid: str,
        req: Any,
        k_pre_local: Optional[torch.Tensor],
        v_local: Optional[torch.Tensor],
        snapshot_path: str,
        snapshot_sha256: str,
        adapter_sha256: str,
    ):
        from yuzuri.memt.runtime import MountedRequestLease, build_sglang_rotary_adapter

        runner = controller.model_runner
        if runner is None:
            raise MemtError(500, "runner_not_attached", "ModelRunner not attached to MemtRuntimeController.")
        kv_pool = runner.token_to_kv_pool
        req_pool = runner.req_to_token_pool
        alloc = runner.token_to_kv_pool_allocator
        device = runner.device

        raw_slots: Optional[torch.Tensor] = None
        kv_slots: Optional[torch.Tensor] = None
        M = 0
        if k_pre_local is not None and v_local is not None and int(k_pre_local.shape[2]) > 0:
            M = int(k_pre_local.shape[2])
            rotary_fn = build_sglang_rotary_adapter(runner.model)
            k_rot = _apply_mha_rope_keys(k_pre_local.to(device), rotary_fn, offset=0, inverse=False)
            v_dev = v_local.to(device)
            raw_slots, kv_slots = _alloc_prefix_slots(alloc, M, device)
            lids = _mha_layer_ids(kv_pool)
            assert len(lids) == int(k_rot.shape[0]), f"MHA layer mismatch: pool={len(lids)} vs state={k_rot.shape[0]}"
            for li, lid in enumerate(lids):
                k_buf, v_buf = kv_pool.get_kv_buffer(lid)
                k_buf[kv_slots] = k_rot[li].transpose(0, 1).to(k_buf.dtype)
                v_buf[kv_slots] = v_dev[li].transpose(0, 1).to(v_buf.dtype)

        owned = _bind_kv_slots_to_req(
            req=req,
            req_pool=req_pool,
            alloc=alloc,
            kv_slots=kv_slots,
            M=M,
            eos_token_id=self.derive_eos_token_id(runner),
            kv_pool=kv_pool,
            device=device,
        )
        lease = MountedRequestLease(
            rid=rid,
            snapshot_path=snapshot_path,
            snapshot_sha256=snapshot_sha256,
            adapter_sha256=adapter_sha256,
            prefix_tokens=M,
            kv_slots=raw_slots,
            mamba_slot=None,
            owned_by_req_kv=owned,
        )
        controller.active_leases[rid] = lease
        return lease

    def inject_session(self, controller, rid, req, sess):
        k_pre = torch.stack([ly.k_pre for ly in sess.mha_layers], dim=0) if sess.mha_layers else None
        v_t = torch.stack([ly.v for ly in sess.mha_layers], dim=0) if sess.mha_layers else None
        lease = self._inject_mha_tensors(
            controller,
            rid=rid,
            req=req,
            k_pre_local=k_pre,
            v_local=v_t,
            snapshot_path=sess.out_key,
            snapshot_sha256="commit-in-flight",
            adapter_sha256=controller.active_adapter_sha256(),
        )
        sess.active_prefix_len = lease.prefix_tokens
        setattr(req, "_yuzuri_memt_commit_session_id", sess.session_id)
        return lease

    def inject_snapshot(self, controller, rid, req, manifest, gdn_state, sparse_state, staged):
        tp_rank, tp_size = controller.tp_rank_and_size()
        k_local, v_local = slice_qsa_for_tp_rank(
            sparse_state["mha.k_pre"], sparse_state["mha.v"], tp_rank, tp_size
        )
        return self._inject_mha_tensors(
            controller,
            rid=rid,
            req=req,
            k_pre_local=k_local,
            v_local=v_local,
            snapshot_path=staged["snapshot_path"],
            snapshot_sha256=staged["snapshot_sha256"],
            adapter_sha256=staged["adapter_sha256"],
        )

    def finish_commit(self, controller, sess) -> Optional[Dict[str, Any]]:
        if not sess.mha_layers:
            raise MemtError(500, "commit_empty_state", "Commit session captured no MHA KV state.")
        tp_rank, tp_size = controller.tp_rank_and_size()
        local_k = torch.stack([ly.k_pre for ly in sess.mha_layers], dim=0)
        local_v = torch.stack([ly.v for ly in sess.mha_layers], dim=0)
        local_pos = torch.stack([ly.orig_block_starts for ly in sess.mha_layers], dim=0)
        local_sc = torch.stack([ly.scores for ly in sess.mha_layers], dim=0)
        local_fl = torch.stack([ly.flags for ly in sess.mha_layers], dim=0)
        term_to_idx = {e["term"]: i for i, e in enumerate(sess.normalized_pinned)}
        local_pin_idx = torch.stack(
            [torch.tensor([term_to_idx.get(t, -1) for t in ly.pin_terms], dtype=torch.int32) for ly in sess.mha_layers],
            dim=0,
        )

        if tp_size > 1:
            gathered = _gather_aligned_shards(
                tp_size, local_pos, k=local_k.cpu(), v=local_v.cpu(),
            )
            if tp_rank != 0:
                return None
            full_k, full_v = merge_tp_qsa_shards(
                [g["k"] for g in gathered],  # type: ignore[index]
                [g["v"] for g in gathered],  # type: ignore[index]
            )
        else:
            full_k, full_v = local_k.cpu(), local_v.cpu()

        meta = MemtV2Meta(
            project_id=sess.project_id,
            chapter_id=sess.chapter_id,
            base_model_id=sess.base_model_id,
            base_model_config_sha256=sess.base_model_config_sha256,
            source_final_sha256=sess.source_final_sha256,
            committed_tokens=sess.committed_tokens,
            arch_signature=sess.arch_signature,
            weight_quant_mode=sess.weight_quant_mode,
            rope_mode="prefix_compact",
            chunk_size=sess.chunk_size,
            parent_snapshot_sha256=sess.parent_snapshot_sha256,
            memt_adapter_id="none",
            memt_adapter_sha256=controller.active_adapter_sha256(),
            pinned_terms=sess.normalized_pinned,
            pinned_terms_sha256=sess.pinned_terms_sha256,
            budget=sess.budget,
        )
        manifest = save_mha_memt_v2_snapshot(
            sess.out_dir,
            meta,
            mha_k_pre=full_k,
            mha_v=full_v,
            mha_block_orig_pos=local_pos.cpu(),
            mha_block_scores=local_sc.cpu(),
            mha_block_flags=local_fl.cpu(),
            mha_block_pin_term_idx=local_pin_idx.cpu(),
        )
        elapsed_ms = int((time.perf_counter() - sess.started_at) * 1000)
        return {
            "status": "ok",
            "snapshot_path": sess.out_key,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "memt_adapter_sha256": manifest["memt_adapter_sha256"],
            "committed_tokens": manifest["committed_tokens"],
            "prefix_tokens": manifest["mha_sparse_kv"]["kept_tokens"],
            "elapsed_ms": elapsed_ms,
            "manifest": manifest,
        }


# ---------------------------------------------------------------------------
# Backend registry (specificity order: specialized pools before generic MHA)
# ---------------------------------------------------------------------------
_BACKEND_REGISTRY: List[Type[MemtBackend]] = [
    Dsv4CompressedMLABackend,
    QsaGdnBackend,
    StandardMHABackend,
]


def register_memt_backend(cls: Type[MemtBackend], *, prepend: bool = True) -> None:
    """Register an additional structure-detected MEMT backend."""
    if cls in _BACKEND_REGISTRY:
        return
    if prepend:
        _BACKEND_REGISTRY.insert(0, cls)
    else:
        _BACKEND_REGISTRY.append(cls)


def resolve_memt_backend(runner: Any) -> MemtBackend:
    """Resolve the appropriate MemtBackend by introspecting the live runner's pool structure."""
    for cls in _BACKEND_REGISTRY:
        if cls.matches(runner):
            return cls()
    return QsaGdnBackend()
