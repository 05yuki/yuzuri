"""LoRA adapters on a server whose routed experts kt-kernel holds.

SGLang's LoRA takes the routed experts with the shared expert: "gate_up_proj" and "down_proj" among the targets wrap
every FusedMoE and allocate buffers for each expert (num_experts x rank x layers), whatever the adapter carries. Under
--kt-weight-path the experts are in kt-kernel's arenas and their GPU copies come and go (the hot slots, the streamer),
so an adapter on them has nowhere to run. What an adapter holds is read from its own tensor names:

  adapter_config.json's target_modules as a regular expression (PEFT's)   the names come from the adapter's tensors
  an adapter with routed-expert tensors, under KT                         refused when it is loaded, with the reason
  FusedMoE and the per-expert buffers, under KT                           left out of the LoRA set

The dense modules (attention, GDN linear attention, the shared expert's linears) are SGLang's own LoRA layers, as
without KT.

Additional PEFT compatibility provided here:
  - HF 2-way split GDN input projections (in_proj_qkv + in_proj_z, or either alone) normalized into SGLang's 4-slice
    in_proj_qkvz buffer (q, k, v, z), matching MergedColumnParallelLinearWithLoRA.
  - PEFT use_rslora=true scaling (lora_alpha / sqrt(r)) instead of SGLang's stock lora_alpha / r.

The buffers are sized by the model's get_hidden_dim. A multimodal wrapper that has none (SGLang then falls back to a
config-driven default that knows no attention output gate: qkv 3584 a rank where the weights are 6656 on a 2-GPU
Flash-Next) takes its text model's, when the text model defines one; with KT or without.
"""
from __future__ import annotations

import contextlib
import ctypes
import glob
import json
import math
import os
import re
import struct

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = [
    "srt/lora/lora_config.py",
    "srt/lora/lora.py",
    "srt/lora/lora_manager.py",
    "srt/lora/mem_pool.py",
    "srt/lora/utils.py",
    "srt/lora/layers.py",
    "srt/layers/attention/deepseek_v4_backend.py",
]

_ROUTED = re.compile(r"(^|\.)experts(\.|$)")  # mlp.experts.17.gate_proj, mlp.experts.gate_up_proj; not shared_expert(s)
_PART = re.compile(r"\.lora_(A|B|embedding_A|embedding_B)(\.|$)")
_GDN_QKVZ_PARTS = frozenset({"in_proj_qkv", "in_proj_z", "in_proj_q", "in_proj_k", "in_proj_v"})
_DSV41_QUALIFIED_TARGETS = frozenset(
    {"self_attn.wqkv_a", "self_attn.wq_a", "self_attn.wkv", "self_attn.wq_b", "self_attn.wo_b", "engram.wkv"}
)
_DSV41_REPLICATED = frozenset({"self_attn.wqkv_a", "self_attn.wq_a", "self_attn.wkv", "engram.wkv"})
_DSV41_ROW_PARALLEL = frozenset({"self_attn.wo_b"})
_DSV41_ATTN_TP = frozenset({"self_attn.wq_b", "self_attn.wo_b"})
_DSV41_MODEL_TYPES = frozenset({"deepseek_v4", "deepseek_v41", "deepseek_v41_text"})
_MIRRORED_WRAPPER_ATTRS = (
    "reduce_results",
    "use_decode_attn_tp",
    "quant_method",
    "block_fp8_mxfp8_ready",
    "weight_scale_inv",
)


def safetensors_names(path: str) -> list:
    """The tensor names of a .safetensors file, from its header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return [k for k in head if k != "__metadata__"]


def adapter_names(adapter_dir) -> list:
    """The names of an adapter's tensors, [] when its files are not safetensors."""
    out = []
    for p in sorted(glob.glob(os.path.join(adapter_dir, "*.safetensors"))) if adapter_dir else []:
        out += safetensors_names(p)
    return out


def targets_of(names) -> list:
    """parent.leaf of every module the tensors adapt ("self_attn.q_proj", "shared_expert.gate_proj")."""
    mods = {_PART.split(n, maxsplit=1)[0] for n in names if _PART.search(n)}
    return sorted({".".join(m.split(".")[-2:]) for m in mods})


def routed_of(names) -> list:
    """The tensors that adapt a routed expert."""
    return [n for n in names if _ROUTED.search(n)]


def normalize_gdn_qkvz_targets(targets: set) -> set:
    """Map HF GDN split input projection names (in_proj_qkv / in_proj_z / q,k,v) to SGLang's packed in_proj_qkvz."""
    if targets & _GDN_QKVZ_PARTS:
        return (targets - _GDN_QKVZ_PARTS) | {"in_proj_qkvz"}
    return targets


def _dsv41_fuse_wqa_wkv() -> bool:
    return os.environ.get("SGLANG_OPT_FUSE_WQA_WKV", "1") != "0"


def normalize_dsv41_targets(target_modules, fuse_wqa_wkv: bool | None = None):
    """Pre-normalize DeepSeek-V4.1 Phase 1 Dense-LoRA target names before SGLang's leaf mapping.

    - Preserves qualified names (self_attn.wq_b, self_attn.wo_b, engram.wkv, self_attn.wqkv_a / wq_a / wkv)
      so self_attn.wq_b is never collapsed into indexer.wq_b and self_attn.wkv never collides with engram.wkv.
    - Maps shared_experts.w1 / w3 -> gate_up_proj and shared_experts.w2 -> down_proj.
    - Maps self_attn.wq_a / self_attn.wkv -> self_attn.wqkv_a when fuse_wqa_wkv is enabled.
    """
    if isinstance(target_modules, str):
        return target_modules
    fuse = _dsv41_fuse_wqa_wkv() if fuse_wqa_wkv is None else bool(fuse_wqa_wkv)
    out = []
    for name in target_modules:
        qual = ".".join(name.split(".")[-2:])
        leaf = name.split(".")[-1]
        if qual in ("self_attn.wq_a", "self_attn.wkv"):
            out.append("self_attn.wqkv_a" if fuse else qual)
        elif qual in _DSV41_QUALIFIED_TARGETS:
            out.append(qual)
        elif qual in ("shared_experts.w1", "shared_experts.w3") or leaf in ("w1", "w3"):
            out.append("gate_up_proj")
        elif qual == "shared_experts.w2" or leaf == "w2":
            out.append("down_proj")
        else:
            out.append(name)
    return out


def dsv41_hidden_dim(module_name: str, config) -> tuple[int, int] | None:
    """Return (in_dim, out_dim) for DeepSeek-V4 / V4.1 Dense-LoRA modules, or None if not applicable."""
    cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    hidden = getattr(cfg, "hidden_size", None)
    if not isinstance(hidden, int) or hidden <= 0:
        return None
    if module_name == "self_attn.wqkv_a":
        return hidden, int(cfg.q_lora_rank) + int(cfg.head_dim)
    if module_name == "self_attn.wq_a":
        return hidden, int(cfg.q_lora_rank)
    if module_name == "self_attn.wkv":
        return hidden, int(cfg.head_dim)
    if module_name == "self_attn.wq_b":
        return int(cfg.q_lora_rank), int(cfg.num_attention_heads) * int(cfg.head_dim)
    if module_name == "self_attn.wo_b":
        return int(cfg.o_groups) * int(cfg.o_lora_rank), hidden
    if module_name == "engram.wkv":
        n_cols = (int(cfg.engram_max_ngram_size) - 1) * int(cfg.engram_n_heads)
        return n_cols * int(cfg.engram_head_dim), hidden * (int(cfg.hc_mult) + 1)
    mtype = getattr(cfg, "model_type", "")
    if mtype in _DSV41_MODEL_TYPES and module_name in ("gate_up_proj", "down_proj"):
        inter = int(cfg.moe_intermediate_size) * int(getattr(cfg, "n_shared_experts", 1) or 1)
        return (hidden, inter * 2) if module_name == "gate_up_proj" else (inter, hidden)
    return None


def normalize_dsv41_wqa_wkv_weights(
    weights: dict,
    q_lora_rank: int | None = None,
    head_dim: int | None = None,
    fuse: bool | None = None,
) -> None:
    """Fuse self_attn.wq_a + self_attn.wkv LoRA weights into self_attn.wqkv_a (2-slice ReplicatedLinear).

    Matches SGLang's ReplicatedLinearWithLoRA with first_output_dim = q_lora_rank:
      - lora_A shape: [2 * r, hidden] -> cat([A_wq_a, A_wkv], dim=-2)
      - lora_B shape: [q_lora_rank + head_dim, r] -> cat([B_wq_a, B_wkv], dim=-2)
    Strictly matches '.self_attn.wkv.' so 'engram.wkv' is never touched.
    """
    if not (_dsv41_fuse_wqa_wkv() if fuse is None else bool(fuse)):
        return
    import torch

    for weight_name in list(weights.keys()):
        if weight_name not in weights or ".self_attn.wq_a." not in weight_name:
            continue
        wkv_name = weight_name.replace(".self_attn.wq_a.", ".self_attn.wkv.", 1)
        fused_name = weight_name.replace(".self_attn.wq_a.", ".self_attn.wqkv_a.", 1)
        qa_w = weights.pop(weight_name)
        kv_w = weights.pop(wkv_name, None)
        cat_dim = qa_w.dim() - 2
        if "lora_A" in weight_name:
            if kv_w is None:
                kv_w = torch.zeros_like(qa_w)
            weights[fused_name] = torch.cat((qa_w, kv_w), dim=cat_dim)
        else:
            if kv_w is None:
                if head_dim is None:
                    raise ValueError(
                        f"DSV4.1 adapter has {weight_name} without {wkv_name} and head_dim could not be inferred."
                    )
                kv_shape = list(qa_w.shape)
                kv_shape[cat_dim] = head_dim
                kv_w = torch.zeros(kv_shape, dtype=qa_w.dtype, device=qa_w.device)
            weights[fused_name] = torch.cat((qa_w, kv_w), dim=cat_dim)

    for weight_name in list(weights.keys()):
        if weight_name not in weights or ".self_attn.wkv." not in weight_name:
            continue
        fused_name = weight_name.replace(".self_attn.wkv.", ".self_attn.wqkv_a.", 1)
        kv_w = weights.pop(weight_name)
        cat_dim = kv_w.dim() - 2
        if "lora_A" in weight_name:
            weights[fused_name] = torch.cat((torch.zeros_like(kv_w), kv_w), dim=cat_dim)
        else:
            if q_lora_rank is None:
                raise ValueError(
                    f"DSV4.1 adapter has {weight_name} without self_attn.wq_a and q_lora_rank could not be inferred."
                )
            qa_shape = list(kv_w.shape)
            qa_shape[cat_dim] = q_lora_rank
            qa_w = torch.zeros(qa_shape, dtype=kv_w.dtype, device=kv_w.device)
            weights[fused_name] = torch.cat((qa_w, kv_w), dim=cat_dim)


def rslora_scaling(lora_alpha: float, r: int, use_rslora: bool) -> float:
    """LoRA scaling factor supporting PEFT rsLoRA (alpha / sqrt(r)) when use_rslora is true."""
    if use_rslora and r > 0:
        return lora_alpha / math.sqrt(r)
    return lora_alpha / r


def _gdn_dims(base_hf_config):
    """Return (qkv_dim, z_dim) for GDN layers from text config, or None if unavailable."""
    cfg = base_hf_config.get_text_config() if hasattr(base_hf_config, "get_text_config") else base_hf_config
    kh = getattr(cfg, "linear_key_head_dim", None)
    kn = getattr(cfg, "linear_num_key_heads", None)
    vh = getattr(cfg, "linear_value_head_dim", None)
    vn = getattr(cfg, "linear_num_value_heads", None)
    if all(isinstance(v, int) and v > 0 for v in (kh, kn, vh, vn)):
        key_dim = kh * kn
        val_dim = vh * vn
        return (2 * key_dim + val_dim, val_dim)
    return None


def normalize_gdn_qkv_z_weights(weights: dict, qkv_dim=None, z_dim=None) -> None:
    """Normalize HF 2-way split GDN adapters (in_proj_qkv + in_proj_z, or either alone) into in_proj_qkvz.

    SGLang's MergedColumnParallelLinear for in_proj_qkvz has 4 output slices [q, k, v, z] (stacked_multiply=4):
      - lora_A shape: [4 * r, hidden] -> [A_qkv, A_qkv, A_qkv, A_z]
      - lora_B shape: [qkv_dim + z_dim, r] -> cat([B_qkv, B_z], dim=-2)
    Missing half (qkv-only or z-only adapters) is zero-padded using (qkv_dim, z_dim).
    """
    import torch

    def _has_part(name: str, part: str) -> bool:
        return f".{part}." in name or name.startswith(f"{part}.")

    def _replace_part(name: str, old: str, new: str) -> str:
        if f".{old}." in name:
            return name.replace(f".{old}.", f".{new}.", 1)
        return name.replace(f"{old}.", f"{new}.", 1)

    for weight_name in list(weights.keys()):
        if weight_name not in weights or not _has_part(weight_name, "in_proj_qkv"):
            continue
        z_name = _replace_part(weight_name, "in_proj_qkv", "in_proj_z")
        qkvz_name = _replace_part(weight_name, "in_proj_qkv", "in_proj_qkvz")
        qkv_w = weights.pop(weight_name)
        z_w = weights.pop(z_name, None)
        cat_dim = qkv_w.dim() - 2
        if "lora_A" in weight_name:
            if z_w is None:
                z_w = torch.zeros_like(qkv_w)
            weights[qkvz_name] = torch.cat((qkv_w, qkv_w, qkv_w, z_w), dim=cat_dim)
        else:
            if z_w is None:
                if z_dim is None:
                    raise ValueError(
                        f"GDN adapter has {weight_name} without {z_name} and z_dim could not be inferred from config."
                    )
                z_shape = list(qkv_w.shape)
                z_shape[cat_dim] = z_dim
                z_w = torch.zeros(z_shape, dtype=qkv_w.dtype, device=qkv_w.device)
            weights[qkvz_name] = torch.cat((qkv_w, z_w), dim=cat_dim)

    for weight_name in list(weights.keys()):
        if weight_name not in weights or not _has_part(weight_name, "in_proj_z"):
            continue
        qkvz_name = _replace_part(weight_name, "in_proj_z", "in_proj_qkvz")
        z_w = weights.pop(weight_name)
        cat_dim = z_w.dim() - 2
        if "lora_A" in weight_name:
            zero = torch.zeros_like(z_w)
            weights[qkvz_name] = torch.cat((zero, zero, zero, z_w), dim=cat_dim)
        else:
            if qkv_dim is None:
                raise ValueError(
                    f"GDN adapter has {weight_name} without in_proj_qkv and qkv_dim could not be inferred from config."
                )
            qkv_shape = list(z_w.shape)
            qkv_shape[cat_dim] = qkv_dim
            qkv_w = torch.zeros(qkv_shape, dtype=z_w.dtype, device=z_w.device)
            weights[qkvz_name] = torch.cat((qkv_w, z_w), dim=cat_dim)


def _kt() -> bool:
    from sglang.srt.runtime_context import get_exec

    return getattr(get_exec().moe, "kt_weight_path", None) is not None


def _wrap_target_normalizer(m):
    if hasattr(m, "PRESERVED_LORA_TARGET_NAMES"):
        m.PRESERVED_LORA_TARGET_NAMES = m.PRESERVED_LORA_TARGET_NAMES | _DSV41_QUALIFIED_TARGETS
    if hasattr(m, "_KNOWN_LORA_TARGET_MODULES"):
        m._KNOWN_LORA_TARGET_MODULES = m._KNOWN_LORA_TARGET_MODULES | _DSV41_QUALIFIED_TARGETS
    fn = getattr(m, "get_normalized_target_modules", None)
    mod_name = getattr(m, "__name__", None)
    if fn is not None and (mod_name is None or getattr(fn, "__module__", None) == mod_name):
        def make_targets(orig):
            def get_normalized_target_modules(target_modules):
                return normalize_gdn_qkvz_targets(orig(normalize_dsv41_targets(target_modules)))

            return get_normalized_target_modules

        wrap(m, "get_normalized_target_modules", ["target_modules"], make_targets)


def _install_config(m):
    def make(orig):
        def __init__(self, path=None, config_dict=None, added_tokens_config=None, base_vocab_size=None):
            orig(self, path, config_dict, added_tokens_config, base_vocab_size)
            self.use_rslora = bool(self.hf_config.get("use_rslora", False))
            t = self.target_modules
            if isinstance(t, str) and t not in ("all", "all-linear") and self.path is not None and os.path.isdir(
                    self.path):
                names = targets_of(adapter_names(self.path))
                if names:  # none: SGLang's own message says what it cannot read
                    self.target_modules = names

        return __init__

    wrap(m.LoRAConfig, "__init__", ["self", "path", "config_dict", "added_tokens_config", "base_vocab_size"], make)
    _wrap_target_normalizer(m)


def _install_utils(m):
    _wrap_target_normalizer(m)
    if hasattr(m, "REPLICATED_LINEAR_LORA_NAMES"):
        for k in sorted(_DSV41_REPLICATED):
            if k not in m.REPLICATED_LINEAR_LORA_NAMES:
                m.REPLICATED_LINEAR_LORA_NAMES.append(k)
    if hasattr(m, "ROW_PARALLELISM_LINEAR_LORA_NAMES"):
        for k in sorted(_DSV41_ROW_PARALLEL):
            if k not in m.ROW_PARALLELISM_LINEAR_LORA_NAMES:
                m.ROW_PARALLELISM_LINEAR_LORA_NAMES.append(k)
    if hasattr(m, "ATTN_TP_LORA_MODULE_NAMES"):
        m.ATTN_TP_LORA_MODULE_NAMES = m.ATTN_TP_LORA_MODULE_NAMES | _DSV41_ATTN_TP

    if hasattr(m, "get_stacked_multiply"):
        def make_stacked(orig):
            def get_stacked_multiply(module_name, base_model=None):
                if module_name == "self_attn.wqkv_a":
                    return 2
                return orig(module_name, base_model)

            return get_stacked_multiply

        wrap(m, "get_stacked_multiply", ["module_name", "base_model"], make_stacked)

    if hasattr(m, "get_default_hidden_dim"):
        def make_hidden(orig):
            def get_default_hidden_dim(module_name, config, layer_idx, lora_added_vocab_size=0):
                got = dsv41_hidden_dim(module_name, config)
                if got is not None:
                    return got
                return orig(module_name, config, layer_idx, lora_added_vocab_size)

            return get_default_hidden_dim

        wrap(
            m,
            "get_default_hidden_dim",
            ["module_name", "config", "layer_idx", "lora_added_vocab_size"],
            make_hidden,
        )


def _install_lora(m):
    def make_init(orig):
        def __init__(self, uid, config, base_hf_config, load_config, lora_backend, base_model=None):
            orig(self, uid, config, base_hf_config, load_config, lora_backend, base_model)
            if getattr(self.config, "use_rslora", False) and self.config.r > 0:
                self.scaling = rslora_scaling(self.config.lora_alpha, self.config.r, True)

        return __init__

    wrap(
        m.LoRAAdapter,
        "__init__",
        ["self", "uid", "config", "base_hf_config", "load_config", "lora_backend", "base_model"],
        make_init,
    )

    def make_qkvz(orig):
        def _normalize_in_proj_qkvz(self, weights):
            orig(self, weights)
            dims = _gdn_dims(self.base_hf_config)
            qkv_dim, z_dim = dims if dims is not None else (None, None)
            normalize_gdn_qkv_z_weights(weights, qkv_dim=qkv_dim, z_dim=z_dim)
            cfg = (
                self.base_hf_config.get_text_config()
                if hasattr(self.base_hf_config, "get_text_config")
                else self.base_hf_config
            )
            normalize_dsv41_wqa_wkv_weights(
                weights,
                q_lora_rank=getattr(cfg, "q_lora_rank", None),
                head_dim=getattr(cfg, "head_dim", None),
            )

        return _normalize_in_proj_qkvz

    wrap(m.LoRAAdapter, "_normalize_in_proj_qkvz", ["self", "weights"], make_qkvz)


def inner_hidden_dim(model):
    """The attribute name of the text model whose get_hidden_dim model takes, when model has none of its own."""
    if hasattr(model, "get_hidden_dim"):
        return None
    for name in ("model", "language_model"):
        inner = getattr(model, name, None)
        if inner is not None and inner is not model and hasattr(inner, "get_hidden_dim"):
            model.__dict__["get_hidden_dim"] = inner.get_hidden_dim
            return name
    return None


_ACTIVE_LORA_MANAGER = [None]


def rebind_lora_for_late_layer_tail(manager, forward_batch, tail):
    """Re-prepare LoRA batch_info for DeepSeek-V4.1 decoder SWA bounded replay tail rows.

    From late_layer_start (layer 20) onward during long prefill (> SWA window), DeepSeek-V4.1
    prunes hidden_states to each request's trailing SWA_WINDOW rows (LateLayerTail). Without
    re-preparing LoRA segments for the tail row count, chunked SGMV kernels index past the
    pruned tensor and trigger CUDA_ERROR_ILLEGAL_ADDRESS. Returns saved backend state to be
    restored by restore_lora_batch_info on exit_late_layer_tail, or None if not applicable.
    """
    if manager is None or tail is None:
        return None
    backend = getattr(manager, "lora_backend", None)
    prev_bi = getattr(backend, "batch_info", None)
    if prev_bi is None or getattr(prev_bi, "use_cuda_graph", False):
        return None
    lora_ids = getattr(forward_batch, "lora_ids", None)
    if not lora_ids:
        return None
    saved = (
        prev_bi,
        getattr(backend, "lm_head_batch_info", None),
        getattr(backend, "lm_head_pass_batch_infos", None),
    )
    tail_lens = list(
        tail.local_lens_cpu if getattr(tail, "local_lens_cpu", None) is not None else tail.extend_seq_lens_cpu
    )
    pad_rows = int(getattr(tail, "pad_rows", 0) or 0)
    tail_lora_ids = list(lora_ids)
    tail_bs = getattr(forward_batch, "batch_size", len(tail_lora_ids))
    tail_extend_tensor = tail.extend_seq_lens
    if pad_rows > 0:
        tail_lens.append(pad_rows)
        tail_lora_ids.append(None)
        tail_bs = len(tail_lora_ids)
        if tail_extend_tensor is not None:
            import torch

            tail_extend_tensor = torch.tensor(
                tail_lens, dtype=tail_extend_tensor.dtype, device=tail_extend_tensor.device
            )

    orig_lens_cpu = forward_batch.extend_seq_lens_cpu
    orig_lens = forward_batch.extend_seq_lens
    orig_num_tokens = forward_batch.extend_num_tokens
    orig_lora_ids = forward_batch.lora_ids
    orig_bs = forward_batch.batch_size
    has_ret_lp = hasattr(forward_batch, "return_logprob")
    orig_ret_lp = getattr(forward_batch, "return_logprob", False)
    try:
        forward_batch.extend_seq_lens_cpu = tail_lens
        forward_batch.extend_seq_lens = tail_extend_tensor
        forward_batch.extend_num_tokens = sum(tail_lens)
        forward_batch.lora_ids = tail_lora_ids
        forward_batch.batch_size = tail_bs
        if has_ret_lp:
            forward_batch.return_logprob = False
        manager.prepare_lora_batch(forward_batch)
    finally:
        forward_batch.extend_seq_lens_cpu = orig_lens_cpu
        forward_batch.extend_seq_lens = orig_lens
        forward_batch.extend_num_tokens = orig_num_tokens
        forward_batch.lora_ids = orig_lora_ids
        forward_batch.batch_size = orig_bs
        if has_ret_lp:
            forward_batch.return_logprob = orig_ret_lp
    if hasattr(backend, "lm_head_batch_info"):
        backend.lm_head_batch_info = saved[1]
    if hasattr(backend, "lm_head_pass_batch_infos"):
        backend.lm_head_pass_batch_infos = saved[2]
    return saved


def restore_lora_batch_info(manager, saved) -> None:
    """Restore full-extend LoRA batch_info after DeepSeek-V4.1 exit_late_layer_tail."""
    if manager is None or saved is None:
        return
    backend = getattr(manager, "lora_backend", None)
    if backend is None:
        return
    backend.batch_info = saved[0]
    if hasattr(backend, "lm_head_batch_info"):
        backend.lm_head_batch_info = saved[1]
    if hasattr(backend, "lm_head_pass_batch_infos"):
        backend.lm_head_pass_batch_infos = saved[2]


def _install_manager(m):
    def make_state(orig):
        def init_state(self, max_lora_rank=None, target_modules=None, lora_paths=None):
            _ACTIVE_LORA_MANAGER[0] = self
            inner_hidden_dim(self.base_model)
            return orig(self, max_lora_rank, target_modules, lora_paths)

        return init_state

    wrap(m.LoRAManager, "init_state", ["self", "max_lora_rank", "target_modules", "lora_paths"], make_state)

    def refuse(lora_name, names):
        bad = routed_of(names) if _kt() else []
        if bad:
            raise ValueError(
                f"LoRA adapter {lora_name}: {len(bad)} tensors adapt routed experts ({bad[0]} ...), which kt-kernel "
                "serves from its own arenas under --kt-weight-path; an adapter on them cannot be applied. Merge it "
                "into the checkpoint instead.")

    def make_validate(orig):
        def validate_new_adapter(self, lora_config, lora_ref):
            if getattr(lora_config, "path", None) and os.path.isdir(lora_config.path):
                refuse(lora_ref.lora_name, adapter_names(lora_config.path))
            return orig(self, lora_config, lora_ref)

        return validate_new_adapter

    wrap(m.LoRAManager, "validate_new_adapter", ["self", "lora_config", "lora_ref"], make_validate)

    def make_tensors(orig):
        def load_lora_weights_from_tensors(self, lora_ref, tensors):
            refuse(lora_ref.lora_name, tensors)
            return orig(self, lora_ref, tensors)

        return load_lora_weights_from_tensors

    wrap(m.LoRAManager, "load_lora_weights_from_tensors", ["self", "lora_ref", "tensors"], make_tensors)

    def make_modules(orig):
        def init_lora_modules(self):
            if not _kt():
                got = orig(self)
                _configure_dsv41_lora_modules(self)
                mirror_wrapped_params(self.base_model)
                return got
            with without(self.base_model, m.FusedMoE):
                got = orig(self)
            _configure_dsv41_lora_modules(self)
            mirror_wrapped_params(self.base_model)
            return got

        return init_lora_modules

    wrap(m.LoRAManager, "init_lora_modules", ["self"], make_modules, needs=("FusedMoE", "self.base_model.named_modules"))


def _configure_dsv41_lora_modules(manager) -> None:
    """Set first_output_dim on wrapped self_attn.wqkv_a modules for 2-slice ReplicatedLinearWithLoRA."""
    cfg = getattr(manager, "base_hf_config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    q_lora_rank = getattr(cfg, "q_lora_rank", None) or 0
    if not q_lora_rank:
        return
    for layer_mods in getattr(manager, "lora_modules", ()) or ():
        for mod_name, lora_mod in layer_mods.items():
            if mod_name.endswith("self_attn.wqkv_a") and hasattr(lora_mod, "first_output_dim"):
                lora_mod.first_output_dim = int(q_lora_rank)


def mirror_wrapped_params(model) -> int:
    """Mirror extra nn.Parameter and runtime attributes from base_layer onto LoRA wrappers.

    BaseLayerWithLoRA mirrors weight and bias; mirroring any additional base_layer parameters preserves
    module.get_parameter(...) paths recorded by kt_lend before LoRAManager wraps the layers, and
    mirroring runtime attributes keeps model-specific checks (e.g. DeepSeek-V4.1 wo_b.reduce_results
    and wq_b.quant_method) working while disabling deepgemm_mxfp8_input so LoRA receives BF16 inputs.
    """
    mirrored = 0
    for mod in model.modules():
        base = getattr(mod, "base_layer", None)
        if base is None or not hasattr(base, "_parameters"):
            continue
        for pname, param in base._parameters.items():
            if param is not None and pname not in mod._parameters and not hasattr(mod, pname):
                mod._parameters[pname] = param
                mirrored += 1
        for attr in _MIRRORED_WRAPPER_ATTRS:
            if hasattr(base, attr) and not hasattr(mod, attr):
                setattr(mod, attr, getattr(base, attr))
        if hasattr(base, "deepgemm_mxfp8_input"):
            setattr(mod, "deepgemm_mxfp8_input", False)
    return mirrored


@contextlib.contextmanager
def without(model, cls):
    """model.named_modules() lists no cls while this holds (the instance attribute hides the class's method)."""
    real = model.named_modules

    def named_modules(*a, **k):
        for name, module in real(*a, **k):
            if not isinstance(module, cls):
                yield name, module

    model.__dict__["named_modules"] = named_modules
    try:
        yield
    finally:
        model.__dict__.pop("named_modules", None)


_P12_LORA_LIB = [False]  # False = uninitialized, None = unavailable, CDLL = loaded
_P12_LORA_Y_MID = {}  # (device_index, rows_a) -> static float32[8, rows_a]
_P12_LORA_MAX_M = 8


def _p12_lora_enabled() -> bool:
    return os.environ.get("KT_P12_LORA", "1") == "1"


def _load_p12_lora_lib():
    if _P12_LORA_LIB[0] is not False:
        return _P12_LORA_LIB[0]
    if not _p12_lora_enabled():
        _P12_LORA_LIB[0] = None
        return None
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    so = os.path.join(here, "tree", "srt", "layers", "quantization", "libyuzuri_p11b.so")
    if not os.path.isfile(so):
        _P12_LORA_LIB[0] = None
        return None
    try:
        lib = ctypes.CDLL(so)
        if not (hasattr(lib, "p11b_lora_shrink_bf16") and hasattr(lib, "p11b_lora_expand_add_bf16")):
            _P12_LORA_LIB[0] = None
            return None
        lib.p11b_lora_shrink_bf16.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        lib.p11b_lora_shrink_bf16.restype = None
        lib.p11b_lora_expand_add_bf16.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        lib.p11b_lora_expand_add_bf16.restype = None
        _P12_LORA_LIB[0] = lib
        return lib
    except OSError:
        _P12_LORA_LIB[0] = None
        return None


def pack_p12_bf16_matrix(W_bf16, *, by_col: bool = False, max_esc: int | None = None):
    """Pack a 2D BF16 matrix [R, C] (even C) into canonical p12-lut + CSR escape tensors on CPU.

    When by_col=False, escapes are grouped by row (for A [rows_a, K]).
    When by_col=True, escapes are grouped by column (for transposed B_T [max_r, N]).
    Returns (sm, ex, lut_pair, ptr, esc_idx, esc_val, esc_count), or None if esc_count > max_esc.
    """
    import torch

    W_cpu = W_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    R, C = W_cpu.shape
    u16 = W_cpu.view(torch.uint16).to(torch.int32)
    exp = (u16 >> 7) & 0xFF
    cnt = torch.bincount(exp.reshape(-1), minlength=256)
    top15 = cnt.topk(15).indices.tolist()
    lut_bytes = bytes(top15 + [0])
    lut_lo = int.from_bytes(lut_bytes[:8], "little", signed=True)
    lut_hi = int.from_bytes(lut_bytes[8:], "little", signed=True)

    inv = torch.full((256,), 15, dtype=torch.int32)
    for idx, e in enumerate(top15):
        inv[e] = idx
    code = inv[exp]
    sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
    ex = ((code[:, 0::2] & 0xF) | ((code[:, 1::2] & 0xF) << 4)).to(torch.uint8)
    esc_mask = code == 15
    if not by_col:
        r_idx, c_idx = esc_mask.nonzero(as_tuple=True)
        esc_count = int(r_idx.numel())
        if max_esc is not None and esc_count > max_esc:
            return None
        ptr = torch.zeros(R + 1, dtype=torch.int32)
        if esc_count:
            ptr[1:] = torch.cumsum(torch.bincount(r_idx, minlength=R), dim=0)
        esc_idx = c_idx.to(torch.int32)
        esc_val = W_cpu[r_idx, c_idx].float()
    else:
        c_idx, k_idx = esc_mask.T.nonzero(as_tuple=True)
        esc_count = int(c_idx.numel())
        if max_esc is not None and esc_count > max_esc:
            return None
        ptr = torch.zeros(C + 1, dtype=torch.int32)
        if esc_count:
            ptr[1:] = torch.cumsum(torch.bincount(c_idx, minlength=C), dim=0)
        esc_idx = k_idx.to(torch.int32)
        esc_val = W_cpu[k_idx, c_idx].float()
    lut_pair = torch.tensor([lut_lo, lut_hi], dtype=torch.int64)
    return sm, ex, lut_pair, ptr, esc_idx, esc_val, esc_count


def _maybe_park_buffers():
    if os.environ.get("YUZURI_PARK") == "1":
        try:
            from sglang.srt.layers.moe import kt_park

            return kt_park.buffers()
        except Exception:
            pass
    return contextlib.nullcontext()


def _lora_planes(slots, rows, cols, dev, prefix):
    import torch

    tiles = (cols + 511) // 512
    return {
        prefix + "_words": torch.zeros((slots, rows, (tiles + 1) // 2, 96), dtype=torch.int32, device=dev),
        prefix + "_meta": torch.zeros((slots, rows, tiles, 2), dtype=torch.int32, device=dev),
        prefix + "_masks": torch.zeros((slots, rows * ((cols + 15) // 16)), dtype=torch.int16, device=dev),
    }


def _write_lora_planes(state, slot, prefix, ex):
    """Koyori P11BPlanes pairs tiles within each row. Mask offsets span slots."""
    import numpy as np
    import torch

    rows, half = ex.shape
    tiles = (2 * half + 511) // 512
    pairs = (tiles + 1) // 2
    codes = np.zeros((rows, pairs * 1024), dtype=np.uint8)
    codes[:, :2*half:2] = ex.numpy() & 15
    codes[:, 1:2*half:2] = ex.numpy() >> 4
    lanes = codes.reshape(rows, pairs, 2, 32, 16)
    low = (lanes & 7) @ (1 << (3 * np.arange(16, dtype=np.int64)))
    a, b = low[:, :, 0], low[:, :, 1]
    words = np.concatenate((a, (a >> 32) | (b << 16), b >> 16), axis=-1).astype(np.int32)
    high = ((lanes >> 3) @ (1 << np.arange(16))).reshape(rows, -1, 32)[:, :tiles]
    flags = high != 0
    counts = flags.sum(axis=-1)
    masks = state[prefix + "_masks"][slot]
    meta = np.empty((rows, tiles, 2), dtype=np.int32)
    meta[..., 0] = flags @ (1 << np.arange(32))
    meta[..., 1] = counts.cumsum().reshape(counts.shape) - counts + slot * masks.numel()
    packed = high[flags].astype(np.int16)
    masks[:packed.size].copy_(torch.from_numpy(packed), non_blocking=True)
    state[prefix + "_words"][slot].copy_(torch.from_numpy(words), non_blocking=True)
    state[prefix + "_meta"][slot].copy_(torch.from_numpy(meta), non_blocking=True)


def _alloc_p12_lora_state(A_buf, B_buf):
    """Allocate static CUDA-graph-safe p12-lut buffers mirroring [S, rows_a, K] and [S, N, max_r]."""
    import torch

    if A_buf is None or B_buf is None or A_buf.dim() != 3 or B_buf.dim() != 3:
        return None
    if A_buf.dtype != torch.bfloat16 or B_buf.dtype != torch.bfloat16:
        return None
    if not A_buf.is_cuda or not B_buf.is_cuda:
        return None
    S, rows_a, K = A_buf.shape
    Sb, N, max_r = B_buf.shape
    if S != Sb or max_r <= 0 or (rows_a % max_r) != 0:
        return None
    n_slices = rows_a // max_r
    if n_slices not in (1, 2) or (K & 3) != 0 or (N & 3) != 0:
        return None
    dev = A_buf.device
    max_esc_a = max(256, (rows_a * K) // 64)
    max_esc_b = max(256, (max_r * N) // 64)
    with _maybe_park_buffers():
        state = {
            "S": S,
            "rows_a": rows_a,
            "K": K,
            "N": N,
            "max_r": max_r,
            "n_slices": n_slices,
            "max_esc_a": max_esc_a,
            "max_esc_b": max_esc_b,
            "a_sm": torch.zeros((S, rows_a, K), dtype=torch.uint8, device=dev),
            **_lora_planes(S, rows_a, K, dev, "a"),
            "a_lut": torch.zeros((S, 2), dtype=torch.int64, device=dev),
            "a_rp": torch.zeros((S, rows_a + 1), dtype=torch.int32, device=dev),
            "a_ec": torch.zeros((S, max_esc_a), dtype=torch.int32, device=dev),
            "a_ev": torch.zeros((S, max_esc_a), dtype=torch.float32, device=dev),
            "b_sm": torch.zeros((S, max_r, N), dtype=torch.uint8, device=dev),
            **_lora_planes(S, max_r, N, dev, "b"),
            "b_lut": torch.zeros((S, 2), dtype=torch.int64, device=dev),
            "b_cp": torch.zeros((S, N + 1), dtype=torch.int32, device=dev),
            "b_ek": torch.zeros((S, max_esc_b), dtype=torch.int32, device=dev),
            "b_ev": torch.zeros((S, max_esc_b), dtype=torch.float32, device=dev),
            "valid": [True] * S,
        }
    return state


def _pack_slot_into_p12_state(state: dict, slot: int, A_slot, B_slot) -> None:
    if state is None or slot < 0 or slot >= state["S"]:
        return
    pa = pack_p12_bf16_matrix(A_slot, by_col=False, max_esc=state["max_esc_a"])
    pb = pack_p12_bf16_matrix(B_slot.transpose(0, 1).contiguous(), by_col=True, max_esc=state["max_esc_b"])
    if pa is None or pb is None:
        state["valid"][slot] = False
        return
    a_sm, a_ex, a_lut, a_rp, a_ec, a_ev, a_cnt = pa
    b_sm, b_ex, b_lut, b_cp, b_ek, b_ev, b_cnt = pb
    state["a_sm"][slot].copy_(a_sm, non_blocking=True)
    _write_lora_planes(state, slot, "a", a_ex)
    state["a_lut"][slot].copy_(a_lut, non_blocking=True)
    state["a_rp"][slot].copy_(a_rp, non_blocking=True)
    if a_cnt:
        state["a_ec"][slot, :a_cnt].copy_(a_ec, non_blocking=True)
        state["a_ev"][slot, :a_cnt].copy_(a_ev, non_blocking=True)
    state["b_sm"][slot].copy_(b_sm, non_blocking=True)
    _write_lora_planes(state, slot, "b", b_ex)
    state["b_lut"][slot].copy_(b_lut, non_blocking=True)
    state["b_cp"][slot].copy_(b_cp, non_blocking=True)
    if b_cnt:
        state["b_ek"][slot, :b_cnt].copy_(b_ek, non_blocking=True)
        state["b_ev"][slot, :b_cnt].copy_(b_ev, non_blocking=True)
    state["valid"][slot] = True


def _run_p12_lora_decode(layer, base_output, x, first_output_dim: int):
    """Run p12-lut LoRA shrink + expand-add in-place for M <= 8 decode batches (CUDA-graph safe)."""
    import torch

    state = getattr(layer, "_yuzuri_p12_lora", None)
    if state is None or not all(state["valid"]):
        return None
    if (
        not isinstance(x, torch.Tensor)
        or not isinstance(base_output, torch.Tensor)
        or x.dim() != 2
        or base_output.dim() != 2
        or x.dtype != torch.bfloat16
        or base_output.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not base_output.is_contiguous()
    ):
        return None
    M = x.shape[0]
    if M <= 0 or M > _P12_LORA_MAX_M or x.shape[1] != state["K"] or base_output.shape[1] != state["N"]:
        return None
    if (first_output_dim & 3) != 0:
        return None
    bi = layer.lora_backend.get_batch_info()
    if bi is None:
        return None
    wi = getattr(bi, "req_weight_indices", None)
    if wi is None or getattr(bi, "bs", 0) != M:
        return None
    lib = _load_p12_lora_lib()
    if lib is None:
        return None

    key = (x.device.index, state["rows_a"])
    y_mid = _P12_LORA_Y_MID.get(key)
    if y_mid is None:
        with _maybe_park_buffers():
            y_mid = torch.zeros((_P12_LORA_MAX_M, state["rows_a"]), dtype=torch.float32, device=x.device)
        _P12_LORA_Y_MID[key] = y_mid

    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.p11b_lora_shrink_bf16(
        x.data_ptr(),
        state["a_sm"].data_ptr(),
        state["a_words"].data_ptr(),
        state["a_meta"].data_ptr(),
        state["a_masks"].data_ptr(),
        state["a_lut"].data_ptr(),
        state["a_rp"].data_ptr(),
        state["a_ec"].data_ptr(),
        state["a_ev"].data_ptr(),
        wi.data_ptr(),
        bi.lora_ranks.data_ptr(),
        y_mid.data_ptr(),
        M,
        state["rows_a"],
        state["K"],
        state["max_r"],
        state["max_esc_a"],
        stream,
    )
    lib.p11b_lora_expand_add_bf16(
        y_mid.data_ptr(),
        state["b_sm"].data_ptr(),
        state["b_words"].data_ptr(),
        state["b_meta"].data_ptr(),
        state["b_masks"].data_ptr(),
        state["b_lut"].data_ptr(),
        state["b_cp"].data_ptr(),
        state["b_ek"].data_ptr(),
        state["b_ev"].data_ptr(),
        wi.data_ptr(),
        bi.lora_ranks.data_ptr(),
        bi.scalings.data_ptr(),
        base_output.data_ptr(),
        M,
        state["N"],
        state["rows_a"],
        state["max_r"],
        first_output_dim,
        state["max_esc_b"],
        stream,
    )
    return base_output


def _install_pool(m):
    def make(orig):
        def _has_moe_module(base_model):
            return False if _kt() else orig(base_model)

        return _has_moe_module

    wrap(m.LoRAMemoryPool, "_has_moe_module", ["base_model"], make)

    def make_load(orig):
        def load_lora_weight_to_buffer(
            self,
            uid,
            buffer_id,
            lora_adapter,
            lora_modules,
            lora_embed_tokens_module,
            lora_lm_head_module,
        ):
            got = orig(
                self,
                uid,
                buffer_id,
                lora_adapter,
                lora_modules,
                lora_embed_tokens_module,
                lora_lm_head_module,
            )
            if uid is not None and _load_p12_lora_lib() is not None and lora_modules:
                for layer_mods in lora_modules:
                    for lora_mod in layer_mods.values():
                        state = getattr(lora_mod, "_yuzuri_p12_lora", None)
                        if state is None:
                            continue
                        _pack_slot_into_p12_state(state, buffer_id, lora_mod.A_buffer[buffer_id], lora_mod.B_buffer[buffer_id])
            return got

        return load_lora_weight_to_buffer

    if hasattr(m.LoRAMemoryPool, "load_lora_weight_to_buffer"):
        wrap(
            m.LoRAMemoryPool,
            "load_lora_weight_to_buffer",
            [
                "self",
                "uid",
                "buffer_id",
                "lora_adapter",
                "lora_modules",
                "lora_embed_tokens_module",
                "lora_lm_head_module",
            ],
            make_load,
        )


def _install_layers(m):
    def _wrap_layer(cls_name: str, first_dim_fn):
        cls = getattr(m, cls_name, None)
        if cls is None:
            return

        def make_set(orig):
            def set_lora_info(self, A_buffer, B_buffer):
                got = orig(self, A_buffer, B_buffer)
                if _load_p12_lora_lib() is not None:
                    self._yuzuri_p12_lora = _alloc_p12_lora_state(A_buffer, B_buffer)
                return got

            return set_lora_info

        def make_apply(orig):
            def apply_lora(self, base_output, x):
                got = _run_p12_lora_decode(self, base_output, x, first_dim_fn(self))
                if got is not None:
                    return got
                return orig(self, base_output, x)

            return apply_lora

        wrap(cls, "set_lora_info", ["self", "A_buffer", "B_buffer"], make_set)
        wrap(cls, "apply_lora", ["self", "base_output", "x"], make_apply)

    _wrap_layer("ReplicatedLinearWithLoRA", lambda self: int(getattr(self, "first_output_dim", 0) or 0))
    _wrap_layer("ColumnParallelLinearWithLoRA", lambda self: 0)
    _wrap_layer(
        "MergedColumnParallelLinearWithLoRA",
        lambda self: int(self.base_layer.output_partition_sizes[0]) if self._get_lora_n_slices() == 2 else 0,
    )
    _wrap_layer("RowParallelLinearWithLoRA", lambda self: 0)


def _install_dsv4_tail(m):
    cls = getattr(m, "DeepseekV4AttnBackend", None)
    if cls is None or not hasattr(cls, "enter_late_layer_tail"):
        return

    def make_enter(orig):
        def enter_late_layer_tail(self, forward_batch):
            saved = orig(self, forward_batch)
            tail_meta = getattr(self, "tail_forward_metadata", None)
            tail = getattr(tail_meta, "late_layer_tail", None) if tail_meta is not None else None
            lora_saved = rebind_lora_for_late_layer_tail(_ACTIVE_LORA_MANAGER[0], forward_batch, tail)
            stack = getattr(self, "_yuzuri_lora_tail_stack", None)
            if stack is None:
                stack = []
                self._yuzuri_lora_tail_stack = stack
            stack.append(lora_saved)
            return saved

        return enter_late_layer_tail

    def make_exit(orig):
        def exit_late_layer_tail(self, saved, forward_batch):
            stack = getattr(self, "_yuzuri_lora_tail_stack", None)
            if stack:
                restore_lora_batch_info(_ACTIVE_LORA_MANAGER[0], stack.pop())
            return orig(self, saved, forward_batch)

        return exit_late_layer_tail

    wrap(cls, "enter_late_layer_tail", ["self", "forward_batch"], make_enter)
    wrap(cls, "exit_late_layer_tail", ["self", "saved", "forward_batch"], make_exit)


after_import("sglang.srt.lora.lora_config", _install_config)
after_import("sglang.srt.lora.utils", _install_utils)
after_import("sglang.srt.lora.lora", _install_lora)
after_import("sglang.srt.lora.lora_manager", _install_manager)
after_import("sglang.srt.lora.mem_pool", _install_pool)
after_import("sglang.srt.lora.layers", _install_layers)
after_import("sglang.srt.layers.attention.deepseek_v4_backend", _install_dsv4_tail)
