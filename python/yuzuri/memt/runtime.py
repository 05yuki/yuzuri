"""SGLang GPU runtime bridge for memt-v2 (36-GDN int8 + 12-QSA sparse pre-RoPE int8).

Provides:
  1. Exact pre-RoPE <-> rotated Memory Prefix conversion (rotate_qsa_pre_rope_for_prefix &
     exact inverse unrotate_qsa_from_prefix) for both QSA K and pooled bk_pre.
  2. Read-only mount into SGLang's QSATokenToKVPool + MambaPool + ShortConvPool + NGramPool
     with skip_radix_cache_insert=True isolation and deterministic lease cleanup.
  3. Live SGLang chunked commit pipeline (CommitSession):
     - begin -> stage_chunk -> SGLang live prefill (kt-kernel/NVFP4/BF16/p12) ->
       capture_finished_commit_req (before KV/Mamba release) -> evict_qsa_layer_state_v2 ->
       finish (TP shard gather + atomic save_memt_v2_snapshot).
"""

from __future__ import annotations

from array import array
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from yuzuri.memt.format import (
    DEFAULT_ARCH_SIGNATURE,
    DSV41_ARCH_SIGNATURE,
    DSV41_BLOCK_SIZE,
    DSV41_COMPRESS_RATIOS,
    DSV41_EOS_TOKEN_ID,
    DSV41_KV_SOURCE_LAYERS,
    Dsv41LayerState,
    MHALayerState,
    FLAG_PIN_EVENT,
    FLAG_PIN_PERMANENT,
    FLASH_NEXT_EOS_TOKEN_ID,
    FLASH_NEXT_QSA_BLOCK_SIZE,
    MemtError,
    MemtV2Meta,
    QSALayerState,
    QSASparseBudget,
    assert_no_runtime_markers,
    assert_valid_chapter_id,
    assert_valid_project_id,
    evict_dsv41_layer_state_v2,
    evict_qsa_layer_state_v2,
    manifest_sparse_kv_meta,
    merge_tp_gdn_shards,
    merge_tp_qsa_shards,
    normalize_pinned_terms,
    save_dsv41_memt_v2_snapshot,
    save_memt_v2_snapshot,
    sha256_bytes,
    slice_gdn_for_tp_rank,
    slice_qsa_for_tp_rank,
)
from yuzuri.memt.backends import MemtBackend, _shared_block_scores, resolve_memt_backend
from yuzuri.memt.store import MemtSnapshotStore

logger = logging.getLogger(__name__)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_to_key(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embedding to a single key tensor [..., M, D] using cos/sin [..., M, D_rot].

    Supports partial RoPE (D_rot <= D) exactly as Qwen4Exp / Flash-Next applies it.
    Pass -sin for the exact orthogonal inverse rotation.
    """
    d_rot = cos.shape[-1]
    if d_rot == k.shape[-1]:
        return (k * cos) + (rotate_half(k) * sin)
    k_rot = k[..., :d_rot]
    k_pass = k[..., d_rot:]
    rotated = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([rotated, k_pass], dim=-1)


def _apply_qsa_rope_pair(
    k: torch.Tensor,
    bk: torch.Tensor,
    rotary_emb_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    *,
    block_size: int = FLASH_NEXT_QSA_BLOCK_SIZE,
    offset: int = 0,
    inverse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M = int(k.shape[2])
    nb = int(bk.shape[1])
    assert M == nb * block_size, f"Expected M={nb * block_size}, got {M}"
    if M == 0:
        return k, bk

    dev = k.device
    pos_tok = torch.arange(offset, offset + M, device=dev, dtype=torch.long)
    cos_tok, sin_tok = rotary_emb_fn(k, pos_tok)
    cos_tok = cos_tok.to(device=dev, dtype=k.dtype)
    sin_tok = sin_tok.to(device=dev, dtype=k.dtype)
    if inverse:
        sin_tok = -sin_tok
    while cos_tok.ndim < 4:
        cos_tok = cos_tok.unsqueeze(0)
        sin_tok = sin_tok.unsqueeze(0)
    k_out = apply_rope_to_key(k, cos_tok, sin_tok)

    pos_blk = torch.arange(offset, offset + M, block_size, device=dev, dtype=torch.long)
    cos_blk, sin_blk = rotary_emb_fn(bk, pos_blk)
    cos_blk = cos_blk.to(device=bk.device, dtype=bk.dtype)
    sin_blk = sin_blk.to(device=bk.device, dtype=bk.dtype)
    if inverse:
        sin_blk = -sin_blk
    if cos_blk.shape[-1] > bk.shape[-1]:
        cos_blk = cos_blk[..., : bk.shape[-1]]
        sin_blk = sin_blk[..., : bk.shape[-1]]
    while cos_blk.ndim < 3:
        cos_blk = cos_blk.unsqueeze(0)
        sin_blk = sin_blk.unsqueeze(0)
    bk_out = apply_rope_to_key(bk, cos_blk, sin_blk)
    return k_out.contiguous(), bk_out.contiguous()


def rotate_qsa_pre_rope_for_prefix(
    k_pre: torch.Tensor,
    bk_pre: torch.Tensor,
    rotary_emb_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    *,
    block_size: int = FLASH_NEXT_QSA_BLOCK_SIZE,
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate pre-RoPE QSA K [L, H_kv, M, D] and pooled bk_pre [L, NB, d_ix] to offset..offset+M-1."""
    return _apply_qsa_rope_pair(k_pre, bk_pre, rotary_emb_fn, block_size=block_size, offset=offset, inverse=False)


def unrotate_qsa_from_prefix(
    k_rot: torch.Tensor,
    bk_rot: torch.Tensor,
    rotary_emb_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    *,
    block_size: int = FLASH_NEXT_QSA_BLOCK_SIZE,
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact orthogonal inverse RoPE: recover pre-RoPE K and bk_pre from SGLang QSATokenToKVPool."""
    return _apply_qsa_rope_pair(k_rot, bk_rot, rotary_emb_fn, block_size=block_size, offset=offset, inverse=True)


def _get_qsa_layer_ids(kv_pool: Any) -> List[int]:
    """Return ordered global layer_ids of all QSA full-attention layers from SGLang's HybridLinearKVPool/QSATokenToKVPool."""
    mapping = getattr(kv_pool, "full_attention_layer_id_mapping", None)
    if isinstance(mapping, dict) and mapping:
        return [int(k) for k, _ in sorted(mapping.items(), key=lambda kv: int(kv[1]))]
    ids = getattr(kv_pool, "full_attention_layer_ids", None)
    if ids:
        return [int(x) for x in ids]
    raise MemtError(
        500,
        "missing_qsa_layer_ids",
        f"KV pool {type(kv_pool).__name__} exposes neither full_attention_layer_id_mapping nor full_attention_layer_ids.",
    )


def _find_model_layers(model: Any) -> Optional[Sequence[Any]]:
    """Locate decoder layers list across Qwen4ExpForConditionalGeneration / CausalLM / VLModel wrappers."""
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
    ]
    for obj in candidates:
        layers = getattr(obj, "layers", None)
        if layers is not None and len(layers) > 0:
            return layers
    return None


def build_sglang_rotary_adapter(model: Any) -> Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Extract a uniform (ref, pos_1d) -> (cos, sin) callable from SGLang's Qwen4Exp model."""
    layers = _find_model_layers(model)
    rope = None
    if layers is not None:
        for ly in layers:
            for cand in (
                getattr(ly, "rotary_emb", None),
                getattr(getattr(ly, "self_attn", None), "rotary_emb", None),
                getattr(getattr(ly, "indexer", None), "rotary_emb", None),
            ):
                if cand is not None:
                    rope = cand
                    break
            if rope is not None:
                break
    if rope is None:
        for obj in (model, getattr(model, "model", None), getattr(model, "language_model", None)):
            if obj is not None and getattr(obj, "rotary_emb", None) is not None:
                rope = obj.rotary_emb
                break
    if rope is None and hasattr(model, "modules"):
        for mod in model.modules():
            if getattr(mod, "cos_sin_cache", None) is not None and hasattr(mod, "rotary_dim"):
                rope = mod
                break
    if rope is None:
        raise MemtError(500, "missing_rotary_emb", "Could not locate rotary_emb on loaded model.")

    def _adapter(ref: torch.Tensor, pos_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(rope, "cos_sin_cache", None)
        if cache is not None:
            cs = cache.to(device=ref.device)[pos_1d.to(device=ref.device)]
            half = cs.shape[-1] // 2
            c, s = cs[..., :half], cs[..., half:]
            return torch.cat([c, c], dim=-1).to(ref.dtype), torch.cat([s, s], dim=-1).to(ref.dtype)
        pos3 = pos_1d.to(device=ref.device).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = rope(ref, pos3)
        return cos.squeeze(0).squeeze(0), sin.squeeze(0).squeeze(0)

    return _adapter


def find_pinned_block_hits(
    token_ids: Sequence[int],
    tokenizer: Any,
    normalized_pinned: Sequence[Dict[str, str]],
    *,
    global_token_offset: int = 0,
    block_size: int = FLASH_NEXT_QSA_BLOCK_SIZE,
    per_term_cap: int = 2,
) -> Dict[int, Tuple[str, str]]:
    """Return deterministic {orig_block_start: (term, tier)} for pinned_terms in token_ids."""
    n_blocks = len(token_ids) // block_size
    if n_blocks == 0 or not normalized_pinned:
        return {}
    ids_list = list(token_ids)
    hits: Dict[int, Tuple[str, str]] = {}
    for entry in normalized_pinned:
        term = entry["term"]
        tier = entry["tier"]
        pat = tokenizer.encode(term, add_special_tokens=False)
        m = len(pat)
        if m == 0:
            continue
        occ_blocks: List[int] = []
        for pos in range(0, len(ids_list) - m + 1):
            if ids_list[pos : pos + m] == pat:
                b = pos // block_size
                if b < n_blocks and (not occ_blocks or occ_blocks[-1] != b):
                    occ_blocks.append(b)
        if not occ_blocks:
            continue
        if len(occ_blocks) <= per_term_cap:
            picked = occ_blocks
        elif per_term_cap == 1:
            picked = [occ_blocks[0]]
        else:
            picked = [occ_blocks[0], occ_blocks[-1]]
        for b in picked:
            g_start = global_token_offset + b * block_size
            prev = hits.get(g_start)
            if prev is None or (prev[1] == "event" and tier == "permanent"):
                hits[g_start] = (term, tier)
    return hits


def _reconstruct_pin_terms_from_snapshot(
    manifest: Dict[str, Any],
    qsa_state: Dict[str, torch.Tensor],
    layer_idx: int,
    nb: int,
) -> Tuple[torch.Tensor, List[str]]:
    """Reconstruct per-block flags and term strings from a loaded memt-v2 snapshot."""
    flags_t = qsa_state.get("qsa.block_flags")
    if flags_t is None:
        flags = torch.zeros(nb, dtype=torch.uint8)
    else:
        flags = flags_t[layer_idx].clone() if flags_t.ndim == 2 else flags_t.clone()

    pinned_list = manifest.get("qsa_sparse_kv", {}).get("pinned_terms") or []
    idx_t = qsa_state.get("qsa.block_pin_term_idx")
    pin_terms = [""] * nb
    if idx_t is not None and pinned_list:
        row = idx_t[layer_idx].tolist() if idx_t.ndim == 2 else idx_t.tolist()
        for i, ti in enumerate(row[:nb]):
            if 0 <= int(ti) < len(pinned_list):
                pin_terms[i] = str(pinned_list[int(ti)]["term"])
    return flags, pin_terms


def _resolve_layer_attn(layer: Any) -> Any:
    """Return the attention module owning compressor / indexer / freqs_cis on a decoder layer."""
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(layer, attr, None)
        if sub is not None:
            return sub
    return layer


def _iter_attn_backends(runner: Any) -> List[Any]:
    """Collect active attention backend(s) from runner (handles wrapper backends)."""
    out: List[Any] = []
    seen: set[int] = set()
    root = getattr(runner, "attn_backend", None)
    stack = [root] if root is not None else []
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append(obj)
        for attr in ("prefill_attn_backend", "decode_attn_backend", "attn_backend", "backend", "inner"):
            sub = getattr(obj, attr, None)
            if sub is not None and id(sub) not in seen:
                stack.append(sub)
    return out


def _derive_eos_token_id(runner: Any, fallback: int) -> int:
    """Derive EOS token ID from loaded model config instead of hardcoding."""
    if runner is not None:
        mc = getattr(runner, "model_config", None)
        for cfg in (
            getattr(mc, "hf_config", None),
            getattr(mc, "hf_text_config", None),
        ):
            eos = getattr(cfg, "eos_token_id", None)
            if isinstance(eos, (list, tuple)) and eos:
                return int(eos[0])
            if isinstance(eos, int):
                return int(eos)
    return int(fallback)


def detect_memt_backend_kind(runner: Any) -> str:
    """Auto-detect MEMT backend family by introspecting the live KV pool structure."""
    if runner is None:
        return "qsa_gdn"
    kv_pool = getattr(runner, "token_to_kv_pool", None)
    if kv_pool is not None and hasattr(kv_pool, "kv_pools") and hasattr(kv_pool, "index_pools"):
        return "dsv4_compressed_mla"
    req_pool = getattr(runner, "req_to_token_pool", None)
    if req_pool is not None and getattr(req_pool, "mamba_pool", None) is not None:
        return "qsa_gdn"
    mc = getattr(runner, "model_config", None)
    cfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
    if getattr(cfg, "kv_source_layer_ids", None):
        return "dsv4_compressed_mla"
    if kv_pool is not None and hasattr(kv_pool, "k_buffer") and hasattr(kv_pool, "v_buffer"):
        return "mha_gqa"
    return "qsa_gdn"


def _is_dsv41_runner(runner: Any) -> bool:
    return detect_memt_backend_kind(runner) == "dsv4_compressed_mla"


def _dsv41_kv_source_spec(runner: Any) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Derive (kv_source_layer_ids, compress_ratios) directly from live KV pool / config."""
    if runner is not None:
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        sbr = getattr(kv_pool, "sources_by_ratio", None) if kv_pool is not None else None
        if isinstance(sbr, dict) and sbr:
            pairs: List[Tuple[int, int]] = []
            for ratio, lids in sbr.items():
                for lid in lids:
                    pairs.append((int(lid), int(ratio)))
            if pairs:
                pairs.sort(key=lambda x: x[0])
                return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)
        mc = getattr(runner, "model_config", None)
        cfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
        src_cfg = getattr(cfg, "kv_source_layer_ids", None)
        all_ratios = getattr(cfg, "compress_ratios", None)
        if src_cfg and all_ratios:
            src_ids = tuple(int(x) for x in src_cfg)
            ratios = tuple(int(all_ratios[lid]) for lid in src_ids)
            return src_ids, ratios
    return DSV41_KV_SOURCE_LAYERS, DSV41_COMPRESS_RATIOS


def _derive_dsv41_arch_signature(runner: Any) -> str:
    """Derive compressed-MLA arch_signature from live config and KV pool structure."""
    mc = getattr(runner, "model_config", None) if runner is not None else None
    cfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
    if cfg is None:
        return DSV41_ARCH_SIGNATURE
    mt = str(getattr(cfg, "model_type", "deepseek_v41_text") or "deepseek_v41_text")
    n_layers = int(getattr(cfg, "num_hidden_layers", 40))
    src_ids, ratios = _dsv41_kv_source_spec(runner)
    d_lat = int(getattr(cfg, "head_dim", 512))
    r_dim = int(getattr(cfg, "qk_rope_head_dim", 64))
    # Summarize ratio counts in order of first appearance (e.g. c2x3_c1x1)
    counts: Dict[int, int] = {}
    for r in ratios:
        counts[r] = counts.get(r, 0) + 1
    ratio_tag = "_".join(f"c{r}x{cnt}" for r, cnt in counts.items())
    return f"{mt}:L{n_layers}:kvsrc{len(src_ids)}:d{d_lat}:r{r_dim}:{ratio_tag}" 


def _reconstruct_dsv41_layers_from_snapshot(
    manifest: Dict[str, Any],
    dsv41_state: Dict[str, torch.Tensor],
) -> List[Dsv41LayerState]:
    meta_d = manifest.get("dsv41_sparse_kv") or {}
    lids = [int(x) for x in meta_d["kv_source_layers"]]
    ratios = [int(x) for x in meta_d["compress_ratios"]]
    pinned_list = meta_d.get("pinned_terms") or []
    out: List[Dsv41LayerState] = []
    for lid, ratio in zip(lids, ratios):
        pfx = f"dsv41.l{lid}"
        lat = dsv41_state[f"{pfx}.latent_pre"].clone()
        pos = dsv41_state[f"{pfx}.block_orig_pos"].clone()
        sc = dsv41_state[f"{pfx}.block_scores"].clone()
        fl = dsv41_state[f"{pfx}.block_flags"].clone()
        idx_t = dsv41_state.get(f"{pfx}.block_pin_term_idx")
        nb = int(pos.numel())
        pin_terms: List[Optional[str]] = [None] * nb
        if idx_t is not None and pinned_list:
            for i, ti in enumerate(idx_t.tolist()[:nb]):
                if 0 <= int(ti) < len(pinned_list):
                    pin_terms[i] = str(pinned_list[int(ti)]["term"])
        out.append(
            Dsv41LayerState(
                layer_id=lid,
                compress_ratio=ratio,
                latent_pre=lat,
                orig_block_starts=pos,
                scores=sc,
                flags=fl,
                pin_terms=pin_terms,
            )
        )
    return out


@dataclass
class MountedRequestLease:
    """Tracks GPU pool slots leased to a mounted read-only memt-v2 request so they release cleanly."""

    rid: str
    snapshot_path: str
    snapshot_sha256: str
    adapter_sha256: str
    prefix_tokens: int
    kv_slots: Optional[torch.Tensor] = None
    mamba_slot: Optional[int] = None
    owned_by_req_kv: bool = False


@dataclass
class CommitSession:
    """Per-rank in-memory accumulator across 4K chunks of a single POST /v1/memory/commit."""

    session_id: str
    project_id: str
    chapter_id: str
    out_key: str
    out_dir: Path
    base_model_id: str
    base_model_config_sha256: str
    source_final_sha256: str
    arch_signature: str
    weight_quant_mode: str
    chunk_size: int
    parent_snapshot_sha256: Optional[str]
    normalized_pinned: List[Dict[str, str]]
    pinned_terms_sha256: str
    budget: QSASparseBudget
    started_at: float = field(default_factory=time.perf_counter)
    # Carried per-rank TP-sharded states on CPU
    gdn_temporal_local: Optional[torch.Tensor] = None  # [L_gdn, H_local, dv, dk] float32
    gdn_conv_local: Optional[torch.Tensor] = None  # [L_gdn, C_local, 3] bfloat16
    ple_short_conv: Optional[torch.Tensor] = None  # [1, 10240, 9] bfloat16
    ple_ngram_context: Optional[torch.Tensor] = None  # [2] int64
    qsa_layers: Optional[List[QSALayerState]] = None  # len = L_qsa
    global_cursor: int = 0
    committed_tokens: int = 0
    # Active chunk capture bookkeeping
    active_rid: Optional[str] = None
    active_chunk_len: int = 0
    active_prefix_len: int = 0
    active_pin_hits: Dict[int, Tuple[str, str]] = field(default_factory=dict)
    captured_indexer_hits: Dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_hook_handles: List[Any] = field(default_factory=list)
    # DeepSeek-V4.1-Flash specific commit state
    is_dsv41: bool = False
    backend: Optional[MemtBackend] = None
    dsv41_layers: Optional[List[Dsv41LayerState]] = None
    mha_layers: Optional[List[MHALayerState]] = None
    captured_dsv41_latents: Dict[int, Dict[int, torch.Tensor]] = field(default_factory=dict)
    captured_dsv41_scores: Dict[int, torch.Tensor] = field(default_factory=dict)
    saved_fused_flags: List[Tuple[Any, bool]] = field(default_factory=list)
    saved_write_group: Optional[Tuple[Any, Any]] = None
    saved_topk_prefill: Optional[Tuple[Any, Any]] = None


class MemtRuntimeController:
    """Holds per-rank SGLang runner/scheduler handles, mounted leases, and active commit sessions."""

    def __init__(self, store: Optional[MemtSnapshotStore] = None):
        self.store = store or MemtSnapshotStore()
        self.model_runner: Any = None
        self.draft_runner: Any = None
        self.scheduler: Any = None
        self.staged_mounts: Dict[str, Dict[str, Any]] = {}  # rid -> mount descriptor
        self.active_leases: Dict[str, MountedRequestLease] = {}  # rid -> lease
        self.commit_sessions: Dict[str, CommitSession] = {}  # session_id -> CommitSession
        self.rid_to_commit_session: Dict[str, str] = {}  # commit_rid -> session_id

    def attach_runner(self, model_runner: Any) -> None:
        if getattr(model_runner, "is_draft_worker", False):
            self.draft_runner = model_runner
            return
        self.model_runner = model_runner

    def attach_scheduler(self, scheduler: Any) -> None:
        self.scheduler = scheduler

    def tp_rank_and_size(self) -> Tuple[int, int]:
        r = self.model_runner
        if r is not None:
            r_rank = getattr(r, "tp_rank", None)
            r_size = getattr(r, "tp_size", None)
            if isinstance(r_rank, int) and isinstance(r_size, int) and r_size >= 1:
                return r_rank, r_size
        s = self.scheduler
        if s is not None:
            s_rank = getattr(s, "tp_rank", None)
            s_size = getattr(s, "tp_size", None)
            if isinstance(s_rank, int) and isinstance(s_size, int) and s_size >= 1:
                return s_rank, s_size
        try:
            from sglang.srt.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
        except Exception:
            return 0, 1

    def _model_dtype(self) -> torch.dtype:
        r = self.model_runner
        dt = getattr(getattr(r, "token_to_kv_pool", None), "dtype", torch.bfloat16) if r is not None else torch.bfloat16
        return dt if dt in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16

    def backend(self) -> MemtBackend:
        return resolve_memt_backend(self.model_runner)

    def model_arch_signature(self) -> str:
        r = self.model_runner
        if r is None:
            return DEFAULT_ARCH_SIGNATURE
        return self.backend().derive_arch_signature(r)

    def active_adapter_sha256(self) -> str:
        return "none"

    def _base_model_metadata(self) -> Tuple[str, str, str]:
        r = self.model_runner
        if r is None:
            return "qwen38-flash-next-uncensored", "0" * 64, "nvfp4-w4a4"
        mc = getattr(r, "model_config", None)
        model_path = str(getattr(mc, "model_path", "qwen38-flash-next-uncensored"))
        base_id = Path(model_path).name or "qwen38-flash-next-uncensored"
        cfg_file = Path(model_path) / "config.json"
        cfg_sha = sha256_bytes(cfg_file.read_bytes()) if cfg_file.is_file() else sha256_bytes(base_id.encode("utf-8"))
        qmode = self.backend().derive_quant_mode(r, base_id)
        return base_id, cfg_sha, qmode

    # -----------------------------------------------------------------------
    # Read-only mount path (/v1/chat/completions)
    # -----------------------------------------------------------------------
    def stage_mount(self, rid: str, snapshot_path: str, snapshot_sha256: str) -> Dict[str, Any]:
        _, manifest = self.store.verify_for_mount(
            snapshot_path,
            expected_sha256=snapshot_sha256,
            expected_arch_signature=self.model_arch_signature(),
            expected_adapter_sha256=self.active_adapter_sha256(),
        )
        prefix_tokens = int(manifest_sparse_kv_meta(manifest)["kept_tokens"])
        info = {
            "rid": rid,
            "snapshot_path": snapshot_path,
            "snapshot_sha256": snapshot_sha256,
            "adapter_sha256": manifest.get("memt_adapter_sha256", "none"),
            "prefix_tokens": prefix_tokens,
        }
        self.staged_mounts[rid] = info
        return info

    def confirm_mount(self, rid: str) -> Dict[str, str]:
        if rid not in self.active_leases:
            raise MemtError(502, "mount_not_applied", "The scheduler did not mount the requested snapshot.")
        return {"mounted": rid}

    def release_mount(self, rid: str) -> None:
        self.staged_mounts.pop(rid, None)
        lease = self.active_leases.pop(rid, None)
        if lease is None or self.model_runner is None:
            return
        if lease.owned_by_req_kv:
            # SGLang's release_kv_cache owns and frees [0, owned_kv_len), req_pool_idx, and mamba_pool_idx.
            return
        try:
            alloc = getattr(self.model_runner, "token_to_kv_pool_allocator", None)
            if lease.kv_slots is not None and alloc is not None and hasattr(alloc, "free"):
                alloc.free(lease.kv_slots)
            req_pool = getattr(self.model_runner, "req_to_token_pool", None)
            mamba_alloc = getattr(req_pool, "mamba_allocator", None) if req_pool is not None else None
            if lease.mamba_slot is not None and mamba_alloc is not None and hasattr(mamba_alloc, "free"):
                mamba_alloc.free(torch.tensor([lease.mamba_slot], dtype=torch.int64, device=self.model_runner.device))
        except Exception as exc:
            logger.warning("yuzuri.memt: lease cleanup warning for rid=%s: %s", rid, exc)

    def _inject_state_into_pools(
        self,
        *,
        rid: str,
        req: Any,
        t_slice: Optional[torch.Tensor],
        conv_slice: Optional[torch.Tensor],
        ple_short_conv: Optional[torch.Tensor],
        ple_ngram_context: Optional[torch.Tensor],
        k_pre_local: Optional[torch.Tensor],
        v_local: Optional[torch.Tensor],
        bk_pre: Optional[torch.Tensor],
        block_size: int,
        snapshot_path: str,
        snapshot_sha256: str,
        adapter_sha256: str,
    ) -> MountedRequestLease:
        runner = self.model_runner
        if runner is None:
            raise MemtError(500, "runner_not_attached", "ModelRunner not attached to MemtRuntimeController.")
        kv_pool = runner.token_to_kv_pool
        req_pool = runner.req_to_token_pool
        alloc = runner.token_to_kv_pool_allocator
        device = runner.device

        kv_slots: Optional[torch.Tensor] = None
        raw_kv_slots: Optional[torch.Tensor] = None
        M = 0
        if k_pre_local is not None and v_local is not None and bk_pre is not None and int(k_pre_local.shape[2]) > 0:
            M = int(k_pre_local.shape[2])
            rotary_fn = build_sglang_rotary_adapter(runner.model)
            k_rot, bk_rot = rotate_qsa_pre_rope_for_prefix(
                k_pre_local.to(device), bk_pre.to(device), rotary_fn, block_size=block_size, offset=0
            )
            v_dev = v_local.to(device)
            page_size = int(getattr(alloc, "page_size", 1) or 1)
            alloc_size = ((M + page_size - 1) // page_size) * page_size if page_size > 1 else M
            raw_kv_slots = alloc.alloc(alloc_size)
            if raw_kv_slots is None or int(raw_kv_slots.numel()) < M:
                if raw_kv_slots is not None and hasattr(alloc, "free"):
                    alloc.free(raw_kv_slots)
                raise MemtError(503, "kv_pool_exhausted", f"Insufficient KV pool slots for memt prefix M={M} (alloc={alloc_size}).")
            kv_slots = raw_kv_slots[:M]
            qsa_layer_ids = _get_qsa_layer_ids(kv_pool)
            assert len(qsa_layer_ids) == int(k_rot.shape[0]), (
                f"QSA layer count mismatch: pool={len(qsa_layer_ids)} vs state={k_rot.shape[0]}"
            )
            comp_loc = (kv_slots[::block_size] // block_size).to(torch.int64)
            for li, layer_id in enumerate(qsa_layer_ids):
                k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)
                k_buf[kv_slots] = k_rot[li].transpose(0, 1).to(k_buf.dtype)
                v_buf[kv_slots] = v_dev[li].transpose(0, 1).to(v_buf.dtype)
                if hasattr(kv_pool, "set_qsa_compressed_k_buffer"):
                    kv_pool.set_qsa_compressed_k_buffer(layer_id, comp_loc, bk_rot[li].unsqueeze(1))
            if self.draft_runner is not None:
                d_pool = getattr(self.draft_runner, "token_to_kv_pool", None)
                if d_pool is not None:
                    for d_lid in _get_qsa_layer_ids(d_pool):
                        dk_buf, dv_buf = d_pool.get_kv_buffer(d_lid)
                        dk_buf[kv_slots] = 0
                        dv_buf[kv_slots] = 0
                        if hasattr(d_pool, "set_qsa_compressed_k_buffer"):
                            d_zero_bk = torch.zeros(
                                (int(comp_loc.numel()), 1, int(dk_buf.shape[-2]), int(dk_buf.shape[-1])),
                                dtype=dk_buf.dtype,
                                device=dk_buf.device,
                            )
                            try:
                                d_pool.set_qsa_compressed_k_buffer(d_lid, comp_loc, d_zero_bk)
                            except Exception:
                                pass

        mamba_slot: Optional[int] = None
        owned_by_req_kv = False
        if t_slice is not None and conv_slice is not None:
            mamba_pool = req_pool.mamba_pool
            mamba_alloc = req_pool.mamba_allocator
            mamba_idx_t = mamba_alloc.alloc(1)
            if mamba_idx_t is None:
                if raw_kv_slots is not None:
                    alloc.free(raw_kv_slots)
                raise MemtError(503, "mamba_pool_exhausted", "Insufficient MambaPool slots for memt mount.")
            mamba_slot = int(mamba_idx_t[0].item())

            conv_cpu = [conv_slice.unsqueeze(1)]
            temporal_cpu = t_slice.unsqueeze(1)
            siblings = getattr(mamba_pool, "_slot_siblings", ())
            if siblings:
                sib_payload = []
                for sib in siblings:
                    cls_name = type(sib).__name__
                    if "ShortConv" in cls_name and ple_short_conv is not None:
                        # ShortConvPool.conv_state is [L, slots, C, W]; load_cpu_slots indexes [:, indices] -> 4D [L, 1, C, W]
                        sc_t = ple_short_conv.unsqueeze(1) if ple_short_conv.ndim == 3 else ple_short_conv
                        sib_payload.append(sc_t)
                    elif "NGram" in cls_name and ple_ngram_context is not None:
                        ng_t = ple_ngram_context.unsqueeze(0) if ple_ngram_context.ndim == 1 else ple_ngram_context
                        sib_payload.append(ng_t)
                    else:
                        sib_payload.append(sib.get_cpu_slots(mamba_idx_t))
                mamba_pool.load_cpu_copy((conv_cpu, temporal_cpu, sib_payload), mamba_idx_t)
            else:
                mamba_pool.load_cpu_copy((conv_cpu, temporal_cpu), mamba_idx_t)

            if hasattr(req, "kv"):
                req.kv.mamba_pool_idx = mamba_idx_t[0]
                req.kv.mamba_needs_clear = False
                req.kv.mamba_cow_src_index = None
                if hasattr(req.kv, "set_row_len"):
                    owned_by_req_kv = True

        if hasattr(req, "kv") and kv_slots is not None and M > 0:
            kv_info = req.kv
            # SGLang ab8a0456 ReqKvInfo (slots=True): pre-bind a req_to_token row so _prefix_kv_indices
            # returns (req_to_token[row_idx, :M], in_place=True) and release_kv_cache frees [0, owned_kv_len).
            if hasattr(kv_info, "req_pool_idx") and hasattr(kv_info, "set_row_len") and hasattr(req_pool, "alloc"):
                if kv_info.req_pool_idx is None:
                    rows = req_pool.alloc([req])
                    if not rows:
                        if raw_kv_slots is not None:
                            alloc.free(raw_kv_slots)
                        raise MemtError(503, "req_pool_exhausted", "Insufficient ReqToTokenPool rows for memt mount.")
                row_idx = int(kv_info.req_pool_idx)
                req_pool.req_to_token[row_idx, :M] = kv_slots.to(
                    device=req_pool.req_to_token.device, dtype=req_pool.req_to_token.dtype
                )
                if hasattr(kv_info, "set_row_len"):
                    kv_info.set_row_len(M)
                else:
                    kv_info.kv_allocated_len = M
                    kv_info.kv_committed_len = M
                kv_info.cache_protected_len = 0
                owned_by_req_kv = True
                # Prepend M placeholder token IDs so Req.get_extend_ids()[M:] equals the exact prompt tokens
                orig_ids = getattr(req, "origin_input_ids", None)
                if orig_ids is not None:
                    pad_list = [FLASH_NEXT_EOS_TOKEN_ID] * M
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

        # Native SGLang guard: never insert mounted/commit requests into shared RadixCache
        setattr(req, "skip_radix_cache_insert", True)
        setattr(req, "_yuzuri_memt_mounted", True)
        setattr(req, "_yuzuri_memt_prefix_tokens", M)

        lease = MountedRequestLease(
            rid=rid,
            snapshot_path=snapshot_path,
            snapshot_sha256=snapshot_sha256,
            adapter_sha256=adapter_sha256,
            prefix_tokens=M,
            kv_slots=raw_kv_slots,
            mamba_slot=mamba_slot,
            owned_by_req_kv=owned_by_req_kv,
        )
        self.active_leases[rid] = lease
        return lease

    def _inject_dsv41_state_into_pools(
        self,
        *,
        rid: str,
        req: Any,
        dsv41_layers: Optional[Sequence[Dsv41LayerState]],
        block_size: int,
        snapshot_path: str,
        snapshot_sha256: str,
        adapter_sha256: str,
    ) -> MountedRequestLease:
        runner = self.model_runner
        if runner is None:
            raise MemtError(500, "runner_not_attached", "ModelRunner not attached to MemtRuntimeController.")
        kv_pool = runner.token_to_kv_pool
        req_pool = runner.req_to_token_pool
        alloc = runner.token_to_kv_pool_allocator
        device = runner.device

        kv_slots: Optional[torch.Tensor] = None
        owned_by_req_kv = False
        M = 0
        if dsv41_layers and dsv41_layers[0].num_blocks > 0:
            nb = dsv41_layers[0].num_blocks
            M = nb * block_size
            page_size = int(getattr(alloc, "page_size", 1) or 1)
            if page_size > 1 and hasattr(alloc, "alloc_extend"):
                prefix_lens = torch.zeros(1, dtype=torch.int64, device=device)
                prefix_lens_cpu = torch.zeros(1, dtype=torch.int64)
                seq_lens = torch.tensor([M], dtype=torch.int64, device=device)
                seq_lens_cpu = torch.tensor([M], dtype=torch.int64)
                last_loc = torch.full((1,), -1, dtype=torch.int64, device=device)
                kv_slots = alloc.alloc_extend(
                    prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, M
                )
            else:
                kv_slots = alloc.alloc(M)
            if kv_slots is None or int(kv_slots.numel()) < M:
                if kv_slots is not None and hasattr(alloc, "free"):
                    alloc.free(kv_slots)
                raise MemtError(503, "kv_pool_exhausted", f"Insufficient DSV41 KV pool slots for memt prefix M={M}.")
            kv_slots = kv_slots[:M]

            # Zero-init the trailing SWA window slots through the pool's native layout kernel
            swa_pool = getattr(kv_pool, "swa_kv_pool", None)
            if swa_pool is not None and hasattr(alloc, "translate_loc_from_full_to_swa") and hasattr(swa_pool, "set_key_buffer_fused"):
                swa_win = int(getattr(kv_pool, "sliding_window", 128) or 128)
                tail_full = kv_slots[max(0, M - swa_win) :]
                tail_swa = alloc.translate_loc_from_full_to_swa(tail_full).to(torch.int64)
                if tail_swa.numel() > 0:
                    swa_dim = int(getattr(swa_pool, "qk_nope_head_dim", 448)) + int(getattr(swa_pool, "qk_rope_head_dim", 64))
                    zeros = torch.zeros((int(tail_swa.numel()), swa_dim), dtype=torch.bfloat16, device=device)
                    for swa_lid in range(int(getattr(swa_pool, "layer_num", 0))):
                        swa_pool.set_key_buffer_fused(swa_lid, tail_swa, zeros)

            model_layers = _find_model_layers(runner.model)
            if model_layers is None:
                raise MemtError(500, "dsv41_layers_missing", "Unable to locate decoder layers on DSV41 model.")

            from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

            for ly in dsv41_layers:
                lid = int(ly.layer_id)
                ratio = int(ly.compress_ratio)
                layer_mod = _resolve_layer_attn(model_layers[lid])
                slots = (kv_slots[::ratio] // ratio).to(torch.int64)
                group_pos = torch.arange(0, M, ratio, device=device, dtype=torch.long)
                freqs = layer_mod.freqs_cis[group_pos]
                lat_dev = ly.latent_pre.to(device=device, dtype=torch.bfloat16).contiguous()
                assert int(lat_dev.shape[0]) == int(slots.numel()), (
                    f"DSV41 layer {lid} slot mismatch: latent={lat_dev.shape[0]} vs slots={slots.numel()}"
                )
                idx_mod = getattr(layer_mod, "indexer", None)
                if idx_mod is not None and getattr(idx_mod, "owns_k", False):
                    kv_pool.set_index_k_fp4(
                        layer_id=lid,
                        loc=slots,
                        cache_k=idx_mod.index_keys(lat_dev, freqs),
                    )
                if kv_pool.get_extra_key_layout(lid).is_fp4:
                    kv_pool.set_extra_key_buffer_fused(
                        layer_id=lid, loc=slots, cache_k=lat_dev, freqs_cis=freqs
                    )
                else:
                    lat_rot = _rope_fq4(lat_dev, freqs, layer_mod.rope_head_dim, compressed_kv=True)
                    kv_pool.set_extra_key_buffer_fused(
                        layer_id=lid, loc=slots, cache_k=lat_rot
                    )

        if hasattr(req, "kv") and kv_slots is not None and M > 0:
            kv_info = req.kv
            if hasattr(kv_info, "req_pool_idx") and hasattr(kv_info, "set_row_len") and hasattr(req_pool, "alloc"):
                if kv_info.req_pool_idx is None:
                    rows = req_pool.alloc([req])
                    if not rows:
                        if kv_slots is not None and hasattr(alloc, "free"):
                            alloc.free(kv_slots)
                        raise MemtError(503, "req_pool_exhausted", "Insufficient ReqToTokenPool rows for memt mount.")
                row_idx = int(kv_info.req_pool_idx)
                req_pool.req_to_token[row_idx, :M] = kv_slots.to(
                    device=req_pool.req_to_token.device, dtype=req_pool.req_to_token.dtype
                )
                if getattr(kv_pool, "swa_valid_from", None) is not None and hasattr(kv_pool, "set_swa_valid_from"):
                    kv_pool.set_swa_valid_from(
                        torch.tensor([row_idx], dtype=torch.int64, device=device),
                        torch.tensor([M], dtype=torch.int64, device=device),
                    )
                kv_info.set_row_len(M)
                kv_info.cache_protected_len = 0
                owned_by_req_kv = True
                orig_ids = getattr(req, "origin_input_ids", None)
                if orig_ids is not None:
                    pad_list = [_derive_eos_token_id(runner, DSV41_EOS_TOKEN_ID)] * M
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

        lease = MountedRequestLease(
            rid=rid,
            snapshot_path=snapshot_path,
            snapshot_sha256=snapshot_sha256,
            adapter_sha256=adapter_sha256,
            prefix_tokens=M,
            kv_slots=kv_slots,
            mamba_slot=None,
            owned_by_req_kv=owned_by_req_kv,
        )
        self.active_leases[rid] = lease
        return lease

    def mount_into_request(self, req: Any) -> Optional[MountedRequestLease]:
        """Inject staged read-only snapshot OR active CommitSession state into SGLang Req."""
        rid = getattr(req, "rid", None)
        if not rid:
            return None

        # Path A: Live chunk inside POST /v1/memory/commit
        if rid in self.rid_to_commit_session:
            sid = self.rid_to_commit_session[rid]
            sess = self.commit_sessions.get(sid)
            if sess is None:
                return None
            backend = sess.backend or self.backend()
            return backend.inject_session(self, rid, req, sess)

        # Path B: Standard read-only Writer mount
        if rid not in self.staged_mounts:
            return None
        staged = self.staged_mounts.pop(rid)
        manifest, gdn_state, sparse_state = self.store.load_for_mount(
            staged["snapshot_path"],
            expected_sha256=staged["snapshot_sha256"],
            expected_arch_signature=self.model_arch_signature(),
            expected_adapter_sha256=self.active_adapter_sha256(),
            out_dtype=self._model_dtype(),
        )
        return self.backend().inject_snapshot(self, rid, req, manifest, gdn_state, sparse_state, staged)

    # -----------------------------------------------------------------------
    # Live GPU chunked commit pipeline (POST /v1/memory/commit)
    # -----------------------------------------------------------------------
    def _attach_indexer_capture_hooks(self, sess: CommitSession) -> None:
        self._detach_indexer_capture_hooks(sess)
        runner = self.model_runner
        if runner is None:
            return
        layers = _find_model_layers(runner.model)
        if layers is None:
            return
        sess.captured_indexer_hits.clear()
        qsa_i = 0
        for ly in layers:
            idx_mod = getattr(ly, "indexer", None)
            if idx_mod is None:
                continue
            li = qsa_i
            qsa_i += 1

            def _make_hook(layer_offset: int):
                def _hook(_mod, _inp, output):
                    # QSAIndexer returns topk block indices [T, block_topk] (int32/int64)
                    if isinstance(output, torch.Tensor) and output.numel() > 0:
                        valid = output[output >= 0].reshape(-1).to("cpu", non_blocking=False)
                        if valid.numel() > 0:
                            prev = sess.captured_indexer_hits.get(layer_offset)
                            sess.captured_indexer_hits[layer_offset] = (
                                valid if prev is None else torch.cat([prev, valid], dim=0)
                            )

                return _hook

            sess.indexer_hook_handles.append(idx_mod.register_forward_hook(_make_hook(li)))

    def _detach_indexer_capture_hooks(self, sess: CommitSession) -> None:
        for h in sess.indexer_hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        sess.indexer_hook_handles.clear()
        self._detach_dsv41_capture_hooks(sess)

    def _attach_dsv41_capture_hooks(self, sess: CommitSession) -> None:
        self._detach_dsv41_capture_hooks(sess)
        runner = self.model_runner
        if runner is None:
            return
        layers = _find_model_layers(runner.model)
        if layers is None:
            return
        src_ids, _ = _dsv41_kv_source_spec(runner)
        sess.captured_dsv41_latents = {lid: {} for lid in src_ids}
        sess.captured_dsv41_scores.clear()

        for lid in src_ids:
            attn_mod = _resolve_layer_attn(layers[lid])
            comp = getattr(attn_mod, "compressor", None)
            if comp is not None and hasattr(comp, "use_fused_compress"):
                sess.saved_fused_flags.append((comp, bool(comp.use_fused_compress)))
                comp.use_fused_compress = False

        attn_backend = None
        for cand_be in _iter_attn_backends(runner):
            if hasattr(cand_be, "_low_ratio_write_group"):
                attn_backend = cand_be
                break
        if attn_backend is not None:
            orig_wg = attn_backend._low_ratio_write_group
            sess.saved_write_group = (attn_backend, orig_wg)
            src_set = set(src_ids)

            def _wrapped_write_group(layer, pooled, slots, group_pos, *, fuse_index_store=False):
                lid = int(getattr(layer, "layer_id", -1))
                if lid in src_set:
                    try:
                        latent = layer.compressor.finish(pooled)
                        pos_list = group_pos.detach().cpu().tolist()
                        lat_cpu = latent.detach().to(torch.bfloat16).cpu()
                        bucket = sess.captured_dsv41_latents.setdefault(lid, {})
                        m_prev = sess.active_prefix_len
                        for p_val, row in zip(pos_list, lat_cpu):
                            pi = int(p_val)
                            if pi >= m_prev:
                                bucket[pi] = row
                    except Exception as exc:
                        logger.warning("yuzuri.memt: dsv41 latent capture warning at layer %s: %s", lid, exc)
                return orig_wg(layer, pooled, slots, group_pos, fuse_index_store=fuse_index_store)

            attn_backend._low_ratio_write_group = _wrapped_write_group

        ftk = getattr(attn_backend, "full_topk_indexer", None) if attn_backend is not None else None
        if ftk is not None and hasattr(ftk, "topk_prefill"):
            orig_tp = ftk.topk_prefill
            sess.saved_topk_prefill = (ftk, orig_tp)

            def _wrapped_topk_prefill(inputs):
                res = orig_tp(inputs)
                try:
                    raw = getattr(inputs, "out_raw_indices", None)
                    lid = int(getattr(inputs, "layer_id", -1))
                    if isinstance(raw, torch.Tensor) and raw.numel() > 0:
                        valid = raw[raw >= 0].reshape(-1).to("cpu", non_blocking=False)
                        if valid.numel() > 0:
                            prev = sess.captured_dsv41_scores.get(lid)
                            sess.captured_dsv41_scores[lid] = valid if prev is None else torch.cat([prev, valid], dim=0)
                except Exception:
                    pass
                return res

            ftk.topk_prefill = _wrapped_topk_prefill

    def _detach_dsv41_capture_hooks(self, sess: CommitSession) -> None:
        if sess.saved_write_group is not None:
            be, orig_wg = sess.saved_write_group
            try:
                be._low_ratio_write_group = orig_wg
            except Exception:
                pass
            sess.saved_write_group = None
        if sess.saved_topk_prefill is not None:
            ftk, orig_tp = sess.saved_topk_prefill
            try:
                ftk.topk_prefill = orig_tp
            except Exception:
                pass
            sess.saved_topk_prefill = None
        for comp, orig_flag in sess.saved_fused_flags:
            try:
                comp.use_fused_compress = orig_flag
            except Exception:
                pass
        sess.saved_fused_flags.clear()

    def commit_begin(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = str(payload["session_id"])
        project_id = str(payload.get("project_id", ""))
        chapter_id = str(payload.get("chapter_id", ""))
        out_key = str(payload.get("out_path", ""))
        parent_key = payload.get("parent_snapshot_path")
        parent_sha = payload.get("parent_snapshot_sha256")
        source_final_sha = str(payload.get("source_final_sha256", ""))
        chunk_size = int(payload.get("chunk_size", 4096))
        raw_pinned = payload.get("pinned_terms") or []

        assert_valid_project_id(project_id)
        assert_valid_chapter_id(chapter_id)
        out_dir = self.store.resolve(out_key)
        norm_pinned, _, pinned_sha = normalize_pinned_terms(raw_pinned)
        base_id, cfg_sha, qmode = self._base_model_metadata()
        arch_sig = self.model_arch_signature()
        tp_rank, tp_size = self.tp_rank_and_size()

        backend = self.backend()
        budget = backend.derive_budget(self.model_runner)
        sess = CommitSession(
            session_id=session_id,
            project_id=project_id,
            chapter_id=chapter_id,
            out_key=out_key,
            out_dir=out_dir,
            base_model_id=base_id,
            base_model_config_sha256=cfg_sha,
            source_final_sha256=source_final_sha,
            arch_signature=arch_sig,
            weight_quant_mode=qmode,
            chunk_size=chunk_size,
            parent_snapshot_sha256=parent_sha if parent_key is not None else None,
            normalized_pinned=norm_pinned,
            pinned_terms_sha256=pinned_sha,
            budget=budget,
            is_dsv41=(backend.kind == "dsv4_compressed_mla"),
            backend=backend,
        )

        if parent_key is not None:
            if not isinstance(parent_sha, str) or len(parent_sha) != 64:
                raise MemtError(400, "missing_parent_sha256", "parent_snapshot_path requires 64-hex parent_snapshot_sha256.")
            p_man, p_gdn, p_sparse = self.store.load_for_mount(
                parent_key,
                expected_sha256=parent_sha,
                expected_arch_signature=arch_sig,
                expected_adapter_sha256=self.active_adapter_sha256(),
                out_dtype=self._model_dtype(),
            )
            backend.load_parent_into_session(self, sess, p_man, p_gdn, p_sparse, tp_rank, tp_size)
            bs = budget.block_size
            prev_committed = int(p_man.get("committed_tokens", 0))
            sess.global_cursor = ((prev_committed + bs - 1) // bs) * bs
            sess.committed_tokens = prev_committed
            # Preserve parent's carried pinned_terms alongside new chapter's pinned_terms
            parent_pins = manifest_sparse_kv_meta(p_man).get("pinned_terms") or []
            if parent_pins:
                merged_raw = list(parent_pins) + list(raw_pinned)
                m_pinned, _, m_sha = normalize_pinned_terms(merged_raw)
                sess.normalized_pinned = m_pinned
                sess.pinned_terms_sha256 = m_sha

        self.commit_sessions[session_id] = sess
        return {"session_id": session_id, "global_cursor": sess.global_cursor, "block_size": sess.budget.block_size}

    def commit_stage_chunk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(payload["session_id"])
        sess = self.commit_sessions.get(sid)
        if sess is None:
            raise MemtError(404, "commit_session_not_found", f"Unknown commit session {sid!r}")
        rid = str(payload["rid"])
        chunk_len = int(payload["chunk_len"])
        raw_hits = payload.get("pin_hits") or {}
        pin_hits: Dict[int, Tuple[str, str]] = {
            int(k): (str(v[0]), str(v[1])) for k, v in raw_hits.items()
        }
        sess.active_rid = rid
        sess.active_chunk_len = chunk_len
        sess.active_pin_hits = pin_hits
        self.rid_to_commit_session[rid] = sid
        return {"staged": rid, "chunk_len": chunk_len}

    def capture_finished_commit_req(self, req: Any) -> None:
        """Called inside SchedulerBatchResultProcessor._prepare_kv_cache_release BEFORE slots are freed."""
        sid = getattr(req, "_yuzuri_memt_commit_session_id", None)
        if not sid:
            return
        sess = self.commit_sessions.get(sid)
        if sess is None or self.model_runner is None:
            return
        rid = getattr(req, "rid", None)
        backend = sess.backend or self.backend()
        backend.detach_capture_hooks(sess)
        try:
            backend.capture_chunk(self, sess, req)
        finally:
            if rid:
                self.rid_to_commit_session.pop(rid, None)
                self.release_mount(rid)


    def _capture_qsa_gdn_chunk(self, sess: CommitSession, req: Any) -> None:
        runner = self.model_runner
        kv_pool = runner.token_to_kv_pool
        req_pool = runner.req_to_token_pool
        bs = sess.budget.block_size

        # 1. Capture 36-layer GDN + Layer-1 PLE from MambaPool
        mamba_idx = getattr(getattr(req, "kv", None), "mamba_pool_idx", None)
        if mamba_idx is not None:
            m_idx_t = mamba_idx.reshape(1) if isinstance(mamba_idx, torch.Tensor) else torch.tensor([int(mamba_idx)], dtype=torch.int64, device=runner.device)
            mamba_pool = req_pool.mamba_pool
            cpu_copy = mamba_pool.get_cpu_copy(m_idx_t)
            siblings = getattr(mamba_pool, "_slot_siblings", ())
            if siblings:
                conv_cpu, temporal_cpu, sibs_cpu = cpu_copy
            else:
                conv_cpu, temporal_cpu = cpu_copy
                sibs_cpu = ()
            sess.gdn_temporal_local = temporal_cpu[:, 0].to(torch.float32).contiguous()
            sess.gdn_conv_local = conv_cpu[0][:, 0].to(torch.bfloat16).contiguous()
            for sib, data in zip(siblings, sibs_cpu):
                cname = type(sib).__name__
                if "ShortConv" in cname and data is not None:
                    sc = data[:, 0] if data.ndim == 4 else data
                    sess.ple_short_conv = sc.to(torch.bfloat16).contiguous()
                elif "NGram" in cname and data is not None:
                    sess.ple_ngram_context = data[0].to(torch.int64).contiguous() if data.ndim == 2 else data.to(torch.int64).contiguous()

        # 2. Capture chunk QSA KV + compressed bk from QSATokenToKVPool and un-rotate back to pre_rope
        M_prev = sess.active_prefix_len
        chunk_len = sess.active_chunk_len
        aligned_len = (chunk_len // bs) * bs
        nb_chunk = aligned_len // bs
        if nb_chunk > 0:
            kv_info = getattr(req, "kv", None)
            rpi = getattr(kv_info, "req_pool_idx", None) if kv_info is not None else None
            if rpi is None:
                rpi = getattr(req, "req_pool_idx", 0)
            req_pool_idx = int(rpi)
            all_slots = req_pool.req_to_token[req_pool_idx, M_prev : M_prev + aligned_len].to(runner.device)
            comp_slots = (all_slots[::bs] // bs).to(torch.int64)
            qsa_layer_ids = _get_qsa_layer_ids(kv_pool)
            L_qsa = len(qsa_layer_ids)

            k_rot_list, v_list, bk_rot_list = [], [], []
            for layer_id in qsa_layer_ids:
                k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)
                # [aligned_len, H_kv_local, D] -> [H_kv_local, aligned_len, D]
                k_rot_list.append(k_buf[all_slots].transpose(0, 1).to(self._model_dtype()))
                v_list.append(v_buf[all_slots].transpose(0, 1).to(self._model_dtype()))
                comp_buf = kv_pool.get_qsa_compressed_k_buffer(layer_id)
                bk_rot_list.append(comp_buf[comp_slots, 0, :].to(self._model_dtype()))

            k_rot_t = torch.stack(k_rot_list, dim=0)
            v_t = torch.stack(v_list, dim=0)
            bk_rot_t = torch.stack(bk_rot_list, dim=0)

            rotary_fn = build_sglang_rotary_adapter(runner.model)
            k_pre_t, bk_pre_t = unrotate_qsa_from_prefix(
                k_rot_t, bk_rot_t, rotary_fn, block_size=bs, offset=M_prev
            )
            k_pre_cpu = k_pre_t.cpu()
            v_cpu = v_t.cpu()
            bk_pre_cpu = bk_pre_t.cpu()

            chunk_starts = torch.arange(
                sess.global_cursor, sess.global_cursor + aligned_len, bs, dtype=torch.int64
            )
            prev_nb = M_prev // bs
            new_qsa_layers: List[QSALayerState] = []
            scores = []

            for li in range(L_qsa):
                # Compute salience scores for this chunk's blocks from captured indexer hits (fallback: bk L2 norm)
                hits_t = sess.captured_indexer_hits.get(li)
                chunk_sc = bk_pre_cpu[li].float().norm(dim=-1) * 1e-3
                if hits_t is not None and hits_t.numel() > 0:
                    local_b = hits_t - prev_nb
                    in_chunk = local_b[(local_b >= 0) & (local_b < nb_chunk)].to(torch.long)
                    if in_chunk.numel() > 0:
                        counts = torch.bincount(in_chunk, minlength=nb_chunk).float()
                        chunk_sc = counts / max(float(chunk_len), 1.0) + chunk_sc

                scores.append(chunk_sc)

            for li, chunk_sc in enumerate(_shared_block_scores(self, torch.stack(scores))):
                cur_state = QSALayerState(
                    k_pre=k_pre_cpu[li],
                    v=v_cpu[li],
                    bk_pre=bk_pre_cpu[li],
                    orig_block_starts=chunk_starts,
                    scores=chunk_sc,
                )
                if sess.qsa_layers is not None and li < len(sess.qsa_layers):
                    prev_st = sess.qsa_layers[li]
                    merged = QSALayerState(
                        k_pre=torch.cat([prev_st.k_pre, cur_state.k_pre], dim=1),
                        v=torch.cat([prev_st.v, cur_state.v], dim=1),
                        bk_pre=torch.cat([prev_st.bk_pre, cur_state.bk_pre], dim=0),
                        orig_block_starts=torch.cat([prev_st.orig_block_starts, cur_state.orig_block_starts], dim=0),
                        scores=torch.cat([prev_st.scores, cur_state.scores], dim=0),
                        flags=torch.cat([prev_st.flags, cur_state.flags], dim=0),
                        pin_terms=list(prev_st.pin_terms) + list(cur_state.pin_terms),
                    )
                else:
                    merged = cur_state

                evicted, _ = evict_qsa_layer_state_v2(
                    merged,
                    sess.budget,
                    new_pin_hits=sess.active_pin_hits,
                    apply_salient_decay_before_pos=sess.global_cursor,
                )
                new_qsa_layers.append(evicted)

            sess.qsa_layers = new_qsa_layers

        sess.global_cursor += ((chunk_len + bs - 1) // bs) * bs
        sess.committed_tokens += chunk_len
        logger.info(
            "yuzuri.memt: captured commit chunk rid=%s chunk_len=%d M_prev=%d kept_blocks=%d",
            getattr(req, "rid", None),
            chunk_len,
            M_prev,
            len(sess.qsa_layers[0].orig_block_starts) if sess.qsa_layers else 0,
        )

    def commit_finish(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sid = str(payload["session_id"])
        sess = self.commit_sessions.pop(sid, None)
        if sess is None:
            raise MemtError(404, "commit_session_not_found", f"Unknown commit session {sid!r}")
        backend = sess.backend or self.backend()
        backend.detach_capture_hooks(sess)
        return backend.finish_commit(self, sess)

    def commit_abort(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(payload.get("session_id", ""))
        sess = self.commit_sessions.pop(sid, None)
        if sess is not None:
            self._detach_indexer_capture_hooks(sess)
            if sess.active_rid:
                self.rid_to_commit_session.pop(sess.active_rid, None)
                self.release_mount(sess.active_rid)
        return {"aborted": sid}


_CONTROLLER: Optional[MemtRuntimeController] = None


def get_controller() -> MemtRuntimeController:
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = MemtRuntimeController()
    return _CONTROLLER
