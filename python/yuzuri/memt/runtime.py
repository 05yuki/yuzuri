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
    evict_qsa_layer_state_v2,
    merge_tp_gdn_shards,
    merge_tp_qsa_shards,
    normalize_pinned_terms,
    save_memt_v2_snapshot,
    sha256_bytes,
    slice_gdn_for_tp_rank,
    slice_qsa_for_tp_rank,
)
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

    def model_arch_signature(self) -> str:
        r = self.model_runner
        if r is None:
            return DEFAULT_ARCH_SIGNATURE
        cfg = getattr(getattr(r, "model_config", None), "hf_text_config", None)
        if cfg is None:
            cfg = getattr(getattr(r, "model_config", None), "hf_config", None)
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
        qmode = "nvfp4-w4a4" if "nvfp4" in base_id.lower() else "bf16"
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
        prefix_tokens = int(manifest["qsa_sparse_kv"]["kept_tokens"])
        info = {
            "rid": rid,
            "snapshot_path": snapshot_path,
            "snapshot_sha256": snapshot_sha256,
            "adapter_sha256": manifest.get("memt_adapter_sha256", "none"),
            "prefix_tokens": prefix_tokens,
        }
        self.staged_mounts[rid] = info
        return info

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
            k_pre = torch.stack([ly.k_pre for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
            v_t = torch.stack([ly.v for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
            bk_pre = torch.stack([ly.bk_pre for ly in sess.qsa_layers], dim=0) if sess.qsa_layers else None
            lease = self._inject_state_into_pools(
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
                adapter_sha256=self.active_adapter_sha256(),
            )
            sess.active_prefix_len = lease.prefix_tokens
            setattr(req, "_yuzuri_memt_commit_session_id", sid)
            self._attach_indexer_capture_hooks(sess)
            return lease

        # Path B: Standard read-only Writer mount
        if rid not in self.staged_mounts:
            return None
        staged = self.staged_mounts.pop(rid)
        tp_rank, tp_size = self.tp_rank_and_size()
        manifest, gdn_state, qsa_state = self.store.load_for_mount(
            staged["snapshot_path"],
            expected_sha256=staged["snapshot_sha256"],
            expected_arch_signature=self.model_arch_signature(),
            expected_adapter_sha256=self.active_adapter_sha256(),
            out_dtype=self._model_dtype(),
        )
        t_slice, conv_slice = slice_gdn_for_tp_rank(
            gdn_state["gdn.temporal"],
            gdn_state["gdn.conv_q"],
            gdn_state["gdn.conv_k"],
            gdn_state["gdn.conv_v"],
            tp_rank,
            tp_size,
        )
        k_pre_local, v_local = slice_qsa_for_tp_rank(
            qsa_state["qsa.k_pre"], qsa_state["qsa.v"], tp_rank, tp_size
        )
        return self._inject_state_into_pools(
            rid=rid,
            req=req,
            t_slice=t_slice,
            conv_slice=conv_slice,
            ple_short_conv=gdn_state.get("ple.short_conv_state"),
            ple_ngram_context=gdn_state.get("ple.ngram_context"),
            k_pre_local=k_pre_local,
            v_local=v_local,
            bk_pre=qsa_state["qsa.bk_pre"],
            block_size=int(manifest["qsa_sparse_kv"]["block_size"]),
            snapshot_path=staged["snapshot_path"],
            snapshot_sha256=staged["snapshot_sha256"],
            adapter_sha256=staged["adapter_sha256"],
        )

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

        budget = QSASparseBudget()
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
        )

        if parent_key is not None:
            if not isinstance(parent_sha, str) or len(parent_sha) != 64:
                raise MemtError(400, "missing_parent_sha256", "parent_snapshot_path requires 64-hex parent_snapshot_sha256.")
            p_man, p_gdn, p_qsa = self.store.load_for_mount(
                parent_key,
                expected_sha256=parent_sha,
                expected_arch_signature=arch_sig,
                expected_adapter_sha256=self.active_adapter_sha256(),
                out_dtype=self._model_dtype(),
            )
            t_slice, conv_slice = slice_gdn_for_tp_rank(
                p_gdn["gdn.temporal"], p_gdn["gdn.conv_q"], p_gdn["gdn.conv_k"], p_gdn["gdn.conv_v"], tp_rank, tp_size
            )
            k_local, v_local = slice_qsa_for_tp_rank(p_qsa["qsa.k_pre"], p_qsa["qsa.v"], tp_rank, tp_size)
            bk_pre = p_qsa["qsa.bk_pre"]
            orig_pos = p_qsa["qsa.block_orig_pos"]
            scores = p_qsa["qsa.block_scores"]
            L_qsa = int(k_local.shape[0])
            nb = int(bk_pre.shape[1])

            qsa_layers: List[QSALayerState] = []
            for li in range(L_qsa):
                pos_l = orig_pos[li] if orig_pos.ndim == 2 else orig_pos
                sc_l = scores[li] if scores.ndim == 2 else scores
                fl_l, pt_l = _reconstruct_pin_terms_from_snapshot(p_man, p_qsa, li, nb)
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
            sess.ple_short_conv = p_gdn.get("ple.short_conv_state")
            sess.ple_ngram_context = p_gdn.get("ple.ngram_context")
            sess.qsa_layers = qsa_layers
            bs = budget.block_size
            prev_committed = int(p_man.get("committed_tokens", 0))
            sess.global_cursor = ((prev_committed + bs - 1) // bs) * bs
            sess.committed_tokens = prev_committed
            # Preserve parent's carried pinned_terms alongside new chapter's pinned_terms
            parent_pins = p_man.get("qsa_sparse_kv", {}).get("pinned_terms") or []
            if parent_pins:
                merged_raw = list(parent_pins) + list(raw_pinned)
                m_pinned, _, m_sha = normalize_pinned_terms(merged_raw)
                sess.normalized_pinned = m_pinned
                sess.pinned_terms_sha256 = m_sha

        self.commit_sessions[session_id] = sess
        return {"session_id": session_id, "global_cursor": sess.global_cursor}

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
        self._detach_indexer_capture_hooks(sess)
        try:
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
                rid,
                chunk_len,
                M_prev,
                len(sess.qsa_layers[0].orig_block_starts) if sess.qsa_layers else 0,
            )
        finally:
            if rid:
                self.rid_to_commit_session.pop(rid, None)
                self.release_mount(rid)

    def commit_finish(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(payload["session_id"])
        sess = self.commit_sessions.pop(sid, None)
        if sess is None:
            raise MemtError(404, "commit_session_not_found", f"Unknown commit session {sid!r}")
        self._detach_indexer_capture_hooks(sess)
        if sess.gdn_temporal_local is None or sess.gdn_conv_local is None or not sess.qsa_layers:
            raise MemtError(500, "commit_empty_state", "Commit session captured no GDN/QSA state.")

        tp_rank, tp_size = self.tp_rank_and_size()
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

        # Gather TP shards to rank 0 when TP > 1
        if tp_size > 1 and torch.distributed.is_initialized():
            shard = {
                "gdn_t": sess.gdn_temporal_local.cpu(),
                "gdn_c": sess.gdn_conv_local.cpu(),
                "qsa_k": local_qsa_k.cpu(),
                "qsa_v": local_qsa_v.cpu(),
            }
            tp_cpu_group = None
            try:
                from sglang.srt.distributed.parallel_state import get_tp_group

                tp_cpu_group = get_tp_group().cpu_group
            except Exception:
                tp_cpu_group = None
            gathered = [None] * tp_size
            torch.distributed.all_gather_object(gathered, shard, group=tp_cpu_group)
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

        # Reset PLE ngram_context at chapter boundary to [EOS, EOS] if absent
        ple_ng = sess.ple_ngram_context
        if ple_ng is None:
            ple_ng = torch.tensor([FLASH_NEXT_EOS_TOKEN_ID, FLASH_NEXT_EOS_TOKEN_ID], dtype=torch.int64)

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
            memt_adapter_sha256=self.active_adapter_sha256(),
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
