"""MEMT-v2 snapshot container serializer, verifier, TP-agnostic packer, and QSA eviction.

Implements the frozen Pivot A contract:
  - 36-layer GDN recurrent state (sglang Int8CheckpointStore exact [L, H, dv, dk] int8 + fp32 scale)
    + TP-agnostic conv_q / conv_k / conv_v + Layer-1 PLE short_conv [1, 10240, 9] + ngram_context [2]
  - 12-layer QSA sparse KV (4-token block aligned, pre-RoPE K + V + pre-RoPE pooled indexer keys bk_pre,
    per-token symmetric int8 + fp32 scale, deterministic ascending orig_block_start order)
  - Dedicated non-decaying pinned_terms lane (permanent / event tiers, same-term refresh, <=25% budget cap)
  - Logical key containment (<project_id>/ch{P}-{N}.memt) and unified A5 runtime marker rejection.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import torch

FORMAT_VERSION = "memt-v2"
QMAX = 127

# Flash-Next (qwen4_exp_text) canonical geometry
FLASH_NEXT_GDN_LAYERS = 36
FLASH_NEXT_QSA_LAYERS = 12
FLASH_NEXT_V_HEADS = 48
FLASH_NEXT_K_HEADS = 16
FLASH_NEXT_D_K = 128
FLASH_NEXT_D_V = 128
FLASH_NEXT_QSA_KV_HEADS = 2
FLASH_NEXT_QSA_HEAD_DIM = 256
FLASH_NEXT_QSA_BLOCK_SIZE = 4
FLASH_NEXT_CONV_Q = FLASH_NEXT_K_HEADS * FLASH_NEXT_D_K  # 2048
FLASH_NEXT_CONV_K = FLASH_NEXT_K_HEADS * FLASH_NEXT_D_K  # 2048
FLASH_NEXT_CONV_V = FLASH_NEXT_V_HEADS * FLASH_NEXT_D_V  # 6144
FLASH_NEXT_CONV_W = 3
FLASH_NEXT_PLE_LAYER_IDX = 1  # 0-indexed (config.ple_layer_ids=[2] is 1-indexed)
FLASH_NEXT_PLE_SHORT_CONV_W = 9
FLASH_NEXT_NGRAM_CONTEXT_LEN = 2
FLASH_NEXT_EOS_TOKEN_ID = 248044

DEFAULT_ARCH_SIGNATURE = "qwen4_exp_text:L48:gdn36:qsa12:H48:dk128:dv128:ple1:sc9"
EVICTION_POLICY_V1 = "sink16_recent256_salient_pin_v1"

PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
CHAPTER_ID_RE = re.compile(r"^ch[1-9]\d*-[1-9]\d*$")
STAGING_PREFIX_RE = re.compile(r"^([a-z0-9][a-z0-9._-]{0,63})/\.staging_[A-Za-z0-9._-]+$")
LOGICAL_KEY_RE = re.compile(
    r"^([a-z0-9][a-z0-9._-]{0,63})(?:/(\.staging_[A-Za-z0-9._-]+))?/(ch[1-9]\d*-[1-9]\d*)\.memt$"
)

# Unified A5 runtime marker regex (no \b so Japanese-adjacent markers cannot slip through; DOTALL for multiline HTML)
RUNTIME_MARKER_RE = re.compile(
    r"<!--.*?(?:VOICE_PHASE|VOICE_PATTERN|OHO_SCOPE|STAGE_MARKER|BEAT_ID|RUNTIME_MARKER|VOICE|OHO).*?-->"
    r"|VOICE_PHASE|VOICE_PATTERN|OHO_SCOPE|STAGE_MARKER|BEAT_ID|RUNTIME_MARKER",
    re.IGNORECASE | re.DOTALL,
)

# Pinned-term blacklist (aligned 1:1 with subagent_team/scripts/memt_contract.py)
PINNED_BLACKLIST_RE = re.compile(
    r"[♥♡❤]"
    r"|(?<![A-Za-z0-9_])[AICPRLE]\s*\["
    r"|\b(?:SCENE_VEC|HEX|CHARACTER\s*VECTOR|BASE|REL|LOC|EVT|BAN|CORE|BODY|VOICE|VEC|NOTE|PLOT)\b"
    r"|\b(?:PRELUDE|ACTIVE|AFTERGLOW|FIXED_RUN|VARIED)\b"
    r"|\b[ILV][0-5]\b"
    r"|\bO[1-5]\b"
    r"|#[0-9a-fA-F]{6}"
    r"|<!--|-->",
    re.IGNORECASE,
)

# Block flag bit values for qsa.block_flags
FLAG_SALIENT = 0
FLAG_SINK = 1
FLAG_PIN_PERMANENT = 2
FLAG_PIN_EVENT = 3
FLAG_RECENT = 4

VALID_PIN_TIERS = frozenset({"permanent", "event"})
TIER_ORDER = {"permanent": 0, "event": 1}


class MemtError(ValueError):
    """Structured error carrying the exact HTTP status code (400 / 404 / 409)."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_valid_project_id(project_id: str) -> None:
    if not isinstance(project_id, str) or not PROJECT_ID_RE.match(project_id):
        raise MemtError(
            400,
            "invalid_project_id",
            f"Invalid project_id {project_id!r}: must match ^[a-z0-9][a-z0-9._-]{{0,63}}$.",
        )


def assert_valid_chapter_id(chapter_id: str) -> None:
    if not isinstance(chapter_id, str) or not CHAPTER_ID_RE.match(chapter_id):
        raise MemtError(
            400,
            "invalid_chapter_id",
            f"Invalid chapter_id {chapter_id!r}: must match unpadded ch{{P}}-{{N}} (e.g. 'ch1-5').",
        )


def assert_valid_staging_prefix(project_id: str, staging_prefix: str) -> None:
    assert_valid_project_id(project_id)
    if not isinstance(staging_prefix, str):
        raise MemtError(400, "invalid_staging_prefix", "staging_prefix must be a string.")
    if "\x00" in staging_prefix or "\\" in staging_prefix or staging_prefix.startswith("/") or ".." in staging_prefix.split("/"):
        raise MemtError(400, "invalid_staging_prefix", f"Unsafe staging_prefix: {staging_prefix!r}")
    m = STAGING_PREFIX_RE.match(staging_prefix)
    if not m or m.group(1) != project_id:
        raise MemtError(
            400,
            "invalid_staging_prefix",
            f"staging_prefix {staging_prefix!r} must match '{project_id}/.staging_<run_id>'.",
        )


def validate_logical_key(rel_key: str) -> Tuple[str, Optional[str], str]:
    """Validate logical snapshot key '<project_id>[/.staging_<id>]/ch{P}-{N}.memt'.

    Returns (project_id, staging_dir_or_None, chapter_id).
    """
    if not isinstance(rel_key, str) or not rel_key:
        raise MemtError(400, "invalid_snapshot_path", "Snapshot logical key must be a non-empty string.")
    if "\x00" in rel_key or "\\" in rel_key or rel_key.startswith("/") or ".." in rel_key.split("/"):
        raise MemtError(
            400,
            "invalid_snapshot_path",
            f"Absolute or traversal path rejected: {rel_key!r}. Use relative '<project_id>/ch{{P}}-{{N}}.memt'.",
        )
    m = LOGICAL_KEY_RE.match(rel_key)
    if not m:
        raise MemtError(
            400,
            "invalid_snapshot_path",
            f"Invalid logical key {rel_key!r}: expected '<project_id>[/.staging_<run>]/ch{{P}}-{{N}}.memt'.",
        )
    return m.group(1), m.group(2), m.group(3)


def resolve_logical_key(store_root: str | Path, rel_key: str) -> Path:
    """Resolve logical key under store_root, rejecting traversal and symlink escapes (HTTP 400)."""
    validate_logical_key(rel_key)
    root = Path(store_root).resolve()
    candidate = root / rel_key
    # Check every existing ancestor and target itself for symlink escape
    cur = root
    for part in Path(rel_key).parts:
        cur = cur / part
        if cur.is_symlink():
            raise MemtError(400, "symlink_rejected", f"Symlink component rejected in logical key: {rel_key!r}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise MemtError(400, "path_escape", f"Resolved path escapes store_root: {rel_key!r}") from exc
    return resolved


def assert_no_runtime_markers(text: str) -> None:
    """Server-side defense against A5 runtime marker leakage into persistent memory (HTTP 400)."""
    m = RUNTIME_MARKER_RE.search(text)
    if m:
        line_no = text[: m.start()].count("\n") + 1
        raise MemtError(
            400,
            "runtime_marker_detected",
            f"Runtime marker detected in commit text at line {line_no} (offset {m.start()}): {m.group(0)!r}. "
            "Run strip-runtime-markers before /v1/memory/commit.",
        )


def normalize_pinned_terms(
    raw_terms: Optional[Sequence[Union[str, Dict[str, Any]]]]
) -> Tuple[List[Dict[str, str]], List[str], str]:
    """Normalize pinned_terms accepting list[str] or list[{'term': str, 'tier': 'permanent'|'event'}].

    - Filters out blacklisted terms (A5 markers, HTML comments, hex codes, hearts) and >32-char entries.
    - Deduplicates by term; if both 'permanent' and 'event' are given, promotes to 'permanent'.
    - Deterministically sorts by (term, tier) and returns (normalized_list, rejected_list, sha256).
    """
    if not raw_terms:
        digest = sha256_bytes(b"[]")
        return [], [], digest

    by_term: Dict[str, str] = {}
    rejected: List[str] = []
    for item in raw_terms:
        if isinstance(item, str):
            term = item.strip()
            tier = "permanent"
        elif isinstance(item, dict):
            raw_t = item.get("term", "")
            term = raw_t.strip() if isinstance(raw_t, str) else ""
            tier = str(item.get("tier", "permanent")).strip().lower()
            if tier not in VALID_PIN_TIERS:
                raise MemtError(
                    400,
                    "invalid_pinned_term_tier",
                    f"Invalid pinned_term tier {tier!r} for {term!r}: must be 'permanent' or 'event'.",
                )
        else:
            raise MemtError(
                400,
                "invalid_pinned_terms",
                f"pinned_terms entries must be str or {{'term', 'tier'}}, got {type(item).__name__}.",
            )
        if not term:
            continue
        if (
            len(term) < 2
            or len(term) > 48
            or "\n" in term
            or "\r" in term
            or RUNTIME_MARKER_RE.search(term)
            or PINNED_BLACKLIST_RE.search(term)
            or not re.search(r"[一-龥ぁ-んァ-ヶーA-Za-z]", term)
        ):
            rejected.append(term)
            continue
        prev = by_term.get(term)
        if prev is None or TIER_ORDER[tier] < TIER_ORDER[prev]:
            by_term[term] = tier

    ordered = sorted(by_term.items(), key=lambda kv: (TIER_ORDER[kv[1]], kv[0]))
    normalized = [{"term": t, "tier": tr} for t, tr in ordered]
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return normalized, rejected, sha256_bytes(canonical)


# ---------------------------------------------------------------------------
# GDN quantization & TP-agnostic conversion (exact sglang Int8CheckpointStore)
# ---------------------------------------------------------------------------
def quantize_gdn_state(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to sglang Int8CheckpointStore.quantize: [..., H, dv, dk] -> (int8, fp32 scale)."""
    import torch

    state_fp32 = state.to(torch.float32)
    amax = state_fp32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
    scale = (amax / QMAX).to(torch.float32)
    q = torch.round(state_fp32 / scale).clamp(-QMAX, QMAX).to(torch.int8)
    return q, scale


def dequantize_gdn_state(qdata: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    import torch

    return (qdata.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)


def fn_engine_gdn_to_memt(state_b_h_k_v: torch.Tensor) -> torch.Tensor:
    """Convert transformers/fla [1, H, dk, dv] -> canonical sglang [H, dv, dk]."""
    assert state_b_h_k_v.ndim == 4 and state_b_h_k_v.shape[0] == 1
    return state_b_h_k_v.squeeze(0).transpose(-1, -2).contiguous()


def memt_gdn_to_fn_engine(state_h_v_k: torch.Tensor) -> torch.Tensor:
    """Convert canonical sglang [H, dv, dk] -> transformers/fla [1, H, dk, dv]."""
    assert state_h_v_k.ndim == 3
    return state_h_v_k.transpose(-1, -2).unsqueeze(0).contiguous()


def fn_engine_conv_to_memt(conv_b_c_4: torch.Tensor) -> torch.Tensor:
    assert conv_b_c_4.ndim == 3 and conv_b_c_4.shape[0] == 1 and conv_b_c_4.shape[2] == 4
    return conv_b_c_4[0, :, -3:].contiguous()


def memt_conv_to_fn_engine(conv_c_3: torch.Tensor) -> torch.Tensor:
    import torch

    assert conv_c_3.ndim == 2 and conv_c_3.shape[1] == 3
    return torch.nn.functional.pad(conv_c_3, (1, 0)).unsqueeze(0).contiguous()


def split_packed_conv(
    conv_qkv: torch.Tensor,
    q_dim: int = FLASH_NEXT_CONV_Q,
    k_dim: int = FLASH_NEXT_CONV_K,
    v_dim: int = FLASH_NEXT_CONV_V,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    assert conv_qkv.shape[1] == q_dim + k_dim + v_dim, (
        f"Expected conv channel dim {q_dim + k_dim + v_dim}, got {conv_qkv.shape[1]}"
    )
    q, k, v = torch.split(conv_qkv, [q_dim, k_dim, v_dim], dim=1)
    return q.contiguous(), k.contiguous(), v.contiguous()


def merge_tp_gdn_shards(
    rank_temporal: List[torch.Tensor],
    rank_conv_qkv: List[torch.Tensor],
    full_q_dim: int = FLASH_NEXT_CONV_Q,
    full_k_dim: int = FLASH_NEXT_CONV_K,
    full_v_dim: int = FLASH_NEXT_CONV_V,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    tp = len(rank_temporal)
    assert tp == len(rank_conv_qkv) and tp >= 1
    assert full_q_dim % tp == 0 and full_k_dim % tp == 0 and full_v_dim % tp == 0
    full_temporal = torch.cat(rank_temporal, dim=1).contiguous()
    qs, ks, vs = [], [], []
    for c in rank_conv_qkv:
        q, k, v = split_packed_conv(c, full_q_dim // tp, full_k_dim // tp, full_v_dim // tp)
        qs.append(q)
        ks.append(k)
        vs.append(v)
    return (
        full_temporal,
        torch.cat(qs, dim=1).contiguous(),
        torch.cat(ks, dim=1).contiguous(),
        torch.cat(vs, dim=1).contiguous(),
    )


def slice_gdn_for_tp_rank(
    full_temporal: torch.Tensor,
    conv_q: torch.Tensor,
    conv_k: torch.Tensor,
    conv_v: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    import torch

    assert 0 <= tp_rank < tp_size
    H = full_temporal.shape[1]
    assert H % tp_size == 0
    h_per = H // tp_size
    t_slice = full_temporal[:, tp_rank * h_per : (tp_rank + 1) * h_per].contiguous()
    parts = []
    for part in (conv_q, conv_k, conv_v):
        c_dim = part.shape[1]
        assert c_dim % tp_size == 0
        c_per = c_dim // tp_size
        parts.append(part[:, tp_rank * c_per : (tp_rank + 1) * c_per])
    return t_slice, torch.cat(parts, dim=1).contiguous()


# ---------------------------------------------------------------------------
# QSA Sparse KV quantization, TP slice/merge & dedicated-lane eviction (v2)
# ---------------------------------------------------------------------------
def quantize_qsa_tensor(t: torch.Tensor, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token (along feature dim) int8 + float32 scale matching Phase 0-C."""
    import torch

    t_fp32 = t.to(torch.float32)
    amax = t_fp32.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    scale = (amax / QMAX).to(torch.float32)
    q = torch.round(t_fp32 / scale).clamp(-QMAX, QMAX).to(torch.int8)
    return q, scale


def dequantize_qsa_tensor(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    import torch

    return (q.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)


def merge_tp_qsa_shards(
    rank_k_pre: List[torch.Tensor],
    rank_v: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather TP-sharded QSA KV [L_qsa, H_kv/TP, M, D] -> [L_qsa, H_kv, M, D]."""
    import torch

    assert len(rank_k_pre) == len(rank_v) and len(rank_k_pre) >= 1
    return torch.cat(rank_k_pre, dim=1).contiguous(), torch.cat(rank_v, dim=1).contiguous()


def slice_qsa_for_tp_rank(
    full_k_pre: torch.Tensor,
    full_v: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice TP-agnostic QSA KV [L_qsa, H_kv, M, D] for a specific TP rank."""
    assert 0 <= tp_rank < tp_size
    H = full_k_pre.shape[1]
    assert H % tp_size == 0, f"QSA H_kv={H} not divisible by tp_size={tp_size}"
    h_per = H // tp_size
    s, e = tp_rank * h_per, (tp_rank + 1) * h_per
    return full_k_pre[:, s:e].contiguous(), full_v[:, s:e].contiguous()


@dataclass
class QSALayerState:
    """Single QSA layer's sparse pre-RoPE 4-token block state (CPU)."""

    k_pre: torch.Tensor  # [H_kv, M, D]
    v: torch.Tensor  # [H_kv, M, D]
    bk_pre: torch.Tensor  # [NB, d_ix]
    orig_block_starts: torch.Tensor  # [NB] int64 (ascending global token start)
    scores: torch.Tensor  # [NB] float32
    flags: Optional[torch.Tensor] = None  # [NB] uint8 (FLAG_*)
    pin_terms: Optional[List[str]] = None  # length NB, "" if unpinned else normalized term string

    def __post_init__(self) -> None:
        import torch

        nb = int(self.orig_block_starts.numel())
        if self.flags is None:
            self.flags = torch.zeros(nb, dtype=torch.uint8)
        if self.pin_terms is None:
            self.pin_terms = [""] * nb


@dataclass
class QSASparseBudget:
    """O(1) deterministic QSA sparse KV budget with dedicated non-decaying pinned lane."""

    sink_tokens: int = 16  # 4 blocks (never evicted, never decayed)
    recent_tokens: int = 256  # 64 blocks (rolling chapter tail)
    salient_tokens: int = 768  # 192 blocks total for pinned + salient (M=1040 -> 260 blocks)
    max_pin_blocks: int = 64  # dedicated pinned lane cap (256 tok <= 25% of 1040)
    per_term_cap: int = 2  # max blocks kept per unique pinned term
    salient_decay: float = 0.85  # applied ONLY to salient lane across chapters, NEVER to pinned lane
    block_size: int = FLASH_NEXT_QSA_BLOCK_SIZE

    @property
    def total_tokens(self) -> int:
        return self.sink_tokens + self.recent_tokens + self.salient_tokens

    @property
    def total_blocks(self) -> int:
        return self.total_tokens // self.block_size


def evict_qsa_layer_state_v2(
    state: QSALayerState,
    budget: QSASparseBudget,
    new_pin_hits: Optional[Dict[int, Tuple[str, str]]] = None,
    apply_salient_decay_before_pos: Optional[int] = None,
) -> Tuple[QSALayerState, Dict[str, Any]]:
    import torch

    bs = budget.block_size
    nb = int(state.orig_block_starts.numel())
    if nb == 0:
        return state, {"kept_blocks": 0, "pinned_permanent": 0, "pinned_event": 0, "salient_blocks": 0}

    starts = state.orig_block_starts.tolist()
    scores = state.scores.to(torch.float32).clone()
    flags = state.flags.to(torch.uint8).clone()
    pin_terms = list(state.pin_terms)

    # 1. Mark newly matched pinned blocks from current chapter
    if new_pin_hits:
        for i, pos in enumerate(starts):
            hit = new_pin_hits.get(pos)
            if hit is not None:
                term, tier = hit
                pin_terms[i] = term
                flags[i] = FLAG_PIN_PERMANENT if tier == "permanent" else FLAG_PIN_EVENT

    # 2. Apply salient decay ONLY to non-pinned historical blocks (dedicated pinned lane is immune)
    if apply_salient_decay_before_pos is not None:
        for i, pos in enumerate(starts):
            if pos < apply_salient_decay_before_pos and int(flags[i]) not in (
                FLAG_SINK,
                FLAG_PIN_PERMANENT,
                FLAG_PIN_EVENT,
            ):
                scores[i] = scores[i] * budget.salient_decay

    sink_b = budget.sink_tokens // bs
    recent_b = budget.recent_tokens // bs
    mid_cap = budget.total_blocks - sink_b - recent_b
    max_pin = min(budget.max_pin_blocks, max(0, mid_cap))

    kept: set[int] = set()
    final_flags = flags.clone()

    # Lane A: Sink blocks (earliest global blocks, never evicted)
    for i in range(min(sink_b, nb)):
        kept.add(i)
        final_flags[i] = FLAG_SINK

    # Lane B: Recent blocks (latest tail blocks)
    recent_indices: List[int] = []
    if recent_b > 0:
        for i in range(max(0, nb - recent_b), nb):
            if i not in kept:
                kept.add(i)
                recent_indices.append(i)
                # Preserve pinned metadata if a pinned block is currently in the recent tail
                if int(final_flags[i]) not in (FLAG_PIN_PERMANENT, FLAG_PIN_EVENT):
                    final_flags[i] = FLAG_RECENT

    # Lane C: Dedicated non-decaying pinned lane with same-term refresh
    # Group all pinned candidates (excluding sink; recent blocks can hold a pin too, we count unique middle slots)
    by_term_perm: Dict[str, List[int]] = {}
    by_term_evt: Dict[str, List[int]] = {}
    for i in range(nb):
        if i in kept and int(final_flags[i]) == FLAG_SINK:
            continue
        f = int(final_flags[i])
        term = pin_terms[i]
        if not term:
            continue
        if f == FLAG_PIN_PERMANENT:
            by_term_perm.setdefault(term, []).append(i)
        elif f == FLAG_PIN_EVENT:
            by_term_evt.setdefault(term, []).append(i)

    def _select_term_blocks(indices: List[int]) -> List[int]:
        # Same-term refresh: keep newest up to per_term_cap (ascending starts => tail is newest)
        ordered = sorted(indices, key=lambda idx: starts[idx])
        if len(ordered) <= budget.per_term_cap:
            return ordered
        return ordered[-budget.per_term_cap :]

    selected_perm: List[int] = []
    for term in sorted(by_term_perm):
        for idx in _select_term_blocks(by_term_perm[term]):
            if idx not in kept:
                selected_perm.append(idx)

    selected_evt: List[int] = []
    for term in sorted(by_term_evt):
        if term in by_term_perm:
            continue
        for idx in _select_term_blocks(by_term_evt[term]):
            if idx not in kept:
                selected_evt.append(idx)

    # Priority: permanent always beats event; if a tier exceeds max_pin, newest blocks win (tie-break ascending pos)
    if len(selected_perm) > max_pin:
        selected_perm.sort(key=lambda idx: (-starts[idx], idx))
        selected_perm = selected_perm[:max_pin]
    pin_room_left = max(0, max_pin - len(selected_perm))
    if len(selected_evt) > pin_room_left:
        selected_evt.sort(key=lambda idx: (-starts[idx], idx))
        selected_evt = selected_evt[:pin_room_left]

    pinned_kept = selected_perm + selected_evt
    for idx in pinned_kept:
        kept.add(idx)

    # Lane D: Salient blocks fill the remaining budget up to total_blocks
    rem_slots = max(0, budget.total_blocks - len(kept))
    scores_list = scores.tolist()
    salient_picked = 0
    if rem_slots > 0:
        cands = [i for i in range(nb) if i not in kept]
        cands.sort(key=lambda idx: (-scores_list[idx], starts[idx]))
        for idx in cands[:rem_slots]:
            kept.add(idx)
            final_flags[idx] = FLAG_SALIENT
            pin_terms[idx] = ""
            salient_picked += 1

    # Strictly ascending chronological order
    keep_idx = sorted(kept)
    keep_b_t = torch.tensor(keep_idx, dtype=torch.long)
    tok_idx = torch.cat(
        [torch.arange(b * bs, (b + 1) * bs, dtype=torch.long) for b in keep_idx],
        dim=0,
    )

    k_new = state.k_pre.index_select(1, tok_idx).contiguous()
    v_new = state.v.index_select(1, tok_idx).contiguous()
    bk_new = state.bk_pre.index_select(0, keep_b_t).contiguous()
    st_new = state.orig_block_starts.index_select(0, keep_b_t).contiguous()
    sc_new = scores.index_select(0, keep_b_t).contiguous()
    fl_new = final_flags.index_select(0, keep_b_t).contiguous()
    pt_new = [pin_terms[i] for i in keep_idx]

    n_perm = sum(1 for i in keep_idx if int(final_flags[i]) == FLAG_PIN_PERMANENT)
    n_evt = sum(1 for i in keep_idx if int(final_flags[i]) == FLAG_PIN_EVENT)

    return (
        QSALayerState(
            k_pre=k_new,
            v=v_new,
            bk_pre=bk_new,
            orig_block_starts=st_new,
            scores=sc_new,
            flags=fl_new,
            pin_terms=pt_new,
        ),
        {
            "kept_blocks": len(keep_idx),
            "pinned_permanent": n_perm,
            "pinned_event": n_evt,
            "salient_blocks": salient_picked,
        },
    )


# ---------------------------------------------------------------------------
# .memt v2 manifest & atomic persistence
# ---------------------------------------------------------------------------
@dataclass
class MemtV2Meta:
    project_id: str
    chapter_id: str
    base_model_id: str
    base_model_config_sha256: str
    source_final_sha256: str
    committed_tokens: int
    arch_signature: str = DEFAULT_ARCH_SIGNATURE
    weight_quant_mode: str = "nvfp4-w4a4"
    rope_mode: str = "prefix_compact"
    chunk_size: int = 4096
    parent_snapshot_sha256: Optional[str] = None
    memt_adapter_id: str = "none"
    memt_adapter_sha256: str = "none"
    pinned_terms: List[Dict[str, str]] = field(default_factory=list)
    pinned_terms_sha256: str = field(default_factory=lambda: sha256_bytes(b"[]"))
    budget: QSASparseBudget = field(default_factory=QSASparseBudget)


def compute_snapshot_sha256(manifest_without_self: Dict[str, Any]) -> str:
    canonical = json.dumps(
        manifest_without_self, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return sha256_bytes(canonical)


def verify_manifest_self_hash(manifest: Dict[str, Any]) -> None:
    if manifest.get("format_version") != FORMAT_VERSION:
        raise MemtError(
            409,
            "unsupported_format_version",
            f"Unsupported format_version={manifest.get('format_version')!r}, expected {FORMAT_VERSION!r}.",
        )
    if manifest.get("marker_stripped") is not True:
        raise MemtError(409, "marker_not_stripped", "Manifest does not certify marker_stripped=true.")
    recorded = manifest.get("snapshot_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        raise MemtError(409, "invalid_manifest_sha", "Manifest missing 64-hex snapshot_sha256.")
    body = {k: v for k, v in manifest.items() if k != "snapshot_sha256"}
    recomputed = compute_snapshot_sha256(body)
    if recorded != recomputed:
        raise MemtError(
            409,
            "manifest_hash_mismatch",
            f"Manifest self-hash mismatch: recorded={recorded} recomputed={recomputed}",
        )


def save_memt_v2_snapshot(
    out_dir: str | Path,
    meta: MemtV2Meta,
    gdn_temporal: torch.Tensor,
    conv_q: torch.Tensor,
    conv_k: torch.Tensor,
    conv_v: torch.Tensor,
    qsa_k_pre: torch.Tensor,
    qsa_v: torch.Tensor,
    qsa_bk_pre: torch.Tensor,
    qsa_block_orig_pos: torch.Tensor,
    qsa_block_scores: torch.Tensor,
    qsa_block_flags: Optional[torch.Tensor] = None,
    qsa_block_pin_term_idx: Optional[torch.Tensor] = None,
    ple_short_conv: Optional[torch.Tensor] = None,
    ple_ngram_context: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Atomically write a memt-v2 snapshot directory and return its manifest.

    Expected shapes (TP-agnostic):
      gdn_temporal:       [L_gdn, H_v, dv, dk]
      conv_q / k / v:     [L_gdn, C_q/k/v, 3]
      qsa_k_pre / qsa_v:  [L_qsa, H_kv, M, D] (M divisible by block_size=4)
      qsa_bk_pre:         [L_qsa, M//4, d_ix]
      qsa_block_orig_pos: [L_qsa, M//4] or [M//4] int64
      qsa_block_scores:   [L_qsa, M//4] or [M//4] float32
    """
    assert_valid_project_id(meta.project_id)
    assert_valid_chapter_id(meta.chapter_id)
    import torch
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bs = meta.budget.block_size
    assert qsa_k_pre.ndim == 4 and qsa_v.shape == qsa_k_pre.shape, (
        f"qsa_k_pre/qsa_v shape mismatch: {tuple(qsa_k_pre.shape)} vs {tuple(qsa_v.shape)}"
    )
    L_qsa, H_kv, M, D_head = qsa_k_pre.shape
    assert M % bs == 0, f"QSA kept_tokens M={M} must be divisible by block_size={bs}"
    nb = M // bs
    assert qsa_bk_pre.ndim == 3 and qsa_bk_pre.shape[0] == L_qsa and qsa_bk_pre.shape[1] == nb, (
        f"qsa_bk_pre expected [{L_qsa}, {nb}, d_ix], got {tuple(qsa_bk_pre.shape)}"
    )

    # 1. Pack GDN + PLE tensors
    gdn_q, gdn_sc = quantize_gdn_state(gdn_temporal)
    gdn_tensors: Dict[str, torch.Tensor] = {
        "gdn.qdata": gdn_q.cpu().contiguous(),
        "gdn.scale": gdn_sc.cpu().contiguous(),
        "gdn.conv_q": conv_q.to(torch.bfloat16).cpu().contiguous(),
        "gdn.conv_k": conv_k.to(torch.bfloat16).cpu().contiguous(),
        "gdn.conv_v": conv_v.to(torch.bfloat16).cpu().contiguous(),
    }
    if ple_short_conv is not None:
        assert ple_short_conv.shape[-1] == FLASH_NEXT_PLE_SHORT_CONV_W
        gdn_tensors["ple.short_conv_state"] = ple_short_conv.to(torch.bfloat16).cpu().contiguous()
    if ple_ngram_context is not None:
        assert ple_ngram_context.shape == (FLASH_NEXT_NGRAM_CONTEXT_LEN,)
        gdn_tensors["ple.ngram_context"] = ple_ngram_context.to(torch.int64).cpu().contiguous()

    # 2. Pack QSA sparse pre-RoPE int8 tensors
    k_q, k_sc = quantize_qsa_tensor(qsa_k_pre, dim=-1)
    v_q, v_sc = quantize_qsa_tensor(qsa_v, dim=-1)
    bk_q, bk_sc = quantize_qsa_tensor(qsa_bk_pre, dim=-1)
    qsa_tensors: Dict[str, torch.Tensor] = {
        "qsa.k_qdata": k_q.cpu().contiguous(),
        "qsa.k_scale": k_sc.cpu().contiguous(),
        "qsa.v_qdata": v_q.cpu().contiguous(),
        "qsa.v_scale": v_sc.cpu().contiguous(),
        "qsa.bk_qdata": bk_q.cpu().contiguous(),
        "qsa.bk_scale": bk_sc.cpu().contiguous(),
        "qsa.block_orig_pos": qsa_block_orig_pos.to(torch.int64).cpu().contiguous(),
        "qsa.block_scores": qsa_block_scores.to(torch.float32).cpu().contiguous(),
    }
    if qsa_block_flags is not None:
        qsa_tensors["qsa.block_flags"] = qsa_block_flags.to(torch.uint8).cpu().contiguous()
    if qsa_block_pin_term_idx is not None:
        qsa_tensors["qsa.block_pin_term_idx"] = qsa_block_pin_term_idx.to(torch.int32).cpu().contiguous()

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.tmp.", dir=out_path.parent))
    try:
        gdn_file = tmp_dir / "gdn_state.safetensors"
        save_file(gdn_tensors, str(gdn_file))
        gdn_sha = sha256_file(gdn_file)

        qsa_file = tmp_dir / "qsa_sparse_kv.safetensors"
        save_file(qsa_tensors, str(qsa_file))
        qsa_sha = sha256_file(qsa_file)

        manifest_body: Dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "project_id": meta.project_id,
            "chapter_id": meta.chapter_id,
            "base_model_id": meta.base_model_id,
            "base_model_config_sha256": meta.base_model_config_sha256,
            "arch_signature": meta.arch_signature,
            "weight_quant_mode": meta.weight_quant_mode,
            "rope_mode": meta.rope_mode,
            "memt_adapter_id": meta.memt_adapter_id,
            "memt_adapter_sha256": meta.memt_adapter_sha256,
            "parent_snapshot_sha256": meta.parent_snapshot_sha256,
            "source_final_sha256": meta.source_final_sha256,
            "marker_stripped": True,
            "committed_tokens": int(meta.committed_tokens),
            "chunk_size": int(meta.chunk_size),
            "gdn": {
                "num_layers": int(gdn_q.shape[0]),
                "num_heads": int(gdn_q.shape[1]),
                "head_v_dim": int(gdn_q.shape[2]),
                "head_k_dim": int(gdn_q.shape[3]),
                "axis_order": "L_H_dv_dk",
                "quant_format": "int8_per_head_k",
                "scale_dtype": "float32",
                "has_ple_short_conv": ple_short_conv is not None,
                "ple_layer_idx": FLASH_NEXT_PLE_LAYER_IDX,
                "ple_short_conv_width": FLASH_NEXT_PLE_SHORT_CONV_W,
                "has_ple_ngram_context": ple_ngram_context is not None,
                "file_sha256": gdn_sha,
            },
            "qsa_sparse_kv": {
                "enabled": True,
                "eviction_policy": EVICTION_POLICY_V1,
                "rope_storage": "pre_rope",
                "block_size": int(bs),
                "budget_tokens": int(meta.budget.total_tokens),
                "sink_tokens": int(meta.budget.sink_tokens),
                "recent_tokens": int(meta.budget.recent_tokens),
                "max_pin_blocks": int(meta.budget.max_pin_blocks),
                "per_term_cap": int(meta.budget.per_term_cap),
                "salient_decay": float(meta.budget.salient_decay),
                "kept_tokens": int(M),
                "num_layers": int(L_qsa),
                "num_kv_heads": int(H_kv),
                "head_dim": int(D_head),
                "index_head_dim": int(qsa_bk_pre.shape[2]),
                "dtype": "int8_per_token",
                "scale_dtype": "float32",
                "pinned_terms": list(meta.pinned_terms),
                "pinned_terms_sha256": meta.pinned_terms_sha256,
                "file_sha256": qsa_sha,
            },
            "e_dyn": {
                "enabled": False,
                "key_scheme": "none",
                "num_entries": 0,
                "file_sha256": None,
            },
        }
        snapshot_sha = compute_snapshot_sha256(manifest_body)
        manifest = dict(manifest_body, snapshot_sha256=snapshot_sha)
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Atomic directory replace: swap into place without leaving a gap
        if out_path.exists():
            old_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.old.", dir=out_path.parent))
            os.rmdir(old_dir)
            os.replace(out_path, old_dir)
            try:
                os.replace(tmp_dir, out_path)
            except Exception:
                os.replace(old_dir, out_path)
                raise
            shutil.rmtree(old_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, out_path)
        return manifest
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def verify_memt_v2_dir(
    snapshot_dir: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    expected_arch_signature: Optional[str] = None,
    expected_adapter_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed verification of manifest.json + gdn_state.safetensors + qsa_sparse_kv.safetensors."""
    root = Path(snapshot_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise MemtError(404, "snapshot_not_found", f"Snapshot not found: {root.name}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise MemtError(409, "corrupt_manifest", f"Invalid JSON in manifest.json: {exc}") from exc

    verify_manifest_self_hash(manifest)

    if expected_sha256 is not None and manifest["snapshot_sha256"] != expected_sha256:
        raise MemtError(
            409,
            "snapshot_sha256_mismatch",
            f"Snapshot SHA-256 mismatch: expected={expected_sha256} actual={manifest['snapshot_sha256']}",
        )
    if expected_arch_signature is not None and manifest.get("arch_signature") != expected_arch_signature:
        raise MemtError(
            409,
            "arch_signature_mismatch",
            f"Arch signature mismatch: expected={expected_arch_signature} actual={manifest.get('arch_signature')}",
        )
    if expected_adapter_sha256 is not None and manifest.get("memt_adapter_sha256") != expected_adapter_sha256:
        raise MemtError(
            409,
            "adapter_sha256_mismatch",
            f"Adapter SHA-256 mismatch: expected={expected_adapter_sha256} actual={manifest.get('memt_adapter_sha256')}",
        )

    gdn_path = root / "gdn_state.safetensors"
    if not gdn_path.is_file():
        raise MemtError(409, "missing_gdn_state", "Missing gdn_state.safetensors")
    if sha256_file(gdn_path) != manifest["gdn"]["file_sha256"]:
        raise MemtError(409, "gdn_sha256_mismatch", "gdn_state.safetensors SHA-256 mismatch")

    qsa_meta = manifest.get("qsa_sparse_kv") or {}
    if not qsa_meta.get("enabled"):
        raise MemtError(409, "missing_qsa_sparse_kv", "memt-v2 requires qsa_sparse_kv.enabled=true")
    qsa_path = root / "qsa_sparse_kv.safetensors"
    if not qsa_path.is_file():
        raise MemtError(409, "missing_qsa_sparse_kv", "Missing qsa_sparse_kv.safetensors")
    if sha256_file(qsa_path) != qsa_meta["file_sha256"]:
        raise MemtError(409, "qsa_sha256_mismatch", "qsa_sparse_kv.safetensors SHA-256 mismatch")

    if manifest.get("e_dyn", {}).get("enabled"):
        raise MemtError(409, "edyn_retired", "e_dyn is permanently disabled in memt-v2")

    return manifest


def load_and_verify_memt_v2_snapshot(
    snapshot_dir: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    expected_arch_signature: Optional[str] = None,
    expected_adapter_sha256: Optional[str] = None,
    out_dtype: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Verify all hashes (fail-closed HTTP 404/409) and return (manifest, gdn_state, qsa_state)."""
    import torch
    from safetensors.torch import load_file

    if out_dtype is None:
        out_dtype = torch.bfloat16
    root = Path(snapshot_dir)
    manifest = verify_memt_v2_dir(
        root,
        expected_sha256=expected_sha256,
        expected_arch_signature=expected_arch_signature,
        expected_adapter_sha256=expected_adapter_sha256,
    )

    raw_gdn = load_file(str(root / "gdn_state.safetensors"))
    gdn_state: Dict[str, torch.Tensor] = {
        "gdn.temporal": dequantize_gdn_state(raw_gdn["gdn.qdata"], raw_gdn["gdn.scale"], torch.float32),
        "gdn.conv_q": raw_gdn["gdn.conv_q"],
        "gdn.conv_k": raw_gdn["gdn.conv_k"],
        "gdn.conv_v": raw_gdn["gdn.conv_v"],
    }
    if "ple.short_conv_state" in raw_gdn:
        gdn_state["ple.short_conv_state"] = raw_gdn["ple.short_conv_state"]
    if "ple.ngram_context" in raw_gdn:
        gdn_state["ple.ngram_context"] = raw_gdn["ple.ngram_context"]

    raw_qsa = load_file(str(root / "qsa_sparse_kv.safetensors"))
    qsa_state: Dict[str, torch.Tensor] = {
        "qsa.k_pre": dequantize_qsa_tensor(raw_qsa["qsa.k_qdata"], raw_qsa["qsa.k_scale"], out_dtype),
        "qsa.v": dequantize_qsa_tensor(raw_qsa["qsa.v_qdata"], raw_qsa["qsa.v_scale"], out_dtype),
        "qsa.bk_pre": dequantize_qsa_tensor(raw_qsa["qsa.bk_qdata"], raw_qsa["qsa.bk_scale"], out_dtype),
        "qsa.block_orig_pos": raw_qsa["qsa.block_orig_pos"],
        "qsa.block_scores": raw_qsa["qsa.block_scores"],
    }
    if "qsa.block_flags" in raw_qsa:
        qsa_state["qsa.block_flags"] = raw_qsa["qsa.block_flags"]
    if "qsa.block_pin_term_idx" in raw_qsa:
        qsa_state["qsa.block_pin_term_idx"] = raw_qsa["qsa.block_pin_term_idx"]

    return manifest, gdn_state, qsa_state
