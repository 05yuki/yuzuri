"""HTTP wire contract (C-1 headers + extra_body.memory + C-0 SSE chunk.model fallback).

Enforces every locked contract invariant:
  - Request:
      C-1 headers: X-Yuzuri-Memory-Mode, X-Yuzuri-Memory-Snapshot-Path, X-Yuzuri-Memory-Snapshot-Sha256
      JSON body:   extra_body.memory / memory = {"mode", "snapshot_path", "snapshot_sha256"}
      * Equivalent; if both are present and disagree -> HTTP 400
      * mode == "disabled" with non-empty path or sha256 -> HTTP 400 (Proofreader fail-closed guard)
      * mode == "readonly" without valid path + 64-hex sha256 -> HTTP 400
      * Unknown mode -> HTTP 400
  - Response:
      C-1 headers:
        X-Yuzuri-Memory-Mode: readonly | disabled
        X-Yuzuri-Memory-Snapshot-Path: <logical_key> | ""
        X-Yuzuri-Memory-Sha256: <64hex> | ""
        X-Yuzuri-Memory-Adapter-Sha256: <64hex | none> | ""
        X-Yuzuri-Memory-Prefix-Tokens: <int>
      C-0 fallback in SSE chunk.model and JSON model:
        readonly -> <base_model>#mem=ro:<snap16>:<adp16|none>
        disabled -> <base_model>#mem=off
      Non-streaming JSON:
        Adds top-level "yuzuri_memory" object; NEVER alters usage.prompt_tokens.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from yuzuri.memt.format import MemtError, validate_logical_key

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQ_HEADER_MODE = "x-yuzuri-memory-mode"
REQ_HEADER_PATH = "x-yuzuri-memory-snapshot-path"
REQ_HEADER_SHA = "x-yuzuri-memory-snapshot-sha256"

RESP_HEADER_MODE = "X-Yuzuri-Memory-Mode"
RESP_HEADER_PATH = "X-Yuzuri-Memory-Snapshot-Path"
RESP_HEADER_SHA = "X-Yuzuri-Memory-Sha256"
RESP_HEADER_ADAPTER_SHA = "X-Yuzuri-Memory-Adapter-Sha256"
RESP_HEADER_PREFIX_TOKENS = "X-Yuzuri-Memory-Prefix-Tokens"


@dataclass(frozen=True)
class MemoryMountDirective:
    mode: str  # "readonly" | "disabled"
    snapshot_path: Optional[str] = None
    snapshot_sha256: Optional[str] = None


@dataclass(frozen=True)
class MemoryMountReceipt:
    mode: str  # "readonly" | "disabled"
    snapshot_path: Optional[str] = None
    snapshot_sha256: Optional[str] = None
    adapter_sha256: Optional[str] = None
    prefix_tokens: int = 0

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "snapshot_path": self.snapshot_path,
            "snapshot_sha256": self.snapshot_sha256,
            "memt_adapter_sha256": self.adapter_sha256,
            "prefix_tokens": int(self.prefix_tokens),
        }

    def to_response_headers(self) -> Dict[str, str]:
        return {
            RESP_HEADER_MODE: self.mode,
            RESP_HEADER_PATH: self.snapshot_path or "",
            RESP_HEADER_SHA: self.snapshot_sha256 or "",
            RESP_HEADER_ADAPTER_SHA: self.adapter_sha256 or "",
            RESP_HEADER_PREFIX_TOKENS: str(int(self.prefix_tokens)),
        }


def _clean_opt(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _extract_from_headers(headers: Mapping[str, str]) -> Optional[Tuple[Optional[str], Optional[str], Optional[str]]]:
    lower = {k.lower(): v for k, v in headers.items()}
    has_any = any(k in lower for k in (REQ_HEADER_MODE, REQ_HEADER_PATH, REQ_HEADER_SHA))
    if not has_any:
        return None
    return (
        _clean_opt(lower.get(REQ_HEADER_MODE)),
        _clean_opt(lower.get(REQ_HEADER_PATH)),
        _clean_opt(lower.get(REQ_HEADER_SHA)),
    )


def _extract_from_body(body: Optional[Dict[str, Any]]) -> Optional[Tuple[Optional[str], Optional[str], Optional[str]]]:
    if not isinstance(body, dict):
        return None
    mem = body.get("memory")
    if mem is None and isinstance(body.get("extra_body"), dict):
        mem = body["extra_body"].get("memory")
    if mem is None:
        return None
    if not isinstance(mem, dict):
        raise MemtError(400, "invalid_memory_body", "extra_body.memory / memory must be a JSON object.")
    return (
        _clean_opt(mem.get("mode")),
        _clean_opt(mem.get("snapshot_path")),
        _clean_opt(mem.get("snapshot_sha256")),
    )


def _validate_tuple(
    raw: Tuple[Optional[str], Optional[str], Optional[str]],
    source: str,
) -> MemoryMountDirective:
    mode, snap_path, snap_sha = raw
    if mode is None:
        raise MemtError(400, "missing_memory_mode", f"Missing memory mode in {source}.")
    mode_l = mode.lower()
    if mode_l == "disabled":
        # Fail-closed guard (Proofreader isolation): disabled MUST NOT carry path or sha256
        if snap_path is not None or snap_sha is not None:
            raise MemtError(
                400,
                "disabled_with_snapshot_fields",
                f"memory mode='disabled' in {source} must not specify snapshot_path or snapshot_sha256.",
            )
        return MemoryMountDirective(mode="disabled")
    if mode_l != "readonly":
        raise MemtError(
            400,
            "invalid_memory_mode",
            f"Unsupported memory mode {mode!r} in {source}: must be 'readonly' or 'disabled'.",
        )
    if snap_path is None or snap_sha is None:
        raise MemtError(
            400,
            "missing_readonly_fields",
            f"memory mode='readonly' in {source} requires both snapshot_path and snapshot_sha256.",
        )
    validate_logical_key(snap_path)
    sha_l = snap_sha.lower()
    if not HEX64_RE.match(sha_l):
        raise MemtError(
            400,
            "invalid_snapshot_sha256",
            f"Invalid snapshot_sha256 {snap_sha!r} in {source}: expected 64 lowercase hex chars.",
        )
    return MemoryMountDirective(mode="readonly", snapshot_path=snap_path, snapshot_sha256=sha_l)


def parse_memory_directive(
    headers: Mapping[str, str],
    body: Optional[Dict[str, Any]] = None,
) -> MemoryMountDirective:
    """Parse C-1 headers and/or extra_body.memory equivalently; disagreeing dual specs fail HTTP 400."""
    h_raw = _extract_from_headers(headers)
    b_raw = _extract_from_body(body)
    if h_raw is None and b_raw is None:
        return MemoryMountDirective(mode="disabled")

    h_dir = _validate_tuple(h_raw, "headers") if h_raw is not None else None
    b_dir = _validate_tuple(b_raw, "body") if b_raw is not None else None

    if h_dir is not None and b_dir is not None and h_dir != b_dir:
        raise MemtError(
            400,
            "memory_header_body_mismatch",
            f"X-Yuzuri-Memory-* headers ({h_dir}) disagree with extra_body.memory ({b_dir}).",
        )
    return h_dir if h_dir is not None else b_dir  # type: ignore[return-value]


def strip_memory_fields_from_body(body: Dict[str, Any]) -> Dict[str, Any]:
    """Return shallow copy of OpenAI request body with non-standard 'memory' stripped before SGLang validation."""
    cleaned = dict(body)
    cleaned.pop("memory", None)
    if isinstance(cleaned.get("extra_body"), dict) and "memory" in cleaned["extra_body"]:
        eb = dict(cleaned["extra_body"])
        eb.pop("memory", None)
        cleaned["extra_body"] = eb
    return cleaned


def format_c0_model_tag(base_model: str, receipt: MemoryMountReceipt) -> str:
    """Append deterministic C-0 receipt suffix to response model name."""
    # Avoid double-tagging if already suffixed
    clean_base = base_model.split("#mem=", 1)[0]
    if receipt.mode == "disabled":
        return f"{clean_base}#mem=off"
    snap16 = (receipt.snapshot_sha256 or "")[:16]
    adp = receipt.adapter_sha256 or "none"
    adp_tag = "none" if adp == "none" else adp[:16]
    return f"{clean_base}#mem=ro:{snap16}:{adp_tag}"


def decorate_json_response(payload: Dict[str, Any], receipt: MemoryMountReceipt) -> Dict[str, Any]:
    """Attach C-0 model suffix + yuzuri_memory metadata without altering usage.prompt_tokens."""
    out = dict(payload)
    if isinstance(out.get("model"), str):
        out["model"] = format_c0_model_tag(out["model"], receipt)
    out["yuzuri_memory"] = receipt.to_json_dict()
    return out


def uninflate_usage_prefix(obj: Dict[str, Any], receipt: MemoryMountReceipt) -> bool:
    """Subtract mounted prefix_tokens from SGLang's usage.prompt_tokens/total_tokens when prepended."""
    if receipt.mode != "readonly" or receipt.prefix_tokens <= 0:
        return False
    u = obj.get("usage")
    if not isinstance(u, dict):
        return False
    pt = u.get("prompt_tokens")
    if not isinstance(pt, int) or pt <= receipt.prefix_tokens:
        return False
    u["prompt_tokens"] = pt - receipt.prefix_tokens
    tt = u.get("total_tokens")
    if isinstance(tt, int) and tt > receipt.prefix_tokens:
        u["total_tokens"] = tt - receipt.prefix_tokens
    details = u.get("prompt_tokens_details")
    if isinstance(details, dict):
        ct = details.get("cached_tokens")
        if isinstance(ct, int) and ct >= receipt.prefix_tokens:
            details["cached_tokens"] = ct - receipt.prefix_tokens
    return True


def rewrite_sse_data_line(
    line: str,
    receipt: MemoryMountReceipt,
    *,
    adjust_prefix_usage: bool = False,
) -> str:
    """Rewrite a single SSE 'data: {...}' line to tag chunk.model with C-0 suffix and uninflate usage."""
    if not line.startswith("data:"):
        return line
    body = line[5:].strip()
    if not body or body == "[DONE]":
        return line
    try:
        obj = json.loads(body)
    except Exception:
        return line
    if not isinstance(obj, dict):
        return line
    changed = False
    if isinstance(obj.get("model"), str):
        obj["model"] = format_c0_model_tag(obj["model"], receipt)
        changed = True
    if adjust_prefix_usage and uninflate_usage_prefix(obj, receipt):
        changed = True
    if changed:
        return "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return line


def rewrite_sse_chunk(
    raw: bytes,
    receipt: MemoryMountReceipt,
    carry: str = "",
    *,
    adjust_prefix_usage: bool = False,
) -> Tuple[bytes, str]:
    """Stream-safe SSE chunk rewriter preserving line boundaries across arbitrary TCP frames."""
    text = carry + raw.decode("utf-8", errors="replace")
    if "\n" not in text:
        return b"", text
    lines = text.split("\n")
    rem = lines.pop()  # incomplete trailing line carried to next frame
    out_lines = []
    for ln in lines:
        has_cr = ln.endswith("\r")
        core = ln[:-1] if has_cr else ln
        rewritten = rewrite_sse_data_line(core, receipt, adjust_prefix_usage=adjust_prefix_usage)
        out_lines.append(rewritten + ("\r" if has_cr else ""))
    return ("\n".join(out_lines) + "\n").encode("utf-8"), rem
