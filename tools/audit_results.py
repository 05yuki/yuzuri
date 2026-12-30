#!/usr/bin/env python3
"""Automated cell-by-cell README.md regression & quick pre-check diff auditor.

Supports three verification modes (RULES.md 3.11):

1. Pre-launch 2-second dry-run plan diff (no GPU server needed; checks KV Pool, TP, and stop==None):
       python3 tools/audit_results.py --readme README.md --plan-dir <dry_run_dir> --allow-partial

2. Quick canary / single-row / live mid-pass cell diff (runs right after 1 canary row or per-row in a pass):
       python3 tools/audit_results.py --readme README.md --pass-dir <pass_dir> --allow-partial

3. Full-pass release gate (every row and every cell in README.md must be present, 0 errors, no regression):
       python3 tools/audit_results.py --readme README.md --pass-dir <pass_dir> --require-all-rows

Works with both Yuzuri's README.md (TP=2 / TP=1 tables) and the DeepSeek-V4.1 recipe README.md (10-row 1214 table).
Exit 0 when all audited rows pass without unexplained regression, 1 otherwise.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
from typing import Any

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclasses.dataclass
class BaselineRow:
    slug: str
    section: str
    label: str
    fmt_or_topo: str
    tp: int
    pool: int | None
    decode_primary: float | None  # single decode or post-prompt 'after' decode
    decode_cold: float | None     # optional 'before' decode when README lists 'before / after'
    prefill_35k: float | None
    prefill_131k: float | None
    long_decode: float | None
    nll: float | None


@dataclasses.dataclass
class CellDiff:
    metric: str
    baseline: str
    measured: str
    delta_str: str
    status: str  # "OK", "GAIN", "WARN", "REGR", "SKIP"


@dataclasses.dataclass
class RowAudit:
    slug: str
    label: str
    state: str  # "PASS", "WARN", "REGR", "FAIL", "MISSING"
    reason: str
    cells: list[CellDiff]


def _strip_md(text: str) -> str:
    s = MD_LINK_RE.sub(r"\1", text)
    s = s.replace("**", "").replace("`", "").strip()
    return re.sub(r"\s+", " ", s)


def _parse_float(cell: str) -> float | None:
    c = _strip_md(cell)
    if not c or c in ("—", "-", "N/A"):
        return None
    m = NUM_RE.search(c)
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


def _parse_int(cell: str) -> int | None:
    v = _parse_float(cell)
    return int(round(v)) if v is not None else None


def _parse_decode_cell(cell: str) -> tuple[float | None, float | None]:
    """Return (primary_warm_decode, optional_cold_before_decode) from '87.5' or '39.6 / 32.2 tok/s'."""
    c = _strip_md(cell)
    if "/" in c:
        left, right = c.split("/", 1)
        # Distinguish '61.9 / 61.9 tok/s' from plain '87.5 tok/s' (where '/' is in 'tok/s')
        left_num = NUM_RE.search(left)
        right_stripped = right.replace("tok/s", "")
        right_num = NUM_RE.search(right_stripped)
        if left_num and right_num:
            before = float(left_num.group(0).replace(",", ""))
            after = float(right_num.group(0).replace(",", ""))
            return after, before
    v = _parse_float(c)
    return v, None


def _infer_yuzuri_slug(tp: int, model: str, fmt: str) -> str:
    m = model.lower()
    f = fmt.lower()
    suf = f"-tp{tp}"
    on_suf = "-on" if tp == 2 else "1-on"
    if "qwen4" in m:
        return f"qwen4{suf}"
    if "flash-next" in m:
        if "gguf" in f:
            return f"fngguf{on_suf}"
        if "bf16" in f:
            return f"fnbf{on_suf}"
        return f"fn{on_suf}"
    if "gemma" in m:
        return f"gemma{on_suf}"
    if "glm-5.3" in m or "glm53" in m:
        return "glm-on" if tp == 2 else "glm1-on"
    if "422b" in m:
        return f"nemo422{suf}"
    if "nemochonk" in m or "95b" in m:
        return f"nemo{suf}"
    if "deepseek-v4.1" in m and "iq1_s" in f:
        return "iq1s-tp2" if tp == 2 else "iq1s-s1-256g"
    slug_base = re.sub(r"[^a-z0-9]+", "-", m).strip("-")
    return f"{slug_base}{suf}"


def _infer_dsv41_slug(config_col: str, topo_col: str) -> tuple[str, int]:
    c = config_col.lower()
    t = topo_col.lower()
    tp = 2 if ("tp=2" in c or "2× gpu" in t or "2x gpu" in t) else 1
    mem_tag = "tp2" if tp == 2 else (
        "s1-64g" if "64 gb" in t else (
            "s1-128g" if "128 gb" in t else "s1-256g"
        )
    )
    if "mxfp4" in c:
        return ("v41-mxfp4-tp2" if tp == 2 else "v41-mxfp4-s1"), tp
    if "iq1_s" in c:
        return (f"iq1s-{mem_tag}"), tp
    if "iq2_xxs" in c or "gguf" in c:
        return ("v41-gguf-tp2" if tp == 2 else f"v41-gguf-{mem_tag}"), tp
    slug_base = re.sub(r"[^a-z0-9]+", "-", c).strip("-")
    return f"{slug_base}-{mem_tag}", tp


SLUG_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen4-tp1": ("qwen4-tp1", "qwen4tp1"),
    "gemma1-on": ("gemma1-on", "gemma1"),
    "nemo-tp2": ("nemo-tp2", "nemo2"),
    "nemo422-tp2": ("nemo422-tp2", "nemo422"),
    "iq1s-s1-256g": ("iq1s-s1-256g", "v41-iq1s-s1-256g", "iq1s-tp1"),
    "iq1s-tp2": ("iq1s-tp2", "v41-iq1s-tp2"),
    "iq1s-s1-128g": ("iq1s-s1-128g", "v41-iq1s-s1-128g"),
    "iq1s-s1-64g": ("iq1s-s1-64g", "v41-iq1s-s1-64g"),
}


def parse_readme_tables(readme_path: str) -> list[BaselineRow]:
    """Parse TP=2 / TP=1 or DeepSeek-V4.1-Flash-1214 Results tables from a Markdown README."""
    with open(readme_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    rows: list[BaselineRow] = []
    section = ""
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("#"):
            section = ln.lstrip("#").strip()
            i += 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*[-:]+", lines[i + 1].strip()):
            headers = [_strip_md(h).lower() for h in ln.strip("|").split("|")]
            i += 2
            # Layout A: Yuzuri README.md (Model | Expert format | Pool | Decode | 35K prefill | 131K prefill | Long decode)
            if len(headers) >= 7 and headers[0] == "model" and "pool" in headers[2] and "decode" in headers[3]:
                tp = 2 if "tp=2" in section.lower() else (1 if "tp=1" in section.lower() else 1)
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if len(cells) >= 7:
                        model_s = _strip_md(cells[0])
                        fmt_s = _strip_md(cells[1])
                        dec_p, dec_c = _parse_decode_cell(cells[3])
                        slug = _infer_yuzuri_slug(tp, model_s, fmt_s)
                        rows.append(
                            BaselineRow(
                                slug=slug,
                                section=section,
                                label=f"{model_s} [{fmt_s}] (TP={tp})",
                                fmt_or_topo=fmt_s,
                                tp=tp,
                                pool=_parse_int(cells[2]),
                                decode_primary=dec_p,
                                decode_cold=dec_c,
                                prefill_35k=_parse_float(cells[4]),
                                prefill_131k=_parse_float(cells[5]),
                                long_decode=_parse_float(cells[6]),
                                nll=None,
                            )
                        )
                    i += 1
                continue
            # Layout B: DeepSeek-V4.1 recipe 1214 table
            if len(headers) >= 7 and headers[0].startswith("config") and "decode" in headers[2] and "mean nll" in headers[6]:
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if len(cells) >= 7:
                        cfg_s = _strip_md(cells[0])
                        topo_s = _strip_md(cells[1])
                        slug, tp = _infer_dsv41_slug(cfg_s, topo_s)
                        dec_p, dec_c = _parse_decode_cell(cells[2])
                        rows.append(
                            BaselineRow(
                                slug=slug,
                                section="DeepSeek-V4.1-1214",
                                label=f"{cfg_s} ({topo_s})",
                                fmt_or_topo=topo_s,
                                tp=tp,
                                pool=1048576,
                                decode_primary=dec_p,
                                decode_cold=dec_c,
                                prefill_35k=_parse_float(cells[3]),
                                prefill_131k=_parse_float(cells[4]),
                                long_decode=_parse_float(cells[5]),
                                nll=_parse_float(cells[6]),
                            )
                        )
                    i += 1
                continue
        i += 1
    return rows


def _resolve_row_dir(base_dir: str, slug: str, row_map: dict[str, str]) -> str | None:
    if slug in row_map:
        cand = os.path.join(base_dir, row_map[slug]) if not os.path.isabs(row_map[slug]) else row_map[slug]
        return cand if os.path.exists(cand) else None
    for alias in SLUG_ALIASES.get(slug, (slug,)):
        cand = os.path.join(base_dir, alias)
        if os.path.exists(cand):
            return cand
    return None


def _read_measured_row(row_dir: str) -> dict[str, Any]:
    """Read check.json, quick.out, nll.out, first.out, and serve.txt from a pass row directory."""
    data: dict[str, Any] = {
        "up": False,
        "model": None,
        "pool": None,
        "decode": None,
        "decode_after": None,
        "prefill_35k": None,
        "prefill_131k": None,
        "long_decode": None,
        "nll": None,
        "errors": None,
        "first_ok": None,
    }
    check_path = os.path.join(row_dir, "check.json")
    if os.path.isfile(check_path) and os.path.getsize(check_path) > 0:
        try:
            with open(check_path, encoding="utf-8") as f:
                cj = json.load(f)
            r = cj.get("rows") or {}
            data["model"] = cj.get("model")
            data["up"] = bool(r)
            if cj.get("pool"):
                data["pool"] = int(cj["pool"])
            data["decode"] = r.get("decode")
            data["decode_after"] = r.get("decode after the prompts")
            data["prefill_35k"] = r.get("prefill 35000 #2") if r.get("prefill 35000 #2") is not None else r.get("prefill 35000 #1")
            data["prefill_131k"] = r.get("prefill 131072")
            data["long_decode"] = r.get("decode at 131072")
            if "errors" in cj:
                data["errors"] = int(cj["errors"])
        except (OSError, ValueError):
            pass

    quick_path = os.path.join(row_dir, "quick.out")
    if os.path.isfile(quick_path) and os.path.getsize(quick_path) > 0:
        with open(quick_path, encoding="utf-8", errors="replace") as f:
            qtxt = f.read()
        if data["pool"] is None:
            m = re.search(r"^pool:\s*(\d+)\s+tokens", qtxt, re.MULTILINE)
            if m:
                data["pool"] = int(m.group(1))
        if not data["up"]:
            for key, pat in (
                ("decode", r"^\s*decode\s+([\d.]+)\s+tok/s"),
                ("decode_after", r"^\s*decode after the prompts\s+([\d.]+)\s+tok/s"),
                ("prefill_35k", r"^\s*prefill 35000 #2\s+([\d.]+)\s+tok/s"),
                ("prefill_131k", r"^\s*prefill 131072\s+([\d.]+)\s+tok/s"),
                ("long_decode", r"^\s*decode at 131072\s+([\d.]+)\s+tok/s"),
            ):
                m = re.search(pat, qtxt, re.MULTILINE)
                if m:
                    data[key] = float(m.group(1))
                    data["up"] = True
            if data["prefill_35k"] is None:
                m = re.search(r"^\s*prefill 35000 #1\s+([\d.]+)\s+tok/s", qtxt, re.MULTILINE)
                if m:
                    data["prefill_35k"] = float(m.group(1))
        if data["errors"] is None:
            m = re.search(r"server log, during the check:\s*(\d+)\s+error lines", qtxt)
            if m:
                data["errors"] = int(m.group(1))

    serve_path = os.path.join(row_dir, "serve.txt")
    if data["pool"] is None and os.path.isfile(serve_path):
        with open(serve_path, encoding="utf-8", errors="replace") as f:
            stxt = f.read()
        m = re.search(r"context\s+(\d+)\s+\(pool\s*=\s*context\)", stxt)
        if not m:
            m = re.search(r"against context\s+(\d+)", stxt)
        if m:
            data["pool"] = int(m.group(1))

    nll_path = os.path.join(row_dir, "nll.out")
    if os.path.isfile(nll_path) and os.path.getsize(nll_path) > 0:
        with open(nll_path, encoding="utf-8", errors="replace") as f:
            ntxt = f.read()
        m = re.search(r"mean NLL\s+([-+]?\d+(?:\.\d+)?|nan|inf)", ntxt, re.IGNORECASE)
        if m:
            data["nll"] = float(m.group(1))

    first_path = os.path.join(row_dir, "first.out")
    if os.path.isfile(first_path) and os.path.getsize(first_path) > 0:
        with open(first_path, encoding="utf-8", errors="replace") as f:
            ftxt = f.read()
        m = re.search(r"first token:\s*(\d+)\s+of\s+(\d+)\s+pairs agree", ftxt)
        if m:
            data["first_ok"] = int(m.group(1)) == int(m.group(2))

    return data


def _compare_rate(
    metric: str,
    base_val: float | None,
    meas_val: float | None,
    max_drop_pct: float,
    warn_drop_pct: float,
) -> CellDiff:
    if base_val is None:
        return CellDiff(metric, "—", f"{meas_val:.1f}" if meas_val is not None else "—", "—", "SKIP")
    if meas_val is None:
        return CellDiff(metric, f"{base_val:.1f}", "MISSING", "MISSING", "REGR")
    pct = (meas_val - base_val) / base_val * 100.0 if base_val > 0 else 0.0
    if pct < -max_drop_pct:
        st = "REGR"
    elif pct < -warn_drop_pct:
        st = "WARN"
    elif pct >= 5.0:
        st = "GAIN"
    else:
        st = "OK"
    return CellDiff(metric, f"{base_val:.1f}", f"{meas_val:.1f}", f"{pct:+.1f}%", st)


def _fatal_server_error(directory):
    path = os.path.join(directory, "server.log")
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as log:
        return any(b"Fatal Python error:" in line or b"Segfault encountered" in line for line in log)


def _regrow_stat(directory):
    path = os.path.join(directory, "server.log")
    if not os.path.isfile(path):
        return None
    worst = None
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            match = re.search(
                r"lend \d+ after a window it stood through \(\d+\): (\d+) slots mapped and filled again beside \d+ in ([\d.]+) ms",
                line,
            )
            if match:
                slots, ms = int(match.group(1)), float(match.group(2))
                if worst is None or ms > worst[0]:
                    worst = (ms, slots)
    return worst


def _e2e_internals(directory):
    """Extract key E2E internal health metrics from server.log for fast regression checks."""
    out = {
        "regrow_ms": None,
        "regrow_slots": None,
        "round_ms": None,
        "gpu_hit_pct": None,
        "period": None,
        "rounds": {},
        "prefill_chunks": 0,
    }
    if not isinstance(directory, (str, bytes, os.PathLike)):
        return out
    path = os.path.join(directory, "server.log")
    rg = _regrow_stat(directory)
    out["regrow_ms"] = rg[0] if rg else None
    out["regrow_slots"] = rg[1] if rg else None
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            m_round = re.search(
                r"dynamic round (\d+): the GPU took ([\d.]+)%.*?period (\d+),.*?a round ([\d.]+) ms",
                line,
            )
            if m_round:
                rnum = int(m_round.group(1))
                hit = float(m_round.group(2))
                per = int(m_round.group(3))
                rms = float(m_round.group(4))
                out["gpu_hit_pct"] = hit
                out["period"] = per
                out["round_ms"] = rms
                out["rounds"][rnum] = (hit, per, rms)
            else:
                m_round2 = re.search(r"dynamic round (\d+): the GPU took ([\d.]+)%.*?a round ([\d.]+) ms", line)
                if m_round2:
                    rnum = int(m_round2.group(1))
                    hit = float(m_round2.group(2))
                    rms = float(m_round2.group(3))
                    out["gpu_hit_pct"] = hit
                    out["round_ms"] = rms
                    out["rounds"][rnum] = (hit, None, rms)
            m_pf = re.search(r"Prefill batch, #new-seq: \d+, #new-token: (\d+),", line)
            if m_pf and int(m_pf.group(1)) >= 2000:
                out["prefill_chunks"] += 1
    return out


def _check_e2e_internals(current, reference, before=None, after=None):
    """Compare internal E2E health metrics (regrow stall, round latency, GPU hit%) against REF."""
    old = _e2e_internals(reference)
    new = _e2e_internals(current)
    issues = []
    old_rg, new_rg = old["regrow_ms"], new["regrow_ms"]
    old_sl, new_sl = old["regrow_slots"], new["regrow_slots"]
    if old_rg is not None and new_rg is not None and new_rg - old_rg > 400.0:
        old_per = old_rg / max(old_sl or 1, 1)
        new_per = new_rg / max(new_sl or 1, 1)
        # Expanding hot-lend slots (via P11B VRAM savings or idle prefix reclaim)
        # adds VMM map/pin time but pays off when it expands slots >10% and
        # materially improves long decode (>1% vs REF).
        reclaim_paid_off = (
            old_sl is not None
            and new_sl is not None
            and new_sl > old_sl * 1.10
            and before is not None
            and after is not None
            and before.get("long_decode") is not None
            and after.get("long_decode") is not None
            and float(after["long_decode"]) > float(before["long_decode"]) * 1.01
        )
        if new_per > old_per * 1.15 and not reclaim_paid_off:
            issues.append(
                f"regrow stall regressed ({old_rg:.0f} ms/{old_sl} -> {new_rg:.0f} ms/{new_sl}, "
                f"{old_per:.3f} -> {new_per:.3f} ms/slot)"
            )
    common_rounds = set(old["rounds"]) & set(new["rounds"])
    if common_rounds:
        r = max(common_rounds)
        old_hit, old_p, old_rm = old["rounds"][r]
        new_hit, new_p, new_rm = new["rounds"][r]
    else:
        old_rm, new_rm = old["round_ms"], new["round_ms"]
        old_hit, new_hit = old["gpu_hit_pct"], new["gpu_hit_pct"]
        old_p, new_p = old["period"], new["period"]
    if old_rm is not None and new_rm is not None and new_rm - old_rm > 2.0 and new_rm > old_rm * 1.50:
        issues.append(f"hot-lend round latency regressed ({old_rm:.2f} -> {new_rm:.2f} ms)")
    if old_hit is not None and new_hit is not None and old_hit - new_hit > 8.0:
        issues.append(f"hot-lend GPU hit dropped ({old_hit:.1f}% -> {new_hit:.1f}%)")
    if (
        old_p is not None
        and new_p is not None
        and old_hit is not None
        and new_hit is not None
        and new_p >= old_p * 1.8
        and new_hit < old_hit
    ):
        issues.append(
            f"hot-lend period stretched ({old_p} -> {new_p}) with lower GPU hit ({old_hit:.1f}% -> {new_hit:.1f}%)"
        )
    return issues


def _packed_row(directory):
    path = os.path.join(directory, "server.log")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            match = re.search(r"p12-linear: (\d+) layers.*?([\d.]+) MiB bf16 -> ([\d.]+) MiB", line)
            if match:
                return tuple(map(float, match.groups()))
    return None


def _topology(directory):
    path = os.path.join(directory, "serve.txt")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            match = re.search(r"\btp (\d+):.*?threads (\d+) on nodes (\[[\d, ]+\])", line)
            if match:
                return int(match[1]), int(match[2]), tuple(map(int, match[3][1:-1].split(",")))
    return None


def _expert_io(directory, live=False):
    # Compare configured concurrency and actual capacity, independent of
    # Linux device numbering and rounded drive probe throughput.
    values = set()
    path = os.path.join(directory, "server.log" if live else "serve.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as log:
            for line in log:
                if live:
                    match = re.search(r"\[kt-([\w-]+)-cache\] (\d+) slots of ([\d.]+) MiB", line)
                    if match:
                        values.add((match[1], int(match[2]), float(match[3])))
                else:
                    values.update(re.findall(r"\b(KT_\w+_READERS|KT_MXFP4_CACHE_PIECE_KIB)=(\d+)", line))
    if any(item[0] == "KT_MXFP4_CACHE_READERS" for item in values):
        if not any(item[0] == "KT_MXFP4_CACHE_PIECE_KIB" for item in values):
            values.add(("KT_MXFP4_CACHE_PIECE_KIB", "1024"))  # legacy kt-kernel default
    return sorted(values)


def _drive_name(directory):
    path = os.path.join(directory, "serve.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as log:
            for line in log:
                m = re.search(r"drive reads \(([^)]+)\):", line)
                if m:
                    return m.group(1)
    return None


def _check_topology(current, reference):
    old = _topology(reference) if reference else None
    new = _topology(current)
    if not old or old != new:
        return f"missing or unmatched TP, threads, NUMA nodes ({old} -> {new})"
    old_io, new_io = _expert_io(reference), _expert_io(current)
    if old_io != new_io:
        old_drv, new_drv = _drive_name(reference), _drive_name(current)
        if old_drv and new_drv and old_drv != new_drv:
            old_map, new_map = dict(old_io), dict(new_io)
            same_keys = set(old_map) == set(new_map)
            same_piece = old_map.get("KT_MXFP4_CACHE_PIECE_KIB") == new_map.get("KT_MXFP4_CACHE_PIECE_KIB")
            readers_ok = all(int(v) >= 2 for k, v in new_map.items() if k.endswith("_READERS"))
            if same_keys and same_piece and readers_ok:
                return None
        return f"unmatched expert readers ({old_io} -> {new_io})"
    return None


def _check_packed_speed(current, reference):
    if not reference:
        return "missing packed reference row"
    issue = _check_topology(current, reference)
    issues = [issue] if issue else []
    old_cache, new_cache = _expert_io(reference, True), _expert_io(current, True)
    if old_cache != new_cache:
        issues.append(f"unmatched expert cache slots ({old_cache} -> {new_cache})")
    old, new = _packed_row(reference), _packed_row(current)
    before, after = _read_measured_row(reference), _read_measured_row(current)
    if not before["model"] or before["model"] != after["model"]:
        return "missing or unmatched model in check.json"
    if before["errors"] or not before["up"]:
        return "invalid reference run"
    if not old or not new or old[:2] != new[:2] or not before["pool"] or before["pool"] != after["pool"]:
        return "missing or unmatched packed layer totals or pool"
    if new[2] < old[2]:
        a, b = before["decode"], after["decode"]
        if not (a and b and 0 < float(a) < float(b) < float("inf")):
            issues.append(f"packed {old[2]} -> {new[2]} MiB without faster decode ({a} -> {b})")
        a, b = before["long_decode"], after["long_decode"]
        if a is not None and not (b and 0 < float(a) < float(b) < float("inf")):
            issues.append(f"packed {old[2]} -> {new[2]} MiB without faster long decode ({a} -> {b})")
    if before.get("nll") is not None and after.get("nll") is not None:
        if float(after["nll"]) - float(before["nll"]) > 0.05:
            issues.append(f"NLL degraded from reference ({float(before['nll']):.4f} -> {float(after['nll']):.4f})")
    issues.extend(_check_e2e_internals(current, reference, before=before, after=after))
    return "; ".join(issues) or None


def audit_pass_rows(
    baselines: list[BaselineRow],
    pass_dir: str,
    row_map: dict[str, str] | None = None,
    allow_partial: bool = False,
    max_drop_pct: float = 5.0,
    warn_drop_pct: float = 2.0,
    max_nll_drift: float = 0.0050,
    reference_dir: str | None = None,
) -> list[RowAudit]:
    """Audit pass_dir rows cell-by-cell against parsed README baselines."""
    row_map = row_map or {}
    audits: list[RowAudit] = []

    for b in baselines:
        rdir = _resolve_row_dir(pass_dir, b.slug, row_map)
        if rdir is None:
            if allow_partial:
                continue
            audits.append(RowAudit(b.slug, b.label, "MISSING", "row directory not found in pass_dir", []))
            continue

        m = _read_measured_row(rdir)
        if not m["up"]:
            audits.append(RowAudit(b.slug, b.label, "FAIL", "server NOT UP or check.json/quick.out missing", []))
            continue

        reasons: list[str] = []
        if reference_dir:
            issue = _check_packed_speed(rdir, _resolve_row_dir(reference_dir, b.slug, row_map))
            if issue:
                reasons.append(issue)
        if _fatal_server_error(rdir):
            reasons.append("fatal server error including shutdown")
        if m["errors"] is not None and m["errors"] > 0:
            reasons.append(f"{m['errors']} server log error(s)")
        if m["first_ok"] is False:
            reasons.append("first-token agreement failed")

        cells: list[CellDiff] = []
        # 1. KV Pool
        if b.pool is not None:
            if m["pool"] is None:
                cells.append(CellDiff("Pool", str(b.pool), "?", "?", "WARN"))
            elif m["pool"] < b.pool:
                cells.append(CellDiff("Pool", str(b.pool), str(m["pool"]), f"{m['pool'] - b.pool:+d}", "REGR"))
            else:
                cells.append(CellDiff("Pool", str(b.pool), str(m["pool"]), "0" if m["pool"] == b.pool else f"{m['pool'] - b.pool:+d}", "OK"))

        # 2. Decode (when both 'decode' and 'decode after the prompts' exist, compare warm/max appropriately)
        if m["decode_after"] is not None and m["decode"] is not None:
            # Legacy 2-decode run: if README had before/after, compare warm against primary ('after');
            # if README had single peak/warm decode, take max(decode, decode_after) as warm settled rate.
            meas_dec = float(m["decode_after"]) if b.decode_cold is not None else float(max(m["decode"], m["decode_after"]))
        else:
            meas_dec = m["decode_after"] if m["decode_after"] is not None else m["decode"]
        cells.append(_compare_rate("Decode", b.decode_primary, meas_dec, max_drop_pct, warn_drop_pct))

        # 3. 35K prefill, 131K prefill, Long decode
        cells.append(_compare_rate("35K prefill", b.prefill_35k, m["prefill_35k"], max_drop_pct, warn_drop_pct))
        cells.append(_compare_rate("131K prefill", b.prefill_131k, m["prefill_131k"], max_drop_pct, warn_drop_pct))
        cells.append(_compare_rate("Long decode", b.long_decode, m["long_decode"], max_drop_pct, warn_drop_pct))

        # 4. Mean NLL (if measured or required by README)
        if m["nll"] is not None and not math.isfinite(m["nll"]):
            cells.append(CellDiff("NLL", f"{b.nll:.4f}" if b.nll else "finite", str(m["nll"]), "NaN/Inf", "REGR"))
        elif b.nll is not None:
            if m["nll"] is None:
                cells.append(CellDiff("NLL", f"{b.nll:.4f}", "MISSING", "MISSING", "REGR"))
            else:
                dn = m["nll"] - b.nll
                st = "REGR" if abs(dn) > max_nll_drift else "OK"
                cells.append(CellDiff("NLL", f"{b.nll:.4f}", f"{m['nll']:.4f}", f"{dn:+.4f}", st))
        elif m["nll"] is not None:
            cells.append(CellDiff("NLL", "—", f"{m['nll']:.4f}", "finite", "OK"))

        regr_cells = [c for c in cells if c.status == "REGR"]
        warn_cells = [c for c in cells if c.status == "WARN"]
        if reasons:
            state = "FAIL"
        elif regr_cells:
            state = "REGR"
            reasons.append(", ".join(f"{c.metric} ({c.delta_str})" for c in regr_cells))
        elif warn_cells:
            state = "WARN"
            reasons.append(", ".join(f"{c.metric} ({c.delta_str})" for c in warn_cells))
        else:
            state = "PASS"

        audits.append(RowAudit(b.slug, b.label, state, "; ".join(reasons), cells))

    return audits


def audit_plan_dry_runs(
    baselines: list[BaselineRow],
    plan_dir: str,
    row_map: dict[str, str] | None = None,
    allow_partial: bool = True,
    reference_dir: str | None = None,
) -> list[RowAudit]:
    """2-second pre-launch dry-run plan audit: check plan.json / serve.txt KV Pool, TP, and stop==None."""
    row_map = row_map or {}
    audits: list[RowAudit] = []
    for b in baselines:
        rdir = _resolve_row_dir(plan_dir, b.slug, row_map)
        if rdir is None:
            json_cand = os.path.join(plan_dir, f"{b.slug}.json")
            if os.path.isfile(json_cand):
                rdir = json_cand
            else:
                if allow_partial:
                    continue
                audits.append(RowAudit(b.slug, b.label, "MISSING", "dry-run plan not found", []))
                continue

        if reference_dir:
            issue = _check_topology(rdir, _resolve_row_dir(reference_dir, b.slug, row_map))
            if issue:
                audits.append(RowAudit(b.slug, b.label, "FAIL", issue, []))
                continue
        plan_obj: dict[str, Any] = {}
        if os.path.isfile(rdir) and rdir.endswith(".json"):
            with open(rdir, encoding="utf-8") as f:
                plan_obj = json.load(f)
        elif os.path.isdir(rdir):
            pj = os.path.join(rdir, "plan.json")
            if os.path.isfile(pj):
                with open(pj, encoding="utf-8") as f:
                    plan_obj = json.load(f)

        stop_msg = plan_obj.get("stop")
        if stop_msg:
            audits.append(RowAudit(b.slug, b.label, "FAIL", f"launch plan stopped: {stop_msg}", []))
            continue

        cells: list[CellDiff] = []
        meas_pool = plan_obj.get("context")
        if meas_pool is None and os.path.isdir(rdir):
            meas_pool = _read_measured_row(rdir).get("pool")

        if b.pool is not None:
            if meas_pool is None:
                cells.append(CellDiff("Pool", str(b.pool), "?", "?", "WARN"))
            elif int(meas_pool) < b.pool:
                cells.append(CellDiff("Pool", str(b.pool), str(meas_pool), f"{int(meas_pool) - b.pool:+d}", "REGR"))
            else:
                cells.append(CellDiff("Pool", str(b.pool), str(meas_pool), "0" if int(meas_pool) == b.pool else f"{int(meas_pool) - b.pool:+d}", "OK"))

        meas_tp = plan_obj.get("tp")
        if meas_tp is not None:
            st = "OK" if int(meas_tp) == b.tp else "REGR"
            cells.append(CellDiff("TP", str(b.tp), str(meas_tp), "match" if st == "OK" else "mismatch", st))

        regrs = [c for c in cells if c.status == "REGR"]
        state = "REGR" if regrs else "PASS"
        reason = ", ".join(f"{c.metric} ({c.delta_str})" for c in regrs)
        audits.append(RowAudit(b.slug, b.label, state, reason, cells))

    return audits


def format_markdown_report(audits: list[RowAudit]) -> str:
    lines = [
        "| Slug | Status | Pool | Decode | 35K prefill | 131K prefill | Long decode | NLL | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in audits:
        by_m = {c.metric: c for c in a.cells}

        def fmt_c(name: str) -> str:
            c = by_m.get(name)
            if c is None:
                return "—"
            if c.status == "SKIP":
                return c.measured
            if name == "Pool":
                return c.measured if c.status == "OK" else f"{c.baseline}->{c.measured} ({c.status})"
            return f"{c.measured} ({c.delta_str})"

        lines.append(
            f"| `{a.slug}` | **{a.state}** | {fmt_c('Pool')} | {fmt_c('Decode')} | {fmt_c('35K prefill')} | "
            f"{fmt_c('131K prefill')} | {fmt_c('Long decode')} | {fmt_c('NLL')} | {a.reason or 'OK'} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Automated cell-by-cell README.md regression & quick pre-check diff auditor.")
    p.add_argument(
        "--readme",
        action="append",
        required=True,
        help="Path to README.md containing Results tables (repeatable for yuzuri + recipe README)",
    )
    p.add_argument("--reference-dir", help="Matched packed pass with server logs. Smaller weights require faster decode.")
    p.add_argument("--pass-dir", help="Pass output directory containing per-row benchmark outputs")
    p.add_argument("--plan-dir", help="Dry-run plan directory (<2s pre-launch KV Pool / sizing audit)")
    p.add_argument("--row-map", help="Optional JSON file mapping canonical row slugs to subdirectory names")
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Audit only rows present in --pass-dir / --plan-dir (for 1-row quick canary or mid-pass incremental checks)",
    )
    p.add_argument(
        "--require-all-rows",
        action="store_true",
        help="Require every row in --readme to be present and passing (release gate, default when --allow-partial is unset)",
    )
    p.add_argument("--max-drop-pct", type=float, default=5.0, help="Max allowed throughput drop %% before REGR (default: 5.0)")
    p.add_argument("--warn-drop-pct", type=float, default=2.0, help="Throughput drop %% threshold for WARN (default: 2.0)")
    p.add_argument("--max-nll-drift", type=float, default=0.0050, help="Max allowed |served - baseline| NLL drift (default: 0.0050)")
    p.add_argument("--json", action="store_true", help="Emit JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.pass_dir and not args.plan_dir:
        raise SystemExit("error: specify --pass-dir <dir> and/or --plan-dir <dir>")

    baselines: list[BaselineRow] = []
    seen_slugs: set[str] = set()
    for rp in args.readme:
        for row in parse_readme_tables(rp):
            # Keep distinct table entries when both Yuzuri README (iq1s-tp2 without NLL) and recipe README (iq1s-tp2 with NLL) are passed:
            # prefer the entry with NLL populated so the stricter check wins.
            if row.slug in seen_slugs:
                for idx, prev in enumerate(baselines):
                    if prev.slug == row.slug and prev.nll is None and row.nll is not None:
                        baselines[idx] = row
                continue
            seen_slugs.add(row.slug)
            baselines.append(row)

    row_map: dict[str, str] = {}
    if args.row_map:
        with open(args.row_map, encoding="utf-8") as f:
            row_map = json.load(f)

    allow_partial = bool(args.allow_partial and not args.require_all_rows)
    audits: list[RowAudit] = []
    if args.plan_dir:
        audits.extend(audit_plan_dry_runs(baselines, args.plan_dir, row_map=row_map, allow_partial=allow_partial,
                                         reference_dir=args.reference_dir))
    if args.pass_dir:
        audits.extend(
            audit_pass_rows(
                baselines,
                args.pass_dir,
                row_map=row_map,
                allow_partial=allow_partial,
                max_drop_pct=args.max_drop_pct,
                warn_drop_pct=args.warn_drop_pct,
                reference_dir=args.reference_dir,
                max_nll_drift=args.max_nll_drift,
            )
        )

    if not audits:
        print("AUDIT FAIL: 0 matching rows found to audit", file=sys.stderr)
        return 1

    bad = [a for a in audits if a.state in ("FAIL", "REGR", "MISSING")]
    warns = [a for a in audits if a.state == "WARN"]

    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(bad) == 0,
                    "audited_rows": len(audits),
                    "fail_or_regr_count": len(bad),
                    "warn_count": len(warns),
                    "rows": [dataclasses.asdict(a) for a in audits],
                },
                indent=2,
            )
        )
    else:
        print(format_markdown_report(audits))
        status = "AUDIT PASS" if not bad else "AUDIT FAIL"
        print(f"\n{status}: {len(audits)} row(s) audited, {len(bad)} failed/regressed, {len(warns)} warning(s)")

    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
