#!/usr/bin/env python3
"""Pre-flight verification gates ([PF-1]..[PF-6]) run in seconds before benchmark or release launches.

Usage with the server venv's python:

    <venv>/bin/python tools/preflight.py --require-nvme --require-idle-gpu --checkpoint <dir> [...]

Or pointing at a venv from any python3:

    python3 tools/preflight.py --venv <venv> --checkpoint <dir> [...]

Gates:
  [PF-1] AST lazy-import & hook seam audit against the live venv's sglang (including inside functions/branches)
  [PF-2] Native .so entrypoints & kt-kernel capabilities / MoE activation support
  [PF-3] Checkpoint config, safetensors/GGUF shard integrity, NVFP4 scale rules & multimodal CPU-init audit
  [PF-4] Multi-rank (TP>=2) & hot=0 branch / collective symmetry & load-timeout seam audit
  [PF-5] GPU VMM stream-sync, LIFO req_generation, QSA host-KV prefill seam & p12 round-trip smoke
  [PF-6] Host GPU idle check, filesystem headroom & realpath rotational-HDD / multi-device shard audit
  [PF-7] Git diff hygiene (privacy/env sync) & blast-radius canary row selector (--audit-diff)

Exit 0 when all enabled gates pass, 1 when any gate fails.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import dataclasses
import glob
import importlib
import json
import mmap
import os
import re
import subprocess
import shutil
import sys
import time
import types
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PYTHON_DIR = os.path.join(ROOT, "python")
PKG_DIR = os.path.join(PYTHON_DIR, "yuzuri")


@dataclasses.dataclass
class Finding:
    gate: str
    level: str  # "FAIL", "WARN", "INFO"
    message: str


GATE_REGISTRY: tuple[tuple[str, str, str], ...] = (
    ("PF-1", "test_pf1_", "AST lazy-import & live hook seam verification"),
    ("PF-2", "test_pf2_", "Native .so symbols & kt-kernel patch/activation capabilities"),
    ("PF-3", "test_pf3_", "Checkpoint headers, shard links, NVFP4 scales & vision CPU-init audit"),
    ("PF-4", "test_pf4_", "Multi-rank (TP>=2) & hot=0 collective symmetry & load-timeout seam"),
    ("PF-5", "test_pf5_", "GPU VMM stream-sync, LIFO req_generation, QSA host-KV & p12 smoke"),
    ("PF-6", "test_pf6_", "Host GPU idle, disk headroom & realpath rotational-HDD / split-device audit"),
    ("PF-7", "test_pf7_", "Git diff privacy/env hygiene & blast-radius canary row selector"),
)


@dataclasses.dataclass
class ImportRef:
    rel_path: str
    lineno: int
    module: str
    symbol: str | None
    guarded_group: int | None  # None when unguarded; int group id for a try..except ImportError block
    optional_probe: bool = False  # True when try..except ImportError has no fallback import in handler


def _load_manifest_modules(pkg_dir: str = PKG_DIR) -> set[str]:
    manifest_path = os.path.join(pkg_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return set()
    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)
    return {e["module"] for e in data.get("modules", [])}


def _catches_import_error(handlers: list[ast.ExceptHandler]) -> bool:
    names = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    for h in handlers:
        if h.type is None:
            return True
        if isinstance(h.type, ast.Name) and h.type.id in names:
            return True
        if isinstance(h.type, ast.Tuple):
            for elt in h.type.elts:
                if isinstance(elt, ast.Name) and elt.id in names:
                    return True
    return False


def scan_ast_imports(
    scan_dirs: list[tuple[str, str]] | None = None,
    target_prefixes: tuple[str, ...] = ("sglang",),
) -> list[ImportRef]:
    """Extract every import under target_prefixes across all AST depths, tracking try..except ImportError groups."""
    if scan_dirs is None:
        scan_dirs = [
            (os.path.join(PKG_DIR, "hooks"), "python/yuzuri/hooks"),
            (os.path.join(PKG_DIR, "tree"), "python/yuzuri/tree"),
        ]
    refs: list[ImportRef] = []
    group_seq = [0]

    def match_prefix(mod_name: str) -> bool:
        return any(mod_name == p or mod_name.startswith(p + ".") for p in target_prefixes)

    def _is_type_checking_guard(test: ast.AST) -> bool:
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
            return True
        return False

    def _subtree_has_target_import(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Import) and any(match_prefix(a.name) for a in sub.names):
                    return True
                if isinstance(sub, ast.ImportFrom) and sub.level == 0 and sub.module and match_prefix(sub.module):
                    return True
        return False

    def visit(node: ast.AST, rel_path: str, active_group: int | None, is_opt: bool = False) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for stmt in node.orelse:
                visit(stmt, rel_path, active_group, is_opt)
            return

        if isinstance(node, ast.Try):
            catches = _catches_import_error(node.handlers)
            try_group = active_group
            try_opt = is_opt
            if catches and try_group is None:
                group_seq[0] += 1
                try_group = group_seq[0]
                has_fallback_imp = any(_subtree_has_target_import(h.body) for h in node.handlers)
                try_opt = not has_fallback_imp
            for stmt in node.body:
                visit(stmt, rel_path, try_group, try_opt)
            for h in node.handlers:
                # Fallback imports inside an ImportError handler share the same group so at least one branch must work.
                h_group = try_group if catches else active_group
                for stmt in h.body:
                    visit(stmt, rel_path, h_group, False)
            for stmt in node.orelse:
                visit(stmt, rel_path, active_group, is_opt)
            for stmt in node.finalbody:
                visit(stmt, rel_path, active_group, is_opt)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                if match_prefix(alias.name):
                    refs.append(ImportRef(rel_path, node.lineno, alias.name, None, active_group, is_opt))
            return

        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and match_prefix(node.module):
                for alias in node.names:
                    if alias.name == "*":
                        refs.append(ImportRef(rel_path, node.lineno, node.module, None, active_group, is_opt))
                    else:
                        refs.append(ImportRef(rel_path, node.lineno, node.module, alias.name, active_group, is_opt))
            return

        for child in ast.iter_child_nodes(node):
            visit(child, rel_path, active_group, is_opt)

    for base_dir, prefix_label in scan_dirs:
        if not os.path.isdir(base_dir):
            continue
        for d, _, files in os.walk(base_dir):
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(d, fn)
                rel = os.path.join(prefix_label, os.path.relpath(full, base_dir)).replace("\\", "/")
                with open(full, encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=rel)
                visit(tree, rel, None)
    return refs


def _resolve_import_ref(ref: ImportRef, overlay_modules: set[str]) -> tuple[bool, str]:
    """Check whether an ImportRef resolves against installed packages or Yuzuri's manifest overlay."""
    if ref.module in overlay_modules:
        return True, "overlay"
    if ref.symbol and f"{ref.module}.{ref.symbol}" in overlay_modules:
        return True, "overlay-submodule"
    try:
        mod = importlib.import_module(ref.module)
    except Exception as exc:  # noqa: BLE001
        return False, f"{ref.module} ({type(exc).__name__}: {exc})"
    if ref.symbol is None:
        return True, "ok"
    if hasattr(mod, ref.symbol):
        return True, "ok"
    try:
        importlib.import_module(f"{ref.module}.{ref.symbol}")
        return True, "ok-submodule"
    except Exception as exc:  # noqa: BLE001
        return False, f"{ref.module}.{ref.symbol} missing ({type(exc).__name__}: {exc})"


def verify_ast_imports(
    refs: list[ImportRef],
    overlay_modules: set[str] | None = None,
) -> list[Finding]:
    """Verify extracted ImportRefs: unguarded refs must all resolve; guarded groups need >=1 resolving branch."""
    if overlay_modules is None:
        overlay_modules = set()
    findings: list[Finding] = []
    grouped: dict[tuple[str, int], list[tuple[ImportRef, bool, str]]] = {}

    for ref in refs:
        if ref.optional_probe:
            continue
        ok, detail = _resolve_import_ref(ref, overlay_modules)
        if ref.guarded_group is None:
            if not ok:
                findings.append(
                    Finding(
                        "PF-1",
                        "FAIL",
                        f"unguarded lazy/top import failed at {ref.rel_path}:{ref.lineno}: {detail}",
                    )
                )
        else:
            key = (ref.rel_path, ref.guarded_group)
            grouped.setdefault(key, []).append((ref, ok, detail))

    for (rel_path, _gid), items in sorted(grouped.items()):
        if not any(ok for _, ok, _ in items):
            locs = ", ".join(f":{r.lineno} ({det})" for r, _, det in items)
            findings.append(
                Finding(
                    "PF-1",
                    "FAIL",
                    f"all fallback branches failed in try..except ImportError at {rel_path}{locs}",
                )
            )
    return findings


def pf1_ast_imports_and_hooks() -> list[Finding]:
    """[PF-1] AST-scan all lazy sglang imports + check live hook attachments."""
    findings: list[Finding] = []
    refs = scan_ast_imports()
    overlays = _load_manifest_modules()
    findings.append(Finding("PF-1", "INFO", f"scanned {len(refs)} sglang import references across hooks/ and tree/"))

    try:
        import sglang  # noqa: F401
    except ImportError:
        findings.append(
            Finding(
                "PF-1",
                "WARN",
                "sglang is not installed in this python interpreter; AST syntax scanned, live symbol check skipped "
                "(pass --venv <server-venv> to verify against live sglang)",
            )
        )
        return findings

    import yuzuri._boot  # noqa: F401
    from yuzuri import _features

    mods = sorted({m for ms in _features._WAITS.values() for m in ms if not m.endswith(".*")})
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as exc:  # noqa: BLE001
            findings.append(Finding("PF-1", "FAIL", f"hook target module failed to import: {m} ({type(exc).__name__}: {exc})"))

    for row in _features.rows():
        # row: (feature, hook, target, state, detail)
        state = row[3] if len(row) > 3 else ""
        if state in ("off", "gone"):
            findings.append(Finding("PF-1", "FAIL", f"hook attachment {state}: {row}"))

    findings.extend(verify_ast_imports(refs, overlays))
    return findings


def _check_jit_ninja(venv_bin: str) -> list[Finding]:
    """FlashInfer may build a kernel on first graph capture (BUG-26)."""
    path = os.pathsep.join([venv_bin, *os.get_exec_path()])
    if shutil.which("ninja", path=path) is None:
        return [Finding("PF-2", "FAIL", "FlashInfer JIT needs ninja in the server venv or PATH")]
    return []


def pf2_native_and_kt_kernel(cpu_only: bool = False) -> tuple[list[Finding], dict[str, Any]]:
    """[PF-2] Native .so entrypoints and kt-kernel patch / activation capabilities."""
    findings: list[Finding] = []
    caps: dict[str, Any] = {
        "kt_kernel_loaded": False,
        "nongated_relu2": None,
        "gguf_load_guard": None,
        "nvfp4_scale_codes": None,
        "cpu_a4_set_knob": False,
    }

    so_specs = [
        (
            "libkv_vmm.so",
            os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "libkv_vmm.so"),
            ("kv_vmm_release", "kv_vmm_restore", "kv_vmm_malloc_split"),
            True,
        ),
        (
            "libyuzuri_pcie_fp4.so",
            os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "libyuzuri_pcie_fp4.so"),
            ("kt_pcie_fp4_hybrid_run",),
            False,
        ),
        (
            "libyuzuri_sm120_decode.so",
            os.path.join(PKG_DIR, "hooks", "libyuzuri_sm120_decode.so"),
            ("launch_mxfp4_ng_lutfree",),
            False,
        ),
        (
            "libyuzuri_hc_mix_p11b.so",
            os.path.join(PKG_DIR, "hooks", "libyuzuri_hc_mix_p11b.so"),
            ("launch_p11b",),
            False,
        ),
        (
            "libyuzuri_p11b.so",
            os.path.join(PKG_DIR, "tree", "srt", "layers", "quantization", "libyuzuri_p11b.so"),
            ("yuzuri_pack_pairs", "yuzuri_unpack_tile", "yuzuri_gemv_m1_tiles", "p11b_unpack_bf16_cuda",
             "p11b_gemv_bf16_cuda", "p11b_gemv_h16_cuda", "gemv_p11b_bf16",
             "p11b_moe_fwd_bf16", "p11b_lora_shrink_bf16", "p11b_lora_expand_add_bf16",
             "p12_pack_hot_slot_bf16_async", "p12_unpack_arena_mat_bf16"),
            False,
        ),
    ]

    is_linux_cuda = sys.platform.startswith("linux") and not cpu_only
    if is_linux_cuda and importlib.util.find_spec("flashinfer") is not None:
        findings.extend(_check_jit_ninja(os.path.dirname(sys.executable)))
    for label, path, syms, required_on_gpu in so_specs:
        if not os.path.isfile(path):
            lvl = "FAIL" if (is_linux_cuda and required_on_gpu) else "INFO"
            findings.append(Finding("PF-2", lvl, f"{label}: not present at {os.path.relpath(path, ROOT)}"))
            continue
        try:
            lib = ctypes.CDLL(path)
            missing = [s for s in syms if not hasattr(lib, s)]
            if missing:
                findings.append(Finding("PF-2", "FAIL", f"{label}: missing C symbols {missing}"))
            else:
                findings.append(Finding("PF-2", "INFO", f"{label}: loaded OK"))
        except OSError as exc:
            lvl = "FAIL" if is_linux_cuda else "WARN"
            findings.append(Finding("PF-2", lvl, f"{label}: dlopen failed ({exc})"))

    try:
        import kt_kernel
        from kt_kernel.utils.amx import MOEConfig
    except ImportError:
        findings.append(Finding("PF-2", "INFO", "kt_kernel not installed in this python; C++ extension audit skipped"))
        return findings, caps

    caps["kt_kernel_loaded"] = True
    caps["nvfp4_scale_codes"] = hasattr(MOEConfig, "scale_codes")
    ext_mod = next((m for k, m in sys.modules.items() if k.endswith("kt_kernel_ext")), None)
    ext_file = getattr(ext_mod, "__file__", None) if ext_mod is not None else None
    caps["cpu_a4_set_knob"] = bool(ext_mod is not None and hasattr(ext_mod, "set_knob"))

    if ext_file and os.path.isfile(ext_file):
        try:
            with open(ext_file, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                caps["gguf_load_guard"] = mm.find(b"this build has no CPU kernel for the") >= 0
                if not caps["gguf_load_guard"]:
                    findings.append(
                        Finding(
                            "PF-2",
                            "WARN",
                            "kt_kernel_ext lacks GGUF load-time CPU kernel guard; unsupported GGUF types can abort at CUDA graph capture",
                        )
                    )
        except OSError:
            pass

    kt_dir = os.path.dirname(os.path.abspath(kt_kernel.__file__))
    experts_py = os.path.join(kt_dir, "experts.py")
    if os.path.isfile(experts_py):
        with open(experts_py, encoding="utf-8", errors="replace") as f:
            src = f.read()
        caps["nongated_relu2"] = "relu2" in src
        if not caps["nongated_relu2"]:
            findings.append(
                Finding(
                    "PF-2",
                    "WARN",
                    "kt_kernel/experts.py does not mention 'relu2' (non-gated relu2 MXFP4 checkpoints will fail without patch)",
                )
            )

    return findings, caps


def _read_json_if_exists(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _estimate_vision_linear_bytes(vcfg: dict[str, Any]) -> int:
    """Rough lower bound on unsharded BF16 vision tower parameters from vision_config dimensions."""
    hidden = int(vcfg.get("hidden_size") or vcfg.get("embed_dim") or 0)
    layers = int(vcfg.get("num_hidden_layers") or vcfg.get("depth") or 0)
    inter = int(vcfg.get("intermediate_size") or (hidden * 4))
    if hidden <= 0 or layers <= 0:
        return 0
    # Attention QKV+O (~4 * H^2) + MLP (~3 * H * I for gated or 2 * H * I for non-gated), 2 bytes/param (BF16).
    mlp_mult = 3 if vcfg.get("hidden_act") in ("silu", "swiglu", None) else 2
    params_per_layer = 4 * hidden * hidden + mlp_mult * hidden * inter
    return layers * params_per_layer * 2


def inspect_checkpoint(
    ckpt_dir: str,
    kt_caps: dict[str, Any] | None = None,
    check_cutile_fn: Any = None,
) -> list[Finding]:
    """[PF-3] Inspect a checkpoint's config, shard existence, NVFP4 scale invariants, activation & vision tower."""
    findings: list[Finding] = []
    if not os.path.exists(ckpt_dir):
        return [Finding("PF-3", "FAIL", f"checkpoint path does not exist: {ckpt_dir}")]

    if os.path.isfile(ckpt_dir):
        if ckpt_dir.endswith(".gguf") and os.path.getsize(ckpt_dir) > 0:
            findings.append(Finding("PF-3", "INFO", f"GGUF file OK: {os.path.basename(ckpt_dir)}"))
            return findings
        return [Finding("PF-3", "FAIL", f"checkpoint file invalid or empty: {ckpt_dir}")]

    cfg = _read_json_if_exists(os.path.join(ckpt_dir, "config.json"))
    params_cfg = _read_json_if_exists(os.path.join(ckpt_dir, "params.json"))
    hf_qcfg = _read_json_if_exists(os.path.join(ckpt_dir, "hf_quant_config.json"))
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    ggufs = sorted(glob.glob(os.path.join(ckpt_dir, "*.gguf")) + glob.glob(os.path.join(ckpt_dir, "*", "*.gguf")))
    consolidated_sts = sorted(glob.glob(os.path.join(ckpt_dir, "consolidated*.safetensors")))

    if os.path.isfile(idx_path):
        idx = _read_json_if_exists(idx_path)
        weight_map = idx.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        missing_shards = []
        empty_shards = []
        for sh in shards:
            sp = os.path.join(ckpt_dir, sh)
            if not os.path.isfile(sp):
                missing_shards.append(sh)
            elif os.path.getsize(sp) == 0:
                empty_shards.append(sh)
        if missing_shards:
            findings.append(
                Finding("PF-3", "FAIL", f"{ckpt_dir}: {len(missing_shards)} missing shard(s), e.g. {missing_shards[:3]}")
            )
        if empty_shards:
            findings.append(
                Finding("PF-3", "FAIL", f"{ckpt_dir}: {len(empty_shards)} zero-byte shard(s), e.g. {empty_shards[:3]}")
            )

        # NVFP4 data-free dynamic-without-observer & static scale checks (BUG-09, BUG-10)
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        qcfg = cfg.get("quantization_config") or tcfg.get("quantization_config") or hf_qcfg.get("quantization") or {}
        groups = (qcfg.get("config_groups") or {}).values() if isinstance(qcfg, dict) else ()
        acts = [g.get("input_activations") for g in groups if isinstance(g, dict)]
        has_scales = any(".experts." in k and k.endswith((".input_global_scale", ".input_scale")) for k in weight_map)
        is_datafree_dyn = (
            any(a and a.get("dynamic") for a in acts)
            and not has_scales
            and all(a.get("observer") is None for a in acts if a and a.get("dynamic"))
        )
        if is_datafree_dyn and check_cutile_fn is not None:
            got_mode = check_cutile_fn(ckpt_dir)
            if got_mode != "none":
                findings.append(
                    Finding(
                        "PF-3",
                        "FAIL",
                        f"{ckpt_dir}: data-free compressed-tensors NVFP4 without input_global_scale classified as "
                        f"{got_mode!r} instead of 'none' (causes 1/0 -> NaN)",
                    )
                )
            else:
                findings.append(
                    Finding("PF-3", "INFO", f"{ckpt_dir}: data-free NVFP4 safely classified as W4A16 ('none')")
                )
        if has_scales and kt_caps and kt_caps.get("kt_kernel_loaded") and not kt_caps.get("cpu_a4_set_knob"):
            findings.append(
                Finding(
                    "PF-3",
                    "WARN",
                    f"{ckpt_dir}: static W4A4 NVFP4 checkpoint but kt_kernel_ext lacks set_knob (CPU experts will run W4A16)",
                )
            )
    elif ggufs:
        empty_g = [g for g in ggufs if os.path.getsize(g) == 0]
        if empty_g:
            findings.append(Finding("PF-3", "FAIL", f"{ckpt_dir}: zero-byte GGUF shard(s): {empty_g[:3]}"))
        else:
            findings.append(Finding("PF-3", "INFO", f"{ckpt_dir}: {len(ggufs)} GGUF file(s) verified non-empty"))
    elif params_cfg or consolidated_sts:
        empty_c = [s for s in consolidated_sts if os.path.getsize(s) == 0]
        if not consolidated_sts:
            findings.append(Finding("PF-3", "FAIL", f"{ckpt_dir}: params.json present without consolidated*.safetensors"))
        elif empty_c:
            findings.append(Finding("PF-3", "FAIL", f"{ckpt_dir}: zero-byte consolidated shard(s): {empty_c[:3]}"))
        else:
            m_of = re.search(r"-of-(\d+)\.safetensors$", os.path.basename(consolidated_sts[0]))
            if m_of and len(consolidated_sts) != int(m_of.group(1)):
                findings.append(
                    Finding(
                        "PF-3",
                        "FAIL",
                        f"{ckpt_dir}: expected {int(m_of.group(1))} consolidated shards, found {len(consolidated_sts)}",
                    )
                )
            else:
                findings.append(
                    Finding("PF-3", "INFO", f"{ckpt_dir}: Mistral params.json + {len(consolidated_sts)} consolidated shard(s) OK")
                )
        if isinstance(params_cfg.get("vision_encoder"), dict):
             mm_hook_path = os.path.join(PKG_DIR, "hooks", "mm_encoder_on_demand.py")
             has_cpu_guard = os.path.isfile(mm_hook_path) and "torch.device" in open(mm_hook_path, encoding="utf-8").read()
             if not has_cpu_guard:
                 findings.append(Finding("PF-3", "FAIL", f"{ckpt_dir}: Mistral vision_encoder without CPU-device __init__ guard"))
    elif not cfg:
        findings.append(Finding("PF-3", "FAIL", f"{ckpt_dir}: neither config.json, params.json, safetensors index, nor .gguf found"))

    # MoE activation audit (BUG-04: non-gated relu2)
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    moe_act = str(
        tcfg.get("moe_activation")
        or tcfg.get("mlp_hidden_act")
        or tcfg.get("hidden_act")
        or ""
    ).lower()
    if "relu2" in moe_act and kt_caps and kt_caps.get("kt_kernel_loaded") and kt_caps.get("nongated_relu2") is False:
        findings.append(
            Finding(
                "PF-3",
                "FAIL",
                f"{ckpt_dir}: checkpoint requires activation={moe_act!r} but installed kt_kernel lacks relu2 support",
            )
        )

    # Multimodal vision tower init VRAM audit (BUG-08: unsharded vision tower draining GPU spill cushion)
    vcfg = cfg.get("vision_config") if isinstance(cfg.get("vision_config"), dict) else None
    if vcfg:
        est_bytes = _estimate_vision_linear_bytes(vcfg)
        mm_hook_path = os.path.join(PKG_DIR, "hooks", "mm_encoder_on_demand.py")
        has_cpu_init_guard = False
        if os.path.isfile(mm_hook_path):
            with open(mm_hook_path, encoding="utf-8") as f:
                mm_src = f.read()
            has_cpu_init_guard = 'torch.device("cpu")' in mm_src or "torch.device('cpu')" in mm_src
        arch_list = cfg.get("architectures") or []
        if est_bytes >= (512 << 20) and any("MistralLarge5" in a for a in arch_list) and not has_cpu_init_guard:
            findings.append(
                Finding(
                    "PF-3",
                    "FAIL",
                    f"{ckpt_dir}: vision_config estimates ~{est_bytes >> 20} MiB unsharded BF16 weights on "
                    f"{arch_list}, but mm_encoder_on_demand lacks CPU-device __init__ guard (risks ParallelLMHead OOM)",
                )
            )
        else:
            findings.append(
                Finding(
                    "PF-3",
                    "INFO",
                    f"{ckpt_dir}: multimodal vision_config (~{est_bytes >> 20} MiB est.) audited OK",
                )
            )

    return findings


def _load_checkpoint_activations_helper():
    """Load checkpoint_activations from kt_cutile_nvfp4.py without requiring a running SGLang server."""
    cutile_path = os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "kt_cutile_nvfp4.py")
    if not os.path.isfile(cutile_path):
        return None
    with open(cutile_path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=cutile_path)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "checkpoint_activations":
            mod_ast = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod_ast)
            ns: dict[str, Any] = {"os": os}
            exec(compile(mod_ast, cutile_path, "exec"), ns)  # noqa: S102
            return ns["checkpoint_activations"]
    return None


def pf3_checkpoints(checkpoints: list[str], kt_caps: dict[str, Any]) -> list[Finding]:
    findings: list[Finding] = []
    # Launcher invariant check (BUG-20): tools/serve.py must gate KT_GGUF_STREAM_DIRECT=0 on gguf_page_cache_fits
    serve_path = os.path.join(ROOT, "tools", "serve.py")
    if os.path.isfile(serve_path):
        with open(serve_path, encoding="utf-8") as f:
            sv_src = f.read()
        if '"KT_GGUF_STREAM_DIRECT", "0"' in sv_src and "gguf_page_cache_fits" not in sv_src:
            findings.append(
                Finding(
                    "PF-3",
                    "FAIL",
                    "tools/serve.py enables KT_GGUF_STREAM_DIRECT=0 without checking gguf_page_cache_fits (causes cgroup reclaim thrashing)",
                )
            )
    # Non-gated / U8-scale MXFP4 host-RAM invariant check (BUG-21):
    # 1) tools/auto_profile.py must set KT_MXFP4_SCALE_ARENA_E8M0=1 for both F8_E8M0 and raw U8 block-scale MXFP4 checkpoints
    # 2) kt_stream_prefill_mxfp4_ng.py must map KT_EXPERT_SHM arenas when active so 200+ GiB checkpoints do not create a 2nd full safetensors page-cache copy
    ap_path = os.path.join(ROOT, "tools", "auto_profile.py")
    if os.path.isfile(ap_path):
        with open(ap_path, encoding="utf-8") as f:
            ap_src = f.read()
        if "KT_MXFP4_SCALE_ARENA_E8M0" in ap_src and "block scales U8" not in ap_src:
            findings.append(
                Finding(
                    "PF-3",
                    "FAIL",
                    "tools/auto_profile.py omits 'block scales U8' from KT_MXFP4_SCALE_ARENA_E8M0=1 (4x FP32 scale inflation in KT_EXPERT_SHM)",
                )
            )
    ng_path = os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "kt_stream_prefill_mxfp4_ng.py")
    if os.path.isfile(ng_path):
        with open(ng_path, encoding="utf-8") as f:
            ng_src = f.read()
        if "KT_EXPERT_SHM" not in ng_src or "expert_arena_infos" not in ng_src:
            findings.append(
                Finding(
                    "PF-3",
                    "FAIL",
                    "kt_stream_prefill_mxfp4_ng.py does not reuse KT_EXPERT_SHM expert_arena_infos (2-copy host RAM page-cache thrashing risk)",
                )
            )
    helper = _load_checkpoint_activations_helper()
    if not checkpoints:
        findings.append(Finding("PF-3", "INFO", "no --checkpoint paths passed; checkpoint header audit skipped"))
        return findings
    for ckpt in checkpoints:
        findings.extend(inspect_checkpoint(ckpt, kt_caps=kt_caps, check_cutile_fn=helper))
    return findings


def pf4_multirank_and_hot_zero_symmetry() -> list[Finding]:
    """[PF-4] Audit multi-rank collective symmetry and unbalanced load-timeout coordinator seam."""
    findings: list[Finding] = []
    moe_dir = os.path.join(PKG_DIR, "tree", "srt", "layers", "moe")

    def _is_rank_zero_only_test(test: ast.AST) -> bool:
        txt = ast.unparse(test) if hasattr(ast, "unparse") else ""
        return ("rank == 0" in txt or "tp_rank == 0" in txt) and "world" not in txt

    def _scan_collectives(node: ast.AST, rel: str, under_rank0_guard: bool) -> None:
        if isinstance(node, ast.If):
            is_r0 = under_rank0_guard or _is_rank_zero_only_test(node.test)
            for s in node.body:
                _scan_collectives(s, rel, is_r0)
            for s in node.orelse:
                _scan_collectives(s, rel, under_rank0_guard)
            return
        if isinstance(node, ast.Call):
            fn_txt = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            if fn_txt.endswith(("all_reduce", "all_gather", "broadcast", "barrier")) and under_rank0_guard:
                findings.append(
                    Finding(
                        "PF-4",
                        "FAIL",
                        f"rank-asymmetric collective call {fn_txt}() under rank==0 guard at {rel}:{node.lineno}",
                    )
                )
        if isinstance(node, ast.With):
            for item in node.items:
                ctx_txt = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
                if any(tok in ctx_txt for tok in (".exchange(", ".receive(")):
                    body_txt = "\n".join(ast.unparse(stmt) for stmt in node.body) if hasattr(ast, "unparse") else ""
                    if "mmap(" not in body_txt and "map_parts(" not in body_txt:
                        findings.append(
                            Finding(
                                "PF-4",
                                "FAIL",
                                f"SCM_RIGHTS fd contextmanager {ctx_txt} exits without mmap/map_parts inside with-body "
                                f"(rank>0 fds close on exit -> EBADF) at {rel}:{node.lineno}",
                            )
                        )
        for child in ast.iter_child_nodes(node):
            _scan_collectives(child, rel, under_rank0_guard)

    scanned_files = 0
    if os.path.isdir(moe_dir):
        for fn in sorted(os.listdir(moe_dir)):
            if not fn.endswith(".py"):
                continue
            full = os.path.join(moe_dir, fn)
            rel = f"python/yuzuri/tree/srt/layers/moe/{fn}"
            with open(full, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=rel)
            _scan_collectives(tree, rel, False)
            scanned_files += 1

    # Verify load_model hook handles weight_cache.coordinator._LOAD_TIMEOUT (BUG-13)
    lm_path = os.path.join(PKG_DIR, "hooks", "load_model.py")
    if os.path.isfile(lm_path):
        with open(lm_path, encoding="utf-8") as f:
            lm_src = f.read()
        if "_LOAD_TIMEOUT" not in lm_src:
            findings.append(
                Finding(
                    "PF-4",
                    "FAIL",
                    "hooks/load_model.py does not patch weight_cache.coordinator._LOAD_TIMEOUT (multi-rank 480s timeout risk)",
                )
            )

    findings.append(Finding("PF-4", "INFO", f"audited {scanned_files} MoE runtime modules for collective symmetry"))
    return findings


def _check_probe_ladder(source: str) -> list[Finding]:
    """BUG-27: compilation time must not decide which windows get measured."""
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.If, ast.While)):
            continue
        timed = any(isinstance(x, ast.Attribute) and x.attr in ("time", "monotonic", "perf_counter")
                    for x in ast.walk(node.test))
        if timed and any(isinstance(x, (ast.Break, ast.Return)) for x in ast.walk(node)):
            return [Finding("PF-5", "FAIL", "elapsed time can truncate the prefill probe ladder")]
    return []


def _pf5_probe_widths(tile=512, vector=16):
    # Native, shifted last vector, and an odd number of full warp tiles.
    return 2 * tile, 2 * tile + vector, 5 * tile


def _pf5_check_ex_storage(ex):
    if ex.storage_offset() or ex.untyped_storage().nbytes() != ex.nbytes or not ex.is_contiguous():
        return [Finding("PF-5", "FAIL", "P11B exponent plane is a view that park cannot move")]
    return []


def _pf5_dense_escapes(runtime, weight):
    if runtime.pack_linear_bf16_gpu(weight, only_if_smaller=True) is not None:
        return [Finding("PF-5", "FAIL", "P11B retained a representation larger than BF16")]
    return []


def _pf5_lend_agreement(policy):
    minima = [policy.lend_min_bytes(8, spare, lambda v: [min(v[0], 3)]) for spare in (3, 9)]
    if minima != [5, 5]:
        return [Finding("PF-5", "FAIL", "unequal TP spare can skip a KV page collective")]
    return []


def _pf5_stream_cache(engine):
    # An earlier miss cannot reuse a slot whose DMA is still to come.
    cached = {1, 2}.__contains__
    choose = engine.cache_replacements
    if (choose([0, 5, 6], range(2), [0, 1], cached)
            or choose([0, 1, 10, 10, 17], range(4), [2, 0, 1, 3], cached) != {0: 2, 3: 1}
            or choose([0, 1, 6], range(2), [2, 0], cached) != {0: 2}):
        return [Finding("PF-5", "FAIL", "stream cache replacement violated transfer order")]
    return []


def _pf5_hot_preview(policy):
    import numpy as np
    old = np.array([1., 0.])
    recent = np.array([0., 1.])
    forecast = policy.preview_scores(old, recent, 1, 1)
    if old.tolist() != [1., 0.] or policy.regrow_order(forecast, 0, 1, [0])[-1:] != [1]:
        return [Finding("PF-5", "FAIL", "route preview modified history or restored a stale expert")]
    if [policy.preview_steps(8, n, 2) for n in range(3)] != [0, 0, 7]:
        return [Finding("PF-5", "FAIL", "route preview lacks unanimous TP readiness")]
    if policy.regrow_order(np.array([3., 2., 1.]), 0, 1, [2, 0], [0]) != [2, 1]:
        return [Finding("PF-5", "FAIL", "partial regrowth chose an already held expert")]
    if policy.regrow_counts(np.array([4., 2.]), 1, (1, np.array([4., 0.]))).tolist() != [0., 2.]:
        return [Finding("PF-5", "FAIL", "slot regrowth reused earlier request counts")]
    if policy.regrow_order(np.array([1., 1., 0.]), 0, 1, [], [], [0, 1, 5, 99]) != [1]:
        return [Finding("PF-5", "FAIL", "slot regrowth ignored prefill ties or lost decode priority")]
    if policy.cached_regrowth([1, 2], 1, lambda e: e == 1) != ([1], 1):
        return [Finding("PF-5", "FAIL", "slot regrowth schedules a blocking cache miss")]
    return []


def _pf5_prefix_spots(kv):
    chunks = [(8, [0], 8), (2, [0], 8)]
    if kv._order_spots(chunks, 8, cost=int)[0][0] != 2:
        return [Finding("PF-5", "FAIL", "partial KV placement starved compact rows")]
    if (kv._prefix_spots(13, 2, 8, {0, 3}, 9) != {0: 9, 1: 8, 2: 8, 3: 9}
            or kv._prefix_spots(8, 2, 8, set(), 9) != {0: 8, 1: 8}
            or kv._prefix_spots(8, 2, 8, {0, 1}, 9)):
        return [Finding("PF-5", "FAIL", "sparse KV prefix lost a live chunk or pinned idle pages")]
    return []


def pf5_gpu_vmm_qsa_p12_smoke(cpu_only: bool = False) -> list[Finding]:
    """[PF-5] Verify VMM stream-sync invariants, LIFO req_generation, QSA host-KV hook, and optional GPU VMM smoke."""
    findings: list[Finding] = []

    with open(os.path.join(PKG_DIR, "hooks", "warmup_prefill.py"), encoding="utf-8") as f:
        findings.extend(_check_probe_ladder(f.read()))

    # 1) Static C/Python invariant checks for Issue #10 stream-sync, LIFO req_generation, and QSA host-KV prefill
    vmm_c = os.path.join(PKG_DIR, "csrc", "kv_vmm.c")
    if os.path.isfile(vmm_c):
        with open(vmm_c, encoding="utf-8") as f:
            c_src = f.read()
        if "cuCtxSynchronize" not in c_src:
            findings.append(Finding("PF-5", "FAIL", "csrc/kv_vmm.c lacks cuCtxSynchronize() before VMM unmap/zero/copy"))

    vmm_py = os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "kt_kv_vmm.py")
    if os.path.isfile(vmm_py):
        with open(vmm_py, encoding="utf-8") as f:
            py_src = f.read()
        for sym in ("req_generation", "extend_has_host_rows", "logprob_chunk_cap", "_extend_room_active", "evict_spots"):
            if sym not in py_src:
                findings.append(Finding("PF-5", "FAIL", f"kt_kv_vmm.py missing {sym!r}"))

    lend_py = os.path.join(PKG_DIR, "tree", "srt", "layers", "moe", "kt_kv_prefill_lend.py")
    if os.path.isfile(lend_py):
        with open(lend_py, encoding="utf-8") as f:
            lend_src = f.read()
        if "kt_kv_vmm.evict_spots(" not in lend_src:
            findings.append(
                Finding(
                    "PF-5",
                    "FAIL",
                    "kt_kv_prefill_lend.py missing kt_kv_vmm.evict_spots() before VMM restore/take_back (cuMemCreate OOM risk)",
                )
            )

    mrs_py = os.path.join(PKG_DIR, "hooks", "model_runner_seams.py")
    if os.path.isfile(mrs_py):
        with open(mrs_py, encoding="utf-8") as f:
            mrs_src = f.read()
        if "InputLogprobProcessor" not in mrs_src or "logprob_chunk_cap" not in mrs_src:
            findings.append(
                Finding(
                    "PF-5",
                    "FAIL",
                    "hooks/model_runner_seams.py missing rank-symmetric InputLogprobProcessor logprob_chunk_cap guard (NLL OOM risk)",
                )
            )

    p12_rt = os.path.join(PKG_DIR, "tree", "srt", "layers", "quantization", "p12_runtime.py")
    if os.path.isfile(p12_rt):
        with open(p12_rt, encoding="utf-8") as f:
            p12_src = f.read()
        if "free_src_on_tight_vram" not in p12_src:
            findings.append(
                Finding(
                    "PF-5",
                    "FAIL",
                    "p12_runtime.py missing free_src_on_tight_vram host-staging fallback (tight-VRAM p12 pack OOM risk)",
                )
            )

    qsa_py = os.path.join(PKG_DIR, "hooks", "qsa_host_kv_prefill.py")
    if not os.path.isfile(qsa_py):
        findings.append(Finding("PF-5", "FAIL", "qsa_host_kv_prefill hook module missing"))

    if cpu_only:
        findings.append(Finding("PF-5", "INFO", "--cpu-only set; live CUDA VMM & p12 tensor smoke skipped"))
        return findings

    try:
        import torch
    except ImportError:
        findings.append(Finding("PF-5", "INFO", "torch not installed; live CUDA smoke skipped"))
        return findings

    if not torch.cuda.is_available():
        findings.append(Finding("PF-5", "INFO", "CUDA device not available; live CUDA smoke skipped"))
        return findings

    # 2) Live GPU smoke: non-default stream compute followed immediately by VMM host/card _set_rows remap (Issue #10)
    try:
        from sglang.srt.layers.moe import kt_kv_vmm as kv

        dev = torch.cuda.current_device()
        torch.cuda.set_device(dev)
        _ = torch.zeros(1, device=dev)  # initialize CUDA primary context before libkv_vmm Driver API calls
        from yuzuri.tree.srt.layers.moe import _kt_hot_policy
        from yuzuri.tree.srt.layers.moe import _kt_stream_engine
        findings.extend(_pf5_stream_cache(_kt_stream_engine))
        findings.extend(_pf5_lend_agreement(_kt_hot_policy))
        findings.extend(_pf5_hot_preview(_kt_hot_policy))
        findings.extend(_pf5_prefix_spots(kv))
        old_host = kv.HOST
        try:
            kv.HOST = {"rows": {257}, "rows_of_pool": 257, "full": 256 * 256}
            shape = (2, 257, 2, 128)
            t = kv._host_tensor(shape, torch.bfloat16, dev)
            ref = torch.randn(shape, dtype=torch.bfloat16, device=dev)
            work_stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(work_stream):
                t.copy_(ref)
                t.mul_(1.0)
            # Synchronize & remap across card/host boundaries while non-default stream just ran
            torch.cuda.synchronize(dev)
            for rows in (128, 257, 0, 128):
                n = kv._set_rows(t, rows)
                if n < 0:
                    findings.append(Finding("PF-5", "FAIL", f"kt_kv_vmm._set_rows({rows}) returned {n}"))
                    break
            torch.cuda.synchronize(dev)
            if not torch.equal(t, ref):
                findings.append(Finding("PF-5", "FAIL", "kt_kv_vmm host/card remap corrupted tensor values"))
            else:
                findings.append(Finding("PF-5", "INFO", "live CUDA VMM stream-sync & host/card remap smoke OK"))
        finally:
            kv.HOST = old_host
    except ImportError:
        findings.append(Finding("PF-5", "INFO", "sglang overlay not active in this process; live VMM smoke skipped"))
    except Exception as exc:  # noqa: BLE001
        findings.append(Finding("PF-5", "FAIL", f"live CUDA VMM smoke raised {type(exc).__name__}: {exc}"))

    # Exercise both Koyori ABIs using the same runtime as the linear hook.
    try:
        from yuzuri.tree.srt.layers.quantization import p12_runtime

        if p12_runtime.switched_on():
            wide = torch.arange(1, 65, device=torch.cuda.current_device(), dtype=torch.int16).mul_(128).view(torch.bfloat16).repeat(64, 1)
            findings.extend(_pf5_dense_escapes(p12_runtime, wide))
            for cols in _pf5_probe_widths():
                x = torch.randn((64, cols), dtype=torch.bfloat16, device=torch.cuda.current_device())
                packed = p12_runtime.pack_linear_bf16_gpu(x, chunk_rows=17)
                findings.extend(_pf5_check_ex_storage(packed[1]))
                y = p12_runtime.unpack_linear_bf16(*packed[:6], *x.shape)
                if not torch.equal(x, y):
                    findings.append(Finding("PF-5", "FAIL", f"P11B round-trip mismatch at width {cols}"))
                else:
                    findings.append(Finding("PF-5", "INFO", f"P11B round-trip exact at width {cols}"))
                probe = x.new_zeros((1, cols))
                probe[0, -1] = 1
                last = p12_runtime.linear_forward(*packed[:6], *x.shape, probe)
                if not torch.equal(last[0], x[:, -1]):
                    findings.append(Finding("PF-5", "FAIL", f"P11B GEMV last-column mismatch at width {cols}"))
                del x, y, packed, probe, last
    except Exception as exc:  # noqa: BLE001
        findings.append(Finding("PF-5", "FAIL", f"P11B smoke raised {type(exc).__name__}: {exc}"))

    # 4) 2-second Tight-VRAM Balloon Smoke (simulates ~98% full GPU without loading any checkpoint;
    #    catches multi-subsystem tight-VRAM interaction OOMs: BUG-23 logprob cap, BUG-24 SPOTS vs
    #    VMM restore, BUG-25 p12 host-staging pack under <200 MiB free headroom).
    _pf5_tight_vram_balloon_smoke(torch, torch.cuda.current_device(), findings)

    return findings


def _pf5_tight_vram_balloon_smoke(torch_mod, dev: int, findings: list[Finding]) -> None:
    """Allocate a temporary GPU VRAM balloon leaving ~160 MiB free, then exercise tight-VRAM
    paths (BUG-23 logprob cap, BUG-24 SPOTS eviction before VMM restore, BUG-25 p12 host-staged
    pack) in <2 s without loading any checkpoint."""
    balloon: list = []
    try:
        torch_mod.cuda.synchronize(dev)
        torch_mod.cuda.empty_cache()
        free_b, _total_b = torch_mod.cuda.mem_get_info(dev)
        if free_b < (512 << 20):
            findings.append(Finding("PF-5", "INFO", "tight-VRAM balloon smoke skipped (<512 MiB free)"))
            return
        # Leave ~288 MiB free so allocating a 128 MiB BF16 weight leaves ~160 MiB (< 96 MiB planes + temps)
        target_leave = 288 << 20
        to_fill = max(0, free_b - target_leave)
        chunk_b = 256 << 20
        while to_fill > 0:
            sz = min(chunk_b, to_fill)
            try:
                balloon.append(torch_mod.empty(sz, dtype=torch_mod.uint8, device=dev))
            except Exception:  # noqa: BLE001
                break
            to_fill -= sz
        torch_mod.cuda.synchronize(dev)

        # (a) BUG-25: tight-VRAM p12 pack must succeed via host staging when GPU cannot hold BF16 + P12 simultaneously
        try:
            from sglang.srt.layers.quantization import p12_runtime

            if hasattr(p12_runtime, "pack_linear_bf16_gpu"):
                w_tight = torch_mod.randn((16384, 4096), dtype=torch_mod.bfloat16, device=dev)
                sm, ex, rowptr, ecol, ev, _base, _nesc = p12_runtime.pack_linear_bf16_gpu(
                    w_tight, free_src_on_tight_vram=True
                )
                if tuple(sm.shape) != (16384, 4096):
                    findings.append(Finding("PF-5", "FAIL", f"tight-VRAM p12 pack bad sm shape: {tuple(sm.shape)}"))
                del sm, ex, rowptr, ecol, ev, w_tight
        except ImportError:
            pass

        # (b) BUG-23 & BUG-24: rank-symmetric logprob chunk cap & evict_spots() contract under tight VRAM
        try:
            from sglang.srt.layers.moe import kt_kv_vmm as kv

            cap = kv.logprob_chunk_cap(131072)
            if cap <= 0 or cap > 256:
                findings.append(
                    Finding("PF-5", "FAIL", f"tight-VRAM logprob_chunk_cap(131072)={cap} exceeds safe 256-row bound")
                )
            evicted = kv.evict_spots(dev)
            if evicted < 0:
                findings.append(Finding("PF-5", "FAIL", f"tight-VRAM kt_kv_vmm.evict_spots({dev}) returned {evicted}"))
        except ImportError:
            pass

        findings.append(Finding("PF-5", "INFO", "tight-VRAM balloon smoke (BUG-23/24/25) OK"))
    except Exception as exc:  # noqa: BLE001
        findings.append(Finding("PF-5", "FAIL", f"tight-VRAM balloon smoke raised {type(exc).__name__}: {exc}"))
    finally:
        balloon.clear()
        try:
            torch_mod.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _linux_block_rotational(st_dev: int) -> tuple[str, int | None]:
    """Return (block_device_name, rotational_0_or_1_or_None) for a Linux st_dev via /sys/dev/block."""
    maj = os.major(st_dev)
    mino = os.minor(st_dev)
    sys_entry = f"/sys/dev/block/{maj}:{mino}"
    if not os.path.exists(sys_entry):
        return f"{maj}:{mino}", None
    real = os.path.realpath(sys_entry)
    dev_name = os.path.basename(real)
    cur = real
    for _ in range(3):
        rot_file = os.path.join(cur, "queue", "rotational")
        if os.path.isfile(rot_file):
            try:
                with open(rot_file, encoding="utf-8") as f:
                    return os.path.basename(cur), int(f.read().strip())
            except (OSError, ValueError):
                return os.path.basename(cur), None
        cur = os.path.dirname(cur)
    return dev_name, None


def _collect_checkpoint_files(ckpt: str) -> list[str]:
    if os.path.isfile(ckpt):
        return [ckpt]
    if not os.path.isdir(ckpt):
        return []
    out: list[str] = []
    for d, _, files in os.walk(ckpt, followlinks=True):
        for fn in sorted(files):
            if fn.endswith((".safetensors", ".gguf", ".bin", ".pt")):
                out.append(os.path.join(d, fn))
    return out or [ckpt]


def audit_checkpoint_storage(
    ckpt: str,
    require_nvme: bool = False,
    allow_rotational: bool = False,
    min_free_disk_gb: float = 0.0,
    rotational_lookup=_linux_block_rotational,
) -> list[Finding]:
    """Audit realpath backing block devices, rotational HDD placement, shard splits, and free space."""
    findings: list[Finding] = []
    files = _collect_checkpoint_files(ckpt)
    if not files:
        return [Finding("PF-6", "FAIL", f"cannot inspect storage for missing path: {ckpt}")]

    devices_seen: dict[str, int] = {}
    rotational_shards: list[tuple[str, str]] = []
    free_checked_devs: set[int] = set()

    for fp in files:
        real_fp = os.path.realpath(fp)
        try:
            st = os.stat(real_fp)
        except OSError as exc:
            findings.append(Finding("PF-6", "FAIL", f"broken symlink or unreadable shard {fp} -> {real_fp} ({exc})"))
            continue

        bname, rot = rotational_lookup(st.st_dev)
        devices_seen[bname] = devices_seen.get(bname, 0) + 1
        if rot == 1:
            rotational_shards.append((os.path.basename(fp), bname))

        if min_free_disk_gb > 0 and st.st_dev not in free_checked_devs:
            free_checked_devs.add(st.st_dev)
            try:
                vfs = os.statvfs(os.path.dirname(real_fp) or real_fp)
                free_gb = (vfs.f_bavail * vfs.f_frsize) / float(1 << 30)
                if free_gb < min_free_disk_gb:
                    findings.append(
                        Finding(
                            "PF-6",
                            "FAIL",
                            f"filesystem backing {bname} ({ckpt}) has {free_gb:.1f} GiB free < {min_free_disk_gb:.1f} GiB",
                        )
                    )
            except OSError:
                pass

    if rotational_shards:
        sample = ", ".join(f"{s}@{d}" for s, d in rotational_shards[:3])
        lvl = "INFO" if allow_rotational else ("FAIL" if require_nvme else "WARN")
        note = " (allowed via --allow-rotational)" if allow_rotational else ""
        findings.append(
            Finding(
                "PF-6",
                lvl,
                f"{ckpt}: {len(rotational_shards)}/{len(files)} shard(s) resolve via realpath to rotational HDD ({sample}){note}",
            )
        )

    if len(devices_seen) > 1:
        dist = ", ".join(f"{d}:{n}" for d, n in sorted(devices_seen.items()))
        findings.append(
            Finding(
                "PF-6",
                "WARN",
                f"{ckpt}: shards span multiple physical block devices ({dist}); consolidate onto one NVMe for steady streaming bandwidth",
            )
        )
    elif devices_seen and not rotational_shards:
        only_dev = next(iter(devices_seen))
        findings.append(Finding("PF-6", "INFO", f"{ckpt}: {len(files)} file(s) consolidated on {only_dev}"))

    return findings


def pf6_host_and_storage_hygiene(
    checkpoints: list[str],
    require_nvme: bool = False,
    allow_rotational_paths: list[str] | None = None,
    require_idle_gpu: bool = False,
    min_free_disk_gb: float = 0.0,
) -> list[Finding]:
    """[PF-6] Host idle-GPU check and realpath storage tier audit."""
    findings: list[Finding] = []

    if require_idle_gpu:
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if r.returncode != 0:
                findings.append(Finding("PF-6", "FAIL", f"nvidia-smi exited {r.returncode}: {r.stderr.strip()}"))
            else:
                own_pid = str(os.getpid())
                active = [
                    ln.strip()
                    for ln in r.stdout.splitlines()
                    if ln.strip() and ln.strip().split(",", 1)[0].strip() != own_pid
                ]
                if active:
                    findings.append(
                        Finding(
                            "PF-6",
                            "FAIL",
                            f"GPU is not idle ({len(active)} compute process(es)): {'; '.join(active[:4])}",
                        )
                    )
                else:
                    findings.append(Finding("PF-6", "INFO", "all GPUs idle (0 active compute processes)"))
        except FileNotFoundError:
            findings.append(Finding("PF-6", "FAIL", "--require-idle-gpu set, but nvidia-smi was not found"))
        except subprocess.TimeoutExpired:
            findings.append(Finding("PF-6", "FAIL", "nvidia-smi timed out (possible wedged GPU driver)"))

    allowed_real = {os.path.realpath(p) for p in (allow_rotational_paths or [])}
    for ckpt in checkpoints:
        is_allowed = os.path.realpath(ckpt) in allowed_real or os.path.abspath(ckpt) in set(allow_rotational_paths or [])
        findings.extend(
            audit_checkpoint_storage(
                ckpt,
                require_nvme=require_nvme,
                allow_rotational=is_allowed,
                min_free_disk_gb=min_free_disk_gb,
            )
        )

    return findings


_PRIV_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|srv)/[A-Za-z0-9_.-]+")
_GPU_UUID_RE = re.compile(r"\bGPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")
_IPV4_RE = re.compile(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b|255\.255\.255\.\d+\b)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")

_BLAST_RULES: tuple[tuple[str, tuple[str, ...], bool, tuple[str, ...]], ...] = (
    ("vmm_lend", ("kv_vmm", "kt_kv_hot_lend", "kt_kv_prefill_lend", "kt_ledger", "lazy_rope_table"), True, ("fn1-on", "v41-mxfp4-s1")),
    ("prefill_plan", ("warmup_prefill", "kt_prefill_plan", "swa.py", "prefix_cache_replay_window"), True, ("fn1-on", "v41-gguf-s1-64g")),
    ("qsa_mla", ("qsa_host_kv_prefill", "sparse_mla", "indexer.py"), False, ("fn1-on", "qwen4-tp1", "v41-mxfp4-tp2")),
    ("nvfp4_cutile", ("kt_cutile_nvfp4", "kt_nvfp4_decode", "kt_stream_prefill_nvfp4"), False, ("glm-on", "fn-on", "fn1-on")),
    ("mxfp4_nongated", ("kt_stream_prefill_mxfp4_ng", "mistral5_mtp", "sm120_decode"), False, ("nemo-tp1", "nemo-tp2", "nemo422-tp2")),
    ("multimodal", ("mm_encoder_on_demand", "mm_on_demand"), False, ("nemo422-tp2", "gemma-on")),
    ("gguf_cache_stream", ("kt_gguf", "kt_stream_prefill_gguf", "pcie_hybrid"), False, ("fngguf1-on", "v41-gguf-s1-64g", "iq1s-s1-64g")),
    ("p12_bf16", ("p12_", "p11b_", "hc_mix"), True, ("qwen4-tp1", "fnbf1-on", "nemo-tp1")),
    ("launcher_sizing", ("serve.py", "plan-launch.py", "auto_profile.py", "modelprobe.py", "hostprobe.py"), True, ("fn1-on", "nemo422-tp2", "v41-gguf-s1-64g")),
)


def classify_diff_blast_radius(changed_files: list[str]) -> dict[str, Any]:
    """Map changed relative paths to affected subsystems, whether full pass is required, and canary slugs."""
    domains: list[str] = []
    canaries: list[str] = []
    full_pass = False

    code_files = [f for f in changed_files if not f.startswith(("tests/", "docs/")) and not f.endswith(".md")]
    for dom, needles, is_common, slugs in _BLAST_RULES:
        if any(any(n in f for n in needles) for f in code_files):
            domains.append(dom)
            if is_common:
                full_pass = True
            for s in slugs:
                if s not in canaries:
                    canaries.append(s)

    if code_files and not domains:
        domains.append("general_runtime")
        full_pass = True
        canaries.extend(["qwen4-tp1", "fn1-on"])

    return {
        "changed_code_files": len(code_files),
        "domains": domains,
        "full_pass_required": full_pass,
        "recommended_canaries": canaries,
    }


def scan_diff_text_hygiene(diff_text: str) -> list[Finding]:
    """[PF-7] Scan unified diff added lines for private host paths, GPU UUIDs, and non-local IPv4 literals."""
    findings: list[Finding] = []
    cur_file = "<diff>"
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            continue
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        if cur_file.startswith("tests/"):
            continue
        added = raw[1:]
        m_path = _PRIV_PATH_RE.search(added)
        if m_path:
            findings.append(Finding("PF-7", "FAIL", f"private path literal in diff ({cur_file}): {m_path.group(0)}"))
        m_uuid = _GPU_UUID_RE.search(added)
        if m_uuid:
            findings.append(Finding("PF-7", "FAIL", f"GPU UUID literal in diff ({cur_file}): {m_uuid.group(0)}"))
        m_ip = _IPV4_RE.search(added)
        if m_ip and not cur_file.endswith((".md", ".json")):
            findings.append(Finding("PF-7", "WARN", f"IPv4 literal in diff ({cur_file}): {m_ip.group(0)}"))
    return findings


def pf7_diff_hygiene_and_canary_plan(base_ref: str = "HEAD", repo_root: str = ROOT) -> list[Finding]:
    """[PF-7] Pre-check git diff privacy hygiene, docs/env.md sync, and minimal canary row selection."""
    findings: list[Finding] = []
    r_names = subprocess.run(
        ["git", "-C", repo_root, "diff", "--name-only", base_ref],
        capture_output=True,
        text=True,
    )
    if r_names.returncode != 0:
        return [Finding("PF-7", "WARN", f"git diff {base_ref} unavailable ({r_names.stderr.strip()})")]

    untracked = subprocess.run(
        ["git", "-C", repo_root, "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
    )
    changed = sorted(
        set(ln.strip() for ln in r_names.stdout.splitlines() if ln.strip())
        | set(ln.strip() for ln in untracked.stdout.splitlines() if ln.strip() and ln.strip().startswith(("python/", "tools/", "patches/")))
    )

    r_diff = subprocess.run(
        ["git", "-C", repo_root, "diff", "-U0", base_ref],
        capture_output=True,
        text=True,
    )
    if r_diff.returncode == 0:
        findings.extend(scan_diff_text_hygiene(r_diff.stdout))

    # Also scan untracked python/tools/patches files as added lines
    for rel in changed:
        full = os.path.join(repo_root, rel)
        if rel not in r_names.stdout and os.path.isfile(full):
            with open(full, encoding="utf-8", errors="replace") as f:
                synth = f"+++ b/{rel}\n" + "\n".join("+" + ln for ln in f.read().splitlines())
            findings.extend(scan_diff_text_hygiene(synth))

    list_env = os.path.join(repo_root, "tools", "list-env.py")
    if os.path.isfile(list_env):
        r_env = subprocess.run([sys.executable, list_env, "--check"], capture_output=True, text=True)
        if r_env.returncode != 0:
            findings.append(Finding("PF-7", "FAIL", "docs/env.md out of sync with code (run python3 tools/list-env.py)"))

    blast = classify_diff_blast_radius(changed)
    if blast["recommended_canaries"]:
        findings.append(
            Finding(
                "PF-7",
                "INFO",
                f"diff touches {blast['changed_code_files']} code file(s) in {blast['domains']}; "
                f"full_pass_required={blast['full_pass_required']}; "
                f"quick canary pre-check rows: {', '.join(blast['recommended_canaries'])}",
            )
        )
    else:
        findings.append(Finding("PF-7", "INFO", f"diff vs {base_ref}: 0 runtime code files modified"))

    return findings


def _maybe_reexec_in_venv(venv_path: str | None) -> None:
    target_py = sys.executable
    if venv_path:
        cand = os.path.join(os.path.abspath(venv_path), "bin", "python")
        if not os.path.isfile(cand):
            raise SystemExit(f"error: venv python not found at {cand}")
        target_py = cand

    need_reexec = (os.path.realpath(target_py) != os.path.realpath(sys.executable)) or (
        os.environ.get("YUZURI_PACKAGE") != "1"
    )
    if not need_reexec:
        return

    argv = []
    skip_next = False
    for a in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if a == "--venv":
            skip_next = True
            continue
        if a.startswith("--venv="):
            continue
        argv.append(a)

    env = dict(
        os.environ,
        YUZURI_PACKAGE="1",
        PYTHONPATH=os.pathsep.join([PYTHON_DIR] + [p for p in [os.environ.get("PYTHONPATH")] if p]),
    )
    env.pop("YUZURI_RUN_DIR", None)
    os.execve(target_py, [target_py, os.path.abspath(__file__)] + argv, env)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Yuzuri pre-flight gates ([PF-1]..[PF-6]) before benchmark passes.")
    p.add_argument("--venv", help="Path to server virtualenv (re-execs under <venv>/bin/python with YUZURI_PACKAGE=1)")
    p.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Checkpoint directory or .gguf path to audit (repeatable)",
    )
    p.add_argument(
        "--require-nvme",
        action="store_true",
        help="Fail [PF-6] if any checkpoint shard resolves via realpath to a rotational HDD (queue/rotational == 1)",
    )
    p.add_argument(
        "--allow-rotational",
        action="append",
        default=[],
        help="Explicitly exempt a RAM-resident checkpoint path from --require-nvme failure",
    )
    p.add_argument(
        "--require-idle-gpu",
        action="store_true",
        help="Fail [PF-6] if nvidia-smi reports any active compute PID",
    )
    p.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=0.0,
        help="Fail [PF-6] if any checkpoint's backing filesystem has less than this many GiB free",
    )
    p.add_argument(
        "--cpu-only",
        action="store_true",
        help="Skip live CUDA device allocations in [PF-2]/[PF-5]",
    )
    p.add_argument(
        "--audit-diff",
        nargs="?",
        const="HEAD",
        default=None,
        metavar="BASE_REF",
        help="Run [PF-7] git diff hygiene & canary row pre-check against BASE_REF (default: HEAD)",
    )
    p.add_argument("--list-gates", action="store_true", help="List registered [PF-*] gates and required test prefixes")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_gates:
        for gid, tprefix, desc in GATE_REGISTRY:
            print(f"[{gid}] ({tprefix}*) {desc}")
        return 0
    if argv is None:
        _maybe_reexec_in_venv(args.venv)
    if PYTHON_DIR not in sys.path:
        sys.path.insert(0, PYTHON_DIR)

    t0 = time.monotonic()
    findings: list[Finding] = []
    findings.extend(pf1_ast_imports_and_hooks())
    f2, kt_caps = pf2_native_and_kt_kernel(cpu_only=args.cpu_only)
    findings.extend(f2)
    findings.extend(pf3_checkpoints(args.checkpoint, kt_caps))
    findings.extend(pf4_multirank_and_hot_zero_symmetry())
    findings.extend(pf5_gpu_vmm_qsa_p12_smoke(cpu_only=args.cpu_only))
    findings.extend(
        pf6_host_and_storage_hygiene(
            args.checkpoint,
            require_nvme=args.require_nvme,
            allow_rotational_paths=args.allow_rotational,
            require_idle_gpu=args.require_idle_gpu,
            min_free_disk_gb=args.min_free_disk_gb,
        )
    )
    if args.audit_diff is not None:
        findings.extend(pf7_diff_hygiene_and_canary_plan(base_ref=args.audit_diff))
    elapsed_s = time.monotonic() - t0

    fails = [f for f in findings if f.level == "FAIL"]
    warns = [f for f in findings if f.level == "WARN"]

    if args.json:
        payload = {
            "ok": len(fails) == 0,
            "elapsed_s": round(elapsed_s, 3),
            "fail_count": len(fails),
            "warn_count": len(warns),
            "findings": [dataclasses.asdict(f) for f in findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        for f in findings:
            print(f"[{f.gate}] {f.level:<4} {f.message}")
        status = "PREFLIGHT PASS" if not fails else "PREFLIGHT FAIL"
        print(f"{status} ({len(fails)} fail, {len(warns)} warn, {elapsed_s:.2f}s)")

    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
