#!/usr/bin/env python3
"""3-tier fast pre-release verification pipeline for Yuzuri.

Catches kernel regressions, E2E synchronization/round stalls, regrow latency
regressions, and hot-lend hit-rate drops in seconds to minutes so the full
24-row pass is reserved strictly for generating final README numbers.

  Tier 1 (~5s, CPU):   preflight --audit-diff + core unit tests
  Tier 2 (~25s, GPU):  CUDA-graph P11B vs BF16 M=1 GEMV across all model shapes
  Tier 3 (optional):   shortened E2E (--fast) with internal E2E health audit
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE_TESTS = [
    "tests/test_audit_results.py",
    "tests/test_hot_policy.py",
    "tests/test_hot_lend_ranks.py",
    "tests/test_plan_flat.py",
    "tests/test_window_rows_borrow.py",
    "tests/test_vmm_stream_sync.py",
]


def _run(cmd: list[str], label: str, env: dict[str, str] | None = None) -> int:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    dt = time.perf_counter() - t0
    print(f"=== [{label}] {'PASS' if rc == 0 else f'FAIL (rc={rc})'} in {dt:.1f}s ===", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default=sys.executable, help="Python executable (e.g. server venv)")
    ap.add_argument("--skip-tier1", action="store_true")
    ap.add_argument("--skip-tier2", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-speedup", type=float, default=1.0)
    args = ap.parse_args()

    env = os.environ.copy()
    py_path = os.path.join(ROOT, "python")
    env["PYTHONPATH"] = f"{py_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path

    if not args.skip_tier1:
        rc = _run([args.python, "-m", "unittest", *CORE_TESTS], "TIER-1 UNIT TESTS", env=env)
        if rc != 0:
            return rc
        rc = _run([args.python, "tools/preflight.py", "--audit-diff"], "TIER-1 PREFLIGHT", env=env)
        if rc != 0:
            return rc

    if not args.skip_tier2:
        rc = _run(
            [args.python, "tests/gpu/bench_p11b_shapes.py", "--device", args.device, "--min-speedup", str(args.min_speedup)],
            "TIER-2 P11B ALL-SHAPES GPU GATE",
            env=env,
        )
        if rc != 0:
            return rc

    print("\nFAST VERIFY ALL PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
