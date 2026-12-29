#!/usr/bin/env python3
"""Tier-2 fast GPU gate: CUDA-graph M=1 GEMV benchmark across all model P11B shapes.

Measures pure GPU kernel time (P11B vs cuBLAS BF16) inside CUDA graphs for every
distinct dense/HC/router/lm_head shape across the README model matrix. Fails fast
(exit 1) if any packed shape is slower than uncompressed BF16 (RULES 2.10).
"""
from __future__ import annotations

import argparse
import sys
import torch

from yuzuri.tree.srt.layers.quantization import p12_runtime as pr

# (label, rows, cols) covering Qwen4, Gemma-4, Flash-Next (incl. 10240 HC), Nemo-95B, Nemo-422B, DS-V4.1
ALL_SHAPES: list[tuple[str, int, int]] = [
    # Qwen4-35B-A3B (hidden=2048)
    ("qwen4_qkv", 4096, 2048),
    ("qwen4_mlp_down", 2048, 2048),
    # Gemma-4-26B-A4B (hidden=2816, ragged 512-unaligned tiles)
    ("gemma_qkv_swa", 2560, 2816),
    ("gemma_o_swa", 2816, 2048),
    ("gemma_qkv_glob", 5120, 2816),
    ("gemma_o_glob", 2816, 4096),
    ("gemma_mlp_gu", 2112, 2816),
    ("gemma_mlp_dn", 2816, 1056),
    ("gemma_router", 128, 2816),
    ("gemma_lm_head", 131072, 2816),
    # Flash-Next / Agent-Venus (hidden=2560, HC cols=10240 factorized 20-tile)
    ("fn_block_inj", 4, 10240),
    ("fn_in_mix_dn", 320, 10240),
    ("fn_in_mix_up", 10240, 320),
    ("fn_qkv", 6144, 2560),
    ("fn_o_proj", 2560, 4096),
    # NemoChonk-Nano-95B (hidden=3072)
    ("nemo95_qkv", 4608, 3072),
    ("nemo95_o_proj", 3072, 3072),
    # NemoChonk-Flash-422B (hidden=5120)
    ("nemo422_qkv", 7168, 5120),
    ("nemo422_o_proj", 5120, 5120),
    # DeepSeek-V4.1 (hidden=7168)
    ("dsv41_q_a", 1536, 7168),
    ("dsv41_kv_a", 576, 7168),
]


def bench_shape(name: str, rows: int, cols: int, dev: torch.device, reps: int, trials: int) -> tuple[float, float, bool]:
    w = torch.randn((rows, cols), dtype=torch.bfloat16, device=dev) * 0.02
    x = torch.randn((1, cols), dtype=torch.bfloat16, device=dev)
    sm, ex, rp, ec, ev, base, _ = pr.pack_linear_bf16_gpu(w)
    native = ex.ndim == 2

    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        _ = pr.linear_forward(sm, ex, rp, ec, ev, base, rows, cols, x)
        _ = torch.nn.functional.linear(x, w)
    torch.cuda.synchronize(dev)

    g_p11b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_p11b):
        for _ in range(reps):
            _ = pr.linear_forward(sm, ex, rp, ec, ev, base, rows, cols, x)

    g_bf16 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_bf16):
        for _ in range(reps):
            _ = torch.nn.functional.linear(x, w)

    for _ in range(3):
        g_p11b.replay()
        g_bf16.replay()
    torch.cuda.synchronize(dev)

    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(trials):
        g_p11b.replay()
    b.record()
    torch.cuda.synchronize(dev)
    t_p11b = a.elapsed_time(b) * 1000.0 / (trials * reps)

    a.record()
    for _ in range(trials):
        g_bf16.replay()
    b.record()
    torch.cuda.synchronize(dev)
    t_bf16 = a.elapsed_time(b) * 1000.0 / (trials * reps)

    del w, x, sm, ex, rp, ec, ev, g_p11b, g_bf16
    torch.cuda.empty_cache()
    return t_p11b, t_bf16, native


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-speedup", type=float, default=1.0, help="Minimum required BF16/P11B speedup ratio")
    ap.add_argument("--trials", type=int, default=8)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.manual_seed(0)
    fails: list[str] = []

    print(f"[p11b-shapes] device={torch.cuda.get_device_name(dev)} min_speedup={args.min_speedup:.2f}x")
    print(f"{'shape':16s} {'dims':15s} {'native':6s} {'P11B(us)':>9s} {'BF16(us)':>9s} {'speedup':>8s}  status")
    for name, rows, cols in ALL_SHAPES:
        reps = 10 if rows >= 50000 else 40
        t_p11b, t_bf16, native = bench_shape(name, rows, cols, dev, reps, args.trials)
        ratio = t_bf16 / t_p11b if t_p11b > 0 else 0.0
        ok = ratio >= args.min_speedup
        status = "PASS" if ok else "FAIL"
        print(f"{name:16s} {f'{rows}x{cols}':15s} {str(native):6s} {t_p11b:9.2f} {t_bf16:9.2f} {ratio:7.3f}x  {status}")
        if not ok:
            fails.append(f"{name} ({rows}x{cols}): {ratio:.3f}x < {args.min_speedup:.2f}x ({t_p11b:.2f} vs {t_bf16:.2f} us)")

    if fails:
        print(f"\nP11B SHAPE GATE FAIL: {len(fails)}/{len(ALL_SHAPES)} shape(s) regressed:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print(f"\nP11B SHAPE GATE PASS: {len(ALL_SHAPES)}/{len(ALL_SHAPES)} shapes >= {args.min_speedup:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
