"""Real-GPU bit-exact roundtrip, forward accuracy, seam, and SM120 bandwidth tests for LLM-Fold12 (p12)."""
import os
import time
import torch
import torch.nn.functional as F

from yuzuri.tree.srt.layers.quantization import p12_runtime as rt


def test_linear_bit_exact():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    for rows, cols in [(256, 256), (2048, 2048), (6144, 2048), (1536, 4096)]:
        w = torch.randn((rows, cols), device=dev, dtype=torch.bfloat16) * 0.05
        # Inject extreme exponents (escapes), exact zeros, and -0.0
        w[0, 0] = torch.tensor(1e-20, dtype=torch.bfloat16, device=dev)
        w[0, 1] = torch.tensor(1e+10, dtype=torch.bfloat16, device=dev)
        w[0, 2] = torch.tensor(0.0, dtype=torch.bfloat16, device=dev)
        w[0, 3] = torch.tensor(-0.0, dtype=torch.bfloat16, device=dev)

        sm, ex, rowptr, ecol, ev, base, n_esc = rt.pack_linear_bf16_gpu(w)
        out = rt.unpack_linear_bf16(sm, ex, rowptr, ecol, ev, base, rows, cols)
        # Normalize -0.0 -> +0.0 on reference (p12 normalizes -0.0 to +0.0)
        w_bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
        w_bits = torch.where(w_bits == 0x8000, torch.zeros_like(w_bits), w_bits)
        o_bits = out.view(torch.int16).to(torch.int32) & 0xFFFF
        mismatches = int((w_bits != o_bits).sum().item())
        assert mismatches == 0, f"shape {(rows, cols)}: {mismatches} bit mismatches!"
        esc_pct = 100.0 * n_esc / (rows * cols)
        print(f"[PASS] bit-exact unpack {(rows, cols)}: 0 mismatches, base={base}, esc={esc_pct:.4f}%")


def test_linear_forward():
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    rows, cols = 2048, 2048
    w = torch.randn((rows, cols), device=dev, dtype=torch.bfloat16) * 0.02
    bias = torch.randn(rows, device=dev, dtype=torch.bfloat16) * 0.01
    sm, ex, rowptr, ecol, ev, base, _ = rt.pack_linear_bf16_gpu(w)

    for m in (1, 2, 4, 8, 16, 32, 128):
        x = torch.randn((m, cols), device=dev, dtype=torch.bfloat16)
        y_ref = F.linear(x.float(), w.float(), bias.float()).to(torch.bfloat16)
        y_p12 = rt.linear_forward(sm, ex, rowptr, ecol, ev, base, rows, cols, x, bias=bias)
        max_err = (y_p12.float() - y_ref.float()).abs().max().item()
        rel_err = (y_p12.float() - y_ref.float()).norm().item() / y_ref.float().norm().clamp(min=1e-6).item()
        assert rel_err < 1e-2, f"M={m}: rel_err={rel_err:.4e}"
        print(f"[PASS] linear_forward M={m:3d}: max_err={max_err:.4e}, rel_err={rel_err:.4e}")

    # 3D input check
    x3 = torch.randn((2, 3, cols), device=dev, dtype=torch.bfloat16)
    y3_ref = F.linear(x3.float(), w.float()).to(torch.bfloat16)
    y3_p12 = rt.linear_forward(sm, ex, rowptr, ecol, ev, base, rows, cols, x3)
    assert y3_p12.shape == (2, 3, rows)
    rel3 = (y3_p12.float() - y3_ref.float()).norm().item() / y3_ref.float().norm().item()
    assert rel3 < 1e-2
    print(f"[PASS] linear_forward 3D (2,3,{cols}): rel_err={rel3:.4e}")


def test_moe_forward():
    dev = torch.device("cuda:0")
    torch.manual_seed(13)
    E, H, I, K = 16, 1024, 256, 4
    w13 = torch.randn((E, 2 * I, H), device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((E, H, I), device=dev, dtype=torch.bfloat16) * 0.02
    p13 = rt.pack_moe_bf16_gpu(w13)
    p2 = rt.pack_moe_bf16_gpu(w2)

    for act_type, act_name in ((1, "SwiGLU"), (0, "GeGLU")):
        for m in (1, 4, 16, 32, 64):
            x = torch.randn((m, H), device=dev, dtype=torch.bfloat16)
            topk_ids = torch.randint(0, E, (m, K), device=dev, dtype=torch.int32)
            # Inject -1 (routed to CPU in kt_kv_hot_lend) to verify safe skipping!
            if m >= 4:
                topk_ids[0, 0] = -1
                topk_ids[1, 2] = -1
            topk_w = torch.softmax(torch.randn((m, K), device=dev, dtype=torch.float32), dim=-1)

            # Reference in FP32
            y_ref = torch.zeros((m, H), device=dev, dtype=torch.float32)
            for ti in range(m):
                for ki in range(K):
                    eid = int(topk_ids[ti, ki].item())
                    if eid < 0 or eid >= E:
                        continue
                    gu = F.linear(x[ti].float(), w13[eid].float())
                    g, u = gu[:I], gu[I:]
                    h = (F.silu(g) * u) if act_type == 1 else (F.gelu(g, approximate="tanh") * u)
                    y_ref[ti] += topk_w[ti, ki] * F.linear(h, w2[eid].float())

            y_p12 = rt.moe_forward(
                p13["sm"], p13["ex"], p13["rowptr"], p13["ecol"], p13["ev"], p13["bases"],
                p2["sm"], p2["ex"], p2["rowptr"], p2["ecol"], p2["ev"], p2["bases"],
                x, topk_ids, topk_w, act_type=act_type,
            )
            rel_err = (y_p12.float() - y_ref).norm().item() / y_ref.norm().clamp(min=1e-6).item()
            assert rel_err < 1.5e-2, f"{act_name} M={m}: rel_err={rel_err:.4e}"
            print(f"[PASS] moe_forward {act_name} M={m:2d}: rel_err={rel_err:.4e}")


def bench_sm120_gemv():
    dev = torch.device("cuda:0")
    print(f"\n=== SM120 GEMV microbench on {torch.cuda.get_device_name(0)} ===")
    for name, rows, cols in [
        ("qwen35_attn_2048x2048", 2048, 2048),
        ("qwen35_qkv_6144x2048", 6144, 2048),
        ("qwen35_lm_head_tp2", 124160, 2048),
        ("dense_8192x4096", 8192, 4096),
    ]:
        w = torch.randn((rows, cols), device=dev, dtype=torch.bfloat16) * 0.02
        sm, ex, rowptr, ecol, ev, base, _ = rt.pack_linear_bf16_gpu(w)
        x = torch.randn((1, cols), device=dev, dtype=torch.bfloat16)

        for _ in range(10):
            F.linear(x, w)
            rt.linear_forward(sm, ex, rowptr, ecol, ev, base, rows, cols, x)
        torch.cuda.synchronize()

        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            F.linear(x, w)
        torch.cuda.synchronize()
        us_bf16 = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            rt.linear_forward(sm, ex, rowptr, ecol, ev, base, rows, cols, x)
        torch.cuda.synchronize()
        us_p12 = (time.perf_counter() - t0) * 1e6 / iters

        bf16_gb = rows * cols * 2 / 1e9
        p12_gb = (sm.nbytes + ex.nbytes) / 1e9
        print(
            f"{name:24s}: bf16={us_bf16:6.1f} us ({bf16_gb/(us_bf16*1e-6):5.0f} GB/s) | "
            f"p12={us_p12:6.1f} us ({p12_gb/(us_p12*1e-6):5.0f} GB/s eff={bf16_gb/(us_p12*1e-6):5.0f} GB/s) | "
            f"speedup={us_bf16/us_p12:.2f}x"
        )


if __name__ == "__main__":
    test_linear_bit_exact()
    test_linear_forward()
    test_moe_forward()
    bench_sm120_gemv()
    print("\nALL SM120 P12 TESTS PASSED!")
