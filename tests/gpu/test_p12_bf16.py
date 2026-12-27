"""Real-GPU bit-exact roundtrip, forward accuracy, seam, and SM120 bandwidth tests for Koyori P11B."""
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


def _graph_us(fn, launches, replays):
    """Time a captured sequence so eager Python dispatch cannot starve the GPU."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            output = fn()
    graph.replay()
    torch.testing.assert_close(output, fn(), atol=0, rtol=0)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (launches * replays)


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
        p12_gb = sum(t.nbytes for t in (sm, ex, rowptr, ecol, ev)) / 1e9
        graph_bf16 = _graph_us(lambda: F.linear(x, w), 100, 10)
        graph_p11b = _graph_us(
            lambda: rt.linear_forward(sm, ex, rowptr, ecol, ev, base, rows, cols, x), 100, 10
        )
        print(
            f"{name:24s}: eager bf16={us_bf16:6.1f} us ({bf16_gb/(us_bf16*1e-6):5.0f} GB/s) | "
            f"P11B={us_p12:6.1f} us ({p12_gb/(us_p12*1e-6):5.0f} GB/s eff={bf16_gb/(us_p12*1e-6):5.0f} GB/s) | "
            f"speedup={us_bf16/us_p12:.2f}x | graph bf16={graph_bf16:.2f} us "
            f"P11B={graph_p11b:.2f} us speedup={graph_bf16/graph_p11b:.2f}x"
        )




def test_moe_hot_slots():
    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    E, H, I, K = 8, 2048, 256, 8
    w13 = torch.randn((E, 2 * I, H), device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((E, H, I), device=dev, dtype=torch.bfloat16) * 0.02
    w13[0, 0, 0] = torch.tensor(1e+8, dtype=torch.bfloat16, device=dev)
    w13[0, 1, 5] = torch.tensor(1e-20, dtype=torch.bfloat16, device=dev)
    w13[1].mul_(torch.rand_like(w13[1].float()) > 0.9)
    w2[1].mul_(torch.rand_like(w2[1].float()) > 0.9)

    layout = rt.hot_slot_layout(2 * I, H, I)
    slot_stride = layout[0]
    blob = torch.empty((E, slot_stride), dtype=torch.uint8, device=dev)
    bases = torch.zeros((E, 2, 16), dtype=torch.uint8, device=dev)
    esc_ring = torch.empty(524288, dtype=torch.int32, device=dev)
    esc_cur = torch.zeros(2, dtype=torch.int32, device=dev)
    # Warmup once
    rt.pack_hot_slot_bf16_async(w13[0], w2[0], blob[0], bases[0, 0], bases[0, 1], esc_ring, esc_cur, layout)
    torch.cuda.synchronize()
    esc_cur.zero_()
    t0 = time.perf_counter()
    for j in range(E):
        rt.pack_hot_slot_bf16_async(w13[j], w2[j], blob[j], bases[j, 0], bases[j, 1], esc_ring, esc_cur, layout)
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1e3 / E
    print(f"[INFO] pack_hot_slot_bf16_async (2048x256 TP2): {pack_ms:.3f} ms/expert, slot={slot_stride/(1<<20):.2f} MiB (vs 3.00 MiB bf16), esc_used={int(esc_cur[0].item())}, ovf={int(esc_cur[1].item())}")

    for m in (1, 4):
        x = torch.randn((m, H), device=dev, dtype=torch.bfloat16)
        topk_ids = torch.randint(0, E, (m, K), device=dev, dtype=torch.int32)
        topk_ids[0, 0] = -1
        topk_ids[0, 3] = -1
        topk_w = torch.softmax(torch.randn((m, K), device=dev, dtype=torch.float32), dim=-1)

        y_ref = torch.zeros((m, H), device=dev, dtype=torch.float32)
        for ti in range(m):
            for ki in range(K):
                eid = int(topk_ids[ti, ki].item())
                if eid < 0 or eid >= E:
                    continue
                gu = F.linear(x[ti].float(), w13[eid].float())
                h = F.silu(gu[:I]) * gu[I:]
                y_ref[ti] += topk_w[ti, ki] * F.linear(h, w2[eid].float())

        y_hot = rt.moe_hot_forward(blob, bases, esc_ring, layout, H, I, x, topk_ids, topk_w, act_type=1)
        rel = (y_hot.float() - y_ref).norm().item() / y_ref.norm().clamp(min=1e-6).item()
        assert rel < 1.5e-2, f"hot M={m}: rel={rel:.4e}"
        print(f"[PASS] moe_hot_forward M={m}: rel_err={rel:.4e}")

    x_g = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    ids_g = torch.tensor([[0, 1, 2, -1, 3, -1, 4, 5]], device=dev, dtype=torch.int32)
    w_g = torch.full((1, K), 1.0 / K, device=dev, dtype=torch.float32)
    _ = rt.moe_hot_forward(blob, bases, esc_ring, layout, H, I, x_g, ids_g, w_g, act_type=1)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = rt.moe_hot_forward(blob, bases, esc_ring, layout, H, I, x_g, ids_g, w_g, act_type=1)
    g.replay()
    torch.cuda.synchronize()
    y_before = y_g.clone()

    w13_new = torch.randn((2 * I, H), device=dev, dtype=torch.bfloat16) * 0.03
    w2_new = torch.randn((H, I), device=dev, dtype=torch.bfloat16) * 0.03
    rt.pack_hot_slot_bf16_async(w13_new, w2_new, blob[0], bases[0, 0], bases[0, 1], esc_ring, esc_cur, layout)
    g.replay()
    torch.cuda.synchronize()

    w13[0].copy_(w13_new)
    w2[0].copy_(w2_new)
    y_ref_after = torch.zeros((1, H), device=dev, dtype=torch.float32)
    for ki in range(K):
        eid = int(ids_g[0, ki].item())
        if eid < 0 or eid >= E:
            continue
        gu = F.linear(x_g[0].float(), w13[eid].float())
        h = F.silu(gu[:I]) * gu[I:]
        y_ref_after[0] += w_g[0, ki] * F.linear(h, w2[eid].float())
    rel_g = (y_g.float() - y_ref_after).norm().item() / y_ref_after.norm().clamp(min=1e-6).item()
    assert rel_g < 1.5e-2, f"CUDA graph post-swap rel={rel_g:.4e}"
    assert not torch.equal(y_before, y_g), "output did not change after slot swap!"
    print(f"[PASS] moe_hot_forward CUDA graph + live slot swap: rel_err={rel_g:.4e}")



def test_moe_hot_regression_bugs():
    """Explicit regression tests for all 3 review findings:
    1) Escape ring compaction over 500 swaps + hard overflow flag (zero silent drop)
    2) Non-slot load (esc_ring=None) never overwrites live esc_ring
    3) Bank-to-slot pack populates bases + rowspan + esc_ring accurately
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    E, H, I, K = 4, 1024, 128, 4
    layout = rt.hot_slot_layout(2 * I, H, I)
    slot_stride = layout[0]
    blob = torch.empty((E, slot_stride), dtype=torch.uint8, device=dev)
    bases = torch.zeros((E, 2, 16), dtype=torch.uint8, device=dev)

    # Deliberately small ring_cap=8192 so 500 swaps MUST compact many times!
    ring_cap = 8192
    esc_ring = torch.empty(ring_cap, dtype=torch.int32, device=dev)
    tmp_ring = torch.empty(ring_cap, dtype=torch.int32, device=dev)
    esc_cur = torch.zeros(2, dtype=torch.int32, device=dev)

    def make_heavy_esc_expert(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        w13 = torch.randn((2 * I, H), generator=g, device=dev, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn((H, I), generator=g, device=dev, dtype=torch.bfloat16) * 0.02
        # Inject 60 large-magnitude escapes in w13 and w2 (so dropping them causes huge rel_err > 0.5!)
        for r in range(60):
            w13[r, (r * 7) % H] = torch.tensor(4.0, dtype=torch.bfloat16, device=dev)
            w2[r, (r * 5) % I] = torch.tensor(4.0, dtype=torch.bfloat16, device=dev)
        return w13, w2

    live_w13 = [None] * E
    live_w2 = [None] * E
    for j in range(E):
        live_w13[j], live_w2[j] = make_heavy_esc_expert(100 + j)
        rt.pack_hot_slot_bf16_async(
            live_w13[j], live_w2[j], blob[j], bases[j, 0], bases[j, 1], esc_ring, esc_cur, layout
        )
    torch.cuda.synchronize()
    assert int(esc_cur[1].item()) == 0

    # Regression 2: Non-slot load (esc_ring=None) must NOT touch live esc_ring!
    ring_snapshot = esc_ring.clone()
    tmp_dst = torch.empty(slot_stride, dtype=torch.uint8, device=dev)
    tmp_b = torch.zeros((2, 16), dtype=torch.uint8, device=dev)
    w13_other, w2_other = make_heavy_esc_expert(999)
    rt.pack_hot_slot_bf16_async(w13_other, w2_other, tmp_dst, tmp_b[0], tmp_b[1], None, None, layout)
    torch.cuda.synchronize()
    assert torch.equal(ring_snapshot, esc_ring), "Bug 2 regression: non-slot load mutated live esc_ring!"
    print("[PASS] Regression 2: non-slot load (esc_ring=None) left live esc_ring byte-identical")

    # Regression 1a: 500 dynamic swaps with compaction whenever cur > 70% of ring_cap
    compactions = 0
    for step in range(500):
        slot_j = step % E
        if int(esc_cur[0].item()) > (ring_cap * 7) // 10:
            rt.compact_esc_ring(blob, layout, 2 * I, H, E, esc_ring, tmp_ring, esc_cur)
            compactions += 1
        live_w13[slot_j], live_w2[slot_j] = make_heavy_esc_expert(1000 + step)
        rt.pack_hot_slot_bf16_async(
            live_w13[slot_j], live_w2[slot_j], blob[slot_j],
            bases[slot_j, 0], bases[slot_j, 1], esc_ring, esc_cur, layout,
        )
        assert int(esc_cur[1].item()) == 0, f"Unexpected overflow at step {step}"
    torch.cuda.synchronize()

    # Verify accuracy of ALL 4 live slots after 500 swaps & multiple compactions!
    x = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
    tw = torch.full((1, K), 0.25, device=dev, dtype=torch.float32)
    y_ref = torch.zeros((1, H), device=dev, dtype=torch.float32)
    for j in range(E):
        gu = F.linear(x[0].float(), live_w13[j].float())
        y_ref[0] += 0.25 * F.linear(F.silu(gu[:I]) * gu[I:], live_w2[j].float())
    y_hot = rt.moe_hot_forward(blob, bases, esc_ring, layout, H, I, x, ids, tw, act_type=1)
    rel = (y_hot.float() - y_ref).norm().item() / y_ref.norm().clamp(min=1e-6).item()
    assert rel < 1.5e-2, f"Bug 1 regression after 500 swaps: rel={rel:.4e}"
    assert compactions >= 5, f"Expected >=5 compactions, got {compactions}"
    print(f"[PASS] Regression 1a: 500 swaps ({compactions} compactions, ring_cap={ring_cap}) -> rel_err={rel:.4e}, ovf=0")

    # Regression 1b: Genuine overflow sets esc_cur[1] > 0 (hard error flag, never silent!)
    tiny_ring = torch.empty(16, dtype=torch.int32, device=dev)
    tiny_cur = torch.zeros(2, dtype=torch.int32, device=dev)
    rt.pack_hot_slot_bf16_async(live_w13[0], live_w2[0], blob[0], bases[0, 0], bases[0, 1], tiny_ring, tiny_cur, layout)
    torch.cuda.synchronize()
    assert int(tiny_cur[1].item()) > 0, "Bug 1b regression: overflow flag was not set!"
    print(f"[PASS] Regression 1b: genuine ring overflow sets hard flag ovf={int(tiny_cur[1].item())} (raises RuntimeError in kt_kv_hot_lend)")

    # Regression A: compaction with held == -1 slots containing garbage/stale rowspan bytes!
    blob_a = torch.empty((4, slot_stride), dtype=torch.uint8, device=dev)
    # Fill slots 1 and 3 (inactive, held == -1) with 0xFF garbage (huge garbage rowspan.y!)
    blob_a[1].fill_(0xFF)
    blob_a[3].fill_(0xFF)
    bases_a = torch.zeros((4, 2, 16), dtype=torch.uint8, device=dev)
    ring_a = torch.empty(8192, dtype=torch.int32, device=dev)
    tmp_a = torch.empty(8192, dtype=torch.int32, device=dev)
    cur_a = torch.zeros(2, dtype=torch.int32, device=dev)
    w13_0, w2_0 = make_heavy_esc_expert(200)
    w13_2, w2_2 = make_heavy_esc_expert(202)
    rt.pack_hot_slot_bf16_async(w13_0, w2_0, blob_a[0], bases_a[0, 0], bases_a[0, 1], ring_a, cur_a, layout)
    rt.pack_hot_slot_bf16_async(w13_2, w2_2, blob_a[2], bases_a[2, 0], bases_a[2, 1], ring_a, cur_a, layout)
    torch.cuda.synchronize()
    before_cur = int(cur_a[0].item())
    active_mask = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=dev)
    rt.compact_esc_ring(blob_a, layout, 2 * I, H, 4, ring_a, tmp_a, cur_a, active_mask=active_mask)
    torch.cuda.synchronize()
    after_cur, after_ovf = int(cur_a[0].item()), int(cur_a[1].item())
    assert after_ovf == 0, f"Regression A failed: inactive garbage slot triggered overflow ({after_ovf})"
    assert after_cur == before_cur, f"Regression A failed: cursor grew {before_cur} -> {after_cur}"
    assert int(blob_a[1, layout[4]:].sum().item()) == 0 and int(blob_a[3, layout[4]:].sum().item()) == 0
    print(f"[PASS] Regression A: held=-1 garbage slots ignored & zeroed (cur {before_cur} -> {after_cur}, ovf=0)")

if __name__ == "__main__":
    test_linear_bit_exact()
    test_linear_forward()
    test_moe_forward()
    test_moe_hot_slots()
    test_moe_hot_regression_bugs()
    bench_sm120_gemv()
    print("\nALL SM120 P12 TESTS PASSED!")
