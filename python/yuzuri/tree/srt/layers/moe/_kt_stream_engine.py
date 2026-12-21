"""Group scheduling and persistent buffers shared by the MoE streamers."""
import math
import time


def expert_groups(first, last, width):
    return [list(range(b, min(b + width, last))) for b in range(first, last, width)]


def staged_groups(slots, groups, stage, prefetched=None):
    """Keep one slot for compute and the others for DMA.

    The consumer records compute_done before advancing. The transfer stream
    waits on that event before overwriting a used slot. The backend decides
    when to wait for dma_done relative to graph capture and scale setup.
    """
    if len(slots) < 2:
        raise ValueError("streaming needs at least two DMA slots")
    lead = min(len(slots) - 1, len(groups))
    for i in range(lead):
        if not prefetched or i not in prefetched:
            stage(i, groups[i])
    for i, group in enumerate(groups):
        yield i, group, slots[i % len(slots)]
        nxt = i + lead
        if nxt < len(groups):
            stage(nxt, groups[nxt])


def complete(slot, stream):
    slot.compute_done.record(stream)
    slot.compute_used = True


def replay(slot, stream, graph, stats, counter="graph_enq"):
    start = time.perf_counter()
    stream.wait_event(slot.dma_done)
    graph.replay()
    complete(slot, stream)
    stats[counter] += time.perf_counter() - start


def fill_inputs(g, x, ids, weights):
    """Exclude padding from routing even when a larger captured graph is reused."""
    n = x.shape[0]
    g["x"][:n].copy_(x)
    g["ids"][:n].copy_(ids)
    g["w"][:n].copy_(weights)
    if n < g["x"].shape[0]:
        g["x"][n:].zero_()
        g["ids"][n:].fill_(-1)
        g["w"][n:].zero_()
    g["acc"].zero_()
    return g


def input_view(owner, name, tokens, shape, dtype, device, step, *, drop_old):
    """Grow a scratch buffer in row increments and return its typed prefix."""
    import torch

    bases = owner._gin_base
    need = math.prod(int(d) for d in shape) * torch.empty((), dtype=dtype).element_size()
    base = bases.get(name)
    if base is None or base.numel() < need:
        from sglang.srt.layers.moe import kt_lend

        rows = max(tokens, 2048)
        if kt_lend.ENABLED:
            rows = -(-rows // step) * step if step > 0 else max(rows, kt_lend._chunk())
        nbytes = -(-need * rows // tokens)
        if base is not None and drop_old:
            # MXFP4 recaptures on growth. BF16 keeps old views for earlier row counts.
            torch.cuda.synchronize(device)
            owner._gin.clear()
            owner._graphs.clear()
            owner._graph_use.clear()
            del base, bases[name]
        with kt_lend.scratch_region():
            base = torch.zeros(-(-nbytes // 256) * 256, dtype=torch.uint8, device=device)
        bases[name] = base
    return base[:need].view(dtype).view(shape)


def cutlass_workspace(owner, rows, experts, ids, device, weight_dtype, region, **options):
    """Allocate once for the full chunk. Captured graphs retain this address."""
    import torch
    from flashinfer.fused_moe import cutlass_fused_moe_workspace_size

    nbytes = cutlass_fused_moe_workspace_size(
        rows, owner.K, owner.N, experts, ids.shape[1],
        x_dtype=torch.bfloat16, weight_dtype=weight_dtype, output_dtype=torch.bfloat16,
        activation_type=owner._activation_type, tp_size=owner._tp_size, tp_rank=owner._tp_rank,
        ep_size=owner._ep_size, ep_rank=owner._ep_rank,
        use_fused_finalize=owner._use_fused_finalize, device=device, **options)
    with region():
        owner._workspace = torch.empty(nbytes, dtype=torch.uint8, device=device)
    owner._workspace_tokens = rows
    return nbytes


def reference_sum(x, ids, weights, acc, experts, load, limit=None):
    """SELFTEST only: accumulate routed SwiGLU outputs independently of the streamed kernels."""
    import torch

    ref = torch.zeros_like(acc, dtype=torch.float32)
    ids64, xf = ids.to(torch.int64), x.float()
    used = 0
    for expert in experts:
        rows, cols = torch.where(ids64 == expert)
        if not rows.numel():
            continue
        used += 1
        gate, up, down = load(expert)
        h = xf[rows]
        g, u = h @ gate.t(), h @ up.t()
        if limit is not None:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        out = (torch.nn.functional.silu(g) * u) @ down.t()
        ref.index_add_(0, rows, out * weights[rows, cols].float().unsqueeze(1))
    return ref, used
