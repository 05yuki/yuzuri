"""Group scheduling and persistent buffers shared by the MoE streamers."""
import contextlib
import math
import time
import traceback


def cache_replacements(bounds, physical, logical, cached):
    """Pair hot misses with colder hits already staged by the same transfer stream.

    The caller fences the incoming expert's DMA before reusing the victim.
    No replacement may change the source of a later transfer.
    """
    import heapq
    # Each available slot represents either its original expert or the
    # best incoming replacement seen so far. Revise the plan before any DMA.
    slots = []
    plan = {}
    for pos, e in enumerate(physical):
        lid = int(logical[e])
        count = bounds[e + 1] - bounds[e]
        if cached(lid):
            heapq.heappush(slots, (count, 1, -pos, lid, None))
        elif slots and slots[0][0] < count:
            # At equal demand drop a tentative replacement before an incumbent.
            _, _, _, old, previous = heapq.heappop(slots)
            if previous is not None:
                del plan[previous]
            plan[lid] = old
            heapq.heappush(slots, (count, 0, -pos, old, lid))
    return plan


def commit_cache_reads(pending, done, promote):
    """Called only on bounce reuse. Fence the latest transfer on this half first."""
    done.synchronize()
    return sum(promote(old, new, data, offsets) for old, new, data, offsets in pending)


def block_rows(tokens, row_block):
    return min(tokens, row_block) if row_block > 0 else tokens


def chunk_rows():
    for attr in ("get_schedule", "get_server_args"):
        try:
            from sglang.srt import runtime_context

            fn = getattr(runtime_context, attr, None)
            if fn is not None:
                return int(fn().chunked_prefill_size or 0)
        except Exception:
            pass
    return 0


def layer_device(layer):
    import torch

    w = getattr(layer, "w13_weight", None)
    return w.device if w is not None else torch.device("cuda", torch.cuda.current_device())


def physical_to_logical(layer_idx, count):
    from sglang.srt.eplb.expert_location_dispatch import get_global_expert_location_metadata

    meta = get_global_expert_location_metadata()
    if meta is None:
        return list(range(count))
    return [int(v) for v in meta.physical_to_logical_map_cpu[layer_idx][:count].tolist()]


def scratch_empty(shape, dtype, device, per_chunk=False):
    import torch

    try:
        from sglang.srt.layers.moe import kt_lend

        return kt_lend.scratch_empty(shape, dtype, device, per_chunk=per_chunk)
    except ImportError:
        return torch.empty(shape, dtype=dtype, device=device)


def scratch_region():
    try:
        from sglang.srt.layers.moe import kt_lend

        return kt_lend.scratch_region()
    except ImportError:
        return contextlib.nullcontext()


def alloc_graph_inputs(tokens, hidden, topk, device, *, per_chunk=True, extra=None):
    import torch

    def buf(shape, dtype):
        return scratch_empty(shape, dtype, device, per_chunk=per_chunk and len(shape) > 0 and shape[0] == tokens)

    gin = {
        "x": buf((tokens, hidden), torch.bfloat16),
        "ids": buf((tokens, topk), torch.int32),
        "w": buf((tokens, topk), torch.float32),
        "acc": buf((tokens, hidden), torch.bfloat16),
        "out": buf((tokens, hidden), torch.bfloat16),
    }
    if extra:
        for k, (shape, dtype) in extra.items():
            gin[k] = buf(shape, dtype)
    return gin


def _release_stream_graphs(ref):
    # Destroy graph executables before interpreter module teardown, while
    # the CUDA runtime and the streamer's allocations are still live.
    owner = ref()
    if owner is not None and owner._graphs:
        import torch
        torch.cuda.synchronize(owner.device)
        owner._graphs.clear()


def init_cutlass_runner(owner, layer, *, require_swiglu=False):
    import torch
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import _activation_type

    owner._tp_size, owner._tp_rank = layer.moe_tp_size, layer.moe_tp_rank
    owner._ep_size, owner._ep_rank = layer.moe_ep_size, layer.moe_ep_rank
    owner.transfer_stream = torch.cuda.Stream(device=owner.device)
    owner._cutlass_fused_moe = cutlass_fused_moe
    owner._activation_type = _activation_type(layer.moe_runner_config)
    if require_swiglu:
        assert owner._activation_type == ActivationType.Swiglu, owner._activation_type
    owner._use_fused_finalize = envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
    owner._workspace = None
    owner._workspace_tokens = 0
    import atexit, weakref
    owner._graphs = {}
    atexit.register(_release_stream_graphs, weakref.ref(owner))
    owner._graph_use = {}
    owner._gin = {}
    owner._gin_base = {}
    owner._capture_stream = torch.cuda.Stream(device=owner.device)
    owner._graph_pool = torch.cuda.graph_pool_handle()
    owner.calls = 0


class StreamHolder:
    """Per-rank lazy singleton holder for stream prefill backends."""

    def __init__(self, factory, log, *, threshold_mod, after_init=None, after_early=None, rank_fn=None):
        self._factory = factory
        self._log = log
        self._threshold = threshold_mod
        self._after_init = after_init
        self._after_early = after_early
        self._rank_fn = rank_fn
        self.instance = None
        self.failed = False

    def init_early(self, method, layer, *, enabled):
        if not enabled or self._threshold.START <= 0 or self.failed or self.instance is not None:
            return
        t0 = time.time()
        try:
            self.instance = self._factory(method, layer)
            if self._after_init is not None:
                self._after_init(self.instance)
            if self._after_early is not None:
                self._after_early(self.instance, t0)
        except Exception:
            self.failed = True
            self._log("early init failed:\n" + traceback.format_exc())
            raise

    def get(self, method, layer, num_tokens, *, before_check=None):
        import torch

        if self._threshold.START <= 0 or self.failed:
            return None
        if before_check is not None:
            before_check(self.instance, method, num_tokens)
        if num_tokens < self._threshold.get() or torch.cuda.is_current_stream_capturing():
            return None
        if self.instance is None:
            if self._rank_fn is not None:
                self._log(f"rank {self._rank_fn()}: first qualifying call, layer {method.kt_config.layer_idx}, "
                          f"tokens={num_tokens}")
            try:
                self.instance = self._factory(method, layer)
                if self._after_init is not None:
                    self._after_init(self.instance)
            except Exception:
                self.failed = True
                self._log("init failed:\n" + traceback.format_exc())
                raise
        return self.instance


def cutlass_rows(owner, row_block, **kw):
    rows = kw["input"].shape[0]
    step = block_rows(rows, row_block)
    if step >= rows:
        return owner._cutlass_fused_moe(**kw)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        part = dict(kw)
        for k in ("input", "token_selected_experts", "token_final_scales", "output"):
            part[k] = kw[k][r0:r1]
        owner._cutlass_fused_moe(**part)
    return kw["output"]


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
