# SPDX-License-Identifier: Apache-2.0
"""KT prefill lend (KT_PREFILL_LEND=1): during a streamed prefill the
GPU-resident weights hand their physical memory to the prefill and come back,
at the same addresses, before decode.

Model-agnostic; a tree wires it in at five points (for SGLang, the
hooks in yuzuri/hooks do):

  bind_model(model)        right after the model is built, before any weight
                           loads (model_loader._initialize_model)
  after_load()             after every module's weight processing, before the
                           KV pool is sized (load_weights_and_postprocess)
  before_forward(batch)    at the model runner's forward entry, outside any graph
  scratch_empty(...)       for buffers only a streamed prefill uses (the
                           streamer's slots and inputs, the prefill workspace)
  scratch_region()         the same for allocations made lazily inside a
                           streamed prefill (contents are not kept from one
                           prefill window to the next)
  phase()                  "load" / "decode" / "prefill", for code that picks
                           a buffer by phase

What is lent: the first model bound (a draft built later stays resident),
its decoder layers (the largest ModuleList named "layers")
and, per layer, every CUDA parameter of at least KT_PREFILL_LEND_MIN_BYTES
(default 1 MiB) whose name contains none of KT_PREFILL_LEND_SKIP
(comma-separated, default "engram": V4.1's engram is read ahead of its layer
on another stream) or of KT_PREFILL_LEND_RESIDENT (default "hc_": V4's hc
mixing weights, which the previous layer's boundary reads). The resident ones
are packed into one buffer of their own first: left where they were, each would
keep the torch cache block its lent neighbours are freed from (1.9 GB on
V4.1-1017). Each layer gets one span, its own allocation in
torch_memory_saver tag "kt_lend_weights", made layer by layer at the bind so
the originals are dropped as it goes; the span has room for the layer's
small parameters too, which the loading may stack into a fused owner.

Fused owners: after loading, a model may have stacked several parameters into
one tensor attribute and turned the parameters into views of it (Flash-Next's
gated delta net: _fused_in_proj_weight = [in_proj_qkvz; in_proj_ba]). Such a
tensor (a plain CUDA tensor attribute of a module in the layer, holding at
least one lent parameter) is taken whole into the span; every parameter of
the layer that points into it becomes a view of it there, and it is pointed
at the slot too while lent. Tensors the model derives as copies (no
parameter inside) are left alone: they stay resident.

After load, every layer is laid out again from what the loading left:
fused owners first, then the lent parameters as they are now (a repack may
have changed their shape, or made new ones of at least the minimum size),
through pinned host memory back into the same span when it fits.

Phase swap: to prefill = pause the weights tag (physical memory released,
addresses kept), resume the scratch tag; to decode = empty_cache, pause
scratch, resume weights, copy the pinned mirror back. While paused, the
weights' addresses map nothing: a read that misses the per-layer entry
faults at once. Entering layer i (a forward pre-hook on the layer and on
each child holding lent parameters, and every forward* method of the layer,
for models that call the layer by another method, like V4's
forward_hc_pre_from_prev) points the previous layer back at its span, points
layer i's lent tensors at slot i % 2 (prefetched on a side stream while
layer i-1 ran) and starts layer i+1's copy.

Chunk hint (KT_PREFILL_LEND_HINT=<prefix>): each prefill window measures the
free memory at its start, torch's peak reserved growth and the largest
forward; the rank writes <prefix>-rank<r>.json with the chunk that would
still have fitted (margin KT_PREFILL_LEND_MARGIN_MB, 256), the smallest since
the server started.

Requires torch_memory_saver (hook mode "torch").
"""

import contextlib
import math
import os
from typing import Optional
import time

import torch

_SAID = set()


def _say_once(where, exc):
    """One line the first time a guarded step fails for a reason other than its module being off, so an SGLang that
    changed under it shows in the log."""
    if isinstance(exc, ImportError) or where in _SAID:
        return
    _SAID.add(where)
    print(f"[yuzuri] {where}: {type(exc).__name__}: {exc} (said once)", flush=True)


ENABLED = os.environ.get("KT_PREFILL_LEND", "0") == "1"
MIN_BYTES = int(os.environ.get("KT_PREFILL_LEND_MIN_BYTES", str(1 << 20)))
TAG_WEIGHTS = "kt_lend_weights"
TAG_COMPACT = "kt_lend_weights_compact"
TAG_SCRATCH = "kt_lend_scratch"
HINT = os.environ.get("KT_PREFILL_LEND_HINT", "")
# 256 MiB (was 512): what a window adds outside torch's allocator measured 0 to
# 62 MiB over V4.1 and Qwen3.5 windows of 7K to 989K tokens (10-06); growth with
# the sequence is in the measured peak of a window, not in this margin
MARGIN = int(os.environ.get("KT_PREFILL_LEND_MARGIN_MB", "256")) << 20
DEBUG = os.environ.get("KT_PREFILL_LEND_DEBUG", "0") == "1"
# the spans are made anew at the end of the load when they hold this much that no parameter reads
DEAD_BYTES = int(os.environ.get("KT_PREFILL_LEND_DEAD_MB", "64")) << 20
SKIP = [w for w in os.environ.get("KT_PREFILL_LEND_SKIP", "engram").split(",") if w]
RESIDENT = [
    w for w in os.environ.get("KT_PREFILL_LEND_RESIDENT", "hc_").split(",") if w
]
# KT_PREFILL_LEND_IDLE: lent but not brought back layer by layer during a
# prefill, for weights the prefill path never reads (GLM-5.3's hot experts:
# its full-GPU prefill writes every expert into its own slot). Laid out at the
# end of the span; only the part before them is copied into the slot, and they
# keep pointing at the paused span, so a read faults instead of going wrong.
IDLE = [w for w in os.environ.get("KT_PREFILL_LEND_IDLE", "").split(",") if w]
# KT_PREFILL_LEND_PFONLY: lent weights only the prefill reads (Flash-Next's bf16
# hyper-connection mix; decode runs int8 copies): in the mirror and the slot
# copy, laid out at the end of the layer, but not in the decode span; outside a
# layer's prefill turn they point at an empty tensor
PFONLY = [w for w in os.environ.get("KT_PREFILL_LEND_PFONLY", "").split(",") if w]
if PFONLY and IDLE:
    raise RuntimeError("KT_PREFILL_LEND_PFONLY and KT_PREFILL_LEND_IDLE do not combine")
# KT_PREFILL_LEND_LONG_SEQ: an extend below the streaming threshold still runs
# lent when its sequence is this long (65536). A long prompt's last chunk, or a
# short turn on a long conversation, makes prefix-sized buffers (V4.1's indexer
# gathers every compressed K: 484 MiB at a 989K-token prefix) that a card with
# its weights and KV pool back does not have room for (10-06). Not with IDLE:
# its weights are not brought back for a forward the streamer does not take.
LONG_SEQ = int(os.environ.get("KT_PREFILL_LEND_LONG_SEQ", "65536"))
# torch's cache handed back before every chunk of a window, so no chunk's cached
# blocks split the next one's tensors
EMPTY_EACH_CHUNK = os.environ.get("KT_PREFILL_LEND_EMPTY_EACH_CHUNK", "1") == "1"
# KT_PREFILL_LEND_SNAPSHOT=<prefix>: torch's allocation history of the first
# window of at least KT_PREFILL_LEND_SNAPSHOT_ROWS rows (16384), dumped to
# <prefix>-<device>.pickle at its end
SNAPSHOT = os.environ.get("KT_PREFILL_LEND_SNAPSHOT", "")
SNAPSHOT_ROWS = int(os.environ.get("KT_PREFILL_LEND_SNAPSHOT_ROWS", "16384"))

WINDOW_END = []  # callables run as a prefill window ends, before the allocator's cache is returned
STATE = {
    "phase": "load",
    "scratch_bytes": 0,
    "scratch_chunk_bytes": 0,
    "to_prefill": 0,
    "to_decode": 0,
}
_saver = None


if os.environ.get("KT_FAULTHANDLER", "0") == "1":  # every thread's stack on SIGUSR1
    import faulthandler as _faulthandler
    import signal as _signal

    _faulthandler.register(_signal.SIGUSR1, all_threads=True)


def _log(msg: str) -> None:
    print(f"[kt-lend] {msg}", flush=True)


def _tms():
    global _saver
    if _saver is None:
        import torch_memory_saver as m

        _saver = m.torch_memory_saver
        # SGLang's own memory saver (--enable-memory-saver) has set the saver up already, in its mode: the lend's
        # regions, pauses and resumes go by tag in either mode, so it is used as it is
        if getattr(_saver, "_impl_ctor_kwargs", None) is not None:
            _saver.hook_mode = "torch"
    return _saver


def _align(n: int) -> int:
    return (n + 255) & ~255


def _ready(t) -> bool:
    return not isinstance(t, torch.nn.parameter.UninitializedParameter)


def _nbytes(t) -> int:
    if isinstance(t, torch.nn.parameter.UninitializedParameter):
        # a GGUF qweight before the load materializes it: room for the
        # largest type the GGUF uses for dense weights (Q8_0, 8.5 bits)
        shape = getattr(t, "tensor_shape", None)
        return int(math.prod(shape)) * 9 // 8 if shape else 0
    return t.numel() * t.element_size()


def _tail(q) -> int:
    """Bytes past a parameter that a kernel reads and that must be zero: its
    owner says so in _kt_read_past (a GGUF weight's MMQ tail: the kernel reads
    a row out to 512 values). The layout keeps that room and zeroes it. Left
    out, the kernel read the next parameter or a slot's old bytes there: a
    block scale that is not finite times a zero activation is NaN in the last
    output column of every row (Flash-Next GGUF at TP=1, 11-16)."""
    return int(getattr(q, "_kt_read_past", 0) or 0)


def _pinned_bounce(n: int):
    """(a pinned host buffer of n bytes, whether it is reused). KT_FAST_PINNED=1
    with kt_pinned: one reused bounce instead of a cudaHostAlloc per layer; the
    copies through it are synchronous, so the next layer may reuse it."""
    try:
        from sglang.srt.layers.moe import kt_pinned
    except ImportError:
        return torch.empty(n, dtype=torch.uint8, pin_memory=True), False
    return kt_pinned.bounce(n), bool(kt_pinned.ENABLED)


MIRROR = os.environ.get("KT_PREFILL_LEND_MIRROR", "ram")  # ram | gguf | file
MIRROR_DIR = os.environ.get("KT_PREFILL_LEND_MIRROR_DIR", os.path.expanduser("~/.cache/kt-lend"))
# KT_PREFILL_LEND_MIRROR_THREADS: the mirror's copy threads (kt_cpus: this rank's share of the cores when unset)
_MPIECE = 4 << 20


def _mirror_bounces() -> None:
    import concurrent.futures as cf

    maxspan = max(STATE["spans"])
    STATE["mirror"].update(
        bounces=[_pinned_empty(((maxspan + 4095) // 4096 + 2) * 4096) for _ in range(2)],
        pool=cf.ThreadPoolExecutor(
            max_workers=__import__("sglang.srt.layers.moe.kt_cpus", fromlist=["threads"]).threads(
                "KT_PREFILL_LEND_MIRROR_THREADS")),
        reads={},
    )


def _mirror_open_file(host: torch.Tensor) -> None:
    """Write the pinned mirror to a file (O_DIRECT reads later)."""
    import atexit

    os.makedirs(MIRROR_DIR, exist_ok=True)
    path = os.path.join(MIRROR_DIR, f"mirror-{os.getpid()}-r{_rank()}.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
    total = host.numel()
    mv = memoryview(host.numpy())
    tail = total % 4096
    body = total - tail
    t0 = time.perf_counter()
    off = 0
    while off < body:
        w = os.pwritev(fd, [mv[off : off + min(_MPIECE, body - off)]], off)
        if w <= 0:
            raise IOError(f"mirror write failed at {off}")
        off += w
    if tail:
        pad = torch.empty(4096, dtype=torch.uint8, pin_memory=True)
        pad[:tail].copy_(host[body:])
        os.pwritev(fd, [memoryview(pad.numpy())], body)
    os.fsync(fd)
    # one segment a layer: (bounce offset, bytes, "direct", (fd, file offset))
    segs = {i: [(0, STATE["spans"][i], "direct", (fd, STATE["bases"][i]))] for i in range(len(STATE["spans"]))}
    STATE["mirror"] = dict(mode="file", fd=fd, path=path, segs=segs, total=total)
    _mirror_bounces()
    atexit.register(_mirror_close)
    _log(f"mirror of {total / 1e9:.3f} GB written to {path} in {time.perf_counter() - t0:.1f} s; "
         f"the pinned copy is freed, two bounces of {max(STATE['spans']) >> 20} MiB stay")


def _mirror_open_gguf(host: torch.Tensor) -> None:
    """Every lent parameter matched to the GGUF tensor(s) holding its bytes, verified; the rest pinned."""
    import glob

    import numpy as np
    from gguf import GGUFReader
    from sglang.srt.runtime_context import get_server_args

    gdir = os.environ.get("KT_GGUF_V41_DENSE") or get_server_args().kt_weight_path
    shards = sorted(glob.glob(os.path.join(gdir, "*.gguf"))) if os.path.isdir(gdir) else [gdir]
    t0 = time.perf_counter()
    heads = {}  # first 4 KiB of a tensor's bytes -> (path, data offset, bytes, mmap array)
    exps = {}  # expert tensors by name: (path, data offset, bytes, [E, rows, cols], mmap array)
    readers = []
    for path in shards:
        r = GGUFReader(path)
        readers.append(r)
        for t in r.tensors:
            if ".ffn_" in t.name and "_exps" in t.name:
                exps[t.name] = (path, int(t.data_offset), int(t.n_bytes), [int(x) for x in t.shape][::-1], np.asarray(t.data))
                continue
            if int(t.n_bytes) < (1 << 20):
                continue
            a = np.asarray(t.data).reshape(-1)
            heads.setdefault(a[:4096].tobytes(), (path, int(t.data_offset), int(t.n_bytes), a))
    hv = host.numpy()
    fds = {}
    segs = {}
    residual_parts = []  # (layer, bounce offset, bytes, host offset)
    matched = unmatched = 0
    for i, (lay, base) in enumerate(zip(STATE["layouts"], STATE["bases"])):
        segs[i] = []
        for item in lay:
            if item[0] != "param":
                continue
            off, n = item[4], item[5]
            tail = STATE.get("tails", {}).get(i, {}).get(item[1], 0)
            if tail:  # the zeros past the parameter come from the pinned copy
                residual_parts.append((i, off + n, tail, base + off + n))
                unmatched += tail
            pos = 0
            parts = []
            while pos < n:
                hit = heads.get(hv[base + off + pos : base + off + pos + 4096].tobytes())
                if hit is None or hit[2] > n - pos:
                    break
                path, doff, nb, a = hit
                # the whole tensor's bytes against the mirror's
                if not np.array_equal(a, hv[base + off + pos : base + off + pos + nb]):
                    break
                parts.append((off + pos, nb, path, doff))
                pos += nb
            if pos == n and parts:
                for (o, nb, path, doff) in parts:
                    if path not in fds:
                        fds[path] = os.open(path, os.O_RDONLY)
                    segs[i].append((o, nb, "direct", (fds[path], doff)))
                matched += n
                continue
            # hot GGUF experts on the GPU (kt_gguf_hot.py): w13_qweight [E, 2N, rb] is gate then up rows of
            # experts 0..E-1 (the base set a window puts back), w2_qweight [E, K, rb] their down rows
            hot = _mirror_hot_segments(item, i, base + off, hv, exps)
            if hot is not None:
                for (o, nb, path, doff) in hot:
                    if path not in fds:
                        fds[path] = os.open(path, os.O_RDONLY)
                    segs[i].append((off + o, nb, "direct", (fds[path], doff)))
                matched += n
                continue
            if True:
                residual_parts.append((i, off, n, base + off))
                unmatched += n
                if len(residual_parts) <= 6:
                    _log(f"mirror: no GGUF source for layer {i} {item[1]} ({item[3]}, {n >> 20} MiB)")
    residual = _pinned_empty(max(1, unmatched))
    rpos = 0
    for (i, off, n, hoff) in residual_parts:
        residual[rpos : rpos + n].copy_(host[hoff : hoff + n])
        segs[i].append((off, n, "pinned", rpos))
        rpos += n
    del readers, heads
    STATE["mirror"] = dict(mode="gguf", fds=fds, segs=segs, residual=residual, total=host.numel())
    _mirror_bounces()
    _log(f"mirror from the GGUF: {matched / 1e9:.3f} GB of lent bytes matched to the shards' tensors, "
         f"{unmatched / 1e6:.1f} MB kept pinned, matched in {time.perf_counter() - t0:.1f} s; "
         f"the pinned copy is freed, two bounces of {max(STATE['spans']) >> 20} MiB stay")


def _mirror_hot_why(name: str, layer_idx: int, e: int, path, a, h) -> None:
    """The first hot slot that did not match its GGUF expert, once per launch: where the bytes differ."""
    import numpy as np

    if STATE.get("mirror_hot_why_logged"):
        return
    STATE["mirror_hot_why_logged"] = True
    d = np.flatnonzero(a != h)
    first = int(d[0]) if d.size else -1
    _log(f"mirror: hot slot of layer {layer_idx} {name} expert {e} vs {path.split('/')[-1]}: {d.size} of {a.size} bytes differ, "
         f"first at {first}, slot bytes zero {int((h == 0).sum())}/{h.size}, file bytes zero {int((a == 0).sum())}/{a.size}, "
         f"slot head {h[:8].tolist()} file head {a[:8].tolist()}")


def _mirror_hot_segments(item, layer_idx: int, hoff: int, hv, exps):
    """Segments (param offset, bytes, path, file offset) of a hot-expert parameter, verified; None if not one."""
    import numpy as np

    name = item[1]
    if not (name.endswith("w13_qweight") or name.endswith("w2_qweight")):
        return None
    try:
        gate = exps[f"blk.{layer_idx}.ffn_gate_exps.weight"]
        up = exps[f"blk.{layer_idx}.ffn_up_exps.weight"]
        down = exps[f"blk.{layer_idx}.ffn_down_exps.weight"]
    except KeyError:
        return None
    n = item[5]
    segs = []
    if name.endswith("w13_qweight"):
        _, N, rb = gate[3][0], gate[3][1], gate[2] // (gate[3][0] * gate[3][1])
        per = N * rb
        E = n // (2 * per)
        if E * 2 * per != n:
            return None
        o = 0
        for e in range(E):
            for (path, doff, nb, shape, a) in (gate, up):
                foff = e * per
                if not np.array_equal(a.reshape(-1)[foff : foff + per], hv[hoff + o : hoff + o + per]):
                    _mirror_hot_why(name, layer_idx, e, path, a.reshape(-1)[foff : foff + per], hv[hoff + o : hoff + o + per])
                    return None
                segs.append((o, per, path, doff + foff))
                o += per
    else:
        _, K, rb = down[3][0], down[3][1], down[2] // (down[3][0] * down[3][1])
        per = K * rb
        E = n // per
        if E * per != n:
            return None
        path, doff, nb, shape, a = down
        for e in range(E):
            foff = e * per
            if not np.array_equal(a.reshape(-1)[foff : foff + per], hv[hoff + e * per : hoff + (e + 1) * per]):
                _mirror_hot_why(name, layer_idx, e, path, a.reshape(-1)[foff : foff + per], hv[hoff + e * per : hoff + (e + 1) * per])
                return None
            segs.append((e * per, per, path, doff + foff))
    return segs


def _mirror_close() -> None:
    m = STATE.pop("mirror", None)
    if m is None or m.get("mode") != "file":
        return
    try:
        os.close(m["fd"])
        os.unlink(m["path"])
    except OSError:
        pass


def _mirror_read_layer(i: int, k: int) -> None:
    """Layer i's bytes into bounce k: file segments in 4 MiB pieces on the pool, pinned ones copied."""
    m = STATE["mirror"]
    bounce = m["bounces"][k]
    mv = memoryview(bounce.numpy())
    futs = []

    def piece(fd, foff, boff, nb, direct):
        if direct:
            # O_DIRECT: a 4 KiB-aligned window holding the bytes, read to the bounce at the same misalignment
            lo = foff // 4096 * 4096
            hi = min(-(-(foff + nb) // 4096) * 4096, -(-m["total"] // 4096) * 4096)
            dst = boff - (foff - lo)
            got = 0
            while got < hi - lo:
                r = os.preadv(fd, [mv[dst + got : dst + (hi - lo)]], lo + got)
                if r <= 0:
                    raise IOError(f"short mirror read at {lo + got}")
                got += r
        else:
            got = 0
            while got < nb:
                r = os.preadv(fd, [mv[boff + got : boff + nb]], foff + got)
                if r <= 0:
                    raise IOError(f"short GGUF read at {foff + got}")
                got += r

    for (o, nb, kind, src) in m["segs"][i]:
        if kind == "pinned":
            bounce[4096 + o : 4096 + o + nb].copy_(m["residual"][src : src + nb])
            continue
        fd, foff = src
        direct = m["mode"] == "file"
        for a in range(0, nb, _MPIECE):
            futs.append(m["pool"].submit(piece, fd, foff + a, 4096 + o + a, min(_MPIECE, nb - a), direct))
    for f in futs:
        f.result()


def _mirror_view(i: int, k: int, n: int) -> torch.Tensor:
    """The first n bytes of layer i as laid out in bounce k (the layer starts at byte 4096 of the bounce)."""
    return STATE["mirror"]["bounces"][k][4096 : 4096 + n]


def _mirror_submit(i: int) -> None:
    """Layer i's bytes start reading into bounce i % 2 (whose last copy to the device must be done)."""
    m = STATE["mirror"]
    if i in m["reads"] or i >= len(STATE["spans"]):
        return
    k = i % 2
    ev = STATE.get("pf_ready", [None, None])[k]
    if ev is not None and STATE.get("pf_bounce_used", [False, False])[k]:
        ev.synchronize()
    m["reads"][i] = m["pool"].submit(_mirror_read_layer, i, k)


def _mirror_wait(i: int) -> None:
    m = STATE["mirror"]
    _mirror_submit(i)
    m["reads"].pop(i).result()


def _pinned_empty(n: int) -> torch.Tensor:
    """The host mirror: THP + cudaHostRegister with kt_pinned (KT_FAST_PINNED=1)."""
    try:
        from sglang.srt.layers.moe import kt_pinned
    except ImportError:
        return torch.empty(n, dtype=torch.uint8, pin_memory=True)
    return kt_pinned.empty((n,), torch.uint8)


def phase() -> str:
    return STATE["phase"]


# -- scratch ---------------------------------------------------------------------


def scratch_empty(shape, dtype, device, per_chunk: bool = False) -> torch.Tensor:
    """A tensor resident only during a streamed prefill (a plain one when
    lending is off). Call before the weights load. per_chunk: its size grows
    with the prefill chunk (counted for the chunk hint)."""
    if not ENABLED:
        return torch.empty(shape, dtype=dtype, device=device)
    with _tms().region(tag=TAG_SCRATCH):
        t = torch.empty(shape, dtype=dtype, device=device)
    STATE["scratch_bytes"] += _nbytes(t)
    if per_chunk:
        STATE["scratch_chunk_bytes"] += _nbytes(t)
    return t


def scratch_region():
    """Allocations inside go to the scratch tag while lending is on. Meant for
    buffers a streamed prefill makes on its first use (the tag is resident
    then); outside a prefill they are made as plain allocations."""
    if not ENABLED or STATE["phase"] == "decode":
        return contextlib.nullcontext()
    return _tms().region(tag=TAG_SCRATCH)


# -- layout ----------------------------------------------------------------------
# A layer's layout is a list of items, each placed at a byte offset of its span:
#   ("param", name, shape, dtype, off, nbytes)
#   ("owner", module, attr, shape, dtype, off, nbytes, [(name, shape, dtype, delta, nbytes), ...])
# where an owner's inner parameters are views at off + delta.


def _decoder_layers(model):
    best, best_bytes = None, 0
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.ModuleList) or not (
            name == "layers" or name.endswith(".layers")
        ):
            continue
        nb = sum(_nbytes(p) for p in m.parameters() if p.device.type == "cuda")
        if nb > best_bytes:
            best, best_bytes = m, nb
    if best is None:
        return []
    return [
        l
        for l in best
        if isinstance(l, torch.nn.Module) and type(l).__name__ != "PPMissingLayer"
    ]


def _place(dspan, item):
    if item[0] == "param":
        _, name, shape, dtype, off, nb = item
        return dspan[off : off + nb].view(dtype).view(shape)
    _, mod, attr, shape, dtype, off, nb, inner = item
    return dspan[off : off + nb].view(dtype).view(shape)


def _point(layer, dspan, layout, limit=None) -> None:
    """Point the layer's lent tensors at dspan (its device span or a slot);
    with a limit, only those placed before it."""
    STATE["pf_quiet"] = STATE.get("pf_quiet", 0) + 1
    try:
        _point_items(layer, dspan, layout, limit)
    finally:
        STATE["pf_quiet"] -= 1


def _point_items(layer, dspan, layout, limit) -> None:
    for item in layout:
        if limit is not None and (item[4] if item[0] == "param" else item[5]) >= limit:
            continue
        if item[0] == "param":
            layer.get_parameter(item[1]).data = _place(dspan, item)
        else:
            _, mod, attr, shape, dtype, off, nb, inner = item
            setattr(mod, attr, _place(dspan, item))
            for name, pshape, pdtype, delta, pnb in inner:
                layer.get_parameter(name).data = (
                    dspan[off + delta : off + delta + pnb].view(pdtype).view(pshape)
                )


def _pfonly_empty(layer, layout, dec) -> None:
    """The layer's prefill-only weights (placed at or after dec) point at empty tensors."""
    STATE["pf_quiet"] = STATE.get("pf_quiet", 0) + 1
    try:
        for item in layout:
            if item[0] == "param" and item[4] >= dec:
                layer.get_parameter(item[1]).data = torch.empty(
                    0, dtype=item[3], device=STATE["device"]
                )
    finally:
        STATE["pf_quiet"] -= 1


def _point_back(i: int) -> None:
    """Layer i back at its decode span (prefill-only weights at empty tensors)."""
    dec = STATE.get("dec_end", {}).get(i)
    _point(STATE["layers"][i], STATE["dev_spans"][i], STATE["layouts"][i], limit=dec)
    if dec is not None and dec < STATE["spans"][i]:
        _pfonly_empty(STATE["layers"][i], STATE["layouts"][i], dec)


def bind_model(model) -> None:
    """Right after the model is built: each decoder layer's large CUDA
    parameters move into one span of their own, layer by layer."""
    if not ENABLED or "layers" in STATE or STATE["phase"] != "load":
        return
    layers = _decoder_layers(model)
    _say_named_out(layers)
    _pack_resident(layers)
    entries = []
    for layer in layers:
        lay, off, slack = [], 0, 0
        for name, p in layer.named_parameters():
            if isinstance(p, torch.nn.parameter.UninitializedParameter):
                if not os.environ.get("KT_GGUF_V41_DENSE"):
                    slack += _align(
                        _nbytes(p)
                    )  # GGUF qweight: made by the load, taken in after it
                continue
            if (
                p.device.type != "cuda"
                or not p.is_contiguous()
                or any(w in name for w in SKIP + PFONLY + RESIDENT)
            ):
                continue
            if _nbytes(p) < MIN_BYTES:
                # room for it in case the loading stacks it into a fused
                # owner with lent parameters (Flash-Next's in_proj_ba)
                slack += _align(_nbytes(p))
                continue
            lay.append(("param", name, tuple(p.shape), p.dtype, off, _nbytes(p)))
            off = _align(off + _nbytes(p))
        if lay:
            entries.append((layer, lay, _align(off) + slack))
    if not entries:
        _log("no decoder layer with lendable weights: off")
        return
    device = entries[0][0].get_parameter(entries[0][1][0][1]).device
    dev_spans = []
    gguf_dense = bool(os.environ.get("KT_GGUF_V41_DENSE"))
    STATE["plain"] = set(range(len(entries))) if gguf_dense else set()
    for idx, (layer, lay, span) in enumerate(entries):
        with contextlib.nullcontext() if gguf_dense else _tms().region(tag=TAG_WEIGHTS):
            dspan = torch.empty(span, dtype=torch.uint8, device=device)
        for item in lay:
            _place(dspan, item).copy_(layer.get_parameter(item[1]))
        _point(layer, dspan, lay)
        dev_spans.append(dspan)
        # the dropped originals go back to torch's cache, not to the driver,
        # and torch_memory_saver allocates from the driver: hand them back
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        _hook_entries(layer, idx, {item[1] for item in lay})
    STATE.update(
        layers=[e[0] for e in entries],
        layouts=[e[1] for e in entries],
        spans=[e[2] for e in entries],
        dev_spans=dev_spans,
        dev_full=list(dev_spans),
        device=device,
        counts=dict(owners=0, grown=0, moved=0, dropped=0, aliases=0, early=0),
    )
    for idx, (layer, _, _) in enumerate(entries):
        for m in layer.modules():
            m._kt_lend_layer = idx
    # the one-layer slots now, while the card is empty (the spans' room
    # covers what moving the owners in adds)
    STATE["slots"] = [
        scratch_empty((max(STATE["spans"]),), torch.uint8, device) for _ in range(2)
    ]
    _log(
        f"{len(entries)} decoder layers, {sum(STATE['spans']) / 1e9:.3f} GB of weights in per-layer "
        f"spans on {device} (min parameter {MIN_BYTES / 1e6:.1f} MB)"
    )


def _say_named_out(layers) -> None:
    """One line for what the name filters keep out of the lend: a model whose parameter names happen to contain
    one of the words serves right and lends less, and this is where that shows."""
    for var, words, why in (
        ("KT_PREFILL_LEND_SKIP", SKIP, "not lent, left where they are"),
        ("KT_PREFILL_LEND_RESIDENT", RESIDENT, "not lent, packed into one resident buffer"),
    ):
        for w in words:
            hit = [
                p
                for layer in layers
                for name, p in layer.named_parameters()
                if w in name and _ready(p) and p.device.type == "cuda"
            ]
            if hit:
                print(
                    f"[kt-lend] {len(hit)} parameters ({sum(_nbytes(p) for p in hit) / 2**20:.0f} MiB) whose name "
                    f"contains '{w}' are {why} (the words are {var}={','.join(words)})",
                    flush=True,
                )


def _pack_resident(layers) -> None:
    """The layers' KT_PREFILL_LEND_RESIDENT parameters into one buffer, so their
    originals are freed with the lent ones."""
    found = [
        (layer, name, p)
        for layer in layers
        for name, p in layer.named_parameters()
        # (kt-lend-gguf) the name first, uninitialized GGUF parameters never touched
        if any(w in name for w in RESIDENT)
        and _ready(p)
        and p.device.type == "cuda"
        and p.is_contiguous()
    ]
    if not found:
        return
    offs, total = [], 0
    for _, _, p in found:
        offs.append(total)
        total = _align(total + _nbytes(p))
    buf = torch.empty(total, dtype=torch.uint8, device=found[0][2].device)
    for (layer, name, p), off in zip(found, offs):
        view = buf[off : off + _nbytes(p)].view(p.dtype).view(p.shape)
        view.copy_(p)
        p.data = view
    STATE["resident"] = buf
    _log(f"{len(found)} parameters resident in one buffer of {total / 1e6:.1f} MB")


def _hook_entries(layer, idx: int, lent) -> None:
    """Every way into layer idx enters it: its own forward, the children
    holding lent parameters, and its other forward* methods."""
    layer._kt_lend_idx = idx
    layer.register_forward_pre_hook(_enter_hook)
    for cname, child in layer.named_children():
        if any(n.startswith(cname + ".") for n in lent):
            child._kt_lend_idx = idx
            child.register_forward_pre_hook(_enter_hook)
    for name in dir(type(layer)):
        if (
            name.startswith("forward")
            and name != "forward"
            and callable(getattr(type(layer), name))
        ):
            setattr(layer, name, _entering(getattr(layer, name), idx))


_GUARDS = {}  # (class, owner attrs) -> the class that enters the layer at a read of a lent tensor


def _guarded(cls, attrs):
    """cls with reads of lent tensors entering their layer: a lent parameter is found through Module.__getattr__,
    a fused owner's tensor (a plain attribute) through a property of its name."""
    key = (cls, attrs)
    g = _GUARDS.get(key)
    if g is not None:
        return g

    def __getattr__(self, name):
        d = self.__dict__
        if name in d["_kt_lend_reads"] and not STATE.get("pf_quiet"):
            _enter_quiet(d["_kt_lend_read_idx"])
        return cls.__getattr__(self, name)

    body = {"__getattr__": __getattr__, "__module__": cls.__module__, "__qualname__": cls.__qualname__}
    for attr in attrs:

        def get(self, attr=attr):
            if not STATE.get("pf_quiet"):
                _enter_quiet(self.__dict__["_kt_lend_read_idx"])
            return self.__dict__[attr]

        def put(self, value, attr=attr):
            self.__dict__[attr] = value

        body[attr] = property(get, put)
    g = _GUARDS[key] = type(cls.__name__, (cls,), body)
    return g


def _enter_quiet(idx: int) -> None:
    """_enter from a read: what entering the layer reads itself does not enter it again."""
    STATE["pf_quiet"] = STATE.get("pf_quiet", 0) + 1
    try:
        _enter(idx)
    finally:
        STATE["pf_quiet"] -= 1


def _arm_reads() -> None:
    """A prefill window opens: every module holding a lent tensor enters its layer when the tensor is read, whoever
    reads it (code that reads a layer's weights before the layer runs, as a tail's source KV write does). The
    modules get their own classes back at the window's end, so a decode pays nothing."""
    key = tuple(id(lay) for lay in STATE["layouts"]) + tuple(len(lay) for lay in STATE["layouts"])
    if STATE.get("guard_key") != key:
        found = {}  # id(module) -> [module, layer index, parameter names, owner attrs]
        for idx, (layer, lay) in enumerate(zip(STATE["layers"], STATE["layouts"])):
            for item in lay:
                if item[0] == "param":
                    path, _, leaf = item[1].rpartition(".")
                    try:
                        mod = layer.get_submodule(path) if path else layer
                    except AttributeError:
                        continue
                    rec = found.setdefault(id(mod), [mod, idx, set(), set()])
                    if rec[1] == idx:
                        rec[2].add(leaf)
                else:
                    rec = found.setdefault(id(item[1]), [item[1], idx, set(), set()])
                    if rec[1] == idx:
                        rec[3].add(item[2])
        guards = []
        for mod, idx, names, attrs in found.values():
            cls = type(mod)
            if cls.__getattr__ is not torch.nn.Module.__getattr__:
                continue  # a class with its own lookup keeps it; its forward hooks still enter the layer
            guards.append((mod, cls, _guarded(cls, tuple(sorted(attrs))), idx, frozenset(names)))
        STATE["guards"], STATE["guard_key"] = guards, key
    for mod, cls, g, idx, names in STATE["guards"]:
        d = mod.__dict__
        d["_kt_lend_reads"], d["_kt_lend_read_idx"] = names, idx
        if type(mod) is cls:
            mod.__class__ = g


def _disarm_reads() -> None:
    for mod, cls, g, idx, names in STATE.get("guards", ()):
        if type(mod) is g:
            mod.__class__ = cls


def _entering(fn, idx: int):
    def wrapper(*args, **kwargs):
        _enter(idx)
        return fn(*args, **kwargs)

    return wrapper


def _lent_names(lay):
    """The parameter names a layout lends, an owner's inner ones included."""
    names = []
    for item in lay:
        if item[0] == "param":
            names.append(item[1])
        else:
            names += [rec[0] for rec in item[7]]
    return names


def _owners_after_load(layer, lay):
    """Plain CUDA tensor attributes in the layer that hold at least one lent
    parameter: [(module, attr, tensor, [(name, delta)]...)]."""
    params = dict(layer.named_parameters())
    lent = set(_lent_names(lay))
    found = []
    for mod in layer.modules():
        for attr, val in list(vars(mod).items()):
            if attr.startswith("_parameters") or attr.startswith("_buffers"):
                continue
            if (
                not torch.is_tensor(val)
                or isinstance(val, torch.nn.Parameter)
                or not val.is_cuda
            ):
                continue
            if not val.is_contiguous() or _nbytes(val) < MIN_BYTES:
                continue
            lo, hi = val.data_ptr(), val.data_ptr() + _nbytes(val)
            inner = [
                (n, p.data_ptr() - lo)
                for n, p in params.items()
                if _ready(p) and p.is_cuda and lo <= p.data_ptr() < hi and p.is_contiguous()
            ]
            if any(n in lent for n, _ in inner):
                found.append((mod, attr, val, inner))
    return found


def _relayout(i: int, counts) -> None:
    """Lay layer i out again from what the loading left: fused owners
    first, then the lent parameters as they are now, through pinned host
    memory back into the same span when it fits."""
    device = STATE["device"]
    layer = STATE["layers"][i]
    lay = STATE["layouts"][i]
    full = STATE["dev_full"][i]
    lo, hi = full.data_ptr(), full.data_ptr() + full.numel()
    found = _owners_after_load(layer, lay)
    inner_names = {n for _, _, _, inner in found for n, _ in inner}
    new, off = [], 0
    for mod, attr, val, inner in found:
        recs = [
            (
                n,
                tuple(layer.get_parameter(n).shape),
                layer.get_parameter(n).dtype,
                d,
                _nbytes(layer.get_parameter(n)),
            )
            for n, d in inner
        ]
        new.append(
            ("owner", mod, attr, tuple(val.shape), val.dtype, off, _nbytes(val), recs)
        )
        off = _align(off + _nbytes(val))
        counts["owners"] += 1
    mod = val = inner = None  # the owners' originals go when the layer is pointed away
    params = dict(layer.named_parameters())
    # a layer laid out again during the load has owner items: their inner
    # parameters are what it lends (taking item[1], the owner's module, as a
    # name dropped the owner and overwrote it in place, 10-05)
    names = _lent_names(lay)
    # what the loading made anew (a repack under another name) and is big
    # enough is lent too
    names += [
        n
        for n, q in params.items()
        if n not in names
        and _ready(q)
        and q.is_cuda
        and q.is_contiguous()
        and _nbytes(q) >= MIN_BYTES
        and not any(w in n for w in SKIP + RESIDENT)
        and (STATE.get("final") or not any(w in n for w in PFONLY))
    ]
    # prefill-only weights only in after_load's final pass: a layer laid out
    # again during the load (after_module) keeps them in its span, or the
    # final pass would find them emptied
    pfonly = PFONLY if STATE.get("final") else []
    names = (
        [n for n in names if not any(w in n for w in IDLE + pfonly)]
        + [n for n in names if any(w in n for w in IDLE)]
        + [n for n in names if any(w in n for w in pfonly)]
    )
    active = pfo = None
    tails = {}
    for name in names:
        q = params.get(name)
        if active is None and any(w in name for w in IDLE):
            active = off
        if pfo is None and any(w in name for w in pfonly):
            pfo = off
        if (
            name in inner_names
            or q is None
            or not _ready(q)
            or not q.is_cuda
            or not q.is_contiguous()
        ):
            if q is None:
                # a second name for a parameter registered under another one
                # (alias_or_bind_derived_param: Flash-Next's *_blockscale_swizzled
                # is w*_weight_scale), which named_parameters() lists once
                try:
                    alias = any(layer.get_parameter(name) is v for v in params.values())
                except AttributeError:
                    alias = False
                counts["aliases" if alias else "dropped"] += 1
                if not alias:
                    counts.setdefault("gone_names", set()).add(name)
            continue
        if not lo <= q.data_ptr() < hi:
            counts["moved"] += 1
        tail = _tail(q)
        if tail:
            tails[name] = tail
        new.append(("param", name, tuple(q.shape), q.dtype, off, _nbytes(q)))
        off = _align(off + _nbytes(q) + tail)
    params = q = None
    span = _align(off)
    STATE.setdefault("active", {})[i] = span if active is None else active
    dec = span if pfo is None else pfo
    STATE.setdefault("dec_end", {})[i] = dec
    # prefill-only bytes the current span holds: only those come back by making
    # a smaller one (bind_model leaves them out, so a layer the load did not lay
    # out again holds none, and its span differs from dec by the bind's slack)
    pf_held = sum(
        item[5]
        for item in new
        if item[0] == "param"
        and item[4] >= dec
        and lo <= layer.get_parameter(item[1]).data_ptr() < hi
    )
    # through pinned host memory, back into the same span (the bind left
    # room for the small parameters an owner may take in): freeing a span
    # and making a slightly larger one cut a new segment per layer on one
    # Flash-Next rank, and the card ran out after ~20 layers
    (host, reused), src = _pinned_bounce(span), None
    for item in new:
        src = (
            getattr(item[1], item[2])
            if item[0] == "owner"
            else layer.get_parameter(item[1])
        )
        _place(host, item).copy_(src)
        if item[0] == "param" and tails.get(item[1]):
            host[item[4] + item[5] : item[4] + item[5] + tails[item[1]]].zero_()
    STATE.setdefault("tails", {})[i] = tails
    _point(layer, host, new)
    STATE["dev_spans"][i] = None
    del found, src
    # the decode span ends before the prefill-only weights; one that holds 1 MiB
    # or more of them is made anew so the memory goes back. Not for the bind's
    # slack: a span freed and made again does not go back to the driver (the
    # pool keeps the segment), and 48 layers of that ran a Flash-Next rank out
    # of memory with KT_PREFILL_LEND_PFONLY (10-15)
    held = full.numel()
    shrink = dec < span and pf_held >= (1 << 20)
    in_place = dec <= held and not shrink and i not in STATE.get("plain", ())
    STATE.get("plain", set()).discard(i)
    if in_place:
        dspan = full[:dec]
        # the originals dropped above go back to the driver here too: left in torch's cache, the next lasting
        # allocation of the load is cut from one and keeps its whole segment
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    else:
        STATE["dev_full"][i] = None
        del full
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        with _tms().region(tag=TAG_WEIGHTS):
            dspan = torch.empty(dec, dtype=torch.uint8, device=device)
        STATE["dev_full"][i] = dspan
        counts["grown"] += 1
    if DEBUG:
        def _sizes(items):
            return {(it[1] if it[0] == "param" else f"owner {type(it[1]).__name__}.{it[2]}"): it[5 if it[0] == "param" else 6]
                    for it in items}
        was, now = _sizes(lay), _sizes(new)
        _log(f"relayout layer {i}: in {[(k, v) for k, v in now.items() if was.get(k) != v]}, "
             f"before {[(k, v) for k, v in was.items() if now.get(k) != v]}")
    if DEBUG:
        _log(
            f"relayout layer {i} on {device}: span {STATE['spans'][i]} -> {span} bytes (decode {dec}, "
            f"held {held}, prefill-only in it {pf_held}) "
            f"({'in place' if in_place else 'new span'}), free {torch.cuda.mem_get_info(device)[0] >> 20} MiB, "
            f"torch reserved {torch.cuda.memory_reserved(device) >> 20} MiB"
        )
    dspan.copy_(host[:dec])
    _point(layer, dspan, new, limit=dec)
    if dec < span:
        _pfonly_empty(layer, new, dec)
        # the mirror is built from this copy (the span no longer holds it all)
        STATE.setdefault("relayout_host", {})[i] = host.clone() if reused else host
    STATE["dev_spans"][i] = dspan
    STATE["layouts"][i] = new
    STATE["spans"][i] = span
    del host


def after_module(module) -> None:
    """The loader, after each module's weight processing: when that left a
    lent layer's parameters outside its span (a repack makes new tensors),
    take them back now, so the originals in the span and the repacked
    copies do not pile up over the whole load (Vision-Exp with 12 Marlin hot
    experts per layer ran out of memory that way)."""
    if not ENABLED or STATE["phase"] != "load" or "dev_full" not in STATE:
        return
    i = getattr(module, "_kt_lend_layer", None)
    if i is None:
        return
    full = STATE["dev_full"][i]
    lo, hi = full.data_ptr(), full.data_ptr() + full.numel()
    full = None
    if all(
        lo <= q.data_ptr() < hi
        for n, q in STATE["layers"][i].named_parameters()
        if _ready(q)
        and q.is_cuda
        and _nbytes(q) >= MIN_BYTES
        and not any(w in n for w in SKIP + PFONLY + RESIDENT)
    ):
        return
    _relayout(i, dict(owners=0, grown=0, moved=0, dropped=0, aliases=0))
    STATE["counts"]["early"] += 1


def _compact(host, bases) -> None:
    """The spans were made for the layers as built. A load that takes parameters out of them (another format's dense
    linears in place of the checkpoint's) leaves each span holding bytes no parameter reads. A torch_memory_saver
    region is a torch MemPool: a segment freed in it is not handed back while the pool lives, and a span made anew is
    cut from the old segment, so the dead bytes stay with the weights and every resume maps them again: 1.07 GiB a
    card on a GGUF-dense launch, and a one-GPU launch without host KV could not bring its weights back for it
    (chain 99). The spans are made at the size the layers read in a second region, and the load's region, now
    empty, is paused for good: its physical memory goes back, its addresses stay."""
    device = STATE["device"]
    decs = [d.numel() for d in STATE["dev_spans"]]
    dead = sum(f.numel() for f in STATE["dev_full"]) - sum(decs)
    if dead < DEAD_BYTES:
        return
    free0 = torch.cuda.mem_get_info(device)[0]
    for i, layer in enumerate(STATE["layers"]):
        _point(layer, host[bases[i] : bases[i] + decs[i]], STATE["layouts"][i], limit=decs[i])
        STATE["dev_spans"][i] = STATE["dev_full"][i] = None
    torch.cuda.synchronize(device)
    # the load's region stays out from here on, and the spans live in a region of their own
    _tms().pause(TAG_WEIGHTS)
    STATE["tag"] = TAG_COMPACT
    free1 = torch.cuda.mem_get_info(device)[0]
    for i, layer in enumerate(STATE["layers"]):
        with _tms().region(tag=TAG_COMPACT):
            dspan = torch.empty(decs[i], dtype=torch.uint8, device=device)
        dspan.copy_(host[bases[i] : bases[i] + decs[i]])
        _point(layer, dspan, STATE["layouts"][i], limit=decs[i])
        STATE["dev_spans"][i] = STATE["dev_full"][i] = dspan
    torch.cuda.synchronize(device)
    got = torch.cuda.mem_get_info(device)[0] - free0
    _log(
        f"the spans held {dead / 2**30:.2f} GiB no parameter reads: made anew on {device}, "
        f"{got / 2**30:.2f} GiB back ({(free1 - free0) / 2**30:.2f} GiB came off the card with all spans out)"
    )


def after_load() -> None:
    """After every module's weight processing, before the KV pool: take back
    what the loading rebound, move fused owners into the spans, mirror,
    release scratch."""
    if not ENABLED or "dev_spans" not in STATE or STATE["phase"] != "load":
        return
    counts = STATE["counts"]
    device = STATE["device"]
    if DEBUG:
        _log(
            f"after_load on {device} (current {torch.cuda.current_device()}): free "
            f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB, torch reserved {torch.cuda.memory_reserved(device) >> 20} MiB"
        )
    STATE["final"] = True
    for i in range(len(STATE["layers"])):
        _relayout(i, counts)
    bases, total = [], 0
    for span in STATE["spans"]:
        bases.append(total)
        total += span
    host = _pinned_empty(total)
    kept = STATE.pop("relayout_host", {})
    for i, (base, span, dspan) in enumerate(
        zip(bases, STATE["spans"], STATE["dev_spans"])
    ):
        host[base : base + span].copy_(kept[i] if i in kept else dspan)
    del kept
    if PFONLY:
        dec_total = sum(d.numel() for d in STATE["dev_spans"])
        _log(
            f"prefill-only weights ({','.join(PFONLY)}): {(total - dec_total) / 1e9:.3f} GB kept out of the "
            f"decode spans ({dec_total / 1e9:.3f} GB resident)"
        )
    STATE.update(
        host=host,
        bases=bases,
        nbytes=total,
        dec_nbytes=sum(d.numel() for d in STATE["dev_spans"]),
    )
    _compact(host, bases)
    if MIRROR in ("file", "gguf"):
        (_mirror_open_file if MIRROR == "file" else _mirror_open_gguf)(host)
        STATE["host"] = None
        del host
    maxspan = max(STATE["spans"])
    if STATE["slots"][0].numel() < maxspan:
        STATE["slots"] = None
        STATE["slots"] = [
            scratch_empty((maxspan,), torch.uint8, device) for _ in range(2)
        ]
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    _tms().pause(TAG_SCRATCH)
    STATE["phase"] = "decode"
    _log(
        f"weights {total / 1e9:.3f} GB mirrored ({counts['owners']} fused owners moved in, {counts['grown']} spans "
        f"outgrown, {counts['moved']} parameters rebound or made by the loading taken in, {counts['aliases']} aliases, "
        f"{counts['dropped']} gone, "
        f"{counts['early']} layers taken back during the load"
        + (
            f"; gone: {', '.join(sorted(counts['gone_names'])[:6])}"
            if counts.get("gone_names")
            else ""
        )
        + f"; {sum(len(t) for t in STATE.get('tails', {}).values())} parameters keep zero bytes after them"
        + f"); scratch {STATE['scratch_bytes'] / 1e9:.3f} GB released "
        f"until the first long prefill"
    )


# -- phase swap ------------------------------------------------------------------


def _threshold() -> int:
    """Rows from which a prefill does not need the resident MoE weights: the
    KT streamer's KT_GPU_STREAM_PREFILL, or in a tree without the streamer
    (GLM-5.3's) the full-GPU prefill's --kt-gpu-prefill-token-threshold."""
    if "threshold" not in STATE:
        try:
            from sglang.srt.layers.moe.kt_exl3_stream_prefill import (
                THRESHOLD as _exl3_t,
            )
        except ImportError:
            _exl3_t = 0
        if _exl3_t > 0:  # the EXL3 streamed prefill
            STATE["threshold"] = _exl3_t
            return _exl3_t
        try:
            from sglang.srt.layers.moe import kt_stream_prefill, kt_stream_threshold

            if kt_stream_prefill.STREAM_THRESHOLD > 0:
                STATE["threshold_live"] = kt_stream_threshold.get  # measured: read at every forward
            t = kt_stream_prefill.STREAM_THRESHOLD
        except ImportError:
            try:
                from sglang.srt.runtime_context import get_server_args

                t = int(
                    getattr(
                        get_server_args(), "kt_gpu_prefill_token_threshold", 0
                    )
                    or 0
                )
            except Exception:
                t = 0
        STATE["threshold"] = t
    live = STATE.get("threshold_live")
    return live() if live is not None else STATE["threshold"]


def _streamed(forward_batch) -> bool:
    """A forward that runs in the lend window: a streamed prefill, or an extend
    over a long sequence (KT_PREFILL_LEND_LONG_SEQ)."""
    t = _threshold()
    if t <= 0 or not forward_batch.forward_mode.is_extend():
        return False
    if forward_batch.input_ids.shape[0] >= t:
        return True
    return LONG_SEQ > 0 and not IDLE and _seq_len(forward_batch) >= LONG_SEQ


def _chunk() -> int:
    try:
        from sglang.srt.runtime_context import get_schedule

        return int(get_schedule().chunked_prefill_size or 0)
    except Exception:
        return 0


def _seq_len(forward_batch) -> int:
    """The longest sequence in a forward, prompt so far included (CPU copy only)."""
    lens = getattr(forward_batch, "seq_lens_cpu", None)
    try:
        return int(lens.max()) if lens is not None and len(lens) else 0
    except Exception:
        return 0


# -- per-forward records (kt_prefill_plan's cost model) ------------------------------
# Every forward of a prefill window: rows, sequence end, the window's free memory
# at its start and the KV pages lent to it, and the peaks above the window's
# start (allocated, and reserved: what has to fit in free + loan). Appended to
# <KT_PREFILL_LEND_HINT>-rank<r>.windows.jsonl
# fits reserved = fixed + a * rows + b * sequence over them.


def _rank() -> int:
    if "rank" not in STATE:
        try:
            from sglang.srt.runtime_context import get_parallel

            STATE["rank"] = get_parallel().tp_rank
        except Exception:
            STATE["rank"] = STATE["device"].index
    return STATE["rank"]


def say_host_nodes() -> None:
    """After the load: what each NUMA node holds that the kernel cannot take back (its total less what is free and
    less the page cache: anonymous, shared and pinned memory and the kernel's own, of every process on the node),
    beside what the launch plan counted for this server on the node (KT_PLAN_NODE_NEED) and what is left. Read from
    the nodes' meminfo: a rank maps its arenas more than once, and its numa_maps counts those pages each time."""
    try:
        import glob

        plan = {}
        for item in os.environ.get("KT_PLAN_NODE_NEED", "").split(","):
            if ":" in item:
                n, v = item.split(":")
                plan[int(n)] = int(v)
        said = []
        for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/meminfo"),
                           key=lambda q: int(q.split("/node")[-1].split("/")[0])):
            n = int(path.split("/node")[-1].split("/")[0])
            v = {}
            with open(path) as f:
                for line in f:
                    w = line.split()
                    v[w[2].rstrip(":")] = int(w[3]) << 10
            cache = v.get("FilePages", 0) - v.get("Shmem", 0)
            held = v["MemTotal"] - v["MemFree"] - cache
            said.append(f"node {n} holds {held / 2**30:.1f} of {v['MemTotal'] / 2**30:.1f} GiB"
                        + (f" (the plan counted {plan[n] / 2**30:.0f} for this server)" if n in plan else "")
                        + f", {v['MemFree'] / 2**30:.1f} free and {cache / 2**30:.1f} page cache")
        _log("host memory by node after the load: " + "; ".join(said))
    except Exception as e:  # a report: nothing depends on it
        _log(f"host memory by node: not read ({type(e).__name__}: {e})")


def return_loose_segments(model) -> None:
    """After the load: a parameter or buffer of the model that sits in an allocator segment more than half free
    goes to host memory, the segment goes back to the driver, and the tensor comes back to the card. The loading
    frees large blocks (a weight repacked, a span laid out again) and what is made next takes the best fit in one:
    a 1.27 MiB plane then holds 82 MiB. Read-only weights: a second holder of the old storage keeps valid data.
    The lend's own spans and the scratch are whole segments and are not touched."""
    device = STATE.get("device")
    if device is None or not ENABLED:
        return
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    idx = device.index or 0
    loose = [(g["address"], g["address"] + g["total_size"], g["total_size"], g["allocated_size"])
             for g in torch.cuda.memory_snapshot()
             if g["device"] == idx and 0 < g["allocated_size"] * 2 < g["total_size"]]
    if not loose:
        return
    spans = [(d.data_ptr(), d.data_ptr() + d.numel()) for d in STATE.get("dev_spans", ())]
    moved, seen, nbytes = [], set(), 0
    for mod in model.modules():
        for store in (mod._parameters, mod._buffers):
            for name, t in list(store.items()):
                if t is None or not t.is_cuda or t.device != device or t.numel() == 0 or id(t) in seen:
                    continue
                st = t.untyped_storage()
                a0 = st.data_ptr()
                if any(lo <= a0 < hi for lo, hi in spans) or not any(lo <= a0 < hi for lo, hi, _, _ in loose):
                    continue
                if t.data_ptr() != a0 or st.nbytes() != _nbytes(t):
                    continue  # a view into a larger storage: its other holders would keep the segment
                seen.add(id(t))
                host = t.detach().to("cpu")
                nbytes += _nbytes(t)
                if isinstance(t, torch.nn.Parameter):
                    t.data = torch.empty((0,), dtype=t.dtype, device=device)
                    moved.append((t, None, None, host))
                else:
                    store[name] = None
                    moved.append((None, store, name, host))
    t = st = None
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info(device)[0]
    for par, store, name, host in moved:
        if par is not None:
            par.data = host.to(device)
        else:
            store[name] = host.to(device)
    del moved
    torch.cuda.synchronize(device)
    left = sum(1 for g in torch.cuda.memory_snapshot()
               if g["device"] == idx and 0 < g["allocated_size"] * 2 < g["total_size"])
    _log(f"{len(loose)} allocator segments were more than half free ({sum(x[2] - x[3] for x in loose) >> 20} MiB "
         f"free in them): {len(seen)} tensors ({nbytes >> 20} MiB) put down again, {left} such segments left, "
         f"driver free {free0 >> 20} MiB with them out")


def _logprob_rows(forward_batch) -> int:
    """The rows of a forward whose input logprobs are computed: their logits are vocabulary-wide, a cost a plain
    prefill row does not have."""
    if not getattr(forward_batch, "return_logprob", False):
        return 0
    ext = getattr(forward_batch, "extend_seq_lens_cpu", None)
    start = getattr(forward_batch, "extend_logprob_start_lens_cpu", None)
    if not ext or start is None:
        return 0
    return int(sum(max(0, int(e) - int(b)) for e, b in zip(ext, start)))


def _fw_open(rows: int, seq: int, lp: int = 0) -> None:
    dev = STATE["device"]
    torch.cuda.reset_peak_memory_stats(dev)
    nodes = False
    try:
        from sglang.srt.layers.moe import kt_prefill_plan

        # the nodes' room is sampled while the forward runs: its host peak, not what is left at its end
        nodes = kt_prefill_plan.NODE_WATCH.open()
    except Exception:
        pass
    # where this forward starts
    STATE["fw"] = {"rows": int(rows), "seq": int(seq), "lp": int(lp), "r0": torch.cuda.memory_reserved(dev),
                   "a0": torch.cuda.memory_allocated(dev), "nodes": nodes}


def _fw_close() -> None:
    fw = STATE.pop("fw", None)
    if fw is None:
        return
    dev = STATE["device"]
    resv = torch.cuda.max_memory_reserved(dev)
    alloc = torch.cuda.max_memory_allocated(dev)
    STATE["win_resv_peak"] = max(STATE.get("win_resv_peak", 0), resv)
    STATE["win_alloc_peak"] = max(STATE.get("win_alloc_peak", 0), alloc)
    try:
        # the plan's cost from this forward
        from sglang.srt.layers.moe import kt_prefill_plan

        # what the driver gave torch counts too (a split cache holds bytes a large
        # tensor cannot use)
        # what this forward reserved itself, on top of what it carried in
        a0 = fw.get("a0", STATE.get("pf_abase", 0))
        grown = max(alloc - STATE.get("pf_abase", 0),
                    resv - fw.get("r0", resv) + a0 - STATE.get("pf_abase", 0))
        # with the allocated bytes and the window (the fit chooses its terms on them)
        STATE["fw_grown"] = int(grown + STATE.get("kept_at_start", 0))
        kt_prefill_plan.observe_window(fw["rows"], fw["seq"], STATE["fw_grown"],
                                       int(alloc - STATE.get("pf_abase", 0) + STATE.get("kept_at_start", 0)),
                                       int(STATE.get("to_prefill", 0)), fw.get("lp", 0),
                                       kept=int(STATE.get("kept_at_start", 0)))
        if fw.get("nodes"):
            kt_prefill_plan.observe_node_window(fw["rows"], kt_prefill_plan.NODE_WATCH.close())
        from sglang.srt.layers.moe import kt_ledger

        # on the base the plan prices a chunk on: without what earlier windows left in the scratch
        kt_ledger.check_chunk(dev, max(0, STATE["fw_grown"] - int(STATE.get("kept_at_start", 0))))
    except Exception as e:
        _say_once("lend: a window's reserved bytes were not observed, the plan keeps its last fit", e)
    _write_plan()
    if not HINT:
        return
    loan = 0
    try:
        from sglang.srt.layers.moe import kt_kv_prefill_lend

        loan = int(kt_kv_prefill_lend.STATE.get("bytes", 0) or 0)
    except Exception:
        pass
    kept = STATE.get("kept_at_start", 0)
    rec = dict(
        fw,
        free=int(STATE["pf_free"] + kept),
        loan=loan,
        resv=int(resv - STATE["pf_base"]),
        alloc=int(alloc - STATE.get("pf_abase", 0) + kept),
        grown=int(STATE.get("fw_grown", 0)),  # the cost the plan fitted
        chunk=_chunk(),
        window=STATE.get("to_prefill", 0),
    )
    try:
        import json

        with open(f"{HINT}-rank{_rank()}.windows.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def _write_plan() -> None:
    """The plan's forwards into the hint file as each forward closes. _write_hint runs when a decode follows a
    prefill: prompts sent one after another with one token asked of each left the file as the warmup wrote it, so the
    next launch carried none of their forwards, and carried again the ones this launch had dropped (11-19)."""
    if not HINT:
        return
    try:
        import json

        from sglang.srt.layers.moe import kt_prefill_plan

        plan = kt_prefill_plan.record()
        if plan is None:
            return
        key = plan.get("rev")
        if STATE.get("plan_written") == key:
            return
        path = f"{HINT}-rank{_rank()}.json"
        with open(path) as f:  # the file is _write_hint's: no file yet, nothing to add to
            rec = json.load(f)
        rec["plan"] = plan
        with open(path + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(path + ".tmp", path)
        STATE["plan_written"] = key
    except Exception:
        pass


def _write_hint(rank: int) -> None:
    import json

    rows = STATE.get("pf_rows", 0)
    chunk = launch_chunk = _chunk()
    # under the prefill plan the launch chunk is its cap; the lend's own chunk is
    # the one this hint is about (with the cap here, a 12,288-row window kept the
    # cap on record and GLM's next launch took 32,768 as its own chunk, 10-16)
    planned = os.environ.get("KT_PREFILL_PLAN", "0") == "1"
    if planned:
        chunk = int(os.environ.get("KT_PREFILL_PLAN_SAFE", "0") or 0) or chunk
    if not HINT or rows < 2048 or chunk <= 0:
        return
    growth = STATE["pf_peak"] - STATE["pf_base"]
    # the chunk-sized scratch is sized for the launch chunk (the plan's cap): spread
    # over the lend's own chunk it made a row 1.9x as costly on Flash-Next (558
    # against 295 KB at 18,432 rows, 10-17), and the next launch's plan began with
    # a first-window room below zero
    per_tok = growth / rows + STATE["scratch_chunk_bytes"] / launch_chunk
    room = STATE["pf_free"] - growth - MARGIN
    hint = chunk + int(room / per_tok) if per_tok > 0 else chunk
    # the cost per token grows with the rows (Flash-Next 371 -> 417 KB from
    # 14336 to 16384 rows), so a far extrapolation is too hopeful: at most
    # twice the running chunk per launch, the next launch measures again
    hint = min(hint, 2 * chunk)
    # a window that never filled a chunk says nothing about a larger one (a
    # 6K-token window on Vision-Exp hinted 22528 from chunk 16384; the full
    # 16384 rows then left no room): it may only lower the chunk
    keep_min = True
    if planned and rows > chunk:
        # a window wider than the lend's own chunk ran on the plan's reading of
        # free memory and the KV pages lent to it, which the room here leaves
        # out: it says nothing about the lend's chunk (10-17 Flash-Next: one
        # 35,000-row window peaked 9.22 GB with 6.87 GB free and took the chunk
        # from 6,144 to 2,048)
        hint = min(chunk, STATE.get("hint_min", chunk))
        keep_min = False
    elif rows < 4096:
        # too few rows to say anything about the chunk; still a point below
        hint = min(chunk, STATE.get("hint_min", chunk))
        keep_min = False
    elif rows < chunk and hint >= chunk:
        # nothing learned about a larger chunk: keep the running one on record
        # (a launcher needs a value: MiMo's SWA pool held every window of the
        # calibration at 12.4K rows of 16384, and without a file it fell back
        # to 2048), but out of hint_min, which would pin it there for good
        # (10-06: Qwen3.5 TP=1 stayed at 23552 behind one 5.5K-token window)
        hint = min(chunk, STATE.get("hint_min", chunk))
        keep_min = False
    # 1024 steps: whole pages for every model here (pages of 1 to 256), and 2048
    # steps threw away up to 2047 rows (V4.1: 7,462 measured, 6,144 hinted)
    hint = max(2048, min(32768, hint // 1024 * 1024))
    # the free memory at a window's start wobbles: keep the smallest
    hint = min(hint, STATE.get("hint_min", hint))
    if keep_min:
        STATE["hint_min"] = hint
    # allocated bytes a row, which unlike the reserved peak does not grow with
    # the free memory (kt_prefill_plan's per-row cost; the largest of the launch)
    alloc_row = int(
        (
            (
                STATE.get("win_alloc_peak")
                or torch.cuda.max_memory_allocated(STATE["device"])
            )
            - STATE.get("pf_abase", 0)
        )
        / rows
    )
    STATE["alloc_row_max"] = max(STATE.get("alloc_row_max", 0), alloc_row)
    rec = {
        "chunk": hint,
        "current_chunk": chunk,
        "rows_seen": rows,
        "alloc_per_row": STATE["alloc_row_max"],
        # free at a window's start minus free in decode before it: the plan's step
        # from the live decode free memory, known to the next launch's first request.
        # Without the scratch earlier windows kept: that scratch lives in this
        # process only, and a new launch's first window starts without it
        "pf_delta_mb": STATE.get("pf_delta_seen", STATE.get("pf_delta", 0)) >> 20,
        "free_at_prefill_mb": STATE["pf_free"] >> 20,
        "peak_growth_mb": growth >> 20,
        "margin_mb": MARGIN >> 20,
        "bytes_per_token": round(per_tok),
        "scratch_chunk_mb": STATE["scratch_chunk_bytes"] >> 20,
        # the longest sequence of the window, and the full KV pool the server
        # got (kt_lend_swa_ratio sizes an SWA pool from it, not from the cap)
        "seq_seen": STATE.get("pf_seq", 0),
        "full_tokens": STATE.get("full_tokens", 0),
    }
    # the window as a point of the cost per row against the sequence length,
    # merged with the points earlier launches of this setup left (one per
    # power-of-two sequence bucket, the costlier kept): kt_lend_table builds
    # the prefix -> chunk table of KT_PREFILL_LEND_DYNAMIC from them
    path = f"{HINT}-rank{rank}.json"
    points = STATE.get("points")
    if points is None:
        try:
            with open(path) as f:
                points = {int(k): v for k, v in json.load(f).get("points", {}).items()}
        except Exception:
            points = {}
    seq = STATE.get("pf_seq", 0)
    # a window of 2048 rows or more says what a row costs at this length (with
    # the dynamic chunk a long prompt's windows are narrower than the launch
    # chunk, and they are exactly the points the table lacks)
    if seq > 0 and rows >= 2048:
        bucket = seq.bit_length()
        old = points.get(bucket)
        if old is None or per_tok > old["per_row"]:
            try:
                from sglang.srt.layers.moe import kt_kv_prefill_lend

                spare = int(kt_kv_prefill_lend.STATE.get("loan_room", 0))
            except Exception:
                spare = 0
            points[bucket] = {
                "seq": seq,
                "per_row": round(per_tok),
                "free": STATE["pf_free"],
                # the KV loan the window could borrow (free is measured before it goes out): serve.py measured_ceiling
                "loan_room": spare,
                "rows": rows,
            }
    STATE["points"] = points
    rec["points"] = points
    # the plan's forwards for the next launch's first window (kt_prefill_plan._carry_in); an earlier launch's stay
    # until this one has its own
    try:
        from sglang.srt.layers.moe import kt_prefill_plan

        plan = kt_prefill_plan.record()
        if plan is None:
            with open(path) as f:
                plan = json.load(f).get("plan")
        if plan:
            rec["plan"] = plan
    except Exception:
        pass
    with open(path, "w") as f:
        json.dump(rec, f)
    if STATE.get("hint_logged") != hint:
        STATE["hint_logged"] = hint
        _log(
            f"chunk hint {hint} (now {chunk}): {rows} rows peaked {growth / 1e9:.2f} GB above the "
            f"prefill baseline with {STATE['pf_free'] / 1e9:.2f} GB free, {per_tok / 1e3:.0f} KB a token "
            f"with the chunk-sized scratch, margin {MARGIN / 1e9:.2f} GB"
        )


def table_chunk(prefix: int, table: Optional[dict] = None) -> Optional[int]:
    """The chunk for a request whose prompt has reached prefix tokens, from
    KT_PREFILL_LEND_TABLE (built at launch from the
    points of every rank, so all ranks answer the same): the largest c with
    c * cost(prefix + c) <= free - margin, cost per row interpolated between
    the measured sequence lengths and, past the last one, taken to grow with
    the sequence. None when there is no table."""
    if table is None:
        table = STATE.get("table")
        if table is None:
            import json

            raw = os.environ.get("KT_PREFILL_LEND_TABLE", "")
            try:
                table = json.loads(raw) if raw else {}
            except Exception:
                table = {}
            STATE["table"] = table
    pts = sorted((p["seq"], p["per_row"]) for p in table.get("points", []))
    if not pts:
        return None
    room = table["free"] - table.get("margin", MARGIN)
    top, step = int(table["max"]), int(table.get("step", 1024))

    def cost(s):
        if s <= pts[0][0]:
            return pts[0][1]
        for (s0, c0), (s1, c1) in zip(pts, pts[1:]):
            if s <= s1:
                return c0 + (c1 - c0) * (s - s0) / max(1, s1 - s0)
        # past the longest measured sequence: the cost per row is assumed to
        # grow with the sequence (V4.1 doubled from 510K to 989K while it was
        # flat from 38K to 510K), or along the last slope if that is steeper;
        # a longer prompt adds its own point and loosens this
        s1, c1 = pts[-1]
        grown = c1 * s / s1
        if len(pts) == 1:
            return grown
        s0, c0 = pts[-2]
        return max(grown, c1 + max(0.0, (c1 - c0) / max(1, s1 - s0)) * (s - s1))

    c = top
    while c > 2048 and c * cost(prefix + c) > room:
        c -= step
    return max(2048, c)  # no narrower than the chunk without the lend


def before_forward(forward_batch) -> None:
    """Model runner, before every forward, outside any graph."""
    # the host KV pool's rows move to the card once a forward's buffers are cached
    from sglang.srt.layers.moe import kt_kv_vmm

    if kt_kv_vmm.FLIGHT["pool"] is None and kt_kv_vmm.HOST is not None:
        # the requests in flight are read from the runner's request table (kt_kv_vmm.flight_note)
        import inspect

        runner = inspect.currentframe().f_back.f_locals.get("self")
        kt_kv_vmm.FLIGHT["pool"] = getattr(runner, "req_to_token_pool", None)
    kt_kv_vmm.flight_note(forward_batch)
    if kt_kv_vmm.HOST is None and not kt_kv_vmm.VOCAB:
        import inspect

        cfg = getattr(inspect.currentframe().f_back.f_locals.get("self"), "model_config", None)
        kt_kv_vmm.VOCAB = int(getattr(cfg, "vocab_size", 0) or 0) or -1
    if not ENABLED or STATE["phase"] == "load":
        kt_kv_vmm.maybe_place(forward_batch)
        return
    streamed = _streamed(forward_batch)
    rows = forward_batch.input_ids.shape[0]
    mode = getattr(forward_batch, "forward_mode", None)
    if streamed and DEBUG and STATE["phase"] == "prefill":
        _d = STATE["device"]
        _ledger("W", f"forward of {rows} rows (free {torch.cuda.mem_get_info(_d)[0] >> 20} MiB, torch allocated "
                     f"{torch.cuda.memory_allocated(_d) >> 20}, reserved {torch.cuda.memory_reserved(_d) >> 20})", _d)
    if streamed and STATE["phase"] == "prefill":
        # a window's forward starts from the driver's free memory, not from what the forward before it left cached in
        # torch. A chunk's tensors are not the sizes of the chunk before it (more rows, or the same rows further
        # along the sequence), so most of that cache cannot serve it and it asks the driver for more while the cache
        # is held: between two 21,888-row chunks torch held 13.9 GiB of a 15.6 GiB card, 0.7 GiB was free and the
        # next chunk needed 0.3 GiB more than the last (Flash-Next NVFP4, the launch's 65,536-token prompt, 11-22).
        # torch gives its cache back when an allocation of its own fails and tries again; an allocation in a saver
        # region (the scratch) ends the process there instead (tms_torch_malloc exits on out-of-memory)
        torch.cuda.empty_cache()
    if not streamed and STATE["phase"] == "decode" and mode is not None and mode.is_extend():
        # a forward that does not stream runs in decode's memory: the pool's rows yield its margin now (its input
        # logprobs) and come back at the next decode (host_in_flight). Keeping the margin free from every window's
        # end held the rows off the card through decode: long-context decode 13.4 -> 7.3 tok/s (a 1M pool,
        # 11-08); keeping none left 0.04-0.24 GiB and the next 256-token scoring forward ran out
        # (its own KV rows first, before maybe_place looks where they are)
        kt_kv_vmm.extend_room(STATE["device"], rows, bool(getattr(forward_batch, "return_logprob", False)),
                              forward_batch)
    kt_kv_vmm.maybe_place(forward_batch)
    # SWA pages handed back since the last forward are mapped before it runs; a
    # window that opens maps them after the weights have left (KT_PREFILL_SWA_LEND)
    m = _kv_mod()
    if (
        m is not None
        and not (streamed and STATE["phase"] == "decode")
        and any(getattr(m, "SWA", {}).get("pending") or ())
    ):
        m.swa_flush("forward")
    if streamed and STATE["phase"] == "prefill":
        _fw_close()
        STATE["pf_rows"] = max(STATE.get("pf_rows", 0), rows)
        seq = _seq_len(forward_batch)
        STATE["pf_seq"] = max(STATE.get("pf_seq", 0), seq)
        if EMPTY_EACH_CHUNK or (LONG_SEQ > 0 and seq >= LONG_SEQ):
            # Past a long prefix every chunk's prefix-sized buffers (page tables,
            # the indexer's gathered K) are a little larger than the last one's,
            # so the freed ones do not fit them and torch's cache fills with
            # pieces: at a 999K-token prefix 5,624 MiB reserved for 2,927 MiB
            # allocated (10-07). Hand the unused segments back before each chunk.
            torch.cuda.empty_cache()
        _hot_topup(forward_batch, STATE["device"])
        _fw_open(rows, seq, _logprob_rows(forward_batch))
    elif streamed and STATE["phase"] == "decode":
        t = time.perf_counter()
        dev = STATE["device"]
        # the hot experts in the KV pool's free pages (KT_KV_HOT_LEND) give them
        # back before anything is measured
        # (the slots the window's planned chunk does not need stay through it: _hot_stays)
        STATE["hot_stays"] = _hot_stays(m, forward_batch)
        if not STATE["hot_stays"] and m is not None and hasattr(m, "hot_release"):
            m.hot_release("window start")
        # the hot lend's pages handed to this window unmapped (KT_KV_HOT_HANDOFF) until _kv_loan decides: every
        # measurement of this start leaves them out, as it did when they were mapped back here
        held = int(m.held_bytes()) if m is not None and hasattr(m, "held_bytes") else 0
        # free memory in decode, the KV pool and the graphs made: what is gone
        # from it when the weights come back was left behind by this prefill
        if os.environ.get("KT_GGUF_V41_DENSE"):
            torch.cuda.empty_cache()  # the step without the decode's cached blocks
        STATE["dec_free"] = torch.cuda.mem_get_info(dev)[0] - held
        STATE.setdefault("dec_free0", STATE["dec_free"])
        if DEBUG and not STATE.get("history"):
            torch.cuda.memory._record_memory_history(max_entries=500000)
            STATE["history"] = True
        # KT_HOT_DYNAMIC=1: no swap copy may land on a slot while it is lent (a tree
        # without the dynamic hot cache has no module to tell)
        try:
            from sglang.srt.layers.moe import kt_hot_cache
        except ImportError:
            kt_hot_cache = None
        if kt_hot_cache is not None:
            kt_hot_cache.window_start()
        # Overlap scheduling may leave decode readers on these spans.
        # TMS pause unmaps them without waiting for outstanding GPU work.
        torch.cuda.synchronize(dev)
        _ledger("D", "window start", dev)
        # the ledger's prediction of this start, and what the pause frees
        from sglang.srt.layers.moe import kt_ledger

        kt_ledger.predict_start(dev, held, hot_stays=STATE["hot_stays"])
        free_p = torch.cuda.mem_get_info(dev)[0] - held
        _tms().pause(STATE.get("tag", TAG_WEIGHTS))
        free_a = torch.cuda.mem_get_info(dev)[0] - held
        STATE["pause_freed"] = free_a - free_p
        if STATE["hot_stays"]:
            # the scratch maps next, and the slots that stand hold the memory the release used to free for it:
            # the slots it lacks go first (chain249: a 131K window opened over 8.71 GiB of slots and the resume
            # ran out of memory); the count the largest over the ranks
            h = _hot()
            # what the scratch maps is what the ledger predicts for this start (torch's segments, with what the
            # earlier windows kept in it), never less than its tensors
            index = dev.index if dev.index is not None else torch.cuda.current_device()
            maps = max(int(STATE["scratch_bytes"]), int(kt_ledger.SCRATCH.get(index, 0))
                       + int(STATE.get("scratch_kept", 0) or 0), int(STATE.get("scratch_at_start", 0) or 0))
            lack = maps + (64 << 20) - free_a
            if DEBUG or lack > 0:
                _log(f"{dev}: the scratch maps {maps >> 20} MiB over standing hot slots, {free_a >> 20} MiB free")
            n = h._over_ranks([h.slots_for(lack) if lack > 0 else 0], torch.distributed.ReduceOp.MAX)[0]
            if n > 0:
                h.shrink(0, "a window's scratch", slots=n, keep=True)
                free_a = torch.cuda.mem_get_info(dev)[0] - held
        _tms().resume(TAG_SCRATCH)
        # what the scratch maps at a window's start (end_window compares)
        STATE["scratch_at_start"] = max(0, free_a - (torch.cuda.mem_get_info(dev)[0] - held))
        torch.cuda.synchronize(dev)
        # what decode freed (the last prefill's attention metadata, released at
        # the first graph replay) sits in torch's cache, which mem_get_info
        # counts as used: hand it back so the free memory measured is real
        torch.cuda.empty_cache()
        STATE["pf_free"] = torch.cuda.mem_get_info(dev)[0] - held
        _ledger("W", "window start", dev)
        kt_ledger.check_start(dev, STATE["pf_free"], {  # the prediction checked
            "weights out": STATE["pause_freed"],
            "scratch in": -STATE["scratch_at_start"],
            "torch cache": STATE["pf_free"] - free_a + STATE["scratch_at_start"],
        })
        STATE["pf_base"] = torch.cuda.memory_reserved(dev)
        if DEBUG:
            # what the device holds outside torch (graphs, modules, NCCL) is
            # total - free - reserved; a rise across windows is not torch's
            total = torch.cuda.mem_get_info(dev)[1]
            _log(
                f"prefill window {STATE['to_prefill'] + 1} start on {dev}: free {STATE['pf_free'] >> 20} MiB, "
                f"torch reserved {STATE['pf_base'] >> 20} MiB, allocated "
                f"{torch.cuda.memory_allocated(dev) >> 20} MiB, outside torch "
                f"{(total - STATE['pf_free'] - STATE['pf_base']) >> 20} MiB"
            )
        torch.cuda.reset_peak_memory_stats(dev)
        STATE["pf_outside"] = (
            torch.cuda.mem_get_info(dev)[1] - STATE["pf_free"] - STATE["pf_base"]
        )
        STATE["pf_abase"] = torch.cuda.memory_allocated(dev)
        if "full_tokens" not in STATE:
            # the full KV pool the server got, from the ModelRunner that calls
            # this (no tree here puts the pool on the batch, and the attention
            # backends differ): max_total_num_tokens after memory profiling
            try:
                import inspect

                runner = inspect.currentframe().f_back.f_locals.get("self")
                STATE["full_tokens"] = int(
                    getattr(runner, "max_total_num_tokens", 0) or 0
                )
            except Exception:
                STATE["full_tokens"] = 0
        if SNAPSHOT and not STATE.get("snap_done") and rows >= SNAPSHOT_ROWS:
            torch.cuda.memory._record_memory_history(
                enabled="all", context="all", stacks="python", max_entries=4_000_000
            )
            STATE["snap_on"] = True
        STATE.update(
            phase="prefill",
            pf_issued=set(),
            pf_rows=rows,
            pf_seq=_seq_len(forward_batch),
            rows_in_window=0,  # host KV rows prompts planned inside this window moved (kt_prefill_plan)
        )
        _arm_reads()
        # free at a window's start minus free in decode just before it (weights out,
        # scratch in): kt_prefill_plan adds it to the live decode free memory
        STATE["pf_delta"] = STATE["pf_free"] - STATE["dec_free"]
        # what earlier windows left in the scratch (end_window), mapped again at this
        # start: the records and the hint count it as free and the forwards' cost
        # includes it, as in a launch's first window, which has to make it
        STATE["kept_at_start"] = STATE.get("scratch_kept", 0)
        STATE["pf_delta_seen"] = STATE["pf_delta"] + STATE["kept_at_start"]
        STATE["win_resv_peak"] = STATE["win_alloc_peak"] = 0
        _hot_topup(forward_batch, dev)
        _fw_open(rows, STATE["pf_seq"], _logprob_rows(forward_batch))
        STATE["to_prefill"] += 1
        _kv_loan(forward_batch)
        if m is not None and hasattr(m, "swa_flush"):
            m.swa_flush("window start")
        if STATE["to_prefill"] in (1, 10, 100, 1000):
            _log(
                f"to prefill in {(time.perf_counter() - t) * 1e3:.1f} ms ({STATE['to_prefill']} so far)"
            )
    elif not streamed and STATE["phase"] == "prefill":
        end_window()
    elif STATE["phase"] == "decode":
        m = _kv_mod()
        if m is not None and getattr(m, "SWA_ENABLED", False):
            m.swa_tick()
        if m is not None and getattr(m, "HOT", False):
            # the KV pool's free pages to more hot experts (kt_kv_hot_lend)
            import inspect

            from sglang.srt.layers.moe import kt_kv_hot_lend

            kt_kv_hot_lend.tick(inspect.currentframe().f_back.f_locals.get("self"))


def _kv_mod():
    """kt_kv_prefill_lend when kv-vmm is installed in this tree, else None."""
    if "kv_mod" not in STATE:
        try:
            from sglang.srt.layers.moe import kt_kv_prefill_lend
        except ImportError:
            kt_kv_prefill_lend = None
        STATE["kv_mod"] = kt_kv_prefill_lend
    return STATE["kv_mod"]


# KT_KV_HOT_STAYS=0: every hot slot leaves at a window's start, as before 11-10
HOT_STAYS = os.environ.get("KT_KV_HOT_STAYS", "1") == "1"


def _hot():
    try:
        from sglang.srt.layers.moe import kt_kv_hot_lend

        return kt_kv_hot_lend
    except ImportError:
        return None


def _hot_stays(m, fb) -> bool:
    """A window opens over a hot lend (KT_KV_HOT_LEND): the lend stands through it when the plan says what the
    window's chunk costs (kt_prefill_plan.window_want) and the pages its prompts take are in the free list
    (keep_for). The slots the chunk needs go once the window's free memory is measured (_hot_topup), the others
    keep their experts and decode finds them where they were. False: every slot goes (hot_release), as the loan
    is taken whole. Every rank decides the same: the plan's values are shared, and the pages' answer is reduced."""
    h = _hot()
    if (not HOT_STAYS or h is None or m is None or not getattr(m, "PARTIAL", False) or not hasattr(m, "keep_for")
            or m.STATE.get("lent") is None or m.STATE.get("owner") != "hot"):
        return False
    from sglang.srt.layers.moe import kt_prefill_plan

    if kt_prefill_plan.window_want(fb) is None:
        return False
    h.settle()
    for fn in m.WINDOW_START:
        fn("window start")
    ok = 1 if m.keep_for(fb) else 0
    if not h._over_ranks([ok])[0]:
        return False
    h.STATE["stood"] = True
    h.STATE.pop("stood_t", None)  # the wait for the slots to come back starts at this window's end
    return True


def hot_standing() -> int:
    """The memory of the hot slots standing in this window: a chunk that needs it gets it (_hot_topup)."""
    h = _hot()
    return int(h.standing_bytes()) if h is not None and STATE.get("hot_stays") else 0


def _hot_topup(fb, dev) -> None:
    """Before each chunk of a window the hot lend stands through: the slots go that the chunk's planned cost lacks
    in the window's free memory (every slot when the plan cannot say), the count the largest over the ranks."""
    if not STATE.get("hot_stays"):
        return
    h, m = _hot(), _kv_mod()
    from sglang.srt.layers.moe import kt_ledger, kt_prefill_plan

    want = kt_prefill_plan.window_want(fb)
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    if want is None:
        n = sum(L.k for L in h.LAYERS)
    else:
        have = int(kt_ledger.window_free(index))
        n = h.slots_for(want - have)
    n = h._over_ranks([n], torch.distributed.ReduceOp.MAX)[0]
    if n > 0:
        freed = h.shrink(0, "a window's chunk", slots=n, keep=True)
        STATE["pf_free"] += freed  # the records' free memory is what the window could use
    if m is not None:
        # what the window could still take from the slots (the hint's loan_room: tools/serve.py measured_ceiling)
        m.STATE["loan_room"] = int(h.standing_bytes())


def _kv_loan(forward_batch) -> None:
    """A window just opened: the KV pool's free pages lend their memory too, when
    kv-vmm is installed (kt_kv_prefill_lend; it decides whether the window needs them)."""
    try:
        from sglang.srt.layers.moe import kt_kv_prefill_lend
    except ImportError:
        return
    if not kt_kv_prefill_lend.ENABLED:
        return
    import inspect

    # the ModelRunner that calls before_forward (as for full_tokens above)
    frame = inspect.currentframe().f_back.f_back
    runner = frame.f_locals.get("self") if frame is not None else None
    kt_kv_prefill_lend.lend(runner, forward_batch, hot_stays=bool(STATE.get("hot_stays")))


def _spans_back(dev) -> None:
    """The lent spans' contents back on the card after their region was resumed: from the mirror, or the host copy."""
    if STATE.get("mirror") is not None:
        m = STATE["mirror"]
        for f in m["reads"].values():  # a read-ahead still landing in a bounce
            f.result()
        m["reads"].clear()
        cur = torch.cuda.current_stream(dev)
        evs = [None, None]
        for i, dspan in enumerate(STATE["dev_spans"]):
            k = i % 2
            if evs[k] is not None:
                evs[k].synchronize()
            _mirror_read_layer(i, k)
            dspan.copy_(_mirror_view(i, k, dspan.numel()), non_blocking=True)
            evs[k] = torch.cuda.Event()
            evs[k].record(cur)
        for ev in evs:
            if ev is not None:
                ev.synchronize()
        STATE["pf_bounce_used"] = [False, False]
    else:
        for base, span, dspan in zip(
            STATE["bases"], STATE["spans"], STATE["dev_spans"]
        ):
            dspan.copy_(STATE["host"][base : base + dspan.numel()], non_blocking=True)


def park_out(dev) -> bool:
    """For a server that leaves the cards (kt_park): the lend's spans go as at a window's start, and nothing else of
    a window happens. False when there is nothing lent or a window is open."""
    if not STATE.get("dev_spans") or STATE.get("phase", "decode") != "decode":
        return False
    torch.cuda.synchronize(dev)
    _tms().pause(STATE.get("tag", TAG_WEIGHTS))
    return True


def park_back(dev) -> None:
    """The spans park_out sent away, mapped and filled again."""
    _tms().resume(STATE.get("tag", TAG_WEIGHTS))
    _spans_back(dev)
    torch.cuda.synchronize(dev)


def end_window() -> None:
    """Close a prefill window: record it, bring the weights back. The model
    runner does this before the first forward after a prefill; the probe
    (kt_lend_probe.py) calls it after each of its forwards."""
    if not ENABLED or STATE["phase"] != "prefill":
        return
    if True:
        t = time.perf_counter()
        dev = STATE["device"]
        _disarm_reads()
        _fw_close()
        STATE["pf_peak"] = STATE.get("win_resv_peak") or torch.cuda.max_memory_reserved(
            dev
        )
        if STATE.get("snap_on"):
            path = f"{SNAPSHOT}-{dev.index}.pickle"
            torch.cuda.memory._dump_snapshot(path)
            torch.cuda.memory._record_memory_history(enabled=None)
            STATE.update(snap_on=False, snap_done=True)
            _log(
                f"allocation history of window {STATE['to_prefill']} ({STATE.get('pf_rows', 0)} rows) in {path}"
            )
        if DEBUG:
            # one line a window for fitting the growth to rows and sequence
            # length; "outside torch" is how much more the device held outside
            # torch's allocator at the end than at the start (NCCL, cuBLAS,
            # graphs; a transient that is gone by the end does not show)
            free_now, total = torch.cuda.mem_get_info(dev)
            outside = total - free_now - torch.cuda.memory_reserved(dev)
            _log(
                f"prefill window {STATE['to_prefill']} on {dev}: rows {STATE.get('pf_rows', 0)}, "
                f"seq {STATE.get('pf_seq', 0)}, peak growth "
                f"{(STATE['pf_peak'] - STATE['pf_base']) >> 20} MiB of {STATE['pf_free'] >> 20} MiB free "
                f"(allocated {(torch.cuda.max_memory_allocated(dev) - STATE.get('pf_abase', 0)) >> 20} MiB), "
                f"outside torch {(outside - STATE['pf_outside']) >> 20:+d} MiB, full pool "
                f"{STATE.get('full_tokens', 0)}"
            )
        try:
            from sglang.srt.runtime_context import get_parallel

            rank = get_parallel().tp_rank
        except Exception:
            rank = dev.index
        # Prefill compute/copy streams may still read scratch mappings.
        # Finish those reads before rebinding weights and unmapping scratch.
        torch.cuda.synchronize(dev)
        _ledger("W", "window end", dev)
        for fn in WINDOW_END:  # what a window's forwards cached on the card goes before torch returns its segments
            fn()
        _leave()
        torch.cuda.empty_cache()
        free_c = torch.cuda.mem_get_info(dev)[0]
        _tms().pause(TAG_SCRATCH)
        grew = max(0, torch.cuda.mem_get_info(dev)[0] - free_c) - STATE.get(
            "scratch_at_start", 0
        )
        if grew > (16 << 20) and STATE.get("pf_delta") is not None:
            # the scratch keeps what this window first made in it (GLM-5.3's 2.11 GiB
            # prefill slot, a lent CUTLASS workspace): the next window starts with that
            # much less free, and it is no per-row cost of later windows. The step
            # measured at this window's start did not know it (a planned first 35K ran
            # out of memory on it, 10-16), and the hint must not count it as growth.
            # The next windows reuse it (the stream's buffers and graph pool), so the
            # plan adds scratch_kept back to their free memory, and their records
            # add it to free and cost, as in a first window that had to make it
            # (counted on both sides, a second 35K got 6 chunks of 6,144 against
            # the first's 5 of 7,168, 10-21)
            STATE["pf_delta"] -= grew
            STATE["scratch_kept"] = STATE.get("scratch_kept", 0) + grew
            STATE["pf_free"] -= grew
            STATE["pf_peak"] -= grew
            if STATE.get("win_alloc_peak"):
                STATE["win_alloc_peak"] -= grew
            _log(
                f"the scratch kept {grew >> 20} MiB made in window {STATE['to_prefill']}: the decode -> "
                f"window step is {STATE['pf_delta'] >> 20} MiB from now on"
            )
        _write_hint(rank)
        # the free KV pages lent to this window first (kv-vmm); the sliding-window
        # pool's free pages leave again (KT_PREFILL_SWA_LEND)
        kt_kv_prefill_lend = _kv_mod()
        if kt_kv_prefill_lend is not None:
            kt_kv_prefill_lend.restore()
            if getattr(kt_kv_prefill_lend, "SWA_ENABLED", False):
                kt_kv_prefill_lend.swa_lend("end of window")
        _check_room(dev)
        _tms().resume(STATE.get("tag", TAG_WEIGHTS))
        _spans_back(dev)
        # KT_HOT_DYNAMIC=1: the slots a mirror restored to their load-time experts get their residents back
        try:
            from sglang.srt.layers.moe import kt_hot_cache
        except ImportError:
            kt_hot_cache = None
        if kt_hot_cache is not None:
            kt_hot_cache.after_restore()
        STATE["phase"] = "decode"
        STATE["to_decode"] += 1
        _ledger("D", "window end", dev)
        if STATE["to_decode"] in (1, 10, 100, 1000):
            _log(
                f"to decode in {(time.perf_counter() - t) * 1e3:.1f} ms, copy queued "
                f"({STATE['to_decode']} so far)"
            )


def _ledger(state: str, why: str, dev) -> None:
    """the ledger's account at a change of state (read only)."""
    from sglang.srt.layers.moe import kt_ledger

    kt_ledger.snapshot(dev, state, why)


def _check_room(dev) -> None:
    """Before the weights come back: what the prefill left outside the lend
    scratch is room they no longer have. Say how much, and stop with a reason
    instead of torch_memory_saver failing to map them (a process abort)."""
    from sglang.srt.layers.moe import kt_kv_vmm

    # the window's KV loan handed to the next hot lend unmapped (KT_KV_HOT_HANDOFF) is the pool's, not room
    free = kt_kv_vmm.card_free(dev.index if dev.index is not None else torch.cuda.current_device())
    back = STATE.get(
        "dec_nbytes", STATE["nbytes"]
    )  # the decode spans (prefill-only weights stay out)
    need = back + len(STATE["spans"]) * (2 << 20)  # mapped in 2 MiB granules
    # what the pause at this window's start freed is what the resume maps again (torch_memory_saver rounds every
    # allocation, not every span): the host KV gave back exactly the estimate plus 64 MiB and the resume
    # still ran out of memory at 35K
    need = max(need, STATE.get("pause_freed", 0))
    left = STATE["dec_free"] + back - free  # kept from this prefill window
    total = STATE["dec_free0"] + back - free  # since the first window
    if DEBUG and (left > 256 << 20 or total > 384 << 20) and not STATE.get("dumped"):
        path = f"/tmp/kt-lend-kept-{dev.index}-w{STATE['to_decode'] + 1}.pickle"
        torch.cuda.memory._dump_snapshot(path)
        STATE["dumped"] = True
        _log(f"memory snapshot {path}")
    # DEBUG: every window, so a slow pile-up under 64 MB a window shows too
    if left > 64 << 20 or DEBUG:
        _log(
            f"prefill window {STATE['to_decode'] + 1} on {dev} kept {left / 1e9:.2f} GB outside the lend "
            f"scratch ({total / 1e9:.2f} GB since the first; the weights need {need / 1e9:.2f} GB, "
            f"{free / 1e9:.2f} GB free)"
        )
    from sglang.srt.layers.moe import kt_kv_vmm

    # the card's share of a host KV pool yields its rows for the weights; the margin a short
    # extend needs is made when one comes (before_forward), so decode keeps the rows on the card meanwhile
    if STATE.get("hot_stays"):
        # the hot slots that stood through the window give what the weights lack (a prompt's rows came to the card
        # inside it: kt_prefill_plan counted the slots as their room); the count the largest over the ranks
        h = _hot()
        n = h._over_ranks([h.slots_for(need - free + (64 << 20)) if free < need else 0],
                          torch.distributed.ReduceOp.MAX)[0]
        if n > 0:
            h.shrink(0, "the weights come back", slots=n, keep=True)
            free = kt_kv_vmm.card_free(dev.index if dev.index is not None else torch.cuda.current_device())
    if free < need:
        if kt_kv_vmm.HOST is not None:
            torch.cuda.empty_cache()
            kt_kv_vmm.host_yield(dev.index, need - torch.cuda.mem_get_info(dev)[0] + (64 << 20))
            free = torch.cuda.mem_get_info(dev)[0]
            _log(f"{dev}: {free / 1e9:.2f} GB free after the pool's rows went back, the weights need "
                 f"{need / 1e9:.2f} GB (the window's start freed {STATE.get('pause_freed', 0) / 1e9:.2f} GB)")
    if free < need and DEBUG:
        path = f"/tmp/kt-lend-kept-{dev.index}-short.pickle"
        torch.cuda.memory._dump_snapshot(path)
        _log(f"memory snapshot {path}")
    if free < need:
        raise RuntimeError(
            f"KT_PREFILL_LEND: the weights ({need / 1e9:.2f} GB) cannot come back on {dev}: "
            f"{free / 1e9:.2f} GB free, {left / 1e9:.2f} GB was allocated during prefill outside the "
            f"lend scratch and kept. Fewer GPU experts or a smaller KV pool leaves the room."
        )


# -- per-layer streaming ---------------------------------------------------------


def _prefetch(i: int) -> None:
    if i >= len(STATE["spans"]) or i in STATE["pf_issued"]:
        return
    k = i % 2
    base, span = STATE["bases"][i], STATE["spans"][i]
    cs = STATE["pf_stream"]
    with torch.cuda.stream(cs):
        if STATE["pf_done"][k] is not None:
            cs.wait_event(STATE["pf_done"][k])
        n = STATE.get("active", {}).get(i, span)  # the idle tail stays out
        if STATE.get("mirror") is not None:
            _mirror_wait(i)
            STATE["slots"][k][:n].copy_(_mirror_view(i, k, n), non_blocking=True)
            STATE.setdefault("pf_bounce_used", [False, False])[k] = True
        else:
            STATE["slots"][k][:n].copy_(STATE["host"][base : base + n], non_blocking=True)
        STATE["pf_ready"][k].record(cs)
    STATE["pf_issued"].add(i)
    if STATE.get("mirror") is not None:
        _mirror_submit(i + 1)


def _enter_hook(module, args):
    _enter(module._kt_lend_idx)
    return None


def _enter(i: int) -> None:
    """Layer i is about to run in a prefill: the previous layer goes back to
    its span (its slot is free once the compute stream gets here), layer i
    to its slot, layer i+1's copy starts."""
    if STATE["phase"] != "prefill" or STATE.get("pf_cur") == i:
        return
    dev = STATE["device"]
    if "pf_stream" not in STATE:
        STATE["pf_stream"] = torch.cuda.Stream(device=dev)
        STATE["pf_ready"] = [torch.cuda.Event(), torch.cuda.Event()]
        STATE["pf_done"] = [None, None]
    cur = torch.cuda.current_stream(dev)
    prev = STATE.get("pf_cur")
    if prev is not None:
        _point_back(prev)
        ev = torch.cuda.Event()
        ev.record(cur)
        STATE["pf_done"][prev % 2] = ev
    if prev is None or i <= prev:
        STATE["pf_issued"] = set()  # a new forward
    if i not in STATE["pf_issued"]:
        # nothing prefetched: the side stream must see the compute stream's past
        STATE["pf_stream"].wait_stream(cur)
        _prefetch(i)
    cur.wait_event(STATE["pf_ready"][i % 2])
    _point(
        STATE["layers"][i],
        STATE["slots"][i % 2],
        STATE["layouts"][i],
        limit=STATE.get("active", {}).get(i),
    )
    STATE["pf_cur"] = i
    _prefetch(i + 1)


def enter(module) -> None:
    """For code that reads a lent layer's weights before the layer runs (V4.1's
    tail source KV write): the module's layer is entered now."""
    if ENABLED and STATE["phase"] == "prefill":
        i = getattr(module, "_kt_lend_layer", None)
        if i is not None:
            _enter(i)


def _leave() -> None:
    i = STATE.pop("pf_cur", None)
    if i is not None:
        _point_back(i)
