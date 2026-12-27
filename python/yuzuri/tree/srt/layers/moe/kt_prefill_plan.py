"""The prefill chunk planned per request (KT_PREFILL_PLAN=1, with the prefill lend
and, for the room of the free KV pages, KT_PREFILL_KV_LEND=1).

The launch chunk (--chunked-prefill-size) becomes the largest chunk the
streamer's buffers are sized for; each request then gets the fewest chunks its
remaining prompt needs and, for that count, the smallest equal chunk.

What a chunk costs is read from what this server's forwards measured (TABLE): for each chunk size, how many bytes
torch's allocation grew by at each sequence a forward of that size ended at.

  a size measured, at a sequence it was measured to   the most a forward of it grew up to that sequence
  past the sequence it was measured to                the rise the size measured furthest along a sequence had there;
                                                      past that one's own, the rise into its last third carried on
  between two sizes                                   the line between them
  under the smallest size                             its cost a row
  past the largest size                               its cost a row, or the slope from the size before it if steeper

and has
  room = free at the window's start + the free KV pages it borrows - kt_lend.MARGIN.
The free memory is live: each TP rank's decode free memory now plus the step
kt_lend measured from decode to a window's start (weights out, scratch in),
the smallest over the ranks (an all-reduce on the scheduler's TP CPU group, so
every rank plans the same chunk). Before the first window has measured that
step, KT_PREFILL_PLAN_FREE_MB stands in. The last chunk of a request is the
one with the longest sequence, so it is the one checked.

A chunk may be twice the largest one measured and no more (online_cap). The table goes to the lend's hint file as
it grows, and the next launch of the same code starts from it.

With a cost in the environment nothing is measured: KT_PREFILL_PLAN_COST="FIXED_MiB,ROW_B,SEQ_B,CARRY_MiB" is
cost(c, s) = FIXED + ROW * c + SEQ * s (+ CARRY for a chunk after the first of a window), and
KT_PREFILL_PLAN_ROW_KB alone is cost = ROW * c.
"""
from __future__ import annotations

import math
import os

_SAID = set()


from yuzuri.tree.srt.layers.moe._kt_common import say_once as _say_once


ENABLED = os.environ.get("KT_PREFILL_PLAN", "0") == "1"
FREE = int(os.environ.get("KT_PREFILL_PLAN_FREE_MB", "0") or 0) << 20
ROW_KB = int(os.environ.get("KT_PREFILL_PLAN_ROW_KB", "0") or 0) << 10
_cost = [x for x in os.environ.get("KT_PREFILL_PLAN_COST", "").split(",") if x]
# the cost in the environment; measured (ONLINE), ROW is the smallest measured chunk's cost a row
FIXED, ROW, SEQ = ((int(float(_cost[0]) * (1 << 20)), float(_cost[1]), float(_cost[2]))
                   if len(_cost) >= 3 else (0, float(ROW_KB), 0.0))
# what a later chunk of a window holds from the earlier ones (4th field, MiB)
CARRY = int(float(_cost[3]) * (1 << 20)) if len(_cost) >= 4 else 0
LIVE = os.environ.get("KT_PREFILL_PLAN_LIVE", "1") == "1"
DELTA = int(os.environ.get("KT_PREFILL_PLAN_DELTA_MB", "0") or 0) << 20
ALIGN = int(os.environ.get("KT_PREFILL_PLAN_ALIGN", "1024"))
# a GGUF pack (KT_GGUF_V41_DENSE) only: the chunks may run TAIL_STEPS aligned steps over the
# launch chunk, and the free memory is read without torch's cached blocks
_GGUF = bool(os.environ.get("KT_GGUF_V41_DENSE"))
TAIL_STEPS = int(os.environ.get("KT_PREFILL_PLAN_TAIL_STEPS", "2" if _GGUF else "0"))
# the chunk this setup is known to take without a plan (the lend's hint): what a
# request gets while nothing is measured; unset, the launch chunk
SAFE = int(os.environ.get("KT_PREFILL_PLAN_SAFE", "0") or 0)
# no cost in the environment: measured from the forwards this server runs
ONLINE = not _cost and ROW_KB == 0
DEBUG = os.environ.get("KT_PREFILL_PLAN_DEBUG", "")
# KT_PREFILL_PLAN_HOST_KV_AFTER=1 (default): size the chunk on the layers' own cost first; move only the prompt's KV
# rows that fit in the room left after the chunk and let the rest stay in host memory (host KV) instead of shrinking
# the chunk. Set to 0 to reserve prompt KV rows before sizing the chunk.
HOST_KV_AFTER = os.environ.get("KT_PREFILL_PLAN_HOST_KV_AFTER", "1") == "1"
# KT_PREFILL_PLAN_FAKE_PREFIX=1 (default): warmup prefill_plan seeds a zero-filled fake KV prefix into the prefix cache
# and measures a single chunk at the tail of the context in one forward instead of running a full prompt from 0.
FAKE_PREFIX = os.environ.get("KT_PREFILL_PLAN_FAKE_PREFIX", "1") == "1"
# The window is also sized against the host memory of the server's NUMA nodes: what a window took on a node at its
# peak (sampled while it runs, NodeWatch), against what the node has free when the next window is planned, less the
# node's min watermark (below it an allocation waits on the kernel's reclaim, or the process is killed). KT_PREFILL_PLAN_NODE_MARGIN_GIB=<GiB> keeps that much
# instead of the watermark; 0 turns the node side off.
_NODE_MARGIN_ENV = os.environ.get("KT_PREFILL_PLAN_NODE_MARGIN_GIB", "")
NODE_MARGIN = int(float(_NODE_MARGIN_ENV) * (1 << 30)) if _NODE_MARGIN_ENV.strip() else -1  # -1: the watermark
NODE_ON = NODE_MARGIN != 0
NODE_STATE = {"pts": {}}  # rows -> the most a window of that size took on one node
_FAKE_SEEDED = set()

TABLE = {}  # rows -> [(sequence, bytes grown)] by sequence, one forward size each: what the cost reads (_effective)
# The forwards as measured, in two tables. A window that starts with nothing kept in the scratch has to make it, and
# its forwards grow by that too: Flash-Next NVFP4 on one card measured 8,192 rows at 3,759 MiB in a launch's first
# window, where 6,912 rows grew 1,812 MiB and 9,600 rows 2,267 to 3,088 MiB in the windows after it, and the curve
# (a larger chunk costs no less than a smaller one) priced 8,832 and 9,600 rows at 3,759 MiB (11-29). FIRST holds
# those forwards, STEADY the ones of windows that started with the scratch kept; a FIRST size is read only where no
# STEADY size is as large
STEADY = {}
FIRST = {}
# A STEADY forward grew by what it did over what the scratch held then, and a size's cost is good for a window that
# starts with as much kept. Where less is kept the difference is added (OVER: rows -> the most kept under any of
# the size's forwards; KEPT: what the scratch holds now, the least over the ranks). Without it, Flash-Next NVFP4 on
# two cards measured 17,536 rows at 4,077 MiB in a launch whose windows had left 2.39 GiB in the scratch; the next
# launch's had left 1.74 GiB, its 35K prompt was given 4,077 MiB and ran out of memory. The earlier launch's kept
# came out of the free memory only until this launch had kept anything (11-29)
OVER = {}
KEPT = [0]
LP_PTS = []  # (rows, sequence, bytes grown, rows with input logprobs): forwards that computed input logprobs
LP = 0.0  # bytes a row of a forward that computes input logprobs, past a plain row
REF = [None]  # the size measured furthest along a sequence, by three forwards or more
PENDING = []  # forwards closed since the last plan: (rows, sequence, grown, logprob rows, kept in the scratch at its start)
MEASURED = {"windows": 0, "max_rows": 0}
_CURVE = {}
POINTS = 32  # forwards kept of one chunk size
SIZES = 48  # chunk sizes kept
# rid -> the chunk a request was planned at when the online cap bound it (capped plans)
CAPPED = {}


def _at(pts, s):
    """One measured size at sequence s: the most a forward of it grew up to s, and past its last forward the rise
    into the last third of its sequence carried on."""
    # a request's first chunks grow less than its later ones: a window near the start runs more rows
    v = max([g for q, g in pts if q <= s] or [pts[0][1]])
    last = pts[-1][0]
    if s <= last or len(pts) < 3:
        return v
    # no rise, and the size costs past its sequence what it cost. Six 22,016-row chunks of a 131K prompt grew 7,282,
    # 8,601, 8,799, 8,010, 8,784 MiB and a 524K prompt in such chunks stayed there (V4.1 on two cards, 11-18); a
    # model whose indexer scores every row against the whole prefix keeps rising (V4-Flash-Vision, 11-09)
    third = (last - pts[0][0]) / 3
    if third <= 0:
        return v
    a = max(g for q, g in pts if q <= last - third)
    b = max([g for q, g in pts if q > last - third] or [a])
    if b <= a:
        return v
    qa = max(q for q, g in pts if q <= last - third and g == a)
    qb = min(q for q, g in pts if q > last - third and g == b)
    # When a small tail chunk (e.g. 1,024 rows) ran near seq=0 and then once again tens of thousands of
    # tokens later with no intermediate forwards of that size, divide (b - a) by the actual unmeasured span
    # (qb - qa) rather than attributing the entire gap's rise to `third` (which overstates the slope ~3x).
    step = pts[0][0]
    span = (qb - qa) if (qb - qa) > (third + step) else third
    return v + (b - a) / span * (s - last)


def _entry(r, s):
    """What a forward of the measured size r costs at sequence s. Past the sequence it was measured to it rises as
    the size measured furthest along a sequence (REF) did, a row for a row: V4.1 on one card grows 2.0 to 2.6 GiB
    over the first 65K tokens of a prompt whatever the chunk, and no more after."""
    pts = TABLE[r]
    last, ref = pts[-1][0], REF[0]
    if s <= last or ref is None or ref == r:
        return _at(pts, s)
    base = max(g for _, g in pts)
    rise = max(0.0, _at(TABLE[ref], s) - _at(TABLE[ref], last))
    est = base + rise * max(1.0, r / ref)
    # Only bound an extrapolation by a nearby tail chunk already measured to >= s (within 5% of r,
    # e.g. 17,464 vs 17,536 for a 35K prompt), and never below r's own measured peak `base` so
    # monotonicity in sequence length s is preserved and superlinear larger chunks stay safe.
    lo = [q for q, p in TABLE.items() if r * 0.95 <= q < r and p[-1][0] >= s]
    if lo:
        r_lo = max(lo)
        est = min(est, max(base, _at(TABLE[r_lo], s) * (r / r_lo)))
    return est


def _curve(s):
    """(rows, cost at sequence s) over the measured sizes; a larger chunk costs no less than a smaller one."""
    got = _CURVE.get(s)
    if got is None:
        if len(_CURVE) > 256:
            _CURVE.clear()
        got, top = [], 0.0
        # a window that starts with nothing kept is what FIRST measured, at every size: Gemma 4 26B on two cards
        # carried STEADY sizes from 11,666 rows (1,637 MiB over 2,166 MiB kept) and FIRST 1,024 rows at 1,643 MiB;
        # the next launch's first forward, 1,024 rows, was priced 333 MiB as a share of the smallest STEADY size,
        # the SWA pages took the room and it ran out of memory (11-29)
        first = FIRST if KEPT[0] == 0 else {}
        for r in sorted(set(TABLE) | set(first)):
            if r in TABLE:
                top = max(top, _entry(r, s) + max(0, OVER.get(r, 0) - KEPT[0]))
            if r in first:
                top = max(top, _at(first[r], s))
            got.append((r, top))
        _CURVE[s] = got
    return got


def _table_own(c, s, lpc=0.0):
    """What a forward of c rows that ends at sequence s costs, lpc more a row for its input logprobs."""
    if not ONLINE:
        return FIXED + (ROW + lpc) * c + SEQ * s
    curve = _curve(s)
    if not curve:
        return lpc * c
    (r0, g0), (rt, gt) = curve[0], curve[-1]
    if c <= r0:
        # below the smallest size a forward costs its share of it; the forward that makes the scratch does not get
        # smaller with its rows (the workspace and the kernels it loads), and costs what the smallest one did
        v = g0 if KEPT[0] == 0 and FIRST else g0 * c / r0
    elif c > rt:
        # past the largest size measured: its cost a row, or the slope from the size before it where that is
        # steeper. online_cap keeps the step within twice the largest
        slope = gt / rt
        if len(curve) > 1:
            slope = max(slope, (gt - curve[-2][1]) / (rt - curve[-2][0]))
        v = gt + slope * (c - rt)
    else:
        i = next(k for k, (r, _) in enumerate(curve) if r >= c)
        (ra, ga), (rb, gb) = curve[i - 1], curve[i]
        v = ga + (gb - ga) * (c - ra) / (rb - ra)
    return v + lpc * c


def _own(c, s, lpc=0.0):
    """What a forward of c rows that ends at sequence s costs, lpc more a row for its input logprobs: the table of
    this launch's own windows (_table_own). A window of a prompt that has run one before costs what the window before
    it of the same size did, to the MiB (Flash-Next on one card, 12-02: 4,429 to 4,431 MiB for nine windows of 11,200
    rows), and the table reads that; a size between two measured ones is read on the line between them, one past the
    largest from its cost a row. The probes before ready walk the sizes to the chunk ceiling, and online_cap keeps a
    served chunk within what was measured."""
    return _table_own(c, s, lpc)


cost = _own  # kt_kv_vmm: a forward's own memory


def longest() -> int:
    """The longest sequence a forward was measured at."""
    return max([pts[-1][0] for pts in TABLE.values()] or [0])


def _put(pts, seq, grown) -> None:
    """One forward into its size's list, by sequence. The list keeps what the cost reads: the first forward, each
    one that grew more than every one before it, and the last. Over POINTS, the two nearest in what they grew become
    one, at the earlier's sequence and the later's bytes (the size costs no less at any sequence than it did)."""
    pts.append((seq, grown))
    pts.sort()
    kept, top = [], -1
    for q, g in pts:
        if kept and kept[-1][0] == q:
            kept[-1] = (q, max(g, kept[-1][1]))
        elif g > top:
            kept.append((q, g))
        top = max(top, g)
    if kept[-1][0] != pts[-1][0]:
        kept.append(pts[-1])
    while len(kept) > POINTS:
        i = min(range(1, len(kept) - 2), key=lambda k: kept[k + 1][1] - kept[k][1])
        kept[i:i + 2] = [(kept[i][0], kept[i + 1][1])]
    pts[:] = kept


def _effective() -> None:
    """TABLE from the two tables: every STEADY size, and the FIRST sizes larger than all of them."""
    top = max(STEADY, default=-1)
    TABLE.clear()
    TABLE.update({r: pts for r, pts in STEADY.items()})
    TABLE.update({r: pts for r, pts in FIRST.items() if r > top})


def _refresh() -> None:
    global ROW, LP
    _effective()
    _CURVE.clear()
    REF[0] = max([r for r, pts in TABLE.items() if len(pts) >= 3], key=lambda r: (TABLE[r][-1][0], r), default=None)
    MEASURED["max_rows"] = max(TABLE or [0])
    ROW = _own(ALIGN, 0) / ALIGN if TABLE else 0.0
    # forwards that computed input logprobs are not a plain row's cost: 668-row scored chat pieces grew 1.9 GB
    # against 0.95 GB for a 1,024-row prefill chunk. They price a row of such a forward past the plain cost: by
    # the forward's rows, not by the rows whose logprobs are read. A request that reads the last prompt logprob
    # alone has one such row, and its forward still costs more on every row (the logits are vocabulary-wide for
    # the rows read, and a model that computes its late layers for a bounded tail of a plain prompt computes them
    # for the whole extend then): two chunks of 17,408 rows planned at the plain cost ran a card out of memory
    # (DeepSeek-V4.1, 11-30). The largest forwards measured say it (within half of the largest): a small one's
    # cost a row carries what does not grow with the rows.
    big = max([r for r, _, _, _ in LP_PTS] or [0])
    LP = max([0.0] + [max(0.0, g - _own(r, s)) / r for r, s, g, _ in LP_PTS if 2 * r >= big]) if TABLE else 0.0


def _said(rows, seq, grown, kept) -> None:
    """A plain window: what the windows before it said of it, and what it grew (a log line)."""
    try:
        if TABLE:
            was = KEPT[0]
            KEPT[0] = int(kept or 0)
            try:
                pred = _own(rows, seq)
            finally:
                KEPT[0] = was
            print(f"[kt-plan] {rows} rows ending at {seq}{'' if kept else ', making its scratch'}: the windows before "
                  f"said {pred / 2**20:.0f} MiB, it grew {grown / 2**20:.0f} MiB "
                  f"({100 * (pred - grown) / max(grown, 1):+.0f} %)", flush=True)
    except Exception as e:
        _say_once("prefill plan: a window's estimate was not said", e)


def _probe_rows(req) -> int:
    """The chunk a warmup's probe asks for by its name (kt-probe-<rows>-<n> or kt-probe-<rows>-fake-<prefix>)."""
    rid = str(getattr(req, "rid", "") or "")
    if not rid.startswith("kt-probe-"):
        return 0
    try:
        return int(rid.split("-")[2])
    except (IndexError, ValueError):
        return 0


def _fake_prefix_len(req) -> int:
    """The fake zero-KV prefix length requested by kt-probe-up-fake-<prefix> (or kt-probe-<rows>-fake-<prefix>)."""
    rid = str(getattr(req, "rid", "") or "")
    parts = rid.split("-")
    if len(parts) >= 5 and parts[0] == "kt" and parts[1] == "probe" and parts[3] == "fake":
        try:
            return max(0, int(parts[4]))
        except ValueError:
            return 0
    return 0


def _seed_fake_prefix(scheduler, req) -> int:
    """Seed a zero-filled KV prefix into scheduler.tree_cache for a 1-shot fake-prefix probe.

    Allocates `prefix` KV slots from `token_to_kv_pool_allocator` (spanning GPU + host KV via kt_kv_vmm),
    zeros those slots when accessible, and inserts the prefix token IDs into `tree_cache` so `match_kv_cache`
    skips computing the prefix and runs only the trailing chunk at `seq = prefix + chunk`.
    Returns the seeded prefix length (0 if skipped / unsupported, e.g. Mamba or disabled prefix cache).
    """
    if not FAKE_PREFIX:
        return 0
    prefix = _fake_prefix_len(req)
    if prefix <= 0:
        return 0
    rid = str(getattr(req, "rid", "") or "")
    if rid in _FAKE_SEEDED:
        return 0
    _FAKE_SEEDED.add(rid)
    if len(_FAKE_SEEDED) > 64:
        _FAKE_SEEDED.clear()
        _FAKE_SEEDED.add(rid)
    tree_cache = getattr(scheduler, "tree_cache", None)
    alloc = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if tree_cache is None or alloc is None or getattr(tree_cache, "disable", False):
        return 0
    if getattr(tree_cache, "supports_mamba", lambda: False)():
        return 0
    ids = getattr(req, "origin_input_ids", None)
    if not ids or len(ids) <= 1:
        return 0
    chunk = _probe_rows(req) or ALIGN
    page_size = max(1, int(getattr(tree_cache, "page_size", 1) or 1))
    avail = int(getattr(alloc, "available_size", lambda: 0)())
    # Clamp fake prefix to GPU-resident KV slots so the probe never reads host-RAM KV over PCIe.
    card_cap = None
    try:
        import torch as _torch
        from sglang.srt.layers.moe import kt_kv_vmm as _vmm

        if _torch.cuda.is_available():
            card_cap = _vmm._card_tokens(_torch.cuda.current_device())
    except Exception:
        card_cap = None
    max_prefix = min(prefix, len(ids) - 1, max(0, avail - chunk - 256))
    if card_cap is not None and card_cap > 0:
        tail_est = max(chunk, len(ids) - prefix)
        max_prefix = min(max_prefix, max(0, int(card_cap) - tail_est - 256))
    prefix = (max_prefix // page_size) * page_size
    if prefix <= 0:
        return 0
    try:
        swa_evicted = 0
        if hasattr(alloc, "full_attn_allocator") and hasattr(alloc, "swa_attn_allocator"):
            kv_indices = alloc.full_attn_allocator.alloc(prefix)
            if kv_indices is None or len(kv_indices) < prefix:
                return 0
            kv_indices = kv_indices[:prefix]
            swa_keep = min(prefix, max(page_size, ((2048 + page_size - 1) // page_size) * page_size))
            swa_indices = alloc.swa_attn_allocator.alloc(swa_keep)
            if swa_indices is None or len(swa_indices) < swa_keep:
                alloc.full_attn_allocator.free(kv_indices)
                return 0
            swa_indices = swa_indices[:swa_keep]
            swa_evicted = max(0, prefix - swa_keep)
            if hasattr(alloc, "clear_full_to_swa_mapping") and swa_evicted > 0:
                alloc.clear_full_to_swa_mapping(kv_indices[:swa_evicted])
            if hasattr(alloc, "set_full_to_swa_mapping"):
                alloc.set_full_to_swa_mapping(kv_indices[swa_evicted:], swa_indices)
        else:
            kv_indices = alloc.alloc(prefix)
            if kv_indices is None or len(kv_indices) < prefix:
                return 0
            kv_indices = kv_indices[:prefix]
        kv_pool = getattr(alloc, "get_kvcache", lambda: None)()
        if kv_pool is not None:
            for attr in ("k_buffer", "v_buffer", "kv_buffer"):
                bufs = getattr(kv_pool, attr, None)
                if isinstance(bufs, (list, tuple)):
                    for b in bufs:
                        if b is not None and hasattr(b, "index_fill_"):
                            try:
                                b[kv_indices] = 0
                            except Exception:
                                break
        from array import array
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        key_ids = ids[:prefix] if isinstance(ids, array) else array("q", ids[:prefix])
        params = InsertParams(key=RadixKey(key_ids), value=kv_indices)
        if swa_evicted > 0 and hasattr(params, "set_evicted_seqlen"):
            for comp in getattr(getattr(tree_cache, "tree_core", None), "components", None) or ():
                if hasattr(comp, "sliding_window_size") and hasattr(comp, "component_type"):
                    params.set_evicted_seqlen(comp.component_type, swa_evicted)
        tree_cache.insert(params)
        if DEBUG == "1":
            print(f"[kt-plan] seeded fake zero-KV prefix of {prefix} tokens for {rid}", flush=True)
        return prefix
    except Exception as e:
        _say_once("prefill plan: fake zero-KV prefix was not seeded", e)
        return 0


def _plan_nodes() -> list[int]:
    """NUMA nodes used by this server (from KT_PLAN_NODE_NEED, or all online nodes)."""
    nodes = []
    for item in os.environ.get("KT_PLAN_NODE_NEED", "").split(","):
        if ":" in item:
            try:
                nodes.append(int(item.split(":")[0]))
            except ValueError:
                pass
    if nodes:
        return sorted(set(nodes))
    import glob

    for path in glob.glob("/sys/devices/system/node/node[0-9]*/meminfo"):
        try:
            nodes.append(int(path.split("/node")[-1].split("/")[0]))
        except ValueError:
            pass
    return sorted(set(nodes))


def _node_meminfo(n: int) -> dict:
    v = {}
    with open(f"/sys/devices/system/node/node{n}/meminfo") as f:
        for line in f:
            w = line.split()
            if len(w) >= 4:
                v[w[2].rstrip(":")] = int(w[3]) << 10
    return v


def _node_avail_map(nodes=None) -> dict:
    """node -> bytes a window can take there: free, and the page cache the kernel can drop at once (not shmem, not
    locked: an mlocked mapping of a file is file pages that never go back; not dirty or under writeback)."""
    out = {}
    for n in _plan_nodes() if nodes is None else list(nodes):
        try:
            v = _node_meminfo(n)
        except (OSError, ValueError):
            continue
        if "MemFree" not in v:
            continue
        drop = v.get("FilePages", 0) - v.get("Shmem", 0) - v.get("Unevictable", 0) - v.get("Dirty", 0) \
            - v.get("Writeback", 0)
        out[n] = v["MemFree"] + max(0, drop)
    return out


def _node_avail_bytes(nodes=None) -> int:
    """The least a window can take on any of the server's NUMA nodes (0 if unreadable or the node side is off)."""
    if not NODE_ON:
        return 0
    m = _node_avail_map(nodes)
    return int(min(m.values())) if m else 0


def _node_min_watermark() -> int:
    """The largest of the server's nodes' min watermarks (the sum of its zones'), in bytes: the page cache counted as
    room is dropped in the background down to it; below it an allocation reclaims itself or the process is killed."""
    nodes, page = set(_plan_nodes()), os.sysconf("SC_PAGE_SIZE")
    per, node = {}, None
    try:
        with open("/proc/zoneinfo") as f:
            for line in f:
                w = line.split()
                if len(w) >= 2 and w[0] == "Node":
                    node = int(w[1].rstrip(","))
                elif len(w) == 2 and w[0] == "min" and node in nodes:
                    per[node] = per.get(node, 0) + int(w[1]) * page
    except (OSError, ValueError):
        return 0
    return max(per.values()) if per else 0


def _node_margin() -> int:
    if NODE_MARGIN >= 0:
        return NODE_MARGIN
    if "watermark" not in NODE_STATE:
        NODE_STATE["watermark"] = _node_min_watermark()
    return NODE_STATE["watermark"]


class NodeWatch:
    """A window's peak on each node: the nodes' room read at the window's start, then every INTERVAL s by a thread
    while it runs, and at its end. A window's host allocations that come and go inside it (a kt-kernel buffer for
    its rows) are seen by their lowest reading, which the readings at the two ends alone miss; one shorter than the
    interval can still pass between two readings."""

    INTERVAL = 0.02

    def __init__(self):
        import threading

        self._lock = threading.Lock()
        self._go = threading.Event()
        self._thread = None
        self.start, self.low = {}, {}

    def _fold(self, snap):
        with self._lock:
            for n, a in snap.items():
                if n in self.low and a < self.low[n]:
                    self.low[n] = a

    def _run(self):
        import time

        while True:
            self._go.wait()
            snap = _node_avail_map()
            if self._go.is_set():
                self._fold(snap)
            time.sleep(self.INTERVAL)

    def open(self) -> bool:
        if not NODE_ON:
            return False
        snap = _node_avail_map()
        if not snap:
            return False
        with self._lock:
            self.start, self.low = dict(snap), dict(snap)
        if self._thread is None:
            import threading

            self._thread = threading.Thread(target=self._run, name="kt-plan-nodes", daemon=True)
            self._thread.start()
        self._go.set()
        return True

    def close(self) -> int:
        """The most the window took on one node at its peak, in bytes."""
        self._go.clear()
        self._fold(_node_avail_map())
        with self._lock:
            took = [self.start[n] - self.low[n] for n in self.start if n in self.low]
            self.start, self.low = {}, {}
        return int(max(took)) if took else 0


NODE_WATCH = NodeWatch()


def observe_node_window(rows: int, node_used: int) -> None:
    """Record what a prefill window took on its fullest node at its peak (NodeWatch), the most for each size."""
    if rows <= 0 or node_used < 0:
        return
    pts = NODE_STATE.setdefault("pts", {})
    if not pts:
        NODE_STATE["first"] = (rows, int(node_used))
        NODE_STATE["repeat_peak"] = 0
    elif rows == NODE_STATE.get("first", (None,))[0]:
        NODE_STATE["repeat_peak"] = max(NODE_STATE["repeat_peak"], int(node_used))
    if rows not in pts or node_used > pts[rows]:
        pts[rows] = int(node_used)
        if node_used > 0:
            print(f"[kt-plan] host node: a window of {rows} rows took {node_used >> 20} MiB on its fullest node at its peak "
                  f"(the most for that size)", flush=True)


def _node_need(rows: int) -> int:
    """What a window of `rows` takes on a node at its peak, from the windows measured. A size measured, or a larger
    one, is its own price (more rows take no less). Past the largest, the line through the two largest sizes, never
    below the largest's peak: a window has a part that does not grow with its rows (V4.1 on two cards: 897 MiB at
    1,024 rows), so the largest window's cost a row, which carries least of it, would still price large windows too
    high from small ones."""
    pts = NODE_STATE.get("pts") or {}
    if not pts:
        return 0
    # A larger window taking far less than the first demonstrates that the initial allocation
    # (e.g., lazy caches or one-time host buffers) need not recur. Drop only that first observation,
    # never a repeated peak.
    first, initial = NODE_STATE.get("first", (None, 0))
    if initial and pts.get(first) == initial and any(r > first and v < initial // 2 for r, v in pts.items()):
        pts = dict(pts)
        pts[first] = NODE_STATE["repeat_peak"]
    sizes = sorted(pts)
    at = [r for r in sizes if r >= rows]
    if at:
        # the next size measured up, and no less than a smaller size took
        return max(pts[r] for r in sizes if r <= at[0])
    r2 = sizes[-1]
    if len(sizes) == 1:
        return int(pts[r2] * rows / r2)
    r1 = sizes[-2]
    slope = max(0.0, (pts[r2] - pts[r1]) / float(r2 - r1))
    return max(max(pts.values()), int(pts[r2] + slope * (rows - r2)))


def _node_cap(scheduler, cap: int, avail_override: int | None = None) -> int:
    """The largest window up to `cap` whose peak on a node, from the windows measured, fits the room the fullest
    node has now less its watermark."""
    if not NODE_ON or cap <= ALIGN or not NODE_STATE.get("pts"):
        return cap
    avail = _node_avail_bytes() if avail_override is None else int(avail_override)
    if avail <= 0:
        return cap
    if scheduler is not None and avail_override is None:
        avail = _reduce(scheduler, [avail], low=True)[0]
    margin = _node_margin()
    room = max(0, avail - margin)
    if _node_need(cap) <= room:
        return cap
    lo, hi = 1, cap // ALIGN  # in steps of ALIGN: lo fits or is the floor, hi does not fit
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _node_need(mid * ALIGN) <= room:
            lo = mid
        else:
            hi = mid
    fit = lo * ALIGN
    print(f"[kt-plan] node headroom cap: {fit} rows (room {avail >> 20} MiB on the fullest node, "
          f"{margin >> 20} MiB kept, {_node_need(fit) >> 20} MiB a window of {fit} rows)", flush=True)
    return min(cap, fit)


def _fold(rows, seq, grown, lp_rows, kept=None) -> None:
    MEASURED["windows"] += 1
    if lp_rows > 0:
        LP_PTS.append((rows, seq, grown, lp_rows))
        del LP_PTS[:-64]
        return
    _said(rows, seq, grown, kept)
    # kept: what the scratch held at the forward's start; 0 for a window that made its scratch
    table = FIRST if kept == 0 else STEADY
    if kept:
        OVER[rows] = max(OVER.get(rows, 0), int(kept))
    _put(table.setdefault(rows, []), seq, grown)
    while len(table) > SIZES:
        # the size with the fewest forwards joins the next larger one: more rows cost no less
        sizes = sorted(table)
        r = min(sizes[:-1], key=lambda x: (len(table[x]), x))
        up = sizes[sizes.index(r) + 1]
        for q, g in table.pop(r):
            _put(table[up], q, g)
        if table is STEADY and r in OVER:
            OVER[up] = max(OVER.get(up, 0), OVER.pop(r))
    _effective()


def observe_window(rows: int, seq: int, grown: int, alloc: int = 0, window: int = 0, lp_rows: int = 0,
                   kept: int = 0) -> None:
    """A closed prefill forward (kt_lend): its rows, the sequence it ended at and how many bytes torch's allocation
    grew by. It enters the table at the next plan, where every rank has it (_sync).

    kept is what earlier windows left in the scratch, which kt_lend counts in grown and in the free memory alike.
    The table holds a forward without it, and the plan's free memory is without it too (_free_now): how much a
    launch keeps depends on its first window (570 MiB after a 12,296-row one, 1,232 MiB after a 22,016-row one), so
    a table with it in was 662 MiB too high in the next launch (11-19)."""
    if not ONLINE or rows <= 0:
        return
    grown, alloc = max(0, grown - kept), max(0, alloc - kept)
    if DEBUG == "1":  # each forward the plan learns from
        print(f"[kt-plan] window {window}: {rows} rows at sequence {seq}, "
              + (f"{lp_rows} with input logprobs, " if lp_rows > 0 else "")
              + f"grew {grown >> 20} MiB ({alloc >> 20} MiB allocated)", flush=True)
    PENDING.append((int(rows), int(seq), max(0, int(grown)), int(lp_rows), max(0, int(kept))))


def _reduce(scheduler, values, low=False):
    """values as their most (least with low) over the TP ranks, on the scheduler's CPU group."""
    group = getattr(scheduler, "tp_cpu_group", None)
    if group is None:
        return list(values)
    import torch

    if not torch.distributed.is_initialized():
        return list(values)
    t = torch.tensor([-v if low else v for v in values], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=group)
    return [-v if low else v for v in t.tolist()]


def _sync(scheduler) -> None:
    """The forwards closed since the last plan into the table, each at the most it grew on any rank: every rank
    reaches chunk_for alike and holds the same table, so every rank plans the same chunk."""
    n = _reduce(scheduler, [len(PENDING)], low=True)[0]
    if n <= 0:
        return
    grown = _reduce(scheduler, [p[2] for p in PENDING[:n]])
    kept = _reduce(scheduler, [p[4] for p in PENDING[:n]])  # the most on any rank: every rank files it alike
    for (rows, seq, _, lp_rows, _), g, k in zip(PENDING[:n], grown, kept):
        if g > 0:
            _fold(rows, seq, g, lp_rows, k)
    del PENDING[:n]
    _refresh()
    if DEBUG == "1":
        print(f"[kt-plan] {len(TABLE)} chunk sizes measured, the largest {MEASURED['max_rows']} rows at "
              f"{int(_own(MEASURED['max_rows'], longest())) >> 20} MiB; along a sequence as the {REF[0]}-row forwards, "
              f"{LP / 1024:.0f} KiB a logprob row", flush=True)


# The table an earlier launch of this setup measured, carried into this one (kt_lend's hint file,
# <KT_PREFILL_LEND_HINT>-rank<r>.json "plan"): the first window is then planned from it, not at the unmeasured chunk
# and the doublings after it (Qwen3.5: a first 35K prompt in five chunks at 2,919 tok/s, the third in one at 5,019).
# This launch's forwards join it: one that grows more than the carried ones raises its size's cost.
CARRY_HINT = os.environ.get("KT_PREFILL_LEND_HINT", "")
CARRY_ON = os.environ.get("KT_PREFILL_PLAN_CARRY", "1") == "1"


def _stamp() -> str:
    """What the carried forwards are good for: this package's code (a change to it may change a row's cost)."""
    import hashlib

    if "stamp" in MEASURED:
        return MEASURED["stamp"]

    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for n in sorted(os.listdir(here)):
        if n.endswith(".py"):
            with open(os.path.join(here, n), "rb") as f:
                h.update(n.encode() + f.read())
    MEASURED["stamp"] = h.hexdigest()[:16]
    return MEASURED["stamp"]


def _table_out():
    return {"points": [[r, q, g] for r in sorted(STEADY) for q, g in STEADY[r]],
            "first_points": [[r, q, g] for r in sorted(FIRST) for q, g in FIRST[r]],
            "kept": [[r, OVER[r]] for r in sorted(OVER) if r in STEADY],
            "lp_points": [list(p) for p in LP_PTS]}


def _table_in(rec) -> None:
    for name, table in (("points", STEADY), ("first_points", FIRST)):
        for r, q, g in rec.get(name, []):
            _put(table.setdefault(int(r), []), int(q), int(g))
    OVER.update({int(r): int(k) for r, k in rec.get("kept", []) if int(r) in STEADY})
    LP_PTS[:] = [tuple(int(v) for v in p) for p in rec.get("lp_points", []) if len(p) == 4][-64:]
    _refresh()


def record():
    """The table for the next launch (kt_lend writes it to the hint file); None until two chunk sizes are measured."""
    if not ONLINE or len(TABLE) < 2:
        return None
    rec = dict(_table_out(), stamp=_stamp(), rev=MEASURED["windows"], start=None)
    try:
        import torch

        from sglang.srt.layers.moe import kt_ledger

        # the free memory a window starts with is the ledger's, known once a start has been measured
        rec["start"] = kt_ledger.carry_out(torch.cuda.current_device())
    except Exception as e:
        _say_once("prefill plan: the ledger's start was not recorded", e)
    return rec


def _carry_in(scheduler) -> None:
    """Once, at the first plan of a launch: the earlier launch's table as this one's. Every rank must hold the same
    one, or none is carried."""
    if MEASURED.get("carry_tried"):
        return
    MEASURED["carry_tried"] = True
    return  # a launch plans from its own windows (the probes before ready): nothing is carried
    if not (ONLINE and CARRY_ON and CARRY_HINT) or TABLE:
        return
    rec = {}
    try:
        import json

        from sglang.srt.layers.moe import kt_lend

        with open(f"{CARRY_HINT}-rank{kt_lend._rank()}.json") as f:
            rec = json.load(f).get("plan") or {}
    except Exception:
        pass
    pts = [p for p in rec.get("points", []) if len(p) == 3]
    fpts = [p for p in rec.get("first_points", []) if len(p) == 3]
    ok = rec.get("stamp") == _stamp() and len({p[0] for p in pts + fpts}) >= 2
    if rec and not ok:
        print("[kt-plan] an earlier launch's forwards are not carried: "
              + ("the package changed since" if rec.get("stamp") != _stamp() else "one chunk size only"), flush=True)
    import zlib

    mark = zlib.crc32(repr((sorted(map(tuple, pts)), sorted(map(tuple, fpts)), sorted(map(tuple, rec.get('kept', []))))).encode()) if ok else 0
    if _reduce(scheduler, [mark]) != _reduce(scheduler, [mark], low=True):
        print("[kt-plan] an earlier launch's forwards are not carried: the ranks' hint files differ", flush=True)
        return
    if not ok:
        return
    _table_in({"points": pts, "first_points": fpts, "kept": rec.get("kept", []), "lp_points": rec.get("lp_points", [])})
    MEASURED["carried"] = len(pts) + len(fpts)
    try:
        import torch

        from sglang.srt.layers.moe import kt_ledger

        kt_ledger.carry_in(torch.cuda.current_device(), rec.get("start"))
    except Exception as e:
        _say_once("prefill plan: the ledger's start was not carried", e)
    print(f"[kt-plan] {len(pts) + len(fpts)} forwards carried from an earlier launch ({len(fpts)} of windows that made "
          f"their scratch): {len(TABLE)} chunk sizes up to "
          f"{MEASURED['max_rows']} rows at {int(_own(MEASURED['max_rows'], longest())) >> 20} MiB", flush=True)


def _lp_asked(req) -> bool:
    """The request reads input logprobs (one at least)."""
    if not getattr(req, "return_logprob", False):
        return False
    start = int(getattr(req, "logprob_start_len", -1) or 0)
    return 0 <= start < len(getattr(req, "origin_input_ids", ()) or ())


def _lp_ahead(req) -> int:
    """The rows, in whole aligned chunks, a request runs before it reaches the first row whose logprob it reads:
    those chunks are plain ones. 0: its next chunk reads logprobs. -1: the request reads none."""
    if not _lp_asked(req):
        return -1
    return max(0, (int(req.logprob_start_len) - _remaining(req)[1]) // ALIGN * ALIGN)


# rid -> whether the request's plan priced its chunks as ones that read input logprobs
LPK = {}


def _lp_cost(req) -> float:
    """A row's logprob cost for a request whose next chunk reads input logprobs (LP), else 0."""
    return LP if LP > 0 and _lp_ahead(req) == 0 else 0.0


def _lp_cap(chunk: int) -> int:
    """The chunk of a request that reads input logprobs: twice the largest such forward measured, as online_cap
    does for the plain ones; with none measured, the smallest forward that streams (its cost is what LP is then
    read from)."""
    if not ONLINE:
        return chunk
    big = max([r for r, _, _, _ in LP_PTS] or [0])
    return max(ALIGN, min(chunk, max(_stream_from(), 2 * big)))


PROBING = [False]  # the request being planned is a probe before ready (its rid starts kt-probe-up)


def online_cap(chunk: int) -> int:
    """The chunk the table allows now: the largest forward measured. A larger chunk is tried only by the probes
    before ready, one doubling at a time (a 4,096-row first window planned a 1M-context Vision into an OOM at once,
    11-05)."""
    if not ONLINE or MEASURED["max_rows"] <= 0:
        return chunk
    # a probe before ready: one doubling past the largest size measured, planned as any prompt is (its rows, the
    # sliding-window pages it maps back). A served prompt: no size this launch has not measured. A probe's own
    # estimate of a larger window ran Gemma 4 26B out of memory twice: the line said 6,305 MiB for 32,768 rows,
    # and 28,672 rows mapped 2.5 GB of SWA pages back first, which the estimate did not count (12-02)
    return max(ALIGN, min(chunk, (2 if PROBING[0] else 1) * MEASURED["max_rows"]))
STATS = {"plans": 0, "last": None}
# what a request's own forward puts back on the GPU before its rows run, by name (bytes):
# a model that keeps its vision tower on the host between images registers it
#, and a request with images is planned with that
# much less room
ON_DEMAND = {}


def on_demand(name: str, nbytes: int) -> None:
    ON_DEMAND[name] = int(nbytes)


def _on_demand_for(req) -> int:
    if not ON_DEMAND:
        return 0
    mm = getattr(req, "multimodal_inputs", None)
    if mm is None or not getattr(mm, "mm_items", None):
        return 0
    return sum(ON_DEMAND.values())


# room kept free in a planned window (MiB); unset: the lend's own margin. The
# fitted cost already lies above every recorded forward (its envelope), so this
# is the second allowance, not the only one
_PLAN_MARGIN = os.environ.get("KT_PREFILL_PLAN_MARGIN_MB")


def _margin() -> int:
    if _PLAN_MARGIN not in (None, ""):
        base = int(float(_PLAN_MARGIN) * (1 << 20))
    else:
        from sglang.srt.layers.moe import kt_lend

        base = kt_lend.MARGIN
    try:
        from yuzuri.hooks import mamba_slot_offload

        base += int(mamba_slot_offload.promote_headroom_bytes())
    except Exception:
        pass
    return base


def _ready() -> bool:
    return ENABLED and (FREE > 0 or LIVE) and (bool(TABLE) if ONLINE else ROW > 0)


# KT_PREFILL_KV_LEND_FORCE=1: every window lends whatever the plan says (for checks
# such as KT_PREFILL_KV_LEND_VERIFY, which see only windows that lend)
FORCE_LOAN = os.environ.get("KT_PREFILL_KV_LEND_FORCE", "0") == "1"
NEED = {}  # rid -> the plan needs the KV loan (decided on the all-reduced free memory)
# rid -> the bytes the plan's chunk needs past the free memory (the loan's part), None when the loan is taken whole
# (a chunk past the measured one, whose cost is extrapolated)
SHORT = {}
PLAN = {}  # rid -> the chunk planned when the request was first taken
# rid -> the free memory the plan's chunk was fitted in (its cost, the margin, what comes back on demand), on the base
# _free_now reads; None where the cost is extrapolated. The hot lend's slots that stay through a window (kt_lend)
WANT = {}
ROWS_UP = set()  # rids whose prompt rows went to the card at their plan (host KV, kt_kv_vmm.prompt_rows)
# rid -> [bytes of its rows the plan set aside that the card could not take yet, later chunks left to try at]: the
# weights were resident when the prompt was planned and are out once its window is open
ROWS_LATER = {}
# rid -> (the bytes the plan's chunk was fitted to cost at the prompt's end, its carry, its logprob bytes a row): what
# each window's own chunk is sized in (_window_chunk). Not kept where the sliding-window pool's lent pages are in the
# cost (their room is set for the plan's chunk)
WIN = {}
WIN_BASE = {}  # rid -> (WANT, SHORT) as the plan set them: a window whose chunk costs more raises them by it
ISSUED = {}  # rid -> the largest chunk a window of the request was given (chunk_in_flight)
WIN_SAID = {}
# rid -> the longest sequence measured when the request was planned, where its end lay past it: the plan priced its
# chunk on a rise carried on from the forwards before, and is made again as forwards further along come in
AHEAD = {}


STEP = [ALIGN]  # the step the chunks even out in: the scheduler's page once a plan has read it


def _even(rem: int, n: int) -> int:
    """rem rows in n chunks of one size, in whole STEP rows."""
    return -(-math.ceil(rem / n) // STEP[0]) * STEP[0]


def _no_tail(c: int, rem: int) -> int:
    """c, or half of what is left when c would leave fewer rows than a streamed forward takes: that tail runs as a
    decode forward, with the weights back on the card and no room for its rows. Windows of their own sizes left 320
    of a 131K prompt's rows behind 5,056-row chunks, and they were written in host memory (Flash-Next NVFP4 on one
    card, 11-13). Never more rows than c."""
    if c < rem < c + max(ALIGN, _stream_from()):
        return min(c, _even(rem, 2))
    return c


def _want_over(rid, over: int) -> None:
    """What a window's chunk takes past the plan's: the lend frees it with the chunk's own (window_want,
    loan_bytes)."""
    b = WIN_BASE.setdefault(rid, (WANT.get(rid), SHORT.get(rid)))
    if b[0] is not None:
        WANT[rid] = int(b[0]) + int(over)
    if b[1] is not None:
        SHORT[rid] = int(b[1]) + int(over)


def _live_room(scheduler):
    """The room a window's chunk has as the card stands, None when it is not read (no scheduler, not in a window,
    KT_PREFILL_PLAN_LIVE=0). The same on every rank."""
    live = None
    if scheduler is not None and LIVE:
        from sglang.srt.layers.moe import kt_lend as _kl

        if _kl.STATE.get("phase") == "prefill":
            f = _free_now(scheduler)
            if f > 0:
                import torch

                from sglang.srt.layers.moe import kt_ledger

                # with what the hot slots that stayed through the window still give when a chunk wants it
                # (the lend takes them out on window_want): count all standing hot memory, matching chunk_for
                hot = int(_kl.hot_standing())
                f += _reduce(scheduler, [hot], low=True)[0]
                # less what the last chunks' forwards grew past the plan's word, the most over the ranks
                live = f - _margin() - _max_over_ranks(scheduler, kt_ledger.chunk_short(torch.cuda.current_device()))
    return live


def _last_rows(req, c: int, rem: int, done: int, w, scheduler) -> None:
    """A window that runs the plan's own chunk (the last of a prompt, or a cap at it): the rows its tokens bring to
    the card (host KV) are added to what the lend frees for the window. The plan's chunk was fitted with what the
    plan set aside for rows; a prompt prefilled beside its own cached copy used that up in its first windows, and
    its last one, 32,768 rows, had 518 MiB free for 664 MiB of rows while the hot slots that stood through the
    window held the rest: 19 chunks of rows were written in host memory, where attention runs at a quarter of
    the speed (Qwen3.5 on one card, 11-30).
    The chunk stays the plan's. Halved when the rows looked past the room, the last windows of 131K prompts fell
    to 3,136, 1,600 and 1,216 rows for rows that were counted at their bound, 631 to 799 MiB, where the windows
    before had brought 96 to 192 MiB (Flash-Next NVFP4 and GGUF on one card, 11-30)."""
    if HOST_KV_AFTER or _live_room(scheduler) is None:
        return
    try:
        from sglang.srt.layers.moe import kt_kv_vmm
    except ImportError:
        return
    need_of = getattr(kt_kv_vmm, "prompt_rows_need", None)
    if need_of is None:
        return
    need = _max_over_ranks(scheduler, need_of(min(c, rem), getattr(req, "prefix_indices", None)))
    bound = getattr(kt_kv_vmm, "prompt_rows_bound", None)
    if bound is not None:  # no more than the rows of this window's tokens (the need counts the card's first rows
        need = min(need, int(bound(min(c, rem))))  # up to them when the pages to come are not known)
    if need <= 0:
        return
    budget, carry, lpc = w
    _want_over(req.rid, max(0, int(carry + _own(c, done + min(c, rem), lpc) + need - budget)))


def _window_chunk(req, rem: int, done: int, cap: int, scheduler=None) -> int:
    """The chunk of one window of a planned request. The plan's chunk is the one that fits at the prompt's end, where
    a row costs most (the term a row a sequence token); a window nearer the start runs more rows in the same bytes.
    Equal chunks of the size the end allows ran a 131K prompt in 26 forwards of 5,120 rows, a row costing 423 KiB
    at the start and 857 KiB at the end (Flash-Next NVFP4 on one card, 11-12). Each window takes the most rows
    whose cost at its own end is within the bytes the plan fitted, evened over the chunks left at that size; never
    fewer than the plan's. Nothing live is read (the previous forward may still hold its activations): the same
    on every rank.
    The prompt's rows the card could not take at its plan (ROWS_LATER, host KV) come window by window, each
    window's own: what the plan set aside for them and no window has used yet is the window's to run rows in, less
    the most its own tokens' rows can take. Set aside whole and moved whole at the second chunk, a 131K prompt
    kept 2.37 GiB out of its windows for rows of pages it never wrote (sglang evicted the idle prompts as it went
    and gave it their pages, on the card already), and ran 43 chunks of 3,072 rows in a 6.8 GiB room (Flash-Next
    NVFP4 on one card, 11-13)."""
    rid = req.rid
    base = int(PLAN[rid])
    w = WIN.get(rid)
    e = ROWS_LATER.get(rid) if scheduler is not None else None
    if e:
        from sglang.srt.layers.moe import kt_kv_vmm, kt_lend

        if kt_lend.STATE.get("phase") != "prefill":
            e = None
    if w is None or cap <= base or rem <= base:
        c = _no_tail(min(cap, base), rem)
        if e:
            _rows_later(req, rem)
            e = None
        elif w is not None and scheduler is not None:
            _last_rows(req, c, rem, done, w, scheduler)
    else:
        budget, carry, lpc = w
        spare = int(e[0]) if e else 0
        bound = getattr(kt_kv_vmm, "prompt_rows_bound", None) if e else None
        # inside a window the room is read, not derived: the ledger's free memory on the base a forward's cost is
        # measured on, the least over the ranks, less the margin. The rows the prompt has written, what torch kept
        # from the earlier chunks and the rows still to come are in it as they stand. Derived from the plan (the
        # bytes its chunk was fitted to at the prompt's end, and what was left of the rows set aside), every window
        # of a 131K prompt ran the 6,912 rows that fit at its end while the card had 3.9 GiB unused at the first
        # chunk's peak and 1.4 GiB at the last (Flash-Next NVFP4 on one card, 11-29)
        live = _live_room(scheduler)
        limit = budget + spare if live is None else live

        def cost(x: int) -> float:
            return carry + _own(x, done + min(x, rem), lpc)

        # the rows the largest window would bring, the most over the ranks: a window holds back no more than that.
        # The bound of the tensors' shapes alone kept some 700 MiB out of every window for rows of 0 to 192 MiB
        # (the pages a prompt is given are mostly on the card already), and the later windows fell to the plan's
        # chunk (Flash-Next NVFP4 on one card, 11-13)
        prefix = getattr(req, "prefix_indices", None)
        need_of = getattr(kt_kv_vmm, "prompt_rows_need", lambda t, p=None: 0) if e else None
        if live is not None and not e and not HOST_KV_AFTER:
            # a room that was read has no row of this window in it, set aside or not: its tokens' rows come to
            # the card at its forward (kt_kv_vmm._rows_now) out of what the chunk leaves. A prompt prefilled
            # beside its own cached copy had 0.50 GiB set aside for rows that came to 2.4 GiB; with that used up
            # its last window took the whole room for a chunk of 32,768 rows, 518 MiB were left for 664 MiB of
            # rows, and 19 chunks of them were written in host memory (Qwen3.5 on one card, 11-30)
            try:
                from sglang.srt.layers.moe import kt_kv_vmm as _vmm

                need_of = getattr(_vmm, "prompt_rows_need", None)
                bound = getattr(_vmm, "prompt_rows_bound", None)
            except ImportError:
                need_of = None
        most = _max_over_ranks(scheduler, need_of(min(cap, rem), prefix)) if need_of is not None else 0

        def rows(x: int) -> int:
            r = min(most, int(bound(min(x, rem)))) if bound is not None else most
            return r if live is not None else min(spare, r)

        c = base
        while c + ALIGN <= cap and c < rem and cost(c + ALIGN) + rows(c + ALIGN) <= limit:
            c += ALIGN
        if live is not None and cost(c) > limit:
            # live room is smaller than the plan's base chunk itself (e.g. an extend's rows
            # moved spots before the window opened): shrink below base only when the smaller
            # chunk leaves room for the remaining prompt's KV rows (avoids a shrink feedback
            # loop when a prompt's total KV exceeds the card regardless of chunk size)
            c_try = c
            while c_try - ALIGN >= ALIGN and cost(c_try) > limit:
                c_try -= ALIGN
            n_try = max(1, math.ceil(rem / c_try))
            c_try = _no_tail(min(c_try, _even(rem, n_try)), rem)
            _need = need_of
            if _need is None:
                try:
                    from sglang.srt.layers.moe import kt_kv_vmm as _vmm

                    _need = getattr(_vmm, "prompt_rows_need", None)
                except ImportError:
                    _need = None
            rem_rows = _max_over_ranks(scheduler, _need(rem, prefix)) if _need is not None else 0
            if rem_rows <= limit - cost(c_try):
                c = c_try
        n = max(1, math.ceil(rem / c))
        even = _even(rem, n)
        floor = base if c >= base else ALIGN
        c = _no_tail(max(floor, min(c, even)), rem)
        if e:
            # this window's rows: the chunks of the pages its tokens are given that the card does not hold, the
            # most over the ranks, within what is left of the plan's share
            cap_c = int(bound(min(c, rem))) if bound is not None else spare
            need = max(0, min(spare, cap_c, _max_over_ranks(scheduler, need_of(min(c, rem), prefix))))
            while c - ALIGN >= base and cost(c) + need > limit:  # the chunk's own rows are more than `most`
                c -= ALIGN
            c = _no_tail(c, rem)
            if DEBUG == "1":
                print(f"[kt-plan] window rows for {str(rid)[:8]}: {need >> 20} MiB of {spare >> 20} MiB set aside "
                      f"(the largest window's {most >> 20}), chunk {c} against the plan's {base}, "
                      f"{max(0, int(cost(c) - budget)) >> 20} MiB past its cost", flush=True)
            if need > 0:
                getattr(kt_kv_vmm, "prompt_rows", lambda t, b, p=None: 0)(min(c, rem), need, prefix)
                e[0] = spare - need
                if e[0] <= 0:
                    ROWS_LATER.pop(rid, None)
        if live is not None:
            # the ledger keeps what was read and what the chunk was said to cost, and checks them when its forward
            # closes (kt_ledger.check_chunk)
            import torch

            from sglang.srt.layers.moe import kt_ledger

            kt_ledger.predict_chunk(torch.cuda.current_device(), live, cost(c), min(c, rem), done + min(c, rem))
        if DEBUG == "1" and live is not None:
            print(f"[kt-plan] window room for {str(rid)[:8]}: read {int(live) >> 20} MiB at {done} (the plan's "
                  f"{int(budget + spare) >> 20}), chunk {c} costs {int(cost(c)) >> 20}", flush=True)
        if e or live is not None:
            # the lend frees what the window runs in (window_want, loan_bytes): its chunk's cost past the plan's
            # and, in a room that was read, the rows its tokens bring (those set aside came at prompt_rows above)
            _want_over(rid, max(0, int(cost(c) + (rows(c) if live is not None and not e else 0) - budget)))
        if c != base and WIN_SAID.get(rid) != c:
            WIN_SAID[rid] = c
            print(f"[kt-prefill-plan] a window of {c} rows at {done} of {done + rem} tokens (the plan's chunk "
                  f"{base} is the one that fits at the end), {max(1, math.ceil(rem / c))} more at this size",
                  flush=True)
    ISSUED[rid] = max(int(ISSUED.get(rid, 0)), c)
    return c


def _rows_later(req, rem: int) -> None:
    """A later chunk of a prompt whose rows did not all fit at its plan: the rest come to the card now, in the
    window, within what the plan took out of the room for them. Decode's card had 2,099 MiB for the 2,921 MiB a 131K
    prompt's rows take; 122 of its 432 chunks stayed in host memory and 21 of its 22 forwards wrote there, with
    the weights out and the room set aside for them unused (Flash-Next NVFP4 on one card, 11-12). The same chunks
    try on every rank (host_in_flight exchanges counts); the weights' return sends back what decode cannot hold
    (kt_lend._check_room)."""
    from sglang.srt.layers.moe import kt_kv_vmm, kt_lend

    e = ROWS_LATER.get(req.rid)
    if not e or kt_lend.STATE.get("phase") != "prefill":
        return
    e[1] -= 1
    if e[1] <= 0:
        ROWS_LATER.pop(req.rid, None)
    getattr(kt_kv_vmm, "prompt_rows", lambda t, b, p=None: 0)(rem, e[0], getattr(req, "prefix_indices", None))


def _stream_from() -> int:
    from sglang.srt.layers.moe import kt_stream_threshold

    return kt_stream_threshold.get()


def chunk_in_flight(req, default: int) -> int:
    """sglang's chunk-cache SWA eviction under the overlap scheduler: the chunk still
    in flight when the next is scheduled is the one planned for this request, not
    the launch chunk (the cap); with the cap, pre_len - 36,864 left a 35K request
    holding every chunk's SWA until it ended."""
    if not ENABLED:
        return default
    rid = getattr(req, "rid", None)
    # the largest window the request was given: its windows differ in size (_window_chunk), and holding a chunk's
    # SWA longer than needed is the safe side
    return int(ISSUED.get(rid) or PLAN.get(rid, default) or default)


def needs_loan(fb) -> bool:
    """kt_kv_prefill_lend.lend: whether the window's requests were planned with the
    loan. The plan decided it from values every rank shares, so every rank lends
    or none does; a request the plan never saw is lent for."""
    if not _ready() or FORCE_LOAN:
        return True
    rids = getattr(fb, "rids", None) or []
    return not rids or any(NEED.get(r, True) for r in rids)


def loan_bytes(fb):
    """kt_kv_prefill_lend.lend: the bytes the window's requests were planned to borrow, the most over them; None
    when the loan is taken whole (no plan, a request the plan never saw, or a chunk whose cost is extrapolated).
    From values every rank shares, as needs_loan."""
    if not _ready() or FORCE_LOAN:
        return None
    rids = getattr(fb, "rids", None) or []
    if not rids:
        return None
    most = 0
    for r in rids:
        s = SHORT.get(r, None) if r in SHORT else None
        if s is None:
            return None
        most = max(most, int(s))
    return most


def window_want(fb):
    """kt_lend, at a window's start and before each of its chunks: the free memory the window's requests were
    planned in, the most over them; None when the plan cannot say (no plan, a request it never saw, a chunk whose
    cost is extrapolated): then every hot slot goes, as the loan is taken whole. From values every rank shares."""
    if not _ready() or FORCE_LOAN:
        return None
    rids = getattr(fb, "rids", None) or []
    if not rids:
        return None
    most = 0
    for r in rids:
        w = WANT.get(r)
        if w is None:
            return None
        most = max(most, int(w))
    return most


def _remaining(req):
    """(tokens to prefill, tokens already in the cache) for the request."""
    total = len(getattr(req, "origin_input_ids", None) or []) + len(getattr(req, "output_ids", None) or [])
    done = int(getattr(req, "prefix_len", 0) or 0)
    return max(0, total - done), done


def _free_now(scheduler) -> int:
    """Free memory a window would start with, the smallest over the TP ranks."""
    if not LIVE:
        return FREE
    import torch

    from sglang.srt.layers.moe import kt_lend

    # the ledger's free memory alone: in decode at the next window's start, in a window for its chunks. What
    # earlier windows kept in the scratch is mapped by then and not in it, as it is not in a forward's cost; a
    # size measured over more than is kept now costs the difference more (OVER). The decode-to-window step, the
    # in-window reading and the hot lend's spare are the ledger's holders. Before a window start has been measured:
    # the constant (FREE)
    from sglang.srt.layers.moe import kt_ledger

    led = kt_ledger.window_free(torch.cuda.current_device())
    mine = -1 if led is None else max(0, int(led))
    t = torch.tensor([mine], dtype=torch.int64)
    group = getattr(scheduler, "tp_cpu_group", None)
    if group is not None and torch.distributed.is_initialized():
        # every rank reaches this call under the same conditions (the queue and
        # the allocator are the same on every rank); a rank without a measured
        # step sends -1 and all of them fall back to the constant
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group)
    v = int(t.item())
    return v if v >= 0 else FREE


def _max_over_ranks(scheduler, v: int) -> int:
    """v reduced by MAX over the TP ranks (the scheduler's CPU group), as _free_now reduces the free memory."""
    import torch

    t = torch.tensor([int(v)], dtype=torch.int64)
    group = getattr(scheduler, "tp_cpu_group", None)
    if group is not None and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=group)
    return int(t.item())


def rid_ahead(rid, rem: int) -> bool:
    """Whether a planned request is planned again at this chunk: its plan priced the prompt's end past every forward
    measured, forwards further along have come in since, and more than one chunk is left. A 131K prompt after a
    65K one was planned from three 16,384-row forwards up to sequence 49,152, whose rise carried on to 131,072 made
    a 1,024-row chunk cost 10.3 GiB: 43 chunks of 3,072 rows, 192 s against 63 s. The fourth forward, at 65,536,
    came in after the plan and grew less than the third (V4.1 on two cards, 11-20)."""
    at = AHEAD.get(rid)
    if at is None or rem <= int(PLAN.get(rid, 0)) or longest() <= at:
        return False
    AHEAD[rid] = longest()
    return True


def chunk_for(scheduler, chunk: int) -> int:
    """Scheduler.get_new_batch_prefill: the chunk for the batch it is about to make."""
    from sglang.srt.layers.moe import kt_kv_prefill_lend

    getattr(kt_kv_prefill_lend, "bind_tree", lambda s: None)(scheduler)
    if DEBUG == "2":
        q = getattr(scheduler, "waiting_queue", None)
        print(f"[kt-plan] chunk_for({chunk}): chunked {scheduler.chunked_req is not None}, queue {type(q).__name__} "
              f"of {len(q) if q is not None else None}, ready {_ready()}, windows {MEASURED['windows']}, row {ROW}",
              flush=True)
    if not chunk or chunk <= 0:
        return chunk
    # the first window reaches the planner before anything is measured
    if not ENABLED or not (ONLINE or _ready()):
        return chunk
    # the forward that ran last is measured before the plan reads the table. It closes at the next forward's start
    # otherwise, after this plan: a launch's calibration planned its 65,536-token prompt without the 16,384-row
    # forward at sequence 32,768 that had just run, 850 MiB under what that forward cost (11-22)
    from sglang.srt.layers.moe import kt_lend as _lend

    if _lend.STATE.get("fw") is not None and _lend.STATE.get("phase") == "prefill":
        import torch

        torch.cuda.synchronize(_lend.STATE["device"])
        _lend._fw_close()
    req = scheduler.chunked_req
    if req is None:
        q = scheduler.waiting_queue
        req = q[0] if q else None
    if req is None:
        return chunk
    if req is not scheduler.chunked_req:
        _seed_fake_prefix(scheduler, req)
        # a queued request: the prefix the radix cache already holds is not work
        # (the same read-only match the scheduling policy makes; the adder
        # matches again when it takes the request)
        try:
            from sglang.srt.mem_cache.common import match_kv_cache

            # under the bound the adder's own match has (Req.init_next_round_input): a prompt the cache holds whole
            # still prefills its last token, and a cache that resumes only where it saved a state (a recurrent
            # layer's checkpoints) then resumes a chunk back. Unbounded, a repeated 131K prompt read as nothing to
            # prefill, went unplanned, and its 13,312 rows were written in host memory (11-12)
            ids = req.origin_input_ids + req.output_ids
            bound = getattr(req, "_compute_max_prefix_len", None)
            match_kv_cache(req, scheduler.tree_cache, ids, max_prefix_len=bound(len(ids)) if bound else None)
        except Exception as e:
            _say_once("prefill plan: the cached prefix of a waiting request was not matched", e)
    rem, done = _remaining(req)
    if DEBUG == "1" and (rem > 2048 or done > 2048):
        print(f"[kt-plan] chunk_for {str(req.rid)[:8]}: {'a later chunk' if req is scheduler.chunked_req else 'queued'}"
              f", {rem} to prefill after {done}, planned {req.rid in PLAN}, rows up {req.rid in ROWS_UP}, "
              f"stream from {_stream_from()}", flush=True)
    if req is not scheduler.chunked_req:
        # no SWA bound until this request is planned (a chunked one keeps its plan's)
        getattr(kt_kv_prefill_lend, "swa_room", lambda t, w="": None)(None)
    if rem <= 0:
        return chunk
    if ONLINE:
        _carry_in(scheduler)
        _sync(scheduler)  # same on every rank
        # what the scratch holds now, the least over the ranks: a size measured over more costs the difference more
        k = _reduce(scheduler, [int(_lend.STATE.get("scratch_kept", 0) or 0)], low=True)[0]
        if k != KEPT[0]:
            KEPT[0] = k
            _CURVE.clear()
    probe = _probe_rows(req)
    if probe > 0:
        return max(ALIGN, min(chunk, probe))
    PROBING[0] = str(getattr(req, "rid", "") or "").startswith("kt-probe-up")
    if ONLINE and not TABLE:
        # no plain forward measured yet (none at all, or only ones with input logprobs): the lend's own chunk
        blind = min(chunk, SAFE) if SAFE > 0 else chunk
        if DEBUG == "1":
            print(f"[kt-plan] first window allowed {blind} rows unmeasured", flush=True)
        return blind
    if not _ready():
        return chunk
    capped_at = online_cap(chunk)
    ahead = _lp_ahead(req)
    if ahead > 0:
        capped_at = max(ALIGN, min(capped_at, ahead))  # plain chunks, up to the first row whose logprob is read
    elif ahead == 0:
        capped_at = _lp_cap(capped_at)
    capped_at = _node_cap(scheduler, capped_at)
    capped = capped_at < chunk
    chunk = capped_at
    if req is scheduler.chunked_req and req.rid in PLAN and CAPPED.get(req.rid) != PLAN[req.rid]:
        # a later chunk keeps the request's plan: with the overlap scheduler this
        # runs while the previous chunk's forward still holds its activations, so
        # the live free memory would be low by them. Not where its chunks begin to read input logprobs: the
        # plan priced plain ones
        flip = ahead == 0 and not LPK.get(req.rid, False)
        again = flip or rid_ahead(req.rid, rem)
        if not again:
            return _window_chunk(req, rem, done, chunk, scheduler)
    else:
        again = flip = False
    from sglang.srt.layers.moe import kt_kv_prefill_lend

    free = _free_now(scheduler)
    if free <= 0 and DEBUG == "1":
        print(f"[kt-plan] chunk_for {str(req.rid)[:8]}: no free memory read ({free}), unplanned", flush=True)
    if free <= 0:
        return min(chunk, SAFE) if SAFE > 0 else chunk
    # in a window the loan is out already, in its free memory
    from sglang.srt.layers.moe import kt_lend

    # (a hot lend standing through the window gives its slots to a chunk that needs them: kt_lend._hot_topup)
    loan = (-_max_over_ranks(scheduler, -kt_lend.hot_standing()) if kt_lend.STATE.get("phase") == "prefill"
            else kt_kv_prefill_lend.loan_estimate(scheduler, rem))
    back = _on_demand_for(req)
    room = free + loan - _margin() - back
    if req is not scheduler.chunked_req and kt_lend.STATE.get("phase") == "prefill":
        # a prompt that comes into an open window: the pages the window lent come back mapped for it
        room -= _max_over_ranks(scheduler, getattr(kt_kv_prefill_lend, "window_back", lambda rem: 0)(rem))
    # a new prompt's KV rows the card does not hold yet (host KV) come out of the room before its chunk is chosen:
    # moved after it from what the chunk left, a 131K prompt found the room spent and wrote its KV past the card's
    # 145,555 rows in host memory (Gemma 4, 258 s against 56 s, 11-09). The largest need over the ranks, so every
    # rank plans one chunk; never more than leaves the smallest chunk its cost
    kv_need = idle = kv_later = 0
    new_prompt = (req is not scheduler.chunked_req and req.rid not in ROWS_UP
                  and rem >= _stream_from())  # a forward of exactly that many rows streams (kt_lend._streamed)
    if new_prompt and not HOST_KV_AFTER:
        from sglang.srt.layers.moe import kt_kv_vmm

        kv_need = kv_asked = _max_over_ranks(scheduler, getattr(kt_kv_vmm, "prompt_rows_need", lambda t, p=None: 0)(
            rem, getattr(req, "prefix_indices", None)))
        # what the rows of prompts no request reads give back as these come in (the least over the ranks)
        idle = max(0, -_max_over_ranks(scheduler, -getattr(kt_kv_vmm, "prompt_rows_idle", lambda: 0)()))
        kv_need = max(0, min(kv_need, int(room + idle - _own(ALIGN, done + rem, _lp_cost(req)))))
        if DEBUG == "1":
            print(f"[kt-plan] rows for {req.rid[:8]}: asked {kv_asked >> 20} MiB, room {int(room) >> 20} MiB = free "
                  f"{int(free) >> 20} + loan {int(loan) >> 20} - margin {_margin() >> 20} - on demand {int(back) >> 20}"
                  f", smallest chunk {int(_own(ALIGN, done + rem, _lp_cost(req))) >> 20}, dec_free "
                  f"{int(kt_lend.STATE.get('dec_free', 0) or 0) >> 20}, rows in window "
                  f"{int(kt_lend.STATE.get('rows_in_window', 0) or 0) >> 20}", flush=True)
        if kv_need and kt_lend.STATE.get("phase") == "prefill":
            # inside a window the free memory has the lent weights in it: rows moved now must still fit decode's
            # memory when they come back (decode's free memory at the window's start, less what earlier prompts of
            # this window took), or the window cannot close (V4-Flash-Vision stopped there at 131K, 11-09)
            # (the hot slots that stayed through the window give theirs at its end: kt_lend._check_room)
            left = int(kt_lend.STATE.get("dec_free", 0) or 0) + kt_lend.hot_standing() - kt_kv_vmm.margin_standing() - int(
                kt_lend.STATE.get("rows_in_window", 0) or 0)
            kv_need = max(0, min(kv_need, -_max_over_ranks(scheduler, -left) + idle))
        elif kv_need:
            # in decode the rows go to the card as it stands, its weights resident: what it does not take stays
            # set aside in the window's room and comes at the prompt's next chunks (_rows_later)
            now = max(0, min(kv_need, -_max_over_ranks(scheduler, -kt_kv_vmm.prompt_rows_room()) + idle))
            kv_later, kv_need = kv_need - now, now
        room -= max(0, kv_need - idle) + kv_later
    # the sliding-window pool's lent pages a request's chunks map back
    # (KT_PREFILL_SWA_LEND): nothing up to the mapped free ones, then a token's SWA
    # bytes a row, for every row the request may hold at once
    swa = getattr(kt_kv_prefill_lend, "swa_terms", lambda: None)()
    if swa is not None and len(swa) < 4:
        swa = tuple(swa) + (1,)

    def swa_cost(c: int) -> int:
        if swa is None:
            return 0
        # one chunk holds its own rows; with more, the chunks held at once (swa[3]:
        # two under the overlap scheduler, whose next chunk is allocated before the
        # last one's slots are freed). Not the whole remaining prompt: a 512K prompt
        # in 2,048-row chunks held 6% of a 77K-token pool throughout (2.25 chunks),
        # 7,168-row chunks 19% (2.04), 18,432-row 46% (1.92) (10-18), while charging
        # the remaining prompt planned 11.5 GB and kept a 512K prefill at 2,048 rows.
        need = c if rem <= c else c * max(1, int(swa[3]))
        return 0 if need <= swa[0] else int((need - swa[0]) * swa[1] + swa[2])

    lpc = _lp_cost(req)

    def fits(c: int, n: int) -> bool:
        """The last chunk ends at the longest sequence and, when there is more than
        one, carries what the earlier ones left: it is the one that must fit."""
        return (CARRY if n > 1 else 0) + _own(c, done + rem, lpc) + swa_cost(c) <= room

    # the chunks even out in the scheduler's own step (a page of the pool; it cuts a chunk to whole pages), not in
    # ALIGN steps: 35,000 in two is 17,536 rows, not 18,432. Check fits() on that evened size directly so rounding up
    # to ALIGN does not reject a smaller chunk count whose evened chunks fit the room (including all hot memory).
    STEP[0] = max(1, int(getattr(scheduler, "page_size", 0) or getattr(getattr(scheduler, "tree_cache", None),
                                                                        "page_size", 0) or 1))
    # the fewest chunks whose equal size fits
    # over the launch chunk by up to TAIL_STEPS aligned steps when that spares a chunk (a
    # chunk of the streamed prefill sweeps every expert once; a tail chunk pays the same)
    slack = chunk + ALIGN * TAIL_STEPS
    for n in range(1, 257):
        c = max(ALIGN, _even(rem, n) if n > 1 else -(-rem // ALIGN) * ALIGN)
        if not TAIL_STEPS:
            c = min(chunk, c)
        elif c > slack:
            continue
        elif c > chunk and math.ceil(rem / chunk) <= n:
            c = chunk  # over the launch chunk without sparing a chunk: the launch chunk
        if fits(c, n) or c <= ALIGN:
            break
    else:
        if TAIL_STEPS:
            c = min(chunk, ALIGN)
    n = max(1, math.ceil(rem / c))  # the launch chunk may cap it (V4.1's SWA pool)
    if n > 1:
        c = min(c, _even(rem, n))
    if again and flip:
        print(f"[kt-prefill-plan] {rem} tokens left of a prompt planned in chunks of {PLAN[req.rid]}: its chunks "
              f"read input logprobs from here, planned again", flush=True)
    elif again:
        # only a larger chunk replaces the plan's: the plan was the careful one
        if c <= PLAN[req.rid]:
            return _window_chunk(req, rem, done, chunk, scheduler)
        print(f"[kt-prefill-plan] {rem} tokens left of a prompt planned in chunks of {PLAN[req.rid]}: forwards "
              f"measured to sequence {longest()} since, planned again", flush=True)
    kv_asked_after = None
    if new_prompt and HOST_KV_AFTER:
        from sglang.srt.layers.moe import kt_kv_vmm

        kv_asked_after = _max_over_ranks(scheduler, getattr(kt_kv_vmm, "prompt_rows_need", lambda t, p=None: 0)(
            rem, getattr(req, "prefix_indices", None)))
        idle = max(0, -_max_over_ranks(scheduler, -getattr(kt_kv_vmm, "prompt_rows_idle", lambda: 0)()))
        kv_net = max(0, kv_asked_after - idle)
        own_cost = (CARRY if n > 1 else 0) + _own(c, done + rem, lpc) + swa_cost(c)
        if not PROBING[0] and kt_lend.STATE.get("phase") != "prefill" and c > 16384 and kv_net > max(0, int(room - own_cost)):
            # Adding 1..max(3, n//2) chunks while keeping chunk >= 16384 fits prompt KV on GPU
            # to avoid HOST ROWS IN A PREFILL (6-11x prefill slowdown on large chunks) without
            # shrinking calibration / 35K / 131K chunks below 16384 where MoE sweep cost dominates (7ed201e).
            max_n = min(256, n + max(3, n // 2))
            for n_try in range(n + 1, max_n + 1):
                c_try = min(chunk, max(ALIGN, _even(rem, n_try)))
                if c_try >= c or c_try < 16384:
                    continue
                own_try = (CARRY if n_try > 1 else 0) + _own(c_try, done + rem, lpc) + swa_cost(c_try)
                if own_try + kv_net <= room:
                    c, n = c_try, n_try
                    break
    if swa is not None and swa[1] > 0:
        # the SWA tokens the room holds past the chunk's own cost, at least the chunk's rows
        # held at once plus the window and two pages (sglang's need for it)
        own = (CARRY if n > 1 else 0) + _own(c, done + rem, lpc)
        held = c if rem <= c else c * max(1, int(swa[3]))
        win = int(getattr(getattr(scheduler, "tree_cache", None), "sliding_window_size", 0) or 0)
        ps = int(getattr(kt_kv_prefill_lend, "SWA", {}).get("ps", 1) or 1)
        tokens = max(0, swa[0]) + int(max(0, room - own - swa[2]) // swa[1])
        kt_kv_prefill_lend.swa_room(max(tokens, held + win + 2 * ps), f"{rem} tokens in chunks of {c}")
    if new_prompt:
        # the prompt's rows to the card in what the room set aside for them, before the chunk runs (the free memory
        # the loan test below reads is less by them, the same on every rank)
        from sglang.srt.layers.moe import kt_kv_vmm

        if HOST_KV_AFTER:
            # chunk was sized on the layers' own cost (plus bounded +<=50% chunks if needed to fit prompt KV)
            own_cost = (CARRY if n > 1 else 0) + _own(c, done + rem, lpc) + swa_cost(c)
            kv_budget = max(0, int(room - own_cost))
            kv_need = (kv_asked_after if kv_asked_after is not None else
                       _max_over_ranks(scheduler, getattr(kt_kv_vmm, "prompt_rows_need", lambda t, p=None: 0)(
                           rem, getattr(req, "prefix_indices", None))))
            in_pf = kt_lend.STATE.get("phase") == "prefill"
            kv_need = max(0, min(kv_need, kv_budget + (0 if in_pf else idle)))
            if kv_need and kt_lend.STATE.get("phase") == "prefill":
                left = int(kt_lend.STATE.get("dec_free", 0) or 0) + kt_lend.hot_standing() - kt_kv_vmm.margin_standing() - int(
                    kt_lend.STATE.get("rows_in_window", 0) or 0)
                kv_need = max(0, min(kv_need, -_max_over_ranks(scheduler, -left) + idle))
            elif kv_need:
                now = max(0, min(kv_need, -_max_over_ranks(scheduler, -kt_kv_vmm.prompt_rows_room()) + idle))
                kv_later, kv_need = kv_need - now, now
        ROWS_UP.add(req.rid)
        if kv_later > 0 and n > 1:
            ROWS_LATER[req.rid] = [kv_later, 2]
            free -= kv_later
        if DEBUG == "1":
            print(f"[kt-plan] rows for {req.rid[:8]}: phase {kt_lend.STATE.get('phase')}, rem {rem}, "
                  f"set aside {kv_need >> 20} MiB, chunk {c}", flush=True)
        if kv_need > 0:
            getattr(kt_kv_vmm, "prompt_rows", lambda t, b, p=None: 0)(
                rem, kv_need, getattr(req, "prefix_indices", None))
            free -= max(0, kv_need - idle)
            if kt_lend.STATE.get("phase") == "prefill":
                kt_lend.STATE["rows_in_window"] = (int(kt_lend.STATE.get("rows_in_window", 0) or 0)
                                                   + max(0, kv_need - idle))
    if len(NEED) > 4096:
        NEED.clear()
        SHORT.clear()
        PLAN.clear()
        WANT.clear()
        CAPPED.clear()
        ROWS_UP.clear()
        ROWS_LATER.clear()
        WIN.clear()
        WIN_BASE.clear()
        ISSUED.clear()
        WIN_SAID.clear()
        AHEAD.clear()
        LPK.clear()
    PLAN[req.rid] = c
    LPK[req.rid] = ahead == 0
    if done + rem > longest():
        AHEAD[req.rid] = longest()
    else:
        AHEAD.pop(req.rid, None)
    if not again:
        ISSUED.pop(req.rid, None)
    WIN_BASE.pop(req.rid, None)
    WIN_SAID.pop(req.rid, None)
    if swa is None and n > 1:
        WIN[req.rid] = (CARRY + _own(c, done + rem, lpc), CARRY, lpc)
    else:
        WIN.pop(req.rid, None)
    if capped and c >= chunk:
        CAPPED[req.rid] = c
    else:
        CAPPED.pop(req.rid, None)
    # the loan when the estimate needs it, and always past the lend's own chunk:
    # there the estimate is extrapolated, and lending costs a few tens of ms
    short = (CARRY if n > 1 else 0) + _own(c, done + rem, lpc) + swa_cost(c) + _margin() + back - free
    # past the largest window measured the cost is extrapolated: the loan is taken whole there (before anything is
    # measured, past the lend's own chunk)
    measured = int(MEASURED.get("max_rows", 0) or 0) if ONLINE else 0
    extrapolated = c > measured if measured > 0 else (SAFE > 0 and c > SAFE)
    NEED[req.rid] = short > 0 or extrapolated
    # what the window borrows: the shortfall, or the whole loan where the cost is extrapolated
    SHORT[req.rid] = None if extrapolated else max(0, int(short))
    WANT[req.rid] = None if extrapolated else int(short + free)
    STATS["plans"] += 1
    plan = (rem, n, c, back)
    if plan != STATS["last"]:
        STATS["last"] = plan
        print(f"[kt-prefill-plan] {rem} tokens to prefill after {done} cached: {n} chunk(s) of {c} "
              f"(free {free >> 20} MiB + loan {loan >> 20} MiB, {int(_own(c, done + rem, lpc)) >> 20} MiB a chunk "
              f"at the prompt's end, {len(TABLE)} sizes measured up to {MEASURED['max_rows']} rows, "
              f"carry {CARRY >> 20} MiB, "
              f"SWA mapped back {swa_cost(c) >> 20} MiB"
              + (f", {back >> 20} MiB back on the GPU for the images ({', '.join(ON_DEMAND)})" if back else "")
              + f", cap {chunk})", flush=True)
    return _window_chunk(req, rem, done, max(chunk, c))
