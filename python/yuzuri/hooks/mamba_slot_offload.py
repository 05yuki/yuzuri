"""KT_MAMBA_SLOT_OFFLOAD=1: keep unused multi-request MambaPool slots in host RAM via kt_kv_vmm.

When --max-running-requests > 1, SGLang allocates Mamba/GDN state tensors (conv, temporal) for all
N requests' slots up front (up to ~2.7 GiB per card) inside the kv_cache VMM region. During
single-request traffic only a few active slots are needed, while RadixCache may still snapshot
completed prefixes into higher slot indices.

This hook:
1. Moves all 2 MiB-aligned tail chunks above KT_MAMBA_BASE_SLOTS (default 8) to pinned NUMA host
   RAM right after MambaPool.__init__. Because CUDA VMM keeps the exact same GPU virtual address
   mapped with device read/write access, RadixCache clear_slots / copy_from / load_cpu_copy on
   tail slots operate directly in host RAM with 0 MiB of VRAM promoted.
2. Hooks ModelRunner._forward_raw to reconcile only the active batch's tail slots at extend/prefill
   (and when decode batch_size drops while tail chunks are on GPU): idle tail chunks are demoted
   back to host RAM first (preserving their RadixCache state), and only the 2 MiB chunks touched by
   currently active tail slots are promoted to GPU VRAM.
"""
from __future__ import annotations

import os
import weakref

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/mem_cache/memory_pool.py", "srt/model_executor/model_runner.py"]

_POOLS: list[weakref.ref] = []


def _enabled() -> bool:
    return os.environ.get("KT_MAMBA_SLOT_OFFLOAD", "1") == "1"


def _base_slots() -> int:
    try:
        return max(1, int(os.environ.get("KT_MAMBA_BASE_SLOTS", "8") or "8"))
    except ValueError:
        return 8


def _get_vmm():
    try:
        from sglang.srt.layers.moe import kt_kv_vmm

        if getattr(kt_kv_vmm, "ENABLED", False):
            return kt_kv_vmm
    except Exception:
        pass
    return None


def _ensure_vram_for_promote(need_bytes: int) -> None:
    """Borrow standing hot-lend slots if free VRAM is short of need_bytes + 512 MiB.

    All TP ranks participate unconditionally in _over_ranks even when need_bytes == 0 or lent == 0.
    """
    try:
        import torch
        from sglang.srt.layers.moe import kt_kv_hot_lend as h
    except Exception:
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    if not getattr(h, "LAYERS", None):
        return
    lent = int(h.STATE.get("lent_slots", 0) or 0)
    margin = 768 << 20
    n = 0
    if need_bytes > 0 and lent > 0:
        try:
            free = int(torch.cuda.mem_get_info(torch.cuda.current_device())[0])
            lack = (need_bytes + margin) - free
            if lack > 0:
                n = min(lent, h.slots_for(lack))
        except Exception:
            n = 0
    if h._world() > 1:
        n = h._over_ranks([n], torch.distributed.ReduceOp.MAX)[0]
    n = min(lent, int(n))
    if n <= 0:
        return
    if n >= lent:
        try:
            from sglang.srt.layers.moe import kt_kv_prefill_lend as kpl

            if kpl.STATE.get("lent") is not None and kpl.STATE.get("owner") == "hot":
                kpl.hot_release("mamba slot promote")
                return
        except Exception:
            pass
        h.release("mamba slot promote")
    else:
        h.shrink(0, "mamba slot promote", slots=n)
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _iter_pool_tensors(pool):
    cache = getattr(pool, "mamba_cache", None)
    if cache is None:
        return
    temporal = getattr(cache, "temporal", None)
    if temporal is not None and getattr(temporal, "ndim", 0) >= 2 and temporal.numel() > 0:
        yield temporal
    for conv in (getattr(cache, "conv", None) or ()):
        if conv is not None and getattr(conv, "ndim", 0) >= 2 and conv.numel() > 0:
            yield conv


def _tensor_spec(tensor, keep_slots: int, gran: int):
    """Return geometry dict for 2 MiB-aligned tail chunks above keep_slots, or None."""
    if gran <= 0 or tensor.ndim < 2:
        return None
    num_layers = int(tensor.shape[0])
    num_slots = int(tensor.shape[1])
    if num_slots <= keep_slots + 1:
        return None
    elem = int(tensor.element_size())
    layer_stride = int(tensor.stride(0)) * elem
    slot_stride = int(tensor.stride(1)) * elem
    if slot_stride <= 0 or layer_stride < num_slots * slot_stride:
        return None
    keep_bytes = (((keep_slots + 1) * slot_stride) + gran - 1) // gran * gran
    end_bytes = (num_slots * slot_stride) // gran * gran
    if end_bytes <= keep_bytes:
        return None
    return {
        "tensor": tensor,
        "num_layers": num_layers,
        "num_slots": num_slots,
        "layer_stride": layer_stride,
        "slot_stride": slot_stride,
        "keep_bytes": keep_bytes,
        "end_bytes": end_bytes,
        "gran": gran,
    }


def _tail_ranges(tensor, keep_slots: int, gran: int):
    """Return list of (byte_offset, byte_len) for 2 MiB-aligned tail ranges above keep_slots."""
    spec = _tensor_spec(tensor, keep_slots, gran)
    if spec is None:
        return []
    span = spec["end_bytes"] - spec["keep_bytes"]
    return [
        (layer * spec["layer_stride"] + spec["keep_bytes"], span)
        for layer in range(spec["num_layers"])
    ]


def _chunks_for_slots(spec: dict, slots: set[int]) -> set[int]:
    """Return exact tensor-absolute gran-aligned byte offsets within the tail region touched by slots."""
    if not slots:
        return set()
    gran = spec["gran"]
    slot_stride = spec["slot_stride"]
    keep_bytes = spec["keep_bytes"]
    end_bytes = spec["end_bytes"]
    num_slots = spec["num_slots"]
    num_layers = spec["num_layers"]
    layer_stride = spec["layer_stride"]

    valid_slots = [s for s in slots if 0 <= s < num_slots]
    if not valid_slots:
        return set()
    out: set[int] = set()
    for layer in range(num_layers):
        base = layer * layer_stride
        tail_lo = ((base + keep_bytes + gran - 1) // gran) * gran
        tail_hi = ((base + end_bytes) // gran) * gran
        if tail_hi <= tail_lo:
            continue
        for s in valid_slots:
            ab0 = base + s * slot_stride
            ab1 = base + (s + 1) * slot_stride
            if ab1 <= tail_lo or ab0 >= tail_hi:
                continue
            c0 = max(tail_lo, (ab0 // gran) * gran)
            c1 = min(tail_hi, ((ab1 + gran - 1) // gran) * gran)
            for c in range(c0, c1, gran):
                out.add(c)
    return out


def _coalesce_chunks(offsets: set[int], gran: int) -> list[tuple[int, int]]:
    """Coalesce sorted gran-aligned chunk byte offsets into contiguous (off, length) spans."""
    if not offsets:
        return []
    s = sorted(offsets)
    spans: list[tuple[int, int]] = []
    start = s[0]
    end = start + gran
    for off in s[1:]:
        if off == end:
            end += gran
        else:
            spans.append((start, end - start))
            start = off
            end = off + gran
    spans.append((start, end - start))
    return spans


def _place_ranges(vmm, tensor_ranges, dev_flag: int) -> tuple[int, bool]:
    import ctypes

    lib = vmm._load()
    moved = 0
    ok = True
    for tensor, ranges in tensor_ranges:
        ptr = ctypes.c_void_p(int(tensor.data_ptr()))
        for off, length in ranges:
            n = int(lib.kv_vmm_place_range(ptr, ctypes.c_size_t(off), ctypes.c_size_t(length), int(dev_flag)))
            if n < 0:
                ok = False
            elif n > 0:
                moved += n
    return moved, ok


def _place_chunk_map(vmm, specs: list[dict], chunk_map: dict[int, set[int]], dev_flag: int) -> tuple[int, dict[int, set[int]], bool]:
    """Place gran-aligned chunks per tensor index; return (moved_bytes, succeeded_chunks, all_ok)."""
    import ctypes

    lib = vmm._load()
    moved = 0
    ok = True
    succeeded: dict[int, set[int]] = {}
    for ti, offs in chunk_map.items():
        if not offs:
            continue
        spec = specs[ti]
        gran = spec["gran"]
        ptr = ctypes.c_void_p(int(spec["tensor"].data_ptr()))
        done_set: set[int] = set()
        for start, length in _coalesce_chunks(offs, gran):
            n = int(lib.kv_vmm_place_range(ptr, ctypes.c_size_t(start), ctypes.c_size_t(length), int(dev_flag)))
            if n < 0:
                ok = False
            else:
                moved += n
                for c in range(start, start + length, gran):
                    done_set.add(c)
        if done_set:
            succeeded[ti] = done_set
    return moved, succeeded, ok


def _extract_slot_set(indices) -> set[int]:
    if indices is None:
        return set()
    try:
        if hasattr(indices, "numel"):
            if indices.numel() == 0:
                return set()
            return {int(x) for x in indices.detach().cpu().reshape(-1).tolist() if int(x) >= 0}
        return {int(x) for x in indices if int(x) >= 0}
    except Exception:
        return set()


def _reconcile_slots(pool, active_slots: set[int]) -> None:
    """Demote idle tail chunks back to host RAM, then promote only active tail chunks to GPU."""
    if not getattr(pool, "_kt_mamba_offloaded", False):
        return
    specs = getattr(pool, "_kt_mamba_specs", None) or []
    if not specs:
        return
    vmm = _get_vmm()
    if vmm is None:
        return

    keep = int(getattr(pool, "_kt_mamba_keep_slots", 0) or 0)
    tail_slots = {s for s in active_slots if s > keep}
    gpu_chunks: dict[int, set[int]] = getattr(pool, "_kt_mamba_gpu_chunks", None)
    if gpu_chunks is None:
        gpu_chunks = {ti: set() for ti in range(len(specs))}
        pool._kt_mamba_gpu_chunks = gpu_chunks

    needed: dict[int, set[int]] = {}
    to_demote: dict[int, set[int]] = {}
    to_promote: dict[int, set[int]] = {}
    for ti, spec in enumerate(specs):
        cur = gpu_chunks.setdefault(ti, set())
        want = _chunks_for_slots(spec, tail_slots)
        needed[ti] = want
        dem = cur - want
        pro = want - cur
        if dem:
            to_demote[ti] = dem
        if pro:
            to_promote[ti] = pro

    if not to_demote and not to_promote:
        return

    try:
        import torch

        torch.cuda.synchronize()
    except Exception:
        pass

    # 1. Demote idle tail chunks back to host RAM first so their VRAM is freed before any promote.
    if to_demote:
        moved_out, dem_done, _ok_dem = _place_chunk_map(vmm, specs, to_demote, 0)
        for ti, done_set in dem_done.items():
            gpu_chunks[ti] -= done_set
        if moved_out > 0:
            pool._kt_mamba_offloaded_bytes = int(getattr(pool, "_kt_mamba_offloaded_bytes", 0)) + moved_out
            print(
                f"[yuzuri] demoted idle mamba tail slots to host RAM ({moved_out >> 20} MiB freed)",
                flush=True,
            )

    # 2. Promote only the chunks touched by currently active tail slots.
    if to_promote:
        need_bytes = sum(len(offs) * specs[ti]["gran"] for ti, offs in to_promote.items())
        _ensure_vram_for_promote(need_bytes)
        try:
            import torch

            torch.cuda.synchronize()
        except Exception:
            pass
        moved_in, pro_done, ok_pro = _place_chunk_map(vmm, specs, to_promote, 1)
        for ti, done_set in pro_done.items():
            gpu_chunks[ti] |= done_set
        if moved_in > 0:
            pool._kt_mamba_offloaded_bytes = max(
                0, int(getattr(pool, "_kt_mamba_offloaded_bytes", 0)) - moved_in
            )
            if ok_pro:
                print(
                    f"[yuzuri] promoted active mamba tail slots {sorted(tail_slots)} to GPU ({moved_in >> 20} MiB)",
                    flush=True,
                )
            else:
                print(
                    f"[yuzuri] warning: partial mamba tail slot promote ({moved_in >> 20} MiB moved)",
                    flush=True,
                )


def _active_physical_slots(model_runner, forward_batch) -> set[int] | None:
    """Extract active physical Mamba slot indices for forward_batch, or None if unavailable."""
    req_pool = getattr(model_runner, "req_to_token_pool", None)
    if req_pool is None:
        return None
    if not getattr(req_pool, "holds_state_slots", True):
        return None
    get_idx = getattr(req_pool, "get_mamba_indices", None)
    req_indices = getattr(forward_batch, "req_pool_indices", None)
    if get_idx is None or req_indices is None:
        return None
    try:
        logical = get_idx(req_indices)
    except Exception:
        return None

    state_ids = None
    runner_ids = getattr(model_runner, "runner_ids", None)
    sub_pool = getattr(req_pool, "state_sub_pool", None)
    if runner_ids is not None and sub_pool is not None:
        try:
            state_ids = runner_ids.state_ids(sub_pool)
        except Exception:
            state_ids = None

    def _to_phys(t):
        if t is None:
            return None
        if state_ids is not None:
            try:
                return state_ids.ids(t)
            except Exception:
                return t
        return t

    slots = _extract_slot_set(_to_phys(logical))
    track = getattr(forward_batch, "mamba_track_indices", None)
    if track is not None:
        slots |= _extract_slot_set(_to_phys(track))
    return slots


def _live_pools():
    alive = []
    out = []
    for ref in _POOLS:
        p = ref()
        if p is not None:
            alive.append(ref)
            out.append(p)
    _POOLS[:] = alive
    return out


def promote_headroom_bytes() -> int:
    """VRAM headroom reserved for imminent tail-slot promotes during prefill planning.

    Returns 0 when no MambaPool is offloaded, so non-Mamba models are unaffected.
    """
    headroom = 0
    for pool in _live_pools():
        if not getattr(pool, "_kt_mamba_offloaded", False):
            continue
        specs = getattr(pool, "_kt_mamba_specs", None) or []
        gpu_chunks = getattr(pool, "_kt_mamba_gpu_chunks", None) or {}
        offloaded = int(getattr(pool, "_kt_mamba_offloaded_bytes", 0) or 0)
        if not specs or offloaded <= 0:
            continue
        # Reserve 2 tail slots' chunk footprint during prefill planning so mid-prefill
        # slot swaps and alloc_extend KV mapping cannot exceed free VRAM.
        two_slots = sum(int(s["gran"]) * int(s["num_layers"]) * 2 for s in specs)
        headroom += min(offloaded, two_slots)
    return headroom


def _sync_forward(model_runner, forward_batch) -> None:
    pools = _live_pools()
    if not pools:
        return
    try:
        import torch

        if torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        pass

    fmode = getattr(forward_batch, "forward_mode", None)
    is_extend = bool(fmode is not None and getattr(fmode, "is_extend", lambda: False)())
    bs = int(getattr(forward_batch, "batch_size", 0) or 0)
    prev_bs = int(getattr(model_runner, "_kt_mamba_prev_bs", 0) or 0)
    model_runner._kt_mamba_prev_bs = bs

    # In steady-state decode, avoid GPU->CPU syncs completely unless batch_size shrank while
    # tail chunks are still sitting on GPU (so finished requests' tail slots return to host RAM).
    if not is_extend:
        has_gpu_tail = any(
            any(cs for cs in (getattr(p, "_kt_mamba_gpu_chunks", None) or {}).values())
            for p in pools
        )
        if not has_gpu_tail or bs >= prev_bs:
            return

    active = _active_physical_slots(model_runner, forward_batch)
    if active is None:
        return
    for p in pools:
        _reconcile_slots(p, active)


def _install(m):
    cls = m.MambaPool

    def make_init(orig):
        def __init__(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            self._kt_mamba_offloaded = False
            self._kt_mamba_ranges = []
            self._kt_mamba_specs = []
            self._kt_mamba_gpu_chunks = {}
            self._kt_mamba_offloaded_bytes = 0
            self._kt_mamba_keep_slots = _base_slots()
            if not _enabled():
                return
            size = int(getattr(self, "size", 0) or 0)
            keep = self._kt_mamba_keep_slots
            if size <= keep:
                return
            vmm = _get_vmm()
            if vmm is None:
                return
            tensor_ranges = []
            specs = []
            import ctypes

            lib = None
            try:
                lib = vmm._load()
            except Exception:
                lib = None
            for t in _iter_pool_tensors(self):
                gran = 0
                if lib is not None and hasattr(lib, "kv_vmm_chunk_at"):
                    try:
                        gran = int(lib.kv_vmm_chunk_at(ctypes.c_void_p(int(t.data_ptr()))))
                    except Exception:
                        gran = 0
                if gran <= 0:
                    try:
                        gran = int(vmm.chunk_of(t))
                    except Exception:
                        gran = 2 << 20
                spec = _tensor_spec(t, keep, gran)
                if spec is not None:
                    rs = []
                    for layer in range(spec["num_layers"]):
                        base = layer * spec["layer_stride"]
                        lo = ((base + spec["keep_bytes"] + gran - 1) // gran) * gran
                        hi = ((base + spec["end_bytes"]) // gran) * gran
                        if hi > lo:
                            rs.append((lo, hi - lo))
                    if rs:
                        tensor_ranges.append((t, rs))
                        specs.append(spec)
            if not tensor_ranges:
                return
            try:
                import torch

                torch.cuda.synchronize()
            except Exception:
                pass
            moved, _ok = _place_ranges(vmm, tensor_ranges, 0)
            if moved > 0:
                self._kt_mamba_ranges = tensor_ranges
                self._kt_mamba_specs = specs
                self._kt_mamba_gpu_chunks = {ti: set() for ti in range(len(specs))}
                self._kt_mamba_offloaded_bytes = moved
                self._kt_mamba_offloaded = True
                _POOLS.append(weakref.ref(self))
                print(
                    f"[yuzuri] offloaded unused mamba slots >{keep} of {size} ({moved >> 20} MiB to host RAM)",
                    flush=True,
                )

        return __init__

    wrap(cls, "__init__", ["self", "size"], make_init, adds=("KT_MAMBA_SLOT_OFFLOAD",))


def _install_runner(m):
    cls = m.ModelRunner

    def make_forward_raw(orig):
        def _forward_raw(self, forward_batch, *args, **kwargs):
            _sync_forward(self, forward_batch)
            return orig(self, forward_batch, *args, **kwargs)

        return _forward_raw

    wrap(cls, "_forward_raw", ["self", "forward_batch"], make_forward_raw)


after_import("sglang.srt.mem_cache.memory_pool", _install)
after_import("sglang.srt.model_executor.model_runner", _install_runner)
