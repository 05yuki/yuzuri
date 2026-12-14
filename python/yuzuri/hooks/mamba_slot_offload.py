"""KT_MAMBA_SLOT_OFFLOAD=1: place unused multi-request MambaPool slots in host RAM via kt_kv_vmm.

When --max-running-requests > 1, SGLang allocates Mamba/GDN state tensors (conv, temporal) for all
N requests' slots up front (up to ~1.3 GiB per card) inside the kv_cache VMM region. During
single-request traffic only the first base_slots (default 8) are touched. This hook moves the
2 MiB-aligned tail ranges above base_slots to host memory right after MambaPool.__init__ so hot
expert slots can use that VRAM, and promotes them back to the GPU on demand the first time a
higher slot index is cleared, copied, or loaded.
"""
from __future__ import annotations

import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/mem_cache/memory_pool.py"]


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
    """Borrow standing hot-lend slots if free VRAM is short of need_bytes + 64 MiB.

    All TP ranks participate unconditionally in _over_ranks even when need_bytes == 0 or lent == 0.
    """
    try:
        import torch
        from sglang.srt.layers.moe import kt_kv_hot_lend as h
    except Exception:
        return
    if not getattr(h, "LAYERS", None):
        return
    lent = int(h.STATE.get("lent_slots", 0) or 0)
    margin = 64 << 20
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


def _tail_ranges(tensor, keep_slots: int, gran: int):
    """Return list of (byte_offset, byte_len) for 2 MiB-aligned tail ranges above keep_slots."""
    if gran <= 0 or tensor.ndim < 2:
        return []
    num_layers = int(tensor.shape[0])
    num_slots = int(tensor.shape[1])
    if num_slots <= keep_slots + 1:
        return []
    elem = int(tensor.element_size())
    layer_stride = int(tensor.stride(0)) * elem
    slot_stride = int(tensor.stride(1)) * elem
    if slot_stride <= 0 or layer_stride < num_slots * slot_stride:
        return []
    keep_bytes = (((keep_slots + 1) * slot_stride) + gran - 1) // gran * gran
    end_bytes = (num_slots * slot_stride) // gran * gran
    if end_bytes <= keep_bytes:
        return []
    span = end_bytes - keep_bytes
    return [(layer * layer_stride + keep_bytes, span) for layer in range(num_layers)]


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


def _max_index(indices) -> int:
    if indices is None:
        return -1
    try:
        if hasattr(indices, "numel"):
            if indices.numel() == 0:
                return -1
            return int(indices.max().item())
        return max((int(x) for x in indices), default=-1)
    except Exception:
        return -1


def _maybe_promote(pool, indices) -> None:
    if not getattr(pool, "_kt_mamba_offloaded", False):
        return
    if _max_index(indices) <= int(getattr(pool, "_kt_mamba_keep_slots", 0) or 0):
        return
    vmm = _get_vmm()
    if vmm is None:
        return
    ranges = getattr(pool, "_kt_mamba_ranges", None) or []
    if not ranges:
        pool._kt_mamba_offloaded = False
        return
    _ensure_vram_for_promote(int(getattr(pool, "_kt_mamba_offloaded_bytes", 0) or 0))
    try:
        import torch

        torch.cuda.synchronize()
    except Exception:
        pass
    moved, ok = _place_ranges(vmm, ranges, 1)
    if ok:
        pool._kt_mamba_offloaded = False
        print(f"[yuzuri] promoted mamba slots >{pool._kt_mamba_keep_slots} back to GPU ({moved >> 20} MiB)", flush=True)
    else:
        print(
            f"[yuzuri] warning: partial mamba slot promote ({moved >> 20} MiB moved); keeping offload flag armed",
            flush=True,
        )


def _install(m):
    cls = m.MambaPool

    def make_init(orig):
        def __init__(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            self._kt_mamba_offloaded = False
            self._kt_mamba_ranges = []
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
            for t in _iter_pool_tensors(self):
                try:
                    gran = int(vmm.chunk_of(t))
                except Exception:
                    gran = 2 << 20
                rs = _tail_ranges(t, keep, gran)
                if rs:
                    tensor_ranges.append((t, rs))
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
                self._kt_mamba_offloaded_bytes = moved
                self._kt_mamba_offloaded = True
                print(
                    f"[yuzuri] offloaded unused mamba slots >{keep} of {size} ({moved >> 20} MiB to host RAM)",
                    flush=True,
                )

        return __init__

    def make_clear_slots(orig):
        def clear_slots(self, indices):
            _maybe_promote(self, indices)
            return orig(self, indices)

        return clear_slots

    def make_copy_from(orig):
        def copy_from(self, src_indices, dst_indices):
            _maybe_promote(self, src_indices)
            _maybe_promote(self, dst_indices)
            return orig(self, src_indices, dst_indices)

        return copy_from

    def make_load_cpu_copy(orig):
        def load_cpu_copy(self, mamba_cache_cpu, indices):
            _maybe_promote(self, indices)
            return orig(self, mamba_cache_cpu, indices)

        return load_cpu_copy

    wrap(cls, "__init__", ["self", "size"], make_init, adds=("KT_MAMBA_SLOT_OFFLOAD",))
    wrap(cls, "clear_slots", ["self", "indices"], make_clear_slots)
    wrap(cls, "copy_from", ["self", "src_indices", "dst_indices"], make_copy_from)
    wrap(cls, "load_cpu_copy", ["self", "mamba_cache_cpu", "indices"], make_load_cpu_copy)


after_import("sglang.srt.mem_cache.memory_pool", _install)
