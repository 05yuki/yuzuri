"""CPU-only unit tests for yuzuri.hooks.mamba_slot_offload."""
from __future__ import annotations

import os
import types
import unittest
from unittest import mock

from yuzuri.hooks import mamba_slot_offload as mso

M = 1 << 20


class _FakeTensor:
    def __init__(self, layers: int, slots: int, slot_bytes: int, elem_size: int = 2, ptr: int = 0x100000):
        self.shape = (layers, slots, slot_bytes // elem_size)
        self.ndim = 3
        self._elem = elem_size
        self._ptr = ptr
        self._strides = (slots * (slot_bytes // elem_size), slot_bytes // elem_size, 1)

    def numel(self):
        return self.shape[0] * self.shape[1] * self.shape[2]

    def element_size(self):
        return self._elem

    def stride(self, dim: int):
        return self._strides[dim]

    def data_ptr(self):
        return self._ptr


class _FakeIndices:
    def __init__(self, vals):
        self._vals = list(vals)

    def numel(self):
        return len(self._vals)

    def max(self):
        return types.SimpleNamespace(item=lambda: max(self._vals))


class _FakeLib:
    def __init__(self):
        self.calls = []

    def kv_vmm_place_range(self, ptr, off, length, dev_flag):
        self.calls.append((ptr.value, off.value, length.value, dev_flag))
        return length.value


def _make_fake_pool_module():
    mod = types.ModuleType("fake_memory_pool")

    class MambaPool:
        def __init__(self, size: int, layers: int = 4, slot_bytes: int = 2 * M):
            self.size = size
            self.mamba_cache = types.SimpleNamespace(
                temporal=_FakeTensor(layers, size + 1, slot_bytes),
                conv=[],
            )
            self.cleared = []
            self.copied = []
            self.loaded = []

        def clear_slots(self, indices):
            self.cleared.append(indices)

        def copy_from(self, src_indices, dst_indices):
            self.copied.append((src_indices, dst_indices))

        def load_cpu_copy(self, mamba_cache_cpu, indices):
            self.loaded.append(indices)

    mod.MambaPool = MambaPool
    return mod


class MambaSlotOffloadTests(unittest.TestCase):
    def test_offloads_tail_slots_and_promotes_on_high_index(self):
        mod = _make_fake_pool_module()
        mso._install(mod)
        lib = _FakeLib()
        fake_vmm = types.SimpleNamespace(
            ENABLED=True,
            chunk_of=lambda _t: 2 * M,
            _load=lambda: lib,
        )

        with mock.patch.object(mso, "_get_vmm", return_value=fake_vmm), \
             mock.patch.object(mso, "_ensure_vram_for_promote") as ensure_mock, \
             mock.patch.dict(os.environ, {"KT_MAMBA_SLOT_OFFLOAD": "1", "KT_MAMBA_BASE_SLOTS": "8"}):
            # size=32 -> 33 slots total (2 MiB each), keep 0..8 (18 MiB), offload 9..32 (24 slots = 48 MiB/layer * 4 = 192 MiB)
            pool = mod.MambaPool(size=32, layers=4, slot_bytes=2 * M)
            self.assertTrue(pool._kt_mamba_offloaded)
            self.assertEqual(pool._kt_mamba_offloaded_bytes, 4 * 24 * 2 * M)
            self.assertEqual(len(lib.calls), 4)
            self.assertTrue(all(c[3] == 0 for c in lib.calls))

            # Single-request slot <= 8 stays offloaded
            pool.clear_slots(_FakeIndices([0, 3, 8]))
            self.assertTrue(pool._kt_mamba_offloaded)
            ensure_mock.assert_not_called()

            # Higher slot index (> 8) triggers promote back to GPU (dev_flag=1)
            pool.clear_slots(_FakeIndices([9]))
            self.assertFalse(pool._kt_mamba_offloaded)
            ensure_mock.assert_called_once_with(4 * 24 * 2 * M)
            self.assertEqual(len(lib.calls), 8)
            self.assertTrue(all(c[3] == 1 for c in lib.calls[4:]))

    def test_single_request_pool_size_is_noop(self):
        mod = _make_fake_pool_module()
        mso._install(mod)
        lib = _FakeLib()
        fake_vmm = types.SimpleNamespace(ENABLED=True, chunk_of=lambda _t: 2 * M, _load=lambda: lib)
        with mock.patch.object(mso, "_get_vmm", return_value=fake_vmm), \
             mock.patch.dict(os.environ, {"KT_MAMBA_SLOT_OFFLOAD": "1", "KT_MAMBA_BASE_SLOTS": "8"}):
            pool = mod.MambaPool(size=8, layers=4, slot_bytes=2 * M)
            self.assertFalse(pool._kt_mamba_offloaded)
            self.assertEqual(lib.calls, [])


if __name__ == "__main__":
    unittest.main()
