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

    def detach(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_a):
        return self

    def tolist(self):
        return list(self._vals)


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
    def setUp(self):
        mso._POOLS.clear()

    def tearDown(self):
        mso._POOLS.clear()

    def test_per_slot_promote_and_demote_back_to_host_ram(self):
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

            # RadixCache clear_slots / copy_from on tail slots stays in host RAM (0 VRAM promoted)
            pool.clear_slots(_FakeIndices([9, 10]))
            pool.copy_from(_FakeIndices([1]), _FakeIndices([9]))
            ensure_mock.assert_not_called()
            self.assertEqual(len(lib.calls), 4)

            # Active forward touching only base slots <= 8 stays fully offloaded
            mso._reconcile_slots(pool, {0, 3, 8})
            ensure_mock.assert_not_called()
            self.assertEqual(len(lib.calls), 4)

            # Active forward touching tail slot 9 promotes ONLY slot 9 (4 layers * 2 MiB = 8 MiB, not 192 MiB)
            mso._reconcile_slots(pool, {9})
            ensure_mock.assert_called_once_with(4 * 2 * M)
            self.assertEqual(len(lib.calls), 8)
            self.assertTrue(all(c[3] == 1 and c[2] == 2 * M for c in lib.calls[4:]))
            self.assertEqual(pool._kt_mamba_offloaded_bytes, 4 * 23 * 2 * M)

            # Next single-stream prompt uses slot 1 -> slot 9 is demoted back to host RAM (dev_flag=0)
            mso._reconcile_slots(pool, {1})
            self.assertEqual(len(lib.calls), 12)
            self.assertTrue(all(c[3] == 0 and c[2] == 2 * M for c in lib.calls[8:]))
            self.assertEqual(pool._kt_mamba_offloaded_bytes, 4 * 24 * 2 * M)
            self.assertEqual(pool._kt_mamba_gpu_chunks[0], set())

    def test_switching_tail_slot_demotes_old_before_promoting_new(self):
        mod = _make_fake_pool_module()
        mso._install(mod)
        lib = _FakeLib()
        fake_vmm = types.SimpleNamespace(ENABLED=True, chunk_of=lambda _t: 2 * M, _load=lambda: lib)
        with mock.patch.object(mso, "_get_vmm", return_value=fake_vmm), \
             mock.patch.object(mso, "_ensure_vram_for_promote"), \
             mock.patch.dict(os.environ, {"KT_MAMBA_SLOT_OFFLOAD": "1", "KT_MAMBA_BASE_SLOTS": "8"}):
            pool = mod.MambaPool(size=32, layers=2, slot_bytes=2 * M)
            mso._reconcile_slots(pool, {9})
            n_before = len(lib.calls)
            mso._reconcile_slots(pool, {12})
            new_calls = lib.calls[n_before:]
            # First 2 calls demote slot 9 (dev_flag=0), next 2 calls promote slot 12 (dev_flag=1)
            self.assertEqual([c[3] for c in new_calls], [0, 0, 1, 1])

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

    def test_partial_promote_failure_does_not_mark_failed_chunks_resident(self):
        mod = _make_fake_pool_module()
        mso._install(mod)

        class _FailPromoteLib(_FakeLib):
            def kv_vmm_place_range(self, ptr, off, length, dev_flag):
                self.calls.append((ptr.value, off.value, length.value, dev_flag))
                return -1 if dev_flag == 1 else length.value

        lib = _FailPromoteLib()
        fake_vmm = types.SimpleNamespace(ENABLED=True, chunk_of=lambda _t: 2 * M, _load=lambda: lib)
        with mock.patch.object(mso, "_get_vmm", return_value=fake_vmm), \
             mock.patch.object(mso, "_ensure_vram_for_promote") as ensure_mock, \
             mock.patch.dict(os.environ, {"KT_MAMBA_SLOT_OFFLOAD": "1", "KT_MAMBA_BASE_SLOTS": "8"}):
            pool = mod.MambaPool(size=32, layers=4, slot_bytes=2 * M)
            self.assertTrue(pool._kt_mamba_offloaded)
            mso._reconcile_slots(pool, {9})
            ensure_mock.assert_called_once_with(4 * 2 * M)
            self.assertEqual(pool._kt_mamba_gpu_chunks[0], set())

    def test_sync_forward_skips_steady_decode_and_demotes_when_batch_shrinks(self):
        mod = _make_fake_pool_module()
        mso._install(mod)
        lib = _FakeLib()
        fake_vmm = types.SimpleNamespace(ENABLED=True, chunk_of=lambda _t: 2 * M, _load=lambda: lib)

        with mock.patch.object(mso, "_get_vmm", return_value=fake_vmm), \
             mock.patch.object(mso, "_ensure_vram_for_promote"), \
             mock.patch.dict(os.environ, {"KT_MAMBA_SLOT_OFFLOAD": "1", "KT_MAMBA_BASE_SLOTS": "8"}):
            pool = mod.MambaPool(size=32, layers=2, slot_bytes=2 * M)

            req_pool = types.SimpleNamespace(
                holds_state_slots=True,
                state_sub_pool="mamba",
                get_mamba_indices=lambda req_idx: req_idx,
            )
            runner = types.SimpleNamespace(req_to_token_pool=req_pool, runner_ids=None)

            def _fb(is_ext, bs, slots):
                return types.SimpleNamespace(
                    forward_mode=types.SimpleNamespace(is_extend=lambda: is_ext),
                    batch_size=bs,
                    req_pool_indices=_FakeIndices(slots),
                    mamba_track_indices=None,
                )

            # Extend with bs=2 touching slot 1 and tail slot 9 -> promotes slot 9
            mso._sync_forward(runner, _fb(True, 2, [1, 9]))
            self.assertEqual(len(pool._kt_mamba_gpu_chunks[0]), 2)
            calls_after_ext = len(lib.calls)

            # Steady decode at bs=2 -> zero calls / zero sync
            mso._sync_forward(runner, _fb(False, 2, [1, 9]))
            self.assertEqual(len(lib.calls), calls_after_ext)

            # Request on slot 9 finishes -> decode drops to bs=1 on slot 1 -> demotes slot 9 back to host RAM
            mso._sync_forward(runner, _fb(False, 1, [1]))
            self.assertEqual(pool._kt_mamba_gpu_chunks[0], set())

    def test_ensure_vram_calls_over_ranks_even_when_need_is_zero(self):
        calls = []
        fake_h = types.SimpleNamespace(
            LAYERS=[1],
            STATE={"lent_slots": 4},
            _world=lambda: 2,
            slots_for=lambda x: 1,
            _over_ranks=lambda vals, op: calls.append((list(vals), op)) or [0],
            release=lambda msg: None,
        )
        moe_mod = types.ModuleType("sglang.srt.layers.moe")
        moe_mod.kt_kv_hot_lend = fake_h
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                current_device=lambda: 0,
                mem_get_info=lambda dev: (10 << 30, 16 << 30),
                empty_cache=lambda: None,
            ),
            distributed=types.SimpleNamespace(ReduceOp=types.SimpleNamespace(MAX="MAX")),
        )
        with mock.patch.dict(
            "sys.modules",
            {
                "torch": fake_torch,
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
                "sglang.srt.layers.moe": moe_mod,
            },
        ):
            mso._ensure_vram_for_promote(0)
        self.assertEqual(calls, [([0], "MAX")])


if __name__ == "__main__":
    unittest.main()
