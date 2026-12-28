"""CPU-only unit tests for kt_kv_vmm._rows_now borrowing standing hot slots during a prefill window."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VMM = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_vmm.py")
M = 1 << 20


class _FakeLoc:
    def __init__(self, vals):
        self._vals = list(vals)
        self.device = "cpu"

    def numel(self):
        return len(self._vals)

    def max(self):
        return max(self._vals)

    def long(self):
        return self

    def to(self, dev):
        return self


class _FakeScalar:
    def __init__(self, v):
        self._v = v

    def __int__(self):
        return int(self._v[0] if isinstance(self._v, list) else self._v)


class _FakeTensor:
    def __init__(self, ptr=1001, dev_idx=0):
        self._ptr = ptr
        self.device = types.SimpleNamespace(index=dev_idx)

    def data_ptr(self):
        return self._ptr


def _load_vmm():
    fake_dist = types.SimpleNamespace(
        ReduceOp=types.SimpleNamespace(MIN="MIN", MAX="MAX", SUM="SUM"),
        all_reduce=lambda *a, **kw: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.9.0"
    fake_torch.Tensor = object
    fake_torch.distributed = fake_dist
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        synchronize=lambda *a, **kw: None,
        memory_allocated=lambda idx=0: 0,
    )
    fake_torch.tensor = lambda x, **kw: _FakeScalar(x)
    stubs = {
        "torch": fake_torch,
        "torch.distributed": fake_dist,
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("kt_kv_vmm_under_test", VMM)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, fake_torch


class WindowRowsBorrowTests(unittest.TestCase):
    def test_sparse_prefix_keeps_partial_tail_and_existing_spots(self):
        mod, _ = _load_vmm()
        t = _FakeTensor(ptr=1234, dev_idx=0)
        mod.HOST_INFO = {1234: dict(dev=13, outer=1, row=2, rows=32, block=64)}
        mod.SPOTS = {1234: {5: 1}}
        mod.SPOT_GEN = [9]
        mod._tokens_a_row = lambda t: 1
        mod._spot_able = lambda t: True
        mod.chunk_of = lambda t: 8
        import numpy as np
        mod.torch.unique = np.unique
        mod._split_idle_prefix([t], np.array([0, 12, 30]))
        self.assertEqual(mod.SPOTS[1234], {0: 9, 1: 8, 2: 8, 3: 9, 5: 1})
        self.assertEqual(mod.HOST_INFO[1234]["dev"], 0)
        mod.HOST_INFO[1234]["dev"] = 13
        mod.SPOTS[1234] = {5: 9}
        self.assertEqual(mod._split_idle_prefix([t], np.array([21, 22])), 32)
        self.assertEqual(mod.SPOTS[1234], {0: 8, 1: 8, 2: 8, 3: 8, 5: 9})

    def test_partial_spots_use_token_cost_and_stable_ties(self):
        mod, _ = _load_vmm()
        mod._bytes_a_token = lambda t: t[0] / t[1]
        chunks = [((16, 1), [0, 1], 8), ((32, 8), [3], 8), ((4, 1), [2], 8)]
        self.assertIs(mod._order_spots(chunks, 32), chunks)
        self.assertEqual(mod._order_spots(chunks, 16), [chunks[1], chunks[2], chunks[0]])

    def test_shared_chunk_in_adjacent_blocks(self):
        mod, _ = _load_vmm()
        t = _FakeTensor(ptr=1234, dev_idx=0)
        mod.HOST_INFO = {1234: dict(dev=4, outer=2, row=3, rows=10, block=30)}
        mod.SPOTS = {}
        mod.SPOT_GEN = [9]
        mod._tokens_a_row = lambda t: 1
        mod._spot_able = lambda t: True
        mod.chunk_of = lambda t: 8
        import numpy as np
        mod.torch.unique = np.unique
        self.assertEqual(mod._split_idle_prefix([t], np.array([9, 2])), 8)
        self.assertEqual(mod.SPOTS[1234], {0: 9, 1: 9, 3: 9, 4: 9, 5: 8})

    def _run_rows_now(self, *, cost_mib, avail_mib, own_mib, hot_stays, standing_mib, dec_free_mib, margin_mib=128):
        mod, fake_torch = _load_vmm()
        t = _FakeTensor(ptr=1234, dev_idx=0)
        mod.HOST_MADE = [t]
        mod.SPOTS = {}
        mod.FLIGHT = {"pool": None, "top": {}, "plan": None, "ahead": 0, "now": -1, "idle": 0}
        mod._card_tokens = lambda idx: 8191
        mod._spot_covered = lambda idx, loc: False
        mod._spot_able = lambda tensor: True
        mod._flight_refresh = lambda idx: None
        mod._flight_locs = lambda: None
        mod._spots_out = lambda idx, gen: 0
        mod._spot_want = lambda idx, loc, gen: [(t, [0], cost_mib * M)]
        mod.margin_standing = lambda: margin_mib * M

        room_state = {"avail": avail_mib * M}
        mod._room_now = lambda idx: room_state["avail"]

        placed = []

        def fake_spot_place(idx, want, gen, tokens, why, limit):
            take = min(cost_mib * M, max(0, int(limit)))
            placed.append(take)
            return take

        mod._spot_place = fake_spot_place

        shrink_calls = []
        slot_bytes = 4 * M
        lent_slots = standing_mib // 4
        hot_state = {"lent_slots": lent_slots, "standing": standing_mib * M}

        def fake_shrink(idx, why, slots=0, keep=False):
            shrink_calls.append((why, slots, keep))
            freed = slots * slot_bytes
            hot_state["lent_slots"] -= slots
            hot_state["standing"] -= freed
            room_state["avail"] += freed
            return freed

        fake_hot = types.SimpleNamespace(
            LAYERS=[object()],
            STATE=hot_state,
            standing_bytes=lambda: hot_state["standing"],
            slots_for=lambda b: (int(b) + slot_bytes - 1) // slot_bytes if b > 0 else 0,
            _world=lambda: 1,
            _over_ranks=lambda v, op: v,
            shrink=fake_shrink,
        )
        fake_lend = types.SimpleNamespace(
            STATE={
                "phase": "prefill",
                "hot_stays": hot_stays,
                "pf_abase": 0,
                "pf_free": avail_mib * M,
                "dec_free": dec_free_mib * M,
                "rows_in_window": 0,
            }
        )
        fake_plan = types.SimpleNamespace(cost=lambda rows, seq: own_mib * M)
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_lend = fake_lend
        fake_moe.kt_prefill_plan = fake_plan
        fake_moe.kt_kv_hot_lend = fake_hot
        fake_ps = types.ModuleType("sglang.srt.distributed.parallel_state")
        fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=1, cpu_group=None)

        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed"),
            "sglang.srt.distributed.parallel_state": fake_ps,
        }
        with mock.patch.dict(sys.modules, stubs):
            mod._rows_now(0, _FakeLoc([10000, 45812]), seq=45812)

        return placed, shrink_calls, fake_lend.STATE

    def test_borrows_hot_slots_for_concurrent_prefill_rows(self):
        # Reproduces mainqwen35_tp1-4 long4: room=9 MiB, need=320 MiB, hot spare=2860 MiB -> shrinks 80 slots
        placed, shrinks, state = self._run_rows_now(
            cost_mib=320, avail_mib=9, own_mib=0, hot_stays=True, standing_mib=2860, dec_free_mib=1024
        )
        self.assertEqual(len(shrinks), 1)
        self.assertEqual(shrinks[0][0], "a window's rows")
        self.assertTrue(shrinks[0][2])  # keep=True
        self.assertEqual(placed, [320 * M])
        self.assertEqual(state["rows_in_window"], 320 * M)

    def test_respects_decode_closing_room_bound(self):
        # pf_delta=None fallback: dec_free + standing - margin = 0 + 400 - 128 = 272 MiB -> caps borrow at 272 MiB (68 slots)
        placed, shrinks, state = self._run_rows_now(
            cost_mib=600, avail_mib=0, own_mib=0, hot_stays=True, standing_mib=400, dec_free_mib=0, margin_mib=128
        )
        self.assertEqual(len(shrinks), 1)
        self.assertEqual(shrinks[0][1], 68)
        self.assertEqual(placed, [272 * M])
        self.assertEqual(state["rows_in_window"], 272 * M)

    def test_skips_borrow_when_hot_stays_false(self):
        placed, shrinks, state = self._run_rows_now(
            cost_mib=320, avail_mib=9, own_mib=0, hot_stays=False, standing_mib=2860, dec_free_mib=1024
        )
        self.assertEqual(shrinks, [])
        self.assertEqual(placed, [9 * M])

    def test_tp2_zero_cost_rank_still_participates_in_all_reduce(self):
        # Reproduces fn_bf16_tp2 deadlock: rank 1 has cost == 0 (more prefix tokens on card) while rank 0
        # needs 20 slots; rank 1 must still enter _over_ranks and shrink 20 slots with keep=True.
        mod, fake_torch = _load_vmm()
        t = _FakeTensor(ptr=1234, dev_idx=0)
        mod.HOST_MADE = [t]
        mod.SPOTS = {}
        mod.FLIGHT = {"pool": None, "top": {}, "plan": None, "ahead": 0, "now": -1, "idle": 0}
        mod._card_tokens = lambda idx: 163840
        mod._spot_covered = lambda idx, loc: True
        mod._spot_able = lambda tensor: True
        mod._flight_refresh = lambda idx: None
        mod._flight_locs = lambda: None
        mod._spots_out = lambda idx, gen: 0
        mod._spot_want = lambda idx, loc, gen: []  # cost == 0 on this rank
        mod._room_now = lambda idx: 500 * M
        mod._spot_place = lambda *a, **kw: 0

        all_reduce_calls = []
        shrink_calls = []
        hot_state = {"lent_slots": 100, "standing": 400 * M}
        fake_hot = types.SimpleNamespace(
            LAYERS=[object()],
            STATE=hot_state,
            standing_bytes=lambda: hot_state["standing"],
            slots_for=lambda b: 0,
            _world=lambda: 2,
            _over_ranks=lambda v, op: (all_reduce_calls.append(list(v)), [20])[1],
            shrink=lambda idx, why, slots=0, keep=False: (shrink_calls.append((why, slots, keep)), slots * 4 * M)[1],
        )
        fake_lend = types.SimpleNamespace(
            STATE={"phase": "prefill", "hot_stays": True, "pf_abase": 0, "pf_free": 500 * M, "pf_delta": 0, "rows_in_window": 0}
        )
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_lend = fake_lend
        fake_moe.kt_prefill_plan = types.SimpleNamespace(cost=lambda rows, seq: 0)
        fake_moe.kt_kv_hot_lend = fake_hot
        fake_ps = types.ModuleType("sglang.srt.distributed.parallel_state")
        fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=2, cpu_group="cpu")
        # Force over=1 (peer rank was over)
        fake_torch.tensor = lambda x, **kw: _FakeScalar([1])
        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed"),
            "sglang.srt.distributed.parallel_state": fake_ps,
        }
        with mock.patch.dict(sys.modules, stubs):
            mod._rows_now(0, _FakeLoc([10000, 162815]), seq=162815)
        self.assertEqual(all_reduce_calls, [[0]])
        self.assertEqual(shrink_calls, [("a window's rows", 20, True)])

    def test_tp2_zero_lent_slots_rank_still_participates_in_all_reduce_and_shrink(self):
        # Reproduces fngguf TP=2 131K hang: rank 0 drained lent_slots to 0 while rank 1 still holds
        # lent slots and requests a shrink; rank 0 must enter both _over_ranks and shrink() so the
        # next collective (_hot_topup) and shrink()'s internal _over_ranks/_union never mis-pair.
        mod, fake_torch = _load_vmm()
        t = _FakeTensor(ptr=1234, dev_idx=0)
        mod.HOST_MADE = [t]
        mod.SPOTS = {}
        mod.FLIGHT = {"pool": None, "top": {}, "plan": None, "ahead": 0, "now": -1, "idle": 0}
        mod._card_tokens = lambda idx: 8191
        mod._spot_covered = lambda idx, loc: False
        mod._spot_able = lambda tensor: True
        mod._flight_refresh = lambda idx: None
        mod._flight_locs = lambda: None
        mod._spots_out = lambda idx, gen: 0
        mod._spot_want = lambda idx, loc, gen: [(t, [0], 320 * M)]
        mod._room_now = lambda idx: 0
        mod._spot_place = lambda *a, **kw: 0

        all_reduce_calls = []
        shrink_calls = []
        hot_state = {"lent_slots": 0, "standing": 0}
        fake_hot = types.SimpleNamespace(
            LAYERS=[object()],
            STATE=hot_state,
            standing_bytes=lambda: 0,
            slots_for=lambda b: 80,
            _world=lambda: 2,
            _over_ranks=lambda v, op: (all_reduce_calls.append(list(v)), [80])[1],
            shrink=lambda idx, why, slots=0, keep=False: (shrink_calls.append((why, slots, keep)), 0)[1],
        )
        fake_lend = types.SimpleNamespace(
            STATE={"phase": "prefill", "hot_stays": True, "pf_abase": 0, "pf_free": 0, "pf_delta": 0, "rows_in_window": 0}
        )
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_lend = fake_lend
        fake_moe.kt_prefill_plan = types.SimpleNamespace(cost=lambda rows, seq: 0)
        fake_moe.kt_kv_hot_lend = fake_hot
        fake_ps = types.ModuleType("sglang.srt.distributed.parallel_state")
        fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=2, cpu_group="cpu")
        fake_torch.tensor = lambda x, **kw: _FakeScalar([1])
        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed"),
            "sglang.srt.distributed.parallel_state": fake_ps,
        }
        with mock.patch.dict(sys.modules, stubs):
            mod._rows_now(0, _FakeLoc([10000, 114624]), seq=114624)
        self.assertEqual(all_reduce_calls, [[0]])
        self.assertEqual(shrink_calls, [("a window's rows", 80, True)])


if __name__ == "__main__":
    unittest.main()
