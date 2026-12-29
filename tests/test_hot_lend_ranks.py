"""TP/EP rank-agreement checks for kt_kv_hot_lend when slot counts differ across ranks. No torch or GPU."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOT = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_hot_lend.py")


def _load_hot():
    # Discovery can import torch via MEMT before these CPU-only tests run.
    fake_dist = types.SimpleNamespace(
        ReduceOp=types.SimpleNamespace(MIN="MIN", MAX="MAX", SUM="SUM"),
        all_reduce=lambda *a, **kw: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.int64 = "int64"
    fake_torch.int32 = "int32"
    fake_torch.float32 = "float32"
    fake_torch.distributed = fake_dist
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        synchronize=lambda *a, **kw: None,
    )
    fake_torch.tensor = lambda x, **kw: x
    fake_np = types.ModuleType("numpy")
    fake_np.log = lambda x: 0.6931471805599453
    fake_vmm = types.ModuleType("sglang.srt.layers.moe.kt_kv_vmm")
    fake_moe = types.ModuleType("sglang.srt.layers.moe")
    fake_moe.kt_kv_vmm = fake_vmm
    stubs = {
        # patch.dict restores sys.modules after every load. Do not import
        # Triton's native bindings repeatedly inside that temporary scope.
        "triton": None,
        "torch": fake_torch,
        "torch.distributed": fake_dist,
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.moe": fake_moe,
        "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
    }
    if "numpy" not in sys.modules:
        stubs["numpy"] = fake_np
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("kt_kv_hot_lend_under_test", HOT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class _FakeTensor:
    device = "cuda:0"


class _FakeLayer:
    def __init__(self, k: int = 0):
        self.idx = 0
        self.k = k
        self.x = 4
        self.names = [("attr", "w")]
        self.slots = {"w": _FakeTensor()}
        self.held = [-1] * 4
        self.method = types.SimpleNamespace(ep=True)


def _sglang_stubs(fake_prefill):
    fake_moe = types.ModuleType("sglang.srt.layers.moe")
    fake_moe.kt_kv_prefill_lend = fake_prefill
    return {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.moe": fake_moe,
        "sglang.srt.layers.moe.kt_kv_prefill_lend": fake_prefill,
    }


class TestHotLendRankAgreement(unittest.TestCase):
    def test_publish_ready_slots(self):
        hot = _load_hot()
        layer = types.SimpleNamespace(idx=0, k=1, held=[7])
        event = mock.Mock()
        hot.DYN.update(p12_swaps=[(layer, 0, 0, 1, 7)], pending=[1], ev_copy=event, res=False)
        hot._world = mock.Mock(return_value=2)
        hot._ep = lambda _: False
        hot._publish_pending = mock.Mock()
        hot.torch.empty_like = mock.Mock()
        hot.STATE["cnt"] = 1
        driver = dict(masks=["initial"], period=8, since=2)
        event.query.return_value = True
        hot._over_ranks = mock.Mock(return_value=[0])
        hot._publish_ready_slots(None, driver)
        event.query.assert_called_once()
        hot._over_ranks.assert_called_once_with([1], hot.torch.distributed.ReduceOp.MIN)
        hot._publish_pending.assert_not_called()
        hot._over_ranks = mock.Mock(return_value=[1])
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_called_once()
        self.assertEqual(driver["masks"][0][:2], ("initial", [(0, 7)]))
        self.assertEqual(hot.DYN["saved_steps"], 6)
        self.assertIn("early_t", driver)
        self.assertIn("t_call", driver)
        hot._publish_pending.reset_mock()
        driver["masks"] = ["initial"]
        hot.DYN["saved_steps"] = 0
        hot._world.return_value = 1
        event.query.return_value = False
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_not_called()
        event.query.return_value = True
        layer.held[0] = 8
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_not_called()
        layer.held[0] = 7
        hot._ep = lambda _: True
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_not_called()
        hot._ep = lambda _: False
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_called_once()
        self.assertEqual(driver["masks"][0][:2], ("initial", [(0, 7)]))
        self.assertEqual(hot.DYN["saved_steps"], 6)
        self.assertIn("early_t", driver)
        self.assertIn("t_call", driver)
        hot.DYN["direct_swaps"] = hot.DYN.pop("p12_swaps")
        driver["masks"] = ["next"]
        hot.DYN["pending_swaps"] = [1]
        hot._publish_ready_slots(None, driver)
        hot._publish_pending.assert_called_once()
        hot.DYN["pending_swaps"] = None
        hot._publish_ready_slots(None, driver)
        self.assertEqual(hot._publish_pending.call_count, 2)
        self.assertEqual(driver["masks"][0][:2], ("next", [(0, 7)]))

    def test_plan_finishes_current_pass_when_a_layer_is_blocked(self):
        hot = _load_hot()
        hot.LAYERS[:] = [_FakeLayer() for _ in range(3)]
        hot._cost = lambda layer, k: k * 4 if layer is hot.LAYERS[1] else (k + 1) // 2
        hot.SLOTS_MAX = 0
        self.assertEqual(hot._plan(6), [2, 1, 2])
        hot.SLOTS_MAX = 4
        self.assertEqual(hot._plan(6), [2, 1, 1])

    def test_release_preserves_shared_chunk(self):
        hot = _load_hot()
        layer = _FakeLayer()
        hot._span = lambda layer, name, k: ((k + 1) // 2) * 16
        hot.kt_kv_vmm.release = mock.Mock()
        hot._release_slots(layer, 1, 2)
        hot.kt_kv_vmm.release.assert_not_called()
        hot._release_slots(layer, 1, 3)
        hot.kt_kv_vmm.release.assert_called_once_with(layer.slots["w"], 16, 16)

    def test_shrink_plan_matches_slot_estimate_across_chunk_boundaries(self):
        hot = _load_hot()
        hot.LAYERS[:] = [_FakeLayer(k) for k in (2, 0, 3, 3)]
        hot._cost = lambda layer, k: ((k + 1) // 2) * 16
        for need, count, expected in [
            (1, 1, [2, 0, 3, 2]), (32, 2, [2, 0, 2, 2]),
            (33, 6, [1, 0, 1, 0]), (100, 8, [0, 0, 0, 0]),
        ]:
            self.assertEqual(hot.slots_for(need), count)
            ks = [layer.k for layer in hot.LAYERS]
            removed, freed = hot._shrink_plan(ks, 0, count)
            self.assertEqual((removed, ks), (count, expected))
            self.assertEqual(freed, min(80, ((need + 15) // 16) * 16))

    def test_shrink_zero_slot_rank_stays_on_collective_path(self):
        hot = _load_hot()
        hot.LAYERS[:] = [_FakeLayer(k=0)]
        hot.STATE.update({"lent_slots": 0, "any_lent": True})
        hot.DYNAMIC = True
        union_calls = []
        fake_prefill = types.SimpleNamespace(STATE={"bytes": 0})
        fake_dist = types.SimpleNamespace(ReduceOp=types.SimpleNamespace(MIN="MIN", MAX="MAX", SUM="SUM"))
        fake_torch = types.SimpleNamespace(distributed=fake_dist)
        over_answers = [[1], [1]]

        with (
            mock.patch.dict(sys.modules, _sglang_stubs(fake_prefill)),
            mock.patch.object(hot, "torch", fake_torch),
            mock.patch.object(hot, "_world", return_value=2),
            mock.patch.object(hot, "_over_ranks", side_effect=lambda vals, op=None: over_answers.pop(0)),
            mock.patch.object(hot, "_union", side_effect=lambda: union_calls.append(1)),
        ):
            freed = hot.shrink(0, "a window's chunk", slots=5, keep=True)

        self.assertEqual(freed, 0)
        self.assertEqual(len(union_calls), 1)
        self.assertTrue(hot.STATE["any_lent"])

    def test_tick_zero_slot_rank_runs_dyn_round_while_peer_has_slots(self):
        hot = _load_hot()
        hot.LAYERS[:] = [_FakeLayer(k=0)]
        hot.ENABLED = True
        hot.DYNAMIC = True
        hot.DYN["on"] = True
        hot.STATE.update({"lent_slots": 0, "any_lent": True, "stood": True, "hooked": True, "fill_s": 10.0})

        fake_prefill = types.SimpleNamespace(
            STATE={"lent": object(), "bytes": 0},
            more_room=lambda *a, **kw: False,
        )
        round_calls = []

        with (
            mock.patch.dict(sys.modules, _sglang_stubs(fake_prefill)),
            mock.patch.object(hot, "_world", return_value=2),
            mock.patch.object(hot, "_over_ranks", return_value=[0]),
            mock.patch.object(hot, "_dyn_round", side_effect=lambda dev: round_calls.append(dev)),
        ):
            hot.tick(object())
            hot.STATE.pop("stood", None)
            hot.tick(object())
            hot.STATE["any_lent"] = False
            hot.tick(object())

        self.assertEqual(len(round_calls), 2)


if __name__ == "__main__":
    unittest.main()
