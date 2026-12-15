"""Unit tests for serve.py auto_max_running_requests (cap=4, VRAM-driven, model-agnostic)."""
from __future__ import annotations

import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE = os.path.join(ROOT, "tools", "serve.py")
GiB = 1 << 30


def _load_serve():
    spec = importlib.util.spec_from_file_location("serve_under_test", SERVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AutoConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.serve = _load_serve()

    # Default host-KV + offload stack: cap=4 unless total dynamic room cannot hold active restore footprint
    def test_host_kv_dsv41_1m_negative_left_picks_4(self):
        plan = {
            "context": 1048576,
            "card_context": 900000,
            "left_for_hot": -0.32 * GiB,
            "terms": {"kv_pool": 9.56 * GiB, "linear_states": 0},
        }
        self.assertEqual(self.serve.auto_max_running_requests(plan), 4)

    def test_host_kv_fn_nvfp4_tp1_picks_4_with_offload(self):
        plan = {
            "context": 262144,
            "card_context": 184320,
            "left_for_hot": -1.62 * GiB,
            "terms": {"kv_pool": 6.0 * GiB, "linear_states": 0.44 * GiB},
        }
        self.assertEqual(self.serve.auto_max_running_requests(plan), 4)

    def test_host_kv_tiny_dynamic_room_steps_down(self):
        # Dynamic room 1.2 GiB with 0.44 GiB/req linear_states:
        # active_floor=0.5 GiB, graph=0.25 GiB -> leaves 0.45 GiB for (n-1)*lin_1 -> n=2
        plan = {
            "context": 262144,
            "card_context": 65536,
            "left_for_hot": -0.8 * GiB,
            "terms": {"kv_pool": 2.0 * GiB, "linear_states": 0.44 * GiB},
        }
        self.assertEqual(self.serve.auto_max_running_requests(plan), 2)

    def test_host_kv_without_mamba_offload_respects_linear_budget(self):
        plan = {
            "context": 262144,
            "card_context": 262144,
            "left_for_hot": 4.0 * GiB,
            "terms": {"kv_pool": 4.0 * GiB, "linear_states": 0.44 * GiB},
        }
        # 15% of 4.0 GiB = 0.60 GiB -> n=2 takes 0.44 GiB (ok), n=3 takes 0.88 GiB (> 0.60 GiB)
        self.assertEqual(self.serve.auto_max_running_requests(plan, offload_mamba=False), 2)

    def test_no_hot_lend_mamba_uses_left_for_hot_room(self):
        # Without hot-lend (hot_experts_per_layer=0), promoting Mamba slots cannot shrink hot slots:
        # 1.06 GiB left (< 2 GiB headroom_min) must stay at 1 so 131K prefill keeps full VRAM room.
        plan = {
            "context": 1048576,
            "card_context": 1048576,
            "left_for_hot": 1.06 * GiB,
            "hot_experts_per_layer": 0,
            "terms": {"linear_states": 291 * (1 << 20), "kv_pool": 5.50 * GiB},
        }
        self.assertEqual(self.serve.auto_max_running_requests(plan), 1)
        # On a larger card with > 2 GiB left, it still scales up cleanly
        plan_big = dict(plan, left_for_hot=4.0 * GiB)
        self.assertEqual(self.serve.auto_max_running_requests(plan_big), 4)

    # Static VRAM-only fallback (when host_kv=False or offload_graphs=False)
    def test_static_qwen35_tp2_picks_4(self):
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 9.07 * GiB, "terms": {"linear_states": 0.12 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 4)

    def test_static_qwen35_tp1_picks_2(self):
        # 4.17 GiB left, 0.50 GiB/step -> n=2 takes 12.0% (<=15%) and leaves 3.67 GiB (>=2 GiB)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 4.17 * GiB, "terms": {"linear_states": 0.25 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 2)

    def test_static_fn_iq3s_tp1_picks_1_to_avoid_hot_slot_regression(self):
        # 3.33 GiB left, 0.69 GiB/step -> even n=2 takes 20.7% (>15%), must stay at 1
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 3.33 * GiB, "terms": {"linear_states": 0.44 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 1)

    def test_static_fn_bf16_tp2_picks_2(self):
        # 5.59 GiB left, 0.47 GiB/step -> n=2 takes 8.4% (<=15%); n=3 takes 16.8% (>15%)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 5.59 * GiB, "terms": {"linear_states": 0.22 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, offload_graphs=False), 2)

    def test_static_fn_iq3s_tp2_picks_3(self):
        # 8.05 GiB left, 0.47 GiB/step -> n=3 takes 11.7% (<=15%); n=4 takes 17.5% (>15%)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 8.05 * GiB, "terms": {"linear_states": 0.22 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 3)

    def test_static_fn_nvfp4_tp1_tight_card_picks_1(self):
        plan = {"context": 262144, "card_context": 184320, "left_for_hot": -1.62 * GiB, "terms": {"linear_states": 0.44 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 1)

    def test_static_non_mamba_tp2_picks_4(self):
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 9.14 * GiB, "terms": {"linear_states": 0}}
        self.assertEqual(self.serve.auto_max_running_requests(plan, host_kv=False), 4)


if __name__ == "__main__":
    unittest.main()
