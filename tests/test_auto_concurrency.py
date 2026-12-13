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

    def test_qwen35_tp2_picks_4(self):
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 9.07 * GiB, "terms": {"linear_states": 0.12 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 4)

    def test_qwen35_tp1_picks_2(self):
        # 4.17 GiB left, 0.50 GiB/step -> n=2 takes 12.0% (<=15%) and leaves 3.67 GiB (>=2 GiB)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 4.17 * GiB, "terms": {"linear_states": 0.25 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 2)

    def test_fn_iq3s_tp1_picks_1_to_avoid_hot_slot_regression(self):
        # 3.33 GiB left, 0.69 GiB/step -> even n=2 takes 20.7% (>15%), must stay at 1
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 3.33 * GiB, "terms": {"linear_states": 0.44 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 1)

    def test_fn_bf16_tp2_picks_2(self):
        # 5.59 GiB left, 0.47 GiB/step -> n=2 takes 8.4% (<=15%); n=3 takes 16.8% (>15%)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 5.59 * GiB, "terms": {"linear_states": 0.22 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 2)

    def test_fn_iq3s_tp2_picks_3(self):
        # 8.05 GiB left, 0.47 GiB/step -> n=3 takes 11.7% (<=15%); n=4 takes 17.5% (>15%)
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 8.05 * GiB, "terms": {"linear_states": 0.22 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 3)

    def test_fn_nvfp4_tp1_tight_card_picks_1(self):
        plan = {"context": 262144, "card_context": 184320, "left_for_hot": -1.62 * GiB, "terms": {"linear_states": 0.44 * GiB}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 1)

    def test_non_mamba_tp2_picks_4(self):
        plan = {"context": 262144, "card_context": 262144, "left_for_hot": 9.14 * GiB, "terms": {"linear_states": 0}}
        self.assertEqual(self.serve.auto_max_running_requests(plan), 4)


if __name__ == "__main__":
    unittest.main()
