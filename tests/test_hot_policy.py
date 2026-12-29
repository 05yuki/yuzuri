"""CPU-only tests for dynamic expert selection and decode measurements."""
from types import SimpleNamespace
import unittest

import numpy as np

from yuzuri.tree.srt.layers.moe import _kt_hot_policy as policy


def layer(idx, held, *, gguf=False, ep=False):
    method = SimpleNamespace(ep=ep, rank=1, world=2)
    if gguf:
        method.reader, method.fill_experts = object(), object()
    return SimpleNamespace(idx=idx, method=method, k=len(held), held=held,
                           n=1, res_t=object(), res_held=[0], res_now=[0])


class HotPolicyTests(unittest.TestCase):
    def test_unequal_spare_agrees_before_lending(self):
        for pair, expected in [((-1, 12), 8), ((6, 12), 2), ((12, 15), 1)]:
            for i, spare in enumerate(pair):
                def reduce_min(v):
                    return [min(v[0], max(0, pair[1-i]))]
                self.assertEqual(policy.lend_min_bytes(8, spare, reduce_min), expected)

    def test_preview_requires_every_rank(self):
        for world in (1, 2, 4):
            for votes in range(world + 1):
                self.assertEqual(policy.preview_steps(28, votes, world), 27 if votes == world else 0)
            self.assertEqual(policy.preview_steps(1, world, world), 0)

    def test_read_only_preview_and_regrow(self):
        scores = np.array([[4., 2.]])
        seen = np.array([[0., 4.]])
        self.assertEqual(policy.preview_scores(scores, seen, 8, 8).tolist(), [[2., 5.]])
        self.assertEqual(scores.tolist(), [[4., 2.]])
        self.assertEqual(seen.tolist(), [[0., 4.]])
        counts = np.array([10., 2., 5., 0., 2.])
        self.assertEqual(policy.regrow_order(counts, 1, 2, [2, 3]), [3, 1, 2])
        self.assertEqual(policy.regrow_order(counts * 0, 1, 2, [2, 3]), [2, 3])

    def test_regrow_counts_exclude_previous_request(self):
        start = (3, np.array([500., 1.]))
        now = np.array([501., 4.])
        self.assertEqual(policy.regrow_counts(now, 3, start).tolist(), [1., 3.])
        self.assertEqual(now.tolist(), [501., 4.])
        self.assertEqual(policy.regrow_counts(np.array([0., 5.]), 4, start).tolist(), [0., 5.])

    def test_cached_regrowth_keeps_pop_priority(self):
        order = [1, 2, 3, 4]
        self.assertEqual(policy.cached_regrowth(order, 2, {1, 3}.__contains__), ([1, 3], 2))
        self.assertEqual(policy.cached_regrowth(order, 3, lambda _: False), ([], 4))
        self.assertEqual(policy.cached_regrowth(order, 1, lambda _: True), ([4], 0))

    def test_regrow_prefill_breaks_only_ties(self):
        counts = np.array([1., 1., 0., 2.])
        bounds = [0, 1, 11, 99, 99]
        self.assertEqual(policy.regrow_order(counts, 0, 2, [], [], bounds), [1, 3])
        self.assertEqual(policy.regrow_order(counts, 0, 2, [], [3], bounds), [0, 1])

    def test_partial_regrowth_avoids_surviving_experts(self):
        counts = np.array([99., 5., 9., 3., 1.])
        old = [3, 4, 2, 3]
        self.assertEqual(policy.regrow_order(counts, 1, 2, old, [2, -1]), [4, 3, 1])
        self.assertEqual(policy.regrow_order(counts * 0, 1, 2, old, [2]), [4, 3])
        self.assertEqual(old, [3, 4, 2, 3])

    def test_mid_window_publication(self):
        held = np.array([[False, True], [False, False]])
        seen = np.array([[9, 8], [4, 1]])
        before = np.array([[3, 1], [4, 2]])
        ids = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self.assertEqual(policy.published_hits(seen, before, ids, held), 6)

    def test_period_and_pause(self):
        d = policy.new_driver(4)
        windows = [policy.advance(d, t, 16) for t in (0, 1, 2, 3, 4, 5, 6, 100)]
        self.assertEqual([w for w in windows if w], [(4, None), (4, (1, 4))])
        self.assertEqual(d["win"], (None, 4))
        self.assertEqual(d["f"], 1)

    def test_slope_and_fixed_period(self):
        d = policy.new_driver(8)
        for x in range(4):
            policy.observe_window(d, x, 1 + 2 * x)
        self.assertEqual(d["g"], 2)
        d.update(r0=32, b=1, q=1, s=1)
        self.assertEqual(policy.proposal(d, [], False, 32, False)[:3], (True, 4, 8))
        self.assertEqual(policy.proposal(d, [], False, 32, True)[:3], (True, 8, 16))

    def test_rank_ties_and_resident_rows(self):
        L = layer(0, [-1], ep=True)
        swaps, moved = policy.select_swaps(
            policy.new_driver(4), [L], np.array([[1., 5., 99., 5.]]), 2,
            resident=True, hysteresis=1, cap=0,
        )
        self.assertEqual(swaps, [(L, 0, 0, -1, 1), (L, 1, 0, 0, 3)])
        self.assertEqual(moved, 14.5)
        self.assertEqual((L.held, L.res_held), ([-1], [0]))
        L.held[0] = 1
        mask = policy.held_mask([L], (1, 4), True, {(0, 1)})
        self.assertEqual(mask.tolist(), [[True, False, False, False]])

    def test_cap_only_limits_gguf(self):
        layers = [layer(i, [1], gguf=i < 2) for i in range(3)]
        swaps, _ = policy.select_swaps(
            policy.new_driver(4), layers, np.array([[0., 1., 3.], [0., 1., 7.], [0., 1., 2.]]),
            1, resident=False, hysteresis=1, cap=1,
        )
        self.assertEqual([s[0].idx for s in swaps], [1, 2])

    def test_proposal_caps_period_while_g_is_noisy(self):
        d = policy.new_driver(32)
        d.update(g=20e-6, g_se=5e-6, r0=2.5e-3, b=1.5e-4, q=1e-4, s=1e-2)
        ok, P, _, _ = policy.proposal(d, [], False, 256, False, default_period=32)
        self.assertTrue(ok)
        self.assertEqual(P, 32)
        d["g_se"] = 2e-6
        ok, P, _, _ = policy.proposal(d, [], False, 256, False, default_period=32)
        self.assertTrue(ok)
        self.assertEqual(P, 128)

    def test_reset_after_regrow_and_invalidate_window(self):
        d = policy.new_driver(32)
        d.update(
            period=118, since=45, t_call=12.0, gap_sum=1.0, gap_max=0.5, gaps=10,
            win=(0.01, 118), last_xy=(5.0, 0.01), masks=["stale1", "stale2"],
            g=37e-6, g_se=2e-6, r0=2.3e-3, b=1.5e-4, q=1e-4, s=1e-2,
        )
        policy.invalidate_window(d)
        self.assertEqual(d["masks"], [])
        self.assertIsNone(d["last_xy"])

        d["masks"] = ["stale"]
        d["last_xy"] = (4.0, 0.02)
        policy.reset_after_regrow(d, 32, False)
        self.assertEqual(d["period"], 32)
        self.assertEqual(d["since"], 0)
        self.assertEqual(d["masks"], [])
        self.assertIsNone(d["win"])
        self.assertIsNone(d["last_xy"])
        self.assertIsNone(d["t_call"])
        self.assertIsNone(d["q"])
        self.assertIsNone(d["s"])
        self.assertEqual((d["g"], d["r0"], d["b"]), (37e-6, 2.3e-3, 1.5e-4))
        ok, P, _, _ = policy.proposal(d, [], False, 256, False, default_period=32)
        self.assertTrue(ok)
        self.assertEqual(P, 32)
