"""Check scheduling, padding and independently computed expert sums."""
import contextlib
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from yuzuri.tree.srt.layers.moe import _kt_stream_engine as engine


class EngineTests(unittest.TestCase):
    def test_cache_replacements(self):
        # Physical IDs are unrelated to the checkpoint's logical cache keys.
        ids = [2, 0, 3, 1]
        cached = {2, 3}.__contains__
        self.assertEqual(engine.cache_replacements([0, 0, 9, 10, 17], range(4), ids, cached), {0: 2, 1: 3})
        self.assertFalse(engine.cache_replacements([0, 2, 4, 6, 8], range(4), ids, cached))
        self.assertFalse(engine.cache_replacements([0, 10, 10], range(2), [0, 2], cached))
        self.assertFalse(engine.cache_replacements([0, 0, 1], range(2), [2, 0], lambda _: False))

    def test_cache_transfer_order(self):
        choose = engine.cache_replacements
        self.assertEqual(choose([0, 1, 10, 10, 17], range(4), range(4),
                                {0, 2}.__contains__), {1: 0, 3: 2})
        self.assertEqual(choose([0, 1, 4, 12], range(3), range(3),
                                {0}.__contains__), {2: 0})

    def test_cache_transfer_fence(self):
        events = []
        done = NS(synchronize=lambda: events.append("done"))
        def promote(old, new, data, offsets):
            events.append((old, new))
            return old != 2
        self.assertEqual(engine.commit_cache_reads([(1, 3, None, []), (2, 4, None, [])], done, promote), 1)
        self.assertEqual(events, ["done", (1, 3), (2, 4)])

    def test_exit_releases_live_graphs_once(self):
        owner = NS(device=1, _graphs={1: object()})
        with patch.object(torch.cuda, "synchronize") as sync:
            engine._release_stream_graphs(lambda: None)
            engine._release_stream_graphs(lambda: owner)
            engine._release_stream_graphs(lambda: owner)
            sync.assert_called_once_with(1)
        self.assertFalse(owner._graphs)

    def test_prefetched_and_short_groups(self):
        for depth in (2, 3, 5):
            for last in range(3, 26):
                groups = engine.expert_groups(3, last, 4)
                self.assertEqual([e for group in groups for e in group], list(range(3, last)))
                for pref in (set(), set(range(min(depth - 1, len(groups))))):
                    slots = [NS(current=None) for _ in range(depth)]
                    for i in pref:
                        slots[i].current = groups[i]

                    def stage(i, group, slots=slots, depth=depth):
                        slot = slots[i % depth]
                        self.assertIsNone(slot.current)
                        slot.current = group

                    seen = []
                    for i, group, slot in engine.staged_groups(slots, groups, stage, pref):
                        self.assertEqual(slot.current, group)
                        slot.current = None
                        seen.append(i)
                    self.assertEqual(seen, list(range(len(groups))))

    def test_replay_order(self):
        calls = Mock()
        slot = NS(dma_done=object(), compute_done=calls.done, compute_used=False)
        engine.replay(slot, calls.stream, calls.graph, {"moe_enq": 0}, "moe_enq")
        self.assertEqual([c[0] for c in calls.mock_calls], ["stream.wait_event", "graph.replay", "done.record"])
        self.assertTrue(slot.compute_used)

    def test_fill_reused_graph(self):
        g = {key: torch.ones(6, 2) for key in ("x", "w", "acc", "ids")}
        ids = torch.tensor([[1, 2], [0, 1]])
        engine.fill_inputs(g, torch.ones(2, 2), ids, torch.ones(2, 2))
        self.assertTrue(torch.equal(g["ids"][:2], ids))
        self.assertTrue((g["ids"][2:] == -1).all())
        for key in ("x", "w", "acc"):
            self.assertFalse(g[key][2:].any())
        self.assertFalse(g["acc"].any())

    def test_grow_graph_inputs(self):
        lend = NS(ENABLED=True, scratch_region=contextlib.nullcontext)
        with patch.dict(sys.modules, {"sglang.srt.layers.moe": NS(kt_lend=lend)}), patch("torch.cuda.synchronize"):
            for drop in (False, True):
                owner = NS(_gin_base={}, _gin={1: True}, _graphs={1: True}, _graph_use={1: True})
                def view(n, owner=owner, drop=drop):
                    return engine.input_view(owner, "ids", n, (n, 2), torch.int32, "cpu", 4096, drop_old=drop)
                old = view(100)
                self.assertEqual(view(4096).data_ptr(), old.data_ptr())
                self.assertNotEqual(view(4097).data_ptr(), old.data_ptr())
                for cache in (owner._gin, owner._graphs, owner._graph_use):
                    self.assertEqual(bool(cache), not drop)

    def test_input_view_without_lending(self):
        owner = NS(_gin_base={})
        lend = NS(ENABLED=False, scratch_region=contextlib.nullcontext)
        with patch.dict(sys.modules, {"sglang.srt.layers.moe": NS(kt_lend=lend)}):
            view = engine.input_view(owner, "ids", 3, (3, 2), torch.int32, "cpu", 4096, drop_old=False)
        base = owner._gin_base["ids"]
        self.assertEqual(base.numel(), 2048 * 2 * view.element_size())
        self.assertEqual(view.data_ptr(), base.data_ptr())
        self.assertEqual(view.shape, (3, 2))
        self.assertEqual(view.dtype, torch.int32)

    def test_cutlass_workspace(self):
        owner = NS(K=64, N=128, _activation_type=7, _tp_size=2, _tp_rank=1,
                   _ep_size=1, _ep_rank=0, _use_fused_finalize=True)
        size = Mock(return_value=513)
        module = NS(cutlass_fused_moe_workspace_size=size)
        region = Mock(return_value=contextlib.nullcontext())
        with patch.dict(sys.modules, {"flashinfer.fused_moe": module}):
            nbytes = engine.cutlass_workspace(owner, 32, 8, torch.empty(3, 4), "cpu", torch.uint8, region)
        size.assert_called_once_with(
            32, 64, 128, 8, 4, x_dtype=torch.bfloat16, weight_dtype=torch.uint8,
            output_dtype=torch.bfloat16, activation_type=7, tp_size=2, tp_rank=1,
            ep_size=1, ep_rank=0, use_fused_finalize=True, device="cpu")
        region.assert_called_once_with()
        self.assertEqual(nbytes, 513)
        self.assertEqual(owner._workspace_tokens, 32)
        self.assertEqual(owner._workspace.dtype, torch.uint8)
        self.assertEqual(owner._workspace.numel(), nbytes)

    def test_reference_clamp_and_duplicate_routes(self):
        x = torch.tensor([[1., 2.], [-1., 3.]])
        ids = torch.tensor([[0, 0], [1, -1]])
        w = torch.tensor([[.25, .75], [.5, 0.]])
        load = Mock(return_value=(torch.eye(2),) * 3)
        ref, used = engine.reference_sum(x, ids, w, x, range(4), load, 1.)
        expected = torch.nn.functional.silu(x.clamp(max=1)) * x.clamp(-1, 1)
        expected[1] *= .5
        torch.testing.assert_close(ref, expected)
        self.assertEqual(used, 2)
        self.assertEqual(load.call_count, 2)
