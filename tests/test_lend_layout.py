"""CPU checks for weight rebinding and KV/SWA page ownership."""
import runpy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from yuzuri.tree.srt.layers.moe import kt_lend as lend


def load_pool():
    moe = SimpleNamespace(kt_kv_vmm=SimpleNamespace(ENABLED=False))
    with patch.dict(sys.modules, {"sglang.srt.layers.moe": moe}):
        return SimpleNamespace(**runpy.run_module("yuzuri.tree.srt.layers.moe.kt_kv_prefill_lend"))


class LendTests(unittest.TestCase):
    def test_owner_and_parameter_views(self):
        layer = torch.nn.Module()
        for name in ("inner", "weight"):
            layer.register_parameter(name, torch.nn.Parameter(torch.zeros(1)))
        span = torch.arange(6, dtype=torch.float32).view(torch.uint8)
        layout = [
            ("owner", layer, "packed", (4,), torch.float32, 0, 16,
             [lend._inner_record("inner", layer.inner, 4)]),
            ("param", "weight", (2,), torch.float32, 16, 8),
        ]
        with patch.dict(lend.STATE, device="cpu", pf_quiet=1):
            lend._point(layer, span, layout)
            self.assertEqual(layer.inner.data_ptr(), layer.packed[1:].data_ptr())
            self.assertEqual(layer.weight.tolist(), [4, 5])
            lend._pfonly_empty(layer, layout, 16)
            lend._point(layer, span, layout, limit=16)
            self.assertEqual(layer.weight.numel(), 0)
            with self.assertRaises(AttributeError):
                lend._point(layer, span, [("param", "missing", (2,), torch.float32, 16, 8)])
            self.assertEqual(lend.STATE["pf_quiet"], 1)

    def test_whole_chunks_use_supplied_pool_and_offset(self):
        pool = load_pool()
        tensors = [(torch.empty(24), 2, 4, 2)]
        mark = torch.tensor([0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(pool._whole_chunks(tensors, mark, 10, "cpu"), [(0, 2, 8), (0, 14, 4)])

    def test_extend_and_decode_forward_original_arguments(self):
        pool = load_pool()
        calls = []
        forward = lambda *args, **kwargs: (args, kwargs)
        a = SimpleNamespace(page_size=4, alloc_extend=forward, alloc_decode=forward)
        state = {"lent": torch.tensor([1])}
        pool._install_allocator_hooks(a, state, lambda n, why: calls.append((n, why)), None)
        args = ([2], None, [10], None, None, 8)
        self.assertEqual(a.alloc_extend(*args, num_new_pages=2), (args, {"num_new_pages": 2}))
        self.assertEqual(a.alloc_decode(seq_lens=[1, 2]), ((), {"seq_lens": [1, 2]}))
        state["lent"] = None
        a.alloc_extend(*args)
        self.assertEqual(calls, [(5, "alloc_extend"), (3, "alloc_decode")])

    def test_pool_specific_clear_and_partial_allocator(self):
        pool = load_pool()
        for swa in (False, True):
            events = []
            a = SimpleNamespace(page_size=4, free_pages=torch.tensor([1, 2]),
                                release_pages=torch.tensor([3, 4]), available_size=lambda: 8,
                                alloc=lambda n: n, clear=lambda: events.append("clear"))
            state = pool.SWA if swa else pool.STATE
            state.update(lent=torch.tensor([2, 4]), n=4)
            wrap = pool._wrap_swa if swa else pool._wrap_allocator
            with patch.dict(wrap.__globals__, restore=lambda why: events.append("restore"), _wrap_budget=lambda: None):
                wrap(a)
                wrap(a)
                self.assertEqual(a.available_size(), 16)
                self.assertFalse(hasattr(a, "alloc_decode"))
                self.assertEqual(a.alloc(3), 3)
                a.clear()
                if swa:
                    self.assertEqual(a.free_pages.tolist(), [1])
                    self.assertEqual(a.release_pages.tolist(), [3])
                    self.assertEqual(events, ["clear"])
                else:
                    self.assertEqual(events, ["restore", "clear"])
