"""Check graph lifetime and warm-up isolation without a CUDA installation."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from yuzuri.tree.srt.layers.moe._kt_common import stream_group_graph


class StreamGraphTests(unittest.TestCase):
    def setUp(self):
        self.torch = MagicMock()
        self.torch.cuda.CUDAGraph.side_effect = object
        self.owner = SimpleNamespace(
            _graph_use={}, _graphs={}, _capture_stream=MagicMock(), _graph_pool=object(),
            _group_body=MagicMock(), device="cuda:0",
        )
        self.inputs = {"acc": object(), "out": object()}
        self.gin = {}
        modules = patch.dict(sys.modules, torch=self.torch)
        modules.start()
        self.addCleanup(modules.stop)

    def capture(self, key):
        self.gin[key[0]] = self.inputs
        return stream_group_graph(self.owner, key, (None, key[1], 0, 2), self.inputs, 1,
                                  row_inputs=self.gin)

    def test_warmup_and_hit(self):
        graph = self.capture((64, 0))
        self.assertIs(self.capture((64, 0)), graph)
        warm, capture = self.owner._group_body.call_args_list
        self.assertIs(warm.args[-1]["acc"], self.torch.zeros_like.return_value)
        self.assertIs(warm.args[-1]["out"], self.inputs["out"])
        self.assertIs(capture.args[-1], self.inputs)
        self.torch.cuda.synchronize.assert_not_called()

    def test_layout_and_eviction(self):
        for key in [(128, 0), (16, 0), (16, 1), (32, 0, 2, "a"), (32, 0, 2, "b")]:
            self.capture(key)
        self.assertEqual(set(self.owner._graphs), {(128, 0), (32, 0, 2, "a"), (32, 0, 2, "b")})
        self.assertEqual(set(self.gin), {128, 32})
        self.torch.cuda.synchronize.assert_called_once_with(self.owner.device)
