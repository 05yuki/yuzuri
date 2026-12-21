"""Exercise real async H2D, slot reuse and graph capture on every visible CUDA device."""
import unittest
from types import SimpleNamespace

import torch

from yuzuri.tree.srt.layers.moe import _kt_stream_engine as engine
from yuzuri.tree.srt.layers.moe._kt_common import stream_group_graph


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class StreamTests(unittest.TestCase):
    def test_graph_and_transfer_order(self):
        for rank in range(torch.cuda.device_count()):
            for depth in (2, 3, 5):
                with self.subTest(rank=rank, depth=depth), torch.cuda.device(rank):
                    self.check_pipeline(rank, depth)

    def check_pipeline(self, rank, depth):
        device = torch.device("cuda", rank)
        transfer = torch.cuda.Stream(device)
        compute = torch.cuda.current_stream(device)
        slots = [SimpleNamespace(data=torch.empty(4096, device=device), compute_used=False,
                                 dma_done=torch.cuda.Event(), compute_done=torch.cuda.Event())
                 for _ in range(depth)]
        groups = engine.expert_groups(3, 38, 4)
        host = torch.arange(len(groups) * 4096, dtype=torch.float32, pin_memory=True).view(-1, 4096)
        acc = torch.zeros(4096, device=device)
        stats = {"graph_enq": 0.}

        def body(i, inputs):
            inputs["acc"].add_(slots[i % depth].data)

        owner = SimpleNamespace(_graphs={}, _graph_use={}, device=device, _group_body=body,
                                _capture_stream=torch.cuda.Stream(device), _graph_pool=torch.cuda.graph_pool_handle())

        def stage(i, group):
            slot = slots[i % depth]
            with torch.cuda.stream(transfer):
                if slot.compute_used:
                    transfer.wait_event(slot.compute_done)
                slot.data.copy_(host[i], non_blocking=True)
                slot.dma_done.record(transfer)

        transfer.wait_stream(compute)
        for _ in range(4):
            acc.zero_()
            for i, group, slot in engine.staged_groups(slots, groups, stage):
                compute.wait_event(slot.dma_done)
                graph = stream_group_graph(owner, (4096, i), (i,), {"acc": acc}, 1)
                engine.replay(slot, compute, graph, stats)
            torch.testing.assert_close(acc.cpu(), host.sum(0), atol=0, rtol=0)
            host.add_(1)
        self.assertEqual(len(owner._graphs), len(groups))


if __name__ == "__main__":
    unittest.main()
