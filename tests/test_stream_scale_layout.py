"""CPU checks for the streamer's arena format selection without importing CUDA."""
import ast
from pathlib import Path
import unittest


def load_helpers():
    path = Path(__file__).resolve().parents[1] / "python/yuzuri/tree/srt/layers/moe/kt_stream_prefill.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_rank_segments", "_uses_e8m0_arenas"}]
    ns = {}
    exec(compile(tree, str(path), "exec"), ns)
    return ns["_rank_segments"], ns["_uses_e8m0_arenas"]


segments, detect = load_helpers()


def part(stride):
    return [(None, 0)] * 3 + [(None, stride)] * 3


class ScaleLayoutTests(unittest.TestCase):
    def test_part_stride_is_independent_of_rank_slice(self):
        for world, parts in [(2, 1), (2, 2), (1, 2), (1, 4), (4, 1)]:
            for rank in range(world):
                segs = segments(rank, world, parts, 2048)
                for width in (1, 4):
                    with self.subTest(world=world, parts=parts, rank=rank, width=width):
                        stride = (2048 // parts) * (4096 // 32) * width
                        self.assertEqual(detect({0: [part(stride)] * len(segs)}, segs, 4096, True), width == 1)

    def test_non_mmq_requires_float_scales(self):
        segs = segments(0, 2, 2, 2048)
        with self.assertRaisesRegex(RuntimeError, "KT_MXFP4_SCALE_ARENA_E8M0=0"):
            detect({0: [part(1024)]}, segs, 32, False)
        self.assertFalse(detect({0: [part(4096)]}, segs, 32, False))
        self.assertFalse(detect({}, segs, 32, False))

    def test_reject_mixed_and_short_scales(self):
        segs = segments(0, 2, 2, 2048)
        for arena in ({0: [part(1024)], 1: [part(4096)]}, {0: [part(512)]}, {0: []}):
            with self.assertRaises(RuntimeError):
                detect(arena, segs, 32, True)
