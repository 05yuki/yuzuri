"""Exercise post-load registration without loading CUDA or SGLang."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


class RegistrationTests(unittest.TestCase):
    def test_post_load_registration(self):
        path = (Path(__file__).resolve().parents[1] / "python/yuzuri/tree/srt/layers/moe/kt_ep_methods.py")
        spec = importlib.util.spec_from_file_location("kt_methods_test", path)
        mod = importlib.util.module_from_spec(spec)
        moe = "sglang.srt.layers.moe"
        modules = {name: MagicMock() for name in (
            "torch", moe, moe + ".kt_ep_wrapper", moe + ".kt_handoff_pack", moe + ".kt_stream_prefill"
        )}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, KT_PCIE_HYBRID="1"):
            spec.loader.exec_module(mod)
            for size, rank, hot, gguf, expected in (
                (2, 0, 0, False, 0), (2, 0, 2, False, 0), (2, 1, 0, False, 0),
                (None, 0, 0, False, 0), (1, 0, 0, False, 1), (1, 0, 0, True, 1),
            ):
                with self.subTest(size=size, rank=rank, hot=hot, gguf=gguf):
                    layer = SimpleNamespace()
                    if size is not None:
                        layer.moe_tp_size = size
                    mod._register_pcie_fp4_hybrid = MagicMock()
                    gpu = SimpleNamespace()
                    if gguf:
                        gpu.register_pcie_hybrid = MagicMock()
                    wrapper = SimpleNamespace(tp_rank=rank, wrapper=None, num_gpu_experts=hot,
                                              gpu_method=gpu, kt_config=SimpleNamespace(layer_idx=0))
                    mod.process_weights_after_loading(wrapper, layer)
                    self.assertEqual(mod._register_pcie_fp4_hybrid.call_count, 0 if gguf else expected)
                    if gguf:
                        self.assertEqual(gpu.register_pcie_hybrid.call_count, expected)
