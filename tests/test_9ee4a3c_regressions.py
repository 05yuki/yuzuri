"""Regression unit tests for 9ee4a3c review findings and NVFP4 hot=0 shadow preservation."""
import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))


class Test9ee4a3cRegressions(unittest.TestCase):
    def test_full_banks_logical_id_without_offset_and_p2l_remap(self):
        """When full_banks=True and num_gpu_experts > 0, cold_eids must use logical id without subtracting hot."""
        flat_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        num_gpu_experts = 1
        full_banks = True
        # Suppose physical slot 2 holds logical expert 5, physical slot 3 holds logical expert 1
        p2l = torch.tensor([7, 4, 5, 1], dtype=torch.int64)
        cold_mask = flat_ids >= num_gpu_experts
        cold_pos = cold_mask.nonzero(as_tuple=False).squeeze(-1)
        cold_phys = flat_ids[cold_pos].to(torch.int64)
        cold_eids = p2l[cold_phys].to(torch.int64) if full_banks else (cold_phys - num_gpu_experts)
        self.assertEqual(cold_eids.tolist(), [4, 5, 1])

        # Verify source of kt_stream_prefill_mxfp4_ng.py contains full_banks branch without `- self.num_gpu_experts`
        p = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_stream_prefill_mxfp4_ng.py"
        )
        src = open(p).read()
        self.assertIn("self.full_banks = self.dynamic_hot", src)
        self.assertIn("if self.full_banks:", src)
        self.assertIn("p2l[cold_phys]", src)
        self.assertIn("add_routes(out_fp32,", src)

    def test_routed_scaling_factor_skipped_when_deepseek_v2_owns_scaling(self):
        """kt_ep_methods.submit must NOT multiply topk_weights when _yuzuri_scale_in_topk is set (DeepseekV2MoE)."""
        p = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_ep_methods.py"
        )
        src = open(p).read()
        self.assertIn("not hasattr(self, \"_yuzuri_scale_in_topk\")", src)

        # Simulate both DeepseekV2MoE (has _yuzuri_scale_in_topk=False) and NemotronHMoe (no _yuzuri_scale_in_topk)
        layer = types.SimpleNamespace(should_fuse_routed_scaling_factor_in_topk=False)
        cfg = types.SimpleNamespace(routed_scaling_factor=2.5)

        dsv2_method = types.SimpleNamespace(moe_runner_config=cfg, _yuzuri_scale_in_topk=False)
        w = torch.tensor([[0.4, 0.6]])
        if not hasattr(dsv2_method, "_yuzuri_scale_in_topk") and not layer.should_fuse_routed_scaling_factor_in_topk:
            w_dsv2 = w * cfg.routed_scaling_factor
        else:
            w_dsv2 = w
        self.assertTrue(torch.equal(w_dsv2, w))

        nemo_method = types.SimpleNamespace(moe_runner_config=cfg)
        if not hasattr(nemo_method, "_yuzuri_scale_in_topk") and not layer.should_fuse_routed_scaling_factor_in_topk:
            w_nemo = w * cfg.routed_scaling_factor
        else:
            w_nemo = w
        self.assertTrue(torch.allclose(w_nemo, w * 2.5))

    def test_mask_zero_disabled_for_mxfp4_non_gated_method(self):
        """route() must pass -1 (not slot 0 weight 0) for Mxfp4NonGatedMoEMethod even when _MASK_ZERO=True."""
        try:
            from test_fixed_hot_zero import _import_kt_kv_hot_lend
        except ImportError:
            from tests.test_fixed_hot_zero import _import_kt_kv_hot_lend
        mod = _import_kt_kv_hot_lend()

        class Mxfp4NonGatedMoEMethod:
            pass

        orig_dyn, orig_dyn_res, orig_rt, orig_chk, orig_mz = (
            mod.DYNAMIC, mod.DYN_RES, mod.ROUTE_TORCH, mod.CHECK, mod._MASK_ZERO
        )
        orig_state = dict(mod.STATE)
        try:
            mod.DYNAMIC = True
            mod.DYN_RES = False
            mod.ROUTE_TORCH = True
            mod.CHECK = 0
            mod._MASK_ZERO = True  # Even when env says MASK_ZERO=1!

            L = types.SimpleNamespace(idx=0, n=0, e=8, method=Mxfp4NonGatedMoEMethod())
            tbl = torch.full((1, 8), -1, dtype=torch.int64)
            tbl[0, 3] = 0
            mod.STATE.clear()
            mod.STATE["tbl"] = tbl
            mod.STATE["utbl"] = tbl
            mod.STATE["cnt"] = torch.zeros((1, 8), dtype=torch.float32)

            class _TopK:
                def __init__(self, topk_ids, topk_weights):
                    self.topk_ids = topk_ids
                    self.topk_weights = topk_weights
                def _replace(self, **kw):
                    return _TopK(kw.get("topk_ids", self.topk_ids), kw.get("topk_weights", self.topk_weights))

            class _DO:
                def __init__(self, topk_output):
                    self.topk_output = topk_output
                def _replace(self, **kw):
                    return _DO(kw.get("topk_output", self.topk_output))

            wrapper = types.SimpleNamespace(_kt_kv_hot=L)
            ids = torch.tensor([[0, 3, 5]], dtype=torch.int32)
            w = torch.tensor([[0.2, 0.5, 0.3]], dtype=torch.float32)
            _cpu, slots, _saved, _rows = mod.route(wrapper, _DO(_TopK(ids, w)))
            # CPU routes 0 and 5 must be -1 on GPU slots, NOT 0!
            self.assertEqual(slots.topk_output.topk_ids.tolist(), [[-1, 0, -1]])
        finally:
            mod.DYNAMIC, mod.DYN_RES, mod.ROUTE_TORCH, mod.CHECK, mod._MASK_ZERO = (
                orig_dyn, orig_dyn_res, orig_rt, orig_chk, orig_mz
            )
            mod.STATE.clear()
            mod.STATE.update(orig_state)

    def test_nvfp4_res_names_not_filtered_when_n_zero(self):
        p = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_hot_lend.py"
        )
        src = open(p).read()
        self.assertIn("res_names = {nm for _, nm, _ in _per_expert(layer, L.n)} if L.n > 0 else set()", src)


    def test_gguf_pcie_hybrid_registered_when_hot_zero(self):
        p_gguf = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_gguf_hot.py"
        )
        p_ep = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_ep_methods.py"
        )
        with open(p_gguf) as fg, open(p_ep) as fe:
            src_gguf, src_ep = fg.read(), fe.read()
        self.assertIn("def register_pcie_hybrid(self) -> None:", src_gguf)
        self.assertIn("if hasattr(self.gpu_method, \"register_pcie_hybrid\"):", src_ep)
        self.assertIn("self.gpu_method.register_pcie_hybrid()", src_ep)


    def test_stream_prefill_rank1_without_wrapper_does_not_fail(self):
        p = os.path.join(os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_stream_prefill.py")
        with open(p) as f:
            src = f.read()
        self.assertIn("getattr(method, \"tp_rank\", 0) == 0", src)
        self.assertIn("_instance is None and getattr(method, \"tp_rank\", 0) == 0", src)

if __name__ == "__main__":
    unittest.main()
