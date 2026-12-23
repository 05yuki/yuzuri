"""Unit tests for fixed hot=0 default under KT_KV_HOT_LEND=1."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))



_CACHED_HL = None


def _import_kt_kv_hot_lend():
    global _CACHED_HL
    if _CACHED_HL is not None:
        return _CACHED_HL
    added = []
    try:
        for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.moe", "sglang.srt.layers.moe.kt_kv_vmm"):
            if name not in sys.modules:
                try:
                    __import__(name)
                except Exception:
                    m = types.ModuleType(name)
                    if name != "sglang.srt.layers.moe.kt_kv_vmm":
                        m.__path__ = []
                    else:
                        m.ENABLED = False
                    sys.modules[name] = m
                    added.append(name)
        parent = sys.modules["sglang.srt.layers.moe"]
        had_attr = hasattr(parent, "kt_kv_vmm")
        if not had_attr:
            parent.kt_kv_vmm = sys.modules["sglang.srt.layers.moe.kt_kv_vmm"]
        from yuzuri.tree.srt.layers.moe import kt_kv_hot_lend as mod
        _CACHED_HL = mod
        return mod
    finally:
        for name in reversed(added):
            sys.modules.pop(name, None)


class TestFixedHotZero(unittest.TestCase):
    def test_cpu_holds_all_allows_zero_fixed_experts(self):
        import torch  # noqa: F401
        mod = _import_kt_kv_hot_lend()

        orig_en, orig_ex, orig_auto, orig_dyn_res = mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO, mod.DYN_RES
        orig_hot_dyn = os.environ.get("KT_HOT_DYNAMIC")
        try:
            mod.ENABLED = True
            mod.EXTRA = 0
            mod.EXTRA_AUTO = True
            os.environ["KT_HOT_DYNAMIC"] = "0"
            w0 = types.SimpleNamespace(num_gpu_experts=0)
            # Even with DYN_RES=False, N=0 means CPU holds all experts.
            mod.DYN_RES = False
            self.assertTrue(mod.cpu_holds_all(w0))
            mod.DYN_RES = True
            self.assertTrue(mod.cpu_holds_all(w0))
            # With KT_HOT_DYNAMIC=1, kt_kv_hot_lend is not active.
            os.environ["KT_HOT_DYNAMIC"] = "1"
            self.assertFalse(mod.cpu_holds_all(w0))
        finally:
            mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO, mod.DYN_RES = orig_en, orig_ex, orig_auto, orig_dyn_res
            if orig_hot_dyn is None:
                os.environ.pop("KT_HOT_DYNAMIC", None)
            else:
                os.environ["KT_HOT_DYNAMIC"] = orig_hot_dyn

    def test_route_uses_minus_one_skip_when_n_zero(self):
        import torch
        mod = _import_kt_kv_hot_lend()

        orig_dyn, orig_dyn_res, orig_rt, orig_chk, orig_mz = (
            mod.DYNAMIC, mod.DYN_RES, mod.ROUTE_TORCH, mod.CHECK, mod._MASK_ZERO
        )
        orig_state = dict(mod.STATE)
        try:
            mod.DYNAMIC = True
            mod.DYN_RES = False
            mod.ROUTE_TORCH = True
            mod.CHECK = 0
            mod._MASK_ZERO = False

            L = types.SimpleNamespace(idx=0, n=0, e=8)
            tbl = torch.full((1, 8), -1, dtype=torch.int64)
            tbl[0, 3] = 0  # expert 3 is lent to slot 0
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
            cpu, slots, _saved, rows = mod.route(wrapper, _DO(_TopK(ids, w)))
            self.assertIsNone(rows)
            # Expert 3 is on GPU -> CPU must see -1 (skip), NOT 0!
            self.assertEqual(cpu.topk_output.topk_ids.tolist(), [[0, -1, 5]])
            self.assertEqual(slots.topk_output.topk_ids.tolist(), [[-1, 0, -1]])
        finally:
            mod.DYNAMIC, mod.DYN_RES, mod.ROUTE_TORCH, mod.CHECK, mod._MASK_ZERO = (
                orig_dyn, orig_dyn_res, orig_rt, orig_chk, orig_mz
            )
            mod.STATE.clear()
            mod.STATE.update(orig_state)

    def test_dyn_table_handles_n_zero_without_index_error(self):
        import torch
        mod = _import_kt_kv_hot_lend()

        orig_dyn_res = mod.DYN_RES
        orig_layers = list(mod.LAYERS)
        orig_state = dict(mod.STATE)
        try:
            mod.DYN_RES = True
            L = types.SimpleNamespace(idx=0, n=0, k=2, held=[3, 5], res_now=[])
            mod.LAYERS[:] = [L]
            mod.STATE.clear()
            mod.STATE["tbl"] = torch.full((1, 8), -1, dtype=torch.int64)
            mod.STATE["rtbl"] = torch.full((1, 8), -1, dtype=torch.int64)
            mod._dyn_table(torch.device("cpu"))
            self.assertEqual(mod.STATE["tbl"][0, 3].item(), 0)
            self.assertEqual(mod.STATE["tbl"][0, 5].item(), 1)
            self.assertTrue((mod.STATE["rtbl"] == -1).all().item())
        finally:
            mod.DYN_RES = orig_dyn_res
            mod.LAYERS[:] = orig_layers
            mod.STATE.clear()
            mod.STATE.update(orig_state)


    def test_load_count_allows_n_zero(self):
        mod = _import_kt_kv_hot_lend()
        orig_en, orig_ex, orig_auto = mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO
        orig_hot_dyn = os.environ.get("KT_HOT_DYNAMIC")
        try:
            mod.ENABLED = True
            mod.EXTRA = 0
            mod.EXTRA_AUTO = True
            os.environ["KT_HOT_DYNAMIC"] = "0"
            self.assertEqual(mod.load_count(0), mod._banks())
            self.assertGreater(mod.load_count(0), 0)
            self.assertEqual(mod.load_count(4), 4 + mod._banks())
            mod.EXTRA = 16
            mod.EXTRA_AUTO = False
            self.assertEqual(mod.load_count(0), 16)
        finally:
            mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO = orig_en, orig_ex, orig_auto
            if orig_hot_dyn is None:
                os.environ.pop("KT_HOT_DYNAMIC", None)
            else:
                os.environ["KT_HOT_DYNAMIC"] = orig_hot_dyn

    def test_drv_settle_resets_period_when_slope_unreliable(self):
        mod = _import_kt_kv_hot_lend()
        orig_drv = dict(mod._DRV)
        orig_env = mod._EVERY_ENV
        orig_world = mod._world
        try:
            mod._EVERY_ENV = False
            mod._world = lambda: 1
            mod._DRV["period"] = 1
            mod._DRV["g"] = None
            mod._DRV["bar"] = 1.5
            mod._DRV["T"] = 100
            mod._drv_settle(1)
            self.assertEqual(mod._DRV["period"], mod.DYN_EVERY)
            self.assertIsNone(mod._DRV["bar"])
            self.assertIsNone(mod._DRV["T"])
        finally:
            mod._DRV.clear()
            mod._DRV.update(orig_drv)
            mod._EVERY_ENV = orig_env
            mod._world = orig_world

    def test_pcie_fp4_hybrid_skips_non_gated_relu2(self):
        # Compile just _register_pcie_fp4_hybrid from kt_ep_methods.py without importing sglang
        src_path = os.path.join(
            os.path.dirname(__file__), "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_ep_methods.py"
        )
        with open(src_path, "r") as f:
            src = f.read()
        start = src.index("_PCIE_FP4_LIB = None")
        end = src.index("\ndef submit(", start)
        ns = {"os": os}
        exec(compile(src[start:end], src_path, "exec"), ns)
        kt_cfg = types.SimpleNamespace(method="MXFP4", hidden_size=4096, intermediate_size=1536)
        layer_ng = types.SimpleNamespace(
            moe_runner_config=types.SimpleNamespace(is_gated=False, activation="relu2")
        )
        ns["_register_pcie_fp4_hybrid"](kt_cfg, None, layer_ng)
        self.assertIsNone(ns["_PCIE_FP4_LIB"])

    def test_nvfp4_hot_zero_checkpoint_loader_routes_to_shadow(self):
        """Verify load_skip_cpu_experts + shadow_param flow when kt_num_gpu_experts == 0 (NVFP4 P0 regression)."""
        mod = _import_kt_kv_hot_lend()
        from yuzuri.hooks import load_skip_cpu_experts as skip_mod

        orig_en, orig_ex, orig_auto = mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO
        orig_skip = skip_mod._SKIP
        orig_state = dict(skip_mod._state)
        orig_hot_dyn = os.environ.get("KT_HOT_DYNAMIC")
        try:
            mod.ENABLED = True
            mod.EXTRA = 0
            mod.EXTRA_AUTO = True
            os.environ["KT_HOT_DYNAMIC"] = "0"
            banks = mod.load_count(0)
            self.assertGreater(banks, 0)

            skip_mod._SKIP = True
            skip_mod._state.clear()
            skip_mod._state["n"] = banks
            skip_mod._state["meta"] = None
            skip_mod._state["skipped"] = 0

            for eid in range(banks):
                key = f"model.layers.0.mlp.experts.{eid}.w13_weight"
                self.assertFalse(skip_mod.cpu_expert_key(key), f"expert {eid} must not be skipped")
            self.assertTrue(skip_mod.cpu_expert_key(f"model.layers.0.mlp.experts.{banks}.w13_weight"))
        finally:
            mod.ENABLED, mod.EXTRA, mod.EXTRA_AUTO = orig_en, orig_ex, orig_auto
            skip_mod._SKIP = orig_skip
            skip_mod._state.clear()
            skip_mod._state.update(orig_state)
            if orig_hot_dyn is None:
                os.environ.pop("KT_HOT_DYNAMIC", None)
            else:
                os.environ["KT_HOT_DYNAMIC"] = orig_hot_dyn

    def test_auto_profile_detects_non_gated_without_model_name(self):
        import json
        import struct
        import tempfile
        import auto_profile as ap

        ap_src = open(ap.__file__).read()
        self.assertNotIn("MistralLarge5ForConditionalGeneration", ap_src)

        with tempfile.TemporaryDirectory() as tmp:
            # Write minimal safetensors header with non-gated w1 + w2 only
            hdr = json.dumps({
                "layers.0.experts.0.w1.weight": {"dtype": "U8", "shape": [4096, 384], "data_offsets": [0, 0]},
                "layers.0.experts.0.w1.weight_scale": {"dtype": "F8_E8M0", "shape": [4096, 24], "data_offsets": [0, 0]},
                "layers.0.experts.0.w2.weight": {"dtype": "U8", "shape": [768, 2048], "data_offsets": [0, 0]},
                "layers.0.experts.0.w2.weight_scale": {"dtype": "F8_E8M0", "shape": [768, 128], "data_offsets": [0, 0]},
            }).encode()
            with open(os.path.join(tmp, "model.safetensors"), "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)) + hdr)
            with open(os.path.join(tmp, "config.json"), "w") as fh:
                json.dump({"architectures": ["SomeFutureModel"]}, fh)
            self.assertTrue(ap._is_non_gated_moe(tmp, tmp))

        with tempfile.TemporaryDirectory() as tmp2:
            hdr2 = json.dumps({
                "layers.0.experts.0.gate_proj.weight": {"dtype": "U8", "shape": [1024, 512], "data_offsets": [0, 0]},
                "layers.0.experts.0.up_proj.weight": {"dtype": "U8", "shape": [1024, 512], "data_offsets": [0, 0]},
                "layers.0.experts.0.down_proj.weight": {"dtype": "U8", "shape": [1024, 512], "data_offsets": [0, 0]},
            }).encode()
            with open(os.path.join(tmp2, "model.safetensors"), "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr2)) + hdr2)
            with open(os.path.join(tmp2, "config.json"), "w") as fh:
                json.dump({"architectures": ["StandardGatedMoE"]}, fh)
            self.assertFalse(ap._is_non_gated_moe(tmp2, tmp2))

    def test_sm120_decode_respects_disable_env_and_gpu_capability(self):
        from yuzuri.hooks import sm120_decode as sm

        orig_en, orig_unsup, orig_lib = sm._ENABLED, sm._UNSUPPORTED, sm._LIB
        orig_force = os.environ.get("YUZURI_SM120_FORCE")
        try:
            os.environ.pop("YUZURI_SM120_FORCE", None)
            sm._ENABLED = False
            sm._UNSUPPORTED = False
            sm._LIB = None
            self.assertIsNone(sm._get_lib())

            # Simulate V100 (sm_70) -> must refuse cleanly
            sm._ENABLED = True
            sm._UNSUPPORTED = False
            if sm.torch is not None:
                orig_avail = sm.torch.cuda.is_available
                orig_cap = sm.torch.cuda.get_device_capability
                try:
                    sm.torch.cuda.is_available = lambda: True
                    sm.torch.cuda.get_device_capability = lambda *a, **k: (7, 0)
                    self.assertFalse(sm._gpu_sm120_ok())
                    self.assertIsNone(sm._get_lib())
                finally:
                    sm.torch.cuda.is_available = orig_avail
                    sm.torch.cuda.get_device_capability = orig_cap
        finally:
            sm._ENABLED, sm._UNSUPPORTED, sm._LIB = orig_en, orig_unsup, orig_lib
            if orig_force is None:
                os.environ.pop("YUZURI_SM120_FORCE", None)
            else:
                os.environ["YUZURI_SM120_FORCE"] = orig_force

    def test_serve_no_hot_invariant_present(self):
        sv_path = os.path.join(os.path.dirname(__file__), "..", "tools", "serve.py")
        sv_src = open(sv_path).read()
        idx_room = sv_src.rindex("hot = max(hot, int(room // per_layer))")
        idx_guard = sv_src.index("if prof.get(\"no_hot\"):\n            hot = 0")
        self.assertGreater(idx_guard, idx_room)


    def test_qwen4_and_dsv41_gguf_auto_profile_hot_zero(self):
        import tempfile, json
        import auto_profile as ap
        # Qwen4 BF16 profile -> hot=0 default under KT_KV_HOT_LEND=1
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 40,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "hidden_size": 2048,
                    "moe_intermediate_size": 512,
                    "max_position_embeddings": 1048576,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                },
            }
            with open(os.path.join(td, "config.json"), "w") as cf:
                json.dump(cfg, cf)
            orig_ef = ap.expert_format
            try:
                ap.expert_format = lambda d: ("BF16", "expert weights BF16")
                prof = ap.build(td, None, None, tp=2)
            finally:
                ap.expert_format = orig_ef
            self.assertEqual(prof["min_hot"], 0)
            self.assertEqual(prof["env"].get("KT_KV_HOT_LEND"), "1")
            self.assertEqual(prof["env"].get("KT_BF16_P12_ARENA"), "1")

        # DeepSeek-V4.1 GGUF (LLAMAFILE) -> hot=0 default + pcie-hybrid enabled on TP=1
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "architectures": ["DeepseekV41ForCausalLM"],
                "num_hidden_layers": 61,
                "n_routed_experts": 384,
                "num_experts_per_tok": 8,
                "hidden_size": 2560,
                "moe_intermediate_size": 2304,
                "max_position_embeddings": 1048576,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "first_k_dense_replace": 1,
                "vocab_size": 129280,
            }
            with open(os.path.join(td, "config.json"), "w") as cf:
                json.dump(cfg, cf)
            orig_ef = ap.expert_format
            try:
                ap.expert_format = lambda d: ("LLAMAFILE", "GGUF files")
                prof = ap.build(td, None, td, tp=1)
            finally:
                ap.expert_format = orig_ef
            self.assertEqual(prof["min_hot"], 0)
            self.assertEqual(prof["env"].get("KT_KV_HOT_LEND"), "1")
            self.assertNotEqual(prof["env"].get("KT_PCIE_HYBRID", "1"), "0")

    def test_gguf_nvme_prefill_enables_buffered_reads_and_bounce_1copy(self):
        sv_path = os.path.join(os.path.dirname(__file__), "..", "tools", "serve.py")
        sv_src = open(sv_path).read()
        self.assertIn('env.setdefault("KT_GGUF_STREAM_DIRECT", "0")', sv_src)
        pl_path = os.path.join(os.path.dirname(__file__), "..", "tools", "plan-launch.py")
        pl_src = open(pl_path).read()
        self.assertIn('_pin_mode != "bounce"', pl_src)

    def test_ple_spill_runs_after_numa_spread(self):
        """Multi-socket hosts should spread experts + PLE across NUMA nodes before spilling PLE to NVMe."""
        pl_path = os.path.join(os.path.dirname(__file__), "..", "tools", "plan-launch.py")
        pl_src = open(pl_path).read()
        numa_idx = pl_src.index("inter = int(c.get(\"moe_intermediate_size\") or 0)")
        ple_idx = pl_src.index("auto_ple_file = False")
        self.assertLess(numa_idx, ple_idx)


if __name__ == "__main__":
    unittest.main()
