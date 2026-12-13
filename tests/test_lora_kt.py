import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest

from yuzuri.hooks import _seam, lora_kt


class TestLoraKt(unittest.TestCase):
    def test_targets_and_routed(self):
        names = [
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight",
            "base_model.model.model.layers.3.linear_attn.in_proj_qkv.lora_A.weight",
            "base_model.model.model.layers.3.linear_attn.in_proj_z.lora_B.weight",
            "base_model.model.model.layers.3.linear_attn.out_proj.lora_A.weight",
            "base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_A.weight",
            "base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_B.weight",
        ]
        self.assertEqual(
            lora_kt.targets_of(names),
            [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
                "self_attn.q_proj",
                "shared_expert.down_proj",
                "shared_expert.gate_proj",
            ],
        )
        self.assertEqual(lora_kt.routed_of(names), [])

        routed = names + [
            "base_model.model.model.layers.3.mlp.experts.17.gate_proj.lora_A.weight",
            "base_model.model.model.layers.3.mlp.experts.gate_up_proj.lora_B.weight",
        ]
        self.assertEqual(len(lora_kt.routed_of(routed)), 2)

    def test_safetensors_names(self):
        hdr = json.dumps({
            "__metadata__": {"format": "pt"},
            "model.layers.0.self_attn.v_proj.lora_A.weight": {"dtype": "BF16", "shape": [8, 16], "data_offsets": [0, 256]},
        }).encode("utf-8")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "adapter_model.safetensors")
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)))
                f.write(hdr)
            self.assertEqual(
                lora_kt.adapter_names(d),
                ["model.layers.0.self_attn.v_proj.lora_A.weight"],
            )

    def test_inner_hidden_dim_and_without(self):
        class DummyLayer:
            pass

        class DummyMoE:
            pass

        class Inner:
            def get_hidden_dim(self, name):
                return (128, 256)

        class Outer:
            def __init__(self):
                self.model = Inner()
                self._mods = [("a", DummyLayer()), ("m", DummyMoE())]

            def named_modules(self):
                yield from self._mods

        o = Outer()
        self.assertEqual(lora_kt.inner_hidden_dim(o), "model")
        self.assertEqual(o.get_hidden_dim("qkv_proj"), (128, 256))
        self.assertIsNone(lora_kt.inner_hidden_dim(o))

        with lora_kt.without(o, DummyMoE):
            self.assertEqual([n for n, _ in o.named_modules()], ["a"])
        self.assertEqual([n for n, _ in o.named_modules()], ["a", "m"])

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_mirror_wrapped_params(self):
        import torch
        import torch.nn as nn

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.empty(0))
                self.p12_sm = nn.Parameter(torch.zeros(4, dtype=torch.uint8), requires_grad=False)
                self.p12_ex = nn.Parameter(torch.zeros(2, dtype=torch.uint8), requires_grad=False)

        class Wrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base_layer = base
                self.weight = base.weight

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = Wrapper(Base())

        layer = Layer()
        with self.assertRaises(AttributeError):
            layer.get_parameter("proj.p12_sm")

        n = lora_kt.mirror_wrapped_params(layer)
        self.assertEqual(n, 2)
        self.assertIs(layer.get_parameter("proj.p12_sm"), layer.proj.base_layer.p12_sm)
        self.assertIs(layer.get_parameter("proj.p12_ex"), layer.proj.base_layer.p12_ex)

        # Updating .data via wrapper path updates base_layer parameter in place (kt_lend contract)
        new_buf = torch.ones(4, dtype=torch.uint8)
        layer.get_parameter("proj.p12_sm").data = new_buf
        self.assertEqual(layer.proj.base_layer.p12_sm.data_ptr(), new_buf.data_ptr())

    def test_normalize_gdn_qkvz_targets(self):
        self.assertEqual(
            lora_kt.normalize_gdn_qkvz_targets({"qkv_proj", "in_proj_qkv", "in_proj_z", "out_proj"}),
            {"qkv_proj", "in_proj_qkvz", "out_proj"},
        )
        self.assertEqual(
            lora_kt.normalize_gdn_qkvz_targets({"in_proj_qkv"}),
            {"in_proj_qkvz"},
        )
        self.assertEqual(
            lora_kt.normalize_gdn_qkvz_targets({"qkv_proj", "o_proj"}),
            {"qkv_proj", "o_proj"},
        )

    def test_rslora_scaling(self):
        self.assertAlmostEqual(lora_kt.rslora_scaling(32, 32, False), 1.0)
        self.assertAlmostEqual(lora_kt.rslora_scaling(32, 32, True), 32.0 / math.sqrt(32))
        self.assertAlmostEqual(lora_kt.rslora_scaling(16, 64, True), 2.0)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_normalize_gdn_qkv_z_weights_mathematical_equivalence(self):
        import torch

        torch.manual_seed(0)
        r, hidden = 4, 16
        key_dim, val_dim = 8, 12  # output_sizes = [8, 8, 12, 12] -> qkv=28, z=12, total=40
        qkv_dim, z_dim = 2 * key_dim + val_dim, val_dim

        a_qkv = torch.randn(r, hidden)
        b_qkv = torch.randn(qkv_dim, r)
        a_z = torch.randn(r, hidden)
        b_z = torch.randn(z_dim, r)

        weights = {
            "base_model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_qkv.clone(),
            "base_model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_qkv.clone(),
            "base_model.model.layers.0.linear_attn.in_proj_z.lora_A.weight": a_z.clone(),
            "base_model.model.layers.0.linear_attn.in_proj_z.lora_B.weight": b_z.clone(),
        }
        lora_kt.normalize_gdn_qkv_z_weights(weights, qkv_dim=qkv_dim, z_dim=z_dim)

        a_key = "base_model.model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight"
        b_key = "base_model.model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight"
        self.assertEqual(set(weights.keys()), {a_key, b_key})
        a_packed = weights[a_key]
        b_packed = weights[b_key]
        self.assertEqual(tuple(a_packed.shape), (4 * r, hidden))
        self.assertEqual(tuple(b_packed.shape), (qkv_dim + z_dim, r))

        # Simulate 4-slice MergedColumnParallelLinearWithLoRA forward: slices [q, k, v, z]
        x = torch.randn(5, hidden)
        expected = torch.cat([x @ a_qkv.T @ b_qkv.T, x @ a_z.T @ b_z.T], dim=-1)

        slice_dims = [key_dim, key_dim, val_dim, val_dim]
        b_slices = b_packed.split(slice_dims, dim=0)
        a_slices = a_packed.split(r, dim=0)
        got = torch.cat([x @ a_s.T @ b_s.T for a_s, b_s in zip(a_slices, b_slices)], dim=-1)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_normalize_gdn_qkv_or_z_only(self):
        import torch

        r, hidden, qkv_dim, z_dim = 4, 16, 28, 12
        # qkv-only adapter
        w1 = {
            "model.layers.1.linear_attn.in_proj_qkv.lora_A.weight": torch.ones(r, hidden),
            "model.layers.1.linear_attn.in_proj_qkv.lora_B.weight": torch.ones(qkv_dim, r),
        }
        lora_kt.normalize_gdn_qkv_z_weights(w1, qkv_dim=qkv_dim, z_dim=z_dim)
        a1 = w1["model.layers.1.linear_attn.in_proj_qkvz.lora_A.weight"]
        b1 = w1["model.layers.1.linear_attn.in_proj_qkvz.lora_B.weight"]
        self.assertEqual(tuple(a1.shape), (4 * r, hidden))
        self.assertEqual(tuple(b1.shape), (qkv_dim + z_dim, r))
        self.assertTrue(torch.all(a1[3 * r :] == 0))
        self.assertTrue(torch.all(b1[qkv_dim:] == 0))

        # z-only adapter
        w2 = {
            "model.layers.1.linear_attn.in_proj_z.lora_A.weight": torch.ones(r, hidden),
            "model.layers.1.linear_attn.in_proj_z.lora_B.weight": torch.ones(z_dim, r),
        }
        lora_kt.normalize_gdn_qkv_z_weights(w2, qkv_dim=qkv_dim, z_dim=z_dim)
        a2 = w2["model.layers.1.linear_attn.in_proj_qkvz.lora_A.weight"]
        b2 = w2["model.layers.1.linear_attn.in_proj_qkvz.lora_B.weight"]
        self.assertEqual(tuple(a2.shape), (4 * r, hidden))
        self.assertEqual(tuple(b2.shape), (qkv_dim + z_dim, r))
        self.assertTrue(torch.all(a2[: 3 * r] == 0))
        self.assertTrue(torch.all(b2[:qkv_dim] == 0))
        self.assertTrue(torch.all(b2[qkv_dim:] == 1))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_install_hooks_on_stub_modules(self):
        import torch

        class FakeLoRAConfig:
            def __init__(self, path=None, config_dict=None, added_tokens_config=None, base_vocab_size=None):
                self.path = path
                self.hf_config = config_dict or {}
                self.target_modules = self.hf_config.get("target_modules", [])
                self.r = self.hf_config.get("r", 1)
                self.lora_alpha = self.hf_config.get("lora_alpha", 1)

        class FakeLoRAAdapter:
            def __init__(self, uid, config, base_hf_config, load_config, lora_backend, base_model=None):
                self.uid = uid
                self.config = config
                self.base_hf_config = base_hf_config
                self.scaling = config.lora_alpha / config.r

            def _normalize_in_proj_qkvz(self, weights):
                pass

        lc_mod = types.SimpleNamespace(LoRAConfig=FakeLoRAConfig)
        lu_mod = types.SimpleNamespace(get_normalized_target_modules=lambda target_modules: set(target_modules))
        lora_mod = types.SimpleNamespace(LoRAAdapter=FakeLoRAAdapter)

        mark = _seam.begin("test_lora_kt_stub")
        try:
            lora_kt._install_config(lc_mod)
            lora_kt._install_utils(lu_mod)
            lora_kt._install_lora(lora_mod)

            self.assertEqual(
                lu_mod.get_normalized_target_modules(["in_proj_qkv", "in_proj_z", "out_proj"]),
                {"in_proj_qkvz", "out_proj"},
            )
            cfg_rs = lc_mod.LoRAConfig(
                config_dict={"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["in_proj_qkv"]}
            )
            self.assertTrue(cfg_rs.use_rslora)
            fake_hf = types.SimpleNamespace(
                linear_key_head_dim=4, linear_num_key_heads=2, linear_value_head_dim=4, linear_num_value_heads=3
            )
            ad_rs = lora_mod.LoRAAdapter("u1", cfg_rs, fake_hf, None, None)
            self.assertAlmostEqual(ad_rs.scaling, 32.0 / math.sqrt(32), places=6)

            cfg_std = lc_mod.LoRAConfig(config_dict={"r": 32, "lora_alpha": 16, "target_modules": ["out_proj"]})
            self.assertFalse(cfg_std.use_rslora)
            ad_std = lora_mod.LoRAAdapter("u2", cfg_std, fake_hf, None, None)
            self.assertAlmostEqual(ad_std.scaling, 0.5, places=6)

            w = {
                "model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": torch.ones(4, 16),
                "model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": torch.ones(28, 4),
                "model.layers.0.linear_attn.in_proj_z.lora_A.weight": torch.full((4, 16), 2.0),
                "model.layers.0.linear_attn.in_proj_z.lora_B.weight": torch.full((12, 4), 3.0),
            }
            ad_rs._normalize_in_proj_qkvz(w)
            self.assertEqual(tuple(w["model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight"].shape), (16, 16))
            self.assertEqual(tuple(w["model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight"].shape), (40, 4))
        finally:
            _seam.undo(mark)
            _seam.end(mark)

    @unittest.skipIf(importlib.util.find_spec("sglang") is None or importlib.util.find_spec("transformers") is None, "sglang/transformers not installed")
    def test_sglang_package_finder_e2e_isolated(self):
        code = (
            "import math, types, torch\n"
            "from sglang.srt.lora import lora_manager, mem_pool, lora, lora_config\n"
            "assert lora_manager.get_normalized_target_modules(['in_proj_qkv', 'in_proj_z', 'out_proj']) == {'in_proj_qkvz', 'out_proj'}\n"
            "assert mem_pool.get_normalized_target_modules(['in_proj_qkv', 'in_proj_z']) == {'in_proj_qkvz'}\n"
            "cfg = lora_config.LoRAConfig(config_dict={'peft_type': 'LORA', 'r': 32, 'lora_alpha': 32, 'use_rslora': True, 'target_modules': ['in_proj_qkv', 'in_proj_z', 'out_proj']})\n"
            "hf = types.SimpleNamespace(num_hidden_layers=1, linear_key_head_dim=4, linear_num_key_heads=2, linear_value_head_dim=4, linear_num_value_heads=3)\n"
            "ad = lora.LoRAAdapter('e2e', cfg, hf, None, None)\n"
            "assert abs(ad.scaling - (32.0 / math.sqrt(32))) < 1e-6\n"
            "w = {'model.layers.0.linear_attn.in_proj_qkv.lora_A.weight': torch.ones(4, 16), 'model.layers.0.linear_attn.in_proj_qkv.lora_B.weight': torch.ones(28, 4), 'model.layers.0.linear_attn.in_proj_z.lora_A.weight': torch.ones(4, 16), 'model.layers.0.linear_attn.in_proj_z.lora_B.weight': torch.ones(12, 4)}\n"
            "ad._normalize_in_proj_qkvz(w)\n"
            "assert tuple(w['model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight'].shape) == (16, 16)\n"
            "assert tuple(w['model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight'].shape) == (40, 4)\n"
        )
        env = dict(os.environ, YUZURI_PACKAGE="1")
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")


if __name__ == "__main__":
    unittest.main()
