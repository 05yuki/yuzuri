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

    def test_dsv41_targets_and_hidden_dims(self):
        targets = [
            "engram.wkv",
            "self_attn.wkv",
            "self_attn.wo_b",
            "self_attn.wq_a",
            "self_attn.wq_b",
            "shared_experts.w1",
            "shared_experts.w2",
            "shared_experts.w3",
        ]
        self.assertEqual(
            set(lora_kt.normalize_dsv41_targets(targets, fuse_wqa_wkv=True)),
            {"engram.wkv", "self_attn.wqkv_a", "self_attn.wq_b", "self_attn.wo_b", "gate_up_proj", "down_proj"},
        )
        self.assertEqual(
            set(lora_kt.normalize_dsv41_targets(targets, fuse_wqa_wkv=False)),
            {"engram.wkv", "self_attn.wq_a", "self_attn.wkv", "self_attn.wq_b", "self_attn.wo_b", "gate_up_proj", "down_proj"},
        )
        # shared_experts must never be classified as routed experts
        self.assertEqual(
            lora_kt.routed_of([
                "base_model.model.model.layers.0.mlp.shared_experts.w1.lora_A.weight",
                "base_model.model.model.layers.1.engram.wkv.lora_B.weight",
            ]),
            [],
        )
        cfg = types.SimpleNamespace(
            model_type="deepseek_v41_text",
            hidden_size=5120,
            q_lora_rank=1280,
            head_dim=512,
            num_attention_heads=64,
            o_groups=8,
            o_lora_rank=1024,
            engram_max_ngram_size=4,
            engram_n_heads=8,
            engram_head_dim=256,
            hc_mult=4,
            moe_intermediate_size=2304,
            n_shared_experts=1,
        )
        self.assertEqual(lora_kt.dsv41_hidden_dim("self_attn.wqkv_a", cfg), (5120, 1792))
        self.assertEqual(lora_kt.dsv41_hidden_dim("self_attn.wq_a", cfg), (5120, 1280))
        self.assertEqual(lora_kt.dsv41_hidden_dim("self_attn.wkv", cfg), (5120, 512))
        self.assertEqual(lora_kt.dsv41_hidden_dim("self_attn.wq_b", cfg), (1280, 32768))
        self.assertEqual(lora_kt.dsv41_hidden_dim("self_attn.wo_b", cfg), (8192, 5120))
        self.assertEqual(lora_kt.dsv41_hidden_dim("engram.wkv", cfg), (6144, 25600))
        self.assertEqual(lora_kt.dsv41_hidden_dim("gate_up_proj", cfg), (5120, 4608))
        self.assertEqual(lora_kt.dsv41_hidden_dim("down_proj", cfg), (2304, 5120))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_normalize_dsv41_wqa_wkv_weights_mathematical_equivalence(self):
        import torch

        torch.manual_seed(7)
        r, hidden, q_rank, h_dim = 4, 16, 12, 8
        a_q = torch.randn(r, hidden)
        b_q = torch.randn(q_rank, r)
        a_kv = torch.randn(r, hidden)
        b_kv = torch.randn(h_dim, r)
        a_eng = torch.randn(r, 24)
        b_eng = torch.randn(32, r)

        weights = {
            "base_model.model.model.layers.1.self_attn.wq_a.lora_A.weight": a_q.clone(),
            "base_model.model.model.layers.1.self_attn.wq_a.lora_B.weight": b_q.clone(),
            "base_model.model.model.layers.1.self_attn.wkv.lora_A.weight": a_kv.clone(),
            "base_model.model.model.layers.1.self_attn.wkv.lora_B.weight": b_kv.clone(),
            "base_model.model.model.layers.1.engram.wkv.lora_A.weight": a_eng.clone(),
            "base_model.model.model.layers.1.engram.wkv.lora_B.weight": b_eng.clone(),
        }
        lora_kt.normalize_dsv41_wqa_wkv_weights(weights, q_lora_rank=q_rank, head_dim=h_dim, fuse=True)

        # engram.wkv must stay completely untouched!
        self.assertIn("base_model.model.model.layers.1.engram.wkv.lora_A.weight", weights)
        self.assertIn("base_model.model.model.layers.1.engram.wkv.lora_B.weight", weights)
        a_key = "base_model.model.model.layers.1.self_attn.wqkv_a.lora_A.weight"
        b_key = "base_model.model.model.layers.1.self_attn.wqkv_a.lora_B.weight"
        self.assertIn(a_key, weights)
        self.assertIn(b_key, weights)
        self.assertEqual(tuple(weights[a_key].shape), (2 * r, hidden))
        self.assertEqual(tuple(weights[b_key].shape), (q_rank + h_dim, r))

        # 2-slice ReplicatedLinearWithLoRA forward equivalence
        x = torch.randn(5, hidden)
        expected = torch.cat([x @ a_q.T @ b_q.T, x @ a_kv.T @ b_kv.T], dim=-1)
        a0, a1 = weights[a_key].split(r, dim=0)
        b0, b1 = weights[b_key].split([q_rank, h_dim], dim=0)
        got = torch.cat([x @ a0.T @ b0.T, x @ a1.T @ b1.T], dim=-1)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_configure_dsv41_lora_modules_and_wrapper_attr_mirror(self):
        base = types.SimpleNamespace(
            _parameters={},
            reduce_results=True,
            use_decode_attn_tp=False,
            quant_method="fp8_method",
            deepgemm_mxfp8_input=True,
        )
        wrapper = types.SimpleNamespace(base_layer=base, _parameters={}, first_output_dim=0)
        fake_model = types.SimpleNamespace(modules=lambda: [wrapper])
        manager = types.SimpleNamespace(
            base_hf_config=types.SimpleNamespace(q_lora_rank=1280),
            lora_modules=[{"model.layers.0.self_attn.wqkv_a": wrapper}],
        )
        lora_kt._configure_dsv41_lora_modules(manager)
        lora_kt.mirror_wrapped_params(fake_model)
        self.assertEqual(wrapper.first_output_dim, 1280)
        self.assertTrue(wrapper.reduce_results)
        self.assertEqual(wrapper.quant_method, "fp8_method")
        self.assertFalse(wrapper.deepgemm_mxfp8_input)

    def test_dsv41_late_layer_tail_rebind_and_restore(self):
        full_bi = types.SimpleNamespace(use_cuda_graph=False, num_tokens=14080)
        lm_bi = types.SimpleNamespace(tag="lm_full")
        lm_pass = [types.SimpleNamespace(tag="lm_pass")]
        backend = types.SimpleNamespace(
            batch_info=full_bi,
            lm_head_batch_info=lm_bi,
            lm_head_pass_batch_infos=lm_pass,
        )
        seen = []

        def fake_prepare(fb):
            self.assertFalse(getattr(fb, "return_logprob", False))
            seen.append((list(fb.extend_seq_lens_cpu), fb.extend_num_tokens, list(fb.lora_ids), fb.batch_size))
            backend.batch_info = types.SimpleNamespace(use_cuda_graph=False, num_tokens=fb.extend_num_tokens)
            backend.lm_head_batch_info = types.SimpleNamespace(tag="lm_tail")

        manager = types.SimpleNamespace(lora_backend=backend, prepare_lora_batch=fake_prepare)
        fb = types.SimpleNamespace(
            extend_seq_lens_cpu=[14080, 14080],
            extend_seq_lens=None,
            extend_num_tokens=28160,
            lora_ids=["c30", None],
            batch_size=2,
            return_logprob=True,
        )
        tail = types.SimpleNamespace(
            extend_seq_lens_cpu=[128, 128],
            local_lens_cpu=None,
            extend_seq_lens=None,
            pad_rows=4,
        )
        saved = lora_kt.rebind_lora_for_late_layer_tail(manager, fb, tail)
        self.assertIsNotNone(saved)
        self.assertEqual(seen, [([128, 128, 4], 260, ["c30", None, None], 3)])
        self.assertEqual(backend.batch_info.num_tokens, 260)
        # lm_head_batch_info preserved and forward_batch fields restored immediately
        self.assertIs(backend.lm_head_batch_info, lm_bi)
        self.assertEqual(fb.extend_seq_lens_cpu, [14080, 14080])
        self.assertEqual(fb.extend_num_tokens, 28160)
        self.assertEqual(fb.lora_ids, ["c30", None])
        self.assertEqual(fb.batch_size, 2)

        lora_kt.restore_lora_batch_info(manager, saved)
        self.assertIs(backend.batch_info, full_bi)
        self.assertIs(backend.lm_head_batch_info, lm_bi)
        self.assertIs(backend.lm_head_pass_batch_infos, lm_pass)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_pack_p12_bf16_matrix_bit_exact_and_escape_limit(self):
        import torch

        torch.manual_seed(0)
        W = (torch.randn(16, 64) * 0.05).to(torch.bfloat16)
        # Inject extreme exponents so escapes are exercised
        W[0, 3] = torch.tensor(1e-20, dtype=torch.bfloat16)
        W[7, 29] = torch.tensor(-1e20, dtype=torch.bfloat16)

        for by_col in (False, True):
            packed = lora_kt.pack_p12_bf16_matrix(W, by_col=by_col, max_esc=64)
            self.assertIsNotNone(packed)
            sm, ex, lut_pair, ptr, esc_idx, esc_val, esc_cnt = packed
            self.assertGreaterEqual(esc_cnt, 1)
            lut_bytes = int(lut_pair[0].item()).to_bytes(8, "little", signed=True) + int(
                lut_pair[1].item()
            ).to_bytes(8, "little", signed=True)
            # Reconstruct every element bit-exactly (zero-normalized)
            R, C = W.shape
            recon = torch.zeros((R, C), dtype=torch.float32)
            for r in range(R):
                for c in range(C):
                    b = int(sm[r, c].item())
                    eb = int(ex[r, c >> 1].item())
                    code = (eb >> 4) if (c & 1) else (eb & 0xF)
                    if code < 15:
                        e = lut_bytes[code]
                        bits = ((b & 0x80) << 8) | (e << 7) | (b & 0x7F)
                        val = torch.tensor([bits], dtype=torch.uint16).view(torch.bfloat16).float().item()
                        recon[r, c] = val
            if not by_col:
                for r in range(R):
                    for i in range(int(ptr[r].item()), int(ptr[r + 1].item())):
                        recon[r, int(esc_idx[i].item())] = float(esc_val[i].item())
            else:
                for c in range(C):
                    for i in range(int(ptr[c].item()), int(ptr[c + 1].item())):
                        recon[int(esc_idx[i].item()), c] = float(esc_val[i].item())
            self.assertTrue(torch.equal(recon.to(torch.bfloat16), W))

        # Tight max_esc returns None for graceful fallback
        self.assertIsNone(lora_kt.pack_p12_bf16_matrix(W, by_col=False, max_esc=0))


if __name__ == "__main__":
    unittest.main()
