import json
import os
import struct
import tempfile
import unittest

from yuzuri.hooks import lora_kt


class TestLoraKt(unittest.TestCase):
    def test_targets_and_routed(self):
        names = [
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight",
            "base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_A.weight",
            "base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_B.weight",
        ]
        self.assertEqual(
            lora_kt.targets_of(names),
            ["self_attn.q_proj", "shared_expert.down_proj", "shared_expert.gate_proj"],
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

if __name__ == "__main__":
    unittest.main()
