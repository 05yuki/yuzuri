"""GPU unit tests for lossless p12 GDN fused in_proj, GatedResidual hc_mix, and MemT draft isolation."""
import os
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))

from yuzuri.hooks import p12_linear
from yuzuri.memt.runtime import MemtRuntimeController
from yuzuri.tree.srt.layers.quantization import p12_runtime


class _FakeGDN(nn.Module):
    def __init__(self, qkvz_rows: int, ba_rows: int, hidden: int, device: torch.device):
        super().__init__()
        self.in_proj_qkvz = nn.Linear(hidden, qkvz_rows, bias=False, dtype=torch.bfloat16, device=device)
        self.in_proj_ba = nn.Linear(hidden, ba_rows, bias=False, dtype=torch.bfloat16, device=device)
        fused = torch.cat([self.in_proj_qkvz.weight.data, self.in_proj_ba.weight.data], dim=0).contiguous()
        self._fused_in_proj_qkvz_width = qkvz_rows
        self.in_proj_qkvz.weight.data = fused[:qkvz_rows]
        self.in_proj_ba.weight.data = fused[qkvz_rows:]
        self._fused_in_proj_weight = fused


class GatedResidual(nn.Module):
    def __init__(self, hc: int, hs: int, low: int, device: torch.device):
        super().__init__()
        self.hc_count = hc
        self.hidden_size = hs
        self.input_mix_weight_down = nn.Linear(hc * hs, low, bias=False, dtype=torch.bfloat16, device=device)
        self.input_mix_weight_up = nn.Linear(low, hc * hs, bias=False, dtype=torch.bfloat16, device=device)


def _ref_hc_mix(x: torch.Tensor, wd: torch.Tensor, wu: torch.Tensor, hc: int, hs: int) -> torch.Tensor:
    t = F.silu(F.linear(x, wd) / hc)
    g = torch.sigmoid(F.linear(t, wu))
    return (g.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


@unittest.skipUnless(torch.cuda.is_available() and p12_runtime.present(), "CUDA + libyuzuri_p11b.so required")
class TestP12GdnAndHcMix(unittest.TestCase):
    def test_gdn_fused_in_proj_pack_and_accuracy(self):
        dev = torch.device("cuda", 0)
        torch.manual_seed(42)
        mod = _FakeGDN(8192, 48, 2560, dev)
        ref_w = mod._fused_in_proj_weight.clone()
        ok = p12_linear._pack_one_fused_in_proj(mod)
        self.assertTrue(ok)
        self.assertTrue(mod._p12_fused_packed)
        self.assertIsNone(mod._fused_in_proj_weight)
        self.assertEqual(mod.in_proj_qkvz.weight.numel(), 0)
        self.assertEqual(mod.in_proj_ba.weight.numel(), 0)
        self.assertIn("p12_fused_sm", mod._parameters)
        self.assertIn("p12_fused_ex", mod._parameters)

        # Verify bit-exact weight unpack
        rows, cols = mod._p12_fused_shape
        unpacked = p12_runtime.unpack_linear_bf16(
            mod.p12_fused_sm, mod.p12_fused_ex, mod.p12_fused_rowptr,
            mod.p12_fused_ecol, mod.p12_fused_ev, mod._p12_fused_base, rows, cols,
        )
        self.assertTrue(torch.equal(unpacked, ref_w), "p12 GDN unpack must be bit-exact")

        # Verify forward across M=1 (decode), M=2,4 (MTP verify), M=64 (prefill)
        from unittest.mock import patch
        for m in (1, 2, 4, 16, 64):
            x = torch.randn((m, 2560), dtype=torch.bfloat16, device=dev)
            ref = F.linear(x, ref_w)
            def forward():
                return p12_runtime.linear_forward(
                    mod.p12_fused_sm, mod.p12_fused_ex, mod.p12_fused_rowptr,
                    mod.p12_fused_ecol, mod.p12_fused_ev, mod._p12_fused_base, rows, cols, x,
                )
            with patch.dict("os.environ", YUZURI_P12_TILE_MB="64"):
                got = forward()
            if m > 16:
                self.assertTrue(torch.equal(got, ref), f"prefill M={m} must be bit-exact")
                # cuBLAS can choose different reduction orders for different N.
                # Check both layouts against the same GEMM shapes on original weights.
                with patch.dict("os.environ", YUZURI_P12_TILE_MB="16"):
                    tiled = forward()
                tiled_ref = torch.cat([F.linear(x, w) for w in ref_w.split(3200)], dim=1)
                self.assertTrue(torch.equal(tiled, tiled_ref))
            else:
                max_diff = (got.float() - ref.float()).abs().max().item()
                self.assertLessEqual(max_diff, 1.0 / 64.0 * ref.float().abs().max().item() + 1e-2, f"M={m} diff={max_diff}")

    def test_gated_residual_hc_mix_pack_and_accuracy(self):
        dev = torch.device("cuda", 0)
        torch.manual_seed(123)
        hc, hs, low = 4, 2560, 320
        mod = GatedResidual(hc, hs, low, dev)
        ref_wd = mod.input_mix_weight_down.weight.data.clone()
        ref_wu = mod.input_mix_weight_up.weight.data.clone()

        ok = p12_linear._pack_one_gated_residual(mod)
        self.assertTrue(ok)
        self.assertEqual(mod.input_mix_weight_down.weight.numel(), 0)
        self.assertEqual(mod.input_mix_weight_up.weight.numel(), 0)
        self.assertIs(getattr(mod.input_mix_weight_down.weight, "_p12_hc_mod", None), mod.input_mix_weight_down)
        self.assertIs(getattr(mod.input_mix_weight_up.weight, "_p12_hc_mod", None), mod.input_mix_weight_up)
        self.assertIn("p12_sm", mod.input_mix_weight_down._parameters)
        self.assertIn("p12_ex", mod.input_mix_weight_up._parameters)

        # Bit-exact unpack check for both matrices
        for lin, ref in ((mod.input_mix_weight_down, ref_wd), (mod.input_mix_weight_up, ref_wu)):
            r, c = lin._p12_shape
            unpacked = p12_runtime.unpack_linear_bf16(
                lin.p12_sm, lin.p12_ex, lin.p12_rowptr, lin.p12_ecol, lin.p12_ev, lin._p12_base, r, c
            )
            if getattr(lin, "_p12_hc_contig", False):
                unpacked = unpacked.view(hs, hc, c).transpose(0, 1).reshape(r, c)
            self.assertTrue(torch.equal(unpacked, ref))

        # Forward check across M=1, 2, 4, 16, 64, and 4200 (> 4096 chunk boundary!)
        for m in (1, 2, 4, 16, 64, 4200):
            x = torch.randn((m, hc * hs), dtype=torch.bfloat16, device=dev) * 0.25
            ref = _ref_hc_mix(x, ref_wd, ref_wu, hc, hs)
            got = p12_linear._p12_hc_mix_forward(
                x, mod.input_mix_weight_down, mod.input_mix_weight_up, hc, hs
            )
            self.assertEqual(got.shape, ref.shape)
            max_diff = (got.float() - ref.float()).abs().max().item()
            self.assertLessEqual(max_diff, 0.03, f"hc_mix M={m} max_diff={max_diff}")

    def test_memt_attach_runner_isolates_draft(self):
        class _DummyRunner:
            def __init__(self, is_draft: bool):
                self.is_draft_worker = is_draft

        ctrl = MemtRuntimeController()
        target = _DummyRunner(False)
        draft = _DummyRunner(True)
        ctrl.attach_runner(target)
        ctrl.attach_runner(draft)
        self.assertIs(ctrl.model_runner, target)
        self.assertIs(ctrl.draft_runner, draft)


if __name__ == "__main__":
    unittest.main()
