"""Unit tests for GGML_TYPE_Q1_0 (type 41, 128-wide 1-bit blocks, 18 bytes) support."""
import os
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))


def _ref_dequant_q1_0(raw: bytes) -> list[float]:
    assert len(raw) % 18 == 0
    out = []
    for off in range(0, len(raw), 18):
        (d,) = struct.unpack_from("<e", raw, off)
        qs = raw[off + 2 : off + 18]
        for j in range(128):
            bit = (qs[j >> 3] >> (j & 7)) & 1
            out.append(float(d) if bit else -float(d))
    return out


class TestQ10Support(unittest.TestCase):
    def test_modelprobe_registers_q1_0(self):
        import modelprobe as mp
        self.assertEqual(mp.TYPE_NAME[41], "Q1_0")
        self.assertAlmostEqual(mp.BPW[41], 18 * 8 / 128, places=6)

    def test_auto_profile_allows_q1_0_in_mmq(self):
        ap_path = Path(__file__).resolve().parent.parent / "tools" / "auto_profile.py"
        src = ap_path.read_text(encoding="utf-8")
        self.assertIn("mmq_ok_ids = {8, 13, 16, 17, 19, 29, 39, 41, 42}", src)

    def test_mmq_and_multi_sources_include_q1_0(self):
        base = Path(__file__).resolve().parent.parent / "python" / "yuzuri" / "tree" / "srt" / "layers" / "moe"
        self.assertIn("X(Q1_0)", (base / "kt_gguf_moe_mmq" / "llama_mmq" / "mmq_types.cu").read_text(encoding="utf-8"))
        self.assertIn("mmq-instance-q1_0.cu", (base / "kt_gguf_moe_mmq.py").read_text(encoding="utf-8"))
        multi_src = (base / "kt_gguf_moe_multi" / "kt_gguf_moe_multi.cu").read_text(encoding="utf-8")
        self.assertIn("vec_dot_q1_0_q8_1", multi_src)
        self.assertIn("case 41:", multi_src)
        dq_src = (base / "kt_gguf_dequant.py").read_text(encoding="utf-8")
        self.assertIn("GGML_Q1_0 = 41", dq_src)
        self.assertIn("def _q1_0_kernel", dq_src)
        hot_src = (base / "kt_gguf_hot.py").read_text(encoding="utf-8")
        self.assertIn("GGML_Q1_0 = 41", hot_src)
        self.assertIn("41: (128, 18)", hot_src)

    def test_reference_q1_0_dequant_layout(self):
        # d = 0.5, alternating bits 0b10101010 -> bit0=0 (-0.5), bit1=1 (+0.5), ...
        raw = struct.pack("<e", 0.5) + bytes([0xAA] * 16)
        vals = _ref_dequant_q1_0(raw)
        self.assertEqual(len(vals), 128)
        self.assertEqual(vals[:4], [-0.5, 0.5, -0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
