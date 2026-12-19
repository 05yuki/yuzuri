"""Unit tests for patches/kt-kernel-clamp-nvfp4.py (unpatched, already patched, multi-block KT versions)."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


def _load_patcher():
    p = os.path.join(os.path.dirname(__file__), "..", "patches", "kt-kernel-clamp-nvfp4.py")
    spec = importlib.util.spec_from_file_location("kt_kernel_clamp_nvfp4", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_EXPERTS_V1 = """def make(method, swiglu_limit, swiglu_alpha, extra_kwargs):
    if method in ("FP8", "MXFP4", "MXFP8"):
        extra_kwargs["swiglu_limit"] = swiglu_limit
        extra_kwargs["swiglu_alpha"] = swiglu_alpha
"""

_AMX_V1_WITH_MXFP8_ALPHA = """class NativeMoEWrapper:
    def __init__(self, method, swiglu_limit):
        if swiglu_limit != 0.0 and method not in ("FP8", "MXFP4", "MXFP8"):
            raise ValueError(
                f"NativeMoEWrapper received swiglu_limit={swiglu_limit}"
            )

    def load_weights(self):
        if self.swiglu_limit != 0.0 and self.method not in ("FP8", "MXFP4", "MXFP8"):
            raise ValueError(
                f"NativeMoEWrapper.load_weights: swiglu_limit={self.swiglu_limit}"
            )
        moe_config.swiglu_limit = self.swiglu_limit
        moe_config.activation_type = 0

        if self.method == "MXFP8":
            moe_config.swiglu_alpha = getattr(self, "_swiglu_alpha", 0.0)
"""

_EXPERTS_V2_MULTILINE = """def make(method, swiglu_limit, swiglu_alpha, extra_kwargs):
    if method in (
        "FP8",
        "FP8_PERCHANNEL",
        "MXFP4",
        "MXFP8",
    ):
        extra_kwargs["swiglu_limit"] = swiglu_limit
        extra_kwargs["swiglu_alpha"] = swiglu_alpha
"""

_AMX_V2_MULTI_LIMIT = """class NativeMoEWrapper:
    def __init__(self, method, swiglu_limit):
        if swiglu_limit != 0.0 and method not in (
            "FP8",
            "MXFP4",
            "MXFP8",
        ):
            raise ValueError(
                f"NativeMoEWrapper received swiglu_limit={swiglu_limit}"
            )

    def load_weights(self):
        if self.swiglu_limit != 0.0 and self.method not in (
            "FP8",
            "MXFP4",
            "MXFP8",
        ):
            raise ValueError(
                f"NativeMoEWrapper.load_weights: swiglu_limit={self.swiglu_limit}"
            )
        moe_config.swiglu_limit = self.swiglu_limit
        moe_config.activation_type = 0

        if self.method == "MXFP8":
            moe_config.swiglu_alpha = getattr(self, "_swiglu_alpha", 0.0)

    def load_weights_mxfp4_tp(self):
        moe_config.max_len = self.chunked_prefill_size
        moe_config.swiglu_limit = self.swiglu_limit
        moe_config.activation_type = 0
"""


class TestKtKernelClampNvfp4(unittest.TestCase):
    def test_unpatched_with_existing_mxfp8_alpha_and_idempotent(self):
        mod = _load_patcher()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "utils").mkdir()
            (root / "experts.py").write_text(_EXPERTS_V1)
            (root / "utils" / "amx.py").write_text(_AMX_V1_WITH_MXFP8_ALPHA)

            # Case 1: Unpatched (even though MXFP8 branch already contains swiglu_alpha)
            n1 = mod.patch_kt_kernel(root)
            self.assertEqual(n1, 4)
            amx_after = (root / "utils" / "amx.py").read_text()
            self.assertIn('"NVFP4"', (root / "experts.py").read_text())
            # Must appear both right after swiglu_limit AND in MXFP8 branch
            self.assertEqual(amx_after.count("moe_config.swiglu_alpha = getattr(self, \"_swiglu_alpha\", 0.0)"), 2)

            # Case 2: Already patched -> strictly idempotent (0 edits)
            n2 = mod.patch_kt_kernel(root)
            self.assertEqual(n2, 0)
            self.assertEqual((root / "utils" / "amx.py").read_text(), amx_after)

    def test_different_kt_version_multiline_and_two_swiglu_limit_blocks(self):
        mod = _load_patcher()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "utils").mkdir()
            (root / "experts.py").write_text(_EXPERTS_V2_MULTILINE)
            (root / "utils" / "amx.py").write_text(_AMX_V2_MULTI_LIMIT)

            # Case 3: Different KT version with multiline tuples and 2 swiglu_limit blocks
            n1 = mod.patch_kt_kernel(root)
            self.assertEqual(n1, 5)
            amx_after = (root / "utils" / "amx.py").read_text()
            self.assertEqual(amx_after.count("moe_config.swiglu_alpha = getattr(self, \"_swiglu_alpha\", 0.0)"), 3)
            self.assertEqual(mod.patch_kt_kernel(root), 0)


if __name__ == "__main__":
    unittest.main()
