"""Unit tests for general direct-.weight detection in p12_linear (no model/attribute whitelists)."""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_PATH = os.path.join(ROOT, "python", "yuzuri", "hooks", "p12_linear.py")


def _load():
    spec = importlib.util.spec_from_file_location("p12_linear_under_test", MOD_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _FakeLayer:
    def __init__(self):
        self.weight = object()
        self._modules = {}

    def __call__(self, x):
        return x


class _DirectReader:
    def __init__(self):
        self.proj = _FakeLayer()
        self.normal = _FakeLayer()
        self._modules = {"proj": self.proj, "normal": self.normal}
        # __init__ touching .weight must not mark normal as a runtime direct reader
        _ = self.normal.weight

    def load_weights(self):
        return self.normal.weight

    def meta_only(self):
        return self.normal.weight.dtype

    def run_kernel(self, x):
        return (x, self.proj.weight)

    def forward(self, x):
        return self.normal(x)


class DirectWeightReads(unittest.TestCase):
    def test_detects_runtime_direct_weight_read_without_name_whitelist(self):
        m = _load()
        hits = m._direct_weight_reads(_DirectReader)
        self.assertIn("proj", hits)
        self.assertEqual(hits["proj"], "_DirectReader.run_kernel")
        self.assertNotIn("normal", hits)


if __name__ == "__main__":
    unittest.main()
