"""The same fallback probes must run with a cold and a warm JIT cache."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class WarmupTest(unittest.IsolatedAsyncioTestCase):
    async def test_cold_calibration_reaches_ceiling(self):
        from yuzuri.hooks import warmup_prefill

        hooks = {}

        def register(name):
            def add(fn):
                hooks[name] = fn
                return fn
            return add

        warmup_prefill._install(SimpleNamespace(
            warmup=register, GenerateReqInput=SimpleNamespace,
            FAKE_BOOTSTRAP_HOST="", __name__="warmup_test"))
        seen = []
        clock = [0.0]

        async def generate(req, _):
            if getattr(req, "rid", "").startswith("kt-probe-up-"):
                seen.append(len(req.input_ids))
            clock[0] += 1000
            yield None

        async def flush():
            pass

        manager = SimpleNamespace(context_len=131072, model_config=SimpleNamespace(is_hybrid=True),
                                  generate_request=generate, flush_cache=flush)
        threshold = SimpleNamespace(AUTO=True, REPS=1, calibration_lengths=lambda: [1024, 4096])
        modules = {"sglang.srt.layers.moe": SimpleNamespace(kt_stream_threshold=threshold),
                   "psutil": SimpleNamespace(Process=lambda: SimpleNamespace(create_time=lambda: -139))}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, KT_PREFILL_PLAN_SAFE="4096",
                KT_PREFILL_LEND_MAX_CHUNK="43008"), patch("time.time", side_effect=lambda: clock[0]):
            await hooks["prefill_plan"]("null", manager)
        self.assertEqual(seen, [24576, 49152, 98304])
