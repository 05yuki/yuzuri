"""CPU-only unit tests for yuzuri.hooks.multi_graph_offload."""
from __future__ import annotations

from collections import namedtuple
from contextlib import contextmanager
import os
import types
import unittest
from unittest import mock

from yuzuri.hooks import multi_graph_offload as mgo

_Key = namedtuple("_Key", ["size"])


class _FakeTMS:
    enabled = True

    def __init__(self):
        self.events = []

    @contextmanager
    def cuda_graph(self, cuda_graph, pool, stream, tag=None, enable_cpu_backup=True):
        self.events.append(("capture", tag, pool, enable_cpu_backup))
        yield

    def pause(self, tag):
        self.events.append(("pause", tag))

    def resume(self, tag):
        self.events.append(("resume", tag))


class _FakeDeviceModule:
    def __init__(self):
        self.free_bytes = 8 << 30
        self.syncs = 0
        self.pools = 0

    def graph_pool_handle(self):
        self.pools += 1
        return f"multi_pool_{self.pools}"

    def synchronize(self):
        self.syncs += 1

    def mem_get_info(self):
        return (self.free_bytes, 16 << 30)


def _make_fake_backend_module():
    mod = types.ModuleType("fake_full_cuda_graph_backend")
    mod.pool_id_history = []
    mod.set_graph_pool_id = lambda p: mod.pool_id_history.append(p)

    class FullCudaGraphBackend:
        def __init__(self, reuse_output_buffer=False):
            self._graphs = {}
            self._outputs = {}
            self._pool = "main_pool"
            self._memory_saver_adapter = None
            self._device_module = _FakeDeviceModule()
            self._reuse_output_buffer = reuse_output_buffer
            self._capture_stream = "stream0"
            self.capture_records = []
            self.replays = []

        @contextmanager
        def capture_session(self, stream):
            yield

        def capture_one(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
            self.capture_records.append((shape_key.size, self._pool, self._memory_saver_adapter))
            if self._memory_saver_adapter is not None and self._memory_saver_adapter.enabled:
                with self._memory_saver_adapter.cuda_graph(
                    cuda_graph="g", pool=self._pool, stream=self._capture_stream, tag="cuda_graph", enable_cpu_backup=True
                ):
                    self._device_module.free_bytes -= 256 << 20
            self._graphs[shape_key] = f"graph_{shape_key.size}"

        def replay(self, shape_key, static_forward_batch, **kwargs):
            self.replays.append(shape_key.size)
            return f"out_{shape_key.size}"

        def cleanup(self):
            self._graphs.clear()

    mod.FullCudaGraphBackend = FullCudaGraphBackend
    return mod


class MultiGraphOffloadTests(unittest.TestCase):
    def test_isolates_multi_batch_pauses_resumes_and_repauses(self):
        mod = _make_fake_backend_module()
        mgo._install(mod)
        tms = _FakeTMS()
        backend = mod.FullCudaGraphBackend()

        with mock.patch.object(mgo, "_get_tms", return_value=tms), \
             mock.patch.object(mgo, "_ensure_vram_for_resume") as ensure_mock, \
             mock.patch.dict(os.environ, {"KT_MULTI_GRAPH_OFFLOAD": "1", "KT_MULTI_GRAPH_IDLE_STEPS": "3"}):
            with backend.capture_session("stream0"):
                backend.capture_one(_Key(1), lambda: None)
                backend.capture_one(_Key(2), lambda: None)
                backend.capture_one(_Key(4), lambda: None)

            # bs=1 stayed on main_pool; bs=2,4 used multi_pool_1; session exit paused TAG_MULTI_GRAPH
            self.assertEqual(backend.capture_records[0][1], "main_pool")
            self.assertEqual(backend.capture_records[1][1], "multi_pool_1")
            self.assertEqual(backend.capture_records[2][1], "multi_pool_1")
            self.assertTrue(backend._kt_multi_paused)
            self.assertEqual(backend._kt_multi_bytes, 512 << 20)
            self.assertEqual(tms.events[-1], ("pause", mgo.TAG_MULTI_GRAPH))

            # Single-request replays stay paused without touching TMS
            for _ in range(5):
                backend.replay(_Key(1), None)
            self.assertTrue(backend._kt_multi_paused)
            ensure_mock.assert_not_called()

            # Multi-batch replay triggers VRAM check + resume
            backend.replay(_Key(2), None)
            self.assertFalse(backend._kt_multi_paused)
            ensure_mock.assert_called_once_with(512 << 20)
            self.assertEqual(tms.events[-1], ("resume", mgo.TAG_MULTI_GRAPH))

            # 3 consecutive bs=1 replays re-pause TAG_MULTI_GRAPH
            backend.replay(_Key(1), None)
            backend.replay(_Key(1), None)
            self.assertFalse(backend._kt_multi_paused)
            backend.replay(_Key(1), None)
            self.assertTrue(backend._kt_multi_paused)
            self.assertEqual(tms.events[-1], ("pause", mgo.TAG_MULTI_GRAPH))

            # cleanup resumes before releasing graphs
            backend.cleanup()
            self.assertEqual(tms.events[-1], ("resume", mgo.TAG_MULTI_GRAPH))

    def test_disabled_or_prefill_backend_is_noop(self):
        mod = _make_fake_backend_module()
        mgo._install(mod)
        tms = _FakeTMS()
        prefill_backend = mod.FullCudaGraphBackend(reuse_output_buffer=True)

        with mock.patch.object(mgo, "_get_tms", return_value=tms), \
             mock.patch.dict(os.environ, {"KT_MULTI_GRAPH_OFFLOAD": "1"}):
            with prefill_backend.capture_session("stream0"):
                prefill_backend.capture_one(_Key(4), lambda: None)
            self.assertEqual(prefill_backend.capture_records[0][1], "main_pool")
            self.assertEqual(tms.events, [])

    def test_ensure_vram_calls_over_ranks_even_when_need_is_zero(self):
        calls = []
        fake_h = types.SimpleNamespace(
            LAYERS=[1],
            STATE={"lent_slots": 4},
            _world=lambda: 2,
            slots_for=lambda x: 1,
            _over_ranks=lambda vals, op: calls.append((list(vals), op)) or [0],
            release=lambda msg: None,
        )
        moe_mod = types.ModuleType("sglang.srt.layers.moe")
        moe_mod.kt_kv_hot_lend = fake_h
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                current_device=lambda: 0,
                mem_get_info=lambda dev=0: (8 << 30, 16 << 30),
            ),
            distributed=types.SimpleNamespace(ReduceOp=types.SimpleNamespace(MAX="MAX")),
        )
        with mock.patch.dict(
            "sys.modules",
            {
                "torch": fake_torch,
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
                "sglang.srt.layers.moe": moe_mod,
                "sglang.srt.layers.moe.kt_kv_hot_lend": fake_h,
            },
        ):
            mgo._ensure_vram_for_resume(0)
        self.assertEqual(calls, [([0], "MAX")])


if __name__ == "__main__":
    unittest.main()
