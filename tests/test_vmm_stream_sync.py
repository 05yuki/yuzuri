"""Stream-synchronization ordering tests for VMM remap paths (05yuki/yuzuri-deepseek-v4.1-flash-1017#10)."""
from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

for _preload_mod in ("torch", "triton"):
    try:
        __import__(_preload_mod)
    except ImportError:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOT = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_hot_lend.py")
KPL = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_prefill_lend.py")
VMM = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_kv_vmm.py")
CUTILE = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_cutile_nvfp4.py")


def _load_hot(events: list[str]):
    fake_dist = types.SimpleNamespace(
        ReduceOp=types.SimpleNamespace(MIN="MIN", MAX="MAX", SUM="SUM"),
        all_reduce=lambda *a, **kw: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.int64 = "int64"
    fake_torch.int32 = "int32"
    fake_torch.float32 = "float32"
    fake_torch.distributed = fake_dist
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        synchronize=lambda *a, **kw: events.append("sync"),
        empty_cache=lambda: None,
        mem_get_info=lambda *a, **kw: (4 << 30, 24 << 30),
    )

    class _FakeKDev:
        def copy_(self, *a, **kw):
            events.append("k_copy")

    fake_torch.tensor = lambda x, **kw: x
    fake_vmm = types.ModuleType("sglang.srt.layers.moe.kt_kv_vmm")
    fake_vmm.HOST = None
    fake_vmm.card_free = lambda idx: 2 << 30
    fake_vmm.restore = lambda *a, **kw: (events.append("vmm_restore"), 2 << 20)[1]
    fake_vmm.release = lambda *a, **kw: (events.append("vmm_release"), 2 << 20)[1]

    fake_moe = types.ModuleType("sglang.srt.layers.moe")
    fake_moe.kt_kv_vmm = fake_vmm
    fake_np = types.ModuleType("numpy")
    fake_np.log = lambda x: 0.6931471805599453
    stubs = {
        "torch": fake_torch,
        "torch.distributed": fake_dist,
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.moe": fake_moe,
        "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
    }
    if "numpy" not in sys.modules:
        stubs["numpy"] = fake_np
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("kt_kv_hot_lend_sync_test", HOT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    mod._fake_k_dev = _FakeKDev()
    return mod, fake_torch, fake_vmm


class _Dev:
    index = 0


class _FakeSlotTensor:
    device = _Dev()


class _FakeHotLayer:
    def __init__(self, k: int = 1, x: int = 4):
        self.idx = 0
        self.n = 0
        self.b = 0
        self.k = k
        self.x = x
        self.names = [("attr", "w")]
        self.slots = {"w": _FakeSlotTensor()}
        self.held = [-1] * x
        self.res_held = []
        self.res_t = None
        self.method = types.SimpleNamespace(ep=True, rank=0, world=1)


class TestVmmStreamSyncOrdering(unittest.TestCase):
    def test_hot_lend_tick_regrow_settles_dyn_and_syncs_before_vmm_restore(self):
        events: list[str] = []
        hot, fake_torch, fake_vmm = _load_hot(events)
        hot.ENABLED = True
        hot.DYNAMIC = True
        hot.DYN["on"] = True
        hot.LAYERS[:] = [_FakeHotLayer(k=1, x=4)]
        hot.STATE.update({"stood": True, "stood_t": 0.0, "fill_s": 0.0, "lent_slots": 1, "any_lent": True, "lends": 1})

        fake_prefill = types.SimpleNamespace(
            STATE={"lent": [1, 2], "bytes": 64 << 20},
            decode_lend_more=lambda *a, **kw: 0,
        )
        fake_ledger = types.SimpleNamespace(listing=lambda *a, **kw: None)
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_kv_prefill_lend = fake_prefill
        fake_moe.kt_ledger = fake_ledger
        fake_moe.kt_kv_vmm = fake_vmm
        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.layers.moe.kt_kv_prefill_lend": fake_prefill,
            "sglang.srt.layers.moe.kt_ledger": fake_ledger,
            "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
        }
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(hot, "torch", fake_torch),
            mock.patch.object(hot, "_world", return_value=1),
            mock.patch.object(hot, "_over_ranks", side_effect=lambda v, op=None: v),
            mock.patch.object(hot, "_cost", side_effect=lambda L, k: k * (2 << 20)),
            mock.patch.object(hot, "_span", side_effect=lambda L, nm, k: k * (2 << 20)),
            mock.patch.object(hot, "_plan", return_value=[3]),
            mock.patch.object(hot, "_dyn_settle", side_effect=lambda dev: events.append("dyn_settle")),
            mock.patch.object(hot, "_dyn_fill", side_effect=lambda *a, **kw: events.append("dyn_fill")),
            mock.patch.object(hot, "_dyn_table", side_effect=lambda dev: events.append("dyn_table")),
            mock.patch.object(hot, "_union", side_effect=lambda: events.append("union")),
            mock.patch.object(hot, "_k_dev", return_value=hot._fake_k_dev),
        ):
            hot.tick(types.SimpleNamespace(is_draft_worker=False))

        first_restore = events.index("vmm_restore")
        self.assertIn("dyn_settle", events[:first_restore])
        self.assertIn("sync", events[:first_restore])
        self.assertLess(events.index("dyn_settle"), events[:first_restore].index("sync") + 1)

    def test_hot_lend_tick_grow_after_dyn_round_settles_before_vmm_restore(self):
        events: list[str] = []
        hot, fake_torch, fake_vmm = _load_hot(events)
        hot.ENABLED = True
        hot.DYNAMIC = True
        hot.DYN["on"] = True
        hot.LAYERS[:] = [_FakeHotLayer(k=1, x=4)]
        hot.STATE.update({"hooked": True, "lent_slots": 1, "any_lent": True, "lends": 1, "backlog": None})

        fake_prefill = types.SimpleNamespace(
            STATE={"lent": [1, 2], "bytes": 64 << 20},
            more_room=lambda *a, **kw: True,
            decode_lend_more=lambda *a, **kw: 8 << 20,
        )
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_kv_prefill_lend = fake_prefill
        fake_moe.kt_kv_vmm = fake_vmm
        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.layers.moe.kt_kv_prefill_lend": fake_prefill,
            "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
        }
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(hot, "torch", fake_torch),
            mock.patch.object(hot, "_world", return_value=1),
            mock.patch.object(hot, "_over_ranks", side_effect=lambda v, op=None: v),
            mock.patch.object(hot, "_cost", side_effect=lambda L, k: k * (2 << 20)),
            mock.patch.object(hot, "_span", side_effect=lambda L, nm, k: k * (2 << 20)),
            mock.patch.object(hot, "_plan", return_value=[3]),
            mock.patch.object(hot, "_dyn_round", side_effect=lambda dev: events.append("dyn_round")),
            mock.patch.object(hot, "_dyn_settle", side_effect=lambda dev: events.append("dyn_settle")),
            mock.patch.object(hot, "_k_dev", return_value=hot._fake_k_dev),
        ):
            hot.tick(types.SimpleNamespace(is_draft_worker=False))

        r_idx = events.index("dyn_round")
        s_idx = events.index("dyn_settle")
        v_idx = events.index("vmm_restore")
        self.assertLess(r_idx, s_idx)
        self.assertLess(s_idx, v_idx)
        self.assertIn("sync", events[s_idx:v_idx])

    def test_prefill_lend_take_back_and_settle_held_sync_around_restore(self):
        import torch

        events: list[str] = []
        fake_vmm = types.ModuleType("sglang.srt.layers.moe.kt_kv_vmm")
        fake_vmm.ENABLED = True
        fake_vmm.restore = lambda *a, **kw: (events.append("vmm_restore"), 2 << 20)[1]
        fake_vmm.release = lambda *a, **kw: 2 << 20
        fake_vmm.HOST_MADE = []
        fake_vmm.evict_spots = lambda *a, **kw: 0
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_kv_vmm = fake_vmm
        stubs = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
        }
        with mock.patch.dict(sys.modules, stubs), mock.patch.dict(os.environ, {"KT_PREFILL_KV_LEND": "1"}):
            spec = importlib.util.spec_from_file_location("kt_kv_prefill_lend_sync_test", KPL)
            kpl = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(kpl)

        alloc = types.SimpleNamespace(
            free_pages=torch.tensor([1, 2], dtype=torch.int64),
            release_pages=None,
            staged_pages=None,
            num_staged_pages=0,
        )
        flat = torch.zeros(8 << 20, dtype=torch.uint8)
        kpl.PARTIAL = True
        kpl.STATE.update(
            alloc=alloc,
            owner="window",
            tensors=[(flat, 4096, 2 << 20, 0)],
            ranges=[(0, 0, 4 << 20)],
            lent=torch.arange(10, 2000, dtype=torch.int64),
            bytes=4 << 20,
            n=4096,
        )
        with mock.patch.object(kpl.torch.cuda, "synchronize", side_effect=lambda *a, **kw: events.append("sync")):
            ok = kpl._take_back(4, "alloc_extend")
        self.assertTrue(ok)
        first_r = events.index("vmm_restore")
        last_r = len(events) - 1 - events[::-1].index("vmm_restore")
        self.assertIn("sync", events[:first_r])
        self.assertIn("sync", events[last_r + 1 :])

        events.clear()
        kpl.HELD.update(pages=torch.tensor([100, 101], dtype=torch.int64), ranges=[(0, 0, 2 << 20)], bytes=2 << 20)
        with mock.patch.object(kpl.torch.cuda, "synchronize", side_effect=lambda *a, **kw: events.append("sync")):
            kpl._settle_held(keep=(), why="alloc")
        self.assertEqual(events[0], "sync")
        self.assertEqual(events[1], "vmm_restore")
        self.assertEqual(events[-1], "sync")

    def test_vmm_ensure_host_and_host_fill_sync_before_c_remap(self):
        import torch

        events: list[str] = []
        spec = importlib.util.spec_from_file_location("kt_kv_vmm_sync_test", VMM)
        vmm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vmm)

        class _FakeLib:
            def kv_vmm_ensure_host(self, ptr, off, ln):
                events.append("c_ensure_host")
                return int(ln.value if isinstance(ln, ctypes.c_size_t) else ln)

            def kv_vmm_place_range(self, ptr, off, ln, to_dev):
                events.append("c_place_range")
                return int(ln.value if isinstance(ln, ctypes.c_size_t) else ln)

        class _FakeHostTensor:
            def __init__(self, ptr: int):
                self._ptr = ptr
                self.device = types.SimpleNamespace(index=0)
                self.nbytes = 16 << 20
                self.shape = (1, 1024, 16384)

            def data_ptr(self) -> int:
                return self._ptr

        ft = _FakeHostTensor(0x100000)
        vmm.HOST = {"go": True, "full": 1023}
        vmm.HOST_MADE[:] = [ft]
        vmm.HOST_INFO[ft.data_ptr()] = {
            "outer": 1,
            "rows": 1024,
            "block": 16 << 20,
            "row": 16384,
            "dev": 64,
            "numa": 0,
            "host_hi": 128,
        }

        with (
            mock.patch.object(vmm, "_load", return_value=_FakeLib()),
            mock.patch.object(vmm, "chunk_of", return_value=2 << 20),
            mock.patch.object(vmm.torch.cuda, "synchronize", side_effect=lambda *a, **kw: events.append("sync")),
            mock.patch.object(vmm.torch.cuda, "mem_get_info", return_value=(4 << 30, 16 << 30)),
        ):
            vmm._ensure_host_for_loc(0, torch.tensor([256]))
            self.assertEqual(events, ["sync", "c_ensure_host", "sync"])

            events.clear()
            with mock.patch.object(vmm, "host_room", return_value=64 << 20):
                moved = vmm.host_fill(0, 0)
            self.assertGreater(moved, 0)
            self.assertEqual(events[0], "sync")
            self.assertIn("c_place_range", events)
            self.assertEqual(events[-1], "sync")

    def test_cutile_checkpoint_activations_data_free_nvfp4_without_input_global_scale(self):
        fake_torch = sys.modules.get("torch")
        if fake_torch is None:
            fake_torch = types.ModuleType("torch")
            fake_torch.Tensor = object
        fake_dec = types.ModuleType("sglang.srt.layers.moe.kt_nvfp4_decode")
        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_nvfp4_decode = fake_dec
        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.layers.moe.kt_nvfp4_decode": fake_dec,
        }
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("kt_cutile_nvfp4_test", CUTILE)
            ct = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ct)

        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                    "config_groups": {
                        "group_0": {
                            "weights": {"num_bits": 4, "type": "float", "group_size": 16, "strategy": "tensor_group"},
                            "input_activations": {
                                "num_bits": 4,
                                "type": "float",
                                "group_size": 16,
                                "strategy": "tensor_group",
                                "dynamic": True,
                                "observer": None,
                            },
                        }
                    },
                }
            }
            idx = {
                "weight_map": {
                    "model.layers.3.mlp.experts.0.gate_proj.weight_packed": "model-00001.safetensors",
                    "model.layers.3.mlp.experts.0.gate_proj.weight_scale": "model-00001.safetensors",
                    "model.layers.3.mlp.experts.0.gate_proj.weight_global_scale": "model-00001.safetensors",
                }
            }
            with open(os.path.join(td, "config.json"), "w") as f:
                json.dump(cfg, f)
            with open(os.path.join(td, "model.safetensors.index.json"), "w") as f:
                json.dump(idx, f)
            self.assertEqual(ct.checkpoint_activations(td), "none")

    def test_vmm_flight_purge_evicts_lifo_reused_req_pool_slot_via_req_generation(self):
        import torch

        spec = importlib.util.spec_from_file_location("kt_kv_vmm_lifo_test", VMM)
        vmm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vmm)

        pool = types.SimpleNamespace(
            req_to_token=torch.arange(64, dtype=torch.int32).reshape(4, 16),
            free_slots=[1, 2],  # slot 3 was freed then immediately LIFO-reallocated to a new request
            req_generation=torch.tensor([0, 0, 0, 5], dtype=torch.int64),
        )
        vmm.HOST = {"go": True, "full": 1023}
        vmm.FLIGHT.update({"pool": pool, "top": {}, "n": 0, "now": None, "plan": None, "ahead": 0})
        fb = types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend=lambda: True, is_decode=lambda: False),
            req_pool_indices=torch.tensor([3], dtype=torch.int32),
            seq_lens=torch.tensor([12], dtype=torch.int32),
        )
        vmm.flight_note(fb)
        self.assertIn(3, vmm.FLIGHT["top"])
        self.assertEqual(vmm.FLIGHT["top"][3][2], 5)

        # Simulate LIFO tail-pop reuse: slot 3 is freed and immediately reallocated to the next prompt
        # (so 3 is NOT in free_slots, and req_generation[3] incremented to 6) before flight_note runs.
        pool.req_generation[3] = 6
        vmm._flight_refresh(0)
        self.assertNotIn(3, vmm.FLIGHT["top"])
        self.assertIsNone(vmm._flight_locs())

    def test_qsa_host_kv_prefill_packs_once_only_when_extend_has_host_rows(self):
        import torch

        qsa_hook_path = os.path.join(ROOT, "python", "yuzuri", "hooks", "qsa_host_kv_prefill.py")
        spec = importlib.util.spec_from_file_location("qsa_host_kv_prefill_test", qsa_hook_path)
        qsa_hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qsa_hook)

        calls: list[str] = []
        fake_vmm = types.ModuleType("sglang.srt.layers.moe.kt_kv_vmm")
        host_flag = {"on": False}
        fake_vmm.extend_has_host_rows = lambda: host_flag["on"]

        fake_sa = types.SimpleNamespace(
            pack_qsa_prefill_kv=lambda **kw: (
                calls.append("pack"),
                (
                    torch.zeros((kw["total_k"], kw["k"].shape[1], kw["k"].shape[2]), dtype=kw["output_dtype"]),
                    torch.zeros((kw["total_k"], kw["v"].shape[1], kw["v"].shape[2]), dtype=kw["output_dtype"]),
                ),
            )[1],
            sparse_gqa_fwd_interface_triton_ck=lambda q, pk, pv, idx, cu_q, cu_k, kv_lens, scale, max_q=None: (
                calls.append("triton_ck"),
                torch.ones_like(q),
            )[1],
        )

        def orig_paged(q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q):
            calls.append("paged")
            return torch.zeros_like(q)

        wrapped = qsa_hook._make_wrapper(fake_sa, orig_paged)
        q = torch.zeros((64, 16, 256), dtype=torch.bfloat16)
        k_cache = torch.zeros((512, 2, 256), dtype=torch.bfloat16)
        v_cache = torch.zeros((512, 2, 256), dtype=torch.bfloat16)
        slot_table = torch.arange(256, dtype=torch.int32).reshape(1, 256)
        indices = torch.zeros((68, 32), dtype=torch.int32)  # includes 4 DP padding rows
        cu_q = torch.tensor([0, 64], dtype=torch.int32)
        kv_lens = torch.tensor([256], dtype=torch.int32)

        fake_moe = types.ModuleType("sglang.srt.layers.moe")
        fake_moe.kt_kv_vmm = fake_vmm
        stubs = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.moe": fake_moe,
            "sglang.srt.layers.moe.kt_kv_vmm": fake_vmm,
        }
        with mock.patch.dict(sys.modules, stubs):
            out_gpu = wrapped(q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, 0.1, max_q=64)
            self.assertEqual(calls, ["paged"])
            self.assertEqual(float(out_gpu.sum().item()), 0.0)

            calls.clear()
            host_flag["on"] = True
            out_host = wrapped(q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, 0.1, max_q=64)
            self.assertEqual(calls, ["pack", "triton_ck"])
            self.assertEqual(float(out_host.sum().item()), float(q.numel()))

    def test_ml5_vision_builds_on_cpu_when_mm_on_demand_enabled(self):
        mm_hook_path = os.path.join(ROOT, "python", "yuzuri", "hooks", "mm_encoder_on_demand.py")
        spec = importlib.util.spec_from_file_location("mm_encoder_on_demand_test", mm_hook_path)
        mm_hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mm_hook)

        observed: list[str] = []

        class _FakeDev:
            def __init__(self, kind: str, idx: int = 0):
                self.type = kind
                self.index = idx

        active_dev = {"cur": _FakeDev("cuda", 1)}

        @contextlib.contextmanager
        def _fake_device_ctx(kind):
            prev = active_dev["cur"]
            active_dev["cur"] = _FakeDev(kind if isinstance(kind, str) else kind.type, 0)
            try:
                yield
            finally:
                active_dev["cur"] = prev

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        fake_torch.get_default_device = lambda: active_dev["cur"]
        fake_torch.device = _fake_device_ctx

        fake_mm_on_demand = types.SimpleNamespace(ENABLED=True)
        fake_layers = types.ModuleType("sglang.srt.layers")
        fake_layers.mm_on_demand = fake_mm_on_demand

        class FakeVision:
            def __init__(self, vcfg, hidden):
                observed.append(active_dev["cur"].type)

        fake_ml5 = types.SimpleNamespace(MistralLarge5Vision=FakeVision)
        mm_hook._install_ml5_vision(fake_ml5)

        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.layers": fake_layers,
        }
        with mock.patch.dict(sys.modules, stubs):
            v = fake_ml5.MistralLarge5Vision("vcfg", 5632)
            self.assertEqual(observed, ["cpu"])
            self.assertEqual(v._mm_on_demand_dev.type, "cuda")
            self.assertEqual(v._mm_on_demand_dev.index, 1)


if __name__ == "__main__":
    unittest.main()
