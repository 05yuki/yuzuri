import concurrent.futures
import json
import os
import struct
import sys
import tempfile
import types
import unittest

import numpy as np
import torch


def _write_synthetic_safetensors(path: str, num_experts: int, N_full: int, H: int, sublayer: int = 12):
    tensors = {}
    rng = np.random.default_rng(42)
    for e in range(num_experts):
        base = f"layers.{sublayer}.experts.{e}"
        tensors[f"{base}.w1.weight"] = rng.integers(0, 256, size=(N_full, H // 2), dtype=np.uint8)
        tensors[f"{base}.w1.weight_scale"] = rng.integers(0, 256, size=(N_full, H // 32), dtype=np.uint8)
        tensors[f"{base}.w2.weight"] = rng.integers(0, 256, size=(H, N_full // 2), dtype=np.uint8)
        tensors[f"{base}.w2.weight_scale"] = rng.integers(0, 256, size=(H, N_full // 32), dtype=np.uint8)

    header = {}
    chunks = []
    off = 0
    for k, arr in tensors.items():
        b = arr.tobytes()
        header[k] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        chunks.append(b)
        off += len(b)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return tensors


def _load_module():
    import importlib.util
    from unittest import mock

    stub_names = (
        "sglang",
        "sglang.srt",
        "sglang.srt.runtime_context",
        "sglang.srt.layers",
        "sglang.srt.layers.moe",
        "sglang.srt.layers.moe.kt_stream_threshold",
    )
    stubs = {name: types.ModuleType(name) for name in stub_names}
    stubs["sglang.srt.runtime_context"].get_parallel = lambda: types.SimpleNamespace(tp_rank=0, tp_size=1)
    stubs["sglang.srt.layers.moe.kt_stream_threshold"].START = 16
    stubs["sglang.srt.layers.moe.kt_stream_threshold"].get = lambda: 16
    stubs["sglang.srt.layers.moe"].kt_stream_threshold = stubs["sglang.srt.layers.moe.kt_stream_threshold"]

    mod_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_stream_prefill_mxfp4_ng.py",
    )
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("kt_stream_prefill_mxfp4_ng_test", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class TestMxfp4NgBounce(unittest.TestCase):
    def test_mmap_views_match_full_tp1_and_tp2(self):
        mod = _load_module()
        num_experts, N_full, H = 8, 128, 64
        with tempfile.TemporaryDirectory() as td:
            st_path = os.path.join(td, "model-00001-of-00001.safetensors")
            ref = _write_synthetic_safetensors(st_path, num_experts, N_full, H, sublayer=12)
            st_index, sublayers = mod._scan_safetensors_index(td)
            self.assertEqual(sublayers, [12])

            for tp_size in (1, 2):
                N = N_full // tp_size
                for rank in range(tp_size):
                    pool = mod._MmapPool()
                    try:
                        w1_row_start = rank * N
                        w2_col_byte_start = rank * (N // 2)
                        w2_col_byte_len = N // 2
                        w2s_col_start = rank * (N // 32)
                        w2s_col_len = N // 32

                        w1_v, w1s_v, w2_v, w2s_v = [], [], [], []
                        for e in range(num_experts):
                            bk = f"layers.12.experts.{e}"
                            fp, off, _, _ = st_index[f"{bk}.w1.weight"]
                            mm = pool.get(fp)
                            w1_v.append(np.frombuffer(mm, dtype=np.uint8, count=N * (H // 2), offset=off + w1_row_start * (H // 2)).reshape(N, H // 2))
                            fp, off, _, _ = st_index[f"{bk}.w1.weight_scale"]
                            mm = pool.get(fp)
                            w1s_v.append(np.frombuffer(mm, dtype=np.uint8, count=N * (H // 32), offset=off + w1_row_start * (H // 32)).reshape(N, H // 32))
                            fp, off, _, shape = st_index[f"{bk}.w2.weight"]
                            mm = pool.get(fp)
                            w2_v.append(np.ndarray(shape=(H, w2_col_byte_len), dtype=np.uint8, buffer=mm, offset=off + w2_col_byte_start, strides=(shape[1], 1)))
                            fp, off, _, shape = st_index[f"{bk}.w2.weight_scale"]
                            mm = pool.get(fp)
                            w2s_v.append(np.ndarray(shape=(H, w2s_col_len), dtype=np.uint8, buffer=mm, offset=off + w2s_col_start, strides=(shape[1], 1)))

                        bank = mod._MmapLayerBank(w1_v, w1s_v, w2_v, w2s_v)
                        bounce = mod._BounceSlot(4, N, H, pin=False)
                        indices = [7, 2, 5, 0]
                        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                            bank.copy_group_into(indices, bounce, ex)

                        for i, e in enumerate(indices):
                            bk = f"layers.12.experts.{e}"
                            np.testing.assert_array_equal(bounce.w1_np[i], ref[f"{bk}.w1.weight"][w1_row_start : w1_row_start + N])
                            np.testing.assert_array_equal(bounce.w1s_np[i], ref[f"{bk}.w1.weight_scale"][w1_row_start : w1_row_start + N])
                            np.testing.assert_array_equal(bounce.w2_np[i], ref[f"{bk}.w2.weight"][:, w2_col_byte_start : w2_col_byte_start + w2_col_byte_len])
                            np.testing.assert_array_equal(bounce.w2s_np[i], ref[f"{bk}.w2.weight_scale"][:, w2s_col_start : w2s_col_start + w2s_col_len])
                    finally:
                        pool.close()

    def test_bounce_wait_ready_synchronizes_in_flight_dma(self):
        mod = _load_module()
        b = mod._BounceSlot(2, 32, 64, pin=False)
        calls = []

        class FakeEvent:
            def synchronize(self):
                calls.append("sync")

        b.dma_done = FakeEvent()
        b.dma_in_flight = False
        b.wait_ready()
        self.assertEqual(calls, [])

        b.dma_in_flight = True
        b.wait_ready()
        self.assertEqual(calls, ["sync"])
        self.assertFalse(b.dma_in_flight)

    def test_copy_expert_to_gpu_with_mirrors_cpu(self):
        mod = _load_module()
        N, H = 64, 64
        w1 = np.arange(N * (H // 2), dtype=np.uint8).reshape(N, H // 2)
        w1s = (np.arange(N * (H // 32), dtype=np.uint8) + 7).reshape(N, H // 32)
        w2 = (np.arange(H * (N // 2), dtype=np.uint8) + 13).reshape(H, N // 2)
        w2s = (np.arange(H * (N // 32), dtype=np.uint8) + 29).reshape(H, N // 32)

        inst = mod.MXFP4NonGatedStreamPrefill.__new__(mod.MXFP4NonGatedStreamPrefill)
        inst.host_banks = {0: mod._MmapLayerBank([w1], [w1s], [w2], [w2s])}
        inst._single_ring = [mod._SingleExpertStage(N, H, pin=False) for _ in range(2)]
        inst._single_cursor = 0
        inst.expert_bytes = w1.size + w1s.size + w2.size + w2s.size

        dst_w1 = torch.zeros((N, H // 2), dtype=torch.uint8)
        dst_w1s = torch.zeros((N, H // 32), dtype=torch.uint8)
        dst_w2 = torch.zeros((H, N // 2), dtype=torch.uint8)
        dst_w2s = torch.zeros((H, N // 32), dtype=torch.uint8)
        mir_w1 = torch.zeros((2, N, H // 2), dtype=torch.uint8)

        nbytes = inst.copy_expert_to_gpu(
            0, 0, dst_w1, dst_w1s, dst_w2, dst_w2s,
            mirrors=(mir_w1, None, None, None), mirror_slot=1,
        )
        self.assertEqual(nbytes, inst.expert_bytes)
        np.testing.assert_array_equal(dst_w1.numpy(), w1)
        np.testing.assert_array_equal(dst_w1s.numpy(), w1s)
        np.testing.assert_array_equal(dst_w2.numpy(), w2)
        np.testing.assert_array_equal(dst_w2s.numpy(), w2s)
        np.testing.assert_array_equal(mir_w1[1].numpy(), w1)


if __name__ == "__main__":
    unittest.main()


class TestUnifiedPinnedReduction(unittest.TestCase):
    def test_zero_copy_streamers_keep_direct_cudaHostRegister(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            "python/yuzuri/tree/srt/layers/moe/kt_stream_prefill_bf16.py",
            "python/yuzuri/tree/srt/layers/moe/kt_stream_prefill.py",
        ):
            with open(os.path.join(root, rel), "r", encoding="utf-8") as fh:
                src = fh.read()
            self.assertIn("cudaHostRegister", src, rel)
            self.assertNotIn("KT_GPU_STREAM_PIN_MODE", src, rel)

    def test_host_embedding_and_mm_on_demand_default_pageable(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        he = open(os.path.join(root, "python/yuzuri/tree/srt/layers/host_embedding.py")).read()
        mm = open(os.path.join(root, "python/yuzuri/tree/srt/layers/mm_on_demand.py")).read()
        self.assertIn("KT_HOST_EMBED_PIN", he)
        self.assertIn("KT_MM_ON_DEMAND_PIN", mm)
