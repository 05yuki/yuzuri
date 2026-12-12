import importlib.util
from datetime import timedelta
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

for dependency in ("torch", "safetensors", "numpy"):
    if importlib.util.find_spec(dependency) is None:
        raise unittest.SkipTest(f"{dependency} is required for MemT tensor tests")

import torch

from yuzuri.memt.backends import (
    Dsv4CompressedMLABackend,
    QsaGdnBackend,
    StandardMHABackend,
    _apply_mha_rope_keys,
    resolve_memt_backend,
)
from yuzuri.memt.format import MemtError, QSASparseBudget, sha256_bytes
from yuzuri.memt.runtime import MemtRuntimeController
from yuzuri.memt.store import MemtSnapshotStore


class _FakeRotary:
    def __init__(self, d_rot: int = 16):
        self.d_rot = d_rot
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_rot, 2, dtype=torch.float32) / d_rot))
        t = torch.arange(0, 2048, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self.cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)

    def __call__(self, x, positions):
        p = positions.long()
        return self.cos_cached[p].to(x.device), self.sin_cached[p].to(x.device)


class _FakeMHAPool:
    def __init__(self, num_layers: int, max_slots: int, h_kv: int, d_head: int):
        self.start_layer = 0
        self.layer_num = num_layers
        self.dtype = torch.bfloat16
        self.k_buffer = [torch.zeros((max_slots, h_kv, d_head), dtype=torch.bfloat16) for _ in range(num_layers)]
        self.v_buffer = [torch.zeros((max_slots, h_kv, d_head), dtype=torch.bfloat16) for _ in range(num_layers)]

    def get_kv_buffer(self, layer_id: int):
        return self.k_buffer[layer_id], self.v_buffer[layer_id]


class _FakeAllocator:
    def __init__(self, max_slots: int):
        self.page_size = 1
        self._cursor = 0
        self._max = max_slots

    def alloc(self, n: int):
        if self._cursor + n > self._max:
            return None
        out = torch.arange(self._cursor, self._cursor + n, dtype=torch.int64)
        self._cursor += n
        return out

    def free(self, slots):
        pass


class _FakeReqPool:
    def __init__(self, max_reqs: int = 8, max_len: int = 2048):
        self.req_to_token = torch.zeros((max_reqs, max_len), dtype=torch.int64)
        self._next = 0

    def alloc(self, reqs):
        rows = []
        for r in reqs:
            idx = self._next
            self._next += 1
            r.kv.req_pool_idx = idx
            rows.append(idx)
        return rows


class _FakeReqKv:
    def __init__(self):
        self.req_pool_idx = None
        self.kv_allocated_len = 0
        self.kv_committed_len = 0
        self.cache_protected_len = 0

    def set_row_len(self, n: int):
        self.kv_allocated_len = n
        self.kv_committed_len = n


class _FakeReq:
    def __init__(self, rid: str, token_ids):
        self.rid = rid
        self.origin_input_ids = list(token_ids)
        self.origin_input_ids_unpadded = self.origin_input_ids
        self.prefix_len = 0
        self.kv = _FakeReqKv()


def _roundtrip_rank(rank, td, use_cuda):
    from yuzuri.memt import backends

    dist = torch.distributed
    dist.init_process_group("gloo", init_method=Path(td, "init").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        device = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
        pool = _FakeMHAPool(1, 64, 1, 32)
        pool.k_buffer[0] = pool.k_buffer[0].to(device)
        pool.v_buffer[0] = pool.v_buffer[0].to(device)
        req_pool = _FakeReqPool()
        alloc = _FakeAllocator(64)
        ctrl = MemtRuntimeController(store=MemtSnapshotStore(Path(td)))
        ctrl.model_runner = types.SimpleNamespace(
            device=device, tp_rank=rank, tp_size=2, token_to_kv_pool=pool,
            token_to_kv_pool_allocator=alloc, req_to_token_pool=req_pool,
            model=types.SimpleNamespace(layers=[types.SimpleNamespace(rotary_emb=_FakeRotary())]),
            server_args=types.SimpleNamespace(quantization="fp8"),
            model_config=types.SimpleNamespace(model_path="/models/test", hf_text_config=types.SimpleNamespace(
                model_type="test", num_hidden_layers=1, num_key_value_heads=2, head_dim=32, eos_token_id=1)))
        with mock.patch.object(backends, "_tp_cpu_group", return_value=dist.group.WORLD):
            key = "generic-proj/ch1-1.memt"
            ctrl.commit_begin(dict(session_id="s", project_id="generic-proj", chapter_id="ch1-1",
                                   out_path=key, source_final_sha256=sha256_bytes(b"text"), chunk_size=4096))
            session = ctrl.commit_sessions["s"]
            session.budget = QSASparseBudget(sink_tokens=4, recent_tokens=4, salient_tokens=4, max_pin_blocks=0)
            ctrl.commit_stage_chunk(dict(session_id="s", rid="c", chunk_idx=0, chunk_len=16))
            req = _FakeReq("c", list(range(16)))
            ctrl.mount_into_request(req)
            req_pool.alloc([req])
            req_pool.req_to_token[req.kv.req_pool_idx, :16] = alloc.alloc(16)
            # The two ranks prefer different middle blocks. The global winner starts at 8.
            pool.k_buffer[0][4:8] = 4 if rank == 0 else 1
            pool.k_buffer[0][8:12] = 1 if rank == 0 else 8
            for i in range(16):
                pool.v_buffer[0][i] = rank * 16 + i
            ctrl.capture_finished_commit_req(req)
            assert session.mha_layers[0].orig_block_starts.tolist() == [0, 8, 12]
            result = ctrl.commit_finish({"session_id": "s"})
            hashes = [result["snapshot_sha256"] if rank == 0 else None]
            dist.broadcast_object_list(hashes, src=0)
            ctrl.stage_mount("read", key, hashes[0])
            read = _FakeReq("read", [1])
            ctrl.mount_into_request(read)
            ctrl.confirm_mount("read")
            slots = req_pool.req_to_token[read.kv.req_pool_idx, :12]
            expected = torch.tensor([*range(4), *range(8, 16)]) + rank * 16
            torch.testing.assert_close(pool.v_buffer[0][slots, 0, 0].float().cpu(), expected.float())
            try:
                backends._gather_aligned_shards(2, torch.tensor([rank]))
            except MemtError as exc:
                assert exc.code == "tp_position_mismatch"
            else:
                raise AssertionError("misaligned TP positions accepted")
    finally:
        dist.destroy_process_group()


class TestMemtGenericBackends(unittest.TestCase):
    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo unavailable")
    def test_tp2_eviction_save_reload(self):
        with tempfile.TemporaryDirectory() as td:
            torch.multiprocessing.spawn(_roundtrip_rank, args=(td, os.getenv("YUZURI_TEST_CUDA") == "1"), nprocs=2)

    def test_structure_auto_detection_without_model_names(self):
        # 1. Compressed MLA + Indexer pool -> Dsv4CompressedMLABackend
        r_dsv = types.SimpleNamespace(
            token_to_kv_pool=types.SimpleNamespace(
                kv_pools={4: object(), 1: object()},
                index_pools={4: object(), 1: object()},
                sources_by_ratio={4: [1, 5], 1: [9]},
            ),
            req_to_token_pool=types.SimpleNamespace(),
            model_config=types.SimpleNamespace(
                hf_text_config=types.SimpleNamespace(
                    model_type="custom_mla",
                    num_hidden_layers=12,
                    head_dim=256,
                    qk_rope_head_dim=32,
                    eos_token_id=999,
                )
            ),
        )
        be_dsv = resolve_memt_backend(r_dsv)
        self.assertIsInstance(be_dsv, Dsv4CompressedMLABackend)
        self.assertEqual(be_dsv.derive_arch_signature(r_dsv), "custom_mla:L12:kvsrc3:d256:r32:c4x2_c1x1")
        self.assertEqual(be_dsv.derive_budget(r_dsv).block_size, 4)
        self.assertEqual(be_dsv.derive_eos_token_id(r_dsv), 999)

        # 2. MambaPool present -> QsaGdnBackend
        r_qsa = types.SimpleNamespace(
            token_to_kv_pool=types.SimpleNamespace(k_buffer=[], v_buffer=[]),
            req_to_token_pool=types.SimpleNamespace(mamba_pool=object()),
            model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(model_type="hybrid_x")),
        )
        self.assertIsInstance(resolve_memt_backend(r_qsa), QsaGdnBackend)

        # 3. Standard k_buffer/v_buffer pool -> StandardMHABackend
        r_mha = types.SimpleNamespace(
            token_to_kv_pool=_FakeMHAPool(num_layers=2, max_slots=64, h_kv=4, d_head=32),
            req_to_token_pool=_FakeReqPool(),
            tp_size=2,
            model_config=types.SimpleNamespace(
                hf_text_config=types.SimpleNamespace(
                    model_type="unknown_gqa_v9",
                    num_hidden_layers=2,
                    num_key_value_heads=8,
                    head_dim=32,
                    eos_token_id=[777, 778],
                )
            ),
        )
        be_mha = resolve_memt_backend(r_mha)
        self.assertIsInstance(be_mha, StandardMHABackend)
        self.assertEqual(be_mha.derive_arch_signature(r_mha), "unknown_gqa_v9:L2:mha:Hkv8:d32")
        self.assertEqual(be_mha.derive_eos_token_id(r_mha), 777)

    def test_standard_mha_backend_full_commit_mount_and_chain_e2e(self):
        L, H_kv, D, d_rot = 2, 2, 32, 16
        rotary = _FakeRotary(d_rot=d_rot)
        fake_layers = [types.SimpleNamespace(rotary_emb=rotary) for _ in range(L)]
        kv_pool = _FakeMHAPool(num_layers=L, max_slots=2048, h_kv=H_kv, d_head=D)
        alloc = _FakeAllocator(max_slots=2048)
        req_pool = _FakeReqPool()

        runner = types.SimpleNamespace(
            device=torch.device("cpu"),
            tp_rank=0,
            tp_size=1,
            token_to_kv_pool=kv_pool,
            token_to_kv_pool_allocator=alloc,
            req_to_token_pool=req_pool,
            model=types.SimpleNamespace(layers=fake_layers),
            server_args=types.SimpleNamespace(quantization="fp8"),
            model_config=types.SimpleNamespace(
                model_path="/models/custom-gqa-35b",
                hf_text_config=types.SimpleNamespace(
                    model_type="custom_gqa_35b",
                    num_hidden_layers=L,
                    num_key_value_heads=H_kv,
                    head_dim=D,
                    eos_token_id=50256,
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as td:
            ctrl = MemtRuntimeController(store=MemtSnapshotStore(Path(td)))
            ctrl.model_runner = runner
            self.assertEqual(ctrl.backend().kind, "mha_gqa")
            self.assertEqual(ctrl.model_arch_signature(), "custom_gqa_35b:L2:mha:Hkv2:d32")

            # --- Chapter 1 commit (32 tokens = 8 blocks of 4) ---
            begin1 = ctrl.commit_begin({
                "session_id": "s1",
                "project_id": "generic-proj",
                "chapter_id": "ch1-1",
                "out_path": "generic-proj/ch1-1.memt",
                "source_final_sha256": sha256_bytes(b"ch1"),
                "chunk_size": 4096,
                "pinned_terms": [{"term": "蒼穹の塔", "tier": "permanent"}],
            })
            self.assertEqual(begin1["block_size"], 4)
            ctrl.commit_stage_chunk({
                "session_id": "s1",
                "rid": "c1-r0",
                "chunk_idx": 0,
                "chunk_len": 32,
                "pin_hits": {"8": ["蒼穹の塔", "permanent"]},
            })
            req1 = _FakeReq("c1-r0", list(range(10, 42)))
            ctrl.mount_into_request(req1)

            # Simulate SGLang prefill writing RoPE-rotated K and V into kv_pool
            g = torch.Generator().manual_seed(123)
            k1_pre_true = torch.randn((L, H_kv, 32, D), generator=g).to(torch.bfloat16)
            v1_true = torch.randn((L, H_kv, 32, D), generator=g).to(torch.bfloat16)
            k1_rot = _apply_mha_rope_keys(k1_pre_true, rotary, offset=0, inverse=False)
            req_pool.alloc([req1])
            slots1 = alloc.alloc(32)
            req_pool.req_to_token[req1.kv.req_pool_idx, :32] = slots1
            for li in range(L):
                kv_pool.k_buffer[li][slots1] = k1_rot[li].transpose(0, 1)
                kv_pool.v_buffer[li][slots1] = v1_true[li].transpose(0, 1)

            ctrl.capture_finished_commit_req(req1)
            fin1 = ctrl.commit_finish({"session_id": "s1"})
            self.assertEqual(fin1["status"], "ok")
            self.assertEqual(fin1["prefix_tokens"], 32)
            self.assertTrue(fin1["manifest"]["mha_sparse_kv"]["enabled"])
            self.assertEqual(fin1["manifest"]["weight_quant_mode"], "fp8")

            # --- Mount ch1-1 into a fresh read-only request and verify injected K/V ---
            staged = ctrl.stage_mount("read-1", fin1["snapshot_path"], fin1["snapshot_sha256"])
            self.assertEqual(staged["prefix_tokens"], 32)
            req_read = _FakeReq("read-1", [100, 101, 102])
            lease = ctrl.mount_into_request(req_read)
            self.assertEqual(lease.prefix_tokens, 32)
            self.assertEqual(req_read.prefix_len, 32)
            self.assertEqual(req_read.origin_input_ids[:32], [50256] * 32)
            self.assertEqual(req_read.origin_input_ids[32:], [100, 101, 102])
            self.assertTrue(req_read.skip_radix_cache_insert)

            inj_slots = req_pool.req_to_token[req_read.kv.req_pool_idx, :32]
            for li in range(L):
                k_got = kv_pool.k_buffer[li][inj_slots].transpose(0, 1)
                v_got = kv_pool.v_buffer[li][inj_slots].transpose(0, 1)
                self.assertLess((k_got.float() - k1_rot[li].float()).abs().max().item(), 0.08)
                self.assertLess((v_got.float() - v1_true[li].float()).abs().max().item(), 0.08)

            # --- Chapter 2 chained on Chapter 1 ---
            begin2 = ctrl.commit_begin({
                "session_id": "s2",
                "project_id": "generic-proj",
                "chapter_id": "ch1-2",
                "out_path": "generic-proj/ch1-2.memt",
                "parent_snapshot_path": fin1["snapshot_path"],
                "parent_snapshot_sha256": fin1["snapshot_sha256"],
                "source_final_sha256": sha256_bytes(b"ch2"),
                "chunk_size": 4096,
                "pinned_terms": [{"term": "白銀の扉", "tier": "event"}],
            })
            self.assertEqual(begin2["global_cursor"], 32)
            ctrl.commit_stage_chunk({
                "session_id": "s2",
                "rid": "c2-r0",
                "chunk_idx": 0,
                "chunk_len": 24,
                "pin_hits": {"40": ["白銀の扉", "event"]},
            })
            req2 = _FakeReq("c2-r0", list(range(50, 74)))
            lease2 = ctrl.mount_into_request(req2)
            self.assertEqual(lease2.prefix_tokens, 32)

            k2_pre_true = torch.randn((L, H_kv, 24, D), generator=g).to(torch.bfloat16)
            v2_true = torch.randn((L, H_kv, 24, D), generator=g).to(torch.bfloat16)
            k2_rot = _apply_mha_rope_keys(k2_pre_true, rotary, offset=32, inverse=False)
            slots2 = alloc.alloc(24)
            req_pool.req_to_token[req2.kv.req_pool_idx, 32:56] = slots2
            for li in range(L):
                kv_pool.k_buffer[li][slots2] = k2_rot[li].transpose(0, 1)
                kv_pool.v_buffer[li][slots2] = v2_true[li].transpose(0, 1)

            ctrl.capture_finished_commit_req(req2)
            fin2 = ctrl.commit_finish({"session_id": "s2"})
            self.assertEqual(fin2["committed_tokens"], 56)
            self.assertEqual(fin2["prefix_tokens"], 56)
            carried_terms = [e["term"] for e in fin2["manifest"]["mha_sparse_kv"]["pinned_terms"]]
            self.assertIn("蒼穹の塔", carried_terms)
            self.assertIn("白銀の扉", carried_terms)


if __name__ == "__main__":
    unittest.main()
