"""Unit and HTTP-contract tests for yuzuri.memt (memt-v2: 36-GDN int8 + 12-QSA sparse pre-RoPE int8)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from yuzuri.memt.format import (
    DEFAULT_ARCH_SIGNATURE,
    FLAG_PIN_EVENT,
    FLAG_PIN_PERMANENT,
    FLAG_SINK,
    FLASH_NEXT_CONV_K,
    FLASH_NEXT_CONV_Q,
    FLASH_NEXT_CONV_V,
    FLASH_NEXT_CONV_W,
    FLASH_NEXT_EOS_TOKEN_ID,
    FLASH_NEXT_PLE_SHORT_CONV_W,
    FORMAT_VERSION,
    MemtError,
    MemtV2Meta,
    QSALayerState,
    QSASparseBudget,
    assert_no_runtime_markers,
    evict_qsa_layer_state_v2,
    fn_engine_conv_to_memt,
    fn_engine_gdn_to_memt,
    load_and_verify_memt_v2_snapshot,
    memt_conv_to_fn_engine,
    memt_gdn_to_fn_engine,
    merge_tp_gdn_shards,
    merge_tp_qsa_shards,
    normalize_pinned_terms,
    resolve_logical_key,
    save_memt_v2_snapshot,
    slice_gdn_for_tp_rank,
    slice_qsa_for_tp_rank,
)
from yuzuri.memt.runtime import (
    MemtRuntimeController,
    apply_rope_to_key,
    rotate_qsa_pre_rope_for_prefix,
    unrotate_qsa_from_prefix,
)
from yuzuri.memt.store import MemtSnapshotStore
from yuzuri.memt.wire import (
    MemoryMountReceipt,
    format_c0_model_tag,
    parse_memory_directive,
    rewrite_sse_chunk,
)


def _make_dummy_snapshot(
    store_root: Path,
    rel_key: str,
    *,
    project_id: str = "demo_novel",
    chapter_id: str = "ch1-1",
    L_gdn: int = 4,
    L_qsa: int = 2,
    M: int = 16,
    pinned_terms=None,
    seed: int = 7,
):
    torch.manual_seed(seed)
    H, dv, dk = 48, 128, 128
    full_t = torch.randn(L_gdn, H, dv, dk, dtype=torch.float32) * 0.4
    cq = torch.randn(L_gdn, FLASH_NEXT_CONV_Q, FLASH_NEXT_CONV_W, dtype=torch.bfloat16)
    ck = torch.randn(L_gdn, FLASH_NEXT_CONV_K, FLASH_NEXT_CONV_W, dtype=torch.bfloat16)
    cv = torch.randn(L_gdn, FLASH_NEXT_CONV_V, FLASH_NEXT_CONV_W, dtype=torch.bfloat16)
    ple_sc = torch.randn(1, 4 * 2560, FLASH_NEXT_PLE_SHORT_CONV_W, dtype=torch.bfloat16)
    ple_ng = torch.tensor([FLASH_NEXT_EOS_TOKEN_ID, FLASH_NEXT_EOS_TOKEN_ID], dtype=torch.int64)

    qsa_k = torch.randn(L_qsa, 2, M, 256, dtype=torch.bfloat16) * 0.5
    qsa_v = torch.randn(L_qsa, 2, M, 256, dtype=torch.bfloat16) * 0.5
    qsa_bk = torch.randn(L_qsa, M // 4, 128, dtype=torch.bfloat16) * 0.5
    qsa_pos = torch.arange(0, M, 4, dtype=torch.int64).unsqueeze(0).expand(L_qsa, -1).contiguous()
    qsa_sc = torch.linspace(1.0, 2.0, M // 4, dtype=torch.float32).unsqueeze(0).expand(L_qsa, -1).contiguous()

    norm_pin, _, pin_sha = normalize_pinned_terms(pinned_terms or [])
    meta = MemtV2Meta(
        project_id=project_id,
        chapter_id=chapter_id,
        base_model_id="qwen38-flash-next-uncensored",
        base_model_config_sha256="a" * 64,
        source_final_sha256="b" * 64,
        committed_tokens=4096,
        pinned_terms=norm_pin,
        pinned_terms_sha256=pin_sha,
    )
    out_dir = resolve_logical_key(store_root, rel_key)
    man = save_memt_v2_snapshot(
        out_dir,
        meta,
        gdn_temporal=full_t,
        conv_q=cq,
        conv_k=ck,
        conv_v=cv,
        qsa_k_pre=qsa_k,
        qsa_v=qsa_v,
        qsa_bk_pre=qsa_bk,
        qsa_block_orig_pos=qsa_pos,
        qsa_block_scores=qsa_sc,
        ple_short_conv=ple_sc,
        ple_ngram_context=ple_ng,
    )
    return man, (full_t, cq, ck, cv, qsa_k, qsa_v, qsa_bk, ple_sc, ple_ng)


class TestMemtV2Format(unittest.TestCase):
    def test_save_verify_load_and_tp_sharding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man, orig = _make_dummy_snapshot(
                root, "demo_novel/ch1-1.memt", pinned_terms=["灯台守", {"term": "港湾局", "tier": "event"}]
            )
            full_t, cq, ck, cv, qsa_k, qsa_v, qsa_bk, ple_sc, ple_ng = orig
            self.assertEqual(man["format_version"], FORMAT_VERSION)
            self.assertEqual(man["rope_mode"], "prefix_compact")
            self.assertFalse(man["e_dyn"]["enabled"])
            self.assertTrue(man["qsa_sparse_kv"]["enabled"])
            self.assertEqual(man["qsa_sparse_kv"]["kept_tokens"], 16)

            # fn_engine <-> memt axis transpose & conv 4<->3 identity
            fn_s = torch.randn(1, 48, 128, 128, dtype=torch.float32)
            self.assertTrue(torch.equal(fn_s, memt_gdn_to_fn_engine(fn_engine_gdn_to_memt(fn_s))))
            fn_c = torch.randn(1, 10240, 4, dtype=torch.bfloat16)
            self.assertTrue(torch.equal(fn_c[:, :, -3:], memt_conv_to_fn_engine(fn_engine_conv_to_memt(fn_c))[:, :, -3:]))

            # TP=2 GDN & QSA slice/merge bit-exact
            r0_t, r0_c = slice_gdn_for_tp_rank(full_t, cq, ck, cv, 0, 2)
            r1_t, r1_c = slice_gdn_for_tp_rank(full_t, cq, ck, cv, 1, 2)
            mt, mq, mk, mv = merge_tp_gdn_shards([r0_t, r1_t], [r0_c, r1_c])
            self.assertTrue(torch.equal(full_t, mt))
            self.assertTrue(torch.equal(cq, mq) and torch.equal(ck, mk) and torch.equal(cv, mv))

            qk0, qv0 = slice_qsa_for_tp_rank(qsa_k, qsa_v, 0, 2)
            qk1, qv1 = slice_qsa_for_tp_rank(qsa_k, qsa_v, 1, 2)
            mqk, mqv = merge_tp_qsa_shards([qk0, qk1], [qv0, qv1])
            self.assertTrue(torch.equal(qsa_k, mqk) and torch.equal(qsa_v, mqv))

            # Verified load & quantization accuracy
            snap_dir = root / "demo_novel" / "ch1-1.memt"
            man2, gdn, qsa = load_and_verify_memt_v2_snapshot(
                snap_dir,
                expected_sha256=man["snapshot_sha256"],
                expected_arch_signature=DEFAULT_ARCH_SIGNATURE,
                expected_adapter_sha256="none",
            )
            self.assertEqual(man2, man)
            gdn_rel = (full_t - gdn["gdn.temporal"]).norm() / full_t.norm()
            qsa_rel = (qsa_k.float() - qsa["qsa.k_pre"].float()).norm() / qsa_k.float().norm()
            self.assertLess(float(gdn_rel), 0.015)
            self.assertLess(float(qsa_rel), 0.015)
            self.assertTrue(torch.equal(gdn["ple.short_conv_state"], ple_sc))
            self.assertTrue(torch.equal(gdn["ple.ngram_context"], ple_ng))

            # Tamper detection -> HTTP 409
            with self.assertRaises(MemtError) as cm:
                load_and_verify_memt_v2_snapshot(snap_dir, expected_sha256="0" * 64)
            self.assertEqual(cm.exception.status_code, 409)

            qsa_file = snap_dir / "qsa_sparse_kv.safetensors"
            raw = bytearray(qsa_file.read_bytes())
            raw[-1] ^= 0xFF
            qsa_file.write_bytes(bytes(raw))
            with self.assertRaises(MemtError) as cm:
                load_and_verify_memt_v2_snapshot(snap_dir, expected_sha256=man["snapshot_sha256"])
            self.assertEqual(cm.exception.status_code, 409)

    def test_unified_runtime_marker_regex_catches_japanese_adjacent_and_multiline(self):
        # Clean erotic prose must pass
        assert_no_runtime_markers("雨の夜の港町で古い灯台の明かりが静かに揺れていた。")
        bad_cases = [
            "本文VOICE_PHASE漏洩テスト",
            "秘所OHO_SCOPE混入",
            "前文VOICE_PATTERN後文",
            "<!-- VOICE_PHASE: ACTIVE -->",
            "<!--\nSTAGE_MARKER: ch1-2\n-->",
            "<!--\nOHO_SCOPE: start\n-->",
            "テキストBEAT_ID埋め込み",
        ]
        for s in bad_cases:
            with self.assertRaises(MemtError, msg=f"Should reject {s!r}") as cm:
                assert_no_runtime_markers(s)
            self.assertEqual(cm.exception.status_code, 400)

    def test_logical_key_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad in (
                "/etc/passwd",
                "../escape/ch1-1.memt",
                "demo_novel/../other/ch1-1.memt",
                "demo_novel/ch1-05.memt",  # zero-padded rejected
                "BAD_UPPER/ch1-1.memt",
                "demo_novel/ch0-1.memt",
                "demo_novel/sub/ch1-1.memt",
            ):
                with self.assertRaises(MemtError, msg=f"Should reject {bad!r}") as cm:
                    resolve_logical_key(root, bad)
                self.assertEqual(cm.exception.status_code, 400)

            # Symlink escape rejected
            outside = Path(tempfile.mkdtemp())
            try:
                (root / "symproj").symlink_to(outside)
                with self.assertRaises(MemtError) as cm:
                    resolve_logical_key(root, "symproj/ch1-1.memt")
                self.assertEqual(cm.exception.status_code, 400)
            finally:
                outside.rmdir()


class TestPinnedLaneAndEviction(unittest.TestCase):
    def test_normalize_pinned_terms_tiers_and_blacklist(self):
        norm, rej, sha = normalize_pinned_terms(
            [
                "灯台守",
                {"term": "灯台守", "tier": "event"},  # duplicate: permanent wins
                {"term": "銀の懐中時計", "tier": "event"},
                "VOICE_PHASE",
                "あんっ♥",
                "#ff00aa",
                "<!-- bad -->",
            ]
        )
        self.assertEqual(norm, [{"term": "灯台守", "tier": "permanent"}, {"term": "銀の懐中時計", "tier": "event"}])
        self.assertEqual(len(rej), 4)
        self.assertEqual(len(sha), 64)

    def test_20_chapter_accumulation_non_decaying_pinned_and_same_term_refresh(self):
        # Compact budget: sink=8 (2 blk), recent=8 (2 blk), salient=24 (6 blk) -> total 10 blk, max_pin=4
        budget = QSASparseBudget(
            sink_tokens=8, recent_tokens=8, salient_tokens=24, max_pin_blocks=4, per_term_cap=1, salient_decay=0.85
        )
        bs = 4
        # Build chapter 1: 12 blocks (48 tok), pin "綾音" (permanent) at pos=16 and "舞台装置" (event) at pos=20
        def _mk_chunk(start_pos: int, n_blk: int, base_score: float) -> QSALayerState:
            M = n_blk * bs
            return QSALayerState(
                k_pre=torch.zeros(2, M, 8),
                v=torch.zeros(2, M, 8),
                bk_pre=torch.zeros(n_blk, 8),
                orig_block_starts=torch.arange(start_pos, start_pos + M, bs, dtype=torch.int64),
                scores=torch.full((n_blk,), base_score, dtype=torch.float32),
            )

        st = _mk_chunk(0, 12, 1.0)
        st, info = evict_qsa_layer_state_v2(
            st, budget, new_pin_hits={16: ("綾音", "permanent"), 20: ("舞台装置", "event")}
        )
        self.assertIn(16, st.orig_block_starts.tolist())
        self.assertIn(20, st.orig_block_starts.tolist())

        # Accumulate 19 more chapters with high-scoring salient blocks + extra event pins
        cursor = 48
        for ch in range(2, 21):
            nxt = _mk_chunk(cursor, 10, 5.0 + ch)
            merged = QSALayerState(
                k_pre=torch.cat([st.k_pre, nxt.k_pre], dim=1),
                v=torch.cat([st.v, nxt.v], dim=1),
                bk_pre=torch.cat([st.bk_pre, nxt.bk_pre], dim=0),
                orig_block_starts=torch.cat([st.orig_block_starts, nxt.orig_block_starts], dim=0),
                scores=torch.cat([st.scores, nxt.scores], dim=0),
                flags=torch.cat([st.flags, nxt.flags], dim=0),
                pin_terms=list(st.pin_terms) + list(nxt.pin_terms),
            )
            hits = {cursor + 4: (f"一時語{ch}", "event")}
            if ch == 15:
                # Same-term refresh for "綾音" at ch 15!
                hits[cursor + 8] = ("綾音", "permanent")
            st, info = evict_qsa_layer_state_v2(
                merged, budget, new_pin_hits=hits, apply_salient_decay_before_pos=cursor
            )
            cursor += 40

        kept_starts = st.orig_block_starts.tolist()
        # Sink blocks 0, 4 survived all 20 chapters
        self.assertIn(0, kept_starts)
        self.assertIn(4, kept_starts)
        # Permanent term "綾音" survived all 20 chapters AND refreshed from pos=16 to ch15's pos!
        ch15_ayane_pos = 48 + (15 - 2) * 40 + 8
        self.assertNotIn(16, kept_starts)
        self.assertIn(ch15_ayane_pos, kept_starts)
        # Early event term was evicted when newer event terms filled max_pin, without touching permanent!
        self.assertNotIn(20, kept_starts)
        self.assertLessEqual(len(kept_starts), budget.total_blocks)


class TestStoreAndAtomicSwap(unittest.TestCase):
    def test_atomic_swap_success_and_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemtSnapshotStore(td)
            root = Path(td)
            m1_old, _ = _make_dummy_snapshot(root, "work1/ch1-1.memt", project_id="work1", chapter_id="ch1-1", seed=1)
            m2_old, _ = _make_dummy_snapshot(root, "work1/ch1-2.memt", project_id="work1", chapter_id="ch1-2", seed=2)
            m1_new, _ = _make_dummy_snapshot(
                root, "work1/.staging_run1/ch1-1.memt", project_id="work1", chapter_id="ch1-1", seed=11
            )
            m2_new, _ = _make_dummy_snapshot(
                root, "work1/.staging_run1/ch1-2.memt", project_id="work1", chapter_id="ch1-2", seed=12
            )

            # Wrong expected sha -> 409, live untouched
            with self.assertRaises(MemtError) as cm:
                store.atomic_swap(
                    project_id="work1",
                    staging_prefix="work1/.staging_run1",
                    chapters=["ch1-1", "ch1-2"],
                    expected_sha256={"ch1-1": m1_new["snapshot_sha256"], "ch1-2": "0" * 64},
                )
            self.assertEqual(cm.exception.status_code, 409)
            self.assertEqual(store.get_manifest("work1/ch1-1.memt")["snapshot_sha256"], m1_old["snapshot_sha256"])

            # Mid-swap failure -> full rollback leaving live byte-identical
            real_replace = os.replace
            calls = [0]

            def flaky_replace(src, dst):
                calls[0] += 1
                if calls[0] == 3:
                    raise OSError("simulated disk error")
                return real_replace(src, dst)

            with mock.patch("os.replace", side_effect=flaky_replace):
                with self.assertRaises(MemtError) as cm:
                    store.atomic_swap(
                        project_id="work1",
                        staging_prefix="work1/.staging_run1",
                        chapters=["ch1-1", "ch1-2"],
                        expected_sha256={
                            "ch1-1": m1_new["snapshot_sha256"],
                            "ch1-2": m2_new["snapshot_sha256"],
                        },
                    )
                self.assertEqual(cm.exception.status_code, 500)
            self.assertEqual(store.get_manifest("work1/ch1-1.memt")["snapshot_sha256"], m1_old["snapshot_sha256"])
            self.assertEqual(store.get_manifest("work1/ch1-2.memt")["snapshot_sha256"], m2_old["snapshot_sha256"])

            # Clean swap
            res = store.atomic_swap(
                project_id="work1",
                staging_prefix="work1/.staging_run1",
                chapters=["ch1-1", "ch1-2"],
                expected_sha256={
                    "ch1-1": m1_new["snapshot_sha256"],
                    "ch1-2": m2_new["snapshot_sha256"],
                },
                keep_backup=False,
            )
            self.assertEqual(res["status"], "ok")
            self.assertIsNone(res["backup_prefix"])
            self.assertEqual(store.get_manifest("work1/ch1-1.memt")["snapshot_sha256"], m1_new["snapshot_sha256"])
            self.assertEqual(store.get_manifest("work1/ch1-2.memt")["snapshot_sha256"], m2_new["snapshot_sha256"])


class TestWireAndASGIContract(unittest.TestCase):
    def test_parse_memory_directive_strict_cases(self):
        sha = "c" * 64
        # Default -> disabled
        self.assertEqual(parse_memory_directive({}, {}).mode, "disabled")
        # Header only
        d = parse_memory_directive(
            {
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "proj/ch1-2.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": sha,
            }
        )
        self.assertEqual((d.mode, d.snapshot_path, d.snapshot_sha256), ("readonly", "proj/ch1-2.memt", sha))
        # Equivalent header + body passes
        d2 = parse_memory_directive(
            {
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "proj/ch1-2.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": sha,
            },
            {"extra_body": {"memory": {"mode": "readonly", "snapshot_path": "proj/ch1-2.memt", "snapshot_sha256": sha}}},
        )
        self.assertEqual(d, d2)
        # Disagreeing header + body -> 400
        with self.assertRaises(MemtError) as cm:
            parse_memory_directive(
                {"X-Yuzuri-Memory-Mode": "disabled"},
                {"memory": {"mode": "readonly", "snapshot_path": "proj/ch1-2.memt", "snapshot_sha256": sha}},
            )
        self.assertEqual(cm.exception.status_code, 400)
        # Proofreader guard: disabled + non-empty path -> 400
        with self.assertRaises(MemtError) as cm:
            parse_memory_directive(
                {"X-Yuzuri-Memory-Mode": "disabled", "X-Yuzuri-Memory-Snapshot-Path": "proj/ch1-2.memt"}
            )
        self.assertEqual(cm.exception.status_code, 400)

    def test_c0_tags_and_sse_rewriter(self):
        r_ro = MemoryMountReceipt("readonly", "p/ch1-1.memt", "a" * 64, "none", 1040)
        self.assertEqual(format_c0_model_tag("flash-next", r_ro), f"flash-next#mem=ro:{'a'*16}:none")
        r_off = MemoryMountReceipt("disabled")
        self.assertEqual(format_c0_model_tag("flash-next", r_off), "flash-next#mem=off")

        frame1 = b'data: {"id":"1","model":"flash-'
        frame2 = b'next","choices":[]}\n\ndata: [DONE]\n\n'
        o1, carry = rewrite_sse_chunk(frame1, r_ro, b"")
        o2, carry = rewrite_sse_chunk(frame2, r_ro, carry)
        full = (o1 + o2).decode("utf-8")
        self.assertIn(f'"model":"flash-next#mem=ro:{"a"*16}:none"', full)
        self.assertIn("data: [DONE]", full)

    def test_fastapi_routes_and_middleware_end_to_end(self):
        try:
            from fastapi import FastAPI, Request
            from fastapi.responses import JSONResponse, StreamingResponse
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/starlette testclient not installed")

        from yuzuri.hooks.memt import attach_memt_routes

        with tempfile.TemporaryDirectory() as td:
            store = MemtSnapshotStore(td)
            man, _ = _make_dummy_snapshot(Path(td), "novel1/ch1-3.memt", project_id="novel1", chapter_id="ch1-3", M=32)
            rpc_log = []

            async def fake_rpc(method, payload):
                rpc_log.append((method, payload))
                return True, json.dumps({"ok": True})

            app = FastAPI()

            @app.post("/v1/chat/completions")
            async def chat(req: Request):
                body = await req.json()
                # Non-standard memory field must be stripped before reaching SGLang handler
                assert "memory" not in body
                if body.get("stream"):
                    async def gen():
                        yield 'data: {"id":"c1","model":"flash-next","choices":[{"delta":{"content":"hi"}}]}\n\n'
                        yield "data: [DONE]\n\n"
                    return StreamingResponse(gen(), media_type="text/event-stream")
                return JSONResponse(
                    {"id": "c1", "model": "flash-next", "usage": {"prompt_tokens": 123, "completion_tokens": 5}}
                )

            attach_memt_routes(app, store=store, rpc_caller=fake_rpc)
            client = TestClient(app)

            # 1. GET /v1/memory/manifest
            r = client.get("/v1/memory/manifest", params={"key": "novel1/ch1-3.memt"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["snapshot_sha256"], man["snapshot_sha256"])
            self.assertEqual(client.get("/v1/memory/manifest", params={"key": "novel1/ch1-9.memt"}).status_code, 404)
            self.assertEqual(client.get("/v1/memory/manifest", params={"key": "/etc/passwd"}).status_code, 400)

            # 2. Non-streaming readonly mount via C-1 headers
            hdrs = {
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "novel1/ch1-3.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": man["snapshot_sha256"],
            }
            r = client.post("/v1/chat/completions", headers=hdrs, json={"model": "flash-next", "messages": []})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["x-yuzuri-memory-mode"], "readonly")
            self.assertEqual(r.headers["x-yuzuri-memory-sha256"], man["snapshot_sha256"])
            self.assertEqual(r.headers["x-yuzuri-memory-adapter-sha256"], "none")
            self.assertEqual(r.headers["x-yuzuri-memory-prefix-tokens"], "32")
            body = r.json()
            self.assertEqual(body["usage"]["prompt_tokens"], 123)  # NOT inflated by prefix_tokens=32
            self.assertTrue(body["model"].endswith(f"#mem=ro:{man['snapshot_sha256'][:16]}:none"))
            self.assertEqual(body["yuzuri_memory"]["prefix_tokens"], 32)
            # Confirm the mount before emitting any receipt.
            self.assertEqual([m for m, _ in rpc_log], ["yuzuri_memt_stage_mount", "yuzuri_memt_confirm_mount", "yuzuri_memt_release_mount"])

            # 3. Streaming SSE C-0 rewrite + C-1 headers
            r = client.post("/v1/chat/completions", headers=hdrs, json={"model": "flash-next", "stream": True})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["x-yuzuri-memory-prefix-tokens"], "32")
            self.assertIn(f"#mem=ro:{man['snapshot_sha256'][:16]}:none", r.text)

            # 4. Proofreader disabled + non-empty path -> 400 fail-closed
            bad_hdrs = {"X-Yuzuri-Memory-Mode": "disabled", "X-Yuzuri-Memory-Snapshot-Path": "novel1/ch1-3.memt"}
            self.assertEqual(client.post("/v1/chat/completions", headers=bad_hdrs, json={}).status_code, 400)

            # 5. SHA mismatch -> 409, missing -> 404
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    headers=dict(hdrs, **{"X-Yuzuri-Memory-Snapshot-Sha256": "0" * 64}),
                    json={},
                ).status_code,
                409,
            )
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    headers=dict(hdrs, **{"X-Yuzuri-Memory-Snapshot-Path": "novel1/ch9-9.memt"}),
                    json={},
                ).status_code,
                404,
            )

            # 6. /v1/memory/commit rejects Japanese-adjacent A5 marker at HTTP edge (400)
            r_bad_commit = client.post(
                "/v1/memory/commit",
                json={
                    "project_id": "novel1",
                    "chapter_id": "ch1-4",
                    "out_path": "novel1/ch1-4.memt",
                    "text": "綺麗な本文VOICE_PHASE漏洩",
                },
            )
            self.assertEqual(r_bad_commit.status_code, 400)


class TestRuntimeRoPEAndMount(unittest.TestCase):
    def test_rotate_qsa_pre_rope_for_prefix_exact(self):
        torch.manual_seed(0)
        L, H, M, D, d_ix = 2, 1, 16, 256, 128
        k_pre = torch.randn(L, H, M, D, dtype=torch.float32)
        bk_pre = torch.randn(L, M // 4, d_ix, dtype=torch.float32)

        def fake_rope(ref, pos_1d):
            inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
            ang = pos_1d.float().unsqueeze(-1) * inv.unsqueeze(0)
            emb = torch.cat([ang, ang], dim=-1)  # [T, 64] partial RoPE
            return emb.cos(), emb.sin()

        k_rot, bk_rot = rotate_qsa_pre_rope_for_prefix(k_pre, bk_pre, fake_rope, block_size=4, offset=0)
        # Unrotated tail dims [64:] must be bit-identical
        self.assertTrue(torch.equal(k_rot[..., 64:], k_pre[..., 64:]))
        self.assertTrue(torch.equal(bk_rot[..., 64:], bk_pre[..., 64:]))
        # Norm preserved on rotated prefix dims [:64]
        self.assertLess((k_rot[..., :64].norm(dim=-1) - k_pre[..., :64].norm(dim=-1)).abs().max().item(), 1e-5)
        self.assertLess((bk_rot[..., :64].norm(dim=-1) - bk_pre[..., :64].norm(dim=-1)).abs().max().item(), 1e-5)

        # Direct formula check at block 2 (pos=8)
        c8, s8 = fake_rope(bk_pre, torch.tensor([8]))
        expected_bk2 = apply_rope_to_key(bk_pre[:, 2:3, :], c8.unsqueeze(0), s8.unsqueeze(0))
        self.assertLess((bk_rot[:, 2:3, :] - expected_bk2).abs().max().item(), 1e-6)

        # Exact orthogonal inverse check at non-zero offset (M_prev = 32)
        k_rot2, bk_rot2 = rotate_qsa_pre_rope_for_prefix(k_pre, bk_pre, fake_rope, block_size=4, offset=32)
        k_rec, bk_rec = unrotate_qsa_from_prefix(k_rot2, bk_rot2, fake_rope, block_size=4, offset=32)
        self.assertLess((k_rec - k_pre).abs().max().item(), 1e-5)
        self.assertLess((bk_rec - bk_pre).abs().max().item(), 1e-5)

    def test_live_commit_multi_chunk_parent_chain_and_mount_e2e(self):
        try:
            from fastapi import FastAPI, Request
            from fastapi.responses import JSONResponse
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/starlette testclient not installed")

        import types
        from yuzuri.hooks.memt import attach_memt_routes

        torch.manual_seed(123)
        L_gdn, L_qsa, H_v, H_kv, D, d_ix = 2, 2, 48, 2, 256, 128
        pool_cap = 256

        class FakeShortConvPool:
            def __init__(self):
                self.buf = torch.zeros((8, 10240, 9), dtype=torch.bfloat16)
            def get_cpu_slots(self, idx):
                return self.buf[idx].clone()
            def load_cpu_slots(self, data, idx):
                self.buf[idx] = data.to(self.buf.dtype)

        class FakeNGramPool:
            def __init__(self):
                self.buf = torch.full((8, 2), FLASH_NEXT_EOS_TOKEN_ID, dtype=torch.int64)
            def get_cpu_slots(self, idx):
                return self.buf[idx].clone()
            def load_cpu_slots(self, data, idx):
                self.buf[idx] = data.to(self.buf.dtype)

        class FakeMambaPool:
            def __init__(self):
                self.conv = torch.zeros((L_gdn, 8, 10240, 3), dtype=torch.bfloat16)
                self.temporal = torch.zeros((L_gdn, 8, H_v, 128, 128), dtype=torch.float32)
                self._slot_siblings = [FakeShortConvPool(), FakeNGramPool()]
            def get_cpu_copy(self, idx):
                return ([self.conv[:, idx].clone()], self.temporal[:, idx].clone(), [s.get_cpu_slots(idx) for s in self._slot_siblings])
            def load_cpu_copy(self, payload, idx):
                conv_l, temp, sibs = payload
                self.conv[:, idx] = conv_l[0]
                self.temporal[:, idx] = temp
                for s, d in zip(self._slot_siblings, sibs):
                    s.load_cpu_slots(d, idx)

        class FakeSlotAlloc:
            def __init__(self, cap):
                self.free_list = list(range(cap))
            def alloc(self, n):
                if len(self.free_list) < n:
                    return None
                got = self.free_list[:n]
                self.free_list = self.free_list[n:]
                return torch.tensor(got, dtype=torch.int64)
            def free(self, slots):
                self.free_list = sorted(self.free_list + slots.tolist())

        class FakeQSAKVPool:
            def __init__(self):
                self.dtype = torch.bfloat16
                self.full_attention_layer_ids = [3, 7]
                self.k = {lid: torch.zeros((pool_cap, H_kv, D), dtype=torch.bfloat16) for lid in self.full_attention_layer_ids}
                self.v = {lid: torch.zeros((pool_cap, H_kv, D), dtype=torch.bfloat16) for lid in self.full_attention_layer_ids}
                self.comp = {lid: torch.zeros((pool_cap // 4, 1, d_ix), dtype=torch.bfloat16) for lid in self.full_attention_layer_ids}
            def get_kv_buffer(self, lid):
                return self.k[lid], self.v[lid]
            def get_qsa_compressed_k_buffer(self, lid):
                return self.comp[lid]
            def set_qsa_compressed_k_buffer(self, lid, loc, val):
                self.comp[lid][loc] = val.to(self.dtype)

        # Build cos_sin_cache for partial RoPE (rotary_dim=64)
        inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        pos = torch.arange(0, 512, dtype=torch.float32).unsqueeze(-1) * inv.unsqueeze(0)
        cos_sin_cache = torch.cat([pos.cos(), pos.sin()], dim=-1)  # [512, 64]
        fake_rope = types.SimpleNamespace(cos_sin_cache=cos_sin_cache)

        kv_pool = FakeQSAKVPool()
        kv_alloc = FakeSlotAlloc(pool_cap)
        mamba_alloc = FakeSlotAlloc(8)
        mamba_pool = FakeMambaPool()
        req_to_token = torch.zeros((8, pool_cap), dtype=torch.int64)
        req_pool = types.SimpleNamespace(
            mamba_pool=mamba_pool, mamba_allocator=mamba_alloc, req_to_token=req_to_token
        )
        fake_model = types.SimpleNamespace(
            model=types.SimpleNamespace(
                layers=[types.SimpleNamespace(self_attn=types.SimpleNamespace(rotary_emb=fake_rope))]
            )
        )
        fake_runner = types.SimpleNamespace(
            tp_rank=0,
            tp_size=1,
            device=torch.device("cpu"),
            model=fake_model,
            token_to_kv_pool=kv_pool,
            token_to_kv_pool_allocator=kv_alloc,
            req_to_token_pool=req_pool,
            model_config=types.SimpleNamespace(model_path="/srv/models/flash-next-uncensored-nvfp4-prose"),
        )

        class FakeTok:
            def encode(self, s, add_special_tokens=False):
                # Deterministic char-level ids (4+ tokens per word)
                return [100 + (ord(c) % 500) for c in s]

        with tempfile.TemporaryDirectory() as td:
            store = MemtSnapshotStore(td)
            ctrl = MemtRuntimeController(store=store)
            ctrl.attach_runner(fake_runner)

            async def dispatch_rpc(method, payload):
                try:
                    if method == "yuzuri_memt_stage_mount":
                        res = ctrl.stage_mount(payload["rid"], payload["snapshot_path"], payload["snapshot_sha256"])
                    elif method == "yuzuri_memt_confirm_mount":
                        res = ctrl.confirm_mount(payload["rid"])
                    elif method == "yuzuri_memt_release_mount":
                        ctrl.release_mount(payload["rid"])
                        res = {"released": payload["rid"]}
                    elif method == "yuzuri_memt_commit_begin":
                        res = ctrl.commit_begin(payload)
                    elif method == "yuzuri_memt_commit_stage_chunk":
                        res = ctrl.commit_stage_chunk(payload)
                    elif method == "yuzuri_memt_commit_finish":
                        res = ctrl.commit_finish(payload)
                    elif method == "yuzuri_memt_commit_abort":
                        res = ctrl.commit_abort(payload)
                    return True, json.dumps(res, ensure_ascii=False)
                except MemtError as exc:
                    return False, json.dumps({"status_code": exc.status_code, "code": exc.code, "message": exc.message})

            async def fake_prefill(chunk_ids, rid):
                req = types.SimpleNamespace(
                    rid=rid,
                    req_pool_idx=1,
                    kv=types.SimpleNamespace(prefix_indices=None, mamba_pool_idx=None, mamba_needs_clear=True, mamba_cow_src_index=None),
                )
                lease = ctrl.mount_into_request(req)
                assert lease is not None and getattr(req, "skip_radix_cache_insert", False) is True
                M = lease.prefix_tokens
                T = len(chunk_ids)
                chunk_slots = kv_alloc.alloc(T)
                assert chunk_slots is not None
                if M > 0 and lease.kv_slots is not None:
                    req_to_token[1, :M] = lease.kv_slots
                req_to_token[1, M : M + T] = chunk_slots
                if req.kv.mamba_pool_idx is None:
                    m_t = mamba_alloc.alloc(1)
                    req.kv.mamba_pool_idx = m_t[0]
                    allocated_fresh_mamba = m_t
                else:
                    allocated_fresh_mamba = None
                # Simulate forward populating GDN + QSA buffers
                mamba_pool.temporal[:, int(req.kv.mamba_pool_idx)] += 0.25
                mamba_pool.conv[:, int(req.kv.mamba_pool_idx)] = 0.5
                for lid in kv_pool.full_attention_layer_ids:
                    kv_pool.k[lid][chunk_slots] = torch.randn(T, H_kv, D, dtype=torch.bfloat16) * 0.3
                    kv_pool.v[lid][chunk_slots] = torch.randn(T, H_kv, D, dtype=torch.bfloat16) * 0.3
                    comp_loc = (chunk_slots[::4] // 4).to(torch.int64)
                    kv_pool.comp[lid][comp_loc] = torch.randn(comp_loc.numel(), 1, d_ix, dtype=torch.bfloat16) * 0.3
                # Fire finish capture hook right before release
                ctrl.capture_finished_commit_req(req)
                kv_alloc.free(chunk_slots)
                if allocated_fresh_mamba is not None:
                    mamba_alloc.free(allocated_fresh_mamba)

            app = FastAPI()

            @app.post("/v1/chat/completions")
            async def chat(req: Request):
                body = await req.json()
                rid = body.get("rid")
                if rid:
                    fake_req = types.SimpleNamespace(
                        rid=rid,
                        kv=types.SimpleNamespace(prefix_indices=None, mamba_pool_idx=None, mamba_needs_clear=True, mamba_cow_src_index=None),
                    )
                    lease = ctrl.mount_into_request(fake_req)
                    assert lease is not None and lease.prefix_tokens > 0
                    assert getattr(fake_req, "skip_radix_cache_insert", False) is True
                return JSONResponse({"id": "c1", "model": "flash-next", "usage": {"prompt_tokens": 42, "completion_tokens": 3}})

            attach_memt_routes(
                app,
                store=store,
                rpc_caller=dispatch_rpc,
                prefill_runner=fake_prefill,
                tokenizer_getter=FakeTok,
            )
            client = TestClient(app)

            # 1. Commit ch1-1 across 2 chunks (chunk_size=16, text=32 chars -> 2 chunks)
            r1 = client.post(
                "/v1/memory/commit",
                json={
                    "project_id": "novel1",
                    "chapter_id": "ch1-1",
                    "out_path": "novel1/ch1-1.memt",
                    "text": "灯台守は港湾局の前でゆっくりと古い記録簿を開いた。霧が静かに広がる。",
                    "source_final_sha256": "1" * 64,
                    "chunk_size": 16,
                    "pinned_terms": ["灯台守", {"term": "港湾局", "tier": "event"}],
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertEqual(j1["status"], "ok")
            self.assertEqual(j1["manifest"]["format_version"], FORMAT_VERSION)
            self.assertEqual(j1["manifest"]["qsa_sparse_kv"]["rope_storage"], "pre_rope")
            self.assertEqual(len(kv_alloc.free_list), pool_cap)  # zero KV slot leak
            self.assertEqual(len(mamba_alloc.free_list), 8)  # zero Mamba slot leak

            # 2. Commit ch1-2 chaining parent ch1-1
            r2 = client.post(
                "/v1/memory/commit",
                json={
                    "project_id": "novel1",
                    "chapter_id": "ch1-2",
                    "parent_snapshot_path": "novel1/ch1-1.memt",
                    "parent_snapshot_sha256": j1["snapshot_sha256"],
                    "out_path": "novel1/ch1-2.memt",
                    "text": "翌朝も灯台守の銀の懐中時計は正確に時を刻んだままだった。",
                    "source_final_sha256": "2" * 64,
                    "chunk_size": 16,
                    "pinned_terms": ["灯台守", "銀の懐中時計"],
                },
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            j2 = r2.json()
            self.assertEqual(j2["manifest"]["parent_snapshot_sha256"], j1["snapshot_sha256"])
            self.assertGreater(j2["committed_tokens"], j1["committed_tokens"])
            self.assertEqual(len(kv_alloc.free_list), pool_cap)
            self.assertEqual(len(mamba_alloc.free_list), 8)

            # 3. Mount ch1-2 read-only on /v1/chat/completions
            r3 = client.post(
                "/v1/chat/completions",
                headers={
                    "X-Yuzuri-Memory-Mode": "readonly",
                    "X-Yuzuri-Memory-Snapshot-Path": "novel1/ch1-2.memt",
                    "X-Yuzuri-Memory-Snapshot-Sha256": j2["snapshot_sha256"],
                },
                json={"model": "flash-next", "messages": []},
            )
            self.assertEqual(r3.status_code, 200, r3.text)
            self.assertEqual(r3.headers["x-yuzuri-memory-sha256"], j2["snapshot_sha256"])
            self.assertEqual(int(r3.headers["x-yuzuri-memory-prefix-tokens"]), j2["prefix_tokens"])
            self.assertEqual(r3.json()["usage"]["prompt_tokens"], 42)
            # Zero GPU slot leak after request finishes!
            self.assertEqual(len(kv_alloc.free_list), pool_cap)
            self.assertEqual(len(mamba_alloc.free_list), 8)


if __name__ == "__main__":
    unittest.main()
