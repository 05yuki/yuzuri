"""Pure-stdlib CI unit tests for yuzuri.memt wire, logical-key, A5 marker, pinned_terms, and atomic swap contracts.

Runs without torch, safetensors, or fastapi (GitHub Actions CPU CI compatible).
"""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from yuzuri.memt.format import (
    DEFAULT_ARCH_SIGNATURE,
    FORMAT_VERSION,
    MemtError,
    assert_no_runtime_markers,
    compute_snapshot_sha256,
    normalize_pinned_terms,
    resolve_logical_key,
    sha256_bytes,
)
from yuzuri.memt.store import MemtSnapshotStore
from yuzuri.memt.wire import (
    MemoryMountReceipt,
    decorate_json_response,
    format_c0_model_tag,
    parse_memory_directive,
    rewrite_sse_chunk,
    strip_memory_fields_from_body,
)


def _write_fake_v2_dir(store_root: Path, rel_key: str, *, project_id: str, chapter_id: str, tag: bytes = b"v1") -> dict:
    snap_dir = resolve_logical_key(store_root, rel_key)
    snap_dir.mkdir(parents=True, exist_ok=True)
    gdn_bytes = b"gdn-" + tag
    qsa_bytes = b"qsa-" + tag
    (snap_dir / "gdn_state.safetensors").write_bytes(gdn_bytes)
    (snap_dir / "qsa_sparse_kv.safetensors").write_bytes(qsa_bytes)
    norm_pin, _, pin_sha = normalize_pinned_terms(["灯台守", {"term": "港湾局", "tier": "event"}])
    body = {
        "format_version": FORMAT_VERSION,
        "project_id": project_id,
        "chapter_id": chapter_id,
        "base_model_id": "qwen38-flash-next-uncensored",
        "base_model_config_sha256": "a" * 64,
        "arch_signature": DEFAULT_ARCH_SIGNATURE,
        "weight_quant_mode": "nvfp4-w4a4",
        "rope_mode": "prefix_compact",
        "memt_adapter_id": "none",
        "memt_adapter_sha256": "none",
        "parent_snapshot_sha256": None,
        "source_final_sha256": "b" * 64,
        "marker_stripped": True,
        "committed_tokens": 4096,
        "chunk_size": 4096,
        "gdn": {
            "num_layers": 36,
            "num_heads": 48,
            "head_v_dim": 128,
            "head_k_dim": 128,
            "axis_order": "L_H_dv_dk",
            "quant_format": "int8_per_head_k",
            "scale_dtype": "float32",
            "has_ple_short_conv": True,
            "ple_layer_idx": 1,
            "ple_short_conv_width": 9,
            "has_ple_ngram_context": True,
            "file_sha256": sha256_bytes(gdn_bytes),
        },
        "qsa_sparse_kv": {
            "enabled": True,
            "eviction_policy": "sink16_recent256_salient_pin_v1",
            "rope_storage": "pre_rope",
            "block_size": 4,
            "budget_tokens": 1040,
            "kept_tokens": 1040,
            "pinned_terms": norm_pin,
            "pinned_terms_sha256": pin_sha,
            "file_sha256": sha256_bytes(qsa_bytes),
        },
        "e_dyn": {"enabled": False, "key_scheme": "none", "num_entries": 0, "file_sha256": None},
    }
    sha = compute_snapshot_sha256(body)
    man = dict(body, snapshot_sha256=sha)
    (snap_dir / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")
    return man


class TestMemtV2PureStdlib(unittest.TestCase):
    def test_runtime_marker_regex_and_logical_keys(self):
        assert_no_runtime_markers("雨の夜の港町で銀の懐中時計が静かに時を刻んでいた。")
        for bad in ("本文VOICE_PHASE漏洩", "秘所OHO_SCOPE混入", "<!--\nSTAGE_MARKER\n-->"):
            with self.assertRaises(MemtError) as cm:
                assert_no_runtime_markers(bad)
            self.assertEqual(cm.exception.status_code, 400)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad_key in ("/abs/ch1-1.memt", "p/../q/ch1-1.memt", "p/ch1-05.memt", "UPPER/ch1-1.memt"):
                with self.assertRaises(MemtError) as cm:
                    resolve_logical_key(root, bad_key)
                self.assertEqual(cm.exception.status_code, 400)

    def test_pinned_terms_sort_order_and_blacklist(self):
        norm, rej, sha = normalize_pinned_terms(
            [
                {"term": "あいう", "tier": "event"},
                {"term": "んんん", "tier": "permanent"},
                {"term": "あいう", "tier": "permanent"},  # promotes to permanent
                "VOICE_PHASE",
                "I3",
                "♥",
                "#aabbcc",
            ]
        )
        # Permanent comes before event, sorted ascending by term within each tier
        self.assertEqual(norm, [{"term": "あいう", "tier": "permanent"}, {"term": "んんん", "tier": "permanent"}])
        self.assertEqual(len(rej), 4)
        self.assertEqual(len(sha), 64)

    def test_store_manifest_and_atomic_swap_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemtSnapshotStore(td)
            root = Path(td)
            m1_old = _write_fake_v2_dir(root, "w1/ch1-1.memt", project_id="w1", chapter_id="ch1-1", tag=b"old1")
            m2_old = _write_fake_v2_dir(root, "w1/ch1-2.memt", project_id="w1", chapter_id="ch1-2", tag=b"old2")
            m1_new = _write_fake_v2_dir(root, "w1/.staging_r1/ch1-1.memt", project_id="w1", chapter_id="ch1-1", tag=b"new1")
            m2_new = _write_fake_v2_dir(root, "w1/.staging_r1/ch1-2.memt", project_id="w1", chapter_id="ch1-2", tag=b"new2")

            self.assertEqual(store.get_manifest("w1/ch1-1.memt")["snapshot_sha256"], m1_old["snapshot_sha256"])

            # Mid-swap failure rolls back both chapters
            real_replace = os.replace
            calls = [0]

            def fail_third(src, dst):
                calls[0] += 1
                if calls[0] == 3:
                    raise OSError("disk full")
                return real_replace(src, dst)

            with mock.patch("os.replace", side_effect=fail_third):
                with self.assertRaises(MemtError):
                    store.atomic_swap(
                        project_id="w1",
                        staging_prefix="w1/.staging_r1",
                        chapters=["ch1-1", "ch1-2"],
                        expected_sha256={"ch1-1": m1_new["snapshot_sha256"], "ch1-2": m2_new["snapshot_sha256"]},
                    )
            self.assertEqual(store.get_manifest("w1/ch1-1.memt")["snapshot_sha256"], m1_old["snapshot_sha256"])
            self.assertEqual(store.get_manifest("w1/ch1-2.memt")["snapshot_sha256"], m2_old["snapshot_sha256"])

            res = store.atomic_swap(
                project_id="w1",
                staging_prefix="w1/.staging_r1",
                chapters=["ch1-1", "ch1-2"],
                expected_sha256={"ch1-1": m1_new["snapshot_sha256"], "ch1-2": m2_new["snapshot_sha256"]},
                keep_backup=False,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(store.get_manifest("w1/ch1-1.memt")["snapshot_sha256"], m1_new["snapshot_sha256"])
            self.assertEqual(store.get_manifest("w1/ch1-2.memt")["snapshot_sha256"], m2_new["snapshot_sha256"])

    def test_utf8_sse_every_byte_boundary(self):
        raw = 'data: {"model":"m","content":"猫と🌸"}\r\n\r\ndata: [DONE]\n\n'.encode()
        receipt = MemoryMountReceipt("disabled")
        expected = raw.replace(b'"m"', b'"m#mem=off"')
        for i in range(len(raw) + 1):
            part, carry = rewrite_sse_chunk(raw[:i], receipt)
            tail, carry = rewrite_sse_chunk(raw[i:], receipt, carry)
            self.assertEqual((part + tail, carry), (expected, b""), i)

    def test_readonly_uses_one_internal_rid_and_requires_confirmation(self):
        from yuzuri.hooks import memt

        async def run(mounted):
            calls, output = [], []
            store = mock.Mock()
            store.verify_for_mount.return_value = (None, {
                "snapshot_sha256": "a" * 64, "qsa_sparse_kv": {"kept_tokens": 4}
            })

            async def rpc(method, payload):
                calls.append((method, payload["rid"]))
                return (mounted or method != "yuzuri_memt_confirm_mount"), ""

            async def receive():
                body = {"rid": "client", "memory": {"mode": "readonly",
                        "snapshot_path": "w1/ch1-1.memt", "snapshot_sha256": "a" * 64}}
                return {"type": "http.request", "body": json.dumps(body).encode()}

            async def send(msg):
                output.append(msg)

            async def app(scope, receive, send):
                body = json.loads((await receive())["body"])
                self.assertEqual(body, {"rid": calls[0][1]})
                self.assertNotEqual(body["rid"], "client")
                await send({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", b"text/event-stream")]})
                self.assertFalse(output)
                await send({"type": "http.response.body", "body": b"data: {}\n", "more_body": True})
                await send({"type": "http.response.body", "body": b"\n"})

            async def error(scope, receive, send):
                await send({"type": "http.response.start", "status": 502})

            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
            with mock.patch.object(memt, "_error_response", return_value=error):
                await memt.MemtWireMiddleware(app, store=store, rpc_caller=rpc)(scope, receive, send)
            self.assertEqual(calls, [("yuzuri_memt_" + op + "_mount", calls[0][1])
                                     for op in ("stage", "confirm", "release")])
            if mounted:
                self.assertEqual(dict(output[0]["headers"])[b"x-yuzuri-memory-mode"], b"readonly")
            else:
                self.assertEqual(output, [{"type": "http.response.start", "status": 502}])

        for mounted in (True, False):
            asyncio.run(run(mounted))

    def test_wire_c1_c0_and_proofreader_guard(self):
        sha = "d" * 64
        d = parse_memory_directive(
            {
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": sha,
            }
        )
        self.assertEqual((d.mode, d.snapshot_path, d.snapshot_sha256), ("readonly", "w1/ch1-1.memt", sha))
        with self.assertRaises(MemtError) as cm:
            parse_memory_directive({"X-Yuzuri-Memory-Mode": "disabled", "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt"})
        self.assertEqual(cm.exception.status_code, 400)

        cleaned = strip_memory_fields_from_body({"model": "m", "memory": {"mode": "disabled"}, "extra_body": {"memory": {}, "x": 1}})
        self.assertNotIn("memory", cleaned)
        self.assertEqual(cleaned["extra_body"], {"x": 1})

        rcpt = MemoryMountReceipt("readonly", "w1/ch1-1.memt", sha, "none", 1040)
        self.assertEqual(format_c0_model_tag("fn", rcpt), f"fn#mem=ro:{sha[:16]}:none")
        dec = decorate_json_response({"model": "fn", "usage": {"prompt_tokens": 50}}, rcpt)
        self.assertEqual(dec["usage"]["prompt_tokens"], 50)
        self.assertEqual(dec["yuzuri_memory"]["prefix_tokens"], 1040)

        b1, carry = rewrite_sse_chunk(b'data: {"model":"fn"}\n', rcpt, b"")
        self.assertIn(f'"model":"fn#mem=ro:{sha[:16]}:none"', b1.decode("utf-8"))
        self.assertEqual(carry, b"")

        # Live SGLang SSE usage chunk uninflation (prefix_tokens=1040 subtracted from prompt/total/cached)
        sse_usage = (
            b'data: {"model":"fn","choices":[],"usage":'
            b'{"prompt_tokens":1228,"completion_tokens":30,"total_tokens":1258,'
            b'"prompt_tokens_details":{"cached_tokens":1040}}}\n'
        )
        b2, carry2 = rewrite_sse_chunk(sse_usage, rcpt, b"", adjust_prefix_usage=True)
        self.assertEqual(carry2, b"")
        parsed_u = json.loads(b2.decode("utf-8").split("data: ", 1)[1])
        self.assertEqual(parsed_u["usage"]["prompt_tokens"], 188)
        self.assertEqual(parsed_u["usage"]["total_tokens"], 218)
        self.assertEqual(parsed_u["usage"]["prompt_tokens_details"]["cached_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
