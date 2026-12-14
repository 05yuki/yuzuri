import importlib.util
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "front.py")
_s = importlib.util.spec_from_file_location("front_memt_mod", _p)
front = importlib.util.module_from_spec(_s)
_s.loader.exec_module(front)
front._say = lambda msg: None


class FakeMultiModelBackend:
    """Fake YUZURI_PARK=1 backend supporting optional MemT routes and LoRA cards."""

    def __init__(self, base_model, *, parked, memt_enabled=False, loras=()):
        self.base_model = base_model
        self.parked = parked
        self.memt_enabled = memt_enabled
        self.loras = list(loras)
        self.seen_requests = []
        self.events = []
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, status=200, extra_headers=None):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/v1/models":
                    cards = [
                        {
                            "id": me.base_model,
                            "root": me.base_model,
                            "parent": None,
                            "max_model_len": 262144 if me.memt_enabled else 1048576,
                        }
                    ]
                    for lname in me.loras:
                        cards.append(
                            {
                                "id": lname,
                                "root": f"/loras/{lname}",
                                "parent": me.base_model,
                                "max_model_len": None,
                            }
                        )
                    return self._json({"object": "list", "data": cards})
                if path == "/yuzuri/state":
                    return self._json({"parked": me.parked})
                if path == "/v1/memory/manifest" and me.memt_enabled:
                    # Works even while parked (disk-only)!
                    if "__yuzuri_probe__" in self.path:
                        return self._json(
                            {"error": {"message": "bad key", "type": "invalid_logical_key", "code": 400}},
                            status=400,
                        )
                    me.seen_requests.append(("GET", self.path, None, dict(self.headers)))
                    return self._json({"snapshot_sha256": "a" * 64, "parked_at_read": me.parked})
                return self._json({"error": {"message": "not found"}}, status=404)

            def do_POST(self):
                path = self.path.split("?")[0]
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/yuzuri/park":
                    me.parked = True
                    me.events.append("park")
                    return self._json({"success": True, "message": ""})
                if path == "/yuzuri/resume":
                    me.parked = False
                    me.events.append("resume")
                    return self._json({"success": True, "message": ""})
                if path == "/v1/memory/swap" and me.memt_enabled:
                    # Works even while parked (disk-only)!
                    me.seen_requests.append(("POST", path, body, dict(self.headers)))
                    return self._json({"status": "ok", "parked_at_swap": me.parked})
                if me.parked:
                    return self._json({"error": {"message": "server is parked"}}, status=503)
                me.seen_requests.append(("POST", path, body, {k.lower(): v for k, v in self.headers.items()}))
                if path == "/v1/memory/commit" and me.memt_enabled:
                    return self._json({"status": "ok", "snapshot_sha256": "b" * 64, "prefix_tokens": 256})
                if path == "/v1/chat/completions":
                    extra_hdrs = {}
                    if me.memt_enabled:
                        mode = self.headers.get("X-Yuzuri-Memory-Mode", "disabled")
                        extra_hdrs["X-Yuzuri-Memory-Mode"] = mode
                        extra_hdrs["X-Yuzuri-Memory-Prefix-Tokens"] = "256" if mode == "readonly" else "0"
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        for k, v in extra_hdrs.items():
                            self.send_header(k, v)
                        self.end_headers()
                        chunk = json.dumps({"model": body.get("model"), "choices": [{"delta": {"content": "ok"}}]})
                        self.wfile.write(f"data: {chunk}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                        return
                    return self._json(
                        {"model": body.get("model"), "served_by": me.base_model},
                        status=200,
                        extra_headers=extra_hdrs,
                    )
                return self._json({"error": {"message": "not found"}}, status=404)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _http(url, method="GET", body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


class TestFrontMultiModelMemtAndLoRA(unittest.TestCase):
    def _start(self, *fakes):
        for x in fakes:
            self.addCleanup(x.close)
        f = front.Front([front.Backend(x.url) for x in fakes], pause=0.01)
        f.discover()
        srv = front.serve(f, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f, f"http://127.0.0.1:{srv.server_address[1]}"

    def test_multimodel_memt_routing_lora_and_non_memt_guards(self):
        orch = FakeMultiModelBackend("deepseek-v41-flash-1017", parked=False, memt_enabled=False)
        writer = FakeMultiModelBackend(
            "flash-next-uncensored-nvfp4-prose", parked=True, memt_enabled=True, loras=("c380",)
        )
        f, base = self._start(orch, writer)

        # 1. /v1/models lists both bases + LoRA child; /yuzuri/front reports memt flags
        st, _, raw = _http(base + "/v1/models")
        self.assertEqual(st, 200)
        ids = [m["id"] for m in json.loads(raw)["data"]]
        self.assertEqual(ids, ["deepseek-v41-flash-1017", "flash-next-uncensored-nvfp4-prose", "c380"])
        st, _, raw = _http(base + "/yuzuri/front")
        st_obj = json.loads(raw)
        self.assertEqual([b["memt"] for b in st_obj["backends"]], [False, True])

        # 2. Disk-only manifest & swap work while writer is PARKED with ZERO GPU switches
        st, _, raw = _http(base + "/v1/memory/manifest?key=w1/ch1-1.memt")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["parked_at_read"])
        st, _, raw = _http(base + "/v1/memory/swap", "POST", {"project_id": "w1", "chapters": ["ch1-1"]})
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["parked_at_swap"])
        self.assertEqual(f.state()["switches"], 0)
        self.assertTrue(writer.parked)

        # 3. Non-MemT backend (deepseek-v41) rejects readonly & disabled+path with HTTP 400
        sha = "a" * 64
        st, _, raw = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "deepseek-v41-flash-1017", "messages": [{"role": "user", "content": "hi"}]},
            headers={
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": sha,
            },
        )
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "memt_unsupported_on_model")

        st, _, raw = _http(
            base + "/v1/chat/completions",
            "POST",
            {
                "model": "deepseek-v41-flash-1017",
                "messages": [{"role": "user", "content": "hi"}],
                "memory": {"mode": "readonly", "snapshot_path": "w1/ch1-1.memt", "snapshot_sha256": sha},
            },
        )
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "memt_unsupported_on_model")

        st, _, raw = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "deepseek-v41-flash-1017", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Yuzuri-Memory-Mode": "disabled", "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt"},
        )
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "memory_disabled_with_snapshot")

        # 4. Valid disabled / omitted request to non-MemT backend gets uniform C-1 disabled headers (JSON + SSE)
        st, hdrs, raw = _http(
            base + "/v1/chat/completions",
            "POST",
            {
                "model": "deepseek-v41-flash-1017",
                "messages": [{"role": "user", "content": "audit"}],
                "extra_body": {"memory": {"mode": "disabled"}},
            },
            headers={"X-Yuzuri-Memory-Mode": "disabled"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("x-yuzuri-memory-mode"), "disabled")
        self.assertEqual(hdrs.get("x-yuzuri-memory-prefix-tokens"), "0")
        # Upstream non-MemT backend saw memory stripped from headers & body
        _, _, last_body, last_hdrs = orch.seen_requests[-1]
        self.assertNotIn("x-yuzuri-memory-mode", last_hdrs)
        self.assertNotIn("memory", last_body.get("extra_body", {}))

        st, hdrs_sse, raw_sse = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "deepseek-v41-flash-1017", "stream": True, "messages": [{"role": "user", "content": "audit"}]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs_sse.get("x-yuzuri-memory-mode"), "disabled")
        self.assertEqual(hdrs_sse.get("x-yuzuri-memory-prefix-tokens"), "0")
        self.assertIn(b"data: [DONE]", raw_sse)
        self.assertEqual(f.state()["switches"], 0)

        # 5. /v1/memory/commit triggers GPU switch (parks orch, resumes writer)
        st, _, raw = _http(base + "/v1/memory/commit", "POST", {"project_id": "w1", "chapter_id": "ch1-1", "text": "x"})
        self.assertEqual(st, 200)
        self.assertEqual(f.state()["switches"], 1)
        self.assertFalse(writer.parked)
        self.assertTrue(orch.parked)

        # 6. LoRA <parent>:<adapter>, bare <adapter>, and late-loaded LoRA route with ZERO extra switches
        for req_model in ("flash-next-uncensored-nvfp4-prose:c380", "c380"):
            st, hdrs_w, raw_w = _http(
                base + "/v1/chat/completions",
                "POST",
                {"model": req_model, "messages": [{"role": "user", "content": "write"}]},
                headers={
                    "X-Yuzuri-Memory-Mode": "readonly",
                    "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt",
                    "X-Yuzuri-Memory-Snapshot-Sha256": sha,
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw_w)["model"], "flash-next-uncensored-nvfp4-prose:c380")
            self.assertEqual(hdrs_w.get("x-yuzuri-memory-mode"), "readonly")
            self.assertEqual(hdrs_w.get("x-yuzuri-memory-prefix-tokens"), "256")
        self.assertEqual(f.state()["switches"], 1)

        # Late-loaded LoRA adapter auto-discovered on demand
        writer.loras.append("c590")
        st, _, raw_w = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "flash-next-uncensored-nvfp4-prose:c590", "messages": [{"role": "user", "content": "write"}]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw_w)["model"], "flash-next-uncensored-nvfp4-prose:c590")
        self.assertEqual(f.state()["switches"], 1)

        # 7. Rejected readonly to parked non-MemT backend does NOT cause a wasted GPU switch!
        st, _, _ = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "deepseek-v41-flash-1017", "messages": [{"role": "user", "content": "nope"}]},
            headers={
                "X-Yuzuri-Memory-Mode": "readonly",
                "X-Yuzuri-Memory-Snapshot-Path": "w1/ch1-1.memt",
                "X-Yuzuri-Memory-Snapshot-Sha256": sha,
            },
        )
        self.assertEqual(st, 400)
        self.assertEqual(f.state()["switches"], 1)
        self.assertFalse(writer.parked)

    def test_no_memt_backend_returns_501(self):
        a = FakeMultiModelBackend("m1", parked=False, memt_enabled=False)
        _, base = self._start(a)
        st, _, raw = _http(base + "/v1/memory/manifest?key=w1/ch1-1.memt")
        self.assertEqual(st, 501)
        self.assertEqual(json.loads(raw)["error"]["type"], "memt_backend_unavailable")
        st, _, raw = _http(base + "/v1/memory/commit", "POST", {"project_id": "w1", "chapter_id": "ch1-1", "text": "x"})
        self.assertEqual(st, 501)

    def test_dual_memt_dsv41_1214_and_flash_next_with_lora_commit_rewrite(self):
        dsv41 = FakeMultiModelBackend("deepseek-v41-flash-1214", parked=False, memt_enabled=True, loras=("dsv41-c90",))
        fn = FakeMultiModelBackend("flash-next-uncensored-nvfp4-prose", parked=True, memt_enabled=True, loras=("c380",))
        f, base = self._start(dsv41, fn)

        # Ambiguous commit without model fails closed (400)
        st, _, raw = _http(base + "/v1/memory/commit", "POST", {"project_id": "w1", "chapter_id": "ch1-1", "text": "x"})
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "ambiguous_memt_backend")

        # Commit targeting dsv41 LoRA adapter rewrites model -> '<parent>:<adapter>' without switching away from dsv41
        st, _, _ = _http(
            base + "/v1/memory/commit",
            "POST",
            {"model": "dsv41-c90", "project_id": "w1", "chapter_id": "ch1-1", "text": "hello"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(dsv41.seen_requests[-1][2]["model"], "deepseek-v41-flash-1214:dsv41-c90")
        self.assertEqual(f.state()["switches"], 0)

        # Chat targeting Flash-Next LoRA parks dsv41 and resumes Flash-Next
        st, _, raw_fn = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "c380", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw_fn)["model"], "flash-next-uncensored-nvfp4-prose:c380")
        self.assertTrue(dsv41.parked)
        self.assertFalse(fn.parked)
        self.assertEqual(f.state()["switches"], 1)

        # Chat back to dsv41-c90 parks Flash-Next and resumes dsv41
        st, _, raw_ds = _http(
            base + "/v1/chat/completions",
            "POST",
            {"model": "dsv41-c90", "messages": [{"role": "user", "content": "hi again"}]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw_ds)["model"], "deepseek-v41-flash-1214:dsv41-c90")
        self.assertFalse(dsv41.parked)
        self.assertTrue(fn.parked)
        self.assertEqual(f.state()["switches"], 2)

    def test_park_lora_pool_hook_wraps_init_buffers(self):
        import contextlib
        import types
        from unittest import mock
        from yuzuri.hooks import _seam, park

        entered = []

        @contextlib.contextmanager
        def fake_buffers():
            entered.append("enter")
            try:
                yield
            finally:
                entered.append("exit")

        class FakePool:
            def init_buffers(self, base_model):
                entered.append(("init", base_model))
                return "ok"

        fake_mod = types.SimpleNamespace(LoRAMemoryPool=FakePool)
        fake_park = types.SimpleNamespace(buffers=fake_buffers)
        moe_mod = types.ModuleType("sglang.srt.layers.moe")
        moe_mod.kt_park = fake_park

        mark = _seam.begin("test_park_lora_pool")
        try:
            with mock.patch.object(park, "ON", True), mock.patch.dict(
                "sys.modules",
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
                    "sglang.srt.layers.moe": moe_mod,
                    "sglang.srt.layers.moe.kt_park": fake_park,
                },
            ):
                park._lora_pool(fake_mod)
                self.assertEqual(FakePool().init_buffers("m"), "ok")
        finally:
            _seam.undo(mark)
            _seam.end(mark)
        self.assertEqual(entered, ["enter", ("init", "m"), "exit"])


if __name__ == "__main__":
    unittest.main()
