"""YUZURI_MEMT=1: non-invasive memt-v2 (36-GDN int8 + 12-QSA sparse pre-RoPE int8) persistent memory hook.

Inert unless YUZURI_MEMT=1 is set (zero impact on standard launches and README rows).
Mirrors yuzuri/hooks/park.py's seam architecture:
  - model_runner: attaches ModelRunner to MemtRuntimeController
  - req: mounts read-only memt-v2 prefix or active commit-chunk state in init_next_round_input
    and isolates from shared RadixCache
  - request_retirer: captures finished commit-chunk GDN/PLE + QSA pre-RoPE state right
    before release_kv_cache frees GPU pool slots (covers prefill-only and decode finishes)
  - scheduler: dispatches collective_rpc for stage_mount / release_mount / commit_{begin,stage_chunk,finish,abort}
  - http_server: mounts POST /v1/memory/commit, POST /v1/memory/swap, GET /v1/memory/manifest and
    MemtWireMiddleware on /v1/chat/completions enforcing C-1 headers + extra_body.memory + C-0 fallback.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

from yuzuri._finder import after_import
from yuzuri.hooks._seam import SeamError, wrap

REPLACES = [
    "srt/model_executor/model_runner.py",
    "srt/managers/req.py",
    "srt/managers/scheduler_components/request_retirer.py",
    "srt/managers/scheduler.py",
    "srt/entrypoints/http_server.py",
]
ON = os.environ.get("YUZURI_MEMT") == "1"

_MEMT_RPC_METHODS = frozenset(
    {
        "yuzuri_memt_stage_mount",
        "yuzuri_memt_confirm_mount",
        "yuzuri_memt_release_mount",
        "yuzuri_memt_commit_begin",
        "yuzuri_memt_commit_stage_chunk",
        "yuzuri_memt_commit_finish",
        "yuzuri_memt_commit_abort",
    }
)


def _runner(m):
    if not ON:
        return

    def load_model(orig):
        def load_model(self):
            got = orig(self)
            from yuzuri.memt.runtime import get_controller

            get_controller().attach_runner(self)
            return got

        return load_model

    wrap(m.ModelRunner, "load_model", ["self"], load_model)


def _req(m):
    if not ON:
        return
    R = getattr(m, "Req", None)
    if R is None or not hasattr(R, "init_next_round_input"):
        return

    def init_next_round_input(orig):
        def init_next_round_input(self, tree_cache=None, cow_mamba=None, *, defer_cow_slot=False):
            from yuzuri.memt.runtime import get_controller

            ctrl = get_controller()
            rid = getattr(self, "rid", None)
            if (
                rid
                and not getattr(self, "_yuzuri_memt_mounted", False)
                and (rid in ctrl.staged_mounts or rid in ctrl.rid_to_commit_session)
            ):
                ctrl.mount_into_request(self)
            if getattr(self, "_yuzuri_memt_mounted", False):
                return orig(self, tree_cache=None, cow_mamba=False, defer_cow_slot=defer_cow_slot)
            return orig(self, tree_cache=tree_cache, cow_mamba=cow_mamba, defer_cow_slot=defer_cow_slot)

        return init_next_round_input

    wrap(R, "init_next_round_input", ["self", "tree_cache", "cow_mamba", "defer_cow_slot"], init_next_round_input)


def _request_retirer(m):
    if not ON:
        return
    cls = getattr(m, "RequestRetirer", None)
    if cls is None or not hasattr(cls, "release"):
        raise SeamError(
            f"yuzuri: {m.__name__} has no RequestRetirer.release: "
            "memt commit capture cannot attach"
        )

    def release(orig):
        def release(self, req, *, checkpoint):
            if getattr(req, "_yuzuri_memt_commit_session_id", None):
                from yuzuri.memt.runtime import get_controller

                get_controller().capture_finished_commit_req(req)
            return orig(self, req, checkpoint=checkpoint)

        return release

    wrap(cls, "release", ["self", "req", "checkpoint"], release)


def _scheduler(m):
    if not ON:
        return
    S = getattr(m, "Scheduler", None)
    if S is None or not hasattr(S, "handle_rpc_request"):
        raise SeamError(f"yuzuri: {m.__name__} has no Scheduler.handle_rpc_request: memt RPC cannot attach")

    def handle_rpc_request(orig):
        def handle_rpc_request(self, recv_req):
            method = getattr(recv_req, "method", None)
            if method not in _MEMT_RPC_METHODS:
                return orig(self, recv_req)

            from sglang.srt.distributed.communication_op import control_request_all_gather_object
            from sglang.srt.managers.io_struct import RpcReqOutput
            from yuzuri.memt.format import MemtError, manifest_sparse_kv_meta
            from yuzuri.memt.runtime import get_controller

            ctrl = get_controller()
            ctrl.attach_scheduler(self)
            params = recv_req.parameters or {}
            payload = json.loads(params["payload_json"]) if "payload_json" in params else dict(params)
            error = None
            result_json = ""
            try:
                if method == "yuzuri_memt_stage_mount":
                    res = ctrl.stage_mount(
                        rid=payload["rid"],
                        snapshot_path=payload["snapshot_path"],
                        snapshot_sha256=payload["snapshot_sha256"],
                    )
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
                else:
                    raise MemtError(400, "unknown_rpc", f"Unknown memt RPC: {method}")
                result_json = json.dumps(res, ensure_ascii=False) if res is not None else ""
            except MemtError as exc:
                error = json.dumps({"status_code": exc.status_code, "code": exc.code, "message": exc.message})
            except Exception as exc:
                error = json.dumps({"status_code": 500, "code": "internal_error", "message": str(exc)})

            errors = control_request_all_gather_object(error)
            errors = [e for e in dict.fromkeys(errors) if e is not None]
            if errors:
                return RpcReqOutput(success=False, message=errors[0])
            return RpcReqOutput(success=True, message=result_json)

        return handle_rpc_request

    wrap(S, "handle_rpc_request", ["self", "recv_req"], handle_rpc_request)


def _error_response(status_code: int, code: str, message: str):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {"error": {"message": message, "type": code, "code": status_code}},
        status_code=status_code,
    )


def _parse_rpc_error(message: str) -> Tuple[int, str, str]:
    try:
        obj = json.loads(message)
        if isinstance(obj, dict) and "status_code" in obj:
            return int(obj["status_code"]), str(obj.get("code", "memt_error")), str(obj.get("message", message))
    except Exception:
        pass
    return 500, "memt_rpc_error", message


class MemtWireMiddleware:
    """ASGI middleware enforcing C-1 headers + extra_body.memory + C-0 chunk.model on /v1/chat/completions."""

    def __init__(self, inner, *, store=None, rpc_caller=None, adapter_sha_fn=None, adjust_prefix_usage: bool = False):
        self.inner = inner
        self._store = store
        self._rpc_caller = rpc_caller
        self._adapter_sha_fn = adapter_sha_fn or (lambda: "none")
        self._adjust_prefix_usage = bool(adjust_prefix_usage)

    def _get_store(self):
        if self._store is None:
            from yuzuri.memt.store import MemtSnapshotStore

            self._store = MemtSnapshotStore()
        return self._store

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/v1/chat/completions"
        ):
            return await self.inner(scope, receive, send)

        from yuzuri.memt.format import MemtError, manifest_sparse_kv_meta
        from yuzuri.memt.wire import (
            MemoryMountReceipt,
            decorate_json_response,
            parse_memory_directive,
            rewrite_sse_chunk,
            strip_memory_fields_from_body,
            uninflate_usage_prefix,
        )

        body_chunks: List[bytes] = []
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                body_chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            elif msg["type"] == "http.disconnect":
                return
        raw_body = b"".join(body_chunks)

        headers_dict: Dict[str, str] = {}
        for k, v in scope.get("headers", ()):
            headers_dict[k.decode("latin-1").lower()] = v.decode("latin-1")

        parsed_body: Optional[Dict[str, Any]] = None
        if raw_body:
            try:
                obj = json.loads(raw_body.decode("utf-8"))
                if isinstance(obj, dict):
                    parsed_body = obj
            except Exception:
                parsed_body = None

        try:
            directive = parse_memory_directive(headers_dict, parsed_body)
        except MemtError as exc:
            resp = _error_response(exc.status_code, exc.code, exc.message)
            return await resp(scope, receive, send)

        staged_rid: Optional[str] = None
        if directive.mode == "disabled":
            receipt = MemoryMountReceipt(mode="disabled")
        else:
            assert directive.snapshot_path is not None and directive.snapshot_sha256 is not None
            try:
                _, manifest = self._get_store().verify_for_mount(
                    directive.snapshot_path,
                    expected_sha256=directive.snapshot_sha256,
                    expected_adapter_sha256=self._adapter_sha_fn(),
                )
            except MemtError as exc:
                resp = _error_response(exc.status_code, exc.code, exc.message)
                return await resp(scope, receive, send)

            receipt = MemoryMountReceipt(
                mode="readonly",
                snapshot_path=directive.snapshot_path,
                snapshot_sha256=manifest["snapshot_sha256"],
                adapter_sha256=manifest.get("memt_adapter_sha256", "none"),
                prefix_tokens=int(manifest_sparse_kv_meta(manifest)["kept_tokens"]),
            )
            if self._rpc_caller is None:
                resp = _error_response(503, "mount_unavailable", "No scheduler attached for readonly memory.")
                return await resp(scope, receive, send)
            if parsed_body is None:
                resp = _error_response(400, "invalid_json", "Readonly requests require a JSON object.")
                return await resp(scope, receive, send)
            staged_rid = f"memt-{uuid.uuid4().hex}"
            ok, rpc_msg = await self._rpc_caller(
                "yuzuri_memt_stage_mount",
                {
                    "rid": staged_rid,
                    "snapshot_path": directive.snapshot_path,
                    "snapshot_sha256": directive.snapshot_sha256,
                },
            )
            if not ok:
                st, cd, msg_txt = _parse_rpc_error(rpc_msg)
                resp = _error_response(st, cd, msg_txt)
                return await resp(scope, receive, send)

        forward_body = raw_body
        if parsed_body is not None:
            cleaned = strip_memory_fields_from_body(parsed_body)
            if staged_rid is not None:
                cleaned["rid"] = staged_rid
            forward_body = json.dumps(cleaned, ensure_ascii=False).encode("utf-8")

        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": forward_body, "more_body": False}
            return await receive()

        resp_headers_kv = receipt.to_response_headers()
        resp_is_sse = False
        resp_is_json = False
        resp_status = 200
        start_message: Optional[Dict[str, Any]] = None
        json_buf: List[bytes] = []
        sse_carry = b""
        rejected = False
        confirmed = False

        async def wrapped_send(message):
            nonlocal resp_is_sse, resp_is_json, resp_status, start_message, sse_carry
            nonlocal rejected, confirmed
            if rejected:
                return
            if message["type"] == "http.response.start":
                if message.get("status", 200) != 200:
                    return await send(message)
                resp_status = int(message.get("status", 200))
                hdrs = list(message.get("headers", ()))
                ct = ""
                for k, v in hdrs:
                    if k.lower() == b"content-type":
                        ct = v.decode("latin-1").lower()
                resp_is_sse = "text/event-stream" in ct
                resp_is_json = "application/json" in ct and resp_status == 200

                if resp_is_json or resp_is_sse:
                    hdrs = [(k, v) for k, v in hdrs if k.lower() != b"content-length"]
                for hk, hv in resp_headers_kv.items():
                    hdrs.append((hk.lower().encode("latin-1"), hv.encode("latin-1")))
                new_start = dict(message, headers=hdrs)
                if resp_is_json or staged_rid is not None:
                    # ASGI starts SSE before its generator has submitted the request.
                    # Wait for the first body before checking the scheduler lease.
                    start_message = new_start
                    return
                await send(new_start)
                return

            if message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                more = bool(message.get("more_body", False))
                if staged_rid is not None and start_message is not None and not confirmed:
                    if not chunk and more:
                        return
                    ok, _ = await self._rpc_caller("yuzuri_memt_confirm_mount", {"rid": staged_rid})
                    if not ok:
                        rejected = True
                        resp = _error_response(502, "mount_not_applied", "Could not confirm the memory mount.")
                        return await resp(scope, receive, send)
                    confirmed = True
                    if not resp_is_json:
                        await send(start_message)
                        start_message = None
                if resp_is_json:
                    json_buf.append(chunk)
                    if not more:
                        full = b"".join(json_buf)
                        try:
                            obj = json.loads(full.decode("utf-8"))
                            if isinstance(obj, dict):
                                if self._adjust_prefix_usage and staged_rid is not None:
                                    uninflate_usage_prefix(obj, receipt)
                                full = json.dumps(
                                    decorate_json_response(obj, receipt), ensure_ascii=False
                                ).encode("utf-8")
                        except Exception:
                            pass
                        assert start_message is not None
                        hdrs = list(start_message["headers"]) + [
                            (b"content-length", str(len(full)).encode("latin-1"))
                        ]
                        await send(dict(start_message, headers=hdrs))
                        await send({"type": "http.response.body", "body": full, "more_body": False})
                    return

                if resp_is_sse:
                    adj_sse = bool(self._adjust_prefix_usage and staged_rid is not None)
                    out_bytes, sse_carry = rewrite_sse_chunk(
                        chunk, receipt, carry=sse_carry, adjust_prefix_usage=adj_sse
                    )
                    if not more and sse_carry:
                        tail, sse_carry = rewrite_sse_chunk(
                            b"\n", receipt, carry=sse_carry, adjust_prefix_usage=adj_sse
                        )
                        out_bytes += tail.rstrip(b"\n")
                    await send({"type": "http.response.body", "body": out_bytes, "more_body": more})
                    return

            await send(message)

        try:
            await self.inner(scope, replay_receive, wrapped_send)
        finally:
            if staged_rid is not None and self._rpc_caller is not None:
                try:
                    await self._rpc_caller("yuzuri_memt_release_mount", {"rid": staged_rid})
                except Exception:
                    pass


def attach_memt_routes(
    app,
    *,
    store=None,
    rpc_caller=None,
    prefill_runner=None,
    tokenizer_getter=None,
    adapter_sha_fn=None,
    adjust_prefix_usage: bool = False,
) -> None:
    """Attach /v1/memory/{commit,swap,manifest} routes and MemtWireMiddleware to a FastAPI app."""
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from yuzuri.memt.format import (
        FLASH_NEXT_QSA_BLOCK_SIZE,
        MemtError,
        assert_no_runtime_markers,
        assert_valid_chapter_id,
        assert_valid_project_id,
        normalize_pinned_terms,
    )
    from yuzuri.memt.runtime import find_pinned_block_hits
    from yuzuri.memt.store import MemtSnapshotStore

    memt_store = store or MemtSnapshotStore()
    app.add_middleware(
        MemtWireMiddleware,
        store=memt_store,
        rpc_caller=rpc_caller,
        adapter_sha_fn=adapter_sha_fn,
        adjust_prefix_usage=adjust_prefix_usage,
    )

    @app.get("/v1/memory/manifest")
    async def yuzuri_memory_manifest(request: Request):
        try:
            key = request.query_params.get("key", "")
            manifest = memt_store.get_manifest(key)
            return JSONResponse(manifest, status_code=200)
        except MemtError as exc:
            return _error_response(exc.status_code, exc.code, exc.message)

    @app.post("/v1/memory/swap")
    async def yuzuri_memory_swap(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise MemtError(400, "invalid_json", "Request body must be a JSON object.")
            res = memt_store.atomic_swap(
                project_id=body.get("project_id", ""),
                staging_prefix=body.get("staging_prefix", ""),
                chapters=body.get("chapters"),
                expected_sha256=body.get("expected_sha256"),
                keep_backup=bool(body.get("keep_backup", False)),
            )
            return JSONResponse(res, status_code=200)
        except MemtError as exc:
            return _error_response(exc.status_code, exc.code, exc.message)

    @app.post("/v1/memory/commit")
    async def yuzuri_memory_commit(request: Request):
        session_id: Optional[str] = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise MemtError(400, "invalid_json", "Request body must be a JSON object.")

            project_id = body.get("project_id", "")
            chapter_id = body.get("chapter_id", "")
            out_key = body.get("out_path", "")
            text = body.get("text")
            chunk_size = int(body.get("chunk_size", 4096))
            if chunk_size < FLASH_NEXT_QSA_BLOCK_SIZE or chunk_size % FLASH_NEXT_QSA_BLOCK_SIZE != 0:
                raise MemtError(
                    400,
                    "invalid_chunk_size",
                    f"chunk_size must be a positive multiple of {FLASH_NEXT_QSA_BLOCK_SIZE}, got {chunk_size}.",
                )

            assert_valid_project_id(project_id)
            assert_valid_chapter_id(chapter_id)
            memt_store.resolve(out_key)
            if not isinstance(text, str) or not text:
                raise MemtError(400, "empty_commit_text", "commit text must be a non-empty string.")
            assert_no_runtime_markers(text)
            norm_pinned, _, _ = normalize_pinned_terms(body.get("pinned_terms"))

            if body.get("parent_snapshot_path") is not None:
                memt_store.verify_for_mount(
                    body["parent_snapshot_path"],
                    expected_sha256=body.get("parent_snapshot_sha256") or "",
                )
            if rpc_caller is None or prefill_runner is None or tokenizer_getter is None:
                raise MemtError(501, "commit_backend_unavailable", "Live SGLang commit runner is not attached.")

            tok = tokenizer_getter()
            all_ids = tok.encode(text, add_special_tokens=False)
            if not all_ids:
                raise MemtError(400, "empty_commit_tokens", "Commit text tokenized to 0 tokens.")

            session_id = f"commit-{uuid.uuid4().hex}"
            begin_payload = dict(body, session_id=session_id, chunk_size=chunk_size)
            begin_payload.pop("text", None)  # avoid duplicating raw prose across RPC ranks
            ok, msg = await rpc_caller("yuzuri_memt_commit_begin", begin_payload)
            if not ok:
                st, cd, txt = _parse_rpc_error(msg)
                return _error_response(st, cd, txt)
            begin_info = json.loads(msg)
            cursor = int(begin_info["global_cursor"])

            bs = int(begin_info.get("block_size", FLASH_NEXT_QSA_BLOCK_SIZE))
            for c_idx, start in enumerate(range(0, len(all_ids), chunk_size)):
                chunk_ids = all_ids[start : start + chunk_size]
                commit_rid = f"memt-{session_id}-c{c_idx}"
                pin_hits = find_pinned_block_hits(
                    chunk_ids,
                    tok,
                    norm_pinned,
                    global_token_offset=cursor,
                    block_size=bs,
                )
                ok_s, msg_s = await rpc_caller(
                    "yuzuri_memt_commit_stage_chunk",
                    {
                        "session_id": session_id,
                        "rid": commit_rid,
                        "chunk_idx": c_idx,
                        "chunk_len": len(chunk_ids),
                        "pin_hits": {str(k): [v[0], v[1]] for k, v in pin_hits.items()},
                    },
                )
                if not ok_s:
                    st, cd, txt = _parse_rpc_error(msg_s)
                    return _error_response(st, cd, txt)

                await prefill_runner(chunk_ids, commit_rid)
                cursor += ((len(chunk_ids) + bs - 1) // bs) * bs

            ok_f, msg_f = await rpc_caller("yuzuri_memt_commit_finish", {"session_id": session_id})
            session_id = None  # cleanly consumed by finish
            if not ok_f:
                st, cd, txt = _parse_rpc_error(msg_f)
                return _error_response(st, cd, txt)
            return JSONResponse(json.loads(msg_f), status_code=200)
        except MemtError as exc:
            return _error_response(exc.status_code, exc.code, exc.message)
        finally:
            if session_id is not None and rpc_caller is not None:
                try:
                    await rpc_caller("yuzuri_memt_commit_abort", {"session_id": session_id})
                except Exception:
                    pass


def _http(m):
    if not ON:
        return
    app = getattr(m, "app", None)
    if app is None or not hasattr(m, "_global_state"):
        raise SeamError(f"yuzuri: {m.__name__} has no app or _global_state: memt has no route")
    from sglang.srt.managers.io_struct import GenerateReqInput, RpcReqInput

    async def _rpc(method: str, payload: Dict[str, Any]) -> Tuple[bool, str]:
        tm = m._global_state.tokenizer_manager
        req_obj = RpcReqInput(
            method=method,
            parameters={"payload_json": json.dumps(payload, ensure_ascii=False)},
        )
        if hasattr(tm, "rpc_communicator"):
            if hasattr(tm, "auto_create_handle_loop"):
                tm.auto_create_handle_loop()
            results = await tm.rpc_communicator(req_obj)
            if not results:
                return False, "No scheduler acknowledged the MemT RPC."
            errors = [r.message for r in results if not r.success]
            if errors:
                return False, str(errors[0] or "")
            msg = next((r.message for r in results if r.message), "")
            return True, str(msg)
        out = await tm.collective_rpc(req_obj)
        return bool(out.success), str(out.message or "")

    async def _prefill(chunk_ids: List[int], rid: str) -> None:
        tm = m._global_state.tokenizer_manager
        req_in = GenerateReqInput(
            input_ids=chunk_ids,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            rid=rid,
        )
        async for _ in tm.generate_request(req_in, None):
            pass

    def _get_tokenizer():
        return m._global_state.tokenizer_manager.tokenizer

    attach_memt_routes(
        app,
        rpc_caller=_rpc,
        prefill_runner=_prefill,
        tokenizer_getter=_get_tokenizer,
        adjust_prefix_usage=True,
    )


after_import("sglang.srt.model_executor.model_runner", _runner)
after_import("sglang.srt.managers.req", _req)
after_import("sglang.srt.managers.scheduler_components.request_retirer", _request_retirer)
after_import("sglang.srt.managers.scheduler", _scheduler)
after_import("sglang.srt.entrypoints.http_server", _http)
