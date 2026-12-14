"""KT_MULTI_GRAPH_OFFLOAD=1: isolate bs>=2 decode CUDA graphs in their own TMS-pauseable pool.

When --max-running-requests > 1, capturing bs=2..N decode graphs permanently holds ~250 MiB per
batch size on each GPU, starving hot expert slots during single-request traffic. This hook routes
decode captures with shape_key.size > 1 into a separate graph pool tagged with TAG_MULTI_GRAPH
(enable_cpu_backup=True), pauses that tag immediately after capture, resumes it on demand when
replay sees size > 1 (borrowing hot slots if needed), and re-pauses after sustained bs==1 decode.
"""
from __future__ import annotations

from contextlib import contextmanager
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/model_executor/runner_backend/full_cuda_graph_backend.py"]
TAG_MULTI_GRAPH = "kt_multi_cuda_graph"


def _enabled() -> bool:
    return os.environ.get("KT_MULTI_GRAPH_OFFLOAD", "1") == "1"


def _idle_steps() -> int:
    try:
        return max(1, int(os.environ.get("KT_MULTI_GRAPH_IDLE_STEPS", "128") or "128"))
    except ValueError:
        return 128


def _tms_supports_cuda_graph(tms) -> bool:
    if tms is None or not getattr(tms, "enabled", False):
        return False
    impl = getattr(tms, "_impl", None)
    if impl is not None and getattr(impl, "_hook_mode", None) != "preload":
        return False
    return True


def _get_tms():
    try:
        from sglang.srt.layers.moe import kt_lend

        tms = kt_lend._tms()
        if _tms_supports_cuda_graph(tms):
            return tms
    except Exception:
        pass
    try:
        import torch_memory_saver as _tms_mod

        inst = getattr(_tms_mod, "torch_memory_saver", None)
        if _tms_supports_cuda_graph(inst):
            return inst
    except Exception:
        pass
    return None


def _ensure_vram_for_resume(need_bytes: int) -> None:
    """Borrow standing hot-lend slots if free VRAM is short of need_bytes + 64 MiB.

    All TP ranks must participate unconditionally in _over_ranks even if one rank measured
    need_bytes == 0 or lent == 0, to prevent rank-asymmetric all_reduce deadlocks.
    """
    try:
        import torch
        from sglang.srt.layers.moe import kt_kv_hot_lend as h
    except Exception:
        return
    if not getattr(h, "LAYERS", None):
        return
    lent = int(h.STATE.get("lent_slots", 0) or 0)
    margin = 64 << 20
    n = 0
    if need_bytes > 0 and lent > 0:
        try:
            free = int(torch.cuda.mem_get_info(torch.cuda.current_device())[0])
            lack = (need_bytes + margin) - free
            if lack > 0:
                n = min(lent, h.slots_for(lack))
        except Exception:
            n = 0
    if h._world() > 1:
        n = h._over_ranks([n], torch.distributed.ReduceOp.MAX)[0]
    n = min(lent, int(n))
    if n <= 0:
        return
    if n >= lent:
        try:
            from sglang.srt.layers.moe import kt_kv_prefill_lend as kpl

            if kpl.STATE.get("lent") is not None and kpl.STATE.get("owner") == "hot":
                kpl.hot_release("multi-batch cuda graph resume")
                return
        except Exception:
            pass
        h.release("multi-batch cuda graph resume")
    else:
        h.shrink(0, "multi-batch cuda graph resume", slots=n)


class _MultiGraphTmsAdapter:
    """Minimal adapter matching FullCudaGraphBackend's _memory_saver_adapter.cuda_graph contract."""

    enabled = True

    def __init__(self, tms, tag: str = TAG_MULTI_GRAPH):
        self._tms = tms
        self._tag = tag

    def cuda_graph(self, cuda_graph, pool, stream, tag=None, enable_cpu_backup=True):
        return self._tms.cuda_graph(
            cuda_graph=cuda_graph,
            pool=pool,
            stream=stream,
            tag=self._tag,
            enable_cpu_backup=True,
        )


def _shape_size(shape_key) -> int:
    return int(getattr(shape_key, "size", 1) or 1)


def _install(m):
    cls = m.FullCudaGraphBackend
    set_graph_pool_id = getattr(m, "set_graph_pool_id", lambda _p: None)

    def make_capture_session(orig):
        @contextmanager
        def capture_session(self, stream):
            with orig(self, stream):
                yield
            if getattr(self, "_kt_multi_captured", None) and not getattr(self, "_kt_multi_paused", False):
                tms = _get_tms()
                if tms is not None:
                    self._device_module.synchronize()
                    tms.pause(TAG_MULTI_GRAPH)
                    self._kt_multi_paused = True
                    self._kt_multi_idle_steps = 0
                    mb = getattr(self, "_kt_multi_bytes", 0) >> 20
                    sizes = sorted(self._kt_multi_captured)
                    print(f"[yuzuri] paused multi-batch decode graphs {sizes} (~{mb} MiB offloaded to CPU)", flush=True)

        return capture_session

    def make_capture_one(orig):
        def capture_one(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
            size = _shape_size(shape_key)
            if not _enabled() or size <= 1 or getattr(self, "_reuse_output_buffer", False):
                return orig(self, shape_key, forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)
            tms = _get_tms()
            if tms is None:
                return orig(self, shape_key, forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)
            if getattr(self, "_kt_multi_pool", None) is None:
                self._kt_multi_pool = self._device_module.graph_pool_handle()
                self._kt_multi_captured = set()
                self._kt_multi_paused = False
                self._kt_multi_idle_steps = 0
                self._kt_multi_bytes = 0
            orig_pool = self._pool
            orig_adapter = self._memory_saver_adapter
            free_before = None
            try:
                free_before = int(self._device_module.mem_get_info()[0])
            except Exception:
                pass
            self._pool = self._kt_multi_pool
            self._memory_saver_adapter = _MultiGraphTmsAdapter(tms, TAG_MULTI_GRAPH)
            set_graph_pool_id(self._kt_multi_pool)
            try:
                res = orig(self, shape_key, forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)
            finally:
                self._pool = orig_pool
                self._memory_saver_adapter = orig_adapter
                set_graph_pool_id(orig_pool)
            self._kt_multi_captured.add(size)
            if free_before is not None:
                try:
                    free_after = int(self._device_module.mem_get_info()[0])
                    if free_before > free_after:
                        self._kt_multi_bytes += (free_before - free_after)
                except Exception:
                    pass
            return res

        return capture_one

    def make_replay(orig):
        def replay(self, shape_key, static_forward_batch, **kwargs):
            captured = getattr(self, "_kt_multi_captured", None)
            if captured:
                size = _shape_size(shape_key)
                if size > 1:
                    self._kt_multi_idle_steps = 0
                    if getattr(self, "_kt_multi_paused", False):
                        tms = _get_tms()
                        if tms is not None:
                            _ensure_vram_for_resume(int(getattr(self, "_kt_multi_bytes", 0) or 0))
                            self._device_module.synchronize()
                            tms.resume(TAG_MULTI_GRAPH)
                            self._kt_multi_paused = False
                elif not getattr(self, "_kt_multi_paused", False):
                    self._kt_multi_idle_steps = int(getattr(self, "_kt_multi_idle_steps", 0) or 0) + 1
                    if self._kt_multi_idle_steps >= _idle_steps():
                        tms = _get_tms()
                        if tms is not None:
                            self._device_module.synchronize()
                            tms.pause(TAG_MULTI_GRAPH)
                            self._kt_multi_paused = True
                            self._kt_multi_idle_steps = 0
            return orig(self, shape_key, static_forward_batch, **kwargs)

        return replay

    def make_cleanup(orig):
        def cleanup(self):
            if getattr(self, "_kt_multi_paused", False):
                tms = _get_tms()
                if tms is not None:
                    try:
                        self._device_module.synchronize()
                        tms.resume(TAG_MULTI_GRAPH)
                    except Exception:
                        pass
                self._kt_multi_paused = False
            self._kt_multi_pool = None
            self._kt_multi_captured = None
            self._kt_multi_bytes = 0
            return orig(self)

        return cleanup

    wrap(cls, "capture_session", ["self", "stream"], make_capture_session)
    wrap(
        cls,
        "capture_one",
        ["self", "shape_key", "forward_fn", "capture_inputs", "post_warmup_hook"],
        make_capture_one,
        adds=("KT_MULTI_GRAPH_OFFLOAD",),
    )
    wrap(cls, "replay", ["self", "shape_key", "static_forward_batch", "kwargs"], make_replay)
    wrap(cls, "cleanup", ["self"], make_cleanup)


after_import("sglang.srt.model_executor.runner_backend.full_cuda_graph_backend", _install)
