"""Sliding-window attention pool guard and in-flight chunk eviction hooks.

  - `pool_configurator.py`: stop launch if the SWA pool cannot seat one prefill chunk + one page.
  - `schedule_batch.py`: use `kt_prefill_plan.chunk_in_flight` instead of launch chunk for SWA eviction
    under the overlap scheduler.
"""
import threading

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = [
    "srt/model_executor/pool_configurator.py",
    "srt/managers/schedule_batch.py",
]

_IN = threading.local()


def _install_pool_guard(m):
    def make(orig):
        def _compute_dsv4_sizes(self, full_token, page_size):
            got = orig(self, full_token, page_size)
            chunk = m.get_schedule().chunked_prefill_size
            swa = got.swa_max_total_num_tokens
            if chunk and chunk > 0 and swa < chunk + page_size:
                raise ValueError(
                    f"SWA pool ({swa} tokens) is smaller than one prefill chunk ({chunk}) plus a page ({page_size}), "
                    f"so no request can be admitted. The pool is full_tokens ({got.full_max_total_num_tokens}) * "
                    f"swa_full_tokens_ratio ({getattr(self, 'swa_ratio', '?')}); raise --swa-full-tokens-ratio or "
                    f"--max-total-tokens, or lower --chunked-prefill-size.")
            return got

        return _compute_dsv4_sizes

    wrap(m.DSV4PoolConfigurator, "_compute_dsv4_sizes", ["self", "full_token", "page_size"], make)


def _install_chunk_in_flight(m):
    def _overlap(batch):
        # the batch's own switch up to SGLang #54508; after it, the schedule's launches_before_result
        flag = getattr(batch, "enable_overlap", None)
        return flag if flag is not None else m.get_schedule().launches_before_result

    if hasattr(m.ScheduleBatch, "_evict_swa"):
        def make_outer(orig):
            def maybe_evict_swa(self):
                # the one call of _evict_swa that subtracts the launch chunk: an extend batch, overlap on, no prefix sharing
                _IN.on = bool(self.tree_cache.supports_swa() and self.forward_mode.is_extend() and _overlap(self)
                              and not self.tree_cache.supports_prefix_sharing())
                try:
                    return orig(self)
                finally:
                    _IN.on = False

            return maybe_evict_swa

        def make_inner(orig):
            def _evict_swa(self, req, pre_len, *args, **kwargs):
                if getattr(_IN, "on", False):
                    from sglang.srt.layers.moe import kt_prefill_plan

                    launch = m.get_schedule().chunked_prefill_size
                    flight = kt_prefill_plan.chunk_in_flight(req, launch)
                    pre_len = pre_len + (launch if launch > 0 else 0) - (flight if flight > 0 else 0)
                return orig(self, req, pre_len, *args, **kwargs)

            return _evict_swa

        wrap(m.ScheduleBatch, "maybe_evict_swa", ["self"], make_outer, adds=("kt_prefill_plan",),
             needs=("get_schedule().chunked_prefill_size", "self._evict_swa(req, pre_len)"))
        wrap(m.ScheduleBatch, "_evict_swa", ["self", "req", "pre_len", "..."], make_inner)
        return

    import importlib

    wr = importlib.import_module("sglang.srt.mem_cache.window_retirement")

    def make_prefill(orig):
        def _retire_prefill_windows(batch):
            shared = batch.tree_cache.supports_prefix_sharing()
            retirement = wr.window_retirement(shares_prefixes=shared)
            _IN.on = bool(retirement.prefill_waits_for_result)
            try:
                return orig(batch)
            finally:
                _IN.on = False

        return _retire_prefill_windows

    def make_retire(orig):
        def retire_window(req, frontier, tree_cache, *args, **kwargs):
            if getattr(_IN, "on", False):
                from sglang.srt.layers.moe import kt_prefill_plan

                launch = wr.get_schedule().chunked_prefill_size or 0
                flight = kt_prefill_plan.chunk_in_flight(req, launch)
                frontier = frontier + (launch if launch > 0 else 0) - (flight if flight > 0 else 0)
            return orig(req, frontier, tree_cache, *args, **kwargs)

        return retire_window

    wrap(m.ScheduleBatch, "maybe_evict_swa", ["self"], lambda orig: orig,
         needs=("retire_batch_windows(self)",))
    wrap(wr, "_retire_prefill_windows", ["batch"], make_prefill, adds=("kt_prefill_plan",),
         needs=("retirement.prefill_retire_lag", "retire_window(req, batch.prefix_lens[i] - lag, cache)"))
    wrap(wr, "retire_window", ["req", "frontier", "tree_cache", "..."], make_retire)


after_import("sglang.srt.model_executor.pool_configurator", _install_pool_guard)
after_import("sglang.srt.managers.schedule_batch", _install_chunk_in_flight)
