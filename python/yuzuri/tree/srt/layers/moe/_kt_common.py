"""Shared low-level helpers for Yuzuri KT MoE / VRAM-lending / stream-prefill modules."""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from typing import Callable

_SAID: set[str] = set()
_PEER_SAID: dict[str, int] = {}


def make_logger(prefix: str, *, timestamp: bool = False) -> Callable[[str], None]:
    """Return a flush-on-write stdout logger with a fixed bracketed prefix."""
    if timestamp:
        def _log(msg: str) -> None:
            print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)
    else:
        def _log(msg: str) -> None:
            print(f"[{prefix}] {msg}", flush=True)
    return _log


def say_once(where: str, exc: BaseException) -> None:
    """One line the first time a guarded step fails for a reason other than its module being off, so an SGLang that
    changed under it shows in the log."""
    if isinstance(exc, ImportError) or where in _SAID:
        return
    _SAID.add(where)
    print(f"[yuzuri] {where}: {type(exc).__name__}: {exc} (said once)", flush=True)


def align64(n: int) -> int:
    return (n + 63) & ~63


def peer_gone(t0: float, what: str = "another rank") -> bool:
    """While a rank waits for another rank's part of the hand-over: False for as long as the server lives."""
    if os.getppid() == 1:
        return True
    minute = int((time.time() - t0) // 60)
    if minute >= 2 and _PEER_SAID.get(what) != minute:
        _PEER_SAID[what] = minute
        print(f"[kt-stream] still waiting for {what} after {minute} min: it is loading", flush=True)
    return False


def start_stack_dumper(log_fn: Callable[[str], None], get_rank: Callable[[], int] | None = None) -> None:
    """KT_GPU_STREAM_DEBUG=<seconds>: print the main thread's stack every <seconds>."""
    period = float(os.environ.get("KT_GPU_STREAM_DEBUG", "0") or 0)
    if period <= 0:
        return
    main_id = threading.main_thread().ident
    rank = get_rank() if get_rank is not None else 0

    def loop() -> None:
        while True:
            time.sleep(period)
            fr = sys._current_frames().get(main_id)
            if fr is None:
                continue
            log_fn(f"rank{rank} main thread stack:\n" + "".join(traceback.format_stack(fr)[-12:]))

    threading.Thread(target=loop, daemon=True, name="kt-stream-stackdump").start()


def next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 0 else 1


def stream_group_graph(owner, key, args, inputs, keep, log=None, *, row_inputs=None):
    """Cache a group capture by (rows, group, *layout), keeping the largest row count."""
    rows, group = key[:2]
    use = owner._graph_use
    use.pop(rows, None)
    use[rows] = None
    graph = owner._graphs.get(key)
    if graph is not None:
        return graph

    import torch

    start = time.perf_counter()
    stream = owner._capture_stream
    # Warm-up must never add streamed experts to the real accumulator twice.
    # Queue the scratch initialization before the capture stream waits for it.
    warm = dict(inputs)
    warm["acc"] = torch.zeros_like(inputs["acc"])
    stream.wait_stream(torch.cuda.current_stream(owner.device))
    with torch.cuda.stream(stream):
        owner._group_body(*args, warm)
    stream.synchronize()
    del warm
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=owner._graph_pool, stream=stream):
        owner._group_body(*args, inputs)
    torch.cuda.current_stream(owner.device).wait_stream(stream)
    owner._graphs[key] = graph

    largest = max(use)
    old = [t for t in use if t != largest]
    if len(old) > keep:
        drop = set(old[:len(old) - keep])
        torch.cuda.synchronize(owner.device)
        for k in [k for k in owner._graphs if k[0] in drop]:
            del owner._graphs[k]
        for t in drop:
            del use[t]
            if row_inputs is not None:
                row_inputs.pop(t, None)

    if log:
        layout = f" types={key[3]}" if len(key) == 4 else ""
        log(f"rank{owner.rank} captured group graph T={rows} gi={group} n={args[-1]}{layout} "
            f"in {(time.perf_counter()-start)*1e3:.0f} ms")
    return graph
