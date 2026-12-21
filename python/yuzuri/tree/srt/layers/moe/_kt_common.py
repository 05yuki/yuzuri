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
