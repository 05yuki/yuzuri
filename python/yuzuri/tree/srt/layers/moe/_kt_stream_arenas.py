"""Shared Unix socket transport and mapping for kt-kernel expert arenas."""
import ast
import mmap
import os
import socket
import struct
import time
from contextlib import contextmanager, suppress

from ._kt_common import peer_gone

# SCM_RIGHTS limits the number of descriptors per message.
_FD_BATCH = 200


def _path(rank):
    return f"/tmp/kt_stream_{os.getppid()}_r{rank}.sock"


def _read(conn, size):
    buf = bytearray(size)
    remaining = memoryview(buf)
    while remaining:
        n = conn.recv_into(remaining)
        if not n:
            raise EOFError("peer closed socket during expert arena transfer")
        remaining = remaining[n:]
    return bytes(buf)


def _connect(rank):
    start = time.time()
    while True:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.connect(_path(rank))
            return conn
        except (FileNotFoundError, ConnectionRefusedError):
            conn.close()
            if peer_gone(start):
                raise
            time.sleep(0.05)
        except OSError:
            conn.close()
            raise


def send(rank, width, layers, segments=None, extras=None):
    """Keep the single-part NVFP4 wire layout and the optional BF16 escape trailer."""
    if width != 3 and extras is not None:
        raise ValueError("only BF16 arenas support escape data")
    fds, meta = [], []
    for layer, parts in sorted(layers.items()):
        if segments is None and len(parts) != 1:
            raise ValueError(f"layer {layer}: expected one NVFP4 part")
        sizes = []
        for part in parts:
            if len(part) != width:
                raise ValueError(f"layer {layer}: expected {width} arenas per part")
            fds.extend(fd for fd, _, _ in part)
            sizes.append([(size, stride) for _, size, stride in part])
        meta.append((layer, sizes[0] if segments is None else sizes))
    data = repr(meta if segments is None else (segments, meta)).encode()
    with _connect(rank) as conn:
        conn.sendall(len(data).to_bytes(8, "little"))
        conn.sendall(data)
        for i in range(0, len(fds), _FD_BATCH):
            socket.send_fds(conn, [b"x"], fds[i:i + _FD_BATCH])
        if width == 3:
            if extras is None:
                extras = {}
            conn.sendall(len(extras).to_bytes(8, "little"))
            for (layer, expert), (w13, w2) in sorted(extras.items()):
                conn.sendall(struct.pack("<QQQQ", layer, expert, len(w13), len(w2)))
                conn.sendall(w13)
                conn.sendall(w2)
        if _read(conn, 1) != b"k":
            raise RuntimeError("expert arena transfer was not acknowledged")


def _receive(conn, width, fds):
    size = int.from_bytes(_read(conn, 8), "little")
    data = ast.literal_eval(_read(conn, size).decode())
    if isinstance(data, tuple):
        segments, meta = data
    else:
        segments, meta = None, [(layer, [part]) for layer, part in data]
    if any(len(part) != width for _, parts in meta for part in parts):
        raise ValueError(f"expected {width} arenas per part")
    count = sum(len(parts) * width for _, parts in meta)
    while len(fds) < count:
        _, batch, flags, _ = socket.recv_fds(conn, 1, _FD_BATCH)
        fds.extend(batch)
        if not batch:
            raise EOFError("missing expert arena descriptors")
        if flags & socket.MSG_CTRUNC or len(fds) > count:
            raise ValueError("invalid expert arena descriptor count")
    it = iter(fds)
    layers = {layer: [[(next(it), size, stride) for size, stride in part] for part in parts]
              for layer, parts in meta}
    extras = {}
    if width == 3:  # BF16 sends a count even when there are no P12B escapes.
        for _ in range(int.from_bytes(_read(conn, 8), "little")):
            layer, expert, n13, n2 = struct.unpack("<QQQQ", _read(conn, 32))
            extras[layer, expert] = (_read(conn, n13), _read(conn, n2))
    conn.sendall(b"k")
    return layers, segments, extras


@contextmanager
def receive(rank, width):
    """Own the received descriptors until mmap has taken its own references."""
    path = _path(rank)
    fds = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            with suppress(FileNotFoundError):
                os.unlink(path)
            server.bind(path)
            try:
                server.listen(1)
                conn, _ = server.accept()
                with conn:
                    result = _receive(conn, width, fds)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(path)
        yield result
    finally:
        for fd in fds:
            os.close(fd)


def map_parts(owner, infos, advise=None):
    """Map shared bytes now. CUDA registration waits for a streamed group."""
    import torch

    for layer, parts in sorted(infos.items()):
        mapped = []
        for part in parts:
            tensors = []
            for fd, size, stride in part:
                mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                if advise is not None:
                    advise(mm, size)
                tensors.append((torch.frombuffer(mm, dtype=torch.uint8), stride, mm))
            mapped.append(tensors)
        owner._arena_parts[layer] = mapped
        owner._arenas[layer] = mapped[0]


def register_parts(layer, parts):
    import torch

    total = 0
    for part in parts:
        for tensor, _, _ in part:
            rc = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), tensor.numel(), 0)
            if int(rc) != 0:
                raise RuntimeError(f"cudaHostRegister(expert arena, layer {layer}) failed: {int(rc)}")
            total += tensor.numel()
    return total


@contextmanager
def exchange(rank, width, per_rank, segments=None, extras=None):
    """Rank zero borrows kt-kernel's descriptors. Peers own their copies."""
    if rank:
        with receive(rank, width) as local:
            yield local
        return
    if extras is None:
        extras = {}
    for r, layers in per_rank.items():
        if r:
            send(r, width, layers, segments[r] if segments is not None else None, extras.get(r))
    yield per_rank[0], segments[0] if segments is not None else None, extras.get(0, {})
