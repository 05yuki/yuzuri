"""KT_HOST_TENSOR_NODES=<nodes>: a host tensor the process owns (pool_host's alloc_owned_host_tensor: a pinned
embedding table) takes its pages from these nodes in turn. serve.py names the nodes when a rank serves CPU pools on
nodes other than its card's: under the rank's own policy the table fills the card's node, and that node's half of the
expert arenas, which kt-kernel binds there, finds no room."""
import ctypes
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

_MPOL_BIND = 2
_MPOL_INTERLEAVE = 3
_MAXNODE = 1024
_Mask = ctypes.c_ulong * (_MAXNODE // (8 * ctypes.sizeof(ctypes.c_ulong)))
_told = set()


def _nodes():
    return sorted({int(n) for n in os.environ.get("KT_HOST_TENSOR_NODES", "").split(",") if n.strip()})


def _libnuma():
    lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    lib.get_mempolicy.argtypes = [ctypes.POINTER(ctypes.c_int), _Mask, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong]
    lib.set_mempolicy.argtypes = [ctypes.c_int, _Mask, ctypes.c_ulong]
    return lib


def _install(m):
    def make(orig):
        def alloc_owned_host_tensor(dims, dtype, alloc, free):
            nodes = _nodes()
            if len(nodes) < 2:
                return orig(dims=dims, dtype=dtype, alloc=alloc, free=free)
            lib, mode, old, new = _libnuma(), ctypes.c_int(0), _Mask(), _Mask()
            bits = 8 * ctypes.sizeof(ctypes.c_ulong)
            for n in nodes:
                new[n // bits] |= 1 << (n % bits)
            if lib.get_mempolicy(ctypes.byref(mode), old, _MAXNODE + 1, None, 0) != 0:
                raise OSError(ctypes.get_errno(), "get_mempolicy")
            if lib.set_mempolicy(_MPOL_INTERLEAVE, new, _MAXNODE + 1) != 0:
                raise OSError(ctypes.get_errno(), f"set_mempolicy(interleave, {nodes})")
            try:
                out = orig(dims=dims, dtype=dtype, alloc=alloc, free=free)
            finally:
                if lib.set_mempolicy(mode.value, old, _MAXNODE + 1) != 0:
                    raise OSError(ctypes.get_errno(), "set_mempolicy (the policy before)")
            key = (tuple(dims), str(dtype))
            if key not in _told:
                _told.add(key)
                print(f"[host-tensor-nodes] {out.numel() * out.element_size() / 2**30:.1f} GiB host tensor "
                      f"{tuple(dims)} {dtype} interleaved over nodes {nodes}", flush=True)
            return out

        return alloc_owned_host_tensor

    wrap(m, "alloc_owned_host_tensor", ["dims", "dtype", "alloc", "free"], make)


def _widen_process_policy() -> None:
    """Once a process: bound to a single node (numactl --membind of a rank) and given the pools' nodes, its policy
    becomes interleave over them. Threads made later inherit it; a thread that binds itself (kt-kernel's workers,
    for their arenas) keeps its own."""
    nodes = _nodes()
    if len(nodes) < 2:
        return
    try:
        lib, mode, old, new = _libnuma(), ctypes.c_int(0), _Mask(), _Mask()
        bits = 8 * ctypes.sizeof(ctypes.c_ulong)
        if lib.get_mempolicy(ctypes.byref(mode), old, _MAXNODE + 1, None, 0) != 0:
            return
        bound = [i * bits + b for i in range(len(old)) for b in range(bits) if old[i] >> b & 1]
        if mode.value != _MPOL_BIND or len(bound) != 1 or bound[0] not in nodes:
            return
        for n in nodes:
            new[n // bits] |= 1 << (n % bits)
        if lib.set_mempolicy(_MPOL_INTERLEAVE, new, _MAXNODE + 1) != 0:
            raise OSError(ctypes.get_errno(), f"set_mempolicy(interleave, {nodes})")
        print(f"[host-tensor-nodes] pid {os.getpid()}: bound to node {bound[0]}, serving CPU pools on nodes {nodes}: "
              f"its own host memory is taken from them in turn", flush=True)
    except OSError as e:
        print(f"[host-tensor-nodes] the process keeps its memory policy: {e}", flush=True)


_widen_process_policy()
after_import("sglang.srt.mem_cache.pool_host.common", _install)
