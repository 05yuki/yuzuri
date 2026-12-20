"""Bit-exact dynamic LLM-Fold12 (P12) lossless BF16 KV cache codec."""
from __future__ import annotations

import ctypes
import os
from typing import Tuple

import torch

CHUNK_ELEMS = 256
CHUNK_STRIDE = 400  # 256 (sm) + 128 (ex) + 16 (trailer)

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libyuzuri_p12_kv.so")
        lib = ctypes.CDLL(so)
        lib.p12_kv_pack_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.p12_kv_pack_bf16.restype = ctypes.c_int
        lib.p12_kv_unpack_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.p12_kv_unpack_bf16.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def pack_bf16_kv(
    bf16_tensor: torch.Tensor,
    overflow_ratio: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """Compress a contiguous BF16 KV tensor (numel % 256 == 0) losslessly to P12."""
    assert bf16_tensor.dtype == torch.bfloat16 and bf16_tensor.is_cuda
    orig_shape = tuple(bf16_tensor.shape)
    flat = bf16_tensor.contiguous().view(torch.uint16).reshape(-1)
    assert flat.numel() % CHUNK_ELEMS == 0, f"numel {flat.numel()} must be multiple of {CHUNK_ELEMS}"
    n_chunks = flat.numel() // CHUNK_ELEMS
    dst = torch.empty(n_chunks * CHUNK_STRIDE, dtype=torch.uint8, device=bf16_tensor.device)
    ov_cap = max(64, int(n_chunks * overflow_ratio))
    ov_exps = torch.empty((ov_cap, CHUNK_ELEMS), dtype=torch.uint8, device=bf16_tensor.device)
    ov_cur = torch.zeros(2, dtype=torch.int32, device=bf16_tensor.device)
    stream = torch.cuda.current_stream(bf16_tensor.device).cuda_stream
    rc = _get_lib().p12_kv_pack_bf16(
        flat.data_ptr(), dst.data_ptr(), ov_exps.data_ptr(), ov_cur.data_ptr(),
        ov_cap, n_chunks, stream,
    )
    if rc != 0:
        raise RuntimeError(f"p12_kv_pack_bf16 failed rc={rc}")
    return dst, ov_exps, orig_shape


def unpack_bf16_kv(
    p12_bytes: torch.Tensor,
    ov_exps: torch.Tensor,
    orig_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Reconstruct exact bit-identical BF16 KV tensor from P12 bytes."""
    n_chunks = p12_bytes.numel() // CHUNK_STRIDE
    out = torch.empty(n_chunks * CHUNK_ELEMS, dtype=torch.uint16, device=p12_bytes.device)
    stream = torch.cuda.current_stream(p12_bytes.device).cuda_stream
    rc = _get_lib().p12_kv_unpack_bf16(
        p12_bytes.data_ptr(), ov_exps.data_ptr(), out.data_ptr(), n_chunks, stream,
    )
    if rc != 0:
        raise RuntimeError(f"p12_kv_unpack_bf16 failed rc={rc}")
    return out.view(torch.bfloat16).reshape(orig_shape)
