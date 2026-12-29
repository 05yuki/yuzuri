"""Koyori P11B exact lossless BF16 weight runtime for Yuzuri.

Each BF16 weight is stored losslessly as:
  - sm:     uint8  [rows, cols]       sign (bit 7) + 7-bit mantissa (bits 0..6)
  - ex:     uint8  flat split-b3 pairs with sparse high masks and a byte offset header
  - rowptr: int32  [rows + 1]         CSR row offsets for sparse escapes (~0.03% of weights)
  - ecol:   int32  [n_esc]            escape column indices
  - ev:     float32[n_esc]            exact FP32 values of escaped BF16 weights

Decode (M <= 16) runs fused CUDA GEMV / MoE kernels that reconstruct exact BF16 in registers
and accumulate in FP32.
Prefill (M > 16) unpacks to a bounded scratch buffer (inside kt_lend.scratch_region() when
prefill-lend is active) and runs cuBLAS BF16 GEMM / batched matmul.
"""
import ctypes
from functools import lru_cache
import os
import struct
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_LIB = None
_LEND_SCRATCH: Dict[int, torch.Tensor] = {}
_MOE_SCRATCH: Dict[int, Dict[str, Optional[torch.Tensor]]] = {}


def _find_lib_path() -> str:
    env_path = os.environ.get("YUZURI_P12_LIB")
    if env_path and os.path.exists(env_path):
        return env_path
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "libyuzuri_p11b.so")
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(
        f"yuzuri: libyuzuri_p11b.so not found at {cand} (run ./setup.sh --package <venv> or set YUZURI_P12_LIB)"
    )


def present() -> bool:
    """libyuzuri_p11b.so is where _lib loads it from (setup.sh builds it where nvcc is)."""
    try:
        _find_lib_path()
        return True
    except FileNotFoundError:
        return False


def switched_on(own: Optional[str] = None) -> bool:
    """p12 for a path: its own variable's value when set (own), else YUZURI_P12 when set, else on where the library
    is installed. p12 holds every BF16 weight exactly (the same products as BF16), so it needs no opt-in;
    YUZURI_P12=0 turns it off."""
    if own is not None:
        return own == "1"
    v = os.environ.get("YUZURI_P12")
    if v is not None:
        return v == "1"
    return present()


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(_find_lib_path())

    # Linear kernels (Koyori core p11b_v2.cu ABI: 16-byte exp_lut as int64 lut_lo, int64 lut_hi)
    lib.unpack_bf16_u16.restype = None
    lib.unpack_bf16_u16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.unpack_h16.restype = None
    lib.unpack_h16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.gemv_p11b_bf16.restype = None
    lib.gemv_p11b_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.gemv_p11b_h16.restype = None
    lib.gemv_p11b_h16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]

    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.yuzuri_gemv_m1_tiles.argtypes = [ptr] * 7 + [ctypes.c_int] * 2 + [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ptr]
    lib.yuzuri_gemv_m1_tiles.restype = ctypes.c_int
    lib.yuzuri_pack_pairs.argtypes = [ptr, ptr, size, size, size, size, ptr, ptr, ptr]
    lib.yuzuri_pack_pairs.restype = None
    lib.yuzuri_unpack_tile.argtypes = [ptr] * 6 + [ctypes.c_int] * 2 + [
        ctypes.c_int64, ctypes.c_int64, size, ctypes.c_int, size, ptr]
    lib.yuzuri_unpack_tile.restype = None

    for name in ("p11b_gemv_bf16_cuda", "p11b_gemv_h16_cuda", "p11b_unpack_bf16_cuda"):
        fn = getattr(lib, name)
        gemv = "gemv" in name
        fn.argtypes = [ptr] * (8 + gemv) + [ctypes.c_int] * (2 + gemv) + [
            ctypes.c_int64, ctypes.c_int64, ptr]
        fn.restype = ctypes.c_int

    # MoE kernels
    for name in ("p11b_moe_fwd_bf16", "p11b_moe_fwd_h16"):
        fn = getattr(lib, name)
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
    for name in ("p11b_moe_unpack_range_bf16", "p11b_moe_unpack_range_h16"):
        fn = getattr(lib, name)
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]

    if hasattr(lib, "p12_pack_hot_slot_bf16_async"):
        lib.p12_pack_hot_slot_bf16_async.restype = None
        lib.p12_pack_hot_slot_bf16_async.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
    if hasattr(lib, "p12_compact_esc_ring_bf16"):
        lib.p12_compact_esc_ring_bf16.restype = None
        lib.p12_compact_esc_ring_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p,
        ]
    if hasattr(lib, "p12_moe_hot_fwd_bf16"):
        lib.p12_moe_hot_fwd_bf16.restype = None
        lib.p12_moe_hot_fwd_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
    if hasattr(lib, "p12_unpack_arena_mat_bf16"):
        lib.p12_unpack_arena_mat_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.p12_unpack_arena_mat_bf16.restype = None
    _LIB = lib
    return _LIB


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _stream(dev: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


@lru_cache(maxsize=None)
def _lut_pair(base_or_lut: int) -> Tuple[int, int]:
    """Expand a legacy exponent window or split a packed top-15 LUT into two signed words."""
    v = int(base_or_lut)
    if 0 <= v < 256:
        b = bytes([(v + i) & 0xFF for i in range(15)] + [0])
        return struct.unpack("<qq", b)
    lo = v & 0xFFFFFFFFFFFFFFFF
    hi = (v >> 64) & 0xFFFFFFFFFFFFFFFF
    if lo >= (1 << 63):
        lo -= 1 << 64
    if hi >= (1 << 63):
        hi -= 1 << 64
    return lo, hi


def _kt_lend_mod():
    try:
        from sglang.srt.layers.moe import kt_lend
        return kt_lend if kt_lend.ENABLED else None
    except ImportError:
        return None


# bytes an element the packer keeps room for in a chunk (25 to 27.5 measured: u, exp, code, the where() operands as int32,
# the bool masks, the uint8 planes, nonzero()'s int64 pairs for the escapes)
_PACK_TMP_BYTES = 48


def _split_ex(weights, inv, dev, chunk_elems, *, native=False):
    """Count masks first so the persistent allocation includes only live masks."""
    stride = weights.shape[-2] * weights.shape[-1]
    n = weights.numel()
    pairs = (n + 1023) // 1024
    offsets = torch.zeros(2 * pairs + 1, device=dev, dtype=torch.int32)
    step = max(1, chunk_elems // 1024) * 1024
    width = weights.shape[-1] if weights.ndim == 2 else stride

    def run(out):
        for i in range(0, n, step):
            end = min(i + step, n)
            block = weights[i // width:(end + width - 1) // width]
            src = block.contiguous().view(-1)[i % width: i % width + end-i].to(dev)
            _lib().yuzuri_pack_pairs(_ptr(src), _ptr(inv), src.numel(), i // 1024,
                                     stride, pairs if native else 0, _ptr(offsets), out, _stream(dev))

    with torch.cuda.device(dev):
        run(None)
        offsets = offsets.cumsum(0, dtype=torch.int32)
        header = 8 + 400 * pairs
        # Park can only move standalone tensors that own the complete storage.
        ex = torch.empty(header + 2 * int(offsets[-1]), device=dev, dtype=torch.uint8)
        ex[:8].view(torch.int64).fill_(header)
        run(_ptr(ex))
    # A leading singleton marks separate words/meta arrays. The flat ABI
    # interleaves them and is used for narrow rows, fused HC, and MoE.
    return ex.unsqueeze(0) if native else ex


def _native_planes(ex, rows, cols, row=0):
    pairs = rows * cols // 1024
    offset = row * cols // 1024
    data = ex.data_ptr() + 8
    return data + offset * 384, data + pairs * 384 + offset * 16, data + pairs * 400


def _check_cuda(status):
    if status:
        raise RuntimeError(f"Koyori P11B CUDA launch failed with status {status}")


def _inverse_lut(lut):
    inv = torch.full((*lut.shape[:-1], 256), 15, device=lut.device, dtype=torch.uint8)
    codes = torch.arange(15, device=lut.device, dtype=torch.uint8)
    return inv.scatter_(-1, lut[..., :15].long(), codes.expand_as(lut[..., :15]))


def pack_linear_bf16_gpu(
    w_2d: torch.Tensor,
    chunk_rows: Optional[int] = None,
    *,
    free_src_on_tight_vram: bool = False,
    flat_ex: bool = False,
    only_if_smaller: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]]:
    """Bit-exact GPU P11B packing for a 2D [N, K] BF16 weight matrix (-0.0 -> +0.0).
    With only_if_smaller, return None with the source intact if CSR and planes do not save space.
    Packs in chunks of rows. A chunk's temporaries (int32 and bool planes of the chunk, _PACK_TMP_BYTES an element
    at the peak) take at most half of what the card has free after the planes are made, whatever the width.
    When `free_src_on_tight_vram=True` and VRAM cannot hold both the BF16 source and the P11B planes simultaneously,
    the source is staged to host RAM and its GPU storage released before allocating the smaller P11B planes."""
    assert w_2d.dim() == 2 and w_2d.dtype == torch.bfloat16, f"expected 2D bf16, got {w_2d.shape} {w_2d.dtype}"
    rows, cols = w_2d.shape
    assert cols % 2 == 0, f"cols must be even, got {cols}"
    dev = w_2d.device
    w_src = w_2d
    storage_bytes = w_2d.untyped_storage().nbytes()
    # Each pair holds 96 words, 4 metadata words and at most 64 masks.
    pairs = (rows * cols + 1023) // 1024
    plane_bytes = rows * cols + 8 + pairs * (400 + 64 * 2) + (2 * pairs + 1) * 4
    if chunk_rows is None:
        # what the driver has after torch's cache goes back: cached blocks are in pieces a chunk may not fit
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        room = torch.cuda.mem_get_info(dev)[0] - plane_bytes
        if room < 2 * cols * _PACK_TMP_BYTES and free_src_on_tight_vram and w_2d.is_cuda:
            w_src = w_2d.detach().to("cpu", non_blocking=False)
            w_2d.untyped_storage().resize_(0)
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            room = torch.cuda.mem_get_info(dev)[0] - plane_bytes
        if room < 2 * cols * _PACK_TMP_BYTES:
            raise RuntimeError(
                f"p12: packing a [{rows}, {cols}] BF16 weight needs {plane_bytes / 2**20:.0f} MiB for its planes and "
                f"{2 * cols * _PACK_TMP_BYTES / 2**20:.1f} MiB to pack a row; {dev} has "
                f"{(room + plane_bytes) / 2**20:.0f} MiB")
        chunk_rows = max(1, min(rows, room // 2 // (cols * _PACK_TMP_BYTES)))

    # Pass 1: exponent histogram over non-zero weights (chunked to avoid OOM on large vocab lm_head)
    h = torch.zeros(256, dtype=torch.float64, device=dev)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        chunk_bf16 = w_src[r0:r1].to(dev, non_blocking=False) if not w_src.is_cuda else w_src[r0:r1]
        u = chunk_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        nz_mask = (u != 0) & (u != 0x8000)
        exp_nz = ((u >> 7) & 0xFF)[nz_mask]
        if exp_nz.numel() > 0:
            h += torch.bincount(exp_nz, minlength=256).double()
        del chunk_bf16, u, nz_mask, exp_nz
    lut = h.topk(15).indices
    base = int.from_bytes(bytes(lut.tolist()), "little")
    inv = _inverse_lut(lut)

    # Pass 2: pack sm, ex, and CSR escapes chunk by chunk
    # the planes stay: they get segments of their own, not the cached blocks of the first pass's temporaries
    if only_if_smaller:
        # The histogram omits signed zero, exactly as the CSR writer does.
        escapes = int((h.sum() - h[lut].sum()).item())
    del h
    torch.cuda.empty_cache()
    sm = torch.empty((rows, cols), dtype=torch.uint8, device=dev)
    ex = _split_ex(w_src, inv, dev, chunk_rows * cols,
                   native=not flat_ex and cols % 1024 == 0)
    if only_if_smaller and sm.nbytes + ex.nbytes + 4 * (rows + 1) + 8 * escapes >= w_2d.nbytes:
        del sm, ex, inv, lut
        if w_src is not w_2d:
            torch.cuda.empty_cache()
            w_2d.untyped_storage().resize_(storage_bytes)
            w_2d.detach().copy_(w_src)
        return None
    row_counts = torch.zeros(rows, dtype=torch.int32, device=dev)
    ecol_parts = []
    ev_parts = []
    n_esc = 0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        chunk_bf16 = w_src[r0:r1].to(dev, non_blocking=False) if not w_src.is_cuda else w_src[r0:r1]
        u = chunk_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (u >> 7) & 0xFF
        esc = (inv[exp] == 15) | ((u & 32767) == 0)
        sm_c = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        sm[r0:r1].copy_(torch.where(esc, torch.zeros_like(sm_c), sm_c))
        nz = esc & (u != 0) & (u != 0x8000)
        idx = nz.nonzero(as_tuple=False)
        if idx.numel() > 0:
            rows_nz, cols_nz = idx[:, 0], idx[:, 1]
            row_counts[r0:r1] = torch.bincount(rows_nz, minlength=r1 - r0).to(torch.int32)
            ecol_parts.append(cols_nz.to(torch.int32))
            ebits = u[rows_nz, cols_nz].to(torch.int16)
            ev_parts.append(ebits.view(torch.bfloat16).float())
        n_esc += int(esc.sum().item())
        rows_nz = cols_nz = ebits = None
        del chunk_bf16, u, exp, esc, sm_c, nz, idx

    rowptr = torch.zeros(rows + 1, dtype=torch.int32, device=dev)
    rowptr[1:] = row_counts.cumsum(0).to(torch.int32)
    if ecol_parts:
        ecol = torch.cat(ecol_parts, dim=0).contiguous()
        ev = torch.cat(ev_parts, dim=0).contiguous()
    else:
        ecol = torch.empty(0, dtype=torch.int32, device=dev)
        ev = torch.empty(0, dtype=torch.float32, device=dev)
    # the escape tables stay too: made anew after the second pass's temporaries go back to the driver
    kept = [t.cpu() for t in (rowptr, ecol, ev)]
    del rowptr, ecol, ev, row_counts, ecol_parts, ev_parts
    torch.cuda.empty_cache()
    rowptr, ecol, ev = (t.to(dev) for t in kept)
    return sm, ex, rowptr, ecol, ev, base, n_esc

def unpack_linear_bf16(
    sm: torch.Tensor,
    ex: torch.Tensor,
    rowptr: torch.Tensor,
    ecol: torch.Tensor,
    ev: torch.Tensor,
    base: int,
    rows: int,
    cols: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact CUDA unpack from P11B planes back to [rows, cols] bfloat16."""
    if out is None:
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=sm.device)
    lut_lo, lut_hi = _lut_pair(base)
    if ex.ndim == 2:
        _check_cuda(_lib().p11b_unpack_bf16_cuda(
            _ptr(sm), *_native_planes(ex, rows, cols), _ptr(rowptr), _ptr(ecol), _ptr(ev),
            _ptr(out), rows, cols, lut_lo, lut_hi, _stream(sm.device)))
        return out
    _lib().unpack_bf16_u16(
        _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev),
        _ptr(out), rows, cols, lut_lo, lut_hi, _stream(sm.device),
    )
    return out


def _get_lend_scratch(dev: torch.device, need_elems: int, dtype: torch.dtype) -> torch.Tensor:
    """Single reusable flat buffer inside kt_lend.scratch_region() (paused to 0 physical VRAM during decode)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    buf = _LEND_SCRATCH.get(idx)
    if buf is None or buf.numel() < need_elems or buf.dtype != dtype:
        if buf is not None:
            _LEND_SCRATCH.pop(idx, None)
            del buf
        buf = torch.empty(need_elems, dtype=dtype, device=dev)
        _LEND_SCRATCH[idx] = buf
    return buf


@lru_cache(maxsize=None)
def _decode_limits(dev: torch.device) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(dev)
    warps = props.multi_processor_count * props.max_threads_per_multi_processor // props.warp_size
    return warps, props.L2_cache_size


def linear_forward(
    sm: torch.Tensor,
    ex: torch.Tensor,
    rowptr: torch.Tensor,
    ecol: torch.Tensor,
    ev: torch.Tensor,
    base: int,
    rows: int,
    cols: int,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Forward pass for a p12-packed BF16 linear layer (M <= 16 fused GEMV, M > 16 unpack + cuBLAS)."""
    need = rows * cols
    native = ex.ndim == 2
    if (sm.numel() != need or ex.numel() < 8 + 400 * ((need + 1023) // 1024)
            or ex.ndim not in (1, 2) or (native and (ex.shape[0] != 1 or cols % 1024))):
        raise RuntimeError("P11B packed plane shape mismatch")
    orig_shape = x.shape
    x2 = x if x.ndim == 2 and x.shape[1] == cols else x.reshape(-1, cols)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    dev = x2.device
    lib = _lib()
    st = torch.cuda.current_stream(dev).cuda_stream
    is_bf16 = x2.dtype == torch.bfloat16
    is_f16 = x2.dtype == torch.float16

    max_gemv_m = int(os.environ.get("SGLANG_P12_GEMV_MAX_M", "16") or 16)
    sm_addr, ex_addr = sm.data_ptr(), ex.data_ptr()
    can_gemv = (
        (is_bf16 or is_f16)
        and 1 <= m <= max_gemv_m
        and (cols & 15) == 0
        and (sm_addr & 15) == 0
        and (ex_addr & 7) == 0
    )
    lut_lo, lut_hi = _lut_pair(base)
    if can_gemv:
        out = torch.empty((m, rows), dtype=x2.dtype, device=dev)
        # ctypes already converts integer addresses through the c_void_p
        # argtypes. Read live tensor pointers on every call (VMM/LoRA).
        # Up to twelve 512-weight tiles per row, including partial tiles.
        # Partial tiles need extra lane remapping. Use them on short grids.
        # Whole tiles can split work across warps for multiple waves or
        # reuse L2. Keep large streaming projections on Koyori.
        warps, l2 = _decode_limits(dev)
        tiles = (cols + 511) // 512
        if (m == 1 and is_bf16 and (1 <= tiles <= 12 or tiles in (16, 20, 24))
                and cols >= 512
                and (rows <= warps or (cols % 512 == 0 and
                     (need + ex.numel() <= l2 or rows <= warps * (cols // 512))))
                and x2.data_ptr() % 16 == 0):
            _check_cuda(lib.yuzuri_gemv_m1_tiles(
                sm_addr, ex_addr, rowptr.data_ptr(), ecol.data_ptr(), ev.data_ptr(),
                x2.data_ptr(), out.data_ptr(), rows, cols, lut_lo, lut_hi, native, warps, st))
        elif native:
            fn = lib.p11b_gemv_bf16_cuda if is_bf16 else lib.p11b_gemv_h16_cuda
            pairs = need // 1024
            data = ex_addr + 8
            _check_cuda(fn(sm_addr, data, data + pairs * 384, data + pairs * 400,
                           rowptr.data_ptr(), ecol.data_ptr(), ev.data_ptr(), x2.data_ptr(),
                           out.data_ptr(), m, rows, cols, lut_lo, lut_hi, st))
        else:
            fn = lib.gemv_p11b_bf16 if is_bf16 else lib.gemv_p11b_h16
            fn(sm_addr, ex_addr, rowptr.data_ptr(), ecol.data_ptr(), ev.data_ptr(),
               x2.data_ptr(), out.data_ptr(), m, rows, cols, lut_lo, lut_hi, st)
        if bias is not None:
            out.add_(bias)
        return out if x2 is x else out.reshape(*orig_shape[:-1], rows)

    # Prefill / large-M path: unpack to BF16/FP16 scratch + cuBLAS F.linear
    def unpack_into(out, row=0):
        count = out.shape[0]
        if native and is_bf16:
            _check_cuda(lib.p11b_unpack_bf16_cuda(
                _ptr(sm[row:]), *_native_planes(ex, rows, cols, row), _ptr(rowptr[row:]),
                _ptr(ecol), _ptr(ev), _ptr(out), count, cols, lut_lo, lut_hi, st))
        elif native or count != rows:
            lib.yuzuri_unpack_tile(
                _ptr(sm[row:]), _ptr(ex), _ptr(rowptr[row:]), _ptr(ecol), _ptr(ev),
                _ptr(out), count, cols, lut_lo, lut_hi, row * cols, is_bf16,
                need // 1024 if native else 0, st)
        else:
            fn = lib.unpack_bf16_u16 if is_bf16 else lib.unpack_h16
            fn(_ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev),
               _ptr(out), rows, cols, lut_lo, lut_hi, st)

    kt_lend = _kt_lend_mod()
    if kt_lend is not None and kt_lend.phase() == "prefill":
        # Only allocate the reusable weight-unpack scratch inside kt_lend.scratch_region().
        # Never run F.linear/cuBLAS inside scratch_region(): PyTorch caches cuBLAS workspaces
        # per device and pausing TAG_SCRATCH on to-decode would unmap that workspace.
        if rows > 32768:
            out = torch.empty((m, rows), dtype=x2.dtype, device=dev)
            chunk_r = 16384
            with kt_lend.scratch_region():
                w_flat = _get_lend_scratch(dev, chunk_r * cols, x2.dtype)
            for r0 in range(0, rows, chunk_r):
                r1 = min(rows, r0 + chunk_r)
                nr = r1 - r0
                w_slice = w_flat[: nr * cols].view(nr, cols)
                unpack_into(w_slice, r0)
                b_slice = bias[r0:r1] if bias is not None else None
                out[:, r0:r1].copy_(F.linear(x2, w_slice, b_slice))
        else:
            with kt_lend.scratch_region():
                w_flat = _get_lend_scratch(dev, need, x2.dtype)
            w = w_flat[:need].view(rows, cols)
            unpack_into(w)
            out = F.linear(x2, w, bias)
    else:
        # Cap temporary unpacked weight buffer to <= 16 MiB via row-tiling so tight-VRAM
        # regimes (e.g. 16 GiB cards with BF16 KV) never spike 100+ MiB on wide projections.
        max_tile_bytes = int(os.environ.get("YUZURI_P12_TILE_MB", "16") or 16) * 1024 * 1024
        if rows * cols * 2 > max_tile_bytes:
            out = torch.empty((m, rows), dtype=x2.dtype, device=dev)
            chunk_r = max(256, min(rows, ((max_tile_bytes // max(cols * 2, 1)) // 128) * 128 or 256))
            w_buf = torch.empty((chunk_r, cols), dtype=x2.dtype, device=dev)
            for r0 in range(0, rows, chunk_r):
                r1 = min(rows, r0 + chunk_r)
                nr = r1 - r0
                w_slice = w_buf[:nr]
                unpack_into(w_slice, r0)
                b_slice = bias[r0:r1] if bias is not None else None
                out[:, r0:r1].copy_(F.linear(x2, w_slice, b_slice))
            del w_buf
        else:
            w = torch.empty((rows, cols), dtype=x2.dtype, device=dev)
            unpack_into(w)
            out = F.linear(x2, w, bias)
            del w
    return out.reshape(*orig_shape[:-1], rows)


def pack_moe_bf16_gpu(w_3d: torch.Tensor, chunk_experts: int = 32) -> Dict[str, object]:
    """Bit-exact per-expert GPU P11B packing for [E, R, C] BF16 MoE weights."""
    assert w_3d.dim() == 3 and w_3d.dtype == torch.bfloat16, f"expected 3D bf16, got {w_3d.shape} {w_3d.dtype}"
    E, R, C = w_3d.shape
    assert C % 2 == 0, f"C must be even, got {C}"
    dev = w_3d.device if w_3d.is_cuda else torch.device("cuda", torch.cuda.current_device())
    sm_all = torch.empty((E, R, C), dtype=torch.uint8, device=dev)
    bases = torch.zeros((E, 16), dtype=torch.uint8, device=dev)
    row_counts = torch.zeros(E * R, dtype=torch.int32, device=dev)
    ecol_parts = []
    ev_parts = []
    n_esc = 0

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        wc = w_3d[e0:e1].to(dev) if not w_3d.is_cuda else w_3d[e0:e1]
        for ei in range(e1 - e0):
            e_idx = e0 + ei
            w = wc[ei]
            u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            exp = (u >> 7) & 0xFF
            nz_mask = (u != 0) & (u != 0x8000)
            exp_nz = exp[nz_mask]
            h = torch.bincount(exp_nz, minlength=256).double() if exp_nz.numel() > 0 else torch.zeros(256, dtype=torch.float64, device=dev)
            bases[e_idx, :15] = h.topk(15).indices
            esc = (_inverse_lut(bases[e_idx])[exp] == 15) | ~nz_mask
            sm = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
            sm = torch.where(esc, torch.zeros_like(sm), sm)
            sm_all[e_idx].copy_(sm)
            nz = esc & (u != 0) & (u != 0x8000)
            idx = nz.nonzero(as_tuple=False)
            if idx.numel() > 0:
                rows_nz, cols_nz = idx[:, 0], idx[:, 1]
                row_counts[e_idx * R : (e_idx + 1) * R] = torch.bincount(rows_nz, minlength=R).to(torch.int32)
                ebits = u[rows_nz, cols_nz].to(torch.int16)
                ecol_parts.append(cols_nz.to(torch.int32))
                ev_parts.append(ebits.view(torch.bfloat16).float())
            n_esc += int(esc.sum().item())
        if not w_3d.is_cuda:
            del wc

    rowptr = torch.zeros(E * R + 1, dtype=torch.int32, device=dev)
    rowptr[1:] = row_counts.cumsum(0).to(torch.int32)
    if ecol_parts:
        ecol = torch.cat(ecol_parts, dim=0).contiguous()
        ev = torch.cat(ev_parts, dim=0).contiguous()
    else:
        ecol = torch.empty(0, dtype=torch.int32, device=dev)
        ev = torch.empty(0, dtype=torch.float32, device=dev)
    return dict(
        sm=sm_all,
        ex=_split_ex(w_3d, _inverse_lut(bases), dev, chunk_experts * R * C),
        rowptr=rowptr,
        ecol=ecol,
        ev=ev,
        bases=bases,
        n_esc=n_esc,
    )


def moe_forward(
    w13_sm: torch.Tensor,
    w13_ex: torch.Tensor,
    w13_rowptr: torch.Tensor,
    w13_ecol: torch.Tensor,
    w13_ev: torch.Tensor,
    w13_bases: torch.Tensor,
    w2_sm: torch.Tensor,
    w2_ex: torch.Tensor,
    w2_rowptr: torch.Tensor,
    w2_ecol: torch.Tensor,
    w2_ev: torch.Tensor,
    w2_bases: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act_type: int = 1,
) -> torch.Tensor:
    """Forward pass for p12-packed BF16 MoE weights (act_type: 0=GeGLU_tanh, 1=SwiGLU)."""
    M, H = x.shape
    E, two_I, _ = w13_sm.shape
    I = two_I // 2
    K = topk_ids.shape[1]
    dev = x.device
    lib = _lib()
    st = _stream(dev)
    is_bf16 = x.dtype == torch.bfloat16

    x_c = x.contiguous()
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()

    if M <= 16:
        mid = torch.empty((M * K, I), dtype=x.dtype, device=dev)
        out = torch.empty((M, H), dtype=x.dtype, device=dev)
        fn = lib.p11b_moe_fwd_bf16 if is_bf16 else lib.p11b_moe_fwd_h16
        fn(
            _ptr(w13_sm), _ptr(w13_ex), _ptr(w13_rowptr), _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_bases),
            _ptr(w2_sm), _ptr(w2_ex), _ptr(w2_rowptr), _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_bases),
            _ptr(x_c), _ptr(ids_i32), _ptr(w_f32), _ptr(mid), _ptr(out),
            M, E, H, I, K, act_type, st,
        )
        return out

    # Prefill (M > 16): argsort + bincount + chunked range unpack (<= 24 MiB scratch) + batched matmul
    out = torch.zeros((M, H), dtype=torch.float32, device=dev)
    flat_ids = ids_i32.reshape(-1)
    flat_w = w_f32.reshape(-1)
    valid = (flat_ids >= 0) & (flat_ids < E)
    safe_ids = torch.where(valid, flat_ids, torch.full_like(flat_ids, E))
    order = torch.argsort(safe_ids, stable=False)
    counts = torch.bincount(safe_ids, minlength=E + 1)[:E]
    counts_cpu = counts.tolist()
    offsets_cpu = [0] * (E + 1)
    acc = 0
    for e_i in range(E):
        acc += counts_cpu[e_i]
        offsets_cpu[e_i + 1] = acc

    tok_idx = (order // K).to(torch.int64)
    sorted_x = x_c.index_select(0, tok_idx)
    sorted_w = flat_w.index_select(0, order)

    per_e_bytes = (two_I * H + H * I) * 2
    chunk_e = max(1, min(E, (24 * 1024 * 1024) // max(per_e_bytes, 1)))
    unpack_fn = lib.p11b_moe_unpack_range_bf16 if is_bf16 else lib.p11b_moe_unpack_range_h16

    kt_lend = _kt_lend_mod()
    use_lend_scratch = kt_lend is not None and kt_lend.phase() == "prefill"

    n_w13 = chunk_e * two_I * H
    n_w2 = chunk_e * H * I
    if use_lend_scratch:
        with kt_lend.scratch_region():
            flat = _get_lend_scratch(dev, n_w13 + n_w2, x.dtype)
        w13_buf = flat[:n_w13].view(chunk_e, two_I, H)
        w2_buf = flat[n_w13 : n_w13 + n_w2].view(chunk_e, H, I)
    else:
        w13_buf = torch.empty((chunk_e, two_I, H), dtype=x.dtype, device=dev)
        w2_buf = torch.empty((chunk_e, H, I), dtype=x.dtype, device=dev)

    for e0 in range(0, E, chunk_e):
        n_e = min(chunk_e, E - e0)
        if offsets_cpu[e0 + n_e] == offsets_cpu[e0]:
            continue
        unpack_fn(
            _ptr(w13_sm), _ptr(w13_ex), _ptr(w13_rowptr), _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_bases),
            _ptr(w13_buf), e0, n_e, two_I, H, st,
        )
        unpack_fn(
            _ptr(w2_sm), _ptr(w2_ex), _ptr(w2_rowptr), _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_bases),
            _ptr(w2_buf), e0, n_e, H, I, st,
        )
        for local_e in range(n_e):
            e_id = e0 + local_e
            s_off = offsets_cpu[e_id]
            e_off = offsets_cpu[e_id + 1]
            if s_off == e_off:
                continue
            xe = sorted_x[s_off:e_off]
            gu = F.linear(xe, w13_buf[local_e])
            g, u_part = gu.chunk(2, dim=-1)
            if act_type == 1:
                h = F.silu(g) * u_part
            else:
                h = F.gelu(g, approximate="tanh") * u_part
            ye = F.linear(h, w2_buf[local_e]).float()
            ye.mul_(sorted_w[s_off:e_off].unsqueeze(-1))
            out.index_add_(0, tok_idx[s_off:e_off], ye)

    return out.to(x.dtype)



def hot_slot_layout(two_I: int, H: int, I: int) -> Tuple[int, int, int, int, int, int]:
    """Return (slot_stride, off_w13_ex, off_w2_sm, off_w2_ex, off_w13_rowspan, off_w2_rowspan)."""
    def _a16(n: int) -> int:
        return (n + 15) & ~15
    w13_sm_b = _a16(two_I * H)
    w13_ex_b = _a16(two_I * (H // 2))
    w2_sm_b = _a16(H * I)
    w2_ex_b = _a16(H * (I // 2))
    w13_rs_b = _a16(two_I * 8)
    w2_rs_b = _a16(H * 8)
    off_w13_ex = w13_sm_b
    off_w2_sm = off_w13_ex + w13_ex_b
    off_w2_ex = off_w2_sm + w2_sm_b
    off_w13_rowspan = off_w2_ex + w2_ex_b
    off_w2_rowspan = off_w13_rowspan + w13_rs_b
    slot_stride = off_w2_rowspan + w2_rs_b
    return slot_stride, off_w13_ex, off_w2_sm, off_w2_ex, off_w13_rowspan, off_w2_rowspan


def pack_hot_slot_bf16_async(
    w13: torch.Tensor,
    w2: torch.Tensor,
    dst_blob: torch.Tensor,
    out_base_w13: torch.Tensor,
    out_base_w2: torch.Tensor,
    esc_ring: Optional[torch.Tensor],
    esc_cursor: Optional[torch.Tensor],
    layout: Tuple[int, int, int, int, int, int],
) -> None:
    """Zero-host-sync GPU p12 packer for one BF16 expert into dst_blob + esc_ring.
    When esc_ring is None, packs sm/ex only without touching any escape ring (safe for non-slot verification)."""
    two_I, H = w13.shape
    I = w2.shape[1]
    _, off_w13_ex, off_w2_sm, off_w2_ex, off_w13_rs, off_w2_rs = layout
    ring_ptr = _ptr(esc_ring) if esc_ring is not None else ctypes.c_void_p(0)
    cur_ptr = _ptr(esc_cursor) if esc_cursor is not None else ctypes.c_void_p(0)
    ring_cap = int(esc_ring.numel()) if esc_ring is not None else 0
    _lib().p12_pack_hot_slot_bf16_async(
        _ptr(w13), _ptr(w2), _ptr(dst_blob),
        _ptr(out_base_w13), _ptr(out_base_w2),
        ring_ptr, cur_ptr, ring_cap,
        int(off_w13_ex), int(off_w2_sm), int(off_w2_ex), int(off_w13_rs), int(off_w2_rs),
        two_I, H, I, _stream(dst_blob.device),
    )


def compact_esc_ring(
    blob: torch.Tensor,
    layout: Tuple[int, int, int, int, int, int],
    two_I: int,
    H: int,
    k_active: int,
    esc_ring: torch.Tensor,
    tmp_ring: torch.Tensor,
    esc_cursor: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
) -> None:
    """Compact esc_ring atomically via tmp_ring to retain only live escapes of active slots (held >= 0)."""
    slot_stride, _, _, _, off_w13_rs, off_w2_rs = layout
    mask_ptr = _ptr(active_mask) if active_mask is not None else ctypes.c_void_p(0)
    _lib().p12_compact_esc_ring_bf16(
        _ptr(blob), mask_ptr, int(slot_stride), int(off_w13_rs), int(off_w2_rs),
        int(two_I), int(H), int(k_active),
        _ptr(esc_ring), _ptr(tmp_ring), _ptr(esc_cursor), int(esc_ring.numel()),
        _stream(blob.device),
    )


def moe_hot_forward(
    blob: torch.Tensor,
    bases: torch.Tensor,
    esc_ring: torch.Tensor,
    layout: Tuple[int, int, int, int, int, int],
    H: int,
    I: int,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act_type: int = 1,
) -> torch.Tensor:
    """CUDA-graph-safe forward pass for p12 hot-lend BF16 MoE slots."""
    M = x.shape[0]
    E = blob.shape[0]
    K = topk_ids.shape[1]
    dev = x.device
    slot_stride, off_w13_ex, off_w2_sm, off_w2_ex, off_w13_rs, off_w2_rs = layout

    x_c = x.contiguous()
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()
    mid = torch.empty((M * K, I), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

    _lib().p12_moe_hot_fwd_bf16(
        _ptr(blob), _ptr(bases), _ptr(esc_ring),
        int(slot_stride), int(off_w13_ex), int(off_w2_sm), int(off_w2_ex), int(off_w13_rs), int(off_w2_rs),
        _ptr(x_c), _ptr(ids_i32), _ptr(w_f32),
        _ptr(mid), _ptr(out),
        M, E, H, I, K, act_type, _stream(dev),
    )
    return out


def arena_p12_available() -> bool:
    try:
        lib = _lib()
    except Exception:
        return False
    return hasattr(lib, "p12_unpack_arena_mat_bf16")


def unpack_arena_mat_bf16(
    src_raw: torch.Tensor,
    dst_bf16: torch.Tensor,
    n: int,
    src_exp_stride: int,
    dst_exp_stride: int,
    dst_row_stride: int,
    src_row_start: int,
    dst_row_start: int,
    copy_rows: int,
    src_col_start: int,
    dst_col_start: int,
    copy_cols: int,
    src_cols: int,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Unpack n experts from kt-kernel P12B arena slice into BF16 destination."""
    st = ctypes.c_void_p(stream.cuda_stream) if stream is not None else _stream(dst_bf16.device)
    _lib().p12_unpack_arena_mat_bf16(
        _ptr(src_raw), _ptr(dst_bf16), int(n),
        int(src_exp_stride), int(dst_exp_stride),
        int(dst_row_stride), int(src_row_start), int(dst_row_start), int(copy_rows),
        int(src_col_start), int(dst_col_start), int(copy_cols), int(src_cols),
        st,
    )
