"""Decode-specialized GEMV for mHC (manifold-constrained hyper-connections) stats + Sinkhorn.

SGLang's hc_mix_stats_sinkhorn launches _hc_mix_stats_partial_kernel with tl.dot and
BLOCK_M >= 16 (and BLOCK_K = 32 on SM120), which pads M=1..4 decode batches to 16 rows
and under-utilizes the GPU (~1.67 ms/tok on RTX 5070 Ti across 80 calls).

For small decode batches (1 <= M <= 4, K divisible by 4096), this hook replaces the
partial reduction with a coalesced split-K vector dot kernel (grid = (MIX, 4, M)) and
feeds SGLang's own _hc_mix_reduce_sinkhorn_kernel with NUM_SLICES=4, matching the
reference within float32 rounding (~1e-6) while cutting mHC decode time by ~3x.

Set KT_MHC_DECODE=0 to disable.
"""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = []

_ENABLED = os.environ.get("KT_MHC_DECODE", "1") != "0"
_KERNEL = None


def _get_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _hc_mix_decode_partial_kernel(
        x_ptr,
        w_ptr,
        part_mix_ptr,
        part_sq_ptr,
        x_stride0,
        w_stride0,
        M,
        K: tl.constexpr,
        MIX: tl.constexpr,
        NUM_SLICES: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        sl = tl.program_id(1)
        m_idx = tl.program_id(2)
        k_per_slice: tl.constexpr = K // NUM_SLICES
        k_start = sl * k_per_slice
        x_base = x_ptr + m_idx * x_stride0 + k_start
        w_base = w_ptr + row * w_stride0 + k_start
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        sq = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for off in range(0, k_per_slice, BLOCK_K):
            idx = off + tl.arange(0, BLOCK_K)
            x = tl.load(x_base + idx).to(tl.float32)
            w = tl.load(w_base + idx)
            acc += x * w
            if row == 0:
                sq += x * x
        tl.store(part_mix_ptr + (sl * M + m_idx) * MIX + row, tl.sum(acc, axis=0))
        if row == 0:
            tl.store(part_sq_ptr + sl * M + m_idx, tl.sum(sq, axis=0))

    _KERNEL = _hc_mix_decode_partial_kernel
    return _KERNEL


def _install(mod):
    if not _ENABLED or getattr(mod, "_is_hip", False):
        return
    if not hasattr(mod, "hc_mix_stats_sinkhorn") or not hasattr(mod, "_hc_mix_reduce_sinkhorn_kernel"):
        return

    import torch

    reduce_kernel = mod._hc_mix_reduce_sinkhorn_kernel
    reduce_extra = (
        {"part_mix_residual_ptr": None}
        if "part_mix_residual_ptr" in getattr(reduce_kernel, "arg_names", ())
        else {}
    )

    def make(orig):
        def hc_mix_stats_sinkhorn(
            x_flat: torch.Tensor,
            hc_fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
            hc_mult: int,
            sinkhorn_iters: int,
            rms_eps: float,
            hc_eps: float,
        ):
            m, k = x_flat.shape
            if (
                not x_flat.is_cuda
                or m <= 0
                or m > 4
                or k % 4096 != 0
                or x_flat.stride(1) != 1
                or hc_fn.stride(1) != 1
                or hc_fn.dtype != torch.float32
            ):
                return orig(x_flat, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps)

            mix = hc_fn.shape[0]
            if mix != (2 + hc_mult) * hc_mult or hc_fn.shape[1] != k:
                return orig(x_flat, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps)

            dev = x_flat.device
            num_slices = 4
            pre = torch.empty((m, hc_mult), dtype=torch.float32, device=dev)
            post = torch.empty((m, hc_mult), dtype=torch.float32, device=dev)
            comb = torch.empty((m, hc_mult, hc_mult), dtype=torch.float32, device=dev)
            part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
            part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)

            _get_kernel()[(mix, num_slices, m)](
                x_flat,
                hc_fn,
                part_mix,
                part_sq,
                x_flat.stride(0),
                hc_fn.stride(0),
                m,
                K=k,
                MIX=mix,
                NUM_SLICES=num_slices,
                BLOCK_K=1024,
                num_warps=8,
            )
            sc = hc_scale if (hc_scale.dtype == torch.float32 and hc_scale.is_contiguous()) else hc_scale.float().contiguous()
            bs = hc_base if (hc_base.dtype == torch.float32 and hc_base.is_contiguous()) else hc_base.float().contiguous()
            reduce_kernel[(m,)](
                part_mix,
                part_sq,
                sc,
                bs,
                pre,
                post,
                comb,
                m,
                1.0 / k,
                rms_eps,
                MIX=mix,
                HC=hc_mult,
                NUM_SLICES=num_slices,
                ITERS=sinkhorn_iters,
                EPS=hc_eps,
                **reduce_extra,
                num_warps=1,
            )
            return pre, post, comb

        return hc_mix_stats_sinkhorn

    wrap(
        mod,
        "hc_mix_stats_sinkhorn",
        ("x_flat", "hc_fn", "hc_scale", "hc_base", "hc_mult", "sinkhorn_iters", "rms_eps", "hc_eps"),
        make,
    )


after_import("sglang.kernels.ops.layernorm.mhc", _install)
