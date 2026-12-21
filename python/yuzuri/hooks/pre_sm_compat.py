"""Pre-SM90 GPU compatibility hooks for DeepSeek-V4 sparse attention and bf16 GEMM.

Consolidates four architecture-gated compatibility patches (each stays idle on newer cards):
  - SM < 8.0: bf16-in / fp32-out GEMM fallback on fp32 operands (`bf16_fp32.py`)
  - SM < 8.0: fused sparse MLA decode e4m3 byte decode + ieee fp32 dot (`triton_mla_kernels_decode_fused.py`)
  - SM < 8.9: integer e4m3 scale rounding for compressed KV (`fp4_rope_fake_quant.py`)
  - SM 8.9 / 7.5: Triton dual-scope sparse attention (`deepseek_v4_backend.py`)
"""
from yuzuri._finder import after_import
from yuzuri.hooks._seam import define, rewrite, wrap

REPLACES = [
    "kernels/ops/gemm/bf16_fp32.py",
    "kernels/ops/attention/dsv4/triton_sparse_decode/triton_mla_kernels_decode_fused.py",
    "kernels/ops/attention/dsv4/fp4_rope_fake_quant.py",
    "srt/layers/attention/deepseek_v4_backend.py",
]

_SPARSE_DECODE_HELPERS = '''@triton.jit
def _kv_fp8(x_u8):
    """e4m3 bytes as float32 values."""
    x = x_u8.to(tl.int32)
    e = (x >> 3) & 0xF
    m = x & 7
    normal = (((x >> 7) << 31) | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    sub = m.to(tl.float32) * 0.001953125
    sub = tl.where((x >> 7) != 0, -sub, sub)
    return tl.where(e == 0, sub, normal)


@triton.jit
def _kdot(a, b):
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
'''

_E4M3_ROUND = '''@triton.jit
def _round_e4m3(x):
    """A positive float32 in [2^-9, 448] rounded to the nearest e4m3 value (ties to even), as a float32."""
    e = tl.maximum(((x.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127, -6)
    q = ((e + 124) << 23).to(tl.float32, bitcast=True)  # 2^(e - 3), the e4m3 spacing at x
    return tl.minimum(libdevice.rint(x / q) * q, 448.0)
'''

_SM90_CARDS = ((8, 9), (7, 5))
_SM89_ATTN = '''        if True:
            from sglang.kernels.ops.attention.sm89_dual_scope import flash_mla_sparse_sm89

            o = flash_mla_sparse_sm89(
                q=q,
                k_cache=swa_k_cache,
                indices=swa_page_indices,
                topk_length=swa_topk_lengths,
                attn_sink=attn_sink,
                head_dim_v=self.head_dim_v,
                softmax_scale=self.softmax_scale,
                extra_k_cache=extra_k_cache,
                extra_indices=extra_indices,
                extra_topk_length=extra_topk_lengths,
            )
        elif get_platform().is_sm120:
'''


def _cuda_cap_lt(major: int, minor: int) -> bool:
    import torch

    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() < (major, minor)
    )


def _install_bf16_gemm(m):
    import torch

    if not _cuda_cap_lt(8, 0):
        return

    def make(orig):
        def linear_bf16_fp32(x, y, *, hpc_kernel_min_m=None):
            return torch.nn.functional.linear(x.float(), y.float())

        return linear_bf16_fp32

    wrap(m, "linear_bf16_fp32", ["x", "y", "hpc_kernel_min_m"], make)


def _install_sparse_decode(m, force=False):
    if not force and not _cuda_cap_lt(8, 0):
        return
    define(m, _SPARSE_DECODE_HELPERS, "triton_mla_kernels_decode_fused._kv_fp8, _kdot")
    edits = [(f"nope_uint8_{i}.to(_KV_FP8_TY, bitcast=True)", f"_kv_fp8(nope_uint8_{i})") for i in range(7)]
    edits += [(f"tl.dot(q_{i}, tl.trans(kv_{i}))", f"_kdot(q_{i}, tl.trans(kv_{i}))") for i in range(8)]
    edits += [(f"tl.dot(p_bf16, kv_{i})", f"_kdot(p_bf16, kv_{i})") for i in range(8)]
    rewrite(m, "_process_kv_block_aggressive", edits, adds=("_kv_fp8", "_kdot"))


def _install_e4m3_round(m, force=False):
    if not force and not _cuda_cap_lt(8, 9):
        return
    define(m, _E4M3_ROUND, "fp4_rope_fake_quant._round_e4m3")
    rewrite(m, "rope_tail_fake_quant_fp4_row",
            [("scale = scale.to(tl.float8e4nv).to(tl.float32)", "scale = _round_e4m3(scale)")])


def _install_sparse_attention(m, force=False):
    if not force and not (m._is_cuda and m.get_platform().device_capability in _SM90_CARDS):
        return

    def make(orig):
        def _create_flashmla_metadata():
            return None

        return _create_flashmla_metadata

    wrap(m, "_create_flashmla_metadata", [], make, adds=("sm89",), needs=("get_mla_metadata",))
    B = m.DeepseekV4AttnBackend
    rewrite(B, "_use_sparse_prefill",
            [("and not get_platform().is_sm120\n", "and not get_platform().is_sm120\n        and False\n")],
            adds=("sm89",))
    rewrite(B, "_forward_attention", [("        if get_platform().is_sm120:\n", _SM89_ATTN)], adds=("sm89",))


after_import("sglang.kernels.ops.gemm.bf16_fp32", _install_bf16_gemm)
after_import("sglang.kernels.ops.attention.dsv4.triton_sparse_decode.triton_mla_kernels_decode_fused", _install_sparse_decode)
after_import("sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant", _install_e4m3_round)
after_import("sglang.srt.layers.attention.deepseek_v4_backend", _install_sparse_attention)
