// Vectorized p12_v2.cu: 128-bit coalesced unpack_h16 and float4-vectorized gemv_p12 for SM70.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float reduce_block(float acc, float* sh) {
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) sh[w] = acc;
  __syncthreads();
  float t = 0.f;
  if (threadIdx.x == 0) {
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; i++) t += sh[i];
  }
  return t;
}

__device__ __forceinline__ float decode_p12(uint32_t b, uint32_t code, uint32_t base) {
  uint32_t bits = ((b & 0x80u) << 24) | ((base + code) << 23) | ((b & 0x7Fu) << 16);
  return code == 15u ? 0.f : __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t decode_p12_u16(uint32_t b, uint32_t code, uint32_t base) {
  uint32_t bits = ((b & 0x80u) << 8) | ((base + code) << 7) | (b & 0x7Fu);
  return code == 15u ? (uint16_t)0 : (uint16_t)bits;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__global__ void k_gemv_p12(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                           const int* __restrict__ rowptr, const int* __restrict__ ecol,
                           const float* __restrict__ eval, const float* __restrict__ x,
                           float* __restrict__ y, int cols, uint32_t base) {
  __shared__ float sh[32];
  int r = blockIdx.x;
  const uint32_t* a = (const uint32_t*)(sm + (size_t)r * cols);
  const uint16_t* e = (const uint16_t*)(ex + (size_t)r * (cols >> 1));
  const float4* x4 = (const float4*)x;
  float acc = 0.f;
  for (int q = threadIdx.x; q < (cols >> 2); q += blockDim.x) {
    uint32_t v = __ldg(a + q);
    uint32_t c = __ldg(e + q);
    float4 xv = __ldg(x4 + q);
    acc = fmaf(decode_p12(v & 0xFFu, c & 0xFu, base), xv.x, acc);
    acc = fmaf(decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base), xv.y, acc);
    acc = fmaf(decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base), xv.z, acc);
    acc = fmaf(decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base), xv.w, acc);
  }
  float t = reduce_block(acc, sh);
  if (threadIdx.x == 0) {
    for (int i = rowptr[r]; i < rowptr[r + 1]; i++) t = fmaf(eval[i], x[ecol[i]], t);
    y[r] = t;
  }
}

__global__ void k_unpack_h16_vec16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                   __half* __restrict__ out, size_t n16, uint32_t base) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n16) return;
  uint4 v4 = __ldg(((const uint4*)sm) + q);
  uint2 c2 = __ldg(((const uint2*)ex) + q);
  uint32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
  uint32_t cs[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
  __half2 h[8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    uint32_t v = vs[j], c = cs[j];
    float f0 = decode_p12(v & 0xFFu, c & 0xFu, base);
    float f1 = decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base);
    float f2 = decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base);
    float f3 = decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base);
    h[2 * j] = __floats2half2_rn(f0, f1);
    h[2 * j + 1] = __floats2half2_rn(f2, f3);
  }
  uint4* o4 = (uint4*)out;
  o4[2 * q] = *reinterpret_cast<uint4*>(&h[0]);
  o4[2 * q + 1] = *reinterpret_cast<uint4*>(&h[4]);
}

__global__ void k_unpack_h16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                             __half* __restrict__ out, size_t n4, uint32_t base) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  uint32_t v = ((const uint32_t*)sm)[q];
  uint32_t c = ((const uint16_t*)ex)[q];
  __half2 h0 = __floats2half2_rn(decode_p12(v & 0xFFu, c & 0xFu, base),
                                 decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base));
  __half2 h1 = __floats2half2_rn(decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base),
                                 decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base));
  ((uint2*)out)[q] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

__global__ void k_esc_h16(const int* __restrict__ rowptr, const int* __restrict__ ecol,
                          const float* __restrict__ eval, __half* __restrict__ out, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  for (int i = rowptr[r]; i < rowptr[r + 1]; i++) out[(size_t)r * cols + ecol[i]] = __float2half(eval[i]);
}

// Warp-per-row, 128-bit coalesced, direct FP16 I/O (FP32 accumulate), batched M=1..4 GEMV.
// Zero shared memory, zero __syncthreads(), single HBM2 pass over 12-bit weights for all M rows.
template <int M_BATCH>
__global__ void k_gemv_p12_h16_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    uint32_t base
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  for (int q = lane; q < n16; q += 32) {
    uint4 v4 = __ldg(a16 + q);
    uint2 c2 = __ldg(e16 + q);
    const uint32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
    const uint32_t cs[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = vs[j], c = cs[j];
      const float w0 = decode_p12(v & 0xFFu, c & 0xFu, base);
      const float w1 = decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base);
      const float w2 = decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base);
      const float w3 = decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base);
      const int col4 = (q << 2) + j;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint2* xm = reinterpret_cast<const uint2*>(x + (size_t)m * cols);
        uint2 xv = __ldg(xm + col4);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        float a = acc[m];
        a = fmaf(w0, f0.x, a);
        a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a);
        a = fmaf(w3, f1.y, a);
        acc[m] = a;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
    if (rowptr != nullptr) {
      const int es = rowptr[r], ee = rowptr[r + 1];
      if (es < ee) {
        const __half* xm = x + (size_t)m * cols;
        for (int i = es + lane; i < ee; i += 32) {
          t = fmaf(eval[i], __half2float(xm[ecol[i]]), t);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

template <int M_BATCH>
__global__ void k_gemv_p12_h16_vec4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    uint32_t base
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n4 = cols >> 2;
  const uint32_t* a4 = reinterpret_cast<const uint32_t*>(sm + (size_t)r * cols);
  const uint16_t* e4 = reinterpret_cast<const uint16_t*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  for (int q = lane; q < n4; q += 32) {
    uint32_t v = __ldg(a4 + q);
    uint32_t c = __ldg(e4 + q);
    float w0 = decode_p12(v & 0xFFu, c & 0xFu, base);
    float w1 = decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base);
    float w2 = decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base);
    float w3 = decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint2* xm = reinterpret_cast<const uint2*>(x + (size_t)m * cols);
      uint2 xv = __ldg(xm + q);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      float a = acc[m];
      a = fmaf(w0, f0.x, a);
      a = fmaf(w1, f0.y, a);
      a = fmaf(w2, f1.x, a);
      a = fmaf(w3, f1.y, a);
      acc[m] = a;
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
    if (rowptr != nullptr) {
      const int es = rowptr[r], ee = rowptr[r + 1];
      if (es < ee) {
        const __half* xm = x + (size_t)m * cols;
        for (int i = es + lane; i < ee; i += 32) {
          t = fmaf(eval[i], __half2float(xm[ecol[i]]), t);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

// Half-warp (16 threads/row, 8 rows/block) M=1 GEMV for medium row counts (e.g. R=5376)
// where 1-warp/row leaves a tail wave on 80-SM V100.
__global__ void k_gemv_p12_h16_vec16_hw(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    uint32_t base
) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint2* x2 = reinterpret_cast<const uint2*>(x);

  float acc = 0.f;
  for (int q = lane; q < n16; q += 16) {
    uint4 v4 = __ldg(a16 + q);
    uint2 c2 = __ldg(e16 + q);
    const uint32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
    const uint32_t cs[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = vs[j], c = cs[j];
      uint2 xv = __ldg(x2 + (q << 2) + j);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      acc = fmaf(decode_p12(v & 0xFFu, c & 0xFu, base), f0.x, acc);
      acc = fmaf(decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base), f0.y, acc);
      acc = fmaf(decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base), f1.x, acc);
      acc = fmaf(decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base), f1.y, acc);
    }
  }
  if (rowptr != nullptr) {
    const int es = rowptr[r], ee = rowptr[r + 1];
    for (int i = es + lane; i < ee; i += 16) {
      acc = fmaf(eval[i], __half2float(x[ecol[i]]), acc);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o, 16);
  }
  if (lane == 0) {
    y[r] = __float2half(acc);
  }
}

// Fused M=1 gate_up_proj + GeGLU / SwiGLU: reads x ONCE for paired (gate[r], up[r]) rows,
// eliminates the intermediate [1, 2*H] buffer and 60 separate activation kernel launches.
// act_type: 0 = gelu_pytorch_tanh (Gemma 4), 1 = silu (Qwen / Llama).
__global__ void k_gemv_p12_h16_act_hw(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    uint32_t base,
    int act_type
) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;

  const int n16 = cols >> 4;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));
  const uint2* x2 = reinterpret_cast<const uint2*>(x);

  float acc_g = 0.f, acc_u = 0.f;
  for (int q = lane; q < n16; q += 16) {
    uint4 vg = __ldg(ag + q);
    uint2 cg = __ldg(eg + q);
    uint4 vu = __ldg(au + q);
    uint2 cu = __ldg(eu + q);
    const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint2 xv = __ldg(x2 + (q << 2) + j);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      uint32_t v = vgs[j], c = cgs[j];
      acc_g = fmaf(decode_p12(v & 0xFFu, c & 0xFu, base), f0.x, acc_g);
      acc_g = fmaf(decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base), f0.y, acc_g);
      acc_g = fmaf(decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base), f1.x, acc_g);
      acc_g = fmaf(decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base), f1.y, acc_g);
      uint32_t u = vus[j], d = cus[j];
      acc_u = fmaf(decode_p12(u & 0xFFu, d & 0xFu, base), f0.x, acc_u);
      acc_u = fmaf(decode_p12((u >> 8) & 0xFFu, (d >> 4) & 0xFu, base), f0.y, acc_u);
      acc_u = fmaf(decode_p12((u >> 16) & 0xFFu, (d >> 8) & 0xFu, base), f1.x, acc_u);
      acc_u = fmaf(decode_p12((u >> 24) & 0xFFu, (d >> 12) & 0xFu, base), f1.y, acc_u);
    }
  }
  if (rowptr != nullptr) {
    const int esg = rowptr[r], eeg = rowptr[r + 1];
    for (int i = esg + lane; i < eeg; i += 16) {
      acc_g = fmaf(eval[i], __half2float(x[ecol[i]]), acc_g);
    }
    const int esu = rowptr[r_up], eeu = rowptr[r_up + 1];
    for (int i = esu + lane; i < eeu; i += 16) {
      acc_u = fmaf(eval[i], __half2float(x[ecol[i]]), acc_u);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, 16);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, 16);
  }
  if (lane == 0) {
    float act;
    if (act_type == 0) {
      // gelu_pytorch_tanh: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
      float g3 = acc_g * acc_g * acc_g;
      act = 0.5f * acc_g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, acc_g)));
    } else {
      // silu: g / (1 + exp(-g))
      act = acc_g / (1.0f + __expf(-acc_g));
    }
    y[r] = __float2half(act * acc_u);
  }
}

// Warp-per-row (32 threads/row, 4 rows/block) 128-bit coalesced M=1 FP16 GEMV (FP32 accumulate).
// Used for large tied FP16 lm_head (e.g. 65536x5376) where WMMA pads M=1 to M=8.
__global__ void k_gemv_f16_vec8(
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;
  const int n8 = cols >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + (size_t)r * cols);
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  float acc = 0.0f;
  for (int q = lane; q < n8; q += 32) {
    uint4 wv = __ldg(w8 + q);
    uint4 xv = __ldg(x8 + q);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(wh[j]);
      float2 xf = __half22float2(xh[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  if (lane == 0) {
    y[r] = __float2half(acc);
  }
}

// 32-lane warp-per-pair variant of fused gate_up + GeGLU/SwiGLU (4 pairs/block).
__global__ void k_gemv_p12_h16_act_w(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    uint32_t base,
    int act_type
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;

  const int n16 = cols >> 4;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));
  const uint2* x2 = reinterpret_cast<const uint2*>(x);

  float acc_g = 0.f, acc_u = 0.f;
  for (int q = lane; q < n16; q += 32) {
    uint4 vg = __ldg(ag + q);
    uint2 cg = __ldg(eg + q);
    uint4 vu = __ldg(au + q);
    uint2 cu = __ldg(eu + q);
    const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint2 xv = __ldg(x2 + (q << 2) + j);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      uint32_t v = vgs[j], c = cgs[j];
      acc_g = fmaf(decode_p12(v & 0xFFu, c & 0xFu, base), f0.x, acc_g);
      acc_g = fmaf(decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base), f0.y, acc_g);
      acc_g = fmaf(decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base), f1.x, acc_g);
      acc_g = fmaf(decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base), f1.y, acc_g);
      uint32_t u = vus[j], d = cus[j];
      acc_u = fmaf(decode_p12(u & 0xFFu, d & 0xFu, base), f0.x, acc_u);
      acc_u = fmaf(decode_p12((u >> 8) & 0xFFu, (d >> 4) & 0xFu, base), f0.y, acc_u);
      acc_u = fmaf(decode_p12((u >> 16) & 0xFFu, (d >> 8) & 0xFu, base), f1.x, acc_u);
      acc_u = fmaf(decode_p12((u >> 24) & 0xFFu, (d >> 12) & 0xFu, base), f1.y, acc_u);
    }
  }
  if (rowptr != nullptr) {
    const int esg = rowptr[r], eeg = rowptr[r + 1];
    for (int i = esg + lane; i < eeg; i += 32) {
      acc_g = fmaf(eval[i], __half2float(x[ecol[i]]), acc_g);
    }
    const int esu = rowptr[r_up], eeu = rowptr[r_up + 1];
    for (int i = esu + lane; i < eeu; i += 32) {
      acc_u = fmaf(eval[i], __half2float(x[ecol[i]]), acc_u);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, o);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, o);
  }
  if (lane == 0) {
    float act;
    if (act_type == 0) {
      float g3 = acc_g * acc_g * acc_g;
      act = 0.5f * acc_g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, acc_g)));
    } else {
      act = acc_g / (1.0f + __expf(-acc_g));
    }
    y[r] = __float2half(act * acc_u);
  }
}

template <int M_BATCH>
__global__ void k_gemv_f16_vec8_m(
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;
  const int n8 = cols >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + (size_t)r * cols);
  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
  for (int q = lane; q < n8; q += 32) {
    uint4 wv = __ldg(w8 + q);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    float2 wf0 = __half22float2(wh[0]);
    float2 wf1 = __half22float2(wh[1]);
    float2 wf2 = __half22float2(wh[2]);
    float2 wf3 = __half22float2(wh[3]);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)m * cols);
      uint4 xv = __ldg(x8 + q);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 xf0 = __half22float2(xh[0]);
      float2 xf1 = __half22float2(xh[1]);
      float2 xf2 = __half22float2(xh[2]);
      float2 xf3 = __half22float2(xh[3]);
      float a = acc[m];
      a = fmaf(wf0.x, xf0.x, a);
      a = fmaf(wf0.y, xf0.y, a);
      a = fmaf(wf1.x, xf1.x, a);
      a = fmaf(wf1.y, xf1.y, a);
      a = fmaf(wf2.x, xf2.x, a);
      a = fmaf(wf2.y, xf2.y, a);
      a = fmaf(wf3.x, xf3.x, a);
      a = fmaf(wf3.y, xf3.y, a);
      acc[m] = a;
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

// Batched M=2..4 fused gate_up + GeGLU/SwiGLU (32-lane warp-per-pair, reads p12 weights ONCE for all M).
template <int M_BATCH>
__global__ void k_gemv_p12_h16_act_m(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    uint32_t base,
    int act_type) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;
  const int n16 = cols >> 4;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));

  float acc_g[M_BATCH], acc_u[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) { acc_g[m] = 0.f; acc_u[m] = 0.f; }

  for (int q = lane; q < n16; q += 32) {
    uint4 vg = __ldg(ag + q);
    uint2 cg = __ldg(eg + q);
    uint4 vu = __ldg(au + q);
    uint2 cu = __ldg(eu + q);
    const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t v = vgs[j], c = cgs[j];
      float wg0 = decode_p12(v & 0xFFu, c & 0xFu, base);
      float wg1 = decode_p12((v >> 8) & 0xFFu, (c >> 4) & 0xFu, base);
      float wg2 = decode_p12((v >> 16) & 0xFFu, (c >> 8) & 0xFu, base);
      float wg3 = decode_p12((v >> 24) & 0xFFu, (c >> 12) & 0xFu, base);
      uint32_t u = vus[j], d = cus[j];
      float wu0 = decode_p12(u & 0xFFu, d & 0xFu, base);
      float wu1 = decode_p12((u >> 8) & 0xFFu, (d >> 4) & 0xFu, base);
      float wu2 = decode_p12((u >> 16) & 0xFFu, (d >> 8) & 0xFu, base);
      float wu3 = decode_p12((u >> 24) & 0xFFu, (d >> 12) & 0xFu, base);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint2* xm = reinterpret_cast<const uint2*>(x + (size_t)m * cols);
        uint2 xv = __ldg(xm + (q << 2) + j);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        float g = acc_g[m];
        g = fmaf(wg0, f0.x, g); g = fmaf(wg1, f0.y, g); g = fmaf(wg2, f1.x, g); g = fmaf(wg3, f1.y, g);
        acc_g[m] = g;
        float up = acc_u[m];
        up = fmaf(wu0, f0.x, up); up = fmaf(wu1, f0.y, up); up = fmaf(wu2, f1.x, up); up = fmaf(wu3, f1.y, up);
        acc_u[m] = up;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float g = acc_g[m], up = acc_u[m];
    if (rowptr != nullptr) {
      const __half* xm = x + (size_t)m * cols;
      const int esg = rowptr[r], eeg = rowptr[r + 1];
      for (int i = esg + lane; i < eeg; i += 32) g = fmaf(eval[i], __half2float(xm[ecol[i]]), g);
      const int esu = rowptr[r_up], eeu = rowptr[r_up + 1];
      for (int i = esu + lane; i < eeu; i += 32) up = fmaf(eval[i], __half2float(xm[ecol[i]]), up);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      g += __shfl_down_sync(0xffffffffu, g, o);
      up += __shfl_down_sync(0xffffffffu, up, o);
    }
    if (lane == 0) {
      float act;
      if (act_type == 0) {
        float g3 = g * g * g;
        act = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, g)));
      } else {
        act = g / (1.0f + __expf(-g));
      }
      y[(size_t)m * half_rows + r] = __float2half(act * up);
    }
  }
}

__device__ __forceinline__ float block_reduce_sum_256(float val) {
  __shared__ float warp_sums[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, o);
  }
  if (lane == 0) warp_sums[wid] = val;
  __syncthreads();
  float total = 0.0f;
  if (wid == 0) {
    total = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, o);
    }
    if (lane == 0) warp_sums[0] = total;
  }
  __syncthreads();
  return warp_sums[0];
}

// Fused M=1: post_norm(x, w_post) + res -> res_out, then pre_norm(res_out, w_pre) -> norm_out.
// Vectorized 128-bit (8 halves/load) register-cached path for N <= 6144 && (N % 8 == 0).
__global__ void k_gemma4_post_add_pre_norm_h16(
    const __half* __restrict__ x,
    const __half* __restrict__ res,
    const __half* __restrict__ w_post,
    const __half* __restrict__ w_pre,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    int N,
    float eps) {
  const size_t row_off = (size_t)blockIdx.x * N;
  x += row_off;
  res += row_off;
  res_out += row_off;
  norm_out += row_off;
  int tid = threadIdx.x;
  if ((N & 7) == 0 && N <= 6144) {
    const int n8 = N >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* r4 = reinterpret_cast<const uint4*>(res);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
    uint4* ro4 = reinterpret_cast<uint4*>(res_out);
    uint4* no4 = reinterpret_cast<uint4*>(norm_out);
    float buf[3][8];
    float ss1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 v = __ldg(x4 + idx);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(h[j]);
          buf[k][2 * j] = f.x;
          buf[k][2 * j + 1] = f.y;
          ss1 = fmaf(f.x, f.x, ss1);
          ss1 = fmaf(f.y, f.y, ss1);
        }
      }
    }
    float inv1 = rsqrtf(block_reduce_sum_256(ss1) / (float)N + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wp4 + idx);
        uint4 rv = __ldg(r4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* rh = reinterpret_cast<const __half2*>(&rv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          float2 rf = __half22float2(rh[j]);
          float hn0 = __half2float(__float2half(buf[k][2 * j] * inv1 * wf.x));
          float hn1 = __half2float(__float2half(buf[k][2 * j + 1] * inv1 * wf.y));
          __half2 rnew = __floats2half2_rn(hn0 + rf.x, hn1 + rf.y);
          out_h[j] = rnew;
          float2 rnf = __half22float2(rnew);
          buf[k][2 * j] = rnf.x;
          buf[k][2 * j + 1] = rnf.y;
          ss2 = fmaf(rnf.x, rnf.x, ss2);
          ss2 = fmaf(rnf.y, rnf.y, ss2);
        }
        ro4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    float inv2 = rsqrtf(block_reduce_sum_256(ss2) / (float)N + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wpre4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          out_h[j] = __floats2half2_rn(buf[k][2 * j] * inv2 * wf.x, buf[k][2 * j + 1] * inv2 * wf.y);
        }
        no4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    return;
  }
  extern __shared__ float sh[];
  float ss1 = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float v = __half2float(x[i]);
    sh[i] = v;
    ss1 = fmaf(v, v, ss1);
  }
  float inv1 = rsqrtf(block_reduce_sum_256(ss1) / (float)N + eps);
  float ss2 = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float hn = __half2float(__float2half(sh[i] * inv1 * __half2float(w_post[i])));
    __half rh = __float2half(hn + __half2float(res[i]));
    res_out[i] = rh;
    float rf = __half2float(rh);
    sh[i] = rf;
    ss2 = fmaf(rf, rf, ss2);
  }
  float inv2 = rsqrtf(block_reduce_sum_256(ss2) / (float)N + eps);
  for (int i = tid; i < N; i += 256) {
    norm_out[i] = __float2half(sh[i] * inv2 * __half2float(w_pre[i]));
  }
}

// Fused M=1: (post_norm(x, w_post) + res) * scalar -> out.
// Vectorized 128-bit (8 halves/load) register-cached path for N <= 6144 && (N % 8 == 0).
__global__ void k_gemma4_post_add_scale_h16(
    const __half* __restrict__ x,
    const __half* __restrict__ res,
    const __half* __restrict__ w_post,
    const __half* __restrict__ scalar,
    __half* __restrict__ out,
    int N,
    float eps) {
  const size_t row_off = (size_t)blockIdx.x * N;
  x += row_off;
  res += row_off;
  out += row_off;
  int tid = threadIdx.x;
  if ((N & 7) == 0 && N <= 6144) {
    const int n8 = N >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* r4 = reinterpret_cast<const uint4*>(res);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    float buf[3][8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 v = __ldg(x4 + idx);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(h[j]);
          buf[k][2 * j] = f.x;
          buf[k][2 * j + 1] = f.y;
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
    }
    float inv = rsqrtf(block_reduce_sum_256(ss) / (float)N + eps);
    float sc = __half2float(scalar[0]);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wp4 + idx);
        uint4 rv = __ldg(r4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* rh = reinterpret_cast<const __half2*>(&rv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          float2 rf = __half22float2(rh[j]);
          float hn0 = __half2float(__float2half(buf[k][2 * j] * inv * wf.x));
          float hn1 = __half2float(__float2half(buf[k][2 * j + 1] * inv * wf.y));
          float r0 = __half2float(__float2half(hn0 + rf.x));
          float r1 = __half2float(__float2half(hn1 + rf.y));
          out_h[j] = __floats2half2_rn(r0 * sc, r1 * sc);
        }
        o4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    return;
  }
  extern __shared__ float sh[];
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float v = __half2float(x[i]);
    sh[i] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(block_reduce_sum_256(ss) / (float)N + eps);
  float sc = __half2float(scalar[0]);
  for (int i = tid; i < N; i += 256) {
    float hn = __half2float(__float2half(sh[i] * inv * __half2float(w_post[i])));
    float r = __half2float(__float2half(hn + __half2float(res[i])));
    out[i] = __float2half(r * sc);
  }
}

// Fused M=1: split(qkv) + q_norm + k_norm + v_norm(no weight) + NeoX RoPE(q, k).
__global__ void k_gemma4_qkv_norm_rope_h16(
    const __half* __restrict__ qkv,
    const __half* __restrict__ q_w,
    const __half* __restrict__ k_w,
    const __half* __restrict__ cos_sin,
    const int64_t* __restrict__ pos_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int nq,
    int nkv,
    int D,
    int rot_dim,
    float eps) {
  extern __shared__ float sh[];
  int bid = blockIdx.x;
  int m = blockIdx.y;
  int tid = threadIdx.x;
  int kind = (bid < nq) ? 0 : (bid < nq + nkv ? 1 : 2);
  const __half* src = qkv + (size_t)m * (nq + 2 * nkv) * D + (size_t)bid * D;
  __half* dst = (kind == 0) ? (q_out + (size_t)m * nq * D + (size_t)bid * D)
              : (kind == 1) ? (k_out + (size_t)m * nkv * D + (size_t)(bid - nq) * D)
                            : (v_out + (size_t)m * nkv * D + (size_t)(bid - nq - nkv) * D);
  const __half* w = (kind == 0) ? q_w : (kind == 1 ? k_w : nullptr);

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = __half2float(src[i]);
    sh[i] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(block_reduce_sum_256(ss) / (float)D + eps);
  if (kind == 2) {
    for (int i = tid; i < D; i += 256) {
      dst[i] = __float2half(sh[i] * inv);
    }
    return;
  }
  for (int i = tid; i < D; i += 256) {
    sh[i] = __half2float(__float2half(sh[i] * inv * __half2float(w[i])));
  }
  __syncthreads();
  int rot_half = rot_dim >> 1;
  int64_t pos = pos_ptr[m];
  const __half* cs = cos_sin + (size_t)pos * rot_dim;
  for (int i = tid; i < rot_half; i += 256) {
    float c = __half2float(cs[i]);
    float s = __half2float(cs[i + rot_half]);
    float x1 = sh[i];
    float x2 = sh[i + rot_half];
    dst[i] = __float2half(x1 * c - x2 * s);
    dst[i + rot_half] = __float2half(x2 * c + x1 * s);
  }
  for (int i = rot_dim + tid; i < D; i += 256) {
    dst[i] = __float2half(sh[i]);
  }
}

__global__ void k_unpack_bf16_vec16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                    uint16_t* __restrict__ out, size_t n16, uint32_t base) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  uint4 sv = __ldg((const uint4*)sm + i);
  uint2 ev = __ldg((const uint2*)ex + i);
  uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
  uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t sb = s[k], cb = c[k];
    uint16_t u0 = decode_p12_u16(sb & 0xFFu, cb & 0xFu, base);
    uint16_t u1 = decode_p12_u16((sb >> 8) & 0xFFu, (cb >> 4) & 0xFu, base);
    uint16_t u2 = decode_p12_u16((sb >> 16) & 0xFFu, (cb >> 8) & 0xFu, base);
    uint16_t u3 = decode_p12_u16((sb >> 24) & 0xFFu, (cb >> 12) & 0xFu, base);
    o[2 * k] = (uint32_t)u0 | ((uint32_t)u1 << 16);
    o[2 * k + 1] = (uint32_t)u2 | ((uint32_t)u3 << 16);
  }
  uint4* out16 = (uint4*)out;
  out16[2 * i] = make_uint4(o[0], o[1], o[2], o[3]);
  out16[2 * i + 1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ void k_unpack_bf16_u16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                  uint16_t* __restrict__ out, size_t total, uint32_t base) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  uint8_t pb = ex[i >> 1];
  uint32_t code = (i & 1u) ? ((pb >> 4) & 0xFu) : (pb & 0xFu);
  out[i] = decode_p12_u16(sm[i], code, base);
}

__global__ void k_esc_bf16_u16(const int* __restrict__ rowptr, const int* __restrict__ ecol,
                               const float* __restrict__ eval, uint16_t* __restrict__ out,
                               int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  for (int j = rowptr[r]; j < rowptr[r + 1]; j++) {
    out[(size_t)r * cols + ecol[j]] = (uint16_t)(__float_as_uint(eval[j]) >> 16);
  }
}

template <int MB>
__global__ void k_gemv_p12_bf16_vec16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y, int rows, int cols, uint32_t base) {
  int w = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= rows) return;
  const uint4* sm16 = (const uint4*)(sm + (size_t)r * cols);
  const uint2* ex8 = (const uint2*)(ex + (size_t)r * (cols >> 1));
  float acc[MB];
#pragma unroll
  for (int m = 0; m < MB; ++m) acc[m] = 0.f;
  int n16 = cols >> 4;
  for (int q = lane; q < n16; q += 32) {
    uint4 sv = __ldg(sm16 + q);
    uint2 ev = __ldg(ex8 + q);
    uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
    uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
    float wf[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t sb = s[k], cb = c[k];
      wf[4 * k + 0] = decode_p12(sb & 0xFFu, cb & 0xFu, base);
      wf[4 * k + 1] = decode_p12((sb >> 8) & 0xFFu, (cb >> 4) & 0xFu, base);
      wf[4 * k + 2] = decode_p12((sb >> 16) & 0xFFu, (cb >> 8) & 0xFu, base);
      wf[4 * k + 3] = decode_p12((sb >> 24) & 0xFFu, (cb >> 12) & 0xFu, base);
    }
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      const uint4* xv = (const uint4*)(x + (size_t)m * cols + (q << 4));
      uint4 x0 = __ldg(xv);
      uint4 x1 = __ldg(xv + 1);
      uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc[m] = fmaf(wf[2 * k], bf16_to_f32((uint16_t)(xu[k] & 0xFFFFu)), acc[m]);
        acc[m] = fmaf(wf[2 * k + 1], bf16_to_f32((uint16_t)(xu[k] >> 16)), acc[m]);
      }
    }
  }
  int s0 = rowptr[r], s1 = rowptr[r + 1];
  for (int i = s0 + lane; i < s1; i += 32) {
    int c = ecol[i];
    float ev = eval[i];
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      acc[m] = fmaf(ev, bf16_to_f32(__ldg(x + (size_t)m * cols + c)), acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < MB; ++m) {
    for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], o);
    if (lane == 0) y[(size_t)m * rows + r] = f32_to_bf16_rn(acc[m]);
  }
}

template <int MB>
__global__ void k_gemv_p12_bf16_act_m(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y, int half_rows, int cols, uint32_t base, int act_type) {
  int w = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= half_rows) return;
  int r_u = r + half_rows;
  const uint4* smg = (const uint4*)(sm + (size_t)r * cols);
  const uint2* exg = (const uint2*)(ex + (size_t)r * (cols >> 1));
  const uint4* smu = (const uint4*)(sm + (size_t)r_u * cols);
  const uint2* exu = (const uint2*)(ex + (size_t)r_u * (cols >> 1));
  float ag[MB], au[MB];
#pragma unroll
  for (int m = 0; m < MB; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  int n16 = cols >> 4;
  for (int q = lane; q < n16; q += 32) {
    uint4 svg = __ldg(smg + q), svu = __ldg(smu + q);
    uint2 evg = __ldg(exg + q), evu = __ldg(exu + q);
    uint32_t sg[4] = {svg.x, svg.y, svg.z, svg.w};
    uint32_t cg[4] = {evg.x & 0xFFFFu, evg.x >> 16, evg.y & 0xFFFFu, evg.y >> 16};
    uint32_t su[4] = {svu.x, svu.y, svu.z, svu.w};
    uint32_t cu[4] = {evu.x & 0xFFFFu, evu.x >> 16, evu.y & 0xFFFFu, evu.y >> 16};
    float wg[16], wu[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t sbg = sg[k], cbg = cg[k], sbu = su[k], cbu = cu[k];
      wg[4 * k + 0] = decode_p12(sbg & 0xFFu, cbg & 0xFu, base);
      wg[4 * k + 1] = decode_p12((sbg >> 8) & 0xFFu, (cbg >> 4) & 0xFu, base);
      wg[4 * k + 2] = decode_p12((sbg >> 16) & 0xFFu, (cbg >> 8) & 0xFu, base);
      wg[4 * k + 3] = decode_p12((sbg >> 24) & 0xFFu, (cbg >> 12) & 0xFu, base);
      wu[4 * k + 0] = decode_p12(sbu & 0xFFu, cbu & 0xFu, base);
      wu[4 * k + 1] = decode_p12((sbu >> 8) & 0xFFu, (cbu >> 4) & 0xFu, base);
      wu[4 * k + 2] = decode_p12((sbu >> 16) & 0xFFu, (cbu >> 8) & 0xFu, base);
      wu[4 * k + 3] = decode_p12((sbu >> 24) & 0xFFu, (cbu >> 12) & 0xFu, base);
    }
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      const uint4* xv = (const uint4*)(x + (size_t)m * cols + (q << 4));
      uint4 x0 = __ldg(xv);
      uint4 x1 = __ldg(xv + 1);
      uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float xf0 = bf16_to_f32((uint16_t)(xu[k] & 0xFFFFu));
        float xf1 = bf16_to_f32((uint16_t)(xu[k] >> 16));
        ag[m] = fmaf(wg[2 * k], xf0, ag[m]);
        ag[m] = fmaf(wg[2 * k + 1], xf1, ag[m]);
        au[m] = fmaf(wu[2 * k], xf0, au[m]);
        au[m] = fmaf(wu[2 * k + 1], xf1, au[m]);
      }
    }
  }
  int g0 = rowptr[r], g1 = rowptr[r + 1];
  for (int i = g0 + lane; i < g1; i += 32) {
    int c = ecol[i]; float ev = eval[i];
#pragma unroll
    for (int m = 0; m < MB; ++m) ag[m] = fmaf(ev, bf16_to_f32(__ldg(x + (size_t)m * cols + c)), ag[m]);
  }
  int u0 = rowptr[r_u], u1 = rowptr[r_u + 1];
  for (int i = u0 + lane; i < u1; i += 32) {
    int c = ecol[i]; float ev = eval[i];
#pragma unroll
    for (int m = 0; m < MB; ++m) au[m] = fmaf(ev, bf16_to_f32(__ldg(x + (size_t)m * cols + c)), au[m]);
  }
#pragma unroll
  for (int m = 0; m < MB; ++m) {
    for (int o = 16; o > 0; o >>= 1) {
      ag[m] += __shfl_down_sync(0xffffffffu, ag[m], o);
      au[m] += __shfl_down_sync(0xffffffffu, au[m], o);
    }
    if (lane == 0) {
      float g = ag[m];
      float act = (act_type == 0)
          ? (0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))))
          : (g / (1.0f + expf(-g)));
      y[(size_t)m * half_rows + r] = f32_to_bf16_rn(act * au[m]);
    }
  }
}

extern "C" {
void gemv_p12(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
              const void* x, void* y, int rows, int cols, unsigned base, int threads, void* stream) {
  k_gemv_p12<<<rows, threads, 0, (cudaStream_t)stream>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
      (const float*)eval, (const float*)x, (float*)y, cols, base);
}

void gemv_p12_h16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                  const void* x, void* y, int M, int rows, int cols, unsigned base, void* stream) {
  const int grid = (rows + 3) >> 2;
  const bool vec16 = ((cols & 15) == 0) && (((uintptr_t)sm & 15) == 0) &&
                     (((uintptr_t)ex & 7) == 0);
  cudaStream_t s = (cudaStream_t)stream;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  if (M == 1 && vec16 && (((uintptr_t)xp & 7) == 0) && rows >= 4096 && rows <= 6144 && cols <= 6144) {
    k_gemv_p12_h16_vec16_hw<<<(rows + 7) >> 3, 128, 0, s>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
        (const float*)eval, xp, yp, rows, cols, base);
    return;
  }
#define LAUNCH_H16(MB, XP, YP) \
  if (vec16 && (((uintptr_t)(XP) & 7) == 0)) { \
    k_gemv_p12_h16_vec16<MB><<<grid, 128, 0, s>>>( \
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol, \
        (const float*)eval, (XP), (YP), rows, cols, base); \
  } else { \
    k_gemv_p12_h16_vec4<MB><<<grid, 128, 0, s>>>( \
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol, \
        (const float*)eval, (XP), (YP), rows, cols, base); \
  }
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xcur = xp + (size_t)off * cols;
    __half* ycur = yp + (size_t)off * rows;
    if (rem >= 16) {
      LAUNCH_H16(16, xcur, ycur);
      off += 16;
    } else if (rem >= 8) {
      LAUNCH_H16(8, xcur, ycur);
      off += 8;
    } else if (rem >= 4) {
      LAUNCH_H16(4, xcur, ycur);
      off += 4;
    } else if (rem == 3) {
      LAUNCH_H16(3, xcur, ycur);
      off += 3;
    } else if (rem == 2) {
      LAUNCH_H16(2, xcur, ycur);
      off += 2;
    } else {
      LAUNCH_H16(1, xcur, ycur);
      off += 1;
    }
  }
#undef LAUNCH_H16
}
void unpack_h16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                void* out, int rows, int cols, unsigned base, void* stream) {
  size_t total = (size_t)rows * cols;
  if ((total & 15) == 0 && (((uintptr_t)sm & 15) == 0) && (((uintptr_t)ex & 7) == 0) && (((uintptr_t)out & 15) == 0)) {
    size_t n16 = total >> 4;
    k_unpack_h16_vec16<<<(unsigned)((n16 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n16, base);
  } else {
    size_t n4 = total >> 2;
    k_unpack_h16<<<(unsigned)((n4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n4, base);
  }
  k_esc_h16<<<(rows + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
      (const int*)rowptr, (const int*)ecol, (const float*)eval, (__half*)out, rows, cols);
}

void unpack_bf16_u16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                     void* out, int rows, int cols, unsigned base, void* stream) {
  size_t total = (size_t)rows * cols;
  if ((total & 15) == 0 && (((uintptr_t)sm & 15) == 0) && (((uintptr_t)ex & 7) == 0) && (((uintptr_t)out & 15) == 0)) {
    size_t n16 = total >> 4;
    k_unpack_bf16_vec16<<<(unsigned)((n16 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (uint16_t*)out, n16, base);
  } else {
    k_unpack_bf16_u16<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (uint16_t*)out, total, base);
  }
  k_esc_bf16_u16<<<(rows + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
      (const int*)rowptr, (const int*)ecol, (const float*)eval, (uint16_t*)out, rows, cols);
}

void gemv_p12_bf16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                   const void* x, void* y, int M, int rows, int cols, unsigned base, void* stream) {
  const int grid = (rows + 3) >> 2;
  cudaStream_t s = (cudaStream_t)stream;
  const uint16_t* xp = (const uint16_t*)x;
  uint16_t* yp = (uint16_t*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const uint16_t* xc = xp + (size_t)off * cols;
    uint16_t* yc = yp + (size_t)off * rows;
    if (rem >= 4) {
      k_gemv_p12_bf16_vec16<4><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, base);
      off += 4;
    } else if (rem == 3) {
      k_gemv_p12_bf16_vec16<3><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, base);
      off += 3;
    } else if (rem == 2) {
      k_gemv_p12_bf16_vec16<2><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, base);
      off += 2;
    } else {
      k_gemv_p12_bf16_vec16<1><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, base);
      off += 1;
    }
  }
}

void gemv_p12_bf16_act_m(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                         const void* x, void* y, int M, int half_rows, int cols, unsigned base, int act_type, void* stream) {
  const int grid = (half_rows + 3) >> 2;
  cudaStream_t s = (cudaStream_t)stream;
  const uint16_t* xp = (const uint16_t*)x;
  uint16_t* yp = (uint16_t*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const uint16_t* xc = xp + (size_t)off * cols;
    uint16_t* yc = yp + (size_t)off * half_rows;
    if (rem >= 4) {
      k_gemv_p12_bf16_act_m<4><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 4;
    } else if (rem == 3) {
      k_gemv_p12_bf16_act_m<3><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 3;
    } else if (rem == 2) {
      k_gemv_p12_bf16_act_m<2><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 2;
    } else {
      k_gemv_p12_bf16_act_m<1><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 1;
    }
  }
}

void gemv_p12_h16_act(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                      const void* x, void* y, int half_rows, int cols, unsigned base, int act_type, void* stream) {
  k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, (cudaStream_t)stream>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
      (const float*)eval, (const __half*)x, (__half*)y, half_rows, cols, base, act_type);
}

void gemv_p12_h16_act_m(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                        const void* x, void* y, int M, int half_rows, int cols, unsigned base, int act_type, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  if (M == 1) {
    k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, s>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
        (const float*)eval, xp, yp, half_rows, cols, base, act_type);
    return;
  }
  const int grid = (half_rows + 3) >> 2;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xc = xp + (size_t)off * cols;
    __half* yc = yp + (size_t)off * half_rows;
    if (rem >= 4) {
      k_gemv_p12_h16_act_m<4><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 4;
    } else if (rem == 3) {
      k_gemv_p12_h16_act_m<3><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 3;
    } else if (rem == 2) {
      k_gemv_p12_h16_act_m<2><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 2;
    } else {
      k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, base, act_type);
      off += 1;
    }
  }
}

void gemv_f16_vec8(const void* w, const void* x, void* y, int rows, int cols, void* stream) {
  k_gemv_f16_vec8<<<(rows + 3) >> 2, 128, 0, (cudaStream_t)stream>>>(
      (const __half*)w, (const __half*)x, (__half*)y, rows, cols);
}

void gemv_f16_vec8_m(const void* w, const void* x, void* y, int M, int rows, int cols, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  const int grid = (rows + 3) >> 2;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xc = xp + (size_t)off * cols;
    __half* yc = yp + (size_t)off * rows;
    if (rem >= 4) {
      k_gemv_f16_vec8_m<4><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 4;
    } else if (rem == 3) {
      k_gemv_f16_vec8_m<3><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 3;
    } else if (rem == 2) {
      k_gemv_f16_vec8_m<2><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 2;
    } else {
      k_gemv_f16_vec8<<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 1;
    }
  }
}

void gemma4_post_add_pre_norm_h16(const void* x, const void* res, const void* w_post, const void* w_pre,
                                  void* res_out, void* norm_out, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_pre_norm_h16<<<1, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)w_pre,
      (__half*)res_out, (__half*)norm_out, N, eps);
}

void gemma4_post_add_pre_norm_h16_m(const void* x, const void* res, const void* w_post, const void* w_pre,
                                    void* res_out, void* norm_out, int M, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_pre_norm_h16<<<M, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)w_pre,
      (__half*)res_out, (__half*)norm_out, N, eps);
}

void gemma4_post_add_scale_h16(const void* x, const void* res, const void* w_post, const void* scalar,
                               void* out, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_scale_h16<<<1, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)scalar,
      (__half*)out, N, eps);
}

void gemma4_post_add_scale_h16_m(const void* x, const void* res, const void* w_post, const void* scalar,
                                 void* out, int M, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_scale_h16<<<M, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)scalar,
      (__half*)out, N, eps);
}

void gemma4_qkv_norm_rope_h16(const void* qkv, const void* q_w, const void* k_w, const void* cos_sin,
                              const void* pos_ptr, void* q_out, void* k_out, void* v_out,
                              int nq, int nkv, int D, int rot_dim, float eps, void* stream) {
  k_gemma4_qkv_norm_rope_h16<<<dim3(nq + 2 * nkv, 1), 256, (size_t)D * sizeof(float), (cudaStream_t)stream>>>(
      (const __half*)qkv, (const __half*)q_w, (const __half*)k_w, (const __half*)cos_sin,
      (const int64_t*)pos_ptr, (__half*)q_out, (__half*)k_out, (__half*)v_out,
      nq, nkv, D, rot_dim, eps);
}

void gemma4_qkv_norm_rope_h16_m(const void* qkv, const void* q_w, const void* k_w, const void* cos_sin,
                                const void* pos_ptr, void* q_out, void* k_out, void* v_out,
                                int M, int nq, int nkv, int D, int rot_dim, float eps, void* stream) {
  k_gemma4_qkv_norm_rope_h16<<<dim3(nq + 2 * nkv, M), 256, (size_t)D * sizeof(float), (cudaStream_t)stream>>>(
      (const __half*)qkv, (const __half*)q_w, (const __half*)k_w, (const __half*)cos_sin,
      (const int64_t*)pos_ptr, (__half*)q_out, (__half*)k_out, (__half*)v_out,
      nq, nkv, D, rot_dim, eps);
}
}
