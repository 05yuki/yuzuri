// p12_moe.cu: 12-bit exact lossless BF16 MoE kernels for SM70 (and SM80+).
//
// Per-expert 12-bit plane packing:
//   sm[E, R, C]       uint8  : [sign(1) | mantissa(7)]
//   ex[E, R, C/2]     uint8  : 2x 4-bit exponent offsets (0..14; 15 = escape)
//   base[E]           uint32 : optimal base exponent per expert
//   rowptr[E * R + 1] int32  : flat CSR escape pointers across all (e, r) rows
//   ecol[nnz]         int32  : escape column indices
//   eval[nnz]         float  : exact BF16 escape values (as float32)
//
// Decode fast path (1 <= M <= 16):
//   1) k_p12_moe_w13_act : fused indexed gate_up_proj + GeGLU / SwiGLU -> mid[M, top_k, N]
//   2) k_p12_moe_w2_reduce: fused indexed down_proj + weighted top_k sum -> out[M, H] (no atomicAdd)
// Prefill path (M > 16):
//   k_p12_unpack_expert_h16 + k_p12_esc_expert_h16 unpacks one active expert into FP16 scratch for cuBLAS.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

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

// Grid: dim3((N + 7) >> 3, top_k, M), Block: 128 (8 half-warps x 16 lanes).
// Computes mid[m, k, r] = act(dot(w13[e, r], x[m])) * dot(w13[e, r + N], x[m]).
// act_type: 0 = gelu_pytorch_tanh (Gemma 4), 1 = silu (Qwen / Llama).
__global__ void k_p12_moe_w13_act(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint32_t* __restrict__ bases,
    const __half* __restrict__ x,
    const int* __restrict__ topk_ids,
    __half* __restrict__ mid,
    int E,
    int N,
    int H,
    int top_k,
    int act_type) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= N) return;
  const int k = blockIdx.y;
  const int m = blockIdx.z;
  const int e = topk_ids[m * top_k + k];
  if (e < 0 || e >= E) {
    if (lane == 0) mid[(size_t)(m * top_k + k) * N + r] = __float2half(0.f);
    return;
  }

  const uint32_t base = __ldg(bases + e);
  const int r_g = (e * 2 * N) + r;
  const int r_u = r_g + N;
  const int n16 = H >> 4;

  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r_g * H);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r_g * (H >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_u * H);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_u * (H >> 1));
  const __half* xm = x + (size_t)m * H;
  const uint2* x2 = reinterpret_cast<const uint2*>(xm);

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
    const int esg = rowptr[r_g], eeg = rowptr[r_g + 1];
    for (int i = esg + lane; i < eeg; i += 16) {
      acc_g = fmaf(eval[i], __half2float(xm[ecol[i]]), acc_g);
    }
    const int esu = rowptr[r_u], eeu = rowptr[r_u + 1];
    for (int i = esu + lane; i < eeu; i += 16) {
      acc_u = fmaf(eval[i], __half2float(xm[ecol[i]]), acc_u);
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
      float g3 = acc_g * acc_g * acc_g;
      act = 0.5f * acc_g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, acc_g)));
    } else {
      act = acc_g / (1.0f + __expf(-acc_g));
    }
    mid[(size_t)(m * top_k + k) * N + r] = __float2half(act * acc_u);
  }
}

// Grid: dim3((H + 7) >> 3, M), Block: 128 (8 half-warps x 16 lanes).
// Computes out[m, r] = sum_{k=0..top_k-1} topk_weights[m, k] * dot(w2[e, r], mid[m, k]).
__global__ void k_p12_moe_w2_reduce(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint32_t* __restrict__ bases,
    const __half* __restrict__ mid,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out,
    int E,
    int H,
    int N,
    int top_k) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= H) return;
  const int m = blockIdx.y;
  const int n16 = N >> 4;

  float total = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const int e = topk_ids[m * top_k + k];
    if (e < 0 || e >= E) continue;
    const float wt = topk_weights[m * top_k + k];
    const uint32_t base = __ldg(bases + e);
    const int row_idx = e * H + r;
    const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)row_idx * N);
    const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)row_idx * (N >> 1));
    const __half* mk = mid + (size_t)(m * top_k + k) * N;
    const uint2* x2 = reinterpret_cast<const uint2*>(mk);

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
      const int es = rowptr[row_idx], ee = rowptr[row_idx + 1];
      for (int i = es + lane; i < ee; i += 16) {
        acc = fmaf(eval[i], __half2float(mk[ecol[i]]), acc);
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, o, 16);
    }
    if (lane == 0) {
      total = fmaf(wt, acc, total);
    }
  }
  if (lane == 0) {
    out[(size_t)m * H + r] = __float2half(total);
  }
}

__global__ void k_p12_unpack_expert_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint32_t* __restrict__ bases,
    __half* __restrict__ out,
    int expert_id,
    size_t n16) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n16) return;
  const uint32_t base = __ldg(bases + expert_id);
  const size_t base_q = (size_t)expert_id * n16 + q;
  uint4 v4 = __ldg(((const uint4*)sm) + base_q);
  uint2 c2 = __ldg(((const uint2*)ex) + base_q);
  uint32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
  uint32_t cs[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
  __half2 h[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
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

__global__ void k_p12_esc_expert_h16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int expert_id,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int gr = expert_id * rows + r;
  for (int i = rowptr[gr]; i < rowptr[gr + 1]; ++i) {
    out[(size_t)r * cols + ecol[i]] = __float2half(eval[i]);
  }
}

__global__ void k_p12_unpack_range_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint32_t* __restrict__ bases,
    __half* __restrict__ out,
    int e_start,
    size_t n16) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  int e_off = blockIdx.y;
  int e = e_start + e_off;
  uint32_t base = bases[e];
  const uint4* sm16 = (const uint4*)(sm + (size_t)e * (n16 << 4));
  const uint2* ex8 = (const uint2*)(ex + (size_t)e * (n16 << 3));
  uint4* out16 = (uint4*)(out + (size_t)e_off * (n16 << 4));
  uint4 sv = __ldg(sm16 + i);
  uint2 ev = __ldg(ex8 + i);
  uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
  uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t sb = s[k], cb = c[k];
    __half h0 = __float2half(decode_p12(sb & 0xFFu, cb & 0xFu, base));
    __half h1 = __float2half(decode_p12((sb >> 8) & 0xFFu, (cb >> 4) & 0xFu, base));
    __half h2 = __float2half(decode_p12((sb >> 16) & 0xFFu, (cb >> 8) & 0xFu, base));
    __half h3 = __float2half(decode_p12((sb >> 24) & 0xFFu, (cb >> 12) & 0xFu, base));
    o[2 * k] = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
    o[2 * k + 1] = (uint32_t)__half_as_ushort(h2) | ((uint32_t)__half_as_ushort(h3) << 16);
  }
  out16[2 * i] = make_uint4(o[0], o[1], o[2], o[3]);
  out16[2 * i + 1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ void k_p12_esc_range_h16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int e_start,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e_off = blockIdx.y;
  int gr = (e_start + e_off) * rows + r;
  __half* dst = out + (size_t)e_off * (size_t)rows * cols + (size_t)r * cols;
  for (int i = rowptr[gr]; i < rowptr[gr + 1]; ++i) {
    dst[ecol[i]] = __float2half(eval[i]);
  }
}

__global__ void k_p12_moe_unpack_bf16_u16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint32_t* __restrict__ bases,
    uint16_t* __restrict__ out,
    size_t per_exp_elems) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= per_exp_elems) return;
  int e = blockIdx.y;
  uint32_t base = bases[e];
  size_t g_idx = (size_t)e * per_exp_elems + i;
  uint8_t pb = ex[(size_t)e * (per_exp_elems >> 1) + (i >> 1)];
  uint32_t code = (i & 1u) ? ((pb >> 4) & 0xFu) : (pb & 0xFu);
  float v = decode_p12(sm[g_idx], code, base);
  out[g_idx] = (uint16_t)(__float_as_uint(v) >> 16);
}

__global__ void k_p12_moe_esc_bf16_u16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    uint16_t* __restrict__ out,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e = blockIdx.y;
  int gr = e * rows + r;
  uint16_t* dst = out + ((size_t)e * rows + r) * cols;
  for (int i = rowptr[gr]; i < rowptr[gr + 1]; ++i) {
    dst[ecol[i]] = (uint16_t)(__float_as_uint(eval[i]) >> 16);
  }
}

__global__ void k_p12_moe_w13_act_bf16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint32_t* __restrict__ bases,
    const uint16_t* __restrict__ x, const int* __restrict__ topk_ids,
    uint16_t* __restrict__ mid,
    int E, int N, int H, int top_k, int act_type) {
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int r = blockIdx.x * 8 + hw;
  int k = blockIdx.y;
  int m = blockIdx.z;
  if (r >= N) return;
  int e = topk_ids[m * top_k + k];
  if ((unsigned)e >= (unsigned)E) {
    if (lane == 0) mid[(size_t)(m * top_k + k) * N + r] = 0;
    return;
  }
  uint32_t base = bases[e];
  int rg = (e * 2 * N) + r;
  int ru = rg + N;
  const uint4* smg = (const uint4*)(sm + (size_t)rg * H);
  const uint2* exg = (const uint2*)(ex + (size_t)rg * (H >> 1));
  const uint4* smu = (const uint4*)(sm + (size_t)ru * H);
  const uint2* exu = (const uint2*)(ex + (size_t)ru * (H >> 1));
  const uint16_t* xm = x + (size_t)m * H;
  float ag = 0.f, au = 0.f;
  int n16 = H >> 4;
  for (int q = lane; q < n16; q += 16) {
    uint4 svg = __ldg(smg + q), svu = __ldg(smu + q);
    uint2 evg = __ldg(exg + q), evu = __ldg(exu + q);
    const uint4* xv = (const uint4*)(xm + (q << 4));
    uint4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
    uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    uint32_t sg[4] = {svg.x, svg.y, svg.z, svg.w};
    uint32_t cg[4] = {evg.x & 0xFFFFu, evg.x >> 16, evg.y & 0xFFFFu, evg.y >> 16};
    uint32_t su[4] = {svu.x, svu.y, svu.z, svu.w};
    uint32_t cu[4] = {evu.x & 0xFFFFu, evu.x >> 16, evu.y & 0xFFFFu, evu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float xf0 = bf16_to_f32((uint16_t)(xu[2 * j] & 0xFFFFu));
      float xf1 = bf16_to_f32((uint16_t)(xu[2 * j] >> 16));
      float xf2 = bf16_to_f32((uint16_t)(xu[2 * j + 1] & 0xFFFFu));
      float xf3 = bf16_to_f32((uint16_t)(xu[2 * j + 1] >> 16));
      uint32_t sbg = sg[j], cbg = cg[j], sbu = su[j], cbu = cu[j];
      ag = fmaf(decode_p12(sbg & 0xFFu, cbg & 0xFu, base), xf0, ag);
      ag = fmaf(decode_p12((sbg >> 8) & 0xFFu, (cbg >> 4) & 0xFu, base), xf1, ag);
      ag = fmaf(decode_p12((sbg >> 16) & 0xFFu, (cbg >> 8) & 0xFu, base), xf2, ag);
      ag = fmaf(decode_p12((sbg >> 24) & 0xFFu, (cbg >> 12) & 0xFu, base), xf3, ag);
      au = fmaf(decode_p12(sbu & 0xFFu, cbu & 0xFu, base), xf0, au);
      au = fmaf(decode_p12((sbu >> 8) & 0xFFu, (cbu >> 4) & 0xFu, base), xf1, au);
      au = fmaf(decode_p12((sbu >> 16) & 0xFFu, (cbu >> 8) & 0xFu, base), xf2, au);
      au = fmaf(decode_p12((sbu >> 24) & 0xFFu, (cbu >> 12) & 0xFu, base), xf3, au);
    }
  }
  if (rowptr != nullptr) {
    for (int i = rowptr[rg] + lane; i < rowptr[rg + 1]; i += 16)
      ag = fmaf(eval[i], bf16_to_f32(__ldg(xm + ecol[i])), ag);
    for (int i = rowptr[ru] + lane; i < rowptr[ru + 1]; i += 16)
      au = fmaf(eval[i], bf16_to_f32(__ldg(xm + ecol[i])), au);
  }
  for (int o = 8; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o, 16);
    au += __shfl_down_sync(0xffffffffu, au, o, 16);
  }
  if (lane == 0) {
    float act = (act_type == 0)
        ? (0.5f * ag * (1.0f + tanhf(0.7978845608028654f * (ag + 0.044715f * ag * ag * ag))))
        : (ag / (1.0f + expf(-ag)));
    mid[(size_t)(m * top_k + k) * N + r] = f32_to_bf16_rn(act * au);
  }
}

__global__ void k_p12_moe_w2_reduce_bf16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint32_t* __restrict__ bases,
    const uint16_t* __restrict__ mid, const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, uint16_t* __restrict__ out,
    int E, int H, int N, int top_k) {
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int r = blockIdx.x * 8 + hw;
  int m = blockIdx.y;
  if (r >= H) return;
  float total = 0.f;
  int n16 = N >> 4;
  for (int k = 0; k < top_k; ++k) {
    int e = topk_ids[m * top_k + k];
    if ((unsigned)e >= (unsigned)E) continue;
    uint32_t base = bases[e];
    int gr = e * H + r;
    const uint4* smr = (const uint4*)(sm + (size_t)gr * N);
    const uint2* exr = (const uint2*)(ex + (size_t)gr * (N >> 1));
    const uint16_t* xm = mid + (size_t)(m * top_k + k) * N;
    float acc = 0.f;
    for (int q = lane; q < n16; q += 16) {
      uint4 sv = __ldg(smr + q);
      uint2 ev = __ldg(exr + q);
      const uint4* xv = (const uint4*)(xm + (q << 4));
      uint4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
      uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
      uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t sb = s[j], cb = c[j];
        acc = fmaf(decode_p12(sb & 0xFFu, cb & 0xFu, base), bf16_to_f32((uint16_t)(xu[2 * j] & 0xFFFFu)), acc);
        acc = fmaf(decode_p12((sb >> 8) & 0xFFu, (cb >> 4) & 0xFu, base), bf16_to_f32((uint16_t)(xu[2 * j] >> 16)), acc);
        acc = fmaf(decode_p12((sb >> 16) & 0xFFu, (cb >> 8) & 0xFu, base), bf16_to_f32((uint16_t)(xu[2 * j + 1] & 0xFFFFu)), acc);
        acc = fmaf(decode_p12((sb >> 24) & 0xFFu, (cb >> 12) & 0xFu, base), bf16_to_f32((uint16_t)(xu[2 * j + 1] >> 16)), acc);
      }
    }
    if (rowptr != nullptr) {
      for (int i = rowptr[gr] + lane; i < rowptr[gr + 1]; i += 16)
        acc = fmaf(eval[i], bf16_to_f32(__ldg(xm + ecol[i])), acc);
    }
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o, 16);
    if (lane == 0) total = fmaf(acc, topk_weights[m * top_k + k], total);
  }
  if (lane == 0) out[(size_t)m * H + r] = f32_to_bf16_rn(total);
}

__global__ void k_p12_unpack_range_bf16_vec16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const uint32_t* __restrict__ bases, uint16_t* __restrict__ out,
    int e_start, size_t n16) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  int e_off = blockIdx.y;
  int e = e_start + e_off;
  uint32_t base = bases[e];
  const uint4* sm16 = (const uint4*)(sm + (size_t)e * (n16 << 4));
  const uint2* ex8 = (const uint2*)(ex + (size_t)e * (n16 << 3));
  uint4* out16 = (uint4*)(out + (size_t)e_off * (n16 << 4));
  uint4 sv = __ldg(sm16 + i);
  uint2 ev = __ldg(ex8 + i);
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
  out16[2 * i] = make_uint4(o[0], o[1], o[2], o[3]);
  out16[2 * i + 1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ void k_p12_esc_range_bf16(
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, uint16_t* __restrict__ out,
    int e_start, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e_off = blockIdx.y;
  int gr = (e_start + e_off) * rows + r;
  uint16_t* dst = out + (size_t)e_off * (size_t)rows * cols + (size_t)r * cols;
  for (int i = rowptr[gr]; i < rowptr[gr + 1]; ++i) {
    dst[ecol[i]] = (uint16_t)(__float_as_uint(eval[i]) >> 16);
  }
}

extern "C" {
void p12_moe_fwd_h16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_bases,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_bases,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  k_p12_moe_w13_act<<<dim3((N + 7) >> 3, top_k, M), 128, 0, s>>>(
      (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
      (const int*)w13_ecol, (const float*)w13_eval, (const uint32_t*)w13_bases,
      (const __half*)x, (const int*)topk_ids, (__half*)mid,
      E, N, H, top_k, act_type);
  k_p12_moe_w2_reduce<<<dim3((H + 7) >> 3, M), 128, 0, s>>>(
      (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
      (const int*)w2_ecol, (const float*)w2_eval, (const uint32_t*)w2_bases,
      (const __half*)mid, (const int*)topk_ids, (const float*)topk_weights,
      (__half*)out, E, H, N, top_k);
}

void p12_moe_unpack_expert_h16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* bases, void* out,
    int expert_id, int rows, int cols, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  k_p12_unpack_expert_vec16<<<(unsigned)((n16 + 255) / 256), 256, 0, s>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint32_t*)bases,
      (__half*)out, expert_id, n16);
  if (rowptr != nullptr) {
    k_p12_esc_expert_h16<<<(rows + 255) / 256, 256, 0, s>>>(
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (__half*)out, expert_id, rows, cols);
  }
}

void p12_moe_unpack_range_h16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* bases, void* out,
    int e_start, int e_count, int rows, int cols, void* stream) {
  if (e_count <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  k_p12_unpack_range_vec16<<<dim3((unsigned)((n16 + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint32_t*)bases,
      (__half*)out, e_start, n16);
  if (rowptr != nullptr) {
    k_p12_esc_range_h16<<<dim3((unsigned)((rows + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (__half*)out, e_start, rows, cols);
  }
}

void p12_moe_unpack_bf16_u16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* bases, void* out,
    int E, int rows, int cols, void* stream) {
  if (E <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t per_exp = (size_t)rows * cols;
  k_p12_moe_unpack_bf16_u16<<<dim3((unsigned)((per_exp + 255) / 256), (unsigned)E), 256, 0, s>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint32_t*)bases,
      (uint16_t*)out, per_exp);
  if (rowptr != nullptr) {
    k_p12_moe_esc_bf16_u16<<<dim3((unsigned)((rows + 255) / 256), (unsigned)E), 256, 0, s>>>(
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (uint16_t*)out, rows, cols);
  }
}

void p12_moe_fwd_bf16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_bases,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_bases,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  k_p12_moe_w13_act_bf16<<<dim3((N + 7) >> 3, top_k, M), 128, 0, s>>>(
      (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
      (const int*)w13_ecol, (const float*)w13_eval, (const uint32_t*)w13_bases,
      (const uint16_t*)x, (const int*)topk_ids, (uint16_t*)mid,
      E, N, H, top_k, act_type);
  k_p12_moe_w2_reduce_bf16<<<dim3((H + 7) >> 3, M), 128, 0, s>>>(
      (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
      (const int*)w2_ecol, (const float*)w2_eval, (const uint32_t*)w2_bases,
      (const uint16_t*)mid, (const int*)topk_ids, (const float*)topk_weights,
      (uint16_t*)out, E, H, N, top_k);
}

void p12_moe_unpack_range_bf16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* bases, void* out,
    int e_start, int e_count, int rows, int cols, void* stream) {
  if (e_count <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  k_p12_unpack_range_bf16_vec16<<<dim3((unsigned)((n16 + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint32_t*)bases,
      (uint16_t*)out, e_start, n16);
  if (rowptr != nullptr) {
    k_p12_esc_range_bf16<<<dim3((unsigned)((rows + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (uint16_t*)out, e_start, rows, cols);
  }
}
}


// ============================================================================
// Per-slot self-contained VMM blob MoE kernels (kt_kv_hot_lend p12 hot slots)
// TOP-15 EXPONENT LUT (handles bimodal distributions like Qwen3.5 exp=3 rows
// with ~0.01% escapes!) + ZERO-HOST-SYNC GPU PACKING + ATOMIC COMPACTION
//
// Layout of each slot e in blob [E, slot_stride] (all offsets 16-byte aligned):
//   w13_sm      : blob + e * slot_stride + 0                (2*I * H bytes)
//   w13_ex      : blob + e * slot_stride + off_w13_ex       (2*I * H/2 bytes)
//   w2_sm       : blob + e * slot_stride + off_w2_sm        (H * I bytes)
//   w2_ex       : blob + e * slot_stride + off_w2_ex        (H * I/2 bytes)
//   w13_rowspan : blob + e * slot_stride + off_w13_rowspan  (2*I * 8 bytes: uint32 off, uint32 len)
//   w2_rowspan  : blob + e * slot_stride + off_w2_rowspan   (H * 8 bytes: uint32 off, uint32 len)
//
// Per-layer fixed device buffers:
//   luts        : uint8_t  [E * 2 * 16]  (16B per matrix: top-15 exponents + lut[15]=0)
//   esc_ring    : uint32_t [ring_cap]    (low 16b = col, high 16b = bf16 bits)
//   esc_cursor  : uint32_t [2]           ([0] = write cursor, [1] = overflow counter)
// ============================================================================

__device__ __forceinline__ float decode_p12_lut(uint32_t sm, uint32_t code, const uint32_t lut[4]) {
  if (code == 15u) return 0.f;
  uint32_t exp = (lut[code >> 2] >> ((code & 3u) << 3)) & 0xFFu;
  uint32_t bits = ((sm & 0x80u) << 24) | (exp << 23) | ((sm & 0x7Fu) << 16);
  return __uint_as_float(bits);
}

__global__ void k_p12_find_lut_bf16(
    const uint16_t* __restrict__ w,
    size_t n_elems,
    uint8_t* __restrict__ out_lut) {
  __shared__ uint32_t hist[256];
  int tid = threadIdx.x;
  hist[tid] = 0;
  __syncthreads();
  const uint4* w4 = (const uint4*)w;
  size_t n8 = n_elems >> 3;
  for (size_t i = tid; i < n8; i += blockDim.x) {
    uint4 v = __ldg(w4 + i);
    uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint16_t a = (uint16_t)(ws[j] & 0xFFFFu);
      uint16_t b = (uint16_t)(ws[j] >> 16);
      if ((a & 0x7FFFu) != 0) atomicAdd(&hist[(a >> 7) & 0xFFu], 1u);
      if ((b & 0x7FFFu) != 0) atomicAdd(&hist[(b >> 7) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  if (tid == 0) {
    // Pick top-15 most frequent non-zero exponents (deterministic tie-break: lower exponent first)
    for (int k = 0; k < 15; ++k) {
      uint32_t best_c = 0;
      int best_e = 0;
      for (int e = 0; e < 256; ++e) {
        if (hist[e] > best_c) {
          best_c = hist[e];
          best_e = e;
        }
      }
      if (best_c > 0) {
        out_lut[k] = (uint8_t)best_e;
        hist[best_e] = 0;
      } else {
        out_lut[k] = 0;
      }
    }
    out_lut[15] = 0;
  }
}

__global__ void k_p12_pack_rows_bf16(
    const uint16_t* __restrict__ w,
    const uint8_t* __restrict__ d_lut,
    uint8_t* __restrict__ sm_out,
    uint8_t* __restrict__ ex_out,
    uint2* __restrict__ rowspan_out,
    uint32_t* __restrict__ esc_ring,
    uint32_t* __restrict__ esc_cursor,
    uint32_t ring_cap,
    int rows,
    int cols) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int tid = threadIdx.x;
  __shared__ uint8_t s_exp2code[256];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_off;
  s_exp2code[tid] = 15;
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  if (tid < 15) {
    uint8_t e = d_lut[tid];
    // Note: if multiple unused slots have e==0, only map if e!=0 or tid==0 (exact 0.0 is handled via (u & 0x7FFF) == 0)
    if (e != 0) s_exp2code[e] = (uint8_t)tid;
  }
  __syncthreads();

  int half_c = cols >> 1;
  const uint16_t* wr = w + (size_t)r * cols;
  uint8_t* smr = sm_out + (size_t)r * cols;
  uint8_t* exr = ex_out + (size_t)r * half_c;

  uint32_t local_cnt = 0;
  for (int p = tid; p < half_c; p += blockDim.x) {
    uint16_t u0 = wr[2 * p];
    uint16_t u1 = wr[2 * p + 1];
    uint8_t c0 = ((u0 & 0x7FFFu) == 0) ? 15 : s_exp2code[(u0 >> 7) & 0xFFu];
    uint8_t c1 = ((u1 & 0x7FFFu) == 0) ? 15 : s_exp2code[(u1 >> 7) & 0xFFu];
    bool esc0 = (c0 == 15);
    bool esc1 = (c1 == 15);
    smr[2 * p] = esc0 ? 0 : (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
    smr[2 * p + 1] = esc1 ? 0 : (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
    exr[p] = (uint8_t)(c0 | (c1 << 4));
    if (esc0 && (u0 & 0x7FFFu) != 0) local_cnt++;
    if (esc1 && (u1 & 0x7FFFu) != 0) local_cnt++;
  }
  if (local_cnt > 0) atomicAdd(&s_cnt, local_cnt);
  __syncthreads();

  uint32_t total = s_cnt;
  if (total == 0 || esc_ring == nullptr || esc_cursor == nullptr) {
    if (tid == 0) rowspan_out[r] = make_uint2(0u, 0u);
    return;
  }
  if (tid == 0) {
    uint32_t off = atomicAdd(&esc_cursor[0], total);
    if (off + total > ring_cap) {
      atomicAdd(&esc_cursor[1], 1u);
      s_off = 0xFFFFFFFFu;
      rowspan_out[r] = make_uint2(0u, 0u);
    } else {
      s_off = off;
      rowspan_out[r] = make_uint2(off, total);
    }
    s_cnt = 0;
  }
  __syncthreads();
  uint32_t base_off = s_off;
  if (base_off == 0xFFFFFFFFu) return;

  for (int p = tid; p < half_c; p += blockDim.x) {
    uint16_t u0 = wr[2 * p];
    uint16_t u1 = wr[2 * p + 1];
    if ((u0 & 0x7FFFu) != 0 && s_exp2code[(u0 >> 7) & 0xFFu] == 15) {
      uint32_t idx = atomicAdd(&s_cnt, 1u);
      esc_ring[base_off + idx] = ((uint32_t)u0 << 16) | (uint32_t)(2 * p);
    }
    if ((u1 & 0x7FFFu) != 0 && s_exp2code[(u1 >> 7) & 0xFFu] == 15) {
      uint32_t idx = atomicAdd(&s_cnt, 1u);
      esc_ring[base_off + idx] = ((uint32_t)u1 << 16) | (uint32_t)(2 * p + 1);
    }
  }
}

__global__ void k_p12_moe_hot_w13_act_bf16(
    const uint8_t* __restrict__ blob,
    const uint8_t* __restrict__ luts,
    const uint32_t* __restrict__ esc_ring,
    uint64_t slot_stride,
    uint64_t off_w13_ex,
    uint64_t off_w13_rowspan,
    const uint16_t* __restrict__ x,
    const int* __restrict__ topk_ids,
    uint16_t* __restrict__ mid,
    int E, int N, int H, int top_k, int act_type) {
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int r = blockIdx.x * 8 + hw;
  int k = blockIdx.y;
  int m = blockIdx.z;
  if (r >= N) return;
  int e = topk_ids[m * top_k + k];
  if ((unsigned)e >= (unsigned)E) {
    if (lane == 0) mid[(size_t)(m * top_k + k) * N + r] = 0;
    return;
  }
  uint4 l4 = __ldg(((const uint4*)luts) + 2 * e);
  uint32_t lut[4] = {l4.x, l4.y, l4.z, l4.w};
  const uint8_t* slot_base = blob + (size_t)e * slot_stride;
  const uint8_t* sm = slot_base;
  const uint8_t* ex = slot_base + off_w13_ex;
  int ru_local = r + N;
  const uint4* smg = (const uint4*)(sm + (size_t)r * H);
  const uint2* exg = (const uint2*)(ex + (size_t)r * (H >> 1));
  const uint4* smu = (const uint4*)(sm + (size_t)ru_local * H);
  const uint2* exu = (const uint2*)(ex + (size_t)ru_local * (H >> 1));
  const uint16_t* xm = x + (size_t)m * H;
  int h16 = H >> 4;
  float ag = 0.f, au = 0.f;
  for (int q = lane; q < h16; q += 16) {
    uint4 svg = __ldg(smg + q);
    uint2 evg = __ldg(exg + q);
    uint4 svu = __ldg(smu + q);
    uint2 evu = __ldg(exu + q);
    const uint4* xv = (const uint4*)(xm + (q << 4));
    uint4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
    uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    uint32_t sg[4] = {svg.x, svg.y, svg.z, svg.w};
    uint32_t cg[4] = {evg.x & 0xFFFFu, evg.x >> 16, evg.y & 0xFFFFu, evg.y >> 16};
    uint32_t su[4] = {svu.x, svu.y, svu.z, svu.w};
    uint32_t cu[4] = {evu.x & 0xFFFFu, evu.x >> 16, evu.y & 0xFFFFu, evu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float xf0 = bf16_to_f32((uint16_t)(xu[2 * j] & 0xFFFFu));
      float xf1 = bf16_to_f32((uint16_t)(xu[2 * j] >> 16));
      float xf2 = bf16_to_f32((uint16_t)(xu[2 * j + 1] & 0xFFFFu));
      float xf3 = bf16_to_f32((uint16_t)(xu[2 * j + 1] >> 16));
      uint32_t sbg = sg[j], cbg = cg[j], sbu = su[j], cbu = cu[j];
      ag = fmaf(decode_p12_lut(sbg & 0xFFu, cbg & 0xFu, lut), xf0, ag);
      ag = fmaf(decode_p12_lut((sbg >> 8) & 0xFFu, (cbg >> 4) & 0xFu, lut), xf1, ag);
      ag = fmaf(decode_p12_lut((sbg >> 16) & 0xFFu, (cbg >> 8) & 0xFu, lut), xf2, ag);
      ag = fmaf(decode_p12_lut((sbg >> 24) & 0xFFu, (cbg >> 12) & 0xFu, lut), xf3, ag);
      au = fmaf(decode_p12_lut(sbu & 0xFFu, cbu & 0xFu, lut), xf0, au);
      au = fmaf(decode_p12_lut((sbu >> 8) & 0xFFu, (cbu >> 4) & 0xFu, lut), xf1, au);
      au = fmaf(decode_p12_lut((sbu >> 16) & 0xFFu, (cbu >> 8) & 0xFu, lut), xf2, au);
      au = fmaf(decode_p12_lut((sbu >> 24) & 0xFFu, (cbu >> 12) & 0xFu, lut), xf3, au);
    }
  }
  const uint2* rs = (const uint2*)(slot_base + off_w13_rowspan);
  uint2 rsg = __ldg(rs + r);
  if (rsg.y > 0) {
    for (uint32_t i = lane; i < rsg.y; i += 16) {
      uint32_t pk = __ldg(esc_ring + rsg.x + i);
      ag = fmaf(bf16_to_f32((uint16_t)(pk >> 16)), bf16_to_f32(__ldg(xm + (pk & 0xFFFFu))), ag);
    }
  }
  uint2 rsu = __ldg(rs + ru_local);
  if (rsu.y > 0) {
    for (uint32_t i = lane; i < rsu.y; i += 16) {
      uint32_t pk = __ldg(esc_ring + rsu.x + i);
      au = fmaf(bf16_to_f32((uint16_t)(pk >> 16)), bf16_to_f32(__ldg(xm + (pk & 0xFFFFu))), au);
    }
  }
  for (int o = 8; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o, 16);
    au += __shfl_down_sync(0xffffffffu, au, o, 16);
  }
  if (lane == 0) {
    float act = (act_type == 0)
        ? (0.5f * ag * (1.0f + tanhf(0.7978845608028654f * (ag + 0.044715f * ag * ag * ag))))
        : (ag / (1.0f + expf(-ag)));
    mid[(size_t)(m * top_k + k) * N + r] = f32_to_bf16_rn(act * au);
  }
}

__global__ void k_p12_moe_hot_w2_reduce_bf16(
    const uint8_t* __restrict__ blob,
    const uint8_t* __restrict__ luts,
    const uint32_t* __restrict__ esc_ring,
    uint64_t slot_stride,
    uint64_t off_w2_sm,
    uint64_t off_w2_ex,
    uint64_t off_w2_rowspan,
    const uint16_t* __restrict__ mid,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint16_t* __restrict__ out,
    int E, int H, int N, int top_k) {
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int r = blockIdx.x * 8 + hw;
  int m = blockIdx.y;
  if (r >= H) return;
  float total = 0.f;
  int n16 = N >> 4;
  for (int k = 0; k < top_k; ++k) {
    int e = topk_ids[m * top_k + k];
    if ((unsigned)e >= (unsigned)E) continue;
    uint4 l4 = __ldg(((const uint4*)luts) + 2 * e + 1);
    uint32_t lut[4] = {l4.x, l4.y, l4.z, l4.w};
    const uint8_t* slot_base = blob + (size_t)e * slot_stride;
    const uint4* smr = (const uint4*)(slot_base + off_w2_sm + (size_t)r * N);
    const uint2* exr = (const uint2*)(slot_base + off_w2_ex + (size_t)r * (N >> 1));
    const uint16_t* xm = mid + (size_t)(m * top_k + k) * N;
    float acc = 0.f;
    for (int q = lane; q < n16; q += 16) {
      uint4 sv = __ldg(smr + q);
      uint2 ev = __ldg(exr + q);
      const uint4* xv = (const uint4*)(xm + (q << 4));
      uint4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
      uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
      uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t sb = s[j], cb = c[j];
        acc = fmaf(decode_p12_lut(sb & 0xFFu, cb & 0xFu, lut), bf16_to_f32((uint16_t)(xu[2 * j] & 0xFFFFu)), acc);
        acc = fmaf(decode_p12_lut((sb >> 8) & 0xFFu, (cb >> 4) & 0xFu, lut), bf16_to_f32((uint16_t)(xu[2 * j] >> 16)), acc);
        acc = fmaf(decode_p12_lut((sb >> 16) & 0xFFu, (cb >> 8) & 0xFu, lut), bf16_to_f32((uint16_t)(xu[2 * j + 1] & 0xFFFFu)), acc);
        acc = fmaf(decode_p12_lut((sb >> 24) & 0xFFu, (cb >> 12) & 0xFu, lut), bf16_to_f32((uint16_t)(xu[2 * j + 1] >> 16)), acc);
      }
    }
    const uint2* rs = (const uint2*)(slot_base + off_w2_rowspan);
    uint2 rsr = __ldg(rs + r);
    if (rsr.y > 0) {
      for (uint32_t i = lane; i < rsr.y; i += 16) {
        uint32_t pk = __ldg(esc_ring + rsr.x + i);
        acc = fmaf(bf16_to_f32((uint16_t)(pk >> 16)), bf16_to_f32(__ldg(xm + (pk & 0xFFFFu))), acc);
      }
    }
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o, 16);
    if (lane == 0) total = fmaf(acc, topk_weights[m * top_k + k], total);
  }
  if (lane == 0) out[(size_t)m * H + r] = f32_to_bf16_rn(total);
}

__global__ void k_p12_compact_esc_ring_bf16(
    uint8_t* __restrict__ blob,
    const int* __restrict__ active_mask,
    uint64_t slot_stride,
    uint64_t off_w13_rowspan,
    uint64_t off_w2_rowspan,
    int two_I,
    int H,
    int k_active,
    uint32_t* __restrict__ esc_ring,
    uint32_t* __restrict__ tmp_ring,
    uint32_t* __restrict__ esc_cursor,
    uint32_t ring_cap) {
  int tid = threadIdx.x;
  __shared__ uint32_t s_total;
  if (tid == 0) {
    uint32_t tot = 0;
    for (int e = 0; e < k_active; ++e) {
      if (active_mask != nullptr && active_mask[e] == 0) continue;
      uint8_t* slot = blob + (size_t)e * slot_stride;
      uint2* rs13 = (uint2*)(slot + off_w13_rowspan);
      uint2* rs2 = (uint2*)(slot + off_w2_rowspan);
      for (int r = 0; r < two_I; ++r) tot += rs13[r].y;
      for (int r = 0; r < H; ++r) tot += rs2[r].y;
    }
    s_total = tot;
  }
  __syncthreads();
  if (s_total > ring_cap) {
    if (tid == 0) atomicAdd(&esc_cursor[1], 1u);
    return;
  }
  uint32_t new_off = 0;
  for (int e = 0; e < k_active; ++e) {
    uint8_t* slot = blob + (size_t)e * slot_stride;
    uint2* rs13 = (uint2*)(slot + off_w13_rowspan);
    uint2* rs2 = (uint2*)(slot + off_w2_rowspan);
    if (active_mask != nullptr && active_mask[e] == 0) {
      for (int r = tid; r < two_I; r += blockDim.x) rs13[r] = make_uint2(0u, 0u);
      for (int r = tid; r < H; r += blockDim.x) rs2[r] = make_uint2(0u, 0u);
      continue;
    }
    uint2* rs_ptrs[2] = {rs13, rs2};
    int rs_lens[2] = {two_I, H};
    for (int p = 0; p < 2; ++p) {
      uint2* rs = rs_ptrs[p];
      int nrows = rs_lens[p];
      for (int r = 0; r < nrows; ++r) {
        uint2 sp = rs[r];
        uint32_t len = sp.y;
        if (len == 0) continue;
        uint32_t old_off = sp.x;
        for (uint32_t i = tid; i < len; i += blockDim.x) {
          tmp_ring[new_off + i] = esc_ring[old_off + i];
        }
        __syncthreads();
        if (tid == 0) rs[r] = make_uint2(new_off, len);
        new_off += len;
      }
    }
  }
  __syncthreads();
  for (uint32_t i = tid; i < new_off; i += blockDim.x) {
    esc_ring[i] = tmp_ring[i];
  }
  __syncthreads();
  if (tid == 0) {
    esc_cursor[0] = new_off;
    esc_cursor[1] = 0u;
  }
}

extern "C" {

void p12_pack_hot_slot_bf16_async(
    const void* w13_bf16,
    const void* w2_bf16,
    void* dst_slot_blob,
    void* out_lut_w13,
    void* out_lut_w2,
    void* esc_ring,
    void* esc_cursor,
    uint32_t ring_cap,
    uint64_t off_w13_ex,
    uint64_t off_w2_sm,
    uint64_t off_w2_ex,
    uint64_t off_w13_rowspan,
    uint64_t off_w2_rowspan,
    int two_I, int H, int I,
    void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  uint8_t* slot = (uint8_t*)dst_slot_blob;
  k_p12_find_lut_bf16<<<1, 256, 0, s>>>(
      (const uint16_t*)w13_bf16, (size_t)two_I * H, (uint8_t*)out_lut_w13);
  k_p12_pack_rows_bf16<<<two_I, 256, 0, s>>>(
      (const uint16_t*)w13_bf16, (const uint8_t*)out_lut_w13,
      slot, slot + off_w13_ex, (uint2*)(slot + off_w13_rowspan),
      (uint32_t*)esc_ring, (uint32_t*)esc_cursor, ring_cap, two_I, H);
  k_p12_find_lut_bf16<<<1, 256, 0, s>>>(
      (const uint16_t*)w2_bf16, (size_t)H * I, (uint8_t*)out_lut_w2);
  k_p12_pack_rows_bf16<<<H, 256, 0, s>>>(
      (const uint16_t*)w2_bf16, (const uint8_t*)out_lut_w2,
      slot + off_w2_sm, slot + off_w2_ex, (uint2*)(slot + off_w2_rowspan),
      (uint32_t*)esc_ring, (uint32_t*)esc_cursor, ring_cap, H, I);
}

void p12_moe_hot_fwd_bf16(
    const void* blob,
    const void* luts,
    const void* esc_ring,
    uint64_t slot_stride,
    uint64_t off_w13_ex,
    uint64_t off_w2_sm,
    uint64_t off_w2_ex,
    uint64_t off_w13_rowspan,
    uint64_t off_w2_rowspan,
    const void* x,
    const void* topk_ids,
    const void* topk_weights,
    void* mid,
    void* out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  k_p12_moe_hot_w13_act_bf16<<<dim3((N + 7) >> 3, top_k, M), 128, 0, s>>>(
      (const uint8_t*)blob, (const uint8_t*)luts, (const uint32_t*)esc_ring,
      slot_stride, off_w13_ex, off_w13_rowspan,
      (const uint16_t*)x, (const int*)topk_ids, (uint16_t*)mid,
      E, N, H, top_k, act_type);
  k_p12_moe_hot_w2_reduce_bf16<<<dim3((H + 7) >> 3, M), 128, 0, s>>>(
      (const uint8_t*)blob, (const uint8_t*)luts, (const uint32_t*)esc_ring,
      slot_stride, off_w2_sm, off_w2_ex, off_w2_rowspan,
      (const uint16_t*)mid, (const int*)topk_ids, (const float*)topk_weights, (uint16_t*)out,
      E, H, N, top_k);
}

void p12_compact_esc_ring_bf16(
    void* blob,
    const void* active_mask,
    uint64_t slot_stride,
    uint64_t off_w13_rowspan,
    uint64_t off_w2_rowspan,
    int two_I,
    int H,
    int k_active,
    void* esc_ring,
    void* tmp_ring,
    void* esc_cursor,
    uint32_t ring_cap,
    void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  k_p12_compact_esc_ring_bf16<<<1, 256, 0, s>>>(
      (uint8_t*)blob, (const int*)active_mask, slot_stride, off_w13_rowspan, off_w2_rowspan,
      two_I, H, k_active,
      (uint32_t*)esc_ring, (uint32_t*)tmp_ring, (uint32_t*)esc_cursor, ring_cap);
}

} // extern "C"

// ============================================================================
// Unified kt-kernel P12B arena BF16 unpack (CUDA-Graph-safe)
//
// Reads kt-kernel's 64-byte P12ArenaHeader (magic "P12B" v1) directly from
// DMA'd expert slots and unpacks into BF16 without duplicating host RAM.
// ============================================================================

__device__ __forceinline__ void p12_stream_decode4_bf16x2(
    uint32_t sm4, uint32_t c4, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t& bf01, uint32_t& bf23) {
  const uint32_t sel = c4 & 0x7777u;
  const uint32_t e_lo = __byte_perm(w0, w1, sel);
  const uint32_t e_hi = __byte_perm(w2, w3, sel);
  const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (c4 >> 1) & 0x4444u);
  const uint32_t exp4 = (e_lo & ~m) | (e_hi & m);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
}

__device__ __forceinline__ uint32_t p12_pack_lo_nibs(uint32_t w) {
  const uint32_t m = (w & 0x000F000Fu) | ((w >> 4) & 0x00F000F0u);
  return (m & 0x00FFu) | ((m >> 8) & 0xFF00u);
}

__global__ void __launch_bounds__(256, 4) k_p12_unpack_arena_rows_vec32_bf16(
    const uint8_t* __restrict__ src_raw,
    uint16_t* __restrict__ dst_bf16,
    size_t src_exp_stride,
    size_t dst_exp_stride,
    int src_row_start,
    int dst_row_start,
    int copy_rows,
    int cols) {
  const int e = (int)blockIdx.y;
  const int chunks_per_row = cols >> 5;
  const size_t total_chunks = (size_t)copy_rows * (size_t)chunks_per_row;
  const size_t q = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (q >= total_chunks) return;

  const int r_loc = (int)(q / (size_t)chunks_per_row);
  const int c32 = (int)(q - (size_t)r_loc * (size_t)chunks_per_row) << 5;

  const uint8_t* exp_base = src_raw + (size_t)e * src_exp_stride;
  const uint32_t* hdr = reinterpret_cast<const uint32_t*>(exp_base);
  const uint32_t off_sm = __ldg(hdr + 7);
  const uint32_t off_ex = __ldg(hdr + 8);
  const uint4 lv = __ldg(reinterpret_cast<const uint4*>(exp_base + 48));

  const size_t r_src = (size_t)(src_row_start + r_loc);
  const size_t sm_off = (size_t)off_sm + r_src * (size_t)cols + (size_t)c32;
  const size_t ex_off = (size_t)off_ex + r_src * (size_t)(cols >> 1) + (size_t)(c32 >> 1);

  const uint4 sm0 = __ldg(reinterpret_cast<const uint4*>(exp_base + sm_off));
  const uint4 sm1 = __ldg(reinterpret_cast<const uint4*>(exp_base + sm_off + 16));
  const uint4 ex16 = __ldg(reinterpret_cast<const uint4*>(exp_base + ex_off));

  uint4 o0, o1, o2, o3;
  p12_stream_decode4_bf16x2(sm0.x, p12_pack_lo_nibs(ex16.x),      lv.x, lv.y, lv.z, lv.w, o0.x, o0.y);
  p12_stream_decode4_bf16x2(sm0.y, p12_pack_lo_nibs(ex16.y),      lv.x, lv.y, lv.z, lv.w, o0.z, o0.w);
  p12_stream_decode4_bf16x2(sm0.z, p12_pack_lo_nibs(ex16.z),      lv.x, lv.y, lv.z, lv.w, o1.x, o1.y);
  p12_stream_decode4_bf16x2(sm0.w, p12_pack_lo_nibs(ex16.w),      lv.x, lv.y, lv.z, lv.w, o1.z, o1.w);
  p12_stream_decode4_bf16x2(sm1.x, p12_pack_lo_nibs(ex16.x >> 4), lv.x, lv.y, lv.z, lv.w, o2.x, o2.y);
  p12_stream_decode4_bf16x2(sm1.y, p12_pack_lo_nibs(ex16.y >> 4), lv.x, lv.y, lv.z, lv.w, o2.z, o2.w);
  p12_stream_decode4_bf16x2(sm1.z, p12_pack_lo_nibs(ex16.z >> 4), lv.x, lv.y, lv.z, lv.w, o3.x, o3.y);
  p12_stream_decode4_bf16x2(sm1.w, p12_pack_lo_nibs(ex16.w >> 4), lv.x, lv.y, lv.z, lv.w, o3.z, o3.w);

  const size_t r_dst = (size_t)(dst_row_start + r_loc);
  uint4* d4 = reinterpret_cast<uint4*>(dst_bf16 + (size_t)e * dst_exp_stride + r_dst * (size_t)cols + (size_t)c32);
  d4[0] = o0;
  d4[1] = o1;
  d4[2] = o2;
  d4[3] = o3;
}

__global__ void __launch_bounds__(256, 4) k_p12_unpack_arena_slice_scalar_bf16(
    const uint8_t* __restrict__ src_raw,
    uint16_t* __restrict__ dst_bf16,
    size_t src_exp_stride,
    size_t dst_exp_stride,
    int dst_row_stride,
    int src_row_start,
    int dst_row_start,
    int copy_rows,
    int src_col_start,
    int dst_col_start,
    int copy_cols,
    int src_cols) {
  const int e = (int)blockIdx.y;
  const size_t total = (size_t)copy_rows * (size_t)copy_cols;
  const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (idx >= total) return;

  const int r_loc = (int)(idx / (size_t)copy_cols);
  const int c_loc = (int)(idx - (size_t)r_loc * (size_t)copy_cols);
  const int r_src = src_row_start + r_loc;
  const int c_src = src_col_start + c_loc;

  const uint8_t* exp_base = src_raw + (size_t)e * src_exp_stride;
  const uint32_t* hdr = reinterpret_cast<const uint32_t*>(exp_base);
  const uint32_t off_sm = __ldg(hdr + 7);
  const uint32_t off_ex = __ldg(hdr + 8);
  const uint8_t* lut = exp_base + 48;

  const uint8_t sm = __ldg(exp_base + off_sm + (size_t)r_src * (size_t)src_cols + (size_t)c_src);
  const int ex_row_bytes = (src_cols + 1) >> 1;
  const uint8_t* ex_row = exp_base + off_ex + (size_t)r_src * (size_t)ex_row_bytes;
  const int k32 = src_cols & ~31;
  uint8_t code;
  if (c_src < k32) {
    const int c32 = c_src & ~31;
    const int rem = c_src & 31;
    const uint8_t b = __ldg(ex_row + (c32 >> 1) + (rem & 15));
    code = (rem < 16) ? (b & 0x0Fu) : (b >> 4);
  } else {
    const uint8_t b = __ldg(ex_row + (c_src >> 1));
    code = (c_src & 1) ? (b >> 4) : (b & 0x0Fu);
  }
  const uint8_t exp = __ldg(lut + code);
  const uint16_t bf16 = (uint16_t)((sm & 0x7Fu) | ((exp & 1u) << 7)) |
                        ((uint16_t)((sm & 0x80u) | (exp >> 1)) << 8);
  dst_bf16[(size_t)e * dst_exp_stride +
           (size_t)(dst_row_start + r_loc) * (size_t)dst_row_stride +
           (size_t)(dst_col_start + c_loc)] = bf16;
}

__global__ void __launch_bounds__(256, 4) k_p12_apply_arena_esc_bf16(
    const uint8_t* __restrict__ src_raw,
    uint16_t* __restrict__ dst_bf16,
    size_t src_exp_stride,
    size_t dst_exp_stride,
    int dst_row_stride,
    int src_row_start,
    int dst_row_start,
    int copy_rows,
    int src_col_start,
    int dst_col_start,
    int copy_cols,
    int src_cols) {
  const int e = (int)blockIdx.y;
  const uint8_t* exp_base = src_raw + (size_t)e * src_exp_stride;
  const uint32_t* hdr = reinterpret_cast<const uint32_t*>(exp_base);
  const uint32_t esc_count = __ldg(hdr + 5);
  const uint32_t esc_cap = __ldg(hdr + 6);
  const uint32_t n_esc = esc_count < esc_cap ? esc_count : esc_cap;
  if (n_esc == 0) return;

  const uint32_t off_esc_idx = __ldg(hdr + 10);
  const uint32_t off_esc_val = __ldg(hdr + 11);
  const uint32_t* esc_idx = reinterpret_cast<const uint32_t*>(exp_base + off_esc_idx);
  const uint16_t* esc_val = reinterpret_cast<const uint16_t*>(exp_base + off_esc_val);

  const uint32_t stride = (uint32_t)gridDim.x * (uint32_t)blockDim.x;
  for (uint32_t i = (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x; i < n_esc; i += stride) {
    const uint32_t flat = __ldg(esc_idx + i);
    const int r = (int)(flat / (uint32_t)src_cols);
    const int c = (int)(flat - (uint32_t)r * (uint32_t)src_cols);
    if (r >= src_row_start && r < src_row_start + copy_rows &&
        c >= src_col_start && c < src_col_start + copy_cols) {
      const size_t dr = (size_t)(dst_row_start + (r - src_row_start));
      const size_t dc = (size_t)(dst_col_start + (c - src_col_start));
      dst_bf16[(size_t)e * dst_exp_stride + dr * (size_t)dst_row_stride + dc] = __ldg(esc_val + i);
    }
  }
}

extern "C" {

void p12_unpack_arena_mat_bf16(
    const void* src_raw,
    void* dst_bf16,
    int n,
    size_t src_exp_stride,
    size_t dst_exp_stride,
    int dst_row_stride,
    int src_row_start,
    int dst_row_start,
    int copy_rows,
    int src_col_start,
    int dst_col_start,
    int copy_cols,
    int src_cols,
    void* stream) {
  if (n <= 0 || copy_rows <= 0 || copy_cols <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  const bool fast_vec32 = (src_col_start == 0 && dst_col_start == 0 &&
                           copy_cols == src_cols && dst_row_stride == src_cols &&
                           (src_cols & 31) == 0);
  if (fast_vec32) {
    const size_t total_chunks = (size_t)copy_rows * (size_t)(src_cols >> 5);
    k_p12_unpack_arena_rows_vec32_bf16<<<dim3((unsigned)((total_chunks + 255) / 256), (unsigned)n), 256, 0, s>>>(
        (const uint8_t*)src_raw, (uint16_t*)dst_bf16,
        src_exp_stride, dst_exp_stride,
        src_row_start, dst_row_start, copy_rows, src_cols);
  } else {
    const size_t total = (size_t)copy_rows * (size_t)copy_cols;
    k_p12_unpack_arena_slice_scalar_bf16<<<dim3((unsigned)((total + 255) / 256), (unsigned)n), 256, 0, s>>>(
        (const uint8_t*)src_raw, (uint16_t*)dst_bf16,
        src_exp_stride, dst_exp_stride, dst_row_stride,
        src_row_start, dst_row_start, copy_rows,
        src_col_start, dst_col_start, copy_cols, src_cols);
  }
  k_p12_apply_arena_esc_bf16<<<dim3(2, (unsigned)n), 256, 0, s>>>(
      (const uint8_t*)src_raw, (uint16_t*)dst_bf16,
      src_exp_stride, dst_exp_stride, dst_row_stride,
      src_row_start, dst_row_start, copy_rows,
      src_col_start, dst_col_start, copy_cols, src_cols);
}

} // extern "C"
