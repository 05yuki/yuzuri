// rev 2026-10-12: KT_PTR_TABLE (W as a per-slot pointer table for KV-lent hot experts); 10-11: ggml IQ3_S grid
// Generated from sgl-kernel csrc/quantization/gguf
// (vllm / llama.cpp b2899 port). Multi-token GGUF MoE GEMV for the KT hot experts.
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/extension.h>

#define SGLANG_SHFL_XOR_SYNC(mask, var, lane_mask) __shfl_xor_sync((mask), (var), (lane_mask))
#define SGLANG_SHFL_XOR_SYNC_WIDTH(mask, var, lane_mask, width) __shfl_xor_sync((mask), (var), (lane_mask), (width))
#define WARP_SIZE 32
#define DISPATCH_CASE_FLOAT_TYPES(...)                 \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__) \
  AT_DISPATCH_CASE(at::ScalarType::Half, __VA_ARGS__)  \
  AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__)
#define DISPATCH_FLOAT_TYPES(TYPE, NAME, ...) AT_DISPATCH_SWITCH(TYPE, NAME, DISPATCH_CASE_FLOAT_TYPES(__VA_ARGS__))
#ifndef KT_RPW
#define KT_RPW 4  // output rows per warp
#endif
#ifndef KT_MAXM
#define KT_MAXM 4  // tokens per window; an expert appears at most once per token
#endif
#ifndef KT_PER_ROUTE
#define KT_PER_ROUTE 0  // 1: no window, one route per row block (moe_a8_vec_routes)
#endif
#ifndef KT_PTR_TABLE
#define KT_PTR_TABLE 0  // 1: W is an int64 table of per-slot weight addresses
#endif

#include "ggml-common.h"
#include "vecdotq.cuh"

// Q1_0 (ggml type 41): 128 values a block, one fp16 scale, 1-bit codes,
// value = bit ? +d : -d. 4 threads per block (QI1_0=4): each thread processes
// 32 elements (4 bytes of qs) against one Q8_1 block.
#define QK1_0 128
#define QI1_0 4
#define VDR_Q1_0_Q8_1_MMVQ 1
typedef struct {
  half d;
  uint8_t qs[QK1_0 / 8];
} block_q1_0;
static_assert(sizeof(block_q1_0) == 18, "wrong q1_0 block size");

static __device__ __forceinline__ float vec_dot_q1_0_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& iqs) {
  const block_q1_0* bq = (const block_q1_0*)vbq;
  const uint8_t* q8 = bq->qs + iqs * 4;
  const block_q8_1* y = bq8_1 + iqs;
  const int* u = (const int*)y->qs;
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int q = (int)q8[j * 2] | ((int)q8[j * 2 + 1] << 8);
    const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0);
    const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2);
    const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >> 0);
    const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >> 0);
    const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
    const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
    const int v0 = __byte_perm(s0, s1, 0x5410);
    const int v1 = __byte_perm(s0, s1, 0x7632);
    const int v2 = __byte_perm(s2, s3, 0x5410);
    const int v3 = __byte_perm(s2, s3, 0x7632);
    sumi = __dp4a(v0, u[j * 4 + 0], sumi);
    sumi = __dp4a(v1, u[j * 4 + 1], sumi);
    sumi = __dp4a(v2, u[j * 4 + 2], sumi);
    sumi = __dp4a(v3, u[j * 4 + 3], sumi);
  }
  return __half2float(bq->d) * __low2float(y->ds) * (float)sumi;
}

// Q2_0 (ggml type 42): 64 values a block, one fp16 scale, 2-bit codes, value =
// code - 1. Byte b of qs holds elements 4b..4b+3 (code s at bits 2s). One
// thread takes 4 bytes (16 elements) against half a q8_1 block. The -1 is
// taken as (sum of code * y) - (sum of y): subtracting 1 per byte inside a
// packed int would borrow across bytes.
#define QK2_0 64
#define QR2_0 4
#define QI2_0 (QK2_0 / (4 * QR2_0))
#define VDR_Q2_0_Q8_1_MMVQ 1
typedef struct {
  half d;
  uint8_t qs[QK2_0 / 4];
} block_q2_0;
static_assert(sizeof(block_q2_0) == 18, "wrong q2_0 block size");

static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& iqs) {
  const block_q2_0* bq = (const block_q2_0*)vbq;
  const uint8_t* q = bq->qs + 4 * iqs;  // blocks are 18 bytes: no aligned int loads
  const block_q8_1* y = bq8_1 + (iqs >> 1);
  const int* u = (const int*)y->qs + (iqs & 1) * 4;
  int sumi = 0, sumy = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int c = q[b];
    const int packed = (c & 3) | (((c >> 2) & 3) << 8) | (((c >> 4) & 3) << 16) | (((c >> 6) & 3) << 24);
    sumi = __dp4a(packed, u[b], sumi);
    sumy = __dp4a(0x01010101, u[b], sumy);
  }
  return __half2float(bq->d) * __low2float(y->ds) * (float)(sumi - sumy);
}

// copied from
// https://github.com/vllm-project/vllm/blob/4492e3a55428e161ca8db381edc28263e5da4c8d/csrc/quantization/gguf/moe_vec.cuh
// copied and adapted from
// https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmvq.cu
// The rows of one warp against NM activations. NM is a compile-time count so the
// member loop has no condition in it: the weight-side work of vec_dot (loads,
// grid lookups, sign and bit unpacking) is the same for every member and the
// compiler computes it once per block instead of once per member.
template <int NM, typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
static __device__ __forceinline__ void moe_vec_q_rows(
    const block_q_t* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* members,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int row0) {
  const int blocks_per_row = ncols / qk;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;
  const block_q8_1* ys[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    ys[m] = (const block_q8_1*)(((const int*)vy) + (members[m] / topk) * token_stride);
  }
  float tmp[NM][KT_RPW];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
#pragma unroll
    for (int r = 0; r < KT_RPW; ++r) {
      tmp[m][r] = 0.0f;
    }
  }
  for (auto i = threadIdx.x / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
    const int iby = i * (qk / QK8_1);  // y block index that aligns with ibx
    const int iqs = vdr * (threadIdx.x % (qi / vdr));  // x block quant index when casting the quants to int
#pragma unroll
    for (int r = 0; r < KT_RPW; ++r) {
      if (row0 + r < nrows) {
        const int ibx = (row0 + r) * blocks_per_row + i;  // x block index
#pragma unroll
        for (int m = 0; m < NM; ++m) {
          tmp[m][r] += vec_dot_q_cuda(&x[ibx], &ys[m][iby], iqs);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < NM; ++m) {
#pragma unroll
    for (int r = 0; r < KT_RPW; ++r) {
      if (row0 + r < nrows) {
        float t = tmp[m][r];
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
          t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
        }
        if (threadIdx.x == 0) {
          dst[members[m] * nrows + row0 + r] = t;
        }
      }
    }
  }
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
static __global__ void moe_vec_q(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* topk_ids,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride) {
  // KT_RPW rows per warp, interleaved so their loads overlap
  const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * KT_RPW;
  const int routes = gridDim.z;
  const int p = blockIdx.z;
  const int expert = topk_ids[p];

  if (row0 >= nrows) {
    return;
  }
  // the expert is on the CPU: this route contributes nothing (its weight is 0)
  if (expert < 0) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < KT_RPW; ++r) {
        if (row0 + r < nrows) {
          dst[p * nrows + row0 + r] = 0;
        }
      }
    }
    return;
  }
  int members[KT_MAXM];
  int nm = 0;
#if KT_PER_ROUTE
  // per-route build (any number of tokens): every route computes its own rows,
  // sgl-kernel ggml_moe_a8_vec's work split; one member runs the same sums in the
  // same order as that member of a window
  (void)routes;
  members[nm++] = p;
#else
  // the first route of this expert computes all of them
  for (int q = 0; q < p; ++q) {
    if (topk_ids[q] == expert) {
      return;
    }
  }
  // more routes of this expert than a window holds (KT_GPU_MASK_ZERO sends every CPU route to
  // expert 0 at weight 0: 5-6 of a token's 6, 10-25): the rest in further passes, so no row of
  // dst is left unwritten (an unwritten row is torch.empty's garbage, and NaN * 0 is NaN)
  int next = p;
  while (next < routes) {
  nm = 0;
  for (int q = next; q < routes; ++q) {
    next = q + 1;
    if (topk_ids[q] == expert) {
      members[nm++] = q;
      if (nm == KT_MAXM) {
        break;
      }
    }
  }
  if (nm == 0) {
    break;
  }
#endif
#if KT_PTR_TABLE
  // vx is a per-slot pointer table (int64): slots in borrowed memory live anywhere
  const block_q_t* x = (const block_q_t*)(((const long long*)vx)[expert]);
#else
  const block_q_t* x = ((const block_q_t*)vx) + expert * nrows * (ncols / qk);
#endif
#define KT_ROWS(n) moe_vec_q_rows<n, scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda>( \
      x, vy, dst, members, topk, ncols, nrows, token_stride, row0)
  switch (nm) {
    case 1: KT_ROWS(1); break;
#if KT_MAXM >= 2
    case 2: KT_ROWS(2); break;
#endif
#if KT_MAXM >= 3
    case 3: KT_ROWS(3); break;
#endif
#if KT_MAXM >= 4
    case 4: KT_ROWS(4); break;
#endif
#if KT_MAXM >= 5
    case 5: KT_ROWS(5); break;
#endif
#if KT_MAXM >= 6
    case 6: KT_ROWS(6); break;
#endif
#if KT_MAXM >= 7
    case 7: KT_ROWS(7); break;
#endif
#if KT_MAXM >= 8
    case 8: KT_ROWS(8); break;
#endif
  }
#if !KT_PER_ROUTE
  }
#endif
#undef KT_ROWS
}

template <typename scalar_t>
static void moe_vec_q4_0_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q4_1_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q5_0_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q5_1_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q8_0_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q1_0_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK1_0, QI1_0, block_q1_0, VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q2_0_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q2_K_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q3_K_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q4_K_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q5_K_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_q6_K_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq2_xxs_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq2_xs_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq2_s_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq3_xxs_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq1_s_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq1_m_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq4_nl_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_mxfp4_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_Q4_0_Q8_1_MMVQ, vec_dot_mxfp4_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq4_xs_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

template <typename scalar_t>
static void moe_vec_iq3_s_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int token_stride,
    cudaStream_t stream) {
  const int block_num_y = (nrows + GGML_CUDA_MMV_Y * KT_RPW - 1) / (GGML_CUDA_MMV_Y * KT_RPW);
  const dim3 block_nums(block_num_y, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  moe_vec_q<scalar_t, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1>
      <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
}

// Q8 gemv
template <typename scalar_t>
static __global__ void
quantize_q8_1(const scalar_t* __restrict__ x, void* __restrict__ vy, const int kx, const int kx_padded) {
  const auto ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const auto iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1* y = (block_q8_1*)vy;

  const int ib = i_padded / QK8_1;   // block index
  const int iqs = i_padded % QK8_1;  // quant index

  const float xi = ix < kx ? static_cast<float>(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), amax, mask, 32));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), sum, mask, 32);
  }

  const float d = amax / 127;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds.x = __float2half(d);
  y[ib].ds.y = __float2half(sum);
}

template <typename scalar_t>
static void quantize_row_q8_1_cuda(const scalar_t* x, void* vy, const int kx, const int ky, cudaStream_t stream) {
  const int64_t kx_padded = (kx + 512 - 1) / 512 * 512;
  const int block_num_x = (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  constexpr int MAX_BLOCK_SIZE = 65535;
  for (int off = 0; off < ky; off += MAX_BLOCK_SIZE) {
    const int num_blocks_y = std::min(ky, off + MAX_BLOCK_SIZE) - off;
    const dim3 num_blocks(block_num_x, num_blocks_y, 1);
    const dim3 block_size(CUDA_DEQUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(
        &x[off * kx], (int32_t*)vy + off * (kx_padded / 32 * 9), kx, kx_padded);
  }
}


torch::Tensor kt_moe_a8_vec_multi(
    torch::Tensor X,  // input
    torch::Tensor W,  // expert weights
    torch::Tensor topk_ids,
    int64_t top_k,
    int64_t type,
    int64_t row,
    int64_t tokens) {
  int col = X.sizes()[1];
  const int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({tokens * top_k, row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({tokens, padded / 32 * 9}, options);
  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_moe_vec_a8", [&] {
    quantize_row_q8_1_cuda<scalar_t>((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, tokens, stream);
    switch (type) {
      case 2:
        moe_vec_q4_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 3:
        moe_vec_q4_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 6:
        moe_vec_q5_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 7:
        moe_vec_q5_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 8:
        moe_vec_q8_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 41:
        moe_vec_q1_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 42:
        moe_vec_q2_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 10:
        moe_vec_q2_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 11:
        moe_vec_q3_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 12:
        moe_vec_q4_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 13:
        moe_vec_q5_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 14:
        moe_vec_q6_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 16:
        moe_vec_iq2_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 17:
        moe_vec_iq2_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 18:
        moe_vec_iq3_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 19:
        moe_vec_iq1_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 20:
        moe_vec_iq4_nl_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 21:
        moe_vec_iq3_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 22:
        moe_vec_iq2_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 23:
        moe_vec_iq4_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 29:
        moe_vec_iq1_m_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 39:
        moe_vec_mxfp4_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
    }
  });
  return Y;
}

#if !KT_PTR_TABLE && !KT_PER_ROUTE
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

// Tiny 4-thread persistent copy helper (3 background workers + caller) to copy unpinned
// expert weights into pinned staging at ~130 GB/s (~23 us per 3 MB tensor) without ever
// calling cudaHostRegister (which splits 2 MB HugePages and hurts CPU TLB performance).
struct KtCopyPool {
  static constexpr int kWorkers = 3;
  static constexpr int kTotal = kWorkers + 1;
  std::mutex mu;
  std::condition_variable cv_go, cv_done;
  uint64_t gen = 0;
  int remaining = 0;
  char* dst = nullptr;
  const char* src = nullptr;
  size_t total_bytes = 0;
  std::thread ths[kWorkers];

  KtCopyPool() {
    for (int w = 0; w < kWorkers; ++w) {
      ths[w] = std::thread([this, w]() {
        uint64_t my_gen = 0;
        for (;;) {
          char* d;
          const char* s;
          size_t n;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv_go.wait(lk, [&] { return gen != my_gen; });
            my_gen = gen;
            d = dst;
            s = src;
            n = total_bytes;
          }
          size_t chunk = (n + kTotal - 1) / kTotal;
          size_t off = (size_t)(w + 1) * chunk;
          if (off < n) {
            size_t len = (off + chunk > n) ? (n - off) : chunk;
            memcpy(d + off, s + off, len);
          }
          {
            std::lock_guard<std::mutex> lk(mu);
            if (--remaining == 0) cv_done.notify_one();
          }
        }
      });
      ths[w].detach();
    }
  }

  void copy(void* d, const void* s, size_t n) {
    if (n < 262144) {
      memcpy(d, s, n);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      dst = (char*)d;
      src = (const char*)s;
      total_bytes = n;
      remaining = kWorkers;
      gen++;
    }
    cv_go.notify_all();
    size_t chunk = (n + kTotal - 1) / kTotal;
    memcpy(d, s, chunk < n ? chunk : n);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return remaining == 0; });
  }
};

static KtCopyPool& _kt_copy_pool() {
  static KtCopyPool* pool = new KtCopyPool();
  return *pool;
}

__global__ void _kt_hybrid_silu_mul_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ out, int N, float swiglu_limit) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    float g = gate[i];
    float u = up[i];
    if (swiglu_limit > 0.0f) {
      g = g < swiglu_limit ? g : swiglu_limit;
      u = u < -swiglu_limit ? -swiglu_limit : (u > swiglu_limit ? swiglu_limit : u);
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
  }
}

__global__ void _kt_hybrid_accum_f32(float* __restrict__ acc, const float* __restrict__ y, float w, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < K) {
    acc[i] += w * y[i];
  }
}

static inline bool _kt_hybrid_dispatch_f32(
    int type, const void* W, const void* qX, float* Y, const int* d_ids0,
    int col, int row, int stride, cudaStream_t stream) {
  switch (type) {
    case 2:  moe_vec_q4_0_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 3:  moe_vec_q4_1_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 6:  moe_vec_q5_0_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 7:  moe_vec_q5_1_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 8:  moe_vec_q8_0_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 10: moe_vec_q2_K_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 11: moe_vec_q3_K_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 12: moe_vec_q4_K_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 13: moe_vec_q5_K_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 14: moe_vec_q6_K_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 16: moe_vec_iq2_xxs_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 17: moe_vec_iq2_xs_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 18: moe_vec_iq3_xxs_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 19: moe_vec_iq1_s_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 20: moe_vec_iq4_nl_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 21: moe_vec_iq3_s_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 22: moe_vec_iq2_s_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 23: moe_vec_iq4_xs_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 29: moe_vec_iq1_m_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 39: moe_vec_mxfp4_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 41: moe_vec_q1_0_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    case 42: moe_vec_q2_0_q8_1_cuda<float>(W, qX, Y, d_ids0, 1, 1, col, row, stride, stream); return true;
    default: return false;
  }
}

struct KtHybridState {
  bool ready = false;
  int dev = -1;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t done_ev = nullptr;
  cudaEvent_t ev_w13 = nullptr;
  cudaEvent_t ev_w2 = nullptr;
  cudaEvent_t ev_comp_done = nullptr;
  cudaEvent_t ev_stage_done[2] = {nullptr, nullptr};
  // Optional CUDA event breakdown (enabled when KT_PCIE_BREAKDOWN=1)
  bool breakdown_on = false;
  cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr, ev_t3 = nullptr;
  cudaEvent_t ev_copy_s = nullptr, ev_copy_e = nullptr;
  uint64_t bd_calls = 0;
  double bd_h2d_dma_us = 0.0, bd_wait_w13_us = 0.0, bd_comp_us = 0.0, bd_d2h_us = 0.0, bd_gpu_us = 0.0;

  void dump_bd() {
    if (bd_calls > 0) {
      fprintf(stderr, "[kt-pcie-bd] calls=%llu gpu_tot=%.0fus (copy_dma=%.0fus t0_t1=%.0fus comp+w2=%.0fus d2h=%.0fus)\n",
              (unsigned long long)bd_calls,
              bd_gpu_us / bd_calls, bd_h2d_dma_us / bd_calls, bd_wait_w13_us / bd_calls,
              bd_comp_us / bd_calls, bd_d2h_us / bd_calls);
      fflush(stderr);
    }
  }
  void* d_w13 = nullptr;
  size_t w13_cap = 0;
  void* d_w2 = nullptr;
  size_t w2_cap = 0;
  float* d_x = nullptr;
  float* d_gate = nullptr;
  float* d_up = nullptr;
  float* d_act = nullptr;
  float* d_tmp = nullptr;
  float* d_acc = nullptr;
  int* d_qx = nullptr;
  int* d_qa = nullptr;
  int* d_ids0 = nullptr;
  float* h_x = nullptr;
  float* h_out = nullptr;
  void* h_w13[2] = {nullptr, nullptr};
  void* h_w2[2] = {nullptr, nullptr};
  int K_cap = 0;
  int N_cap = 0;
  bool in_flight = false;

  // Must be called ONCE at startup (outside any CUDA graph capture or stream wait).
  // Never allocates or calls synchronous CUDA APIs inside kt_pcie_hybrid_run().
  bool init(int device_id, int K, int N, size_t w13_bytes, size_t w2_bytes) {
    if (ready && dev == device_id && K <= K_cap && N <= N_cap && w13_bytes <= w13_cap && w2_bytes <= w2_cap) {
      return true;
    }
    if (cudaSetDevice(device_id) != cudaSuccess) return false;
    if (dev != device_id) {
      dev = device_id;
      int least_p = 0, greatest_p = 0;
      cudaDeviceGetStreamPriorityRange(&least_p, &greatest_p);
      if (!stream) {
        if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least_p) != cudaSuccess) return false;
      }
      if (!copy_stream) {
        const char* hi = getenv("KT_PCIE_COPY_HI");
        int cp_prio = (hi && hi[0] == '1') ? greatest_p : least_p;
        if (cudaStreamCreateWithPriority(&copy_stream, cudaStreamNonBlocking, cp_prio) != cudaSuccess) return false;
      }
      if (!done_ev && cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) != cudaSuccess) return false;
      if (!ev_w13 && cudaEventCreateWithFlags(&ev_w13, cudaEventDisableTiming) != cudaSuccess) return false;
      if (!ev_w2 && cudaEventCreateWithFlags(&ev_w2, cudaEventDisableTiming) != cudaSuccess) return false;
      if (!ev_comp_done && cudaEventCreateWithFlags(&ev_comp_done, cudaEventDisableTiming) != cudaSuccess) return false;
      for (int b = 0; b < 2; ++b) {
        if (!ev_stage_done[b] && cudaEventCreateWithFlags(&ev_stage_done[b], cudaEventDisableTiming) != cudaSuccess) return false;
      }
      const char* bd_env = getenv("KT_PCIE_BREAKDOWN");
      breakdown_on = (bd_env != nullptr && bd_env[0] == '1');
      if (breakdown_on && !ev_t0) {
        cudaEventCreate(&ev_t0);
        cudaEventCreate(&ev_t1);
        cudaEventCreate(&ev_t2);
        cudaEventCreate(&ev_t3);
        cudaEventCreate(&ev_copy_s);
        cudaEventCreate(&ev_copy_e);
      }
      if (!d_ids0) {
        if (cudaMalloc(&d_ids0, sizeof(int)) != cudaSuccess) return false;
        int z = 0;
        cudaMemcpy(d_ids0, &z, sizeof(int), cudaMemcpyHostToDevice);
      }
    }
    if (w13_bytes > w13_cap) {
      if (d_w13) cudaFree(d_w13);
      for (int b = 0; b < 2; ++b) {
        if (h_w13[b]) cudaFreeHost(h_w13[b]);
        h_w13[b] = nullptr;
      }
      if (cudaMalloc(&d_w13, w13_bytes) != cudaSuccess) { d_w13 = nullptr; w13_cap = 0; return false; }
      for (int b = 0; b < 2; ++b) {
        if (cudaHostAlloc(&h_w13[b], w13_bytes, cudaHostAllocDefault) != cudaSuccess) {
          w13_cap = 0;
          return false;
        }
      }
      w13_cap = w13_bytes;
    }
    if (w2_bytes > w2_cap) {
      if (d_w2) cudaFree(d_w2);
      for (int b = 0; b < 2; ++b) {
        if (h_w2[b]) cudaFreeHost(h_w2[b]);
        h_w2[b] = nullptr;
      }
      if (cudaMalloc(&d_w2, w2_bytes) != cudaSuccess) { d_w2 = nullptr; w2_cap = 0; return false; }
      for (int b = 0; b < 2; ++b) {
        if (cudaHostAlloc(&h_w2[b], w2_bytes, cudaHostAllocDefault) != cudaSuccess) {
          w2_cap = 0;
          return false;
        }
      }
      w2_cap = w2_bytes;
    }
    if (K > K_cap) {
      if (d_x) cudaFree(d_x);
      if (d_tmp) cudaFree(d_tmp);
      if (d_acc) cudaFree(d_acc);
      if (d_qx) cudaFree(d_qx);
      if (h_x) cudaFreeHost(h_x);
      if (h_out) cudaFreeHost(h_out);
      int kp = ((K + 511) / 512) * 512;
      if (cudaMalloc(&d_x, K * sizeof(float)) != cudaSuccess) return false;
      if (cudaMalloc(&d_tmp, K * sizeof(float)) != cudaSuccess) return false;
      if (cudaMalloc(&d_acc, K * sizeof(float)) != cudaSuccess) return false;
      if (cudaMalloc(&d_qx, (kp / 32 * 9) * sizeof(int)) != cudaSuccess) return false;
      if (cudaHostAlloc(&h_x, K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
      if (cudaHostAlloc(&h_out, K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
      K_cap = K;
    }
    if (N > N_cap) {
      if (d_gate) cudaFree(d_gate);
      if (d_up) cudaFree(d_up);
      if (d_act) cudaFree(d_act);
      if (d_qa) cudaFree(d_qa);
      int np = ((N + 511) / 512) * 512;
      if (cudaMalloc(&d_gate, 2 * N * sizeof(float)) != cudaSuccess) return false;
      d_up = d_gate + N;
      if (cudaMalloc(&d_act, N * sizeof(float)) != cudaSuccess) return false;
      if (cudaMalloc(&d_qa, (np / 32 * 9) * sizeof(int)) != cudaSuccess) return false;
      N_cap = N;
    }
    ready = true;
    return true;
  }
};

static KtHybridState& _kt_hybrid_state() {
  static KtHybridState st;
  return st;
}

extern "C" int kt_pcie_hybrid_run(
    int device_id,
    int n_experts,
    const void* const* h_gate,
    const void* const* h_up,
    const void* const* h_down,
    const float* weights,
    size_t gate_bytes,
    size_t up_bytes,
    size_t down_bytes,
    int gate_type,
    int up_type,
    int down_type,
    int K,
    int N,
    float swiglu_limit,
    const float* h_input_fp32,
    float* h_output_fp32) {
  // Bit 16 of device_id encodes is_pinned (0 = stage via pinned host buffer, 1 = direct zero-copy H2D).
  const bool is_pinned = ((device_id >> 16) & 1) != 0;
  device_id &= 0xFFFF;
  KtHybridState& st = _kt_hybrid_state();
  // Poll-only mode (n_experts == 0): check whether a prior timed-out job has completed on GPU.
  // Returns 0 if idle/completed, -5 if still in flight, -6 on fatal CUDA event error (keeps in_flight=true).
  if (n_experts == 0) {
    if (!st.in_flight) return 0;
    if (!st.ready || st.dev != device_id) return -6;
    cudaSetDevice(device_id);
    cudaError_t pe = cudaEventQuery(st.done_ev);
    if (pe == cudaSuccess) {
      st.in_flight = false;
      return 0;
    }
    if (pe == cudaErrorNotReady) return -5;
    return -6;  // fatal CUDA event error: NEVER clear in_flight!
  }
  if (n_experts < 0) return -1;
  if (!st.ready || st.dev != device_id || K > st.K_cap || N > st.N_cap ||
      gate_bytes + up_bytes > st.w13_cap || down_bytes > st.w2_cap) {
    return -1;
  }
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&prev_mode);
  struct RestoreMode {
    cudaStreamCaptureMode m;
    KtHybridState* s;
    ~RestoreMode() {
      if (s->in_flight && s->stream && s->done_ev) {
        if (s->copy_stream && s->ev_w2) {
          cudaEventRecord(s->ev_w2, s->copy_stream);
          cudaStreamWaitEvent(s->stream, s->ev_w2, 0);
        }
        cudaEventRecord(s->done_ev, s->stream);
      }
      cudaThreadExchangeStreamCaptureMode(&m);
    }
  } restore_mode{prev_mode, &st};
  cudaSetDevice(device_id);
  if (st.in_flight) {
    cudaError_t pe = cudaEventQuery(st.done_ev);
    if (pe == cudaErrorNotReady) return -5;
    if (pe != cudaSuccess) return -6;  // fatal CUDA error: keep in_flight=true!
    st.in_flight = false;
  }

  const int kp = ((K + 511) / 512) * 512;
  const int np = ((N + 511) / 512) * 512;
  const int qx_stride = kp / 32 * 9;
  const int qa_stride = np / 32 * 9;

  st.in_flight = true;
  memcpy(st.h_x, h_input_fp32, K * sizeof(float));
  if (st.breakdown_on) cudaEventRecord(st.ev_t0, st.stream);
  cudaMemcpyAsync(st.d_x, st.h_x, K * sizeof(float), cudaMemcpyHostToDevice, st.stream);
  cudaMemsetAsync(st.d_acc, 0, K * sizeof(float), st.stream);
  quantize_row_q8_1_cuda<float>(st.d_x, st.d_qx, K, 1, st.stream);

  const bool same13 = (gate_type == up_type);
  for (int i = 0; i < n_experts; ++i) {
    if (i > 0) {
      // Ensure previous iteration finished reading d_w13 and d_w2 before overwriting them.
      if (cudaStreamWaitEvent(st.copy_stream, st.ev_comp_done, 0) != cudaSuccess) return -6;
    }
    if (is_pinned) {
      // Zero-copy direct DMA from cudaHostRegister-pinned expert weights (~25.9 GB/s).
      if (st.breakdown_on && i == 0) cudaEventRecord(st.ev_copy_s, st.copy_stream);
      if (cudaMemcpyAsync(st.d_w13, h_gate[i], gate_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      if (cudaMemcpyAsync((char*)st.d_w13 + gate_bytes, h_up[i], up_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      if (cudaEventRecord(st.ev_w13, st.copy_stream) != cudaSuccess) return -6;
      // Overlap down H2D on copy_stream with gate+up MMVQ + silu_mul + quantize on compute stream!
      if (cudaMemcpyAsync(st.d_w2, h_down[i], down_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      if (cudaEventRecord(st.ev_w2, st.copy_stream) != cudaSuccess) return -6;
      if (st.breakdown_on && i == n_experts - 1) cudaEventRecord(st.ev_copy_e, st.copy_stream);
    } else {
      const int b = i & 1;
      if (i >= 2) {
        // Wait for prior H2D from staging slot b to finish before CPU overwrites h_w13[b] / h_w2[b].
        int st_spins = 0;
        while (true) {
          cudaError_t se = cudaEventQuery(st.ev_stage_done[b]);
          if (se == cudaSuccess) break;
          if (se != cudaErrorNotReady) return -6;
          if (++st_spins == 5000000) return -4;
        }
      }
      char* hw13 = (char*)st.h_w13[b];
      void* hw2  = st.h_w2[b];
      auto& cp = _kt_copy_pool();
      cp.copy(hw13, h_gate[i], gate_bytes);
      if (st.breakdown_on && i == 0) cudaEventRecord(st.ev_copy_s, st.copy_stream);
      if (cudaMemcpyAsync(st.d_w13, hw13, gate_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      cp.copy(hw13 + gate_bytes, h_up[i], up_bytes);
      if (cudaMemcpyAsync((char*)st.d_w13 + gate_bytes, hw13 + gate_bytes, up_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      if (cudaEventRecord(st.ev_w13, st.copy_stream) != cudaSuccess) return -6;
      // Overlap down 4-way memcpy + H2D on copy_stream while compute stream launches gate+up!
      if (cudaStreamWaitEvent(st.stream, st.ev_w13, 0) != cudaSuccess) return -6;
      if (st.breakdown_on && i == 0) cudaEventRecord(st.ev_t1, st.stream);
      if (same13) {
        if (!_kt_hybrid_dispatch_f32(gate_type, st.d_w13, st.d_qx, st.d_gate, st.d_ids0, K, 2 * N, qx_stride, st.stream))
          return -2;
      } else {
        if (!_kt_hybrid_dispatch_f32(gate_type, st.d_w13, st.d_qx, st.d_gate, st.d_ids0, K, N, qx_stride, st.stream))
          return -2;
        if (!_kt_hybrid_dispatch_f32(up_type, (const char*)st.d_w13 + gate_bytes, st.d_qx, st.d_up, st.d_ids0, K, N, qx_stride, st.stream))
          return -2;
      }
      _kt_hybrid_silu_mul_f32<<<(N + 255) / 256, 256, 0, st.stream>>>(st.d_gate, st.d_up, st.d_act, N, swiglu_limit);
      quantize_row_q8_1_cuda<float>(st.d_act, st.d_qa, N, 1, st.stream);
      cp.copy(hw2, h_down[i], down_bytes);
      if (cudaMemcpyAsync(st.d_w2, hw2, down_bytes, cudaMemcpyHostToDevice, st.copy_stream) != cudaSuccess) return -6;
      if (cudaEventRecord(st.ev_w2, st.copy_stream) != cudaSuccess) return -6;
      if (cudaEventRecord(st.ev_stage_done[b], st.copy_stream) != cudaSuccess) return -6;
      if (st.breakdown_on && i == n_experts - 1) cudaEventRecord(st.ev_copy_e, st.copy_stream);
      if (cudaStreamWaitEvent(st.stream, st.ev_w2, 0) != cudaSuccess) return -6;
      if (!_kt_hybrid_dispatch_f32(down_type, st.d_w2, st.d_qa, st.d_tmp, st.d_ids0, N, K, qa_stride, st.stream))
        return -2;
      _kt_hybrid_accum_f32<<<(K + 255) / 256, 256, 0, st.stream>>>(st.d_acc, st.d_tmp, weights[i], K);
      if (cudaEventRecord(st.ev_comp_done, st.stream) != cudaSuccess) return -6;
      continue;
    }

    // Pinned path compute: wait for w13, run gate+up+silu+quant while w2 flies over PCIe, then wait for w2.
    if (cudaStreamWaitEvent(st.stream, st.ev_w13, 0) != cudaSuccess) return -6;
    if (st.breakdown_on && i == 0) cudaEventRecord(st.ev_t1, st.stream);
    if (same13) {
      if (!_kt_hybrid_dispatch_f32(gate_type, st.d_w13, st.d_qx, st.d_gate, st.d_ids0, K, 2 * N, qx_stride, st.stream))
        return -2;
    } else {
      if (!_kt_hybrid_dispatch_f32(gate_type, st.d_w13, st.d_qx, st.d_gate, st.d_ids0, K, N, qx_stride, st.stream))
        return -2;
      if (!_kt_hybrid_dispatch_f32(up_type, (const char*)st.d_w13 + gate_bytes, st.d_qx, st.d_up, st.d_ids0, K, N, qx_stride, st.stream))
        return -2;
    }
    _kt_hybrid_silu_mul_f32<<<(N + 255) / 256, 256, 0, st.stream>>>(st.d_gate, st.d_up, st.d_act, N, swiglu_limit);
    quantize_row_q8_1_cuda<float>(st.d_act, st.d_qa, N, 1, st.stream);
    if (cudaStreamWaitEvent(st.stream, st.ev_w2, 0) != cudaSuccess) return -6;
    if (!_kt_hybrid_dispatch_f32(down_type, st.d_w2, st.d_qa, st.d_tmp, st.d_ids0, N, K, qa_stride, st.stream))
      return -2;
    _kt_hybrid_accum_f32<<<(K + 255) / 256, 256, 0, st.stream>>>(st.d_acc, st.d_tmp, weights[i], K);
    if (cudaEventRecord(st.ev_comp_done, st.stream) != cudaSuccess) return -6;
  }
  if (st.breakdown_on) cudaEventRecord(st.ev_t2, st.stream);
  if (cudaMemcpyAsync(st.h_out, st.d_acc, K * sizeof(float), cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) return -6;
  if (st.breakdown_on) cudaEventRecord(st.ev_t3, st.stream);
  if (cudaEventRecord(st.done_ev, st.stream) != cudaSuccess) return -6;
  int spins = 0;
  while (true) {
    cudaError_t err = cudaEventQuery(st.done_ev);
    if (err == cudaSuccess) {
      st.in_flight = false;
      break;
    }
    if (err != cudaErrorNotReady) {
      // Fatal CUDA event error: NEVER clear in_flight so caller keeps DMA pins held!
      return -6;
    }
    if (++spins == 5000000) return -4;
  }
  if (st.breakdown_on) {
    float ms_dma = 0.0f, ms_t01 = 0.0f, ms_comp = 0.0f, ms_d2h = 0.0f, ms_tot = 0.0f;
    if (cudaEventElapsedTime(&ms_dma, st.ev_copy_s, st.ev_copy_e) == cudaSuccess &&
        cudaEventElapsedTime(&ms_t01, st.ev_t0, st.ev_t1) == cudaSuccess &&
        cudaEventElapsedTime(&ms_comp, st.ev_t1, st.ev_t2) == cudaSuccess &&
        cudaEventElapsedTime(&ms_d2h, st.ev_t2, st.ev_t3) == cudaSuccess &&
        cudaEventElapsedTime(&ms_tot, st.ev_t0, st.ev_t3) == cudaSuccess) {
      st.bd_calls++;
      st.bd_h2d_dma_us += ms_dma * 1000.0;
      st.bd_wait_w13_us += ms_t01 * 1000.0;
      st.bd_comp_us += ms_comp * 1000.0;
      st.bd_d2h_us += ms_d2h * 1000.0;
      st.bd_gpu_us += ms_tot * 1000.0;
      if (st.bd_calls % 512 == 0) {
        st.dump_bd();
      }
    }
  }
  memcpy(h_output_fp32, st.h_out, K * sizeof(float));
  return 0;
}

int64_t kt_pcie_hybrid_fn_ptr(int64_t device_id, int64_t max_K, int64_t max_N,
                              int64_t max_w13_bytes, int64_t max_w2_bytes, int64_t used_types_mask) {
  size_t free0 = 0, tot0 = 0, free1 = 0, free2 = 0;
  cudaSetDevice((int)device_id);
  cudaMemGetInfo(&free0, &tot0);
  KtHybridState& st = _kt_hybrid_state();
  if (!st.init((int)device_id, (int)max_K, (int)max_N, (size_t)max_w13_bytes, (size_t)max_w2_bytes)) {
    return 0;
  }
  cudaMemGetInfo(&free1, &tot0);
  // Preload ONLY the quant types actually used by this model (bitmask in used_types_mask;
  // if 0, fall back to all supported types).
  const int wk = 256;
  const int qstride = (512 / 32) * 9;
  cudaMemsetAsync(st.d_w13, 0, std::min<size_t>(st.w13_cap, 256 * 256), st.stream);
  cudaMemsetAsync(st.d_x, 0, wk * sizeof(float), st.stream);
  cudaMemsetAsync(st.d_acc, 0, wk * sizeof(float), st.stream);
  quantize_row_q8_1_cuda<float>(st.d_x, st.d_qx, wk, 1, st.stream);
  const int all_types[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39};
  int warmed = 0;
  for (int t : all_types) {
    if (used_types_mask == 0 || ((used_types_mask >> t) & 1LL)) {
      _kt_hybrid_dispatch_f32(t, st.d_w13, st.d_qx, st.d_gate, st.d_ids0, wk, 32, qstride, st.stream);
      warmed++;
    }
  }
  _kt_hybrid_silu_mul_f32<<<1, 256, 0, st.stream>>>(st.d_gate, st.d_up, st.d_act, 32, 10.0f);
  _kt_hybrid_accum_f32<<<1, 256, 0, st.stream>>>(st.d_acc, st.d_tmp, 0.0f, 32);
  cudaStreamSynchronize(st.stream);
  cudaMemGetInfo(&free2, &tot0);
  fprintf(stderr, "[kt-pcie-vram] before_init=%.1fMiB after_staging=%.1fMiB (delta=-%.1fMiB) after_warmup(%d_types)=%.1fMiB (delta=-%.1fMiB)\n",
          free0 / 1048576.0, free1 / 1048576.0, (double)((int64_t)free0 - (int64_t)free1) / 1048576.0,
          warmed, free2 / 1048576.0, (double)((int64_t)free1 - (int64_t)free2) / 1048576.0);
  return reinterpret_cast<int64_t>(&kt_pcie_hybrid_run);
}
#else
int64_t kt_pcie_hybrid_fn_ptr(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  return 0;
}
#endif
