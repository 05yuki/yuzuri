// Pure CUDA C++ PCIe Hybrid MoE decode runner for MXFP4 (group=32, E8M0/FP32)
// and NVFP4 (group=16, E4M3-LUT256/FP32) experts.
//
// Contract (matches kt_gguf_moe_multi.cu):
//   n_experts == 0  -> non-blocking poll of prior in-flight job (0 idle, -5 busy, -6 fatal)
//   rc ==  0        -> normal completion, out_f32 holds weighted sum of GPU experts
//   rc == -1        -> pre-DMA validation failure (safe immediate fallback)
//   rc == -4        -> spin timeout (in_flight remains true)
//   rc == -5        -> prior job still in flight (non-fatal fallback)
//   rc == -6        -> fatal CUDA API error (in_flight never cleared; caller marks FATAL)
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <time.h>

namespace {

constexpr int kMaxExperts = 8;
constexpr int kNumBufs = 2;

__device__ __constant__ float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float decode_scale(
    const uint8_t* __restrict__ s_u8,
    const float* __restrict__ s_f32,
    const float* __restrict__ lut,
    int idx,
    int scale_mode) {
  if (scale_mode == 1) {
    uint8_t c = s_u8[idx];
    if (c == 0) return 0.0f;
    return __uint_as_float((uint32_t)c << 23);
  }
  if (scale_mode == 2) {
    return lut[s_u8[idx]];
  }
  return s_f32[idx];
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < K) {
    dst[i] = __uint_as_float((uint32_t)src[i] << 16);
  }
}

// 1 warp (32 threads) per output row n in [0, N).
// Computes gate[n] and up[n] simultaneously, applies SiLU/GELU + clamp, writes act[n].
// Requires K % 32 == 0 and group_size in {16, 32}.
__global__ void k_fp4_gate_up_act(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ gw, const uint8_t* __restrict__ gs_u8, const float* __restrict__ gs_f32, const float* __restrict__ glut,
    const uint8_t* __restrict__ uw, const uint8_t* __restrict__ us_u8, const float* __restrict__ us_f32, const float* __restrict__ ulut,
    float* __restrict__ act_out,
    int K, int N, int group_size, int scale_mode, int act_type, float swiglu_limit, float swiglu_alpha) {
  extern __shared__ float sx[];
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    sx[i] = x_f32[i];
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
  if (n >= N) return;

  const int k_half = K >> 1;
  const int n_groups = K / group_size;
  const uint8_t* gw_row = gw + (size_t)n * k_half;
  const uint8_t* uw_row = uw + (size_t)n * k_half;
  const size_t s_base = (size_t)n * n_groups;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (group_size == 32) {
    // 16 bytes = 32 FP4 values per group; each lane processes 1 group per stride-32 step
    for (int g = lane; g < n_groups; g += 32) {
      const float gsc = decode_scale(gs_u8, gs_f32, glut, (int)(s_base + g), scale_mode);
      const float usc = decode_scale(us_u8, us_f32, ulut, (int)(s_base + g), scale_mode);
      const uint4 gvec = reinterpret_cast<const uint4*>(gw_row)[g];
      const uint4 uvec = reinterpret_cast<const uint4*>(uw_row)[g];
      const uint32_t gwords[4] = {gvec.x, gvec.y, gvec.z, gvec.w};
      const uint32_t uwords[4] = {uvec.x, uvec.y, uvec.z, uvec.w};
      const float* xp = sx + (g << 5);
      float gsum = 0.0f;
      float usum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t gw32 = gwords[w];
        uint32_t uw32 = uwords[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint8_t gb = (gw32 >> (b * 8)) & 0xFF;
          uint8_t ub = (uw32 >> (b * 8)) & 0xFF;
          float x0 = xp[w * 8 + b * 2];
          float x1 = xp[w * 8 + b * 2 + 1];
          gsum = fmaf(kFp4Lut[gb & 0xF], x0, gsum);
          gsum = fmaf(kFp4Lut[gb >> 4],  x1, gsum);
          usum = fmaf(kFp4Lut[ub & 0xF], x0, usum);
          usum = fmaf(kFp4Lut[ub >> 4],  x1, usum);
        }
      }
      g_acc = fmaf(gsum, gsc, g_acc);
      u_acc = fmaf(usum, usc, u_acc);
    }
  } else {
    // group_size == 16: 8 bytes = 16 FP4 values per group
    for (int g = lane; g < n_groups; g += 32) {
      const float gsc = decode_scale(gs_u8, gs_f32, glut, (int)(s_base + g), scale_mode);
      const float usc = decode_scale(us_u8, us_f32, ulut, (int)(s_base + g), scale_mode);
      const uint2 gvec = reinterpret_cast<const uint2*>(gw_row)[g];
      const uint2 uvec = reinterpret_cast<const uint2*>(uw_row)[g];
      const uint32_t gwords[2] = {gvec.x, gvec.y};
      const uint32_t uwords[2] = {uvec.x, uvec.y};
      const float* xp = sx + (g << 4);
      float gsum = 0.0f;
      float usum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        uint32_t gw32 = gwords[w];
        uint32_t uw32 = uwords[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint8_t gb = (gw32 >> (b * 8)) & 0xFF;
          uint8_t ub = (uw32 >> (b * 8)) & 0xFF;
          float x0 = xp[w * 8 + b * 2];
          float x1 = xp[w * 8 + b * 2 + 1];
          gsum = fmaf(kFp4Lut[gb & 0xF], x0, gsum);
          gsum = fmaf(kFp4Lut[gb >> 4],  x1, gsum);
          usum = fmaf(kFp4Lut[ub & 0xF], x0, usum);
          usum = fmaf(kFp4Lut[ub >> 4],  x1, usum);
        }
      }
      g_acc = fmaf(gsum, gsc, g_acc);
      u_acc = fmaf(usum, usc, u_acc);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
  }

  if (lane == 0) {
    float val;
    if (act_type == 1) {
      // GELU_TANH(g) * u
      constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
      float inner = kSqrtTwoOverPi * (g_acc + 0.044715f * g_acc * g_acc * g_acc);
      val = 0.5f * g_acc * (1.0f + tanhf(inner)) * u_acc;
    } else {
      float g = g_acc;
      float u = u_acc;
      if (swiglu_limit > 0.0f) {
        g = g < swiglu_limit ? g : swiglu_limit;
        u = u < -swiglu_limit ? -swiglu_limit : (u > swiglu_limit ? swiglu_limit : u);
      }
      float sig = 1.0f / (1.0f + expf(-swiglu_alpha * g));
      val = (g * sig) * u;
    }
    act_out[n] = val;
  }
}

// 1 warp (32 threads) per output row k in [0, K).
// Computes out_f32[k] += weight * dot(dw[k, :], act_f32[:]).
__global__ void k_fp4_down_accum(
    const float* __restrict__ act_f32,
    const uint8_t* __restrict__ dw, const uint8_t* __restrict__ ds_u8, const float* __restrict__ ds_f32, const float* __restrict__ dlut,
    float* __restrict__ out_f32,
    int N, int K, int group_size, int scale_mode, float weight, int first_expert) {
  extern __shared__ float sa[];
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    sa[i] = act_f32[i];
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k = blockIdx.x * (blockDim.x >> 5) + warp_id;
  if (k >= K) return;

  const int n_half = N >> 1;
  const int n_groups = N / group_size;
  const uint8_t* dw_row = dw + (size_t)k * n_half;
  const size_t s_base = (size_t)k * n_groups;

  float acc = 0.0f;
  if (group_size == 32) {
    for (int g = lane; g < n_groups; g += 32) {
      const float sc = decode_scale(ds_u8, ds_f32, dlut, (int)(s_base + g), scale_mode);
      const uint4 dvec = reinterpret_cast<const uint4*>(dw_row)[g];
      const uint32_t dwords[4] = {dvec.x, dvec.y, dvec.z, dvec.w};
      const float* ap = sa + (g << 5);
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t dw32 = dwords[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint8_t db = (dw32 >> (b * 8)) & 0xFF;
          sum = fmaf(kFp4Lut[db & 0xF], ap[w * 8 + b * 2], sum);
          sum = fmaf(kFp4Lut[db >> 4],  ap[w * 8 + b * 2 + 1], sum);
        }
      }
      acc = fmaf(sum, sc, acc);
    }
  } else {
    for (int g = lane; g < n_groups; g += 32) {
      const float sc = decode_scale(ds_u8, ds_f32, dlut, (int)(s_base + g), scale_mode);
      const uint2 dvec = reinterpret_cast<const uint2*>(dw_row)[g];
      const uint32_t dwords[2] = {dvec.x, dvec.y};
      const float* ap = sa + (g << 4);
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        uint32_t dw32 = dwords[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint8_t db = (dw32 >> (b * 8)) & 0xFF;
          sum = fmaf(kFp4Lut[db & 0xF], ap[w * 8 + b * 2], sum);
          sum = fmaf(kFp4Lut[db >> 4],  ap[w * 8 + b * 2 + 1], sum);
        }
      }
      acc = fmaf(sum, sc, acc);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }

  if (lane == 0) {
    if (first_expert) {
      out_f32[k] = acc * weight;
    } else {
      out_f32[k] += acc * weight;
    }
  }
}

struct PcieFp4State {
  int dev = -1;
  bool inited = false;
  bool in_flight = false;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t ev_w13[kNumBufs] = {nullptr, nullptr};
  cudaEvent_t ev_w2[kNumBufs] = {nullptr, nullptr};
  cudaEvent_t ev_h2d_done[kNumBufs] = {nullptr, nullptr};
  cudaEvent_t ev_compute_done[kNumBufs] = {nullptr, nullptr};
  cudaEvent_t ev_done = nullptr;

  // Device + pinned staging buffers (lazily grown to needed size)
  uint8_t* h_stage[kNumBufs] = {nullptr, nullptr};
  uint8_t* d_stage[kNumBufs] = {nullptr, nullptr};
  size_t stage_cap = 0;

  uint16_t* h_x_bf16 = nullptr;
  uint16_t* d_x_bf16 = nullptr;
  float* d_x_f32 = nullptr;
  float* d_act_f32 = nullptr;
  float* d_out_f32 = nullptr;
  float* h_out_f32 = nullptr;
  int cap_K = 0;
  int cap_N = 0;
};

PcieFp4State g_st;

bool ensure_init(int dev, int K, int N, size_t need_stage) {
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  if (!g_st.inited) {
    g_st.dev = dev;
    int low_p = 0, high_p = 0;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    if (cudaStreamCreateWithPriority(&g_st.compute_stream, cudaStreamNonBlocking, high_p) != cudaSuccess) return false;
    if (cudaStreamCreateWithPriority(&g_st.copy_stream, cudaStreamNonBlocking, high_p) != cudaSuccess) return false;
    for (int b = 0; b < kNumBufs; ++b) {
      if (cudaEventCreateWithFlags(&g_st.ev_w13[b], cudaEventDisableTiming) != cudaSuccess) return false;
      if (cudaEventCreateWithFlags(&g_st.ev_w2[b], cudaEventDisableTiming) != cudaSuccess) return false;
      if (cudaEventCreateWithFlags(&g_st.ev_h2d_done[b], cudaEventDisableTiming) != cudaSuccess) return false;
      if (cudaEventCreateWithFlags(&g_st.ev_compute_done[b], cudaEventDisableTiming) != cudaSuccess) return false;
    }
    if (cudaEventCreateWithFlags(&g_st.ev_done, cudaEventDisableTiming) != cudaSuccess) return false;
    g_st.inited = true;
  }
  if (K > g_st.cap_K) {
    if (g_st.h_x_bf16) cudaFreeHost(g_st.h_x_bf16);
    if (g_st.d_x_bf16) cudaFree(g_st.d_x_bf16);
    if (g_st.d_x_f32) cudaFree(g_st.d_x_f32);
    if (g_st.d_out_f32) cudaFree(g_st.d_out_f32);
    if (g_st.h_out_f32) cudaFreeHost(g_st.h_out_f32);
    if (cudaMallocHost(&g_st.h_x_bf16, (size_t)K * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_st.d_x_bf16, (size_t)K * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_st.d_x_f32, (size_t)K * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_st.d_out_f32, (size_t)K * sizeof(float)) != cudaSuccess) return false;
    if (cudaMallocHost(&g_st.h_out_f32, (size_t)K * sizeof(float)) != cudaSuccess) return false;
    g_st.cap_K = K;
  }
  if (N > g_st.cap_N) {
    if (g_st.d_act_f32) cudaFree(g_st.d_act_f32);
    if (cudaMalloc(&g_st.d_act_f32, (size_t)N * sizeof(float)) != cudaSuccess) return false;
    g_st.cap_N = N;
  }
  if (need_stage > g_st.stage_cap) {
    size_t alloc_sz = (need_stage + (1u << 20) - 1) & ~((size_t)(1u << 20) - 1);
    for (int b = 0; b < kNumBufs; ++b) {
      if (g_st.h_stage[b]) cudaFreeHost(g_st.h_stage[b]);
      if (g_st.d_stage[b]) cudaFree(g_st.d_stage[b]);
      if (cudaMallocHost(&g_st.h_stage[b], alloc_sz) != cudaSuccess) return false;
      if (cudaMalloc(&g_st.d_stage[b], alloc_sz) != cudaSuccess) return false;
    }
    g_st.stage_cap = alloc_sz;
  }
  return true;
}

inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

}  // namespace

extern "C" int kt_pcie_fp4_hybrid_init(int device_id, int K, int N, int group_size, int max_scale_elem) {
  if (K <= 0 || N <= 0 || (group_size != 16 && group_size != 32)) return -1;
  if (max_scale_elem < 1) max_scale_elem = 1;
  const size_t w_gu_bytes = (size_t)N * (K / 2);
  const size_t w_dn_bytes = (size_t)K * (N / 2);
  const size_t s_gu_bytes = (size_t)N * (K / group_size) * (size_t)max_scale_elem;
  const size_t s_dn_bytes = (size_t)K * (N / group_size) * (size_t)max_scale_elem;
  const size_t lut_bytes = 256 * sizeof(float);
  const size_t gu_total = align256(align256(align256(w_gu_bytes) + s_gu_bytes) + lut_bytes) * 2 + 1024;
  const size_t dn_total = align256(align256(align256(w_dn_bytes) + s_dn_bytes) + lut_bytes) + 1024;
  if (!ensure_init(device_id, K, N, gu_total + dn_total)) return -1;
  // Pre-load CUDA module & kernels before serving starts so cuModuleLoadData
  // never runs lazily while the main stream is blocked on cuStreamWaitValue32.
  cudaMemsetAsync(g_st.d_x_bf16, 0, (size_t)K * sizeof(uint16_t), g_st.compute_stream);
  cudaMemsetAsync(g_st.d_stage[0], 0, g_st.stage_cap, g_st.compute_stream);
  const float* zero_f = reinterpret_cast<const float*>(g_st.d_stage[0]);
  k_bf16_to_f32<<<1, 32, 0, g_st.compute_stream>>>(g_st.d_x_bf16, g_st.d_x_f32, 32);
  k_fp4_gate_up_act<<<1, 256, 32 * sizeof(float), g_st.compute_stream>>>(
      g_st.d_x_f32,
      g_st.d_stage[0], g_st.d_stage[0], zero_f, zero_f,
      g_st.d_stage[0], g_st.d_stage[0], zero_f, zero_f,
      g_st.d_act_f32, 32, 8, group_size, 1, 0, 0.0f, 1.0f);
  k_fp4_down_accum<<<1, 256, 32 * sizeof(float), g_st.compute_stream>>>(
      g_st.d_act_f32,
      g_st.d_stage[0], g_st.d_stage[0], zero_f, zero_f,
      g_st.d_out_f32, 32, 8, group_size, 1, 1.0f, 1);
  if (cudaStreamSynchronize(g_st.compute_stream) != cudaSuccess) return -1;
  return 0;
}

extern "C" int kt_pcie_fp4_hybrid_run(
    int device_id,
    int n_experts,
    int K,
    int N,
    int group_size,
    int scale_mode,
    int act_type,
    float swiglu_limit,
    float swiglu_alpha,
    const uint16_t* x_bf16,
    const uint64_t* gate_w_ptrs,
    const uint64_t* gate_s_ptrs,
    const uint64_t* gate_lut_ptrs,
    const uint64_t* up_w_ptrs,
    const uint64_t* up_s_ptrs,
    const uint64_t* up_lut_ptrs,
    const uint64_t* down_w_ptrs,
    const uint64_t* down_s_ptrs,
    const uint64_t* down_lut_ptrs,
    const float* weights,
    float* out_f32) {
  // Non-blocking poll mode
  if (n_experts == 0) {
    if (!g_st.in_flight) return 0;
    cudaError_t q = cudaEventQuery(g_st.ev_done);
    if (q == cudaSuccess) {
      g_st.in_flight = false;
      return 0;
    }
    if (q == cudaErrorNotReady) return -5;
    return -6;
  }

  if (n_experts < 0 || n_experts > kMaxExperts || (group_size != 16 && group_size != 32) ||
      (K % 32) != 0 || (N % 32) != 0 || scale_mode < 0 || scale_mode > 2) {
    return -1;
  }

  if (g_st.in_flight) {
    cudaError_t q = cudaEventQuery(g_st.ev_done);
    if (q == cudaSuccess) {
      g_st.in_flight = false;
    } else if (q == cudaErrorNotReady) {
      return -5;
    } else {
      return -6;
    }
  }

  const size_t w_gu_bytes = (size_t)N * (K / 2);
  const size_t w_dn_bytes = (size_t)K * (N / 2);
  const size_t s_elem = (scale_mode == 0) ? sizeof(float) : sizeof(uint8_t);
  const size_t s_gu_bytes = (size_t)N * (K / group_size) * s_elem;
  const size_t s_dn_bytes = (size_t)K * (N / group_size) * s_elem;
  const size_t lut_bytes = (scale_mode == 2) ? (256 * sizeof(float)) : 0;

  // Layout inside each staging buffer:
  //   [gate_w][gate_s][gate_lut][up_w][up_s][up_lut] | [down_w][down_s][down_lut]
  const size_t off_gw   = 0;
  const size_t off_gs   = align256(off_gw + w_gu_bytes);
  const size_t off_glut = align256(off_gs + s_gu_bytes);
  const size_t off_uw   = align256(off_glut + lut_bytes);
  const size_t off_us   = align256(off_uw + w_gu_bytes);
  const size_t off_ulut = align256(off_us + s_gu_bytes);
  const size_t gu_total = align256(off_ulut + lut_bytes);

  const size_t off_dw   = gu_total;
  const size_t off_ds   = align256(off_dw + w_dn_bytes);
  const size_t off_dlut = align256(off_ds + s_dn_bytes);
  const size_t dn_total = align256(off_dlut + lut_bytes) - gu_total;
  const size_t slot_total = gu_total + dn_total;

  if (!g_st.inited || g_st.dev != device_id || K > g_st.cap_K || N > g_st.cap_N || slot_total > g_st.stage_cap) {
    return -1;
  }

  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&prev_mode);
  struct CaptureModeGuard {
    cudaStreamCaptureMode m;
    ~CaptureModeGuard() { cudaThreadExchangeStreamCaptureMode(&m); }
  } cm_guard{prev_mode};
  cudaSetDevice(device_id);

  // Dual-stream RAII guard: if any error happens mid-dispatch, tie copy_stream -> compute_stream -> ev_done
  struct DualStreamGuard {
    bool active = true;
    int finish_err = 0;
    ~DualStreamGuard() {
      if (active) {
        if (cudaEventRecord(g_st.ev_w2[0], g_st.copy_stream) == cudaSuccess &&
            cudaStreamWaitEvent(g_st.compute_stream, g_st.ev_w2[0], 0) == cudaSuccess &&
            cudaEventRecord(g_st.ev_done, g_st.compute_stream) == cudaSuccess) {
          g_st.in_flight = true;
        } else {
          g_st.in_flight = true;
        }
      }
    }
  } guard;

  std::memcpy(g_st.h_x_bf16, x_bf16, (size_t)K * sizeof(uint16_t));
  if (cudaMemcpyAsync(g_st.d_x_bf16, g_st.h_x_bf16, (size_t)K * sizeof(uint16_t),
                      cudaMemcpyHostToDevice, g_st.compute_stream) != cudaSuccess) {
    return -6;
  }
  k_bf16_to_f32<<<(K + 255) / 256, 256, 0, g_st.compute_stream>>>(g_st.d_x_bf16, g_st.d_x_f32, K);

  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int grid_gu = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int grid_dn = (K + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t smem_gu = (size_t)K * sizeof(float);
  const size_t smem_dn = (size_t)N * sizeof(float);

  for (int i = 0; i < n_experts; ++i) {
    const int b = i & 1;
    if (i >= kNumBufs) {
      // Wait for prior H2D on buffer b before CPU overwrites h_stage[b],
      // and ensure copy_stream waits until compute_stream finishes reading d_stage[b].
      if (cudaEventSynchronize(g_st.ev_h2d_done[b]) != cudaSuccess) return -6;
      if (cudaStreamWaitEvent(g_st.copy_stream, g_st.ev_compute_done[b], 0) != cudaSuccess) return -6;
    }

    uint8_t* hs = g_st.h_stage[b];
    uint8_t* ds = g_st.d_stage[b];

    // Stage gate + up into pinned host buffer b
    std::memcpy(hs + off_gw, reinterpret_cast<const void*>(gate_w_ptrs[i]), w_gu_bytes);
    std::memcpy(hs + off_gs, reinterpret_cast<const void*>(gate_s_ptrs[i]), s_gu_bytes);
    if (lut_bytes) std::memcpy(hs + off_glut, reinterpret_cast<const void*>(gate_lut_ptrs[i]), lut_bytes);
    std::memcpy(hs + off_uw, reinterpret_cast<const void*>(up_w_ptrs[i]), w_gu_bytes);
    std::memcpy(hs + off_us, reinterpret_cast<const void*>(up_s_ptrs[i]), s_gu_bytes);
    if (lut_bytes) std::memcpy(hs + off_ulut, reinterpret_cast<const void*>(up_lut_ptrs[i]), lut_bytes);

    if (cudaMemcpyAsync(ds, hs, gu_total, cudaMemcpyHostToDevice, g_st.copy_stream) != cudaSuccess) return -6;
    if (cudaEventRecord(g_st.ev_w13[b], g_st.copy_stream) != cudaSuccess) return -6;

    // Stage down while GPU transfers/computes gate+up
    std::memcpy(hs + off_dw, reinterpret_cast<const void*>(down_w_ptrs[i]), w_dn_bytes);
    std::memcpy(hs + off_ds, reinterpret_cast<const void*>(down_s_ptrs[i]), s_dn_bytes);
    if (lut_bytes) std::memcpy(hs + off_dlut, reinterpret_cast<const void*>(down_lut_ptrs[i]), lut_bytes);

    if (cudaMemcpyAsync(ds + off_dw, hs + off_dw, dn_total, cudaMemcpyHostToDevice, g_st.copy_stream) != cudaSuccess) return -6;
    if (cudaEventRecord(g_st.ev_w2[b], g_st.copy_stream) != cudaSuccess) return -6;
    if (cudaEventRecord(g_st.ev_h2d_done[b], g_st.copy_stream) != cudaSuccess) return -6;

    // Launch gate+up+act on compute_stream after gate+up H2D completes
    if (cudaStreamWaitEvent(g_st.compute_stream, g_st.ev_w13[b], 0) != cudaSuccess) return -6;
    k_fp4_gate_up_act<<<grid_gu, kThreads, smem_gu, g_st.compute_stream>>>(
        g_st.d_x_f32,
        ds + off_gw, ds + off_gs, reinterpret_cast<const float*>(ds + off_gs), reinterpret_cast<const float*>(ds + off_glut),
        ds + off_uw, ds + off_us, reinterpret_cast<const float*>(ds + off_us), reinterpret_cast<const float*>(ds + off_ulut),
        g_st.d_act_f32,
        K, N, group_size, scale_mode, act_type, swiglu_limit, swiglu_alpha);

    // Launch down+accum on compute_stream after down H2D completes
    if (cudaStreamWaitEvent(g_st.compute_stream, g_st.ev_w2[b], 0) != cudaSuccess) return -6;
    k_fp4_down_accum<<<grid_dn, kThreads, smem_dn, g_st.compute_stream>>>(
        g_st.d_act_f32,
        ds + off_dw, ds + off_ds, reinterpret_cast<const float*>(ds + off_ds), reinterpret_cast<const float*>(ds + off_dlut),
        g_st.d_out_f32,
        N, K, group_size, scale_mode, weights[i], i == 0 ? 1 : 0);
    if (cudaEventRecord(g_st.ev_compute_done[b], g_st.compute_stream) != cudaSuccess) return -6;
  }

  if (cudaMemcpyAsync(g_st.h_out_f32, g_st.d_out_f32, (size_t)K * sizeof(float),
                      cudaMemcpyDeviceToHost, g_st.compute_stream) != cudaSuccess) {
    return -6;
  }
  if (cudaEventRecord(g_st.ev_done, g_st.compute_stream) != cudaSuccess) return -6;
  guard.active = false;
  g_st.in_flight = true;

  // Bounded non-busy poll (~30 ms) so worker never starves pinned CPU GEMM cores.
  const struct timespec ts{0, 15000};  // 15 us
  int polls = 0;
  for (;;) {
    cudaError_t q = cudaEventQuery(g_st.ev_done);
    if (q == cudaSuccess) {
      g_st.in_flight = false;
      std::memcpy(out_f32, g_st.h_out_f32, (size_t)K * sizeof(float));
      return 0;
    }
    if (q != cudaErrorNotReady) {
      return -6;
    }
    if (++polls >= 2000) {
      return -4;
    }
    nanosleep(&ts, nullptr);
  }
}
