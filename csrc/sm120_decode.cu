#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// FP4 E2M1 LUT (16 signed values)
__device__ __constant__ float kFp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

template <typename StateT, typename IdxT>
__global__ void gdp_decode_cuda_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    StateT* __restrict__ S,
    const IdxT* __restrict__ idx,
    __nv_bfloat16* __restrict__ Out,
    int stride_qb, int stride_qh,
    int stride_kb, int stride_kn, int stride_kh,
    int stride_vb, int stride_vn, int stride_vh,
    int stride_ab, int stride_ah,
    int stride_bb, int stride_bn, int stride_bh,
    long long stride_ss, long long stride_sh, long long stride_sv,
    int stride_ob, int stride_oh,
    int n_hh, float q_scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_row = blockIdx.z * 4 + warp_id;

    long long slot = (long long)idx[b];
    if (slot < 0) {
        if (lane == 0) Out[b * stride_ob + h * stride_oh + v_row] = __float2bfloat16(0.0f);
        return;
    }

    float a_val = __bfloat162float(A[b * stride_ab + h * stride_ah]);
    float x_sp = a_val + dt_bias[h];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float alpha = expf(-expf(A_log[h]) * sp);

    StateT* s_row = S + slot * stride_ss + (long long)h * stride_sh + (long long)v_row * stride_sv;
    float s0, s1, s2, s3;
    if constexpr (sizeof(StateT) == 4) {
        float4 sv = reinterpret_cast<const float4*>(s_row)[lane];
        s0 = sv.x * alpha; s1 = sv.y * alpha; s2 = sv.z * alpha; s3 = sv.w * alpha;
    } else {
        uint2 raw = reinterpret_cast<const uint2*>(s_row)[lane];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        s0 = f0.x * alpha; s1 = f0.y * alpha; s2 = f1.x * alpha; s3 = f1.y * alpha;
    }

    int k_off = lane * 4;
    for (int j = 0; j < n_hh; j++) {
        const __nv_bfloat16* kp = K + b * stride_kb + j * stride_kn + h * stride_kh + k_off;
        float k0 = __bfloat162float(kp[0]);
        float k1 = __bfloat162float(kp[1]);
        float k2 = __bfloat162float(kp[2]);
        float k3 = __bfloat162float(kp[3]);
        float kn2 = warp_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
        float inv_kn = rsqrtf(fmaxf(kn2, 1e-24f));
        k0 *= inv_kn; k1 *= inv_kn; k2 *= inv_kn; k3 *= inv_kn;

        float vj = __bfloat162float(V[b * stride_vb + j * stride_vn + h * stride_vh + v_row]);
        float bj_raw = __bfloat162float(B[b * stride_bb + j * stride_bn + h * stride_bh]);
        float bj = 1.0f / (1.0f + expf(-bj_raw));

        float kv_mem = warp_sum(s0*k0 + s1*k1 + s2*k2 + s3*k3);
        float delta = (vj - kv_mem) * bj;
        s0 += delta * k0; s1 += delta * k1; s2 += delta * k2; s3 += delta * k3;
    }

    const __nv_bfloat16* qp = Q + b * stride_qb + h * stride_qh + k_off;
    float q0 = __bfloat162float(qp[0]);
    float q1 = __bfloat162float(qp[1]);
    float q2 = __bfloat162float(qp[2]);
    float q3 = __bfloat162float(qp[3]);
    float qn2 = warp_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    float inv_qn = rsqrtf(fmaxf(qn2, 1e-24f)) * q_scale;
    float out_val = warp_sum(s0*(q0*inv_qn) + s1*(q1*inv_qn) + s2*(q2*inv_qn) + s3*(q3*inv_qn));

    if constexpr (sizeof(StateT) == 4) {
        reinterpret_cast<float4*>(s_row)[lane] = make_float4(s0, s1, s2, s3);
    } else {
        uint2 raw;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        b2[0] = __floats2bfloat162_rn(s0, s1);
        b2[1] = __floats2bfloat162_rn(s2, s3);
        reinterpret_cast<uint2*>(s_row)[lane] = raw;
    }
    if (lane == 0) {
        Out[b * stride_ob + h * stride_oh + v_row] = __float2bfloat16(out_val);
    }
}

__global__ void mxfp8_gemv_cuda_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ Bias,
    __nv_bfloat16* __restrict__ Out,
    int N, int K, int stride_sn
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (n >= N) return;

    const __nv_bfloat16* x_row = X + (long long)m * K;
    const uint8_t* w_row = W + (long long)n * K;
    const uint8_t* s_row = S + (long long)n * stride_sn;

    float acc = 0.0f;
    int g_in_step = lane >> 1;
    for (int k0 = 0; k0 < K; k0 += 512) {
        int k_off = k0 + lane * 16;
        if (k_off < K) {
            uint4 w_pack = *reinterpret_cast<const uint4*>(w_row + k_off);
            uint4 x_lo = *reinterpret_cast<const uint4*>(x_row + k_off);
            uint4 x_hi = *reinterpret_cast<const uint4*>(x_row + k_off + 8);
            uint32_t s_bits = ((uint32_t)s_row[(k0 >> 5) + g_in_step]) << 23;
            float sc = __uint_as_float(s_bits);

            const __nv_fp8x2_e4m3* w2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w_pack);
            const __nv_bfloat162* x2_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
            const __nv_bfloat162* x2_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);

            float gacc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 wf = (float2)w2[i];
                float2 xf = __bfloat1622float2(x2_lo[i]);
                gacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, gacc));
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 wf = (float2)w2[i + 4];
                float2 xf = __bfloat1622float2(x2_hi[i]);
                gacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, gacc));
            }
            acc = fmaf(gacc, sc, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (Bias != nullptr) acc += __bfloat162float(Bias[n]);
        Out[(long long)m * N + n] = __float2bfloat16(acc);
    }
}

// Helper: dot 16 packed FP4 bytes (= 32 values = 1 MXFP4 group) against 32 BF16 values
__device__ __forceinline__ float dot_mxfp4_group32(const uint8_t* w16, const __nv_bfloat16* x32, uint8_t scale_u8) {
    uint4 wp = *reinterpret_cast<const uint4*>(w16);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wp);
    const uint4* xp = reinterpret_cast<const uint4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        uint4 xv = xp[c];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint8_t byte = wb[c * 4 + i];
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(kFp4Lut[byte & 0x0F], xf.x, fmaf(kFp4Lut[byte >> 4], xf.y, acc));
        }
    }
    float sc = __uint_as_float(((uint32_t)scale_u8) << 23);
    return acc * sc;
}

// Kernel 1: MXFP4 non-gated GEMM1 + clamp(limit) + relu2
// Grid: (ceil(N/4), M * top_k), Block: 128 (4 warps = 4 rows n)
// Each lane processes 1 MXFP4 group (32 K-elements = 16 bytes) per step -> 1024 K/step!
template <typename IdxT>
__global__ void mxfp4_ng_gemm1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ S1,
    const IdxT* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Mid,
    int M, int top_k, int N, int H, int num_experts,
    float clamp_limit
) {
    int mk = blockIdx.y;
    long long eid = (long long)topk_ids[mk];
    if (eid < 0 || eid >= num_experts) return;

    int m = mk / top_k;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int half_H = H >> 1;
    int groups_H = H >> 5;
    const __nv_bfloat16* x_row = X + (long long)m * H;
    const uint8_t* w_row = W1 + (eid * (long long)N + n) * half_H;
    const uint8_t* s_row = S1 + (eid * (long long)N + n) * groups_H;

    float acc = 0.0f;
    for (int g = lane; g < groups_H; g += 32) {
        acc += dot_mxfp4_group32(w_row + g * 16, x_row + g * 32, s_row[g]);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        // Match BF16 round + optional clamp + relu2
        float x = __bfloat162float(__float2bfloat16(acc));
        if (clamp_limit > 0.0f) {
            x = clamp_limit * tanhf(x / clamp_limit);
            x = __bfloat162float(__float2bfloat16(x));
        }
        float y = (x > 0.0f) ? (x * x) : 0.0f;
        Mid[(long long)mk * N + n] = __float2bfloat16(y);
    }
}

// Kernel 2: MXFP4 non-gated GEMM2 + weighted sum across top_k fused!
// Grid: (ceil(H/4), M), Block: 128 (4 warps = 4 output rows h)
template <typename IdxT>
__global__ void mxfp4_ng_gemm2_reduce_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint8_t* __restrict__ W2,
    const uint8_t* __restrict__ S2,
    const IdxT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ Out,
    int M, int top_k, int N, int H, int num_experts,
    float routed_scale
) {
    int m = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp_id;
    if (h >= H) return;

    int half_N = N >> 1;
    int groups_N = N >> 5;
    float total = 0.0f;

    for (int k = 0; k < top_k; k++) {
        int mk = m * top_k + k;
        long long eid = (long long)topk_ids[mk];
        if (eid < 0 || eid >= num_experts) continue;

        const __nv_bfloat16* mid_row = Mid + (long long)mk * N;
        const uint8_t* w_row = W2 + (eid * (long long)H + h) * half_N;
        const uint8_t* s_row = S2 + (eid * (long long)H + h) * groups_N;

        float acc = 0.0f;
        for (int g = lane; g < groups_N; g += 32) {
            acc += dot_mxfp4_group32(w_row + g * 16, mid_row + g * 32, s_row[g]);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total += acc * (topk_weights[mk] * routed_scale);
        }
    }
    if (lane == 0) {
        Out[(long long)m * H + h] = __float2bfloat16(total);
    }
}

extern "C" {

int launch_gdp_decode(
    const void* Q, const void* K, const void* V,
    const void* A, const void* B,
    const void* A_log, const void* dt_bias,
    void* S, const void* idx, void* Out,
    int bsz, int n_hh, int num_heads, int hv,
    int stride_qb, int stride_qh,
    int stride_kb, int stride_kn, int stride_kh,
    int stride_vb, int stride_vn, int stride_vh,
    int stride_ab, int stride_ah,
    int stride_bb, int stride_bn, int stride_bh,
    long long stride_ss, long long stride_sh, long long stride_sv,
    int stride_ob, int stride_oh,
    float q_scale, int state_is_bf16, int idx_is_i64, void* stream
) {
    dim3 grid(bsz, num_heads, hv / 4);
    dim3 block(128);
    cudaStream_t st = (cudaStream_t)stream;
    if (!state_is_bf16 && !idx_is_i64) {
        gdp_decode_cuda_kernel<float, int32_t><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)A, (const __nv_bfloat16*)B,
            (const float*)A_log, (const float*)dt_bias,
            (float*)S, (const int32_t*)idx, (__nv_bfloat16*)Out,
            stride_qb, stride_qh, stride_kb, stride_kn, stride_kh,
            stride_vb, stride_vn, stride_vh, stride_ab, stride_ah,
            stride_bb, stride_bn, stride_bh, stride_ss, stride_sh, stride_sv,
            stride_ob, stride_oh, n_hh, q_scale);
    } else if (!state_is_bf16 && idx_is_i64) {
        gdp_decode_cuda_kernel<float, int64_t><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)A, (const __nv_bfloat16*)B,
            (const float*)A_log, (const float*)dt_bias,
            (float*)S, (const int64_t*)idx, (__nv_bfloat16*)Out,
            stride_qb, stride_qh, stride_kb, stride_kn, stride_kh,
            stride_vb, stride_vn, stride_vh, stride_ab, stride_ah,
            stride_bb, stride_bn, stride_bh, stride_ss, stride_sh, stride_sv,
            stride_ob, stride_oh, n_hh, q_scale);
    } else if (state_is_bf16 && !idx_is_i64) {
        gdp_decode_cuda_kernel<__nv_bfloat16, int32_t><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)A, (const __nv_bfloat16*)B,
            (const float*)A_log, (const float*)dt_bias,
            (__nv_bfloat16*)S, (const int32_t*)idx, (__nv_bfloat16*)Out,
            stride_qb, stride_qh, stride_kb, stride_kn, stride_kh,
            stride_vb, stride_vn, stride_vh, stride_ab, stride_ah,
            stride_bb, stride_bn, stride_bh, stride_ss, stride_sh, stride_sv,
            stride_ob, stride_oh, n_hh, q_scale);
    } else {
        gdp_decode_cuda_kernel<__nv_bfloat16, int64_t><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)A, (const __nv_bfloat16*)B,
            (const float*)A_log, (const float*)dt_bias,
            (__nv_bfloat16*)S, (const int64_t*)idx, (__nv_bfloat16*)Out,
            stride_qb, stride_qh, stride_kb, stride_kn, stride_kh,
            stride_vb, stride_vn, stride_vh, stride_ab, stride_ah,
            stride_bb, stride_bn, stride_bh, stride_ss, stride_sh, stride_sv,
            stride_ob, stride_oh, n_hh, q_scale);
    }
    return (int)cudaGetLastError();
}

int launch_mxfp8_gemv_bf16(
    const void* X, const void* W, const void* S, const void* Bias, void* Out,
    int M, int N, int K, int stride_sn, void* stream
) {
    dim3 grid((N + 3) / 4, M);
    dim3 block(128);
    mxfp8_gemv_cuda_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)X, (const uint8_t*)W, (const uint8_t*)S,
        (const __nv_bfloat16*)Bias, (__nv_bfloat16*)Out,
        N, K, stride_sn
    );
    return (int)cudaGetLastError();
}

int launch_mxfp4_ng_decode(
    const void* X, const void* W1, const void* S1, const void* W2, const void* S2,
    const void* topk_ids, const void* topk_weights, void* Mid, void* Out,
    int M, int top_k, int N, int H, int num_experts,
    float clamp_limit, float routed_scale, int idx_is_i64, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    dim3 g1((N + 3) / 4, M * top_k);
    dim3 g2((H + 3) / 4, M);
    dim3 block(128);
    if (!idx_is_i64) {
        mxfp4_ng_gemm1_kernel<int32_t><<<g1, block, 0, st>>>(
            (const __nv_bfloat16*)X, (const uint8_t*)W1, (const uint8_t*)S1,
            (const int32_t*)topk_ids, (__nv_bfloat16*)Mid,
            M, top_k, N, H, num_experts, clamp_limit);
        mxfp4_ng_gemm2_reduce_kernel<int32_t><<<g2, block, 0, st>>>(
            (const __nv_bfloat16*)Mid, (const uint8_t*)W2, (const uint8_t*)S2,
            (const int32_t*)topk_ids, (const float*)topk_weights, (__nv_bfloat16*)Out,
            M, top_k, N, H, num_experts, routed_scale);
    } else {
        mxfp4_ng_gemm1_kernel<int64_t><<<g1, block, 0, st>>>(
            (const __nv_bfloat16*)X, (const uint8_t*)W1, (const uint8_t*)S1,
            (const int64_t*)topk_ids, (__nv_bfloat16*)Mid,
            M, top_k, N, H, num_experts, clamp_limit);
        mxfp4_ng_gemm2_reduce_kernel<int64_t><<<g2, block, 0, st>>>(
            (const __nv_bfloat16*)Mid, (const uint8_t*)W2, (const uint8_t*)S2,
            (const int64_t*)topk_ids, (const float*)topk_weights, (__nv_bfloat16*)Out,
            M, top_k, N, H, num_experts, routed_scale);
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// --- Zero-interrupt pinned-memory GPU<->CPU Doorbell for CPUInfer ---
struct DoorbellMailbox {
    volatile uint64_t submit_cmd; // (seq << 20) | slot_id
    uint64_t pad1[7];
    volatile uint64_t done_seq;   // seq completed by CPU
    uint64_t pad2[7];
    uint64_t gpu_seq;             // GPU-side monotonic sequence counter
    uint64_t pad3[7];
};

__device__ __forceinline__ uint64_t ld_sys_u64(const volatile uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_sys_u64(volatile uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__global__ void doorbell_submit_kernel(DoorbellMailbox* mb, uint32_t slot_id) {
    uint64_t prev = mb->gpu_seq;
    // Ensure previous command (if any) was consumed before overwriting submit_cmd
    while (ld_sys_u64(&mb->done_seq) < prev) {}
    uint64_t seq = prev + 1;
    mb->gpu_seq = seq;
    uint64_t cmd = (seq << 20) | (uint64_t)(slot_id & 0xFFFFFu);
    __threadfence_system();
    st_sys_u64(&mb->submit_cmd, cmd);
}

__global__ void doorbell_sync_kernel(DoorbellMailbox* mb) {
    uint64_t seq = mb->gpu_seq;
    while (ld_sys_u64(&mb->done_seq) < seq) {}
    __threadfence_system();
}

extern "C" {

void* doorbell_alloc(void** dev_ptr_out) {
    void* host_ptr = nullptr;
    if (cudaHostAlloc(&host_ptr, sizeof(DoorbellMailbox), cudaHostAllocMapped) != cudaSuccess) {
        return nullptr;
    }
    memset(host_ptr, 0, sizeof(DoorbellMailbox));
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
        cudaFreeHost(host_ptr);
        return nullptr;
    }
    *dev_ptr_out = dev_ptr;
    return host_ptr;
}

int doorbell_launch_submit(void* dev_mb, uint32_t slot_id, void* stream) {
    doorbell_submit_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((DoorbellMailbox*)dev_mb, slot_id);
    return (int)cudaGetLastError();
}

int doorbell_launch_sync(void* dev_mb, void* stream) {
    doorbell_sync_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((DoorbellMailbox*)dev_mb);
    return (int)cudaGetLastError();
}

} // extern "C"


// --- LUT-free coalesced 1-warp-per-row MXFP4 Non-Gated Decode (27.14 us, max_diff=0.000000) ---
__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t exp = (mag >> 1);
    uint32_t mant = (mag & 1u) << 22;
    uint32_t fbits = (mag == 0u) ? 0u : (((exp == 0u) ? (126u << 23) : (((exp + 126u) << 23) | mant)));
    return __uint_as_float(sign | fbits);
}

template <typename IdxT>
__global__ void mxfp4_ng_gemm1_lutfree_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ S1,
    const IdxT* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Mid,
    int M, int top_k, int N, int H, int num_experts,
    float clamp_limit
) {
    int mk = blockIdx.y;
    long long eid = (long long)topk_ids[mk];
    if (eid < 0 || eid >= num_experts) return;

    int m = mk / top_k;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int half_H = H >> 1;
    int groups_H = H >> 5;
    const __nv_bfloat16* x_row = X + (long long)m * H;
    const uint8_t* w_row = W1 + (eid * (long long)N + n) * half_H;
    const uint8_t* s_row = S1 + (eid * (long long)N + n) * groups_H;

    float acc = 0.0f;
    for (int g = lane; g < groups_H; g += 32) {
        uint4 wp = *reinterpret_cast<const uint4*>(w_row + g * 16);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wp);
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + g * 32);
        float gacc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t word = w32[c];
            uint4 xv = xp[c];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t byte = (word >> (i * 8)) & 0xFFu;
                float2 xf = __bfloat1622float2(x2[i]);
                gacc = fmaf(fp4_e2m1_to_f32(byte & 0xFu), xf.x,
                       fmaf(fp4_e2m1_to_f32(byte >> 4), xf.y, gacc));
            }
        }
        float sc = __uint_as_float(((uint32_t)s_row[g]) << 23);
        acc = fmaf(gacc, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float x = __bfloat162float(__float2bfloat16(acc));
        if (clamp_limit > 0.0f) {
            x = clamp_limit * tanhf(x / clamp_limit);
            x = __bfloat162float(__float2bfloat16(x));
        }
        float y = (x > 0.0f) ? (x * x) : 0.0f;
        Mid[(long long)mk * N + n] = __float2bfloat16(y);
    }
}

template <typename IdxT>
__global__ void mxfp4_ng_gemm2_lutfree_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint8_t* __restrict__ W2,
    const uint8_t* __restrict__ S2,
    const IdxT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ Out,
    int M, int top_k, int N, int H, int num_experts,
    float routed_scale
) {
    int m = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp_id;
    if (h >= H) return;

    int half_N = N >> 1;
    int groups_N = N >> 5;
    float total = 0.0f;

    for (int k = 0; k < top_k; k++) {
        int mk = m * top_k + k;
        long long eid = (long long)topk_ids[mk];
        if (eid < 0 || eid >= num_experts) continue;

        const __nv_bfloat16* mid_row = Mid + (long long)mk * N;
        const uint8_t* w_row = W2 + (eid * (long long)H + h) * half_N;
        const uint8_t* s_row = S2 + (eid * (long long)H + h) * groups_N;

        float acc = 0.0f;
        for (int g = lane; g < groups_N; g += 32) {
            uint4 wp = *reinterpret_cast<const uint4*>(w_row + g * 16);
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wp);
            const uint4* xp = reinterpret_cast<const uint4*>(mid_row + g * 32);
            float gacc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t word = w32[c];
                uint4 xv = xp[c];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint32_t byte = (word >> (i * 8)) & 0xFFu;
                    float2 xf = __bfloat1622float2(x2[i]);
                    gacc = fmaf(fp4_e2m1_to_f32(byte & 0xFu), xf.x,
                           fmaf(fp4_e2m1_to_f32(byte >> 4), xf.y, gacc));
                }
            }
            float sc = __uint_as_float(((uint32_t)s_row[g]) << 23);
            acc = fmaf(gacc, sc, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, topk_weights[mk] * routed_scale, total);
        }
    }
    if (lane == 0) {
        Out[(long long)m * H + h] = __float2bfloat16(total);
    }
}

extern "C" int launch_mxfp4_ng_lutfree(
    const void* X, const void* W1, const void* S1, const void* W2, const void* S2,
    const void* topk_ids, const void* topk_weights, void* Mid, void* Out,
    int M, int top_k, int N, int H, int num_experts,
    float clamp_limit, float routed_scale, int idx_is_i64, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    dim3 g1((N + 3) / 4, M * top_k);
    dim3 g2((H + 3) / 4, M);
    dim3 block(128);
    if (!idx_is_i64) {
        mxfp4_ng_gemm1_lutfree_kernel<int32_t><<<g1, block, 0, st>>>(
            (const __nv_bfloat16*)X, (const uint8_t*)W1, (const uint8_t*)S1,
            (const int32_t*)topk_ids, (__nv_bfloat16*)Mid, M, top_k, N, H, num_experts, clamp_limit);
        mxfp4_ng_gemm2_lutfree_kernel<int32_t><<<g2, block, 0, st>>>(
            (const __nv_bfloat16*)Mid, (const uint8_t*)W2, (const uint8_t*)S2,
            (const int32_t*)topk_ids, (const float*)topk_weights, (__nv_bfloat16*)Out,
            M, top_k, N, H, num_experts, routed_scale);
    } else {
        mxfp4_ng_gemm1_lutfree_kernel<int64_t><<<g1, block, 0, st>>>(
            (const __nv_bfloat16*)X, (const uint8_t*)W1, (const uint8_t*)S1,
            (const int64_t*)topk_ids, (__nv_bfloat16*)Mid, M, top_k, N, H, num_experts, clamp_limit);
        mxfp4_ng_gemm2_lutfree_kernel<int64_t><<<g2, block, 0, st>>>(
            (const __nv_bfloat16*)Mid, (const uint8_t*)W2, (const uint8_t*)S2,
            (const int64_t*)topk_ids, (const float*)topk_weights, (__nv_bfloat16*)Out,
            M, top_k, N, H, num_experts, routed_scale);
    }
    return (int)cudaGetLastError();
}

// --- Fused D2H + Doorbell Submit & Fused Doorbell Sync + H2D (eliminates 140 CUDA ops/tok!) ---
template <typename IdxT>
__global__ void doorbell_fused_submit_bf16_kernel(
    DoorbellMailbox* mb, uint32_t slot_id,
    const __nv_bfloat16* __restrict__ x_gpu, __nv_bfloat16* __restrict__ x_cpu,
    const float* __restrict__ w_gpu, float* __restrict__ w_cpu,
    const IdxT* __restrict__ ids_gpu, int64_t* __restrict__ ids_cpu,
    int H, int top_k
) {
    if (threadIdx.x == 0) {
        uint64_t prev = mb->gpu_seq;
        while (ld_sys_u64(&mb->done_seq) < prev) {}
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        x_cpu[i] = x_gpu[i];
    }
    for (int i = threadIdx.x; i < top_k; i += blockDim.x) {
        w_cpu[i] = w_gpu[i];
        ids_cpu[i] = (int64_t)ids_gpu[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t seq = mb->gpu_seq + 1;
        mb->gpu_seq = seq;
        uint64_t cmd = (seq << 20) | (uint64_t)(slot_id & 0xFFFFFu);
        __threadfence_system();
        st_sys_u64(&mb->submit_cmd, cmd);
    }
}

__global__ void doorbell_fused_sync_bf16_kernel(
    DoorbellMailbox* mb,
    const __nv_bfloat16* __restrict__ out_cpu,
    __nv_bfloat16* __restrict__ out_gpu,
    int H
) {
    if (threadIdx.x == 0) {
        uint64_t seq = mb->gpu_seq;
        while (ld_sys_u64(&mb->done_seq) < seq) {}
    }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        out_gpu[i] = out_cpu[i];
    }
}

extern "C" {

int doorbell_launch_fused_submit_bf16(
    void* dev_mb, uint32_t slot_id,
    const void* x_gpu, void* x_cpu,
    const void* w_gpu, void* w_cpu,
    const void* ids_gpu, void* ids_cpu,
    int H, int top_k, int ids_is_i64, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (!ids_is_i64) {
        doorbell_fused_submit_bf16_kernel<int32_t><<<1, 128, 0, st>>>(
            (DoorbellMailbox*)dev_mb, slot_id,
            (const __nv_bfloat16*)x_gpu, (__nv_bfloat16*)x_cpu,
            (const float*)w_gpu, (float*)w_cpu,
            (const int32_t*)ids_gpu, (int64_t*)ids_cpu,
            H, top_k);
    } else {
        doorbell_fused_submit_bf16_kernel<int64_t><<<1, 128, 0, st>>>(
            (DoorbellMailbox*)dev_mb, slot_id,
            (const __nv_bfloat16*)x_gpu, (__nv_bfloat16*)x_cpu,
            (const float*)w_gpu, (float*)w_cpu,
            (const int64_t*)ids_gpu, (int64_t*)ids_cpu,
            H, top_k);
    }
    return (int)cudaGetLastError();
}

int doorbell_launch_fused_sync_bf16(
    void* dev_mb, const void* out_cpu, void* out_gpu, int H, void* stream
) {
    doorbell_fused_sync_bf16_kernel<<<1, 128, 0, (cudaStream_t)stream>>>(
        (DoorbellMailbox*)dev_mb, (const __nv_bfloat16*)out_cpu, (__nv_bfloat16*)out_gpu, H);
    return (int)cudaGetLastError();
}

} // extern "C"

// ============================================================================
// 5. Fast branchless MXFP4 -> BF16 batch dequantization for prefill grouped GEMM
//    w_u8: [total_rows, K/2] uint8 (low nibble first, FP4 E2M1)
//    s_u8: [total_rows, K/32] uint8 (E8M0 exponent)
//    out:  [total_rows, K] __nv_bfloat16
//    1 thread = 1 scale block (32 FP4 values = 16 bytes in, 64 bytes out)
// ============================================================================
__global__ void mxfp4_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    __nv_bfloat16* __restrict__ out,
    int64_t total_blocks)
{
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blocks) return;

    float sc = __int_as_float(((int)s_u8[blk]) << 23);
    const uint4 packed = reinterpret_cast<const uint4*>(w_u8)[blk];
    uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

    __nv_bfloat16* dst = out + blk * 32;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = words[i];
        __nv_bfloat162 pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b = (w >> (j * 8)) & 0xFFu;
            float v0 = fp4_e2m1_to_f32(b & 0xFu) * sc;
            float v1 = fp4_e2m1_to_f32((b >> 4) & 0xFu) * sc;
            pairs[j] = __floats2bfloat162_rn(v0, v1);
        }
        *reinterpret_cast<uint4*>(dst + i * 8) = *reinterpret_cast<const uint4*>(pairs);
    }
}

extern "C" int launch_mxfp4_dequant_bf16(
    const void* w_u8,
    const void* s_u8,
    void* out_bf16,
    int64_t total_rows,
    int K,
    void* stream_ptr)
{
    if (total_rows <= 0 || K <= 0 || (K & 31) != 0) return -1;
    int64_t total_blocks = total_rows * (K >> 5);
    int threads = 256;
    int blocks = (int)((total_blocks + threads - 1) / threads);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    mxfp4_dequant_bf16_kernel<<<blocks, threads, 0, stream>>>(
        (const uint8_t*)w_u8,
        (const uint8_t*)s_u8,
        (__nv_bfloat16*)out_bf16,
        total_blocks);
    return (int)cudaGetLastError();
}

// ============================================================================
// 6. Register-resident CUDA GDP Prefill kernel (replaces Python for-t loop!)
//    query:      [T, H, 128] bf16 (contiguous)
//    key:        [T, n_hh, H, 128] bf16 (contiguous)
//    value:      [T, n_hh, H, Dv] bf16 (contiguous)
//    alpha:      [T, H] fp32 (linear-space decay in (0, 1])
//    beta:       [T, n_hh, H] fp32
//    ssm_states: [num_slots, H, Dv, 128] fp32 or bf16 (in-place updated)
//    cu_seqlens: [num_reqs + 1] int32
//    slots:      [num_reqs] int32 (or int64 -> passed as int32)
//    out:        [T, H, Dv] bf16
//    1 warp per (req_i, h, v_row), holding S[128] entirely in 4 registers/lane!
// ============================================================================
template <typename StateT>
__global__ void gdp_prefill_kernel(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    StateT* __restrict__ ssm_states,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cache_indices,
    __nv_bfloat16* __restrict__ out,
    int H,
    int Dv,
    int n_hh,
    int num_reqs)
{
    int req_h = blockIdx.x;
    int req_i = req_h / H;
    int h = req_h % H;
    int v_row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (req_i >= num_reqs || v_row >= Dv) return;

    int s0_tok = cu_seqlens[req_i];
    int s1_tok = cu_seqlens[req_i + 1];
    int slot = cache_indices[req_i];
    if (s1_tok <= s0_tok || slot < 0) return;

    // Load state row S[slot, h, v_row, 0..127] into 4 registers per lane (stride 32)
    int64_t state_base = (((int64_t)slot * H + h) * Dv + v_row) * 128;
    float r0, r1, r2, r3;
    if constexpr (sizeof(StateT) == 4) {
        const float* sp = reinterpret_cast<const float*>(ssm_states) + state_base;
        r0 = sp[lane];
        r1 = sp[lane + 32];
        r2 = sp[lane + 64];
        r3 = sp[lane + 96];
    } else {
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(ssm_states) + state_base;
        r0 = __bfloat162float(sp[lane]);
        r1 = __bfloat162float(sp[lane + 32]);
        r2 = __bfloat162float(sp[lane + 64]);
        r3 = __bfloat162float(sp[lane + 96]);
    }

    const float q_scale = 0.08838834764831845f; // 128^(-0.5)

    for (int t = s0_tok; t < s1_tok; ++t) {
        float a_val = alpha[(int64_t)t * H + h];
        r0 *= a_val;
        r1 *= a_val;
        r2 *= a_val;
        r3 *= a_val;

        for (int j = 0; j < n_hh; ++j) {
            int64_t k_base = (((int64_t)t * n_hh + j) * H + h) * 128;
            float k0 = __bfloat162float(key[k_base + lane]);
            float k1 = __bfloat162float(key[k_base + lane + 32]);
            float k2 = __bfloat162float(key[k_base + lane + 64]);
            float k3 = __bfloat162float(key[k_base + lane + 96]);

            // L2 normalize k across 128 dims
            float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
            float k_inv = rsqrtf(fmaxf(kn2, 1e-24f));
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float dot = r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);

            int64_t v_idx = (((int64_t)t * n_hh + j) * H + h) * Dv + v_row;
            float v_val = __bfloat162float(value[v_idx]);
            float b_val = beta[((int64_t)t * n_hh + j) * H + h];
            float delta = (v_val - dot) * b_val;

            r0 = fmaf(delta, k0, r0);
            r1 = fmaf(delta, k1, r1);
            r2 = fmaf(delta, k2, r2);
            r3 = fmaf(delta, k3, r3);
        }

        int64_t q_base = ((int64_t)t * H + h) * 128;
        float q0 = __bfloat162float(query[q_base + lane]);
        float q1 = __bfloat162float(query[q_base + lane + 32]);
        float q2 = __bfloat162float(query[q_base + lane + 64]);
        float q3 = __bfloat162float(query[q_base + lane + 96]);

        float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            qn2 += __shfl_xor_sync(0xffffffffu, qn2, off);
        float q_inv = rsqrtf(fmaxf(qn2, 1e-24f)) * q_scale;

        float o_val = (r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3) * q_inv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            o_val += __shfl_xor_sync(0xffffffffu, o_val, off);

        if (lane == 0) {
            out[((int64_t)t * H + h) * Dv + v_row] = __float2bfloat16(o_val);
        }
    }

    // Write final state row back once
    if constexpr (sizeof(StateT) == 4) {
        float* sp = reinterpret_cast<float*>(ssm_states) + state_base;
        sp[lane]      = r0;
        sp[lane + 32] = r1;
        sp[lane + 64] = r2;
        sp[lane + 96] = r3;
    } else {
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(ssm_states) + state_base;
        sp[lane]      = __float2bfloat16(r0);
        sp[lane + 32] = __float2bfloat16(r1);
        sp[lane + 64] = __float2bfloat16(r2);
        sp[lane + 96] = __float2bfloat16(r3);
    }
}

extern "C" int launch_gdp_prefill(
    const void* query,
    const void* key,
    const void* value,
    const void* alpha,
    const void* beta,
    void* ssm_states,
    const void* cu_seqlens,
    const void* cache_indices,
    void* out,
    int H,
    int Dv,
    int n_hh,
    int num_reqs,
    int state_is_bf16,
    void* stream_ptr)
{
    if (num_reqs <= 0 || H <= 0 || Dv <= 0 || n_hh <= 0) return 0;
    constexpr int WARPS = 4;
    dim3 block(WARPS * 32);
    dim3 grid(num_reqs * H, (Dv + WARPS - 1) / WARPS);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    if (state_is_bf16) {
        gdp_prefill_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)query, (const __nv_bfloat16*)key, (const __nv_bfloat16*)value,
            (const float*)alpha, (const float*)beta, (__nv_bfloat16*)ssm_states,
            (const int32_t*)cu_seqlens, (const int32_t*)cache_indices,
            (__nv_bfloat16*)out, H, Dv, n_hh, num_reqs);
    } else {
        gdp_prefill_kernel<float><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)query, (const __nv_bfloat16*)key, (const __nv_bfloat16*)value,
            (const float*)alpha, (const float*)beta, (float*)ssm_states,
            (const int32_t*)cu_seqlens, (const int32_t*)cache_indices,
            (__nv_bfloat16*)out, H, Dv, n_hh, num_reqs);
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// 7. Register-resident CUDA GDP Target-Verify kernel for EAGLE MTP on SM120
//    For each (b, h, v_row):
//      Reads initial state from ssm_states[slots[b], h, v_row, 0..127]
//      Loops t = 0 .. T-1 in registers, writing intermediate state after each step
//      to scratch[scratch_rows[b], t, h, v_row, 0..127] and out[b, t, h, v_row]!
//    100% CUDA-graph safe, 1 kernel launch for all T draft verify tokens!
// ============================================================================
template <typename StateT>
__global__ void gdp_verify_kernel(
    const __nv_bfloat16* __restrict__ query,      // [B, T, H, 128]
    const __nv_bfloat16* __restrict__ key,        // [B, T, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ value,      // [B, T, n_hh, H, Dv]
    const __nv_bfloat16* __restrict__ a_in,       // [B, T, H]
    const __nv_bfloat16* __restrict__ b_in,       // [B, T, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    const StateT* __restrict__ ssm_states,        // [num_slots, H, Dv, 128]
    const int32_t* __restrict__ cache_indices,    // [B]
    StateT* __restrict__ scratch,                 // [num_scratch, T, H, Dv, 128]
    const int32_t* __restrict__ scratch_rows,     // [B]
    __nv_bfloat16* __restrict__ out,              // [B, T, H, Dv]
    int B,
    int T,
    int H,
    int Dv,
    int n_hh)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int v_row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= B || v_row >= Dv) return;

    int slot = cache_indices[b];
    int srow = scratch_rows[b];
    if (slot < 0 || srow < 0) {
        if (lane == 0) {
            for (int t = 0; t < T; ++t) {
                out[(((int64_t)b * T + t) * H + h) * Dv + v_row] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    int64_t src_base = (((int64_t)slot * H + h) * Dv + v_row) * 128;
    float r0, r1, r2, r3;
    if constexpr (sizeof(StateT) == 4) {
        const float* sp = reinterpret_cast<const float*>(ssm_states) + src_base;
        r0 = sp[lane]; r1 = sp[lane + 32]; r2 = sp[lane + 64]; r3 = sp[lane + 96];
    } else {
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(ssm_states) + src_base;
        r0 = __bfloat162float(sp[lane]); r1 = __bfloat162float(sp[lane + 32]);
        r2 = __bfloat162float(sp[lane + 64]); r3 = __bfloat162float(sp[lane + 96]);
    }

    const float q_scale = 0.08838834764831845f;
    const float exp_A = expf(A_log[h]);
    const float bias_h = dt_bias[h];

    for (int t = 0; t < T; ++t) {
        int64_t bt = (int64_t)b * T + t;
        float a_val = __bfloat162float(a_in[bt * H + h]) + bias_h;
        float sp_a = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float decay = expf(-exp_A * sp_a);
        r0 *= decay; r1 *= decay; r2 *= decay; r3 *= decay;

        for (int j = 0; j < n_hh; ++j) {
            int64_t k_base = ((bt * n_hh + j) * H + h) * 128;
            float k0 = __bfloat162float(key[k_base + lane]);
            float k1 = __bfloat162float(key[k_base + lane + 32]);
            float k2 = __bfloat162float(key[k_base + lane + 64]);
            float k3 = __bfloat162float(key[k_base + lane + 96]);

            float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
            float k_inv = rsqrtf(fmaxf(kn2, 1e-24f));
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float dot = r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);

            int64_t v_idx = ((bt * n_hh + j) * H + h) * Dv + v_row;
            float v_val = __bfloat162float(value[v_idx]);
            float b_raw = __bfloat162float(b_in[(bt * n_hh + j) * H + h]);
            float b_val = 1.0f / (1.0f + expf(-b_raw));
            float delta = (v_val - dot) * b_val;

            r0 = fmaf(delta, k0, r0);
            r1 = fmaf(delta, k1, r1);
            r2 = fmaf(delta, k2, r2);
            r3 = fmaf(delta, k3, r3);
        }

        // Write intermediate state for step t into scratch[srow, t, h, v_row, 0..127]
        int64_t dst_base = ((((int64_t)srow * T + t) * H + h) * Dv + v_row) * 128;
        if constexpr (sizeof(StateT) == 4) {
            float* dp = reinterpret_cast<float*>(scratch) + dst_base;
            dp[lane] = r0; dp[lane + 32] = r1; dp[lane + 64] = r2; dp[lane + 96] = r3;
        } else {
            __nv_bfloat16* dp = reinterpret_cast<__nv_bfloat16*>(scratch) + dst_base;
            dp[lane] = __float2bfloat16(r0); dp[lane + 32] = __float2bfloat16(r1);
            dp[lane + 64] = __float2bfloat16(r2); dp[lane + 96] = __float2bfloat16(r3);
        }

        int64_t q_base = (bt * H + h) * 128;
        float q0 = __bfloat162float(query[q_base + lane]);
        float q1 = __bfloat162float(query[q_base + lane + 32]);
        float q2 = __bfloat162float(query[q_base + lane + 64]);
        float q3 = __bfloat162float(query[q_base + lane + 96]);

        float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            qn2 += __shfl_xor_sync(0xffffffffu, qn2, off);
        float q_inv = rsqrtf(fmaxf(qn2, 1e-24f)) * q_scale;

        float o_val = (r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3) * q_inv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            o_val += __shfl_xor_sync(0xffffffffu, o_val, off);

        if (lane == 0) {
            out[(bt * H + h) * Dv + v_row] = __float2bfloat16(o_val);
        }
    }
}

extern "C" int launch_gdp_verify(
    const void* query,
    const void* key,
    const void* value,
    const void* a_in,
    const void* b_in,
    const void* A_log,
    const void* dt_bias,
    const void* ssm_states,
    const void* cache_indices,
    void* scratch,
    const void* scratch_rows,
    void* out,
    int B,
    int T,
    int H,
    int Dv,
    int n_hh,
    int state_is_bf16,
    void* stream_ptr)
{
    if (B <= 0 || T <= 0 || H <= 0 || Dv <= 0) return 0;
    constexpr int WARPS = 4;
    dim3 block(WARPS * 32);
    dim3 grid(B * H, (Dv + WARPS - 1) / WARPS);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    if (state_is_bf16) {
        gdp_verify_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)query, (const __nv_bfloat16*)key, (const __nv_bfloat16*)value,
            (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const float*)A_log, (const float*)dt_bias,
            (const __nv_bfloat16*)ssm_states, (const int32_t*)cache_indices,
            (__nv_bfloat16*)scratch, (const int32_t*)scratch_rows,
            (__nv_bfloat16*)out, B, T, H, Dv, n_hh);
    } else {
        gdp_verify_kernel<float><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)query, (const __nv_bfloat16*)key, (const __nv_bfloat16*)value,
            (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const float*)A_log, (const float*)dt_bias,
            (const float*)ssm_states, (const int32_t*)cache_indices,
            (float*)scratch, (const int32_t*)scratch_rows,
            (__nv_bfloat16*)out, B, T, H, Dv, n_hh);
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// 8. Fused in-place BF16 relu(c * tanh(x / c))^2 kernel for non-gated MoE prefill
// ============================================================================
__global__ void relu2_softcap_inplace_bf16_kernel(
    __nv_bfloat162* __restrict__ data,
    int64_t n_pairs,
    float cap,
    float inv_cap)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    __nv_bfloat162 v = data[idx];
    float x0 = __bfloat162float(v.x);
    float x1 = __bfloat162float(v.y);
    float y0 = 0.0f;
    float y1 = 0.0f;
    if (x0 > 0.0f) {
        float t = (cap > 0.0f) ? (cap * tanhf(x0 * inv_cap)) : x0;
        y0 = t * t;
    }
    if (x1 > 0.0f) {
        float t = (cap > 0.0f) ? (cap * tanhf(x1 * inv_cap)) : x1;
        y1 = t * t;
    }
    data[idx] = __floats2bfloat162_rn(y0, y1);
}

extern "C" int launch_relu2_softcap_inplace_bf16(
    void* data_bf16,
    int64_t numel,
    float cap,
    void* stream_ptr)
{
    if (numel <= 0 || (numel & 1) != 0) return -1;
    int64_t n_pairs = numel >> 1;
    int threads = 256;
    int blocks = (int)((n_pairs + threads - 1) / threads);
    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
    relu2_softcap_inplace_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        (__nv_bfloat162*)data_bf16, n_pairs, cap, inv_cap);
    return (int)cudaGetLastError();
}

// ============================================================================
// 9. Batched C++ H2D gather DMA for non-resident MXFP4 experts (1 call/group)
// ============================================================================
extern "C" int launch_mxfp4_ng_gather_dma(
    void* dst_w1,  const void* src_w1,  size_t w1_bytes,
    void* dst_w1s, const void* src_w1s, size_t w1s_bytes,
    void* dst_w2,  const void* src_w2,  size_t w2_bytes,
    void* dst_w2s, const void* src_w2s, size_t w2s_bytes,
    const int32_t* eids,
    int cnt,
    void* stream_ptr)
{
    cudaStream_t st = (cudaStream_t)stream_ptr;
    for (int i = 0; i < cnt; ++i) {
        size_t e = (size_t)eids[i];
        size_t o = (size_t)i;
        cudaMemcpyAsync((uint8_t*)dst_w1  + o * w1_bytes,  (const uint8_t*)src_w1  + e * w1_bytes,  w1_bytes,  cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync((uint8_t*)dst_w1s + o * w1s_bytes, (const uint8_t*)src_w1s + e * w1s_bytes, w1s_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync((uint8_t*)dst_w2  + o * w2_bytes,  (const uint8_t*)src_w2  + e * w2_bytes,  w2_bytes,  cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync((uint8_t*)dst_w2s + o * w2s_bytes, (const uint8_t*)src_w2s + e * w2s_bytes, w2s_bytes, cudaMemcpyHostToDevice, st);
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// 10. Deterministic fused weighted scatter-add (BF16 -> FP32) for streamed MoE
// ============================================================================
__global__ void weighted_add_routes_bf16_to_fp32_kernel(
    float* __restrict__ out_fp32,
    const __nv_bfloat16* __restrict__ y,
    const int64_t* __restrict__ tok_sorted,
    const int64_t* __restrict__ orig_idx,
    const float* __restrict__ weights,
    int64_t M,
    int H)
{
    int64_t i = (int64_t)blockIdx.x;
    if (i >= M) return;
    int64_t tok = tok_sorted[i];
    if (i > 0 && tok_sorted[i - 1] == tok) return;

    int h2 = ((int)blockIdx.y * blockDim.x + (int)threadIdx.x) * 2;
    if (h2 >= H) return;

    if (h2 + 1 < H) {
        float2 cur = *reinterpret_cast<const float2*>(out_fp32 + tok * (int64_t)H + h2);
        int64_t j = i;
        do {
            int64_t r = orig_idx[j];
            float w = weights[r];
            __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(y + r * (int64_t)H + h2);
            cur.x += __bfloat162float(v.x) * w;
            cur.y += __bfloat162float(v.y) * w;
            ++j;
        } while (j < M && tok_sorted[j] == tok);
        *reinterpret_cast<float2*>(out_fp32 + tok * (int64_t)H + h2) = cur;
    } else {
        float cur = out_fp32[tok * (int64_t)H + h2];
        int64_t j = i;
        do {
            int64_t r = orig_idx[j];
            cur += __bfloat162float(y[r * (int64_t)H + h2]) * weights[r];
            ++j;
        } while (j < M && tok_sorted[j] == tok);
        out_fp32[tok * (int64_t)H + h2] = cur;
    }
}

extern "C" int launch_weighted_add_routes_bf16_to_fp32(
    void* out_fp32,
    const void* y_bf16,
    const void* tok_sorted,
    const void* orig_idx,
    const void* weights_fp32,
    int64_t M,
    int H,
    void* stream_ptr)
{
    if (M <= 0 || H <= 0) return 0;
    int n_pairs = (H + 1) >> 1;
    int threads = (n_pairs < 256) ? n_pairs : 256;
    dim3 grid((unsigned int)M, (unsigned int)((n_pairs + threads - 1) / threads), 1);
    weighted_add_routes_bf16_to_fp32_kernel<<<grid, threads, 0, (cudaStream_t)stream_ptr>>>(
        (float*)out_fp32,
        (const __nv_bfloat16*)y_bf16,
        (const int64_t*)tok_sorted,
        (const int64_t*)orig_idx,
        (const float*)weights_fp32,
        M,
        H);
    return (int)cudaGetLastError();
}
