#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "split_planes.cuh"

#include "p11b_common.cuh"

__device__ __forceinline__ float2 as_float2(uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
}

__device__ __forceinline__ float dot4_fast(uint32_t sm, uint64_t bits, int group,
                                           P11BLut4 lut, uint32_t x01, uint32_t x23) {
    float a, b, c, d;
    p11b_decode4_f32(sm, bits, group, lut, a, b, c, d);
    float2 x = as_float2(x01), y = as_float2(x23);
    return fmaf(a, x.x, fmaf(b, x.y, fmaf(c, y.x, d * y.y)));
}

__global__ void k_down_v4(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ ev,
    float* __restrict__ t_part,
    int K, int LOW, int SK, P11BLut4 lut)
{
    int r = blockIdx.x, sk = blockIdx.y;
    int tid = threadIdx.x;
    int p0 = rowptr[r], p1 = rowptr[r + 1];
    int n_vec16 = K >> 4;
    int chunk = n_vec16 / SK;
    int i0 = sk * chunk, i1 = (sk == SK - 1) ? n_vec16 : (i0 + chunk);
    const uint4* sm_row = reinterpret_cast<const uint4*>(sm + (size_t)r * K);
    const uint4* x_v = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    #pragma unroll 2
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        uint4 sv = __ldg(sm_row + i);
        uint64_t bits = split_lane(ex, ((size_t)r * n_vec16 + i) * 16);
        uint4 xv0 = __ldg(x_v + (i << 1));
        uint4 xv1 = __ldg(x_v + (i << 1) + 1);
        acc += dot4_fast(sv.x, bits, 0, lut, xv0.x, xv0.y);
        acc += dot4_fast(sv.y, bits, 1, lut, xv0.z, xv0.w);
        acc += dot4_fast(sv.z, bits, 2, lut, xv1.x, xv1.y);
        acc += dot4_fast(sv.w, bits, 3, lut, xv1.z, xv1.w);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, o);
    __shared__ float s_w[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            if (sk == 0) {
                for (int p = p0; p < p1; ++p) v = fmaf(ev[p], __bfloat162float(x[ecol[p]]), v);
            }
            t_part[sk * LOW + r] = v;
        }
    }
}

__global__ void k_up_v4_contig(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ t_part,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ ev,
    __nv_bfloat16* __restrict__ out,
    int HS, int LOW, int HC, int SK, P11BLut4 lut, float inv_hc)
{
    extern __shared__ float2 s_tv2[];
    int low2 = LOW >> 1;
    for (int r2 = threadIdx.x; r2 < low2; r2 += blockDim.x) {
        int r0 = r2 << 1, r1 = r0 + 1;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            if (sk < SK) { a0 += t_part[sk * LOW + r0]; a1 += t_part[sk * LOW + r1]; }
        }
        a0 *= inv_hc; a1 *= inv_hc;
        float t0 = __bfloat162float(__float2bfloat16(a0 / (1.0f + expf(-a0))));
        float t1 = __bfloat162float(__float2bfloat16(a1 / (1.0f + expf(-a1))));
        s_tv2[r2] = make_float2(t0, t1);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * (blockDim.x >> 5) + wid;
    if (j >= HS) return;

    int g = lane >> 3;
    int sub = lane & 7;
    int row = j * HC + g;
    int n_vec16 = LOW >> 4;
    const uint4* sm_row = reinterpret_cast<const uint4*>(sm + (size_t)row * LOW);
    float acc = 0.0f;
    int p0 = rowptr[row], p1 = rowptr[row + 1];
    #pragma unroll 2
    for (int i = sub; i < n_vec16; i += 8) {
        uint64_t bits = split_lane(ex, ((size_t)row * n_vec16 + i) * 16);
        uint4 sv = __ldg(sm_row + i);
        uint32_t words[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a, b, c, d;
            p11b_decode4_f32(words[j], bits, j, lut, a, b, c, d);
            float2 x0 = s_tv2[i*8+2*j], x1 = s_tv2[i*8+2*j+1];
            acc = fmaf(a, x0.x, fmaf(b, x0.y, acc));
            acc = fmaf(c, x1.x, fmaf(d, x1.y, acc));
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

    float contrib = 0.0f;
    if (sub == 0) {
        for (int p = p0; p < p1; ++p) {
            int c = ecol[p];
            float tv_c = (c & 1) ? s_tv2[c >> 1].y : s_tv2[c >> 1].x;
            acc = fmaf(ev[p], tv_c, acc);
        }
        float gate = 1.0f / (1.0f + expf(-acc));
        contrib = gate * __bfloat162float(x[g * HS + j]);
    }
    contrib += __shfl_down_sync(0xFFFFFFFFu, contrib, 16);
    contrib += __shfl_down_sync(0xFFFFFFFFu, contrib, 8);
    if (lane == 0) out[j] = __float2bfloat16(contrib * inv_hc);
}

extern "C" void launch_p11b(
    const void* x,
    const void* wd_sm, const void* wd_ex, const void* wd_rp, const void* wd_ec, const void* wd_ev, uint64_t wd_lo, uint64_t wd_hi,
    const void* wu_sm, const void* wu_ex, const void* wu_rp, const void* wu_ec, const void* wu_ev, uint64_t wu_lo, uint64_t wu_hi,
    void* t_part, void* out, int HS, int LOW, int HC, cudaStream_t s)
{
    constexpr int threads = 128;
    int K = HC * HS;
    // One 16-value vector per thread, bounded by the four scratch rows.
    int SK = min(4, (K / 16 + threads - 1) / threads);
    k_down_v4<<<dim3(LOW, SK), threads, 0, s>>>(
        (const __nv_bfloat16*)x, (const uint8_t*)wd_sm, (const uint8_t*)wd_ex,
        (const int32_t*)wd_rp, (const int32_t*)wd_ec, (const float*)wd_ev,
        (float*)t_part, K, LOW, SK, p11b_make_lut4(wd_lo, wd_hi));
    constexpr int groups = threads / 32;
    int grid = (HS + groups - 1) / groups;
    k_up_v4_contig<<<grid, threads, (LOW >> 1) * sizeof(float2), s>>>(
        (const __nv_bfloat16*)x, (const float*)t_part,
        (const uint8_t*)wu_sm, (const uint8_t*)wu_ex,
        (const int32_t*)wu_rp, (const int32_t*)wu_ec, (const float*)wu_ev,
        (__nv_bfloat16*)out, HS, LOW, HC, SK, p11b_make_lut4(wu_lo, wu_hi), 1.0f / (float)HC);
}
