#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float2 decode2_p12(uint32_t s01, uint32_t e01, uint32_t base) {
    uint32_t s0 = s01 & 0xFFu, e0 = e01 & 0xFu;
    uint32_t s1 = (s01 >> 8) & 0xFFu, e1 = (e01 >> 4) & 0xFu;
    uint32_t b0 = (e0 == 15u) ? 0u : (((s0 & 0x80u) << 8) | ((e0 + base) << 7) | (s0 & 0x7Fu));
    uint32_t b1 = (e1 == 15u) ? 0u : (((s1 & 0x80u) << 8) | ((e1 + base) << 7) | (s1 & 0x7Fu));
    uint32_t packed = b0 | (b1 << 16);
    __nv_bfloat162 bf2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    return __bfloat1622float2(bf2);
}

__device__ __forceinline__ float dot4_fast(uint32_t sw, uint32_t ew, uint32_t base, uint32_t x01, uint32_t x23) {
    float2 w01 = decode2_p12(sw, ew, base);
    float2 w23 = decode2_p12(sw >> 16, ew >> 8, base);
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x01));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x23));
    return fmaf(w01.x, f01.x, fmaf(w01.y, f01.y, fmaf(w23.x, f23.x, w23.y * f23.y)));
}

__global__ void k_down_v4(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ ev,
    float* __restrict__ t_part,
    int K, int LOW, int SK, uint32_t base)
{
    int r = blockIdx.x, sk = blockIdx.y;
    int tid = threadIdx.x;
    int n_vec16 = K >> 4;
    int chunk = n_vec16 / SK;
    int i0 = sk * chunk, i1 = (sk == SK - 1) ? n_vec16 : (i0 + chunk);
    const uint4* sm_row = reinterpret_cast<const uint4*>(sm + (size_t)r * K);
    const uint2* ex_row = reinterpret_cast<const uint2*>(ex + (size_t)r * (K >> 1));
    const uint4* x_v = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        uint4 sv = __ldg(sm_row + i);
        uint2 ev2 = __ldg(ex_row + i);
        uint4 xv0 = __ldg(x_v + (i << 1));
        uint4 xv1 = __ldg(x_v + (i << 1) + 1);
        acc += dot4_fast(sv.x, ev2.x & 0xFFFFu, base, xv0.x, xv0.y);
        acc += dot4_fast(sv.y, ev2.x >> 16,     base, xv0.z, xv0.w);
        acc += dot4_fast(sv.z, ev2.y & 0xFFFFu, base, xv1.x, xv1.y);
        acc += dot4_fast(sv.w, ev2.y >> 16,     base, xv1.z, xv1.w);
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
                int p0 = rowptr[r], p1 = rowptr[r + 1];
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
    int HS, int LOW, int HC, int SK, uint32_t base, float inv_hc)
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
    int n_vec8 = LOW >> 3;
    const uint2* sm_row = reinterpret_cast<const uint2*>(sm + (size_t)row * LOW);
    const uint32_t* ex_row = reinterpret_cast<const uint32_t*>(ex + (size_t)row * (LOW >> 1));

    float acc = 0.0f;
    for (int i = sub; i < n_vec8; i += 8) {
        uint2 sv = __ldg(sm_row + i);
        uint32_t ew = __ldg(ex_row + i);
        int b2 = i << 2;
        float2 w0 = decode2_p12(sv.x,       ew,        base);
        float2 w1 = decode2_p12(sv.x >> 16, ew >> 8,   base);
        float2 w2 = decode2_p12(sv.y,       ew >> 16,  base);
        float2 w3 = decode2_p12(sv.y >> 16, ew >> 24,  base);
        float2 t0 = s_tv2[b2], t1 = s_tv2[b2 + 1], t2 = s_tv2[b2 + 2], t3 = s_tv2[b2 + 3];
        acc = fmaf(w0.x, t0.x, fmaf(w0.y, t0.y, acc));
        acc = fmaf(w1.x, t1.x, fmaf(w1.y, t1.y, acc));
        acc = fmaf(w2.x, t2.x, fmaf(w2.y, t2.y, acc));
        acc = fmaf(w3.x, t3.x, fmaf(w3.y, t3.y, acc));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

    float contrib = 0.0f;
    if (sub == 0) {
        int p0 = rowptr[row], p1 = rowptr[row + 1];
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

extern "C" void launch_v4(
    const void* x,
    const void* wd_sm, const void* wd_ex, const void* wd_rp, const void* wd_ec, const void* wd_ev, uint32_t wd_base,
    const void* wu_sm, const void* wu_ex, const void* wu_rp, const void* wu_ec, const void* wu_ev, uint32_t wu_base,
    void* t_part, void* out, int HS, int LOW, int HC, cudaStream_t s)
{
    int K = HC * HS, SK = 2;
    k_down_v4<<<dim3(LOW, SK), 128, 0, s>>>(
        (const __nv_bfloat16*)x, (const uint8_t*)wd_sm, (const uint8_t*)wd_ex,
        (const int32_t*)wd_rp, (const int32_t*)wd_ec, (const float*)wd_ev,
        (float*)t_part, K, LOW, SK, wd_base);
    int grid = (HS + 7) / 8;
    k_up_v4_contig<<<grid, 256, (LOW >> 1) * sizeof(float2), s>>>(
        (const __nv_bfloat16*)x, (const float*)t_part,
        (const uint8_t*)wu_sm, (const uint8_t*)wu_ex,
        (const int32_t*)wu_rp, (const int32_t*)wu_ec, (const float*)wu_ev,
        (__nv_bfloat16*)out, HS, LOW, HC, SK, wu_base, 1.0f / (float)HC);
}
