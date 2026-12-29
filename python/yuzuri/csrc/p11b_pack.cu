// Split-plane layout consumed by Koyori split_planes.cuh. Each warp owns
// two consecutive 512-element tiles, including across row boundaries.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "split_planes.cuh"
#include "p11b_common.cuh"

__global__ void pack_pairs(const uint16_t* src, const uint8_t* inv, size_t n,
                           size_t pair0, size_t stride, size_t native_pairs, int* offsets, uint8_t* ex) {
    size_t pair = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (pair * 1024 >= n) return;
    int lane = threadIdx.x % 32;
    uint64_t low[2] = {};
    for (int t = 0; t < 2; ++t) {
        size_t tile = (pair0 + pair) * 2 + t;
        uint16_t high = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            size_t i = pair * 1024 + t * 512 + lane * 16 + j;
            if (i < n) {
                unsigned u = src[i];
                unsigned c = (u & 32767) ? inv[((pair0*1024+i)/stride)*256 + ((u >> 7) & 255)] : 15;
                low[t] |= uint64_t(c & 7) << (3*j);
                high |= (c >> 3) << j;
            }
        }
        unsigned flags = __ballot_sync(0xffffffffu, high != 0);
        if (!ex) {
            if (!lane) offsets[tile+1] = __popc(flags);
        } else {
            auto* data = reinterpret_cast<uint32_t*>(ex+8);
            auto* p = data + (native_pairs ? native_pairs*96 + (pair0+pair)*4 : (pair0+pair)*100 + 96);
            unsigned start = offsets[tile];
            if (!lane) {
                p[2*t] = flags;
                p[2*t+1] = start;
            }
            if (high) {
                auto* masks = reinterpret_cast<uint16_t*>(ex + *reinterpret_cast<uint64_t*>(ex));
                masks[start + __popc(flags & ((1u<<lane)-1))] = high;
            }
        }
    }
    if (ex) {
        auto* p = reinterpret_cast<uint32_t*>(ex+8) + (pair0+pair)*(native_pairs ? 96 : 100) + lane;
        p[0] = low[0];
        p[32] = (low[0] >> 32) | (low[1] << 16);
        p[64] = low[1] >> 16;
    }
}

extern "C" void yuzuri_pack_pairs(const uint16_t* src, const uint8_t* inv, size_t n,
                                  size_t pair0, size_t stride, size_t native_pairs, int* offsets, uint8_t* ex, cudaStream_t stream) {
    pack_pairs<<<(n+8191)/8192,256,0,stream>>>(src,inv,n,pair0,stride,native_pairs,offsets,ex);
}

// A row slice still references the global mask header and absolute CSR offsets.
__global__ void unpack_tile(const uint8_t* sm, const uint8_t* ex, const int* rp,
                            const int* ec, const float* ev, uint16_t* out,
                            int cols, size_t start, ulonglong2 lut, bool bf16, size_t native_pairs) {
    size_t r = blockIdx.x;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        size_t i = r*cols+j;
        uint64_t bits16;
        if (native_pairs) {
            const auto* words = reinterpret_cast<const uint32_t*>(ex+8);
            P11BPlanes planes{words, reinterpret_cast<const uint2*>(words + native_pairs*96),
                              reinterpret_cast<const uint16_t*>(ex+8+400*native_pairs)};
            bits16 = planes.lane16(start/cols+r, cols, j/16);
        } else {
            bits16 = split_lane(ex,start+i);
        }
        unsigned c = split_code(bits16, (start+i)%16);
        unsigned e = reinterpret_cast<const uint8_t*>(&lut)[c];
        unsigned bits = c == 15 ? 0 : ((sm[i]&128)<<8) | (e<<7) | (sm[i]&127);
        out[i] = bf16 ? bits : __half_as_ushort(__float2half(__uint_as_float(bits<<16)));
    }
    __syncthreads();
    for (int j = rp[r]+threadIdx.x; j < rp[r+1]; j += blockDim.x)
        out[r*cols+ec[j]] = bf16 ? __float_as_uint(ev[j])>>16 : __half_as_ushort(__float2half(ev[j]));
}

extern "C" void yuzuri_unpack_tile(const uint8_t* sm, const uint8_t* ex, const int* rp,
                                   const int* ec, const float* ev, uint16_t* out,
                                   int rows, int cols, uint64_t lo, uint64_t hi,
                                   size_t start, int bf16, size_t native_pairs, cudaStream_t stream) {
    unpack_tile<<<rows,256,0,stream>>>(sm,ex,rp,ec,ev,out,cols,start,make_ulonglong2(lo,hi),bf16,native_pairs);
}

// M=1 decode. Each warp reads an entire split-b3 tile (32 lanes x 16
// elements). For short grids, assign several warps to a row and reduce
// within a single CTA. No intermediate weight or partial-sum buffer.
#include <cuda_bf16.h>

template<int Warps, int Steps, bool Ragged=false>
__global__ void p11b_row_gemv(
    const uint4* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rp, const int* __restrict__ ec, const float* __restrict__ ev,
    const uint4* __restrict__ x, __nv_bfloat16* __restrict__ out,
    int rows, int cols, P11BLut4 lut, bool native) {
    constexpr int Rows = Warps == 1 ? 4 : 1;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int r = blockIdx.x * Rows + warp / Warps;
    int sub = warp % Warps;
    if (r >= rows) return;

    p11b_pdl_wait();
    int start = rp[r], end = rp[r + 1];
    float extra = 0;
    for (int e = start + lane + sub * 32; e < end; e += Warps * 32) {
        float input = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x)[ec[e]]);
        extra = fmaf(ev[e], input, extra);
    }

    // The native ABI groups metadata after all words. The flat ABI
    // interleaves it with each pair. Both have four metadata words per pair.
    size_t base = size_t(r) * (cols / 16);
    size_t pairs = (size_t(rows) * cols + 1023) / 1024;
    const auto* data = reinterpret_cast<const uint32_t*>(ex + 8);
    const auto* masks = reinterpret_cast<const uint16_t*>(data + 100 * pairs);
    float acc = 0;
    #pragma unroll
    for (int it = 0; it < Steps; ++it) {
        int i = (sub + it * Warps) * 32 + lane;
        if constexpr (Ragged) { if (i >= cols / 16) continue; }
        size_t q = base + i;
        // A partial row shifts all subsequent lanes in the packed plane.
        int packed_lane = Ragged ? int(q % 32) : lane;
        size_t pair = q / 64;
        int t = (q / 32) % 2;
        const auto* p = data + pair * (native ? 96 : 100);
        const auto* meta = native ? data + pairs * 96 + pair * 4 : p + 96;
        uint2 m = __ldg(reinterpret_cast<const uint2*>(meta) + t);
        uint4 v = __ldg(sm + q);
        uint4 a = __ldg(x + i * 2), b = __ldg(x + i * 2 + 1);
        uint32_t mid = p[32 + packed_lane], tail = p[64 * t + packed_lane];
        uint32_t high = ((m.x >> packed_lane) & 1) ? masks[m.y + __popc(m.x & ((1u << packed_lane) - 1))] : 0;
        uint64_t bits = t ? (mid >> 16) | (uint64_t(tail) << 16) : tail | (uint64_t(mid) << 32);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t y0, y1;
            p11b_decode4_bf16x2(w[j], bits >> (12*j), (high >> (4*j)) & 15, lut, y0, y1);
            acc = fmaf(__uint_as_float(y0 << 16), __uint_as_float(xv[2*j] << 16), acc);
            acc = fmaf(__uint_as_float(y0 & 0xffff0000), __uint_as_float(xv[2*j] & 0xffff0000), acc);
            acc = fmaf(__uint_as_float(y1 << 16), __uint_as_float(xv[2*j+1] << 16), acc);
            acc = fmaf(__uint_as_float(y1 & 0xffff0000), __uint_as_float(xv[2*j+1] & 0xffff0000), acc);
        }
    }
    acc += extra;
    for (int d = 16; d; d /= 2) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if constexpr (Warps > 1) {
        __shared__ float sums[Warps];
        if (!lane) sums[sub] = acc;
        __syncthreads();
        if (!sub && !lane) {
            #pragma unroll
            for (int j = 1; j < Warps; ++j) acc += sums[j];
        }
    }
    p11b_pdl_trigger();
    if (!sub && !lane) out[r] = __float2bfloat16(acc);
}

extern "C" cudaError_t yuzuri_gemv_m1_tiles(
    const uint4* sm, const uint8_t* ex, const int* rp, const int* ec, const float* ev,
    const uint4* x, __nv_bfloat16* out, int rows, int cols, uint64_t lo, uint64_t hi,
    int native, int resident_warps, cudaStream_t stream) {
    P11BLut4 lut = p11b_make_lut4(lo, hi);
    if (cols % 16 != 0) return cudaErrorInvalidValue;
    const int tiles = (cols + 511) / 512;
    const bool split = rows * tiles <= resident_warps;
    #define LAUNCH(W, S, R) p11b_launch_pdl(p11b_row_gemv<W, S, R>, \
        dim3(W == 1 ? (rows + 3) / 4 : rows), W == 1 ? 128 : 32 * W, 0, stream, \
        sm, ex, rp, ec, ev, x, out, rows, cols, lut, native != 0)
    // One warp per tile keeps mask decoding parallel, including the
    // final partial warp. Complete power-of-two grids can instead reuse
    // one warp across tiles when enough rows are already in flight.
    #define ROW(N) case N: \
        if (cols % 512) LAUNCH(N, 1, true); else LAUNCH(N, 1, false); \
        break
    #define REUSE(N) case N: \
        if (cols % 512) LAUNCH(N, 1, true); \
        else if (split) LAUNCH(N, 1, false); else LAUNCH(1, N, false); \
        break
    switch (tiles) {
        ROW(1); REUSE(2); ROW(3); REUSE(4);
        ROW(5); ROW(6); ROW(7); REUSE(8);
        ROW(9); ROW(10); ROW(11); ROW(12);
        case 14:
            if (cols % 512) LAUNCH(14, 1, true);
            else if (rows * 14 <= resident_warps) LAUNCH(14, 1, false);
            else if (rows * 7 <= resident_warps) LAUNCH(7, 2, false);
            else if (rows * 2 <= resident_warps) LAUNCH(2, 7, false);
            else LAUNCH(1, 14, false);
            break;
        case 16:
            if (cols % 512) LAUNCH(16, 1, true);
            else if (rows * 16 <= resident_warps) LAUNCH(16, 1, false);
            else if (rows * 8 <= resident_warps) LAUNCH(8, 2, false);
            else if (rows * 4 <= resident_warps) LAUNCH(4, 4, false);
            else LAUNCH(1, 16, false);
            break;
        case 20:
            if (cols % 512) LAUNCH(20, 1, true);
            else if (rows * 20 <= resident_warps) LAUNCH(20, 1, false);
            else if (rows * 10 <= resident_warps) LAUNCH(10, 2, false);
            else if (rows * 4 <= resident_warps) LAUNCH(4, 5, false);
            else LAUNCH(1, 20, false);
            break;
        case 24:
            if (cols % 512) LAUNCH(24, 1, true);
            else if (rows * 12 <= resident_warps) LAUNCH(12, 2, false);
            else if (rows * 6 <= resident_warps) LAUNCH(6, 4, false);
            else if (rows * 4 <= resident_warps) LAUNCH(4, 6, false);
            else LAUNCH(1, 24, false);
            break;
        default: return cudaErrorInvalidValue;
    }
    #undef REUSE
    #undef ROW
    #undef LAUNCH
    return cudaGetLastError();
}
