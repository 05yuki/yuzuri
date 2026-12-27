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
