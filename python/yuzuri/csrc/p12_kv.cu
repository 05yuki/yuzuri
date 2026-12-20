// p12_kv.cu: Bit-exact dynamic LLM-Fold12 (P12) lossless BF16 KV cache codec.
// Fixed 400-byte stride per 256-element BF16 chunk (vs 512 bytes raw BF16 = 21.875% saved):
//   [0..255]   sm[256]     : sign(1) | mantissa(7) for each element
//   [256..383] ex[128]     : 4-bit exponent codes (2 per byte):
//                              0     = exact zero (exp=0, mant=0; sign kept in sm)
//                              1..14 = base_exp + (code - 1)
//                              15    = escape (exact 8-bit exp in trailer or overflow)
//   [384..399] trailer[16] : [0]=base_exp, [1]=n_esc (0..7 inline, 0xFF=overflow),
//                            if n_esc <= 7: 7 x (col_u8, raw_exp_u8)
//                            if n_esc == 0xFF: [4..7]=uint32 overflow_slot (256B raw exps)
// Guarantees 0-bit-diff round-trip for ALL 65,536 uint16 bit patterns (incl. -0, subnormals, Inf, NaN).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

static constexpr int P12_KV_CHUNK = 256;
static constexpr int P12_KV_STRIDE = 400;  // 256 + 128 + 16 (16-byte aligned)

__device__ __forceinline__ int warp_max_int(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o > v) v = o;
  }
  return v;
}

__global__ void __launch_bounds__(256, 4)
k_p12_kv_pack_bf16(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint8_t* __restrict__ overflow_exps,   // [overflow_cap, 256] raw 8-bit exps
    uint32_t* __restrict__ overflow_cursor, // [0]=allocated, [1]=overflow_err
    uint32_t overflow_cap,
    size_t num_chunks) {
  const size_t cid = ((size_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (cid >= num_chunks) return;
  const int lane = threadIdx.x & 31;

  // Each lane loads 8 consecutive BF16 elements (16B uint4).
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + cid * P12_KV_CHUNK) + lane);
  uint16_t v[8];
  v[0] = (uint16_t)(raw.x & 0xFFFFu);
  v[1] = (uint16_t)(raw.x >> 16);
  v[2] = (uint16_t)(raw.y & 0xFFFFu);
  v[3] = (uint16_t)(raw.y >> 16);
  v[4] = (uint16_t)(raw.z & 0xFFFFu);
  v[5] = (uint16_t)(raw.z >> 16);
  v[6] = (uint16_t)(raw.w & 0xFFFFu);
  v[7] = (uint16_t)(raw.w >> 16);

  uint8_t sm[8];
  uint8_t exp8[8];
  int local_max = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint16_t b = v[i];
    uint8_t e = (uint8_t)((b >> 7) & 0xFFu);
    uint8_t s = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
    sm[i] = s;
    exp8[i] = e;
    if (e > 0 && e < 255 && (int)e > local_max) local_max = (int)e;
  }

  int max_exp = warp_max_int(local_max);
  int base_exp = (max_exp > 14) ? (max_exp - 13) : 1;
  if (base_exp > 241) base_exp = 241;  // keep base_exp + 13 <= 254 (never collide with Inf/NaN 255)

  uint8_t code[8];
  int local_esc = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint16_t b = v[i];
    uint8_t e = exp8[i];
    if ((b & 0x7FFFu) == 0u) {
      code[i] = 0u;  // exact +/-0.0
    } else if (e >= (uint8_t)base_exp && e <= (uint8_t)(base_exp + 13)) {
      code[i] = (uint8_t)(e - (uint8_t)base_exp + 1u);  // 1..14
    } else {
      code[i] = 15u;
      local_esc++;
    }
  }

  // Warp prefix sum of local_esc
  int esc_prefix = local_esc;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int prev = __shfl_up_sync(0xFFFFFFFFu, esc_prefix, off);
    if (lane >= off) esc_prefix += prev;
  }
  const int total_esc = __shfl_sync(0xFFFFFFFFu, esc_prefix, 31);
  int esc_off = esc_prefix - local_esc;

  uint8_t* out = dst + cid * P12_KV_STRIDE;

  // Store sm[256] (8 bytes per lane -> uint2)
  uint2 sm_u2;
  sm_u2.x = (uint32_t)sm[0] | ((uint32_t)sm[1] << 8) | ((uint32_t)sm[2] << 16) | ((uint32_t)sm[3] << 24);
  sm_u2.y = (uint32_t)sm[4] | ((uint32_t)sm[5] << 8) | ((uint32_t)sm[6] << 16) | ((uint32_t)sm[7] << 24);
  reinterpret_cast<uint2*>(out)[lane] = sm_u2;

  // Store ex[128] (4 bytes per lane -> uint32_t)
  uint32_t ex_u32 =
      ((uint32_t)code[0] | ((uint32_t)code[1] << 4)) |
      (((uint32_t)code[2] | ((uint32_t)code[3] << 4)) << 8) |
      (((uint32_t)code[4] | ((uint32_t)code[5] << 4)) << 16) |
      (((uint32_t)code[6] | ((uint32_t)code[7] << 4)) << 24);
  reinterpret_cast<uint32_t*>(out + 256)[lane] = ex_u32;

  uint8_t* trailer = out + 384;
  if (total_esc <= 7) {
    if (lane == 0) {
      trailer[0] = (uint8_t)base_exp;
      trailer[1] = (uint8_t)total_esc;
    }
    if (local_esc > 0) {
      int k = esc_off;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (code[i] == 15u) {
          trailer[2 + 2 * k] = (uint8_t)(lane * 8 + i);
          trailer[2 + 2 * k + 1] = exp8[i];
          k++;
        }
      }
    }
  } else {
    uint32_t slot = 0u;
    if (lane == 0) {
      slot = atomicAdd(&overflow_cursor[0], 1u);
      trailer[0] = (uint8_t)base_exp;
      trailer[1] = 0xFFu;
      *reinterpret_cast<uint32_t*>(trailer + 4) = slot;
      if (slot >= overflow_cap) {
        atomicAdd(&overflow_cursor[1], 1u);
      }
    }
    slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
    if (slot < overflow_cap && overflow_exps != nullptr) {
      uint2 e_u2;
      e_u2.x = (uint32_t)exp8[0] | ((uint32_t)exp8[1] << 8) | ((uint32_t)exp8[2] << 16) | ((uint32_t)exp8[3] << 24);
      e_u2.y = (uint32_t)exp8[4] | ((uint32_t)exp8[5] << 8) | ((uint32_t)exp8[6] << 16) | ((uint32_t)exp8[7] << 24);
      reinterpret_cast<uint2*>(overflow_exps + (size_t)slot * P12_KV_CHUNK)[lane] = e_u2;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_p12_kv_unpack_bf16(
    const uint8_t* __restrict__ src,
    const uint8_t* __restrict__ overflow_exps,
    uint16_t* __restrict__ dst,
    size_t num_chunks) {
  const size_t cid = ((size_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (cid >= num_chunks) return;
  const int lane = threadIdx.x & 31;

  const uint8_t* in = src + cid * P12_KV_STRIDE;
  const uint2 sm_u2 = __ldg(reinterpret_cast<const uint2*>(in) + lane);
  const uint32_t ex_u32 = __ldg(reinterpret_cast<const uint32_t*>(in + 256) + lane);
  const uint4 tr = __ldg(reinterpret_cast<const uint4*>(in + 384));

  const uint8_t base_exp = (uint8_t)(tr.x & 0xFFu);
  const uint8_t n_esc = (uint8_t)((tr.x >> 8) & 0xFFu);

  uint8_t sm[8] = {
      (uint8_t)(sm_u2.x & 0xFFu), (uint8_t)((sm_u2.x >> 8) & 0xFFu),
      (uint8_t)((sm_u2.x >> 16) & 0xFFu), (uint8_t)(sm_u2.x >> 24),
      (uint8_t)(sm_u2.y & 0xFFu), (uint8_t)((sm_u2.y >> 8) & 0xFFu),
      (uint8_t)((sm_u2.y >> 16) & 0xFFu), (uint8_t)(sm_u2.y >> 24),
  };

  uint8_t exp8[8];
  if (n_esc == 0xFFu) {
    const uint32_t slot = tr.y;
    const uint2 e_u2 = __ldg(reinterpret_cast<const uint2*>(overflow_exps + (size_t)slot * P12_KV_CHUNK) + lane);
    exp8[0] = (uint8_t)(e_u2.x & 0xFFu);
    exp8[1] = (uint8_t)((e_u2.x >> 8) & 0xFFu);
    exp8[2] = (uint8_t)((e_u2.x >> 16) & 0xFFu);
    exp8[3] = (uint8_t)(e_u2.x >> 24);
    exp8[4] = (uint8_t)(e_u2.y & 0xFFu);
    exp8[5] = (uint8_t)((e_u2.y >> 8) & 0xFFu);
    exp8[6] = (uint8_t)((e_u2.y >> 16) & 0xFFu);
    exp8[7] = (uint8_t)(e_u2.y >> 24);
  } else {
    uint8_t tr_b[16];
    *reinterpret_cast<uint4*>(tr_b) = tr;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint8_t c = (uint8_t)((ex_u32 >> (4 * i)) & 0xFu);
      if (c == 0u) {
        exp8[i] = 0u;
      } else if (c < 15u) {
        exp8[i] = (uint8_t)(base_exp + c - 1u);
      } else {
        uint8_t col = (uint8_t)(lane * 8 + i);
        uint8_t e = 0u;
        for (int k = 0; k < (int)n_esc; ++k) {
          if (tr_b[2 + 2 * k] == col) {
            e = tr_b[2 + 2 * k + 1];
            break;
          }
        }
        exp8[i] = e;
      }
    }
  }

  uint16_t out16[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint16_t s = (uint16_t)(sm[i] & 0x80u) << 8;
    uint16_t e = (uint16_t)exp8[i] << 7;
    uint16_t m = (uint16_t)(sm[i] & 0x7Fu);
    out16[i] = s | e | m;
  }
  uint4 out_u4;
  out_u4.x = (uint32_t)out16[0] | ((uint32_t)out16[1] << 16);
  out_u4.y = (uint32_t)out16[2] | ((uint32_t)out16[3] << 16);
  out_u4.z = (uint32_t)out16[4] | ((uint32_t)out16[5] << 16);
  out_u4.w = (uint32_t)out16[6] | ((uint32_t)out16[7] << 16);
  reinterpret_cast<uint4*>(dst + cid * P12_KV_CHUNK)[lane] = out_u4;
}

extern "C" {

int p12_kv_chunk_elems() { return P12_KV_CHUNK; }
int p12_kv_chunk_stride_bytes() { return P12_KV_STRIDE; }

int p12_kv_pack_bf16(
    const void* src_bf16,
    void* dst_p12,
    void* overflow_exps,
    void* overflow_cursor,
    uint32_t overflow_cap,
    size_t num_chunks,
    void* stream) {
  if (num_chunks == 0) return 0;
  const int warps_per_block = 8;
  const unsigned int blocks = (unsigned int)((num_chunks + warps_per_block - 1) / warps_per_block);
  k_p12_kv_pack_bf16<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream>>>(
      static_cast<const uint16_t*>(src_bf16),
      static_cast<uint8_t*>(dst_p12),
      static_cast<uint8_t*>(overflow_exps),
      static_cast<uint32_t*>(overflow_cursor),
      overflow_cap,
      num_chunks);
  return (int)cudaGetLastError();
}

int p12_kv_unpack_bf16(
    const void* src_p12,
    const void* overflow_exps,
    void* dst_bf16,
    size_t num_chunks,
    void* stream) {
  if (num_chunks == 0) return 0;
  const int warps_per_block = 8;
  const unsigned int blocks = (unsigned int)((num_chunks + warps_per_block - 1) / warps_per_block);
  k_p12_kv_unpack_bf16<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream>>>(
      static_cast<const uint8_t*>(src_p12),
      static_cast<const uint8_t*>(overflow_exps),
      static_cast<uint16_t*>(dst_bf16),
      num_chunks);
  return (int)cudaGetLastError();
}

}  // extern "C"
