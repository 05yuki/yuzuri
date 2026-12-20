// p12_cpu_avx2.c: Rattle-style 32-wide dual-LUT AVX2 vpshufb CPU P12 GEMV (0.25 insns/elem!).
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <omp.h>

static inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// 32-wide Rattle dual-LUT vpshufb P12 GEMV (K % 32 == 0).
// lut_hi[i] = exp_lut[i] >> 1, lut_lo[i] = (exp_lut[i] & 1) << 7 (both 0 at i=15).
void p12_avx2_gemv_f32(
    const uint8_t *sm,
    const uint8_t *ex,
    const uint8_t *exp_lut,
    const int32_t *rowptr,
    const int32_t *ecol,
    const float *eval,
    const float *x,
    float *y,
    int N,
    int K,
    int num_escapes,
    int n_threads) {
  uint8_t lhi[16], llo[16];
  for (int i = 0; i < 15; ++i) {
    lhi[i] = exp_lut[i] >> 1;
    llo[i] = (uint8_t)((exp_lut[i] & 1u) << 7);
  }
  lhi[15] = 0;
  llo[15] = 0;
  __m256i lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lhi));
  __m256i lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)llo));
  __m256i m0f = _mm256_set1_epi8(0x0F);
  __m256i m80 = _mm256_set1_epi8((char)0x80);
  __m256i m7f = _mm256_set1_epi8(0x7F);
  __m256i z = _mm256_setzero_si256();

  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int r = 0; r < N; ++r) {
    const uint8_t *sm_r = sm + (size_t)r * K;
    const uint8_t *ex_r = ex + (size_t)r * (K >> 1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int c = 0; c < K; c += 32) {
      // Load 16 bytes of ex -> 32 nibble indices in lane-matched order!
      __m128i e16 = _mm_loadu_si128((const __m128i *)(ex_r + (c >> 1)));
      __m128i elo = _mm_and_si128(e16, _mm256_castsi256_si128(m0f));
      __m128i ehi = _mm_and_si128(_mm_srli_epi16(e16, 4), _mm256_castsi256_si128(m0f));
      __m128i idx_lo16 = _mm_unpacklo_epi8(elo, ehi);  // elems 0..15
      __m128i idx_hi16 = _mm_unpackhi_epi8(elo, ehi);  // elems 16..31
      __m256i idx32 = _mm256_inserti128_si256(_mm256_castsi128_si256(idx_lo16), idx_hi16, 1);

      __m256i is_esc = _mm256_cmpeq_epi8(idx32, m0f);
      __m256i sm32 = _mm256_andnot_si256(is_esc, _mm256_loadu_si256((const __m256i *)(sm_r + c)));

      // Dual Rattle vpshufb: 32 BF16 weights reconstructed in 6 AVX2 instructions!
      __m256i hi = _mm256_or_si256(_mm256_and_si256(sm32, m80), _mm256_shuffle_epi8(lut_hi, idx32));
      __m256i lo = _mm256_or_si256(_mm256_and_si256(sm32, m7f), _mm256_shuffle_epi8(lut_lo, idx32));

      // Interleave lo/hi bytes -> BF16 pairs:
      // b0 has elems [0..7] in low 128b, [16..23] in high 128b
      // b1 has elems [8..15] in low 128b, [24..31] in high 128b
      __m256i b0 = _mm256_unpacklo_epi8(lo, hi);
      __m256i b1 = _mm256_unpackhi_epi8(lo, hi);

      // Zero-extend BF16 -> FP32 (shift left 16 = unpack with zero!)
      __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, b0)); // [0..3, 16..19]
      __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, b0)); // [4..7, 20..23]
      __m256 w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, b1)); // [8..11, 24..27]
      __m256 w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, b1)); // [12..15, 28..31]

      // Load x in matching lane order (0..3|16..19, 4..7|20..23, 8..11|24..27, 12..15|28..31)
      __m256 x0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 0)),  _mm_loadu_ps(x + c + 16), 1);
      __m256 x1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 4)),  _mm_loadu_ps(x + c + 20), 1);
      __m256 x2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 8)),  _mm_loadu_ps(x + c + 24), 1);
      __m256 x3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 12)), _mm_loadu_ps(x + c + 28), 1);

      acc0 = _mm256_fmadd_ps(w0, x0, acc0);
      acc1 = _mm256_fmadd_ps(w1, x1, acc1);
      acc2 = _mm256_fmadd_ps(w2, x2, acc2);
      acc3 = _mm256_fmadd_ps(w3, x3, acc3);
    }
    float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    if (num_escapes > 0 && rowptr != NULL) {
      int s0 = rowptr[r], s1 = rowptr[r + 1];
      for (int i = s0; i < s1; ++i) sum += eval[i] * x[ecol[i]];
    }
    y[r] = sum;
  }
}

void bf16_avx2_gemv_f32(
    const uint16_t *w_bf16,
    const float *x,
    float *y,
    int N,
    int K,
    int n_threads) {
  __m256i z = _mm256_setzero_si256();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int r = 0; r < N; ++r) {
    const uint16_t *wr = w_bf16 + (size_t)r * K;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int c = 0; c < K; c += 16) {
      __m256i b = _mm256_loadu_si256((const __m256i *)(wr + c));
      __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, b));
      __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, b));
      __m256 x0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 0)), _mm_loadu_ps(x + c + 8), 1);
      __m256 x1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + c + 4)), _mm_loadu_ps(x + c + 12), 1);
      acc0 = _mm256_fmadd_ps(w0, x0, acc0);
      acc1 = _mm256_fmadd_ps(w1, x1, acc1);
    }
    y[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
  }
}
