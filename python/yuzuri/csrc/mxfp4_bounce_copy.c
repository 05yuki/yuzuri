#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline void nt_memcpy(void *dst, const void *src, size_t len) {
#if defined(__AVX2__)
    if (len >= 256) {
        uint8_t *d = (uint8_t *)dst;
        const uint8_t *s = (const uint8_t *)src;
        size_t i = 0;
        while (i < len && (((uintptr_t)(d + i)) & 31)) {
            d[i] = s[i];
            ++i;
        }
        for (; i + 128 <= len; i += 128) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(s + i));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(s + i + 32));
            __m256i v2 = _mm256_loadu_si256((const __m256i *)(s + i + 64));
            __m256i v3 = _mm256_loadu_si256((const __m256i *)(s + i + 96));
            _mm256_stream_si256((__m256i *)(d + i), v0);
            _mm256_stream_si256((__m256i *)(d + i + 32), v1);
            _mm256_stream_si256((__m256i *)(d + i + 64), v2);
            _mm256_stream_si256((__m256i *)(d + i + 96), v3);
        }
        for (; i + 32 <= len; i += 32) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(s + i));
            _mm256_stream_si256((__m256i *)(d + i), v0);
        }
        for (; i < len; ++i) d[i] = s[i];
        return;
    }
#endif
    memcpy(dst, src, len);
}

static inline void nt_fence(void) {
#if defined(__AVX2__)
    _mm_sfence();
#endif
}

void *yuzuri_alloc_thp(size_t sz) {
    if (sz == 0) sz = 4096;
    const size_t ALIGN = 2 * 1024 * 1024;
    size_t aligned = (sz + ALIGN - 1) & ~(ALIGN - 1);
    void *p = NULL;
    if (posix_memalign(&p, ALIGN, aligned) != 0) return NULL;
    madvise(p, aligned, MADV_HUGEPAGE);
    memset(p, 0, aligned);
    return p;
}

void yuzuri_free_thp(void *p) {
    free(p);
}

/*
 * Copy cnt experts from mmap-backed per-expert pointers into contiguous pinned bounce buffers.
 * Uses AVX2 non-temporal stores to avoid RFO DRAM traffic and PCIe H2D contention.
 */
void mxfp4_ng_copy_group(
    int cnt,
    const int32_t *indices,
    const uintptr_t *w1_ptrs,
    const uintptr_t *w1s_ptrs,
    const uintptr_t *w2_ptrs,
    const int64_t *w2_strides,
    const uintptr_t *w2s_ptrs,
    const int64_t *w2s_strides,
    uint8_t *dst_w1,
    uint8_t *dst_w1s,
    uint8_t *dst_w2,
    uint8_t *dst_w2s,
    size_t w1_bytes,
    size_t w1s_bytes,
    int64_t H,
    size_t w2_row_bytes,
    size_t w2s_row_bytes,
    int n_threads
) {
    size_t w2_bytes = (size_t)H * w2_row_bytes;
    size_t w2s_bytes = (size_t)H * w2s_row_bytes;
    int nt = (n_threads > 0 && n_threads < cnt) ? n_threads : (cnt > 0 ? cnt : 1);
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < cnt; ++i) {
        int32_t e = indices[i];
        nt_memcpy(dst_w1 + (size_t)i * w1_bytes, (const void *)w1_ptrs[e], w1_bytes);
        nt_memcpy(dst_w1s + (size_t)i * w1s_bytes, (const void *)w1s_ptrs[e], w1s_bytes);

        const uint8_t *s2 = (const uint8_t *)w2_ptrs[e];
        uint8_t *d2 = dst_w2 + (size_t)i * w2_bytes;
        int64_t st2 = w2_strides[e];
        if ((size_t)st2 == w2_row_bytes) {
            nt_memcpy(d2, s2, w2_bytes);
        } else {
            for (int64_t r = 0; r < H; ++r) {
                nt_memcpy(d2 + (size_t)r * w2_row_bytes, s2 + (size_t)r * (size_t)st2, w2_row_bytes);
            }
        }

        const uint8_t *s2s = (const uint8_t *)w2s_ptrs[e];
        uint8_t *d2s = dst_w2s + (size_t)i * w2s_bytes;
        int64_t st2s = w2s_strides[e];
        if ((size_t)st2s == w2s_row_bytes) {
            nt_memcpy(d2s, s2s, w2s_bytes);
        } else {
            for (int64_t r = 0; r < H; ++r) {
                memcpy(d2s + (size_t)r * w2s_row_bytes, s2s + (size_t)r * (size_t)st2s, w2s_row_bytes);
            }
        }
        nt_fence();
    }
}
