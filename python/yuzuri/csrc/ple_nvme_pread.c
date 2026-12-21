#define _XOPEN_SOURCE 500
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    int64_t s0;
    int64_t s1;
    int32_t fd;
    int32_t _pad;
    int64_t data_off;
} PleShardDesc;

typedef struct {
    const PleShardDesc* shards;
    int32_t num_shards;
    int32_t row_bytes;
    int64_t vocab_start;
    int64_t vocab_end;
    const int64_t* ids_pin;
    uint8_t* out_pin;
    int32_t count;
} PlePreadJob;

/* 64 MiB direct-mapped O(1) row cache (131072 slots x up to 512B/row = 64 MiB). */
#define PLE_CACHE_SLOTS (1u << 17)
#define PLE_CACHE_MASK  (PLE_CACHE_SLOTS - 1u)
#define PLE_MAX_ROW_B   512

static int64_t* g_cache_tags = NULL;
static uint8_t* g_cache_vals = NULL;
static int32_t  g_cache_rb   = 0;

static void ensure_cache(int32_t rb) {
    if (rb <= 0 || rb > PLE_MAX_ROW_B) return;
    if (g_cache_tags && g_cache_rb == rb) return;
    free(g_cache_tags);
    free(g_cache_vals);
    g_cache_tags = (int64_t*)malloc((size_t)PLE_CACHE_SLOTS * sizeof(int64_t));
    g_cache_vals = (uint8_t*)malloc((size_t)PLE_CACHE_SLOTS * (size_t)rb);
    if (!g_cache_tags || !g_cache_vals) {
        free(g_cache_tags); free(g_cache_vals);
        g_cache_tags = NULL; g_cache_vals = NULL; g_cache_rb = 0;
        return;
    }
    for (uint32_t i = 0; i < PLE_CACHE_SLOTS; ++i) g_cache_tags[i] = -1;
    g_cache_rb = rb;
}

/* Pure-C CUDA Graph host callback (zero GIL, O(1) 64 MiB hash cache). */
void yuzuri_ple_pread_host_cb(void* user_data) {
    const PlePreadJob* job = (const PlePreadJob*)user_data;
    const int32_t n = job->count;
    const int32_t rb = job->row_bytes;
    const int32_t ns = job->num_shards;
    const PleShardDesc* shards = job->shards;
    const int64_t vs = job->vocab_start;
    const int64_t ve = job->vocab_end;
    const int64_t* ids = job->ids_pin;
    uint8_t* out = job->out_pin;

    ensure_cache(rb);
    const int use_cache = (g_cache_tags != NULL && g_cache_rb == rb);

    for (int32_t i = 0; i < n; ++i) {
        int64_t rid = ids[i];
        uint8_t* dst = out + (int64_t)i * rb;
        if (rid < vs || rid >= ve) {
            memset(dst, 0, (size_t)rb);
            continue;
        }
        uint32_t slot = 0;
        if (use_cache) {
            slot = (uint32_t)(((uint64_t)rid * 0x9E3779B97F4A7C15ULL) >> 47) & PLE_CACHE_MASK;
            if (g_cache_tags[slot] == rid) {
                memcpy(dst, g_cache_vals + (size_t)slot * (size_t)rb, (size_t)rb);
                continue;
            }
        }
        int32_t lo = 0, hi = ns;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (shards[mid].s0 <= rid) lo = mid + 1;
            else hi = mid;
        }
        int32_t pos = lo - 1;
        if (pos < 0 || rid >= shards[pos].s1) {
            memset(dst, 0, (size_t)rb);
            continue;
        }
        int64_t off = shards[pos].data_off + (rid - shards[pos].s0) * rb;
        ssize_t got = pread(shards[pos].fd, dst, (size_t)rb, (off_t)off);
        if (got < rb) {
            memset(dst + (got > 0 ? got : 0), 0, (size_t)(rb - (got > 0 ? got : 0)));
        }
        if (use_cache) {
            g_cache_tags[slot] = rid;
            memcpy(g_cache_vals + (size_t)slot * (size_t)rb, dst, (size_t)rb);
        }
    }
}
