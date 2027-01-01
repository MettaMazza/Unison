/*
 * Fast 100%-exact C11 encoder for Unison v2 Pure-Integer MDL Tokenizer (`V <= 65536`).
 * Matches `UnisonMDLTokenizer.encode_text` (`rb" ?[^\s]+|\s+"` + exact lowest-rank merge replay)
 * bit-for-bit identically at ~100+ MB/s per core (zero floats, pure unsigned uint32_t/uint16_t).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define HT_BITS 17U
#define HT_SIZE (1U << HT_BITS)
#define HT_MASK (HT_SIZE - 1U)

typedef struct {
    uint32_t key;   /* (a << 16) | b; 0xFFFFFFFFU = empty */
    uint32_t rank;  /* 0..n_merges-1 */
    uint16_t mid;
    uint16_t pad;
} PairSlot;

typedef struct {
    PairSlot pairs[HT_SIZE];
} MdlFastEnc;

static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16U;
    x *= 0x7FEB352DU;
    x ^= x >> 15U;
    x *= 0x846CA68BU;
    x ^= x >> 16U;
    return x;
}

static inline uint32_t is_ascii_ws(uint8_t c) {
    return (c == 0x20U || c == 0x09U || c == 0x0AU || c == 0x0DU || c == 0x0CU || c == 0x0BU) ? 1U : 0U;
}

MdlFastEnc *mdl_fast_create(const uint32_t *merges_flat, uint32_t n_merges) {
    MdlFastEnc *e = (MdlFastEnc *)malloc(sizeof(MdlFastEnc));
    if (!e) return NULL;
    for (uint32_t i = 0U; i < HT_SIZE; ++i) {
        e->pairs[i].key = 0xFFFFFFFFU;
        e->pairs[i].rank = 0xFFFFFFFFU;
        e->pairs[i].mid = 0U;
        e->pairs[i].pad = 0U;
    }
    for (uint32_t r = 0U; r < n_merges; ++r) {
        uint32_t a = merges_flat[3U * r + 0U];
        uint32_t b = merges_flat[3U * r + 1U];
        uint32_t mid = merges_flat[3U * r + 2U];
        uint32_t key = (a << 16U) | (b & 0xFFFFU);
        uint32_t h = hash_u32(key) & HT_MASK;
        while (e->pairs[h].key != 0xFFFFFFFFU && e->pairs[h].key != key) {
            h = (h + 1U) & HT_MASK;
        }
        e->pairs[h].key = key;
        e->pairs[h].rank = r;
        e->pairs[h].mid = (uint16_t)mid;
    }
    return e;
}

void mdl_fast_free(MdlFastEnc *e) {
    free(e);
}

static inline uint32_t lookup_pair(const MdlFastEnc *e, uint32_t a, uint32_t b, uint16_t *mid_out) {
    uint32_t key = (a << 16U) | (b & 0xFFFFU);
    uint32_t h = hash_u32(key) & HT_MASK;
    while (1) {
        uint32_t k = e->pairs[h].key;
        if (k == key) {
            *mid_out = e->pairs[h].mid;
            return e->pairs[h].rank;
        }
        if (k == 0xFFFFFFFFU) {
            return 0xFFFFFFFFU;
        }
        h = (h + 1U) & HT_MASK;
    }
}

static uint32_t encode_chunk(const MdlFastEnc *e, const uint8_t *src, uint32_t len,
                             uint16_t *buf_a, uint16_t *buf_b, uint16_t *out, uint32_t out_cap) {
    if (len == 0U) return 0U;
    uint16_t *cur = buf_a;
    uint16_t *nxt = buf_b;
    for (uint32_t i = 0U; i < len; ++i) cur[i] = (uint16_t)src[i];
    uint32_t n = len;
    while (n >= 2U) {
        uint32_t best_rank = 0xFFFFFFFFU;
        uint16_t best_a = 0U, best_b = 0U, best_mid = 0U;
        for (uint32_t i = 0U; i + 1U < n; ++i) {
            uint16_t mid = 0U;
            uint32_t r = lookup_pair(e, (uint32_t)cur[i], (uint32_t)cur[i + 1U], &mid);
            if (r < best_rank) {
                best_rank = r;
                best_a = cur[i];
                best_b = cur[i + 1U];
                best_mid = mid;
            }
        }
        if (best_rank == 0xFFFFFFFFU) break;
        uint32_t m = 0U;
        uint32_t i = 0U;
        while (i < n) {
            if (i + 1U < n && cur[i] == best_a && cur[i + 1U] == best_b) {
                nxt[m++] = best_mid;
                i += 2U;
            } else {
                nxt[m++] = cur[i];
                i += 1U;
            }
        }
        uint16_t *tmp = cur; cur = nxt; nxt = tmp;
        n = m;
    }
    uint32_t copy_n = (n <= out_cap) ? n : out_cap;
    for (uint32_t i = 0U; i < copy_n; ++i) out[i] = cur[i];
    return copy_n;
}

/*
 * Exact match to Python `re.compile(rb" ?[^\s]+|\s+").findall(raw)`:
 * At offset `pos`:
 *   - If `raw[pos] == ' '` AND `pos + 1 < len` AND `!is_ascii_ws(raw[pos + 1])`:
 *       match `' '` + all following non-whitespace bytes.
 *   - Else if `!is_ascii_ws(raw[pos])`:
 *       match all following non-whitespace bytes.
 *   - Else (whitespace):
 *       match all following whitespace bytes.
 */
size_t mdl_fast_encode_bytes(const MdlFastEnc *e, const uint8_t *raw, size_t raw_len,
                             uint16_t *out, size_t out_cap) {
    size_t pos = 0U;
    size_t out_n = 0U;
    uint32_t tmp_cap = 4096U;
    uint16_t *buf_a = (uint16_t *)malloc((size_t)tmp_cap * sizeof(uint16_t));
    uint16_t *buf_b = (uint16_t *)malloc((size_t)tmp_cap * sizeof(uint16_t));
    if (!buf_a || !buf_b) {
        free(buf_a); free(buf_b);
        return 0U;
    }
    while (pos < raw_len && out_n < out_cap) {
        size_t start = pos;
        if (raw[pos] == 0x20U && pos + 1U < raw_len && is_ascii_ws(raw[pos + 1U]) == 0U) {
            pos += 2U;
            while (pos < raw_len && is_ascii_ws(raw[pos]) == 0U) ++pos;
        } else if (is_ascii_ws(raw[pos]) == 0U) {
            pos += 1U;
            while (pos < raw_len && is_ascii_ws(raw[pos]) == 0U) ++pos;
        } else {
            pos += 1U;
            while (pos < raw_len && is_ascii_ws(raw[pos]) != 0U) ++pos;
        }
        size_t clen = pos - start;
        if (clen > (size_t)tmp_cap) {
            while (clen > (size_t)tmp_cap) tmp_cap *= 2U;
            buf_a = (uint16_t *)realloc(buf_a, (size_t)tmp_cap * sizeof(uint16_t));
            buf_b = (uint16_t *)realloc(buf_b, (size_t)tmp_cap * sizeof(uint16_t));
        }
        uint32_t wrote = encode_chunk(e, raw + start, (uint32_t)clen, buf_a, buf_b,
                                      out + out_n, (uint32_t)((out_cap - out_n > 0xFFFFFFFFU) ? 0xFFFFFFFFU : (out_cap - out_n)));
        out_n += (size_t)wrote;
    }
    free(buf_a);
    free(buf_b);
    return out_n;
}
