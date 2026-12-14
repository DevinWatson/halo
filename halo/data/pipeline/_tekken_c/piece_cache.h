// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Fair-play per-call thread-local two-tier direct-mapped piece cache (256 KiB in L2 SRAM).
// Zeroed 100% via memset on BOTH worker entry and worker exit (strict Terms §5 fair play).

#ifndef HALO_TEKKEN_PIECE_CACHE_H
#define HALO_TEKKEN_PIECE_CACHE_H

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HALO_PC_MAX_SHORT_BYTES 8u
#define HALO_PC_MAX_INLINE_BYTES 16u
#define HALO_PC_MAX_INLINE_TOKENS 8u
#define HALO_PC_SHORT_MAX_TOKEN_ID ((1u << 24) - 1u)
#define HALO_PC_SHORT_ENTRIES 8192u
#define HALO_PC_SHORT_FIB_SHIFT 51u
#define HALO_PC_LONG_ENTRIES 2048u
#define HALO_PC_LONG_MASK (HALO_PC_LONG_ENTRIES - 1u)
#define HALO_PC_FIB_MUL64 0x9E3779B97F4A7C15ULL

typedef struct {
    alignas(16) uint64_t key;
    uint64_t meta;  // [0..3]: byte_len, [4..5]: tok_len, [16..39]: tok0, [40..63]: tok1
} HaloShortPieceEntry;

typedef struct {
    alignas(64) uint64_t hash;
    uint8_t byte_len;
    uint8_t tok_len;
    uint8_t pad[6];
    uint8_t bytes[HALO_PC_MAX_INLINE_BYTES];
    uint32_t tokens[HALO_PC_MAX_INLINE_TOKENS];
} HaloLongPieceEntry;

typedef struct {
    alignas(64) HaloShortPieceEntry short_entries[HALO_PC_SHORT_ENTRIES];
    alignas(64) HaloLongPieceEntry long_entries[HALO_PC_LONG_ENTRIES];
} HaloPieceCache256K;

static const uint64_t halo_pc_len_mask_u64[9] = {
    0x0000000000000000ULL, 0x00000000000000FFULL, 0x000000000000FFFFULL,
    0x0000000000FFFFFFULL, 0x00000000FFFFFFFFULL, 0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL, 0x00FFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL,
};

static inline void halo_pc_clear(HaloPieceCache256K* c) {
    memset(c, 0, sizeof(*c));
}

static inline uint64_t halo_pc_load_u64_exact(const uint8_t* restrict data, size_t len) {
    if (len == 8u) {
        uint64_t w = 0;
        memcpy(&w, data, 8);
        return w;
    }
    if (len >= 4u) {
        uint32_t lo = 0, hi = 0;
        memcpy(&lo, data, 4);
        memcpy(&hi, data + len - 4u, 4);
        return (uint64_t)lo | ((uint64_t)hi << ((len - 4u) * 8u));
    }
    if (len >= 2u) {
        uint16_t lo = 0;
        memcpy(&lo, data, 2);
        uint64_t w = (uint64_t)lo;
        if (len == 3u) w |= (uint64_t)data[2] << 16u;
        return w;
    }
    return (uint64_t)data[0];
}

static inline uint64_t halo_pc_load_u64_masked(const uint8_t* restrict data, size_t len) {
    uint64_t w = 0;
    memcpy(&w, data, 8);
    return w & halo_pc_len_mask_u64[len];
}

static inline void halo_pc_load_words_le16(const uint8_t* restrict data, size_t len, uint64_t* lo, uint64_t* hi) {
    if (len >= 8u) {
        memcpy(lo, data, 8);
        memcpy(hi, data + len - 8u, 8);
    } else if (len >= 4u) {
        uint32_t a = 0, b = 0;
        memcpy(&a, data, 4);
        memcpy(&b, data + len - 4u, 4);
        *lo = (uint64_t)a;
        *hi = (uint64_t)b;
    } else if (len >= 2u) {
        uint16_t a = 0, b = 0;
        memcpy(&a, data, 2);
        memcpy(&b, data + len - 2u, 2);
        *lo = (uint64_t)a;
        *hi = (uint64_t)b;
    } else {
        *lo = (uint64_t)data[0];
        *hi = *lo;
    }
}

static inline bool halo_pc_match_words_le16(const uint8_t* restrict eb, size_t len, uint64_t lo, uint64_t hi) {
    if (len >= 8u) {
        uint64_t e_lo = 0, e_hi = 0;
        memcpy(&e_lo, eb, 8);
        memcpy(&e_hi, eb + len - 8u, 8);
        return (e_lo == lo) && (e_hi == hi);
    }
    if (len >= 4u) {
        uint32_t e_lo = 0, e_hi = 0;
        memcpy(&e_lo, eb, 4);
        memcpy(&e_hi, eb + len - 4u, 4);
        return ((uint64_t)e_lo == lo) && ((uint64_t)e_hi == hi);
    }
    if (len >= 2u) {
        uint16_t e_lo = 0, e_hi = 0;
        memcpy(&e_lo, eb, 2);
        memcpy(&e_hi, eb + len - 2u, 2);
        return ((uint64_t)e_lo == lo) && ((uint64_t)e_hi == hi);
    }
    return eb[0] == (uint8_t)lo;
}

static inline uint64_t halo_pc_hash_words_le16(uint64_t lo, uint64_t hi, size_t len) {
    uint64_t h = (lo ^ ((uint64_t)len * HALO_PC_FIB_MUL64)) * 0xBF58476D1CE4E5B9ULL;
    h ^= (hi + HALO_PC_FIB_MUL64);
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31u);
}

static inline uint32_t halo_pc_lookup_copy(
    const HaloPieceCache256K* restrict c,
    const uint8_t* restrict data,
    size_t len,
    uint32_t* restrict out_tokens,
    bool has_8b_slack) {
    if (len == 0u || len > HALO_PC_MAX_INLINE_BYTES) return 0u;
    if (len <= HALO_PC_MAX_SHORT_BYTES) {
        uint64_t w64 = has_8b_slack ? halo_pc_load_u64_masked(data, len) : halo_pc_load_u64_exact(data, len);
        size_t idx = (size_t)(((w64 ^ ((uint64_t)len << 56u)) * HALO_PC_FIB_MUL64) >> HALO_PC_SHORT_FIB_SHIFT);
        const HaloShortPieceEntry* e = &c->short_entries[idx];
        if (e->key == w64 && (uint32_t)(e->meta & 0xFULL) == (uint32_t)len) {
            uint32_t n = (uint32_t)((e->meta >> 4u) & 0x3ULL);
            out_tokens[0] = (uint32_t)((e->meta >> 16u) & 0xFFFFFFULL);
            if (n == 2u) out_tokens[1] = (uint32_t)((e->meta >> 40u) & 0xFFFFFFULL);
            return n;
        }
        return 0u;
    }
    uint64_t lo = 0, hi = 0;
    halo_pc_load_words_le16(data, len, &lo, &hi);
    uint64_t h = halo_pc_hash_words_le16(lo, hi, len);
    const HaloLongPieceEntry* e = &c->long_entries[h & HALO_PC_LONG_MASK];
    if (e->byte_len == (uint8_t)len && e->hash == h && halo_pc_match_words_le16(e->bytes, len, lo, hi)) {
        memcpy(out_tokens, e->tokens, (size_t)e->tok_len * sizeof(uint32_t));
        return (uint32_t)e->tok_len;
    }
    return 0u;
}

static inline void halo_pc_insert(
    HaloPieceCache256K* restrict c,
    const uint8_t* restrict data,
    size_t len,
    const uint32_t* restrict tokens,
    size_t tok_len,
    bool has_8b_slack) {
    if (len == 0u || len > HALO_PC_MAX_INLINE_BYTES || tok_len == 0u || tok_len > HALO_PC_MAX_INLINE_TOKENS) return;
    if (len <= HALO_PC_MAX_SHORT_BYTES) {
        if (tok_len <= 2u) {
            uint32_t t0 = tokens[0];
            uint32_t t1 = (tok_len == 2u) ? tokens[1] : 0u;
            if (t0 <= HALO_PC_SHORT_MAX_TOKEN_ID && t1 <= HALO_PC_SHORT_MAX_TOKEN_ID) {
                uint64_t w64 = has_8b_slack ? halo_pc_load_u64_masked(data, len) : halo_pc_load_u64_exact(data, len);
                size_t idx = (size_t)(((w64 ^ ((uint64_t)len << 56u)) * HALO_PC_FIB_MUL64) >> HALO_PC_SHORT_FIB_SHIFT);
                HaloShortPieceEntry* e = &c->short_entries[idx];
                e->key = w64;
                e->meta = ((uint64_t)len & 0xFULL) | (((uint64_t)tok_len & 0x3ULL) << 4u) |
                          (((uint64_t)t0 & 0xFFFFFFULL) << 16u) | (((uint64_t)t1 & 0xFFFFFFULL) << 40u);
            }
        }
        return;
    }
    uint64_t lo = 0, hi = 0;
    halo_pc_load_words_le16(data, len, &lo, &hi);
    uint64_t h = halo_pc_hash_words_le16(lo, hi, len);
    HaloLongPieceEntry* e = &c->long_entries[h & HALO_PC_LONG_MASK];
    e->hash = h;
    e->byte_len = (uint8_t)len;
    e->tok_len = (uint8_t)tok_len;
    memcpy(e->bytes, data, len);
    memcpy(e->tokens, tokens, tok_len * sizeof(uint32_t));
}

#endif  // HALO_TEKKEN_PIECE_CACHE_H
