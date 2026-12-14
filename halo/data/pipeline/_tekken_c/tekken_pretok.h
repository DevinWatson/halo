// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 AVX2 + full-Unicode DFA pre-tokenizer for Mistral Tekken v15.
// Bit-identical to HuggingFace tokenizers' Split(Regex) across all 1,114,112 Unicode codepoints,
// with branchless AVX2 vpshufb/vpmovmskb/tzcnt ASCII fast path and runtime CPUID+XGETBV guard.

#ifndef HALO_TEKKEN_PRETOK_H
#define HALO_TEKKEN_PRETOK_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define HALO_TEKKEN_X86_64 1
#include <cpuid.h>
#include "mini_avx2.h"
#else
#define HALO_TEKKEN_X86_64 0
#endif

enum {
    HALO_CLS_PUNCT = 0,
    HALO_CLS_SPACE = 1,
    HALO_CLS_SLASH = 2,
    HALO_CLS_NL = 3,
    HALO_CLS_WS = 4,
    HALO_CLS_UPPER = 5,
    HALO_CLS_LOWER = 6,
    HALO_CLS_CASELESS_L = 7,
    HALO_CLS_MARK = 8,
    HALO_CLS_NUM = 9,
};

static inline bool halo_cls_is_U(uint8_t c) {
    return ((1u << c) & ((1u << HALO_CLS_UPPER) | (1u << HALO_CLS_CASELESS_L) | (1u << HALO_CLS_MARK))) != 0u;
}

static inline bool halo_cls_is_L(uint8_t c) {
    return ((1u << c) & ((1u << HALO_CLS_LOWER) | (1u << HALO_CLS_CASELESS_L) | (1u << HALO_CLS_MARK))) != 0u;
}

static inline bool halo_cls_is_B4_body(uint8_t c) {
    return ((1u << c) & ((1u << HALO_CLS_PUNCT) | (1u << HALO_CLS_SLASH) | (1u << HALO_CLS_MARK))) != 0u;
}

static inline bool halo_cls_is_B4_tail(uint8_t c) {
    return c == HALO_CLS_SLASH || c == HALO_CLS_NL;
}

static inline bool halo_cls_is_ws_any(uint8_t c) {
    return ((1u << c) & ((1u << HALO_CLS_SPACE) | (1u << HALO_CLS_NL) | (1u << HALO_CLS_WS))) != 0u;
}

static const uint8_t halo_ascii_class[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 3, 4, 4, 3, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0,
    0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0,
    0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 0, 0, 0, 0, 0,
};

#define HALO_UNI_NUM_BLOCKS 140u
#define HALO_UNI_STAGE1_LEN 4352u

typedef struct {
    uint8_t stage1[HALO_UNI_STAGE1_LEN];
    uint8_t stage2[HALO_UNI_NUM_BLOCKS * 256u];
} HaloUnicodeTable;

__attribute__((visibility("hidden")))
const HaloUnicodeTable* halo_unicode_table(void);

static inline uint8_t halo_uni_lookup(const HaloUnicodeTable* tbl, uint32_t cp) {
    if (cp >= 0x110000u) return HALO_CLS_PUNCT;
    return tbl->stage2[((size_t)tbl->stage1[cp >> 8u] << 8u) | (cp & 0xFFu)];
}

static inline uint8_t halo_decode_utf8_class(
    const uint8_t* data, size_t len, size_t pos, const HaloUnicodeTable* tbl, size_t* adv) {
    uint8_t b0 = data[pos];
    if (b0 < 0x80u) {
        *adv = 1u;
        return halo_ascii_class[b0];
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        uint8_t b1 = data[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *adv = 2u;
                return halo_uni_lookup(tbl, cp);
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        uint8_t b1 = data[pos + 1u], b2 = data[pos + 2u];
        if (((b1 & 0xC0u) == 0x80u) && ((b2 & 0xC0u) == 0x80u)) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12u) | ((uint32_t)(b1 & 0x3Fu) << 6u) | (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *adv = 3u;
                return halo_uni_lookup(tbl, cp);
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        uint8_t b1 = data[pos + 1u], b2 = data[pos + 2u], b3 = data[pos + 3u];
        if (((b1 & 0xC0u) == 0x80u) && ((b2 & 0xC0u) == 0x80u) && ((b3 & 0xC0u) == 0x80u)) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18u) | ((uint32_t)(b1 & 0x3Fu) << 12u) |
                          ((uint32_t)(b2 & 0x3Fu) << 6u) | (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *adv = 4u;
                return halo_uni_lookup(tbl, cp);
            }
        }
    }
    *adv = 1u;
    return HALO_CLS_PUNCT;
}

static inline size_t halo_match_U_star_L_plus(
    const uint8_t* data, size_t len, size_t p, const HaloUnicodeTable* tbl) {
    size_t cur = p, last_L_end = p;
    while (cur < len) {
        size_t adv = 0;
        uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
        if (!halo_cls_is_U(c)) break;
        cur += adv;
        if (halo_cls_is_L(c)) last_L_end = cur;
    }
    size_t p1 = cur;
    while (cur < len) {
        size_t adv = 0;
        uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
        if (!halo_cls_is_L(c)) break;
        cur += adv;
    }
    return (cur > p1) ? cur : last_L_end;
}


static inline uint32_t halo_run_len32(uint32_t mask, uint32_t bit) {
    uint64_t inv = (~(uint64_t)mask) >> bit;
    return (uint32_t)__builtin_ctzll(inv);
}

typedef void (*HaloPieceEmitFn)(const uint8_t* ptr, size_t len, void* ctx);

__attribute__((visibility("hidden")))
size_t halo_next_token_scalar_utf8(const uint8_t* data, size_t len, size_t pos, const HaloUnicodeTable* tbl);

__attribute__((visibility("hidden")))
void halo_pretokenize_tekken_v15(const uint8_t* data, size_t len, HaloPieceEmitFn emit, void* ctx);

#endif  // HALO_TEKKEN_PRETOK_H
