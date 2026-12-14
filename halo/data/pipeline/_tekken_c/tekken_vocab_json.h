// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Pure-C11 16-pthread AVX2 quote-scan + hardware CRC32C Tekken JSON vocab parser
// and flat pre-zeroed open-addressed hash table (zero C++ STL, zero <Python.h>).

#ifndef HALO_TEKKEN_C11_VOCAB_JSON_H
#define HALO_TEKKEN_C11_VOCAB_JSON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tekken_crc32c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HALO_TEKKEN_EMPTY_RANK 0xFFFFFFFFu
#define HALO_TEKKEN_DEAD_TOKEN 0xFFFFFFFEu

// Special-token behavior flags matching HuggingFace `tokenizers` AddedToken.
#define HALO_TOK_FLAG_SINGLE_WORD (1u << 0)
#define HALO_TOK_FLAG_LSTRIP      (1u << 1)
#define HALO_TOK_FLAG_RSTRIP      (1u << 2)
#define HALO_TOK_FLAG_SPECIAL     (1u << 3)

// 16-byte flat open-addressed hash table slot (4 slots per 64-byte cache line).
// rank_plus_1 == 0 means empty (allows OS pre-zeroed calloc/mmap without memset).
// For len <= 8: key_or_hash holds zero-padded little-endian bytes (zero arena reads).
// For len > 8:  key_or_hash holds 64-bit CRC32C hash; meta >> 8 indexes into arena.
typedef struct __attribute__((aligned(16))) TekkenVocabSlot {
    uint64_t key_or_hash;
    uint32_t rank_plus_1;
    uint32_t meta;  // bits [0..7] = len (3..255), bits [8..31] = arena offset
} TekkenVocabSlot;

typedef struct TekkenVocabTable {
    uint32_t byte_to_id[256];  // 1 KiB L1d LUT: rank + 1 (0 == empty)
    uint32_t* ascii2_lut;      // 64 KiB L1d LUT (128x128 uint32_t) for 2-byte ASCII pieces: rank + 1
    uint32_t* pair2_id;        // 256 KiB full 2-byte LUT (65536 uint32_t): rank + 1 (0 == empty)
    TekkenVocabSlot* slots;    // power-of-2 table (e.g. 2^18 = 262,144 slots = 4 MB)
    size_t capacity;
    size_t mask;
    uint8_t* arena;
    size_t arena_size;
    uint32_t max_token_len;
    size_t total_vocab_entries;
} TekkenVocabTable;

typedef struct TekkenSpecialTokens {
    uint8_t* bytes;
    size_t bytes_len;
    int32_t* offs;
    uint32_t* ids;
    uint8_t* flags;
    int32_t count;
} TekkenSpecialTokens;

static inline uint32_t tekken_vocab_byte_id(const TekkenVocabTable* v, uint8_t b) {
    uint32_t rp1 = v->byte_to_id[b];
    return rp1 ? (rp1 - 1u) : HALO_TEKKEN_EMPTY_RANK;
}

static inline uint32_t tekken_vocab_lookup_pair2(const TekkenVocabTable* v, uint8_t b0, uint8_t b1) {
    if (((b0 | b1) & 0x80u) == 0u) {
        uint32_t rp1 = v->ascii2_lut[((uint32_t)b0 << 7u) | (uint32_t)b1];
        return rp1 ? (rp1 - 1u) : HALO_TEKKEN_EMPTY_RANK;
    }
    uint32_t rp1 = v->pair2_id[(uint16_t)b0 | ((uint16_t)b1 << 8u)];
    return rp1 ? (rp1 - 1u) : HALO_TEKKEN_EMPTY_RANK;
}

static inline void tekken_vocab_prefetch_short_u64(const TekkenVocabTable* v, uint64_t w, uint32_t len) {
    uint64_t h = tekken_crc32c_u64_len(w, len);
    __builtin_prefetch(&v->slots[(size_t)h & v->mask], 0, 3);
}

static inline uint32_t tekken_vocab_lookup_short_u64(const TekkenVocabTable* v, uint64_t w, uint32_t len) {
    uint64_t h = tekken_crc32c_u64_len(w, len);
    size_t idx = (size_t)h & v->mask;
    const TekkenVocabSlot* tbl = v->slots;
    const size_t m = v->mask;
    for (;;) {
        const TekkenVocabSlot* s = &tbl[idx];
        uint32_t rp1 = s->rank_plus_1;
        if (rp1 == 0u) return HALO_TEKKEN_EMPTY_RANK;
        if (s->key_or_hash == w && (s->meta & 0xFFu) == len) return rp1 - 1u;
        idx = (idx + 1u) & m;
    }
}

static inline uint32_t tekken_vocab_lookup_long(const TekkenVocabTable* v, const uint8_t* data, size_t len) {
    uint64_t h = tekken_crc32c_bytes(data, len);
    size_t idx = (size_t)h & v->mask;
    const TekkenVocabSlot* tbl = v->slots;
    const uint8_t* ar = v->arena;
    const size_t m = v->mask;
    for (;;) {
        const TekkenVocabSlot* s = &tbl[idx];
        uint32_t rp1 = s->rank_plus_1;
        if (rp1 == 0u) return HALO_TEKKEN_EMPTY_RANK;
        if (s->key_or_hash == h && (s->meta & 0xFFu) == (uint32_t)len &&
            memcmp(ar + (s->meta >> 8u), data, len) == 0) {
            return rp1 - 1u;
        }
        idx = (idx + 1u) & m;
    }
}

static inline uint32_t tekken_vocab_lookup(const TekkenVocabTable* v, const uint8_t* data, size_t len) {
    if (len == 1u) return tekken_vocab_byte_id(v, data[0]);
    if (len == 2u) return tekken_vocab_lookup_pair2(v, data[0], data[1]);
    if (len <= 8u) return tekken_vocab_lookup_short_u64(v, tekken_load_u64_safe(data, len), (uint32_t)len);
    if (len <= 255u) return tekken_vocab_lookup_long(v, data, len);
    return HALO_TEKKEN_EMPTY_RANK;
}

// Parse an in-memory tokenizer.json buffer into `out_vocab` (and optionally `out_specials`).
// Returns 0 on success, non-zero on failure.
int tekken_vocab_parse_json_buffer(
    const char* buf,
    size_t len,
    int include_specials,
    int require_v15,
    int n_threads,
    TekkenVocabTable* out_vocab,
    TekkenSpecialTokens* out_specials);

// mmap and parse a tokenizer.json file on disk.
// Returns 0 on success, non-zero on failure.
int tekken_vocab_parse_json_file(
    const char* path,
    int include_specials,
    int require_v15,
    int n_threads,
    TekkenVocabTable* out_vocab,
    TekkenSpecialTokens* out_specials);

void tekken_vocab_free(TekkenVocabTable* v);
void tekken_specials_free(TekkenSpecialTokens* s);

#ifdef __cplusplus
}
#endif

#endif  // HALO_TEKKEN_C11_VOCAB_JSON_H
