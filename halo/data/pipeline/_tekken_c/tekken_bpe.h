// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 Tekken BPE encoder (SWAR uint64_t flat hash table +
// register/stack short-piece merge + O(n log n) linked-list/min-heap long-piece merge).

#ifndef HALO_TEKKEN_BPE_H
#define HALO_TEKKEN_BPE_H

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HALO_BPE_EMPTY_RANK 0xFFFFFFFFu
#define HALO_BPE_DEAD_TOKEN 0xFFFFFFFEu

static const uint64_t halo_bpe_mask64[9] = {
    0x0000000000000000ULL, 0x00000000000000FFULL, 0x000000000000FFFFULL,
    0x0000000000FFFFFFULL, 0x00000000FFFFFFFFULL, 0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL, 0x00FFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL,
};

static inline uint64_t halo_bpe_wymix(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    unsigned __int128 r = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64u);
#else
    uint64_t x = a ^ b;
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
#endif
}

static inline uint64_t halo_bpe_load_u64_safe(const uint8_t* p, size_t len) {
    if (len >= 4u) {
        uint32_t lo = 0, hi = 0;
        memcpy(&lo, p, 4);
        memcpy(&hi, p + len - 4u, 4);
        return (uint64_t)lo | ((uint64_t)hi << ((len - 4u) * 8u));
    }
    if (len >= 2u) {
        uint16_t lo = 0;
        memcpy(&lo, p, 2);
        uint64_t v = (uint64_t)lo;
        if (len == 3u) v |= (uint64_t)p[2] << 16u;
        return v;
    }
    return len == 1u ? (uint64_t)p[0] : 0ULL;
}

static inline uint64_t halo_bpe_hash_u64_len(uint64_t w, uint32_t len) {
    return halo_bpe_wymix(w ^ ((uint64_t)len << 56u), 0x9E3779B97F4A7C15ULL);
}

static inline uint64_t halo_bpe_hash_long_bytes(const uint8_t* p, size_t len) {
    uint64_t seed = 0x2D358DCCAA6C78A5ULL ^ ((uint64_t)len * 0x9E3779B97F4A7C15ULL);
    size_t i = 0;
    while (i + 16u <= len) {
        uint64_t a = 0, b = 0;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8u, 8);
        seed = halo_bpe_wymix(seed ^ a, b ^ 0x8BB84B93962EACC9ULL);
        i += 16u;
    }
    if (i + 8u <= len) {
        uint64_t a = 0, b = 0;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + len - 8u, 8);
        seed = halo_bpe_wymix(seed ^ a, b ^ 0xA0761D6478BD642FULL);
    } else if (i < len) {
        uint64_t a = halo_bpe_load_u64_safe(p + i, len - i);
        seed = halo_bpe_wymix(seed ^ a, 0xE7037ED1A0B428DBULL);
    }
    return halo_bpe_wymix(seed, 0x9E3779B97F4A7C15ULL ^ (uint64_t)len);
}

typedef struct {
    alignas(16) uint64_t key_or_hash;
    uint32_t rank;
    uint32_t meta;  // [0..7] = len (3..255), [8..31] = arena offset
} HaloVocabSlot;

typedef struct {
    uint64_t key;  // (uint64_t(rank) << 32) | start_offset
    uint32_t node;
    uint32_t expected_mid;
    uint32_t expected_end;
} HaloBpeHeapEntry;

typedef struct {
    int32_t* prev;
    int32_t* next;
    uint32_t* start;
    uint32_t* end;
    uint32_t* tok_id;
    size_t node_cap;
    HaloBpeHeapEntry* heap;
    size_t heap_len;
    size_t heap_cap;
} HaloTekkenWorkspace;

static inline void halo_bpe_ws_init(HaloTekkenWorkspace* ws) {
    memset(ws, 0, sizeof(*ws));
}

static inline void halo_bpe_ws_free(HaloTekkenWorkspace* ws) {
    free(ws->prev);
    free(ws->next);
    free(ws->start);
    free(ws->end);
    free(ws->tok_id);
    free(ws->heap);
    memset(ws, 0, sizeof(*ws));
}

static inline bool halo_bpe_ws_ensure_nodes(HaloTekkenWorkspace* ws, size_t n) {
    if (n <= ws->node_cap) return true;
    size_t ncap = ws->node_cap ? ws->node_cap : 256u;
    while (ncap < n) ncap <<= 1u;
    int32_t* p1 = (int32_t*)realloc(ws->prev, ncap * sizeof(int32_t));
    if (!p1) return false;
    ws->prev = p1;
    int32_t* p2 = (int32_t*)realloc(ws->next, ncap * sizeof(int32_t));
    if (!p2) return false;
    ws->next = p2;
    uint32_t* p3 = (uint32_t*)realloc(ws->start, ncap * sizeof(uint32_t));
    if (!p3) return false;
    ws->start = p3;
    uint32_t* p4 = (uint32_t*)realloc(ws->end, ncap * sizeof(uint32_t));
    if (!p4) return false;
    ws->end = p4;
    uint32_t* p5 = (uint32_t*)realloc(ws->tok_id, ncap * sizeof(uint32_t));
    if (!p5) return false;
    ws->tok_id = p5;
    ws->node_cap = ncap;
    return true;
}

static inline bool halo_bpe_ws_heap_push(HaloTekkenWorkspace* ws, HaloBpeHeapEntry e) {
    if (ws->heap_len == ws->heap_cap) {
        size_t ncap = ws->heap_cap ? (ws->heap_cap << 1u) : 512u;
        HaloBpeHeapEntry* nh = (HaloBpeHeapEntry*)realloc(ws->heap, ncap * sizeof(HaloBpeHeapEntry));
        if (!nh) return false;
        ws->heap = nh;
        ws->heap_cap = ncap;
    }
    size_t i = ws->heap_len++;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1u;
        if (ws->heap[p].key <= e.key) break;
        ws->heap[i] = ws->heap[p];
        i = p;
    }
    ws->heap[i] = e;
    return true;
}

static inline HaloBpeHeapEntry halo_bpe_ws_heap_pop(HaloTekkenWorkspace* ws) {
    HaloBpeHeapEntry top = ws->heap[0];
    HaloBpeHeapEntry last = ws->heap[--ws->heap_len];
    size_t n = ws->heap_len;
    if (n > 0u) {
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1u) + 1u;
            if (l >= n) break;
            size_t r = l + 1u;
            size_t c = (r < n && ws->heap[r].key < ws->heap[l].key) ? r : l;
            if (last.key <= ws->heap[c].key) break;
            ws->heap[i] = ws->heap[c];
            i = c;
        }
        ws->heap[i] = last;
    }
    return top;
}

typedef struct {
    uint32_t byte_to_id[256];
    uint32_t* ascii2_lut;  // 128 x 128 = 16,384 x 4B = 64 KiB L1d/L2-hot direct 2-byte ASCII LUT
    uint32_t* pair2_id;
    HaloVocabSlot* slots;
    uint8_t* arena;
    size_t arena_len;
    size_t table_cap;
    size_t mask;
    uint32_t max_token_len;
} HaloTekkenVocab;

static inline void halo_vocab_free(HaloTekkenVocab* v) {
    free(v->ascii2_lut);
    free(v->pair2_id);
    free(v->slots);
    free(v->arena);
    memset(v, 0, sizeof(*v));
}

static inline bool halo_vocab_build(
    HaloTekkenVocab* v,
    const uint8_t* bytes_blob,
    const uint32_t* offsets,
    const uint32_t* token_ids,
    uint32_t num_tokens) {
    memset(v, 0, sizeof(*v));
    for (size_t i = 0; i < 256u; ++i) v->byte_to_id[i] = HALO_BPE_EMPTY_RANK;
    v->ascii2_lut = (uint32_t*)malloc(16384u * sizeof(uint32_t));
    v->pair2_id = (uint32_t*)malloc(65536u * sizeof(uint32_t));
    if (!v->ascii2_lut || !v->pair2_id) {
        halo_vocab_free(v);
        return false;
    }
    for (size_t i = 0; i < 16384u; ++i) v->ascii2_lut[i] = HALO_BPE_EMPTY_RANK;
    for (size_t i = 0; i < 65536u; ++i) v->pair2_id[i] = HALO_BPE_EMPTY_RANK;

    size_t count_ge3 = 0;
    size_t arena_bytes = 0;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        uint32_t len = offsets[i + 1u] - offsets[i];
        if (len == 0u || len > 255u) continue;
        if (len > v->max_token_len) v->max_token_len = len;
        if (len >= 3u) {
            ++count_ge3;
            if (len > 8u) arena_bytes += len;
        }
    }

    size_t cap = 1024u;
    while (cap < count_ge3 * 2u) cap <<= 1u;
    v->slots = (HaloVocabSlot*)malloc(cap * sizeof(HaloVocabSlot));
    v->arena = (uint8_t*)malloc(arena_bytes + 8u);
    if (!v->slots || !v->arena) {
        halo_vocab_free(v);
        return false;
    }
    for (size_t i = 0; i < cap; ++i) {
        v->slots[i].key_or_hash = 0;
        v->slots[i].rank = HALO_BPE_EMPTY_RANK;
        v->slots[i].meta = 0;
    }
    v->table_cap = cap;
    v->mask = cap - 1u;
    v->arena_len = 0;

    for (uint32_t i = 0; i < num_tokens; ++i) {
        uint32_t off = offsets[i];
        uint32_t len = offsets[i + 1u] - off;
        uint32_t tid = token_ids[i];
        if (len == 0u || len > 255u || tid >= HALO_BPE_DEAD_TOKEN) continue;
        const uint8_t* p = bytes_blob + off;

        if (len == 1u) {
            v->byte_to_id[p[0]] = tid;
        } else if (len == 2u) {
            uint16_t k = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
            v->pair2_id[k] = tid;
            if ((p[0] | p[1]) < 0x80u) {
                v->ascii2_lut[((size_t)p[0] << 7u) | (size_t)p[1]] = tid;
            }
        } else if (len <= 8u) {
            uint64_t w = halo_bpe_load_u64_safe(p, len);
            uint64_t h = halo_bpe_hash_u64_len(w, len);
            size_t idx = (size_t)h & v->mask;
            while (v->slots[idx].rank != HALO_BPE_EMPTY_RANK) {
                if (v->slots[idx].key_or_hash == w && (v->slots[idx].meta & 0xFFu) == len) {
                    if (tid < v->slots[idx].rank) v->slots[idx].rank = tid;
                    break;
                }
                idx = (idx + 1u) & v->mask;
            }
            if (v->slots[idx].rank == HALO_BPE_EMPTY_RANK) {
                v->slots[idx].key_or_hash = w;
                v->slots[idx].rank = tid;
                v->slots[idx].meta = len;
            }
        } else {
            uint64_t h = halo_bpe_hash_long_bytes(p, len);
            size_t idx = (size_t)h & v->mask;
            while (v->slots[idx].rank != HALO_BPE_EMPTY_RANK) {
                if (v->slots[idx].key_or_hash == h && (v->slots[idx].meta & 0xFFu) == len &&
                    memcmp(v->arena + (v->slots[idx].meta >> 8u), p, len) == 0) {
                    if (tid < v->slots[idx].rank) v->slots[idx].rank = tid;
                    break;
                }
                idx = (idx + 1u) & v->mask;
            }
            if (v->slots[idx].rank == HALO_BPE_EMPTY_RANK) {
                uint32_t arena_off = (uint32_t)v->arena_len;
                if (arena_off >= (1u << 24u)) {
                    halo_vocab_free(v);
                    return false;
                }
                memcpy(v->arena + v->arena_len, p, len);
                v->arena_len += len;
                v->slots[idx].key_or_hash = h;
                v->slots[idx].rank = tid;
                v->slots[idx].meta = (arena_off << 8u) | len;
            }
        }
    }

    for (size_t i = 0; i < 256u; ++i) {
        if (v->byte_to_id[i] == HALO_BPE_EMPTY_RANK) {
            halo_vocab_free(v);
            return false;
        }
    }
    return true;
}

#ifndef HALO_BPE_BUILD_ONLY
static inline uint32_t halo_vocab_lookup_pair2(const HaloTekkenVocab* v, uint8_t b0, uint8_t b1) {
    return v->pair2_id[(uint16_t)b0 | ((uint16_t)b1 << 8u)];
}

static inline uint32_t halo_vocab_lookup_short_u64(const HaloTekkenVocab* v, uint64_t w, uint32_t len) {
    uint64_t h = halo_bpe_hash_u64_len(w, len);
    size_t idx = (size_t)h & v->mask;
    const HaloVocabSlot* tbl = v->slots;
    const size_t m = v->mask;
    for (;;) {
        const HaloVocabSlot* s = &tbl[idx];
        if (s->rank == HALO_BPE_EMPTY_RANK) return HALO_BPE_EMPTY_RANK;
        if (s->key_or_hash == w && (s->meta & 0xFFu) == len) return s->rank;
        idx = (idx + 1u) & m;
    }
}

static inline uint32_t halo_vocab_lookup_long(const HaloTekkenVocab* v, const uint8_t* data, size_t len) {
    uint64_t h = halo_bpe_hash_long_bytes(data, len);
    size_t idx = (size_t)h & v->mask;
    const HaloVocabSlot* tbl = v->slots;
    const uint8_t* ar = v->arena;
    const size_t m = v->mask;
    for (;;) {
        const HaloVocabSlot* s = &tbl[idx];
        if (s->rank == HALO_BPE_EMPTY_RANK) return HALO_BPE_EMPTY_RANK;
        if (s->key_or_hash == h && (s->meta & 0xFFu) == len && memcmp(ar + (s->meta >> 8u), data, len) == 0) {
            return s->rank;
        }
        idx = (idx + 1u) & m;
    }
}

#ifdef HALO_BPE_IMPL
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_8(const HaloTekkenVocab* v, uint64_t w, size_t len, uint32_t* out) {
    uint8_t pos[9];
    uint32_t rank[8];
    uint32_t tok_id[8];
    size_t m = len;
    uint32_t best_rank = HALO_BPE_EMPTY_RANK;
    size_t best_idx = 0;

    for (size_t i = 0; i < len; ++i) {
        pos[i] = (uint8_t)i;
        tok_id[i] = v->byte_to_id[(w >> (i * 8u)) & 0xFFu];
    }
    pos[len] = (uint8_t)len;
    for (size_t i = 0; i + 1u < len; ++i) {
        uint32_t r = v->pair2_id[(w >> (i * 8u)) & 0xFFFFu];
        rank[i] = r;
        if (r < best_rank) {
            best_rank = r;
            best_idx = i;
        }
    }
    while (best_rank != HALO_BPE_EMPTY_RANK) {
        tok_id[best_idx] = best_rank;
        --m;
        for (size_t k = best_idx + 1u; k < m; ++k) {
            pos[k] = pos[k + 1u];
            tok_id[k] = tok_id[k + 1u];
        }
        pos[m] = (uint8_t)len;
        for (size_t k = best_idx + 1u; k + 1u < m; ++k) rank[k] = rank[k + 1u];
        if (m <= 2u) break;
        if (best_idx > 0u) {
            size_t s = pos[best_idx - 1u];
            size_t sublen = pos[best_idx + 1u] - s;
            rank[best_idx - 1u] = (sublen == len || sublen > v->max_token_len)
                                      ? HALO_BPE_EMPTY_RANK
                                      : halo_vocab_lookup_short_u64(v, (w >> (s * 8u)) & halo_bpe_mask64[sublen],
                                                                    (uint32_t)sublen);
        }
        if (best_idx + 1u < m) {
            size_t s = pos[best_idx];
            size_t sublen = pos[best_idx + 2u] - s;
            rank[best_idx] = (sublen == len || sublen > v->max_token_len)
                                 ? HALO_BPE_EMPTY_RANK
                                 : halo_vocab_lookup_short_u64(v, (w >> (s * 8u)) & halo_bpe_mask64[sublen],
                                                               (uint32_t)sublen);
        }
        best_rank = HALO_BPE_EMPTY_RANK;
        for (size_t k = 0; k + 1u < m; ++k) {
            if (rank[k] < best_rank) {
                best_rank = rank[k];
                best_idx = k;
            }
        }
    }
    memcpy(out, tok_id, m * sizeof(uint32_t));
    return m;
}

__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_16(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out) {
#if defined(__SIZEOF_INT128__)
    uint64_t lo64 = halo_bpe_load_u64_safe(data, 8u);
    uint64_t hi64 = (len > 8u) ? halo_bpe_load_u64_safe(data + 8u, len - 8u) : 0ULL;
    const unsigned __int128 piece128 = (unsigned __int128)lo64 | ((unsigned __int128)hi64 << 64u);
#endif
    uint8_t pos[17];
    uint32_t rank[16];
    uint32_t tok_id[16];
    size_t m = len;
    uint32_t best_rank = HALO_BPE_EMPTY_RANK;
    size_t best_idx = 0;

    for (size_t i = 0; i < len; ++i) {
        pos[i] = (uint8_t)i;
        tok_id[i] = v->byte_to_id[data[i]];
    }
    pos[len] = (uint8_t)len;
    for (size_t i = 0; i + 1u < len; ++i) {
        uint32_t r = halo_vocab_lookup_pair2(v, data[i], data[i + 1u]);
        rank[i] = r;
        if (r < best_rank) {
            best_rank = r;
            best_idx = i;
        }
    }
    while (best_rank != HALO_BPE_EMPTY_RANK) {
        tok_id[best_idx] = best_rank;
        --m;
        for (size_t k = best_idx + 1u; k < m; ++k) {
            pos[k] = pos[k + 1u];
            tok_id[k] = tok_id[k + 1u];
        }
        pos[m] = (uint8_t)len;
        for (size_t k = best_idx + 1u; k + 1u < m; ++k) rank[k] = rank[k + 1u];
        if (m <= 2u) break;
        if (best_idx > 0u) {
            size_t s = pos[best_idx - 1u];
            size_t sublen = pos[best_idx + 1u] - s;
            if (sublen == len || sublen > v->max_token_len) {
                rank[best_idx - 1u] = HALO_BPE_EMPTY_RANK;
            } else if (sublen <= 8u) {
#if defined(__SIZEOF_INT128__)
                uint64_t w = (uint64_t)(piece128 >> (s * 8u)) & halo_bpe_mask64[sublen];
#else
                uint64_t w = halo_bpe_load_u64_safe(data + s, sublen);
#endif
                rank[best_idx - 1u] = halo_vocab_lookup_short_u64(v, w, (uint32_t)sublen);
            } else {
                rank[best_idx - 1u] = halo_vocab_lookup_long(v, data + s, sublen);
            }
        }
        if (best_idx + 1u < m) {
            size_t s = pos[best_idx];
            size_t sublen = pos[best_idx + 2u] - s;
            if (sublen == len || sublen > v->max_token_len) {
                rank[best_idx] = HALO_BPE_EMPTY_RANK;
            } else if (sublen <= 8u) {
#if defined(__SIZEOF_INT128__)
                uint64_t w = (uint64_t)(piece128 >> (s * 8u)) & halo_bpe_mask64[sublen];
#else
                uint64_t w = halo_bpe_load_u64_safe(data + s, sublen);
#endif
                rank[best_idx] = halo_vocab_lookup_short_u64(v, w, (uint32_t)sublen);
            } else {
                rank[best_idx] = halo_vocab_lookup_long(v, data + s, sublen);
            }
        }
        best_rank = HALO_BPE_EMPTY_RANK;
        for (size_t k = 0; k + 1u < m; ++k) {
            if (rank[k] < best_rank) {
                best_rank = rank[k];
                best_idx = k;
            }
        }
    }
    memcpy(out, tok_id, m * sizeof(uint32_t));
    return m;
}

__attribute__((visibility("hidden")))
size_t halo_vocab_encode_stack_64(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out) {
    uint8_t pos[65];
    uint32_t rank[64];
    uint32_t tok_id[64];
    size_t m = len;
    uint32_t best_rank = HALO_BPE_EMPTY_RANK;
    size_t best_idx = 0;

    for (size_t i = 0; i < len; ++i) {
        pos[i] = (uint8_t)i;
        tok_id[i] = v->byte_to_id[data[i]];
    }
    pos[len] = (uint8_t)len;
    for (size_t i = 0; i + 1u < len; ++i) {
        uint32_t r = halo_vocab_lookup_pair2(v, data[i], data[i + 1u]);
        rank[i] = r;
        if (r < best_rank) {
            best_rank = r;
            best_idx = i;
        }
    }
    while (best_rank != HALO_BPE_EMPTY_RANK) {
        tok_id[best_idx] = best_rank;
        --m;
        for (size_t k = best_idx + 1u; k < m; ++k) {
            pos[k] = pos[k + 1u];
            tok_id[k] = tok_id[k + 1u];
        }
        pos[m] = (uint8_t)len;
        for (size_t k = best_idx + 1u; k + 1u < m; ++k) rank[k] = rank[k + 1u];
        if (m <= 2u) break;
        if (best_idx > 0u) {
            size_t s = pos[best_idx - 1u];
            size_t sublen = pos[best_idx + 1u] - s;
            if (sublen == len || sublen > v->max_token_len) rank[best_idx - 1u] = HALO_BPE_EMPTY_RANK;
            else if (sublen <= 8u)
                rank[best_idx - 1u] = halo_vocab_lookup_short_u64(v, halo_bpe_load_u64_safe(data + s, sublen),
                                                                  (uint32_t)sublen);
            else rank[best_idx - 1u] = halo_vocab_lookup_long(v, data + s, sublen);
        }
        if (best_idx + 1u < m) {
            size_t s = pos[best_idx];
            size_t sublen = pos[best_idx + 2u] - s;
            if (sublen == len || sublen > v->max_token_len) rank[best_idx] = HALO_BPE_EMPTY_RANK;
            else if (sublen <= 8u)
                rank[best_idx] = halo_vocab_lookup_short_u64(v, halo_bpe_load_u64_safe(data + s, sublen),
                                                             (uint32_t)sublen);
            else rank[best_idx] = halo_vocab_lookup_long(v, data + s, sublen);
        }
        best_rank = HALO_BPE_EMPTY_RANK;
        for (size_t k = 0; k + 1u < m; ++k) {
            if (rank[k] < best_rank) {
                best_rank = rank[k];
                best_idx = k;
            }
        }
    }
    memcpy(out, tok_id, m * sizeof(uint32_t));
    return m;
}

__attribute__((visibility("hidden")))
size_t halo_vocab_encode_long_heap(
    const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out, HaloTekkenWorkspace* ws) {
    const uint32_t n = (uint32_t)len;
    if (!halo_bpe_ws_ensure_nodes(ws, n)) {
        for (uint32_t i = 0; i < n; ++i) out[i] = v->byte_to_id[data[i]];
        return n;
    }
    ws->heap_len = 0;
    int32_t* prev = ws->prev;
    int32_t* next = ws->next;
    uint32_t* st = ws->start;
    uint32_t* en = ws->end;
    uint32_t* tid = ws->tok_id;

    for (uint32_t i = 0; i < n; ++i) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1u < n) ? (int32_t)(i + 1u) : -1;
        st[i] = i;
        en[i] = i + 1u;
        tid[i] = v->byte_to_id[data[i]];
    }
    for (uint32_t i = 0; i + 1u < n; ++i) {
        uint32_t r = halo_vocab_lookup_pair2(v, data[i], data[i + 1u]);
        if (r != HALO_BPE_EMPTY_RANK) {
            HaloBpeHeapEntry e = {((uint64_t)r << 32u) | (uint64_t)i, i, i + 1u, i + 2u};
            halo_bpe_ws_heap_push(ws, e);
        }
    }
    while (ws->heap_len > 0u) {
        HaloBpeHeapEntry e = halo_bpe_ws_heap_pop(ws);
        uint32_t i = e.node;
        if (tid[i] == HALO_BPE_DEAD_TOKEN) continue;
        int32_t r_idx = next[i];
        if (r_idx < 0) continue;
        uint32_t r = (uint32_t)r_idx;
        if (en[i] != e.expected_mid || en[r] != e.expected_end) continue;

        uint32_t merged_rank = (uint32_t)(e.key >> 32u);
        en[i] = en[r];
        tid[i] = merged_rank;
        tid[r] = HALO_BPE_DEAD_TOKEN;

        int32_t rr = next[r];
        next[i] = rr;
        if (rr >= 0) prev[rr] = (int32_t)i;

        int32_t l = prev[i];
        if (l >= 0) {
            uint32_t ul = (uint32_t)l;
            size_t sublen = en[i] - st[ul];
            if (sublen <= v->max_token_len) {
                uint32_t nr = (sublen <= 8u)
                                  ? halo_vocab_lookup_short_u64(v, halo_bpe_load_u64_safe(data + st[ul], sublen),
                                                                (uint32_t)sublen)
                                  : halo_vocab_lookup_long(v, data + st[ul], sublen);
                if (nr != HALO_BPE_EMPTY_RANK) {
                    HaloBpeHeapEntry ne = {((uint64_t)nr << 32u) | (uint64_t)st[ul], ul, en[ul], en[i]};
                    halo_bpe_ws_heap_push(ws, ne);
                }
            }
        }
        if (rr >= 0) {
            uint32_t urr = (uint32_t)rr;
            size_t sublen = en[urr] - st[i];
            if (sublen <= v->max_token_len) {
                uint32_t nr = (sublen <= 8u)
                                  ? halo_vocab_lookup_short_u64(v, halo_bpe_load_u64_safe(data + st[i], sublen),
                                                                (uint32_t)sublen)
                                  : halo_vocab_lookup_long(v, data + st[i], sublen);
                if (nr != HALO_BPE_EMPTY_RANK) {
                    HaloBpeHeapEntry ne = {((uint64_t)nr << 32u) | (uint64_t)st[i], i, en[i], en[urr]};
                    halo_bpe_ws_heap_push(ws, ne);
                }
            }
        }
    }
    size_t out_n = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) out[out_n++] = tid[i];
    return out_n;
}
#else
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_8(const HaloTekkenVocab* v, uint64_t w, size_t len, uint32_t* out);
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_16(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out);
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_stack_64(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out);
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_long_heap(
    const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out, HaloTekkenWorkspace* ws);
#endif  // HALO_BPE_IMPL

static inline size_t halo_vocab_encode_piece_u64(const HaloTekkenVocab* v, uint64_t w, size_t len, uint32_t* out) {
    if (len == 0u) return 0u;
    if (len == 1u) {
        out[0] = v->byte_to_id[w & 0xFFu];
        return 1u;
    }
    if (len == 2u) {
        uint32_t r = v->pair2_id[w & 0xFFFFu];
        if (r != HALO_BPE_EMPTY_RANK) {
            out[0] = r;
            return 1u;
        }
        out[0] = v->byte_to_id[w & 0xFFu];
        out[1] = v->byte_to_id[(w >> 8u) & 0xFFu];
        return 2u;
    }
    if (len == 3u) {
        uint32_t full = halo_vocab_lookup_short_u64(v, w, 3u);
        if (full != HALO_BPE_EMPTY_RANK) {
            out[0] = full;
            return 1u;
        }
        uint32_t r0 = v->pair2_id[w & 0xFFFFu];
        uint32_t r1 = v->pair2_id[(w >> 8u) & 0xFFFFu];
        if (r0 == HALO_BPE_EMPTY_RANK && r1 == HALO_BPE_EMPTY_RANK) {
            out[0] = v->byte_to_id[w & 0xFFu];
            out[1] = v->byte_to_id[(w >> 8u) & 0xFFu];
            out[2] = v->byte_to_id[(w >> 16u) & 0xFFu];
            return 3u;
        }
        if (r0 <= r1) {
            out[0] = r0;
            out[1] = v->byte_to_id[(w >> 16u) & 0xFFu];
        } else {
            out[0] = v->byte_to_id[w & 0xFFu];
            out[1] = r1;
        }
        return 2u;
    }
    if (len <= v->max_token_len) {
        uint32_t full = halo_vocab_lookup_short_u64(v, w, (uint32_t)len);
        if (full != HALO_BPE_EMPTY_RANK) {
            out[0] = full;
            return 1u;
        }
    }
    return halo_vocab_encode_short_8(v, w, len, out);
}

static inline size_t halo_vocab_encode_piece(
    const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out, HaloTekkenWorkspace* ws) {
    if (len == 0u) return 0u;
    if (len <= 8u) return halo_vocab_encode_piece_u64(v, halo_bpe_load_u64_safe(data, len), len, out);
    if (len <= v->max_token_len) {
        uint32_t full = halo_vocab_lookup_long(v, data, len);
        if (full != HALO_BPE_EMPTY_RANK) {
            out[0] = full;
            return 1u;
        }
    }
    if (len <= 16u) return halo_vocab_encode_short_16(v, data, len, out);
    if (len <= 64u) return halo_vocab_encode_stack_64(v, data, len, out);
    return halo_vocab_encode_long_heap(v, data, len, out, ws);
}
#endif  // !HALO_BPE_BUILD_ONLY

#endif  // HALO_TEKKEN_BPE_H
