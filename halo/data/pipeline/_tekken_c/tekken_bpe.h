// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 Tekken BPE encoder (SWAR uint64_t flat hash table +
// register/stack short-piece merge + O(n log n) linked-list/min-heap long-piece merge).

#ifndef HALO_TEKKEN_BPE_H
#define HALO_TEKKEN_BPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tekken_vocab_json.h"

#define HALO_BPE_EMPTY_RANK HALO_TEKKEN_EMPTY_RANK
#define HALO_BPE_DEAD_TOKEN HALO_TEKKEN_DEAD_TOKEN

static const uint64_t halo_bpe_mask64[9] = {
    0x0000000000000000ULL, 0x00000000000000FFULL, 0x000000000000FFFFULL,
    0x0000000000FFFFFFULL, 0x00000000FFFFFFFFULL, 0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL, 0x00FFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL,
};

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

typedef TekkenVocabTable HaloTekkenVocab;

#ifndef HALO_BPE_BUILD_ONLY
static inline uint32_t halo_vocab_lookup_pair2(const HaloTekkenVocab* v, uint8_t b0, uint8_t b1) {
    return tekken_vocab_lookup_pair2(v, b0, b1);
}

static inline uint32_t halo_vocab_lookup_short_u64(const HaloTekkenVocab* v, uint64_t w, uint32_t len) {
    return tekken_vocab_lookup_short_u64(v, w, len);
}

static inline uint32_t halo_vocab_lookup_long(const HaloTekkenVocab* v, const uint8_t* data, size_t len) {
    return tekken_vocab_lookup_long(v, data, len);
}

#if defined(HALO_BPE_IMPL) || defined(HALO_BPE_IMPL_SHORT)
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
        tok_id[i] = tekken_vocab_byte_id(v, (uint8_t)((w >> (i * 8u)) & 0xFFu));
    }
    pos[len] = (uint8_t)len;
    for (size_t i = 0; i + 1u < len; ++i) {
        uint8_t b0 = (uint8_t)((w >> (i * 8u)) & 0xFFu);
        uint8_t b1 = (uint8_t)((w >> ((i + 1u) * 8u)) & 0xFFu);
        uint32_t r = tekken_vocab_lookup_pair2(v, b0, b1);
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
        if (best_idx > 0u && best_idx + 1u < m) {
            size_t sl = pos[best_idx - 1u];
            size_t subl = pos[best_idx + 1u] - sl;
            size_t sr = pos[best_idx];
            size_t subr = pos[best_idx + 2u] - sr;
            if (subr != len && subr <= v->max_token_len) {
                tekken_vocab_prefetch_short_u64(v, (w >> (sr * 8u)) & halo_bpe_mask64[subr], (uint32_t)subr);
            }
            rank[best_idx - 1u] = (subl == len || subl > v->max_token_len)
                                      ? HALO_BPE_EMPTY_RANK
                                      : halo_vocab_lookup_short_u64(v, (w >> (sl * 8u)) & halo_bpe_mask64[subl],
                                                                    (uint32_t)subl);
            rank[best_idx] = (subr == len || subr > v->max_token_len)
                                 ? HALO_BPE_EMPTY_RANK
                                 : halo_vocab_lookup_short_u64(v, (w >> (sr * 8u)) & halo_bpe_mask64[subr],
                                                               (uint32_t)subr);
        } else if (best_idx > 0u) {
            size_t s = pos[best_idx - 1u];
            size_t sublen = pos[best_idx + 1u] - s;
            rank[best_idx - 1u] = (sublen == len || sublen > v->max_token_len)
                                      ? HALO_BPE_EMPTY_RANK
                                      : halo_vocab_lookup_short_u64(v, (w >> (s * 8u)) & halo_bpe_mask64[sublen],
                                                                    (uint32_t)sublen);
        } else if (best_idx + 1u < m) {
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
    uint64_t lo64 = tekken_load_u64_safe(data, 8u);
    uint64_t hi64 = (len > 8u) ? tekken_load_u64_safe(data + 8u, len - 8u) : 0ULL;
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
        tok_id[i] = tekken_vocab_byte_id(v, data[i]);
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
                uint64_t w = tekken_load_u64_safe(data + s, sublen);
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
                uint64_t w = tekken_load_u64_safe(data + s, sublen);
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

#endif
#if defined(HALO_BPE_IMPL) || defined(HALO_BPE_IMPL_LONG)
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
        tok_id[i] = tekken_vocab_byte_id(v, data[i]);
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
                rank[best_idx - 1u] = halo_vocab_lookup_short_u64(v, tekken_load_u64_safe(data + s, sublen),
                                                                  (uint32_t)sublen);
            else rank[best_idx - 1u] = halo_vocab_lookup_long(v, data + s, sublen);
        }
        if (best_idx + 1u < m) {
            size_t s = pos[best_idx];
            size_t sublen = pos[best_idx + 2u] - s;
            if (sublen == len || sublen > v->max_token_len) rank[best_idx] = HALO_BPE_EMPTY_RANK;
            else if (sublen <= 8u)
                rank[best_idx] = halo_vocab_lookup_short_u64(v, tekken_load_u64_safe(data + s, sublen),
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
        for (uint32_t i = 0; i < n; ++i) out[i] = tekken_vocab_byte_id(v, data[i]);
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
        tid[i] = tekken_vocab_byte_id(v, data[i]);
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
                                  ? halo_vocab_lookup_short_u64(v, tekken_load_u64_safe(data + st[ul], sublen),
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
                                  ? halo_vocab_lookup_short_u64(v, tekken_load_u64_safe(data + st[i], sublen),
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
#endif
#if !defined(HALO_BPE_IMPL) && !defined(HALO_BPE_IMPL_SHORT)
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_8(const HaloTekkenVocab* v, uint64_t w, size_t len, uint32_t* out);
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_short_16(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out);
#endif
#if !defined(HALO_BPE_IMPL) && !defined(HALO_BPE_IMPL_LONG)
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_stack_64(const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out);
__attribute__((visibility("hidden")))
size_t halo_vocab_encode_long_heap(
    const HaloTekkenVocab* v, const uint8_t* data, size_t len, uint32_t* out, HaloTekkenWorkspace* ws);
#endif

static inline size_t halo_vocab_encode_piece_u64(const HaloTekkenVocab* v, uint64_t w, size_t len, uint32_t* out) {
    if (len == 0u) return 0u;
    if (len == 1u) {
        out[0] = tekken_vocab_byte_id(v, (uint8_t)(w & 0xFFu));
        return 1u;
    }
    if (len == 2u) {
        uint8_t b0 = (uint8_t)(w & 0xFFu);
        uint8_t b1 = (uint8_t)((w >> 8u) & 0xFFu);
        uint32_t r = tekken_vocab_lookup_pair2(v, b0, b1);
        if (r != HALO_BPE_EMPTY_RANK) {
            out[0] = r;
            return 1u;
        }
        out[0] = tekken_vocab_byte_id(v, b0);
        out[1] = tekken_vocab_byte_id(v, b1);
        return 2u;
    }
    if (len == 3u) {
        uint32_t full = halo_vocab_lookup_short_u64(v, w, 3u);
        if (full != HALO_BPE_EMPTY_RANK) {
            out[0] = full;
            return 1u;
        }
        uint8_t b0 = (uint8_t)(w & 0xFFu);
        uint8_t b1 = (uint8_t)((w >> 8u) & 0xFFu);
        uint8_t b2 = (uint8_t)((w >> 16u) & 0xFFu);
        uint32_t r0 = tekken_vocab_lookup_pair2(v, b0, b1);
        uint32_t r1 = tekken_vocab_lookup_pair2(v, b1, b2);
        if (r0 == HALO_BPE_EMPTY_RANK && r1 == HALO_BPE_EMPTY_RANK) {
            out[0] = tekken_vocab_byte_id(v, b0);
            out[1] = tekken_vocab_byte_id(v, b1);
            out[2] = tekken_vocab_byte_id(v, b2);
            return 3u;
        }
        if (r0 <= r1) {
            out[0] = r0;
            out[1] = tekken_vocab_byte_id(v, b2);
        } else {
            out[0] = tekken_vocab_byte_id(v, b0);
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
    if (len <= 8u) return halo_vocab_encode_piece_u64(v, tekken_load_u64_safe(data, len), len, out);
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
