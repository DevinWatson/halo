// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 Arrow string column view + SIMD LeftmostLongest special-token scanner.

#ifndef HALO_TEKKEN_ARROW_SCANNER_H
#define HALO_TEKKEN_ARROW_SCANNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) || defined(__SSE2__)
#include "mini_avx2.h"
#endif

#define HALO_TOK_FLAG_SINGLE_WORD (1u << 0)
#define HALO_TOK_FLAG_LSTRIP (1u << 1)
#define HALO_TOK_FLAG_RSTRIP (1u << 2)
#define HALO_TOK_FLAG_SPECIAL (1u << 3)

typedef struct {
    const uint8_t* data;
    const uint8_t* data_end;
    const int32_t* offsets32;
    const int64_t* offsets64;
    const uint8_t* validity;
    int64_t length;
    int64_t array_offset;
    int32_t is_large;
} HaloArrowStringChunk;

static inline bool halo_arrow_chunk_get(
    const HaloArrowStringChunk* ch, int64_t local_idx, const uint8_t** out_ptr, size_t* out_len) {
    if (ch->validity) {
        uint64_t bit_idx = (uint64_t)(ch->array_offset + local_idx);
        if (((ch->validity[bit_idx >> 3u] >> (bit_idx & 7u)) & 1u) == 0u) {
            *out_ptr = NULL;
            *out_len = 0;
            return false;
        }
    }
    int64_t idx = ch->array_offset + local_idx;
    int64_t start = ch->is_large ? ch->offsets64[idx] : (int64_t)ch->offsets32[idx];
    int64_t end = ch->is_large ? ch->offsets64[idx + 1] : (int64_t)ch->offsets32[idx + 1];
    *out_len = (size_t)(end - start);
    *out_ptr = (*out_len > 0u && ch->data != NULL) ? (ch->data + start) : NULL;
    return true;
}

typedef struct {
    const HaloArrowStringChunk* chunks;
    size_t num_chunks;
    const int64_t* selected_indices;
    int64_t num_selected;
    int64_t total_phys_rows;
    int64_t* prefix_ends;
} HaloArrowStringColumn;

static inline int64_t halo_arrow_col_num_rows(const HaloArrowStringColumn* col) {
    return (col->selected_indices != NULL && col->num_selected >= 0) ? col->num_selected : col->total_phys_rows;
}

static inline bool halo_arrow_col_get_row(
    const HaloArrowStringColumn* col,
    int64_t logical_row,
    const uint8_t** out_ptr,
    size_t* out_len,
    const uint8_t** out_slab_end) {
    int64_t phys_row = col->selected_indices ? col->selected_indices[logical_row] : logical_row;
    if (phys_row < 0 || phys_row >= col->total_phys_rows) {
        *out_ptr = NULL;
        *out_len = 0;
        *out_slab_end = NULL;
        return false;
    }
    if (col->num_chunks == 1u) {
        *out_slab_end = col->chunks[0].data_end;
        return halo_arrow_chunk_get(&col->chunks[0], phys_row, out_ptr, out_len);
    }
    size_t lo = 0, hi = col->num_chunks;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1u;
        if (col->prefix_ends[mid] <= phys_row) lo = mid + 1u;
        else hi = mid;
    }
    int64_t base = (lo == 0u) ? 0 : col->prefix_ends[lo - 1u];
    *out_slab_end = col->chunks[lo].data_end;
    return halo_arrow_chunk_get(&col->chunks[lo], phys_row - base, out_ptr, out_len);
}

typedef struct {
    uint32_t id;
    uint32_t length;
    uint8_t flags;
} HaloSpecialTokenMeta;

typedef struct {
    uint32_t edge_start;
    uint32_t edge_count;
    int32_t match_idx;
} HaloTrieNode;

typedef struct {
    uint8_t byte;
    int32_t child;
} HaloTrieEdge;

typedef struct {
    int32_t root_next[256];
    uint8_t is_trigger[256];
    uint8_t triggers[256];
    size_t num_triggers;
    HaloSpecialTokenMeta* tokens;
    size_t num_tokens;
    HaloTrieNode* nodes;
    size_t num_nodes;
    HaloTrieEdge* edges;
    size_t num_edges;
} HaloSpecialTokenScanner;

static inline void halo_scanner_init(HaloSpecialTokenScanner* sc) {
    memset(sc, 0, sizeof(*sc));
    for (int i = 0; i < 256; ++i) sc->root_next[i] = -1;
}

static inline void halo_scanner_free(HaloSpecialTokenScanner* sc) {
    free(sc->tokens);
    free(sc->nodes);
    free(sc->edges);
    halo_scanner_init(sc);
}

#ifdef HALO_SCANNER_BUILD
typedef struct {
    uint8_t byte;
    int32_t child;
} HaloBuildChild;

typedef struct {
    HaloBuildChild* ch;
    size_t len;
    size_t cap;
    int32_t match_idx;
} HaloBuildNode;

static int halo_cmp_build_child(const void* a, const void* b) {
    uint8_t ba = ((const HaloBuildChild*)a)->byte;
    uint8_t bb = ((const HaloBuildChild*)b)->byte;
    return (ba > bb) - (ba < bb);
}

static bool halo_scanner_build(
    HaloSpecialTokenScanner* sc,
    const uint8_t* tok_bytes,
    const int32_t* tok_offsets,
    const uint32_t* tok_ids,
    const uint8_t* tok_flags,
    int32_t num_tokens) {
    halo_scanner_free(sc);
    if (num_tokens <= 0 || !tok_offsets || !tok_ids) return true;

    size_t bcap = 64u, blen = 1u;
    HaloBuildNode* bn = (HaloBuildNode*)calloc(bcap, sizeof(HaloBuildNode));
    if (!bn) return false;
    bn[0].match_idx = -1;

    sc->tokens = (HaloSpecialTokenMeta*)malloc((size_t)num_tokens * sizeof(HaloSpecialTokenMeta));
    if (!sc->tokens) {
        free(bn);
        return false;
    }

    bool ok = true;
    for (int32_t i = 0; i < num_tokens && ok; ++i) {
        int32_t start = tok_offsets[i];
        int32_t end = tok_offsets[i + 1];
        if (end <= start || !tok_bytes) continue;
        size_t len = (size_t)(end - start);
        const uint8_t* ptr = tok_bytes + start;

        uint8_t first = ptr[0];
        if (!sc->is_trigger[first]) {
            sc->is_trigger[first] = 1;
            sc->triggers[sc->num_triggers++] = first;
        }
        int32_t cur = 0;
        for (size_t k = 0; k < len; ++k) {
            uint8_t b = ptr[k];
            int32_t next = -1;
            for (size_t c = 0; c < bn[cur].len; ++c) {
                if (bn[cur].ch[c].byte == b) {
                    next = bn[cur].ch[c].child;
                    break;
                }
            }
            if (next < 0) {
                if (blen == bcap) {
                    size_t ncap = bcap << 1u;
                    HaloBuildNode* nb = (HaloBuildNode*)realloc(bn, ncap * sizeof(HaloBuildNode));
                    if (!nb) {
                        ok = false;
                        break;
                    }
                    memset(nb + bcap, 0, (ncap - bcap) * sizeof(HaloBuildNode));
                    bn = nb;
                    bcap = ncap;
                }
                next = (int32_t)blen++;
                bn[next].match_idx = -1;
                if (bn[cur].len == bn[cur].cap) {
                    size_t ncc = bn[cur].cap ? (bn[cur].cap << 1u) : 4u;
                    HaloBuildChild* nch = (HaloBuildChild*)realloc(bn[cur].ch, ncc * sizeof(HaloBuildChild));
                    if (!nch) {
                        ok = false;
                        break;
                    }
                    bn[cur].ch = nch;
                    bn[cur].cap = ncc;
                }
                bn[cur].ch[bn[cur].len].byte = b;
                bn[cur].ch[bn[cur].len].child = next;
                bn[cur].len++;
            }
            cur = next;
        }
        if (ok && bn[cur].match_idx < 0) {
            int32_t tidx = (int32_t)sc->num_tokens++;
            sc->tokens[tidx].id = tok_ids[i];
            sc->tokens[tidx].length = (uint32_t)len;
            sc->tokens[tidx].flags = tok_flags ? tok_flags[i] : (uint8_t)HALO_TOK_FLAG_SPECIAL;
            bn[cur].match_idx = tidx;
        }
    }

    if (ok) {
        size_t total_edges = 0;
        for (size_t i = 1u; i < blen; ++i) total_edges += bn[i].len;
        sc->nodes = (HaloTrieNode*)malloc(blen * sizeof(HaloTrieNode));
        sc->edges = total_edges ? (HaloTrieEdge*)malloc(total_edges * sizeof(HaloTrieEdge)) : NULL;
        if (!sc->nodes || (total_edges && !sc->edges)) {
            ok = false;
        } else {
            sc->num_nodes = blen;
            for (size_t c = 0; c < bn[0].len; ++c) sc->root_next[bn[0].ch[c].byte] = bn[0].ch[c].child;
            sc->nodes[0].edge_start = 0;
            sc->nodes[0].edge_count = 0;
            sc->nodes[0].match_idx = bn[0].match_idx;
            size_t epos = 0;
            for (size_t i = 1u; i < blen; ++i) {
                if (bn[i].len > 1u) qsort(bn[i].ch, bn[i].len, sizeof(HaloBuildChild), halo_cmp_build_child);
                sc->nodes[i].edge_start = (uint32_t)epos;
                sc->nodes[i].edge_count = (uint32_t)bn[i].len;
                sc->nodes[i].match_idx = bn[i].match_idx;
                for (size_t c = 0; c < bn[i].len; ++c) {
                    sc->edges[epos].byte = bn[i].ch[c].byte;
                    sc->edges[epos].child = bn[i].ch[c].child;
                    ++epos;
                }
            }
            sc->num_edges = epos;
        }
    }

    for (size_t i = 0; i < blen; ++i) free(bn[i].ch);
    free(bn);
    if (!ok) halo_scanner_free(sc);
    return ok;
}
#endif  // HALO_SCANNER_BUILD

static inline bool halo_sc_is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static inline bool halo_sc_is_word(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

static inline bool halo_sc_check_single_word(
    const uint8_t* data, size_t len, size_t start, size_t end, uint8_t flags) {
    if ((flags & HALO_TOK_FLAG_SINGLE_WORD) == 0u) return true;
    if (start > 0u && halo_sc_is_word(data[start - 1u])) return false;
    if (end < len && halo_sc_is_word(data[end])) return false;
    return true;
}

static inline int32_t halo_sc_find_child(const HaloSpecialTokenScanner* sc, int32_t node_idx, uint8_t b) {
    const HaloTrieNode* n = &sc->nodes[node_idx];
    uint32_t count = n->edge_count;
    if (count == 0u) return -1;
    const HaloTrieEdge* e = sc->edges + n->edge_start;
    if (count <= 8u) {
        for (uint32_t i = 0; i < count; ++i) {
            if (e[i].byte == b) return e[i].child;
        }
        return -1;
    }
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (e[mid].byte == b) return e[mid].child;
        if (e[mid].byte < b) lo = mid + 1u;
        else hi = mid;
    }
    return -1;
}

static inline size_t halo_sc_find_next_trigger(
    const HaloSpecialTokenScanner* sc, const uint8_t* data, size_t pos, size_t len) {
    size_t nt = sc->num_triggers;
    if (nt == 0u) return len;
#if defined(__AVX2__)
    if (nt == 1u) {
        halo_m256i v0 = halo_mm256_set1_epi8((char)sc->triggers[0]);
        while (pos + 32u <= len) {
            halo_m256i ch = halo_mm256_loadu_si256(data + pos);
            uint32_t mask = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(ch, v0));
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 32u;
        }
    } else if (nt == 2u) {
        halo_m256i v0 = halo_mm256_set1_epi8((char)sc->triggers[0]);
        halo_m256i v1 = halo_mm256_set1_epi8((char)sc->triggers[1]);
        while (pos + 32u <= len) {
            halo_m256i ch = halo_mm256_loadu_si256(data + pos);
            halo_m256i cmp = halo_mm256_or_si256(halo_mm256_cmpeq_epi8(ch, v0), halo_mm256_cmpeq_epi8(ch, v1));
            uint32_t mask = (uint32_t)halo_mm256_movemask_epi8(cmp);
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 32u;
        }
    } else if (nt <= 4u) {
        halo_m256i v0 = halo_mm256_set1_epi8((char)sc->triggers[0]);
        halo_m256i v1 = halo_mm256_set1_epi8((char)sc->triggers[1]);
        halo_m256i v2 = halo_mm256_set1_epi8((char)sc->triggers[2]);
        halo_m256i v3 = halo_mm256_set1_epi8((char)sc->triggers[nt == 4u ? 3u : 2u]);
        while (pos + 32u <= len) {
            halo_m256i ch = halo_mm256_loadu_si256(data + pos);
            halo_m256i c01 = halo_mm256_or_si256(halo_mm256_cmpeq_epi8(ch, v0), halo_mm256_cmpeq_epi8(ch, v1));
            halo_m256i c23 = halo_mm256_or_si256(halo_mm256_cmpeq_epi8(ch, v2), halo_mm256_cmpeq_epi8(ch, v3));
            uint32_t mask = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_or_si256(c01, c23));
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 32u;
        }
    }
#elif defined(__SSE2__)
    if (nt == 1u) {
        halo_m128i v0 = halo_mm_set1_epi8((char)sc->triggers[0]);
        while (pos + 16u <= len) {
            halo_m128i ch = halo_mm_loadu_si128(data + pos);
            uint32_t mask = (uint32_t)halo_mm_movemask_epi8(halo_mm_cmpeq_epi8(ch, v0));
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 16u;
        }
    } else if (nt == 2u) {
        halo_m128i v0 = halo_mm_set1_epi8((char)sc->triggers[0]);
        halo_m128i v1 = halo_mm_set1_epi8((char)sc->triggers[1]);
        while (pos + 16u <= len) {
            halo_m128i ch = halo_mm_loadu_si128(data + pos);
            halo_m128i cmp = halo_mm_or_si128(halo_mm_cmpeq_epi8(ch, v0), halo_mm_cmpeq_epi8(ch, v1));
            uint32_t mask = (uint32_t)halo_mm_movemask_epi8(cmp);
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 16u;
        }
    } else if (nt <= 4u) {
        halo_m128i v0 = halo_mm_set1_epi8((char)sc->triggers[0]);
        halo_m128i v1 = halo_mm_set1_epi8((char)sc->triggers[1]);
        halo_m128i v2 = halo_mm_set1_epi8((char)sc->triggers[2]);
        halo_m128i v3 = halo_mm_set1_epi8((char)sc->triggers[nt == 4u ? 3u : 2u]);
        while (pos + 16u <= len) {
            halo_m128i ch = halo_mm_loadu_si128(data + pos);
            halo_m128i c01 = halo_mm_or_si128(halo_mm_cmpeq_epi8(ch, v0), halo_mm_cmpeq_epi8(ch, v1));
            halo_m128i c23 = halo_mm_or_si128(halo_mm_cmpeq_epi8(ch, v2), halo_mm_cmpeq_epi8(ch, v3));
            uint32_t mask = (uint32_t)halo_mm_movemask_epi8(halo_mm_or_si128(c01, c23));
            if (mask != 0u) return pos + (size_t)__builtin_ctz(mask);
            pos += 16u;
        }
    }
#endif
    const uint8_t* trig = sc->is_trigger;
    while (pos + 4u <= len) {
        if (trig[data[pos]]) return pos;
        if (trig[data[pos + 1u]]) return pos + 1u;
        if (trig[data[pos + 2u]]) return pos + 2u;
        if (trig[data[pos + 3u]]) return pos + 3u;
        pos += 4u;
    }
    while (pos < len) {
        if (trig[data[pos]]) return pos;
        ++pos;
    }
    return len;
}

typedef void (*HaloPlainCb)(const uint8_t* ptr, size_t len, void* ctx);
typedef void (*HaloSpecialCb)(uint32_t token_id, void* ctx);

static inline void halo_scanner_scan(
    const HaloSpecialTokenScanner* sc,
    const uint8_t* data,
    size_t len,
    HaloPlainCb on_plain,
    HaloSpecialCb on_special,
    void* ctx) {
    if (len == 0u) return;
    if (sc->num_triggers == 0u) {
        on_plain(data, len, ctx);
        return;
    }
    size_t pos = halo_sc_find_next_trigger(sc, data, 0u, len);
    if (pos == len) {
        on_plain(data, len, ctx);
        return;
    }
    size_t last_end = 0;
    while (pos < len) {
        int32_t node = sc->root_next[data[pos]];
        int32_t best_match = -1;
        size_t best_end = pos;
        if (node >= 0) {
            size_t cur = pos + 1u;
            if (sc->nodes[node].match_idx >= 0) {
                int32_t midx = sc->nodes[node].match_idx;
                if (halo_sc_check_single_word(data, len, pos, cur, sc->tokens[midx].flags)) {
                    best_match = midx;
                    best_end = cur;
                }
            }
            while (cur < len) {
                int32_t next = halo_sc_find_child(sc, node, data[cur]);
                if (next < 0) break;
                node = next;
                ++cur;
                if (sc->nodes[node].match_idx >= 0) {
                    int32_t midx = sc->nodes[node].match_idx;
                    if (halo_sc_check_single_word(data, len, pos, cur, sc->tokens[midx].flags)) {
                        best_match = midx;
                        best_end = cur;
                    }
                }
            }
        }
        if (best_match >= 0) {
            const HaloSpecialTokenMeta* tok = &sc->tokens[best_match];
            size_t m_start = pos;
            size_t m_end = best_end;
            if (tok->flags & HALO_TOK_FLAG_LSTRIP) {
                while (m_start > last_end && halo_sc_is_ws(data[m_start - 1u])) --m_start;
            }
            if (tok->flags & HALO_TOK_FLAG_RSTRIP) {
                while (m_end < len && halo_sc_is_ws(data[m_end])) ++m_end;
            }
            if (m_start > last_end) on_plain(data + last_end, m_start - last_end, ctx);
            on_special(tok->id, ctx);
            last_end = m_end;
            pos = halo_sc_find_next_trigger(sc, data, m_end, len);
        } else {
            pos = halo_sc_find_next_trigger(sc, data, pos + 1u, len);
        }
    }
    if (last_end < len) on_plain(data + last_end, len - last_end, ctx);
}

#endif  // HALO_TEKKEN_ARROW_SCANNER_H
