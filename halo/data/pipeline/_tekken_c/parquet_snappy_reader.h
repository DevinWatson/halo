// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 parallel Snappy Parquet string-column reader -> Arrow C Stream Interface.

#ifndef HALO_TEKKEN_PARQUET_SNAPPY_READER_H
#define HALO_TEKKEN_PARQUET_SNAPPY_READER_H

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tekken_c_api.h"

static bool halo_snappy_decompress(
    const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, size_t* out_len) {
    size_t pos = 0;
    uint32_t ulen = 0, shift = 0;
    while (pos < src_len && shift < 35u) {
        uint8_t b = src[pos++];
        ulen |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) break;
        shift += 7u;
    }
    if (ulen > dst_cap) return false;
    size_t op = 0;
    while (pos < src_len) {
        uint8_t tag = src[pos++];
        uint8_t kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = (uint32_t)(tag >> 2u);
            if (len < 60u) {
                len += 1u;
            } else {
                uint32_t extra = len - 59u;
                if (pos + extra > src_len) return false;
                len = 0;
                for (uint32_t i = 0; i < extra; ++i) len |= (uint32_t)src[pos++] << (i * 8u);
                len += 1u;
            }
            if (pos + len > src_len || op + len > ulen) return false;
            memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            uint32_t len = 0, off = 0;
            if (kind == 1u) {
                if (pos >= src_len) return false;
                len = (uint32_t)((tag >> 2u) & 0x07u) + 4u;
                off = ((uint32_t)(tag & 0xE0u) << 3u) | (uint32_t)src[pos++];
            } else if (kind == 2u) {
                if (pos + 2u > src_len) return false;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u);
                pos += 2u;
            } else {
                if (pos + 4u > src_len) return false;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u) |
                      ((uint32_t)src[pos + 2u] << 16u) | ((uint32_t)src[pos + 3u] << 24u);
                pos += 4u;
            }
            if (off == 0u || off > op || op + len > ulen) return false;
            if (off >= len) {
                memcpy(dst + op, dst + op - off, len);
                op += len;
            } else {
                for (uint32_t i = 0; i < len; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            }
        }
    }
    if (op != ulen) return false;
    *out_len = op;
    return true;
}

static inline bool halo_pq_read_uvarint(const uint8_t* p, size_t end, size_t* pos, uint64_t* out) {
    uint64_t res = 0;
    uint32_t shift = 0;
    while (*pos < end && shift < 64u) {
        uint8_t b = p[(*pos)++];
        res |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *out = res;
            return true;
        }
        shift += 7u;
    }
    return false;
}

static inline bool halo_pq_read_zigzag(const uint8_t* p, size_t end, size_t* pos, int64_t* out) {
    uint64_t u = 0;
    if (!halo_pq_read_uvarint(p, end, pos, &u)) return false;
    *out = (int64_t)((u >> 1u) ^ (~(u & 1u) + 1u));
    return true;
}

static bool halo_pq_skip_thrift(const uint8_t* p, size_t end, size_t* pos, uint8_t ftype) {
    switch (ftype) {
        case 1:
        case 2:
            return true;
        case 3:
            if (*pos + 1u > end) return false;
            *pos += 1u;
            return true;
        case 4:
        case 5:
        case 6: {
            uint64_t tmp = 0;
            return halo_pq_read_uvarint(p, end, pos, &tmp);
        }
        case 7:
            if (*pos + 8u > end) return false;
            *pos += 8u;
            return true;
        case 8: {
            uint64_t ln = 0;
            if (!halo_pq_read_uvarint(p, end, pos, &ln) || *pos + ln > end) return false;
            *pos += (size_t)ln;
            return true;
        }
        case 9:
        case 10: {
            if (*pos >= end) return false;
            uint8_t b = p[(*pos)++];
            uint64_t sz = (uint64_t)(b >> 4u);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !halo_pq_read_uvarint(p, end, pos, &sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) {
                if (!halo_pq_skip_thrift(p, end, pos, et)) return false;
            }
            return true;
        }
        case 11: {
            uint64_t sz = 0;
            if (!halo_pq_read_uvarint(p, end, pos, &sz)) return false;
            if (sz == 0u) return true;
            if (*pos >= end) return false;
            uint8_t kv = p[(*pos)++];
            for (uint64_t i = 0; i < sz; ++i) {
                if (!halo_pq_skip_thrift(p, end, pos, kv >> 4u) || !halo_pq_skip_thrift(p, end, pos, kv & 0x0Fu))
                    return false;
            }
            return true;
        }
        case 12:
            while (*pos < end) {
                uint8_t b = p[(*pos)++];
                if (b == 0u) return true;
                if ((b >> 4u) == 0u) {
                    int64_t tmp = 0;
                    if (!halo_pq_read_zigzag(p, end, pos, &tmp)) return false;
                }
                if (!halo_pq_skip_thrift(p, end, pos, b & 0x0Fu)) return false;
            }
            return false;
        default:
            return false;
    }
}

typedef struct {
    int32_t type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_enc;
    size_t data_off;
} HaloPqPageMeta;

static bool halo_pq_parse_page_header(const uint8_t* p, size_t end, size_t* pos, HaloPqPageMeta* out) {
    out->type = -1;
    out->uncomp_size = 0;
    out->comp_size = 0;
    out->num_values = 0;
    out->encoding = -1;
    out->def_enc = 3;
    out->data_off = 0;

    int64_t fid = 0;
    while (*pos < end) {
        uint8_t b = p[(*pos)++];
        if (b == 0u) return true;
        uint8_t delta = b >> 4u;
        uint8_t ft = b & 0x0Fu;
        if (delta != 0u) fid += delta;
        else if (!halo_pq_read_zigzag(p, end, pos, &fid)) return false;
        int64_t v = 0;
        if (fid == 1 && ft == 5) {
            if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
            out->type = (int32_t)v;
        } else if (fid == 2 && ft == 5) {
            if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
            out->uncomp_size = (int32_t)v;
        } else if (fid == 3 && ft == 5) {
            if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
            out->comp_size = (int32_t)v;
        } else if (fid == 5 && ft == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = p[(*pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u, sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!halo_pq_read_zigzag(p, end, pos, &sfid)) return false;
                if (sfid == 1 && sft == 5) {
                    if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
                    out->encoding = (int32_t)v;
                } else if (sfid == 3 && sft == 5) {
                    if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
                    out->def_enc = (int32_t)v;
                } else if (!halo_pq_skip_thrift(p, end, pos, sft)) {
                    return false;
                }
            }
        } else if (fid == 7 && ft == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = p[(*pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u, sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!halo_pq_read_zigzag(p, end, pos, &sfid)) return false;
                if (sfid == 1 && sft == 5) {
                    if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!halo_pq_read_zigzag(p, end, pos, &v)) return false;
                    out->encoding = (int32_t)v;
                } else if (!halo_pq_skip_thrift(p, end, pos, sft)) {
                    return false;
                }
            }
        } else if (!halo_pq_skip_thrift(p, end, pos, ft)) {
            return false;
        }
    }
    return false;
}

static bool halo_pq_decode_rle_hybrid(
    const uint8_t* src, size_t src_len, uint8_t bit_width, size_t nvals, uint32_t** out_buf, size_t* out_cap) {
    if (nvals > *out_cap) {
        size_t ncap = nvals < 256u ? 256u : nvals;
        uint32_t* p = (uint32_t*)realloc(*out_buf, ncap * sizeof(uint32_t));
        if (!p) return false;
        *out_buf = p;
        *out_cap = ncap;
    }
    uint32_t* out = *out_buf;
    if (bit_width == 0u) {
        memset(out, 0, nvals * sizeof(uint32_t));
        return true;
    }
    if (bit_width > 32u) return false;
    uint64_t mask = (bit_width == 32u) ? 0xFFFFFFFFULL : (((uint64_t)1u << bit_width) - 1ULL);
    size_t rle_bytes = ((size_t)bit_width + 7u) / 8u;
    size_t pos = 0, out_len = 0;
    while (out_len < nvals) {
        uint64_t hdr = 0;
        if (!halo_pq_read_uvarint(src, src_len, &pos, &hdr)) return false;
        if ((hdr & 1u) == 0u) {
            size_t count = (size_t)(hdr >> 1u);
            if (pos + rle_bytes > src_len) return false;
            uint32_t val = 0;
            for (size_t i = 0; i < rle_bytes; ++i) val |= (uint32_t)src[pos++] << (i * 8u);
            size_t rem = nvals - out_len;
            size_t take = count < rem ? count : rem;
            for (size_t i = 0; i < take; ++i) out[out_len++] = val;
        } else {
            size_t groups = (size_t)(hdr >> 1u);
            size_t total_vals = groups * 8u;
            size_t bytes_needed = groups * (size_t)bit_width;
            if (pos + bytes_needed > src_len) return false;
            size_t bit_pos = 0;
            size_t rem = nvals - out_len;
            size_t take = total_vals < rem ? total_vals : rem;
            for (size_t i = 0; i < take; ++i) {
                size_t byte_idx = pos + (bit_pos >> 3u);
                size_t bit_off = bit_pos & 7u;
                uint64_t acc = 0;
                size_t avail = src_len - byte_idx;
                if (avail > 8u) avail = 8u;
                for (size_t k = 0; k < avail; ++k) acc |= (uint64_t)src[byte_idx + k] << (k * 8u);
                out[out_len++] = (uint32_t)((acc >> bit_off) & mask);
                bit_pos += bit_width;
            }
            pos += bytes_needed;
        }
    }
    return out_len == nvals;
}

typedef struct {
    uint8_t* data;
    size_t data_len;
    size_t data_cap;
    int32_t* offsets;
    uint8_t* validity;
    int64_t null_count;
    int64_t length;
} HaloPqStringChunk;

static inline void halo_pq_chunk_free(HaloPqStringChunk* c) {
    free(c->data);
    free(c->offsets);
    free(c->validity);
    memset(c, 0, sizeof(*c));
}

static inline bool halo_pq_chunk_append(HaloPqStringChunk* c, const uint8_t* src, size_t n) {
    if (n == 0u) return true;
    if (c->data_len + n > c->data_cap) {
        size_t ncap = c->data_cap ? c->data_cap : 4096u;
        while (ncap < c->data_len + n) ncap <<= 1u;
        uint8_t* p = (uint8_t*)realloc(c->data, ncap);
        if (!p) return false;
        c->data = p;
        c->data_cap = ncap;
    }
    memcpy(c->data + c->data_len, src, n);
    c->data_len += n;
    return true;
}

typedef struct {
    char* col_name;
    HaloPqStringChunk* chunks;
    size_t num_chunks;
    size_t next_idx;
} HaloPqStringStreamState;

typedef struct {
    char* name_copy;
    struct ArrowSchema child;
    struct ArrowSchema* child_ptr;
} HaloPqStringSchemaHolder;

static void halo_pq_release_str_child_schema(struct ArrowSchema* c) {
    if (c) c->release = NULL;
}

static void halo_pq_release_str_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    HaloPqStringSchemaHolder* h = (HaloPqStringSchemaHolder*)s->private_data;
    if (h) {
        free(h->name_copy);
        free(h);
    }
    s->private_data = NULL;
    s->children = NULL;
    s->n_children = 0;
    s->release = NULL;
}

typedef struct {
    HaloPqStringChunk chunk;
    const void* child_bufs[3];
    const void* struct_bufs[1];
    struct ArrowArray child;
    struct ArrowArray* child_ptrs[1];
} HaloPqStringArrayOwner;

static void halo_pq_release_str_child_arr(struct ArrowArray* a) {
    if (a) a->release = NULL;
}

static void halo_pq_release_str_struct_arr(struct ArrowArray* a) {
    if (!a || !a->release) return;
    HaloPqStringArrayOwner* o = (HaloPqStringArrayOwner*)a->private_data;
    if (o) {
        halo_pq_chunk_free(&o->chunk);
        free(o);
    }
    a->private_data = NULL;
    a->release = NULL;
}

static int halo_pq_str_stream_get_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    HaloPqStringStreamState* st = (HaloPqStringStreamState*)stream->private_data;
    memset(out, 0, sizeof(*out));
    HaloPqStringSchemaHolder* h = (HaloPqStringSchemaHolder*)calloc(1, sizeof(HaloPqStringSchemaHolder));
    if (!h) return ENOMEM;
    size_t nlen = strlen(st->col_name);
    h->name_copy = (char*)malloc(nlen + 1u);
    if (!h->name_copy) {
        free(h);
        return ENOMEM;
    }
    memcpy(h->name_copy, st->col_name, nlen + 1u);
    h->child.format = "u";
    h->child.name = h->name_copy;
    h->child.flags = ARROW_FLAG_NULLABLE;
    h->child.release = halo_pq_release_str_child_schema;
    h->child_ptr = &h->child;

    out->format = "+s";
    out->name = "";
    out->n_children = 1;
    out->children = &h->child_ptr;
    out->private_data = h;
    out->release = halo_pq_release_str_schema;
    return 0;
}

static int halo_pq_str_stream_get_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    HaloPqStringStreamState* st = (HaloPqStringStreamState*)stream->private_data;
    memset(out, 0, sizeof(*out));
    if (st->next_idx >= st->num_chunks) return 0;
    HaloPqStringChunk* c = &st->chunks[st->next_idx++];

    HaloPqStringArrayOwner* o = (HaloPqStringArrayOwner*)calloc(1, sizeof(HaloPqStringArrayOwner));
    if (!o) return ENOMEM;
    o->chunk = *c;
    memset(c, 0, sizeof(*c));

    o->child_bufs[0] = o->chunk.validity;
    o->child_bufs[1] = o->chunk.offsets;
    o->child_bufs[2] = o->chunk.data_len == 0u ? (const void*)(uintptr_t)1 : (const void*)o->chunk.data;
    o->child.length = o->chunk.length;
    o->child.null_count = o->chunk.null_count;
    o->child.n_buffers = 3;
    o->child.buffers = o->child_bufs;
    o->child.release = halo_pq_release_str_child_arr;
    o->child_ptrs[0] = &o->child;

    out->length = o->chunk.length;
    out->n_buffers = 1;
    out->n_children = 1;
    out->buffers = o->struct_bufs;
    out->children = o->child_ptrs;
    out->private_data = o;
    out->release = halo_pq_release_str_struct_arr;
    return 0;
}

static const char* halo_pq_str_stream_last_error(struct ArrowArrayStream* s) {
    (void)s;
    return "";
}

static void halo_pq_str_stream_release(struct ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    HaloPqStringStreamState* st = (HaloPqStringStreamState*)stream->private_data;
    if (st) {
        for (size_t i = st->next_idx; i < st->num_chunks; ++i) halo_pq_chunk_free(&st->chunks[i]);
        free(st->chunks);
        free(st->col_name);
        free(st);
    }
    stream->private_data = NULL;
    stream->release = NULL;
}

typedef struct {
    const uint8_t* buf;
    const HaloPqPageMeta* pages;
    const size_t* data_page_indices;
    size_t num_data_pages;
    int dict_idx;
    const uint8_t* dict_raw;
    const uint32_t* dict_starts;
    const uint32_t* dict_lens;
    size_t dict_count;
    bool nullable;
    HaloPqStringChunk* chunks;
    _Atomic int failed;
    _Atomic size_t next_page;
} HaloPqReadShared;

static void* halo_pq_read_worker(void* arg) {
    HaloPqReadShared* sh = (HaloPqReadShared*)arg;
    uint8_t* uncomp = NULL;
    size_t uncomp_cap = 0;
    uint32_t* defs = NULL;
    size_t defs_cap = 0;
    uint32_t* indices = NULL;
    size_t indices_cap = 0;

    while (!atomic_load_explicit(&sh->failed, memory_order_relaxed)) {
        size_t out_i = atomic_fetch_add_explicit(&sh->next_page, 1u, memory_order_relaxed);
        if (out_i >= sh->num_data_pages) break;
        const HaloPqPageMeta* pm = &sh->pages[sh->data_page_indices[out_i]];
        size_t need = (size_t)pm->uncomp_size;
        if (need > uncomp_cap) {
            uint8_t* p = (uint8_t*)realloc(uncomp, need ? need : 1u);
            if (!p) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
            uncomp = p;
            uncomp_cap = need ? need : 1u;
        }
        size_t ulen = 0;
        if (!halo_snappy_decompress(sh->buf + pm->data_off, (size_t)pm->comp_size, uncomp, need, &ulen) ||
            ulen != need) {
            atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
            break;
        }
        size_t p = 0;
        int32_t nvals = pm->num_values;
        bool all_valid = true;
        if (sh->nullable) {
            if (p + 4u > ulen) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
            uint32_t def_len = 0;
            memcpy(&def_len, uncomp + p, 4);
            p += 4u;
            if (p + def_len > ulen ||
                !halo_pq_decode_rle_hybrid(uncomp + p, def_len, 1u, (size_t)nvals, &defs, &defs_cap)) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
            p += def_len;
            for (int32_t i = 0; i < nvals; ++i) {
                if (defs[i] == 0u) {
                    all_valid = false;
                    break;
                }
            }
        }

        HaloPqStringChunk* ch = &sh->chunks[out_i];
        ch->length = nvals;
        ch->offsets = (int32_t*)malloc(((size_t)nvals + 1u) * sizeof(int32_t));
        if (!ch->offsets) {
            atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
            break;
        }
        ch->offsets[0] = 0;
        if (!all_valid) {
            ch->validity = (uint8_t*)calloc(((size_t)nvals + 7u) / 8u, 1u);
            if (!ch->validity) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
        }

        if (pm->encoding == 0) {
            size_t est = ulen > p ? (ulen - p) : 0u;
            if (est > 0u) {
                ch->data = (uint8_t*)malloc(est);
                if (!ch->data) {
                    atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                    break;
                }
                ch->data_cap = est;
            }
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs[i] == 0u) {
                    ++ch->null_count;
                    ch->offsets[i + 1] = (int32_t)ch->data_len;
                    continue;
                }
                if (!all_valid) ch->validity[(size_t)i >> 3u] |= (uint8_t)(1u << (i & 7));
                if (p + 4u > ulen) {
                    atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                    break;
                }
                uint32_t slen = 0;
                memcpy(&slen, uncomp + p, 4);
                p += 4u;
                if (p + slen > ulen || ch->data_len + slen > (size_t)HALO_ARROW_INT32_OFFSET_LIMIT ||
                    !halo_pq_chunk_append(ch, uncomp + p, slen)) {
                    atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                    break;
                }
                p += slen;
                ch->offsets[i + 1] = (int32_t)ch->data_len;
            }
        } else {
            if (sh->dict_idx < 0 || p >= ulen) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
            uint8_t bw = uncomp[p++];
            size_t non_null = (size_t)nvals;
            if (!all_valid) {
                non_null = 0;
                for (int32_t i = 0; i < nvals; ++i) non_null += (defs[i] != 0u ? 1u : 0u);
            }
            if (!halo_pq_decode_rle_hybrid(uncomp + p, ulen - p, bw, non_null, &indices, &indices_cap)) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                break;
            }
            size_t idx_pos = 0;
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs[i] == 0u) {
                    ++ch->null_count;
                    ch->offsets[i + 1] = (int32_t)ch->data_len;
                    continue;
                }
                if (!all_valid) ch->validity[(size_t)i >> 3u] |= (uint8_t)(1u << (i & 7));
                uint32_t di = indices[idx_pos++];
                if (di >= sh->dict_count) {
                    atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                    break;
                }
                uint32_t ds = sh->dict_starts[di], dl = sh->dict_lens[di];
                if (ch->data_len + dl > (size_t)HALO_ARROW_INT32_OFFSET_LIMIT ||
                    !halo_pq_chunk_append(ch, sh->dict_raw + ds, dl)) {
                    atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                    break;
                }
                ch->offsets[i + 1] = (int32_t)ch->data_len;
            }
        }
    }
    free(uncomp);
    free(defs);
    free(indices);
    return NULL;
}

static int halo_read_parquet_snappy_string_column_impl(
    const char* path,
    const char* col_name,
    int64_t start_offset,
    int64_t total_comp_size,
    bool nullable,
    int n_threads,
    struct ArrowArrayStream* out_stream) {
    if (!path || !col_name || start_offset < 0 || total_comp_size <= 0 || !out_stream) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || start_offset + total_comp_size > st.st_size) {
        close(fd);
        return -1;
    }
    size_t file_sz = (size_t)st.st_size;
    void* mapped = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;

    const uint8_t* buf = (const uint8_t*)mapped;
    size_t end = (size_t)(start_offset + total_comp_size);
    size_t pos = (size_t)start_offset;

    size_t pages_cap = 128u, pages_len = 0u;
    HaloPqPageMeta* pages = (HaloPqPageMeta*)malloc(pages_cap * sizeof(HaloPqPageMeta));
    uint8_t* dict_raw = NULL;
    uint32_t* dict_starts = NULL;
    uint32_t* dict_lens = NULL;
    size_t dict_count = 0;
    size_t* data_page_indices = NULL;
    HaloPqStringChunk* chunks = NULL;
    size_t num_data_pages = 0;
    int rc = -1;

    if (!pages) goto cleanup;

    int dict_idx = -1;
    while (pos < end) {
        HaloPqPageMeta pm;
        if (!halo_pq_parse_page_header(buf, end, &pos, &pm)) goto cleanup;
        if (pm.comp_size < 0 || pm.uncomp_size < 0 || pos + (size_t)pm.comp_size > end) goto cleanup;
        pm.data_off = pos;
        pos += (size_t)pm.comp_size;
        if (pages_len == pages_cap) {
            size_t ncap = pages_cap << 1u;
            HaloPqPageMeta* np = (HaloPqPageMeta*)realloc(pages, ncap * sizeof(HaloPqPageMeta));
            if (!np) goto cleanup;
            pages = np;
            pages_cap = ncap;
        }
        if (pm.type == 2) {
            if (dict_idx >= 0 || pm.encoding != 0) goto cleanup;
            dict_idx = (int)pages_len;
            pages[pages_len++] = pm;
        } else if (pm.type == 0) {
            if ((pm.encoding != 0 && pm.encoding != 8) || pm.def_enc != 3) goto cleanup;
            pages[pages_len++] = pm;
        } else {
            goto cleanup;
        }
    }
    if (pages_len == 0u) goto cleanup;

    if (dict_idx >= 0) {
        const HaloPqPageMeta* dm = &pages[dict_idx];
        dict_raw = (uint8_t*)malloc(dm->uncomp_size ? (size_t)dm->uncomp_size : 1u);
        dict_starts = (uint32_t*)malloc(dm->num_values ? (size_t)dm->num_values * sizeof(uint32_t) : 4u);
        dict_lens = (uint32_t*)malloc(dm->num_values ? (size_t)dm->num_values * sizeof(uint32_t) : 4u);
        if (!dict_raw || !dict_starts || !dict_lens) goto cleanup;
        size_t ulen = 0;
        if (!halo_snappy_decompress(buf + dm->data_off, (size_t)dm->comp_size, dict_raw, (size_t)dm->uncomp_size,
                                    &ulen) ||
            ulen != (size_t)dm->uncomp_size) {
            goto cleanup;
        }
        size_t dp = 0;
        for (int32_t i = 0; i < dm->num_values; ++i) {
            if (dp + 4u > ulen) goto cleanup;
            uint32_t slen = 0;
            memcpy(&slen, dict_raw + dp, 4);
            dp += 4u;
            if (dp + slen > ulen) goto cleanup;
            dict_starts[i] = (uint32_t)dp;
            dict_lens[i] = slen;
            dp += slen;
        }
        dict_count = (size_t)dm->num_values;
    }

    data_page_indices = (size_t*)malloc(pages_len * sizeof(size_t));
    if (!data_page_indices) goto cleanup;
    for (size_t i = 0; i < pages_len; ++i) {
        if (pages[i].type == 0) data_page_indices[num_data_pages++] = i;
    }
    if (num_data_pages == 0u) goto cleanup;

    chunks = (HaloPqStringChunk*)calloc(num_data_pages, sizeof(HaloPqStringChunk));
    if (!chunks) goto cleanup;

    HaloPqReadShared sh = {
        buf, pages, data_page_indices, num_data_pages, dict_idx, dict_raw, dict_starts, dict_lens, dict_count,
        nullable, chunks, 0, 0,
    };
    atomic_init(&sh.failed, 0);
    atomic_init(&sh.next_page, 0u);

    int threads = n_threads > 1 ? n_threads : 1;
    if ((size_t)threads > num_data_pages) threads = (int)num_data_pages;
    if (threads == 1) {
        halo_pq_read_worker(&sh);
    } else {
        pthread_t* ths = (pthread_t*)malloc((size_t)(threads - 1) * sizeof(pthread_t));
        if (!ths) goto cleanup;
        int spawned = 0;
        for (int t = 1; t < threads; ++t) {
            if (pthread_create(&ths[spawned], NULL, halo_pq_read_worker, &sh) == 0) ++spawned;
        }
        halo_pq_read_worker(&sh);
        for (int i = 0; i < spawned; ++i) pthread_join(ths[i], NULL);
        free(ths);
    }
    if (atomic_load(&sh.failed)) goto cleanup;

    HaloPqStringStreamState* state = (HaloPqStringStreamState*)calloc(1, sizeof(HaloPqStringStreamState));
    if (!state) goto cleanup;
    size_t clen = strlen(col_name);
    state->col_name = (char*)malloc(clen + 1u);
    if (!state->col_name) {
        free(state);
        goto cleanup;
    }
    memcpy(state->col_name, col_name, clen + 1u);
    state->chunks = chunks;
    state->num_chunks = num_data_pages;
    state->next_idx = 0u;
    chunks = NULL;  // ownership transferred

    out_stream->get_schema = halo_pq_str_stream_get_schema;
    out_stream->get_next = halo_pq_str_stream_get_next;
    out_stream->get_last_error = halo_pq_str_stream_last_error;
    out_stream->release = halo_pq_str_stream_release;
    out_stream->private_data = state;
    rc = 0;

cleanup:
    if (chunks) {
        for (size_t i = 0; i < num_data_pages; ++i) halo_pq_chunk_free(&chunks[i]);
        free(chunks);
    }
    free(data_page_indices);
    free(dict_lens);
    free(dict_starts);
    free(dict_raw);
    free(pages);
    munmap(mapped, file_sz);
    return rc;
}

#endif  // HALO_TEKKEN_PARQUET_SNAPPY_READER_H
