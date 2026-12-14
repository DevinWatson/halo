// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Pure-C11 L2-hot fused Parquet-Snappy-to-TokenChunk Arrow C Stream pipeline
// and parallel Snappy Parquet string-column reader.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "parquet_l2_stream.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HALO_INT32_OFFSET_LIMIT 2147483647LL

// Bounds-checked Snappy raw block decompressor.
static int snappy_decompress(
    const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, size_t* out_len) {
    size_t pos = 0u;
    uint32_t ulen = 0u;
    uint32_t shift = 0u;
    while (pos < src_len && shift < 35u) {
        uint8_t b = src[pos++];
        ulen |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) break;
        shift += 7u;
    }
    if (ulen > dst_cap) return 0;
    size_t op = 0u;
    while (pos < src_len) {
        uint8_t tag = src[pos++];
        uint8_t kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = (uint32_t)(tag >> 2u);
            if (len < 60u) {
                len += 1u;
            } else {
                uint32_t extra = len - 59u;
                if (pos + extra > src_len) return 0;
                len = 0u;
                for (uint32_t i = 0u; i < extra; ++i) {
                    len |= (uint32_t)src[pos++] << (i * 8u);
                }
                len += 1u;
            }
            if (pos + len > src_len || op + len > ulen) return 0;
            memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            uint32_t len = 0u;
            uint32_t off = 0u;
            if (kind == 1u) {
                if (pos >= src_len) return 0;
                len = (uint32_t)((tag >> 2u) & 0x07u) + 4u;
                off = ((uint32_t)(tag & 0xE0u) << 3u) | (uint32_t)src[pos++];
            } else if (kind == 2u) {
                if (pos + 2u > src_len) return 0;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u);
                pos += 2u;
            } else {
                if (pos + 4u > src_len) return 0;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u) |
                      ((uint32_t)src[pos + 2u] << 16u) | ((uint32_t)src[pos + 3u] << 24u);
                pos += 4u;
            }
            if (off == 0u || off > op || op + len > ulen) return 0;
            if (off >= len) {
                memcpy(dst + op, dst + op - off, len);
                op += len;
            } else if (off >= 8u) {
                uint32_t rem = len;
                while (rem >= 8u) {
                    memcpy(dst + op, dst + op - off, 8u);
                    op += 8u;
                    rem -= 8u;
                }
                for (uint32_t i = 0u; i < rem; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            } else {
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            }
        }
    }
    if (op != ulen) return 0;
    *out_len = op;
    return 1;
}

// Thrift Compact Protocol helpers for Parquet PageHeader.
static inline int read_uvarint(const uint8_t* p, size_t end, size_t* io_pos, uint64_t* out) {
    uint64_t res = 0u;
    uint32_t shift = 0u;
    size_t pos = *io_pos;
    while (pos < end && shift < 64u) {
        uint8_t b = p[pos++];
        res |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *io_pos = pos;
            *out = res;
            return 1;
        }
        shift += 7u;
    }
    return 0;
}

static inline int read_zigzag(const uint8_t* p, size_t end, size_t* io_pos, int64_t* out) {
    uint64_t u = 0u;
    if (!read_uvarint(p, end, io_pos, &u)) return 0;
    *out = (int64_t)((u >> 1u) ^ (~(u & 1u) + 1u));
    return 1;
}

static int skip_thrift(const uint8_t* p, size_t end, size_t* io_pos, uint8_t ftype) {
    switch (ftype) {
        case 1:
        case 2:
            return 1;
        case 3:
            if (*io_pos + 1u > end) return 0;
            *io_pos += 1u;
            return 1;
        case 4:
        case 5:
        case 6: {
            uint64_t tmp = 0u;
            return read_uvarint(p, end, io_pos, &tmp);
        }
        case 7:
            if (*io_pos + 8u > end) return 0;
            *io_pos += 8u;
            return 1;
        case 8: {
            uint64_t ln = 0u;
            if (!read_uvarint(p, end, io_pos, &ln) || *io_pos + ln > end) return 0;
            *io_pos += (size_t)ln;
            return 1;
        }
        case 9:
        case 10: {
            if (*io_pos >= end) return 0;
            uint8_t b = p[(*io_pos)++];
            uint64_t sz = (uint64_t)(b >> 4u);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !read_uvarint(p, end, io_pos, &sz)) return 0;
            for (uint64_t i = 0u; i < sz; ++i) {
                if (!skip_thrift(p, end, io_pos, et)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t sz = 0u;
            if (!read_uvarint(p, end, io_pos, &sz)) return 0;
            if (sz == 0u) return 1;
            if (*io_pos >= end) return 0;
            uint8_t kv = p[(*io_pos)++];
            for (uint64_t i = 0u; i < sz; ++i) {
                if (!skip_thrift(p, end, io_pos, kv >> 4u) ||
                    !skip_thrift(p, end, io_pos, kv & 0x0Fu)) {
                    return 0;
                }
            }
            return 1;
        }
        case 12: {
            while (*io_pos < end) {
                uint8_t b = p[(*io_pos)++];
                if (b == 0u) return 1;
                if ((b >> 4u) == 0u) {
                    int64_t tmp = 0;
                    if (!read_zigzag(p, end, io_pos, &tmp)) return 0;
                }
                if (!skip_thrift(p, end, io_pos, b & 0x0Fu)) return 0;
            }
            return 0;
        }
        default:
            return 0;
    }
}

typedef struct PageMeta {
    int32_t type;        // 0 = DATA_PAGE, 2 = DICTIONARY_PAGE
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;    // 0 = PLAIN, 8 = RLE_DICTIONARY
    int32_t def_enc;     // 3 = RLE
    size_t data_off;
    size_t rg_idx;
} PageMeta;

static int parse_page_header(const uint8_t* p, size_t end, size_t* io_pos, PageMeta* out) {
    out->type = -1;
    out->uncomp_size = 0;
    out->comp_size = 0;
    out->num_values = 0;
    out->encoding = -1;
    out->def_enc = 3;
    out->data_off = 0u;

    int64_t fid = 0;
    while (*io_pos < end) {
        uint8_t b = p[(*io_pos)++];
        if (b == 0u) return 1;
        uint8_t delta = b >> 4u;
        uint8_t ft = b & 0x0Fu;
        if (delta != 0u) fid += delta;
        else if (!read_zigzag(p, end, io_pos, &fid)) return 0;

        int64_t v = 0;
        if (fid == 1 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->type = (int32_t)v;
        } else if (fid == 2 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->uncomp_size = (int32_t)v;
        } else if (fid == 3 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->comp_size = (int32_t)v;
        } else if (fid == 5 && ft == 12) {
            int64_t sfid = 0;
            while (*io_pos < end) {
                uint8_t sb = p[(*io_pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, io_pos, &sfid)) return 0;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->encoding = (int32_t)v;
                } else if (sfid == 3 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->def_enc = (int32_t)v;
                } else if (!skip_thrift(p, end, io_pos, sft)) {
                    return 0;
                }
            }
        } else if (fid == 7 && ft == 12) {
            int64_t sfid = 0;
            while (*io_pos < end) {
                uint8_t sb = p[(*io_pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, io_pos, &sfid)) return 0;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->encoding = (int32_t)v;
                } else if (!skip_thrift(p, end, io_pos, sft)) {
                    return 0;
                }
            }
        } else if (!skip_thrift(p, end, io_pos, ft)) {
            return 0;
        }
    }
    return 0;
}

typedef struct U32Buf {
    uint32_t* data;
    size_t len;
    size_t cap;
} U32Buf;

static int u32buf_ensure(U32Buf* b, size_t need) {
    if (need <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 256u;
    while (nc < need) nc <<= 1u;
    uint32_t* p = (uint32_t*)realloc(b->data, nc * sizeof(uint32_t));
    if (!p) return 0;
    b->data = p;
    b->cap = nc;
    return 1;
}

// Decode Parquet RLE/Bit-Packed Hybrid stream of `nvals` unsigned ints with `bit_width` bits.
static int decode_rle_hybrid(
    const uint8_t* src, size_t src_len, uint8_t bit_width, size_t nvals, U32Buf* out) {
    out->len = 0u;
    if (!u32buf_ensure(out, nvals)) return 0;
    if (bit_width == 0u) {
        memset(out->data, 0, nvals * sizeof(uint32_t));
        out->len = nvals;
        return 1;
    }
    if (bit_width > 32u) return 0;
    const uint64_t mask = (bit_width == 32u) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    const size_t rle_bytes = ((size_t)bit_width + 7u) / 8u;
    size_t pos = 0u;
    while (out->len < nvals) {
        uint64_t hdr = 0u;
        if (!read_uvarint(src, src_len, &pos, &hdr)) return 0;
        if ((hdr & 1u) == 0u) {
            size_t count = (size_t)(hdr >> 1u);
            if (pos + rle_bytes > src_len) return 0;
            uint32_t val = 0u;
            for (size_t i = 0u; i < rle_bytes; ++i) {
                val |= (uint32_t)src[pos++] << (i * 8u);
            }
            size_t take = count < (nvals - out->len) ? count : (nvals - out->len);
            for (size_t i = 0u; i < take; ++i) out->data[out->len++] = val;
        } else {
            size_t groups = (size_t)(hdr >> 1u);
            size_t total_vals = groups * 8u;
            size_t bytes_needed = groups * (size_t)bit_width;
            if (pos + bytes_needed > src_len) return 0;
            size_t bit_pos = 0u;
            size_t take = total_vals < (nvals - out->len) ? total_vals : (nvals - out->len);
            for (size_t i = 0u; i < take; ++i) {
                size_t byte_idx = pos + (bit_pos >> 3u);
                size_t bit_off = bit_pos & 7u;
                uint64_t acc = 0u;
                size_t avail = (src_len - byte_idx) < 8u ? (src_len - byte_idx) : 8u;
                for (size_t k = 0u; k < avail; ++k) {
                    acc |= (uint64_t)src[byte_idx + k] << (k * 8u);
                }
                out->data[out->len++] = (uint32_t)((acc >> bit_off) & mask);
                bit_pos += bit_width;
            }
            pos += bytes_needed;
        }
    }
    return out->len == nvals;
}

// ============================================================================
// Part 1: L2-Hot Fused Parquet SNAPPY -> TokenChunk Arrow C Stream
// ============================================================================

typedef struct RgDict {
    uint8_t* raw;
    size_t raw_len;
    uint32_t* starts;
    uint32_t* lens;
    size_t count;
} RgDict;

typedef struct FusedTokenChunk {
    HaloInt32Buf ids;
    HaloInt32Buf offsets;
} FusedTokenChunk;

typedef struct SharedOnesBuf {
    int8_t* data;
    size_t len;
    int32_t refcount;
} SharedOnesBuf;

static void shared_ones_release(SharedOnesBuf* b) {
    if (!b) return;
    if (__atomic_sub_fetch(&b->refcount, 1, __ATOMIC_ACQ_REL) == 0) {
        free(b->data);
        free(b);
    }
}

typedef struct FusedStreamState {
    FusedTokenChunk* chunks;
    size_t num_chunks;
    size_t next_idx;
    SharedOnesBuf* ones;
} FusedStreamState;

typedef struct ListSchemaHolder {
    struct ArrowSchema item;
    struct ArrowSchema* item_ptr;
} ListSchemaHolder;

typedef struct StructSchemaHolder {
    struct ArrowSchema children[2];
    struct ArrowSchema* child_ptrs[2];
} StructSchemaHolder;

static void release_leaf_schema(struct ArrowSchema* s) {
    if (s) s->release = NULL;
}

static void release_list_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children && s->children[0] && s->children[0]->release) {
        s->children[0]->release(s->children[0]);
    }
    free(s->private_data);
    s->private_data = NULL;
    s->children = NULL;
    s->n_children = 0;
    s->release = NULL;
}

static void release_struct_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children) {
        for (int64_t i = 0; i < s->n_children; ++i) {
            if (s->children[i] && s->children[i]->release) {
                s->children[i]->release(s->children[i]);
            }
        }
    }
    free(s->private_data);
    s->private_data = NULL;
    s->children = NULL;
    s->n_children = 0;
    s->release = NULL;
}

static int init_list_schema(struct ArrowSchema* out, const char* name, const char* item_fmt) {
    ListSchemaHolder* h = (ListSchemaHolder*)calloc(1u, sizeof(ListSchemaHolder));
    if (!h) return ENOMEM;
    h->item.format = item_fmt;
    h->item.name = "item";
    h->item.flags = ARROW_FLAG_NULLABLE;
    h->item.release = release_leaf_schema;
    h->item_ptr = &h->item;

    memset(out, 0, sizeof(*out));
    out->format = "+l";
    out->name = name;
    out->flags = ARROW_FLAG_NULLABLE;
    out->n_children = 1;
    out->children = &h->item_ptr;
    out->release = release_list_schema;
    out->private_data = h;
    return 0;
}

static int fused_stream_get_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    (void)stream;
    StructSchemaHolder* h = (StructSchemaHolder*)calloc(1u, sizeof(StructSchemaHolder));
    if (!h) return ENOMEM;
    if (init_list_schema(&h->children[0], "input_ids", "i") != 0) {
        free(h);
        return ENOMEM;
    }
    if (init_list_schema(&h->children[1], "attention_mask", "c") != 0) {
        h->children[0].release(&h->children[0]);
        free(h);
        return ENOMEM;
    }
    h->child_ptrs[0] = &h->children[0];
    h->child_ptrs[1] = &h->children[1];

    memset(out, 0, sizeof(*out));
    out->format = "+s";
    out->name = "";
    out->flags = 0;
    out->n_children = 2;
    out->children = h->child_ptrs;
    out->release = release_struct_schema;
    out->private_data = h;
    return 0;
}

typedef struct FusedBatchOwner {
    int32_t* ids;
    int32_t* offsets;
    SharedOnesBuf* ones;
    const void* struct_bufs[1];
    const void* list_bufs[2];
    const void* ids_val_bufs[2];
    const void* mask_val_bufs[2];
    struct ArrowArray ids_values;
    struct ArrowArray mask_values;
    struct ArrowArray* ids_val_ptrs[1];
    struct ArrowArray* mask_val_ptrs[1];
    struct ArrowArray cols[2];
    struct ArrowArray* col_ptrs[2];
} FusedBatchOwner;

static void release_noop_array(struct ArrowArray* a) {
    if (a) a->release = NULL;
}

static void release_fused_batch(struct ArrowArray* a) {
    if (!a || !a->release) return;
    FusedBatchOwner* o = (FusedBatchOwner*)a->private_data;
    if (o) {
        free(o->ids);
        free(o->offsets);
        shared_ones_release(o->ones);
        free(o);
    }
    a->private_data = NULL;
    a->release = NULL;
}

static int fused_stream_get_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    FusedStreamState* st = (FusedStreamState*)stream->private_data;
    memset(out, 0, sizeof(*out));
    if (!st || st->next_idx >= st->num_chunks) return 0;

    FusedTokenChunk* ch = &st->chunks[st->next_idx++];
    const int64_t n_rows = (ch->offsets.len > 0u) ? (int64_t)(ch->offsets.len - 1u) : 0;
    const int64_t n_toks = (int64_t)ch->ids.len;

    FusedBatchOwner* o = (FusedBatchOwner*)calloc(1u, sizeof(FusedBatchOwner));
    if (!o) return ENOMEM;

    o->ids = ch->ids.data;
    o->offsets = ch->offsets.data;
    ch->ids.data = NULL;
    ch->ids.len = ch->ids.cap = 0u;
    ch->offsets.data = NULL;
    ch->offsets.len = ch->offsets.cap = 0u;

    o->ones = st->ones;
    if (o->ones) __atomic_add_fetch(&o->ones->refcount, 1, __ATOMIC_RELAXED);

    static const int32_t kZeroOff = 0;
    static const int32_t kDummyI32 = 0;
    static const int8_t kDummyI8 = 1;

    o->struct_bufs[0] = NULL;
    o->list_bufs[0] = NULL;
    o->list_bufs[1] = o->offsets ? (const void*)o->offsets : (const void*)&kZeroOff;
    o->ids_val_bufs[0] = NULL;
    o->ids_val_bufs[1] = o->ids ? (const void*)o->ids : (const void*)&kDummyI32;
    o->mask_val_bufs[0] = NULL;
    o->mask_val_bufs[1] = (o->ones && o->ones->data) ? (const void*)o->ones->data : (const void*)&kDummyI8;

    o->ids_values.length = n_toks;
    o->ids_values.n_buffers = 2;
    o->ids_values.buffers = o->ids_val_bufs;
    o->ids_values.release = release_noop_array;
    o->ids_val_ptrs[0] = &o->ids_values;

    o->mask_values.length = n_toks;
    o->mask_values.n_buffers = 2;
    o->mask_values.buffers = o->mask_val_bufs;
    o->mask_values.release = release_noop_array;
    o->mask_val_ptrs[0] = &o->mask_values;

    o->cols[0].length = n_rows;
    o->cols[0].n_buffers = 2;
    o->cols[0].n_children = 1;
    o->cols[0].buffers = o->list_bufs;
    o->cols[0].children = o->ids_val_ptrs;
    o->cols[0].release = release_noop_array;

    o->cols[1].length = n_rows;
    o->cols[1].n_buffers = 2;
    o->cols[1].n_children = 1;
    o->cols[1].buffers = o->list_bufs;
    o->cols[1].children = o->mask_val_ptrs;
    o->cols[1].release = release_noop_array;

    o->col_ptrs[0] = &o->cols[0];
    o->col_ptrs[1] = &o->cols[1];

    out->length = n_rows;
    out->n_buffers = 1;
    out->n_children = 2;
    out->buffers = o->struct_bufs;
    out->children = o->col_ptrs;
    out->private_data = o;
    out->release = release_fused_batch;
    return 0;
}

static const char* stream_last_error_empty(struct ArrowArrayStream* s) {
    (void)s;
    return "";
}

static void fused_stream_release(struct ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    FusedStreamState* st = (FusedStreamState*)stream->private_data;
    if (st) {
        for (size_t i = st->next_idx; i < st->num_chunks; ++i) {
            free(st->chunks[i].ids.data);
            free(st->chunks[i].offsets.data);
        }
        free(st->chunks);
        shared_ones_release(st->ones);
        free(st);
    }
    stream->private_data = NULL;
    stream->release = NULL;
}

typedef struct FusedWorkerShared {
    const uint8_t* file_buf;
    const PageMeta* data_pages;
    size_t num_data_pages;
    const RgDict* dicts;
    int nullable;
    int64_t cap;
    int32_t eos_id;
    int add_eos;
    const void* engine_ctx;
    HaloThreadWsCreateFn ws_create;
    HaloThreadWsDestroyFn ws_destroy;
    HaloEncodeRowFn encode_row_fn;
    FusedTokenChunk* chunks;
    size_t next_page;
    int failed;
} FusedWorkerShared;

static void* fused_parquet_worker(void* arg) {
    FusedWorkerShared* sh = (FusedWorkerShared*)arg;
    uint8_t* uncomp = NULL;
    size_t uncomp_cap = 0u;
    U32Buf defs = {NULL, 0u, 0u};
    U32Buf indices = {NULL, 0u, 0u};
    void* thread_ws = sh->ws_create ? sh->ws_create(sh->engine_ctx) : NULL;

    while (!__atomic_load_n(&sh->failed, __ATOMIC_RELAXED)) {
        size_t out_i = __atomic_fetch_add(&sh->next_page, 1u, __ATOMIC_RELAXED);
        if (out_i >= sh->num_data_pages) break;

        const PageMeta* pm = &sh->data_pages[out_i];
        const size_t need = (size_t)pm->uncomp_size;
        if (need > uncomp_cap) {
            uint8_t* np = (uint8_t*)realloc(uncomp, need);
            if (!np) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            uncomp = np;
            uncomp_cap = need;
        }
        size_t ulen = 0u;
        if (!snappy_decompress(
                sh->file_buf + pm->data_off, (size_t)pm->comp_size, uncomp, uncomp_cap, &ulen) ||
            ulen != need) {
            __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
            break;
        }

        size_t p = 0u;
        const int32_t nvals = pm->num_values;
        int all_valid = 1;
        if (sh->nullable) {
            if (p + 4u > ulen) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            uint32_t def_len = 0u;
            memcpy(&def_len, uncomp + p, 4u);
            p += 4u;
            if (p + def_len > ulen ||
                !decode_rle_hybrid(uncomp + p, def_len, 1u, (size_t)nvals, &defs)) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            p += def_len;
            for (int32_t i = 0; i < nvals; ++i) {
                if (defs.data[i] == 0u) {
                    all_valid = 0;
                    break;
                }
            }
        }

        FusedTokenChunk* tc = &sh->chunks[out_i];
        if (!halo_i32buf_reserve(&tc->offsets, (size_t)nvals + 1u) ||
            !halo_i32buf_reserve(&tc->ids, (ulen > p ? (ulen - p) / 3u : 0u) + 64u)) {
            __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
            break;
        }
        halo_i32buf_push(&tc->offsets, 0);

        if (pm->encoding == 0) {
            // PLAIN BYTE_ARRAY: 4-byte LE length + UTF-8 bytes (decoded in-place from L2-hot `uncomp`).
            const uint8_t* slab_end = uncomp + ulen;
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs.data[i] == 0u) continue;
                if (p + 4u > ulen) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t slen = 0u;
                memcpy(&slen, uncomp + p, 4u);
                p += 4u;
                if (p + slen > ulen) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                const uint8_t* str_ptr = uncomp + p;
                p += slen;
                if (slen == 0u) continue;
                const size_t row_base = tc->ids.len;
                if (sh->encode_row_fn(
                        sh->engine_ctx, thread_ws, str_ptr, slen, slab_end,
                        sh->cap, sh->eos_id, sh->add_eos, &tc->ids) != 0) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                if (tc->ids.len > (size_t)HALO_INT32_OFFSET_LIMIT) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                if (tc->ids.len > row_base) {
                    halo_i32buf_push(&tc->offsets, (int32_t)tc->ids.len);
                }
            }
        } else {
            // RLE_DICTIONARY: 1-byte bit_width + RLE/Bit-Packed indices into RgDict.
            const RgDict* dict = &sh->dicts[pm->rg_idx];
            if (!dict->raw || p >= ulen) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            uint8_t bw = uncomp[p++];
            size_t non_null = (size_t)nvals;
            if (!all_valid) {
                non_null = 0u;
                for (int32_t i = 0; i < nvals; ++i) non_null += (defs.data[i] != 0u ? 1u : 0u);
            }
            if (!decode_rle_hybrid(uncomp + p, ulen - p, bw, non_null, &indices)) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            const uint8_t* dict_end = dict->raw + dict->raw_len;
            size_t idx_pos = 0u;
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs.data[i] == 0u) continue;
                uint32_t di = indices.data[idx_pos++];
                if (di >= dict->count) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t dl = dict->lens[di];
                if (dl == 0u) continue;
                const uint8_t* str_ptr = dict->raw + dict->starts[di];
                const size_t row_base = tc->ids.len;
                if (sh->encode_row_fn(
                        sh->engine_ctx, thread_ws, str_ptr, dl, dict_end,
                        sh->cap, sh->eos_id, sh->add_eos, &tc->ids) != 0) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                if (tc->ids.len > (size_t)HALO_INT32_OFFSET_LIMIT) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                if (tc->ids.len > row_base) {
                    halo_i32buf_push(&tc->offsets, (int32_t)tc->ids.len);
                }
            }
        }
    }

    if (sh->ws_destroy && thread_ws) sh->ws_destroy(thread_ws);
    free(uncomp);
    free(defs.data);
    free(indices.data);
    return NULL;
}

int halo_parquet_snappy_fuse_encode_to_stream(
    const char* path,
    const int64_t* rg_offsets,
    const int64_t* rg_comp_sizes,
    size_t num_row_groups,
    int nullable,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    const void* engine_ctx,
    HaloThreadWsCreateFn ws_create,
    HaloThreadWsDestroyFn ws_destroy,
    HaloEncodeRowFn encode_row_fn,
    int64_t* out_kept,
    struct ArrowArrayStream* out_stream) {
    if (!path || !rg_offsets || !rg_comp_sizes || num_row_groups == 0u ||
        !encode_row_fn || !out_stream) {
        return -1;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    const size_t file_sz = (size_t)st.st_size;
    void* mapped = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;

    const uint8_t* buf = (const uint8_t*)mapped;
    RgDict* dicts = (RgDict*)calloc(num_row_groups, sizeof(RgDict));
    PageMeta* data_pages = NULL;
    size_t num_data_pages = 0u;
    size_t cap_data_pages = 0u;
    FusedTokenChunk* chunks = NULL;
    int rc = -1;

    if (!dicts) goto cleanup;

    for (size_t rg = 0u; rg < num_row_groups; ++rg) {
        if (rg_offsets[rg] < 0 || rg_comp_sizes[rg] <= 0 ||
            (size_t)(rg_offsets[rg] + rg_comp_sizes[rg]) > file_sz) {
            goto cleanup;
        }
        size_t pos = (size_t)rg_offsets[rg];
        const size_t end = pos + (size_t)rg_comp_sizes[rg];
        int has_dict = 0;

        while (pos < end) {
            PageMeta pm;
            if (!parse_page_header(buf, end, &pos, &pm)) goto cleanup;
            if (pm.comp_size < 0 || pm.uncomp_size < 0 || pos + (size_t)pm.comp_size > end) {
                goto cleanup;
            }
            pm.data_off = pos;
            pm.rg_idx = rg;
            pos += (size_t)pm.comp_size;

            if (pm.type == 2) {
                if (has_dict || pm.encoding != 0) goto cleanup;
                has_dict = 1;
                RgDict* d = &dicts[rg];
                d->raw = (uint8_t*)malloc((size_t)pm.uncomp_size + 8u);
                d->starts = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
                d->lens = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
                if (!d->raw || !d->starts || !d->lens) goto cleanup;
                size_t ulen = 0u;
                if (!snappy_decompress(buf + pm.data_off, (size_t)pm.comp_size,
                                       d->raw, (size_t)pm.uncomp_size, &ulen) ||
                    ulen != (size_t)pm.uncomp_size) {
                    goto cleanup;
                }
                d->raw_len = ulen;
                size_t dp = 0u;
                for (int32_t i = 0; i < pm.num_values; ++i) {
                    if (dp + 4u > ulen) goto cleanup;
                    uint32_t slen = 0u;
                    memcpy(&slen, d->raw + dp, 4u);
                    dp += 4u;
                    if (dp + slen > ulen) goto cleanup;
                    d->starts[i] = (uint32_t)dp;
                    d->lens[i] = slen;
                    dp += slen;
                }
                d->count = (size_t)pm.num_values;
            } else if (pm.type == 0) {
                if ((pm.encoding != 0 && pm.encoding != 8) || pm.def_enc != 3) goto cleanup;
                if (num_data_pages == cap_data_pages) {
                    size_t nc = cap_data_pages ? (cap_data_pages << 1u) : 128u;
                    PageMeta* np = (PageMeta*)realloc(data_pages, nc * sizeof(PageMeta));
                    if (!np) goto cleanup;
                    data_pages = np;
                    cap_data_pages = nc;
                }
                data_pages[num_data_pages++] = pm;
            } else {
                goto cleanup;
            }
        }
    }

    if (num_data_pages == 0u) goto cleanup;
    chunks = (FusedTokenChunk*)calloc(num_data_pages, sizeof(FusedTokenChunk));
    if (!chunks) goto cleanup;

    FusedWorkerShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.file_buf = buf;
    sh.data_pages = data_pages;
    sh.num_data_pages = num_data_pages;
    sh.dicts = dicts;
    sh.nullable = nullable;
    sh.cap = cap;
    sh.eos_id = eos_id;
    sh.add_eos = add_eos;
    sh.engine_ctx = engine_ctx;
    sh.ws_create = ws_create;
    sh.ws_destroy = ws_destroy;
    sh.encode_row_fn = encode_row_fn;
    sh.chunks = chunks;

    int threads = n_threads < 1 ? 1 : n_threads;
    if ((size_t)threads > num_data_pages) threads = (int)num_data_pages;

    if (threads == 1) {
        fused_parquet_worker(&sh);
    } else {
        pthread_t* pool = (pthread_t*)calloc((size_t)(threads - 1), sizeof(pthread_t));
        if (!pool) goto cleanup;
        for (int t = 1; t < threads; ++t) {
            if (pthread_create(&pool[t - 1], NULL, fused_parquet_worker, &sh) != 0) {
                pool[t - 1] = (pthread_t)0;
            }
        }
        fused_parquet_worker(&sh);
        for (int t = 1; t < threads; ++t) {
            if (pool[t - 1]) pthread_join(pool[t - 1], NULL);
        }
        free(pool);
    }

    if (__atomic_load_n(&sh.failed, __ATOMIC_RELAXED)) goto cleanup;

    // Compact non-empty chunks and compute max_chunk_tokens for shared attention_mask ones buffer.
    size_t kept_chunks = 0u;
    int64_t kept_rows = 0;
    size_t max_toks = 0u;
    for (size_t i = 0u; i < num_data_pages; ++i) {
        size_t nr = (chunks[i].offsets.len > 0u) ? (chunks[i].offsets.len - 1u) : 0u;
        if (nr > 0u) {
            kept_rows += (int64_t)nr;
            if (chunks[i].ids.len > max_toks) max_toks = chunks[i].ids.len;
            if (kept_chunks != i) {
                chunks[kept_chunks] = chunks[i];
                memset(&chunks[i], 0, sizeof(chunks[i]));
            }
            ++kept_chunks;
        } else {
            free(chunks[i].ids.data);
            free(chunks[i].offsets.data);
            chunks[i].ids.data = NULL;
            chunks[i].offsets.data = NULL;
        }
    }

    SharedOnesBuf* ones = (SharedOnesBuf*)calloc(1u, sizeof(SharedOnesBuf));
    if (!ones) goto cleanup;
    ones->refcount = 1;
    if (max_toks > 0u) {
        ones->data = (int8_t*)malloc(max_toks);
        if (!ones->data) {
            free(ones);
            goto cleanup;
        }
        memset(ones->data, 1, max_toks);
        ones->len = max_toks;
    }

    FusedStreamState* state = (FusedStreamState*)calloc(1u, sizeof(FusedStreamState));
    if (!state) {
        shared_ones_release(ones);
        goto cleanup;
    }
    state->chunks = chunks;
    state->num_chunks = kept_chunks;
    state->next_idx = 0u;
    state->ones = ones;
    chunks = NULL;  // ownership transferred to stream

    out_stream->get_schema = fused_stream_get_schema;
    out_stream->get_next = fused_stream_get_next;
    out_stream->get_last_error = stream_last_error_empty;
    out_stream->release = fused_stream_release;
    out_stream->private_data = state;
    if (out_kept) *out_kept = kept_rows;
    rc = 0;

cleanup:
    if (chunks) {
        for (size_t i = 0u; i < num_data_pages; ++i) {
            free(chunks[i].ids.data);
            free(chunks[i].offsets.data);
        }
        free(chunks);
    }
    free(data_pages);
    if (dicts) {
        for (size_t rg = 0u; rg < num_row_groups; ++rg) {
            free(dicts[rg].raw);
            free(dicts[rg].starts);
            free(dicts[rg].lens);
        }
        free(dicts);
    }
    munmap(mapped, file_sz);
    return rc;
}

// ============================================================================
// Part 2: Pure-C11 Parallel SNAPPY Parquet String-Column Reader (fallback)
// ============================================================================

typedef struct StringChunk {
    uint8_t* data;
    size_t data_len;
    size_t data_cap;
    int32_t* offsets;
    size_t offs_len;
    uint8_t* validity;
    int64_t null_count;
    int64_t length;
} StringChunk;

static int strchunk_append(StringChunk* c, const uint8_t* src, size_t n) {
    if (n == 0u) return 1;
    if (c->data_len + n > c->data_cap) {
        size_t nc = c->data_cap ? c->data_cap : 4096u;
        while (nc < c->data_len + n) nc <<= 1u;
        uint8_t* p = (uint8_t*)realloc(c->data, nc);
        if (!p) return 0;
        c->data = p;
        c->data_cap = nc;
    }
    memcpy(c->data + c->data_len, src, n);
    c->data_len += n;
    return 1;
}

typedef struct StringStreamState {
    char* col_name;
    StringChunk* chunks;
    size_t num_chunks;
    size_t next_idx;
} StringStreamState;

typedef struct StrSchemaHolder {
    char* name_copy;
    struct ArrowSchema child;
    struct ArrowSchema* child_ptr;
} StrSchemaHolder;

static void release_str_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    StrSchemaHolder* h = (StrSchemaHolder*)s->private_data;
    if (h) {
        free(h->name_copy);
        free(h);
    }
    s->private_data = NULL;
    s->children = NULL;
    s->release = NULL;
}

static int str_stream_get_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    StringStreamState* st = (StringStreamState*)stream->private_data;
    StrSchemaHolder* h = (StrSchemaHolder*)calloc(1u, sizeof(StrSchemaHolder));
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
    h->child.release = release_leaf_schema;
    h->child_ptr = &h->child;

    memset(out, 0, sizeof(*out));
    out->format = "+s";
    out->name = "";
    out->n_children = 1;
    out->children = &h->child_ptr;
    out->private_data = h;
    out->release = release_str_schema;
    return 0;
}

typedef struct StrArrayOwner {
    uint8_t* data;
    int32_t* offsets;
    uint8_t* validity;
    const void* child_bufs[3];
    const void* struct_bufs[1];
    struct ArrowArray child;
    struct ArrowArray* child_ptrs[1];
} StrArrayOwner;

static void release_str_struct(struct ArrowArray* a) {
    if (!a || !a->release) return;
    StrArrayOwner* o = (StrArrayOwner*)a->private_data;
    if (o) {
        free(o->data);
        free(o->offsets);
        free(o->validity);
        free(o);
    }
    a->private_data = NULL;
    a->release = NULL;
}

static int str_stream_get_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    StringStreamState* st = (StringStreamState*)stream->private_data;
    memset(out, 0, sizeof(*out));
    if (!st || st->next_idx >= st->num_chunks) return 0;

    StringChunk* c = &st->chunks[st->next_idx++];
    StrArrayOwner* o = (StrArrayOwner*)calloc(1u, sizeof(StrArrayOwner));
    if (!o) return ENOMEM;

    o->data = c->data;
    o->offsets = c->offsets;
    o->validity = c->validity;
    c->data = NULL;
    c->offsets = NULL;
    c->validity = NULL;

    static const uint8_t kDummyU8 = 0;
    o->child_bufs[0] = o->validity;
    o->child_bufs[1] = o->offsets;
    o->child_bufs[2] = o->data ? (const void*)o->data : (const void*)&kDummyU8;
    o->struct_bufs[0] = NULL;

    o->child.length = c->length;
    o->child.null_count = c->null_count;
    o->child.n_buffers = 3;
    o->child.buffers = o->child_bufs;
    o->child.release = release_noop_array;
    o->child_ptrs[0] = &o->child;

    out->length = c->length;
    out->n_buffers = 1;
    out->n_children = 1;
    out->buffers = o->struct_bufs;
    out->children = o->child_ptrs;
    out->private_data = o;
    out->release = release_str_struct;
    return 0;
}

static void str_stream_release(struct ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    StringStreamState* st = (StringStreamState*)stream->private_data;
    if (st) {
        for (size_t i = st->next_idx; i < st->num_chunks; ++i) {
            free(st->chunks[i].data);
            free(st->chunks[i].offsets);
            free(st->chunks[i].validity);
        }
        free(st->chunks);
        free(st->col_name);
        free(st);
    }
    stream->private_data = NULL;
    stream->release = NULL;
}

typedef struct StrWorkerShared {
    const uint8_t* file_buf;
    const PageMeta* data_pages;
    size_t num_data_pages;
    const RgDict* dict;
    int nullable;
    StringChunk* chunks;
    size_t next_page;
    int failed;
} StrWorkerShared;

static void* str_parquet_worker(void* arg) {
    StrWorkerShared* sh = (StrWorkerShared*)arg;
    uint8_t* uncomp = NULL;
    size_t uncomp_cap = 0u;
    U32Buf defs = {NULL, 0u, 0u};
    U32Buf indices = {NULL, 0u, 0u};

    while (!__atomic_load_n(&sh->failed, __ATOMIC_RELAXED)) {
        size_t out_i = __atomic_fetch_add(&sh->next_page, 1u, __ATOMIC_RELAXED);
        if (out_i >= sh->num_data_pages) break;

        const PageMeta* pm = &sh->data_pages[out_i];
        const size_t need = (size_t)pm->uncomp_size;
        if (need > uncomp_cap) {
            uint8_t* np = (uint8_t*)realloc(uncomp, need);
            if (!np) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
            uncomp = np;
            uncomp_cap = need;
        }
        size_t ulen = 0u;
        if (!snappy_decompress(
                sh->file_buf + pm->data_off, (size_t)pm->comp_size, uncomp, uncomp_cap, &ulen) ||
            ulen != need) {
            __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
            break;
        }

        size_t p = 0u;
        const int32_t nvals = pm->num_values;
        int all_valid = 1;
        if (sh->nullable) {
            if (p + 4u > ulen) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
            uint32_t def_len = 0u;
            memcpy(&def_len, uncomp + p, 4u);
            p += 4u;
            if (p + def_len > ulen ||
                !decode_rle_hybrid(uncomp + p, def_len, 1u, (size_t)nvals, &defs)) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            p += def_len;
            for (int32_t i = 0; i < nvals; ++i) {
                if (defs.data[i] == 0u) { all_valid = 0; break; }
            }
        }

        StringChunk* ch = &sh->chunks[out_i];
        ch->length = nvals;
        ch->offsets = (int32_t*)malloc(((size_t)nvals + 1u) * sizeof(int32_t));
        if (!ch->offsets) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
        ch->offsets[0] = 0;
        ch->offs_len = 1u;
        if (!all_valid) {
            ch->validity = (uint8_t*)calloc(((size_t)nvals + 7u) / 8u, 1u);
            if (!ch->validity) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
        }

        if (pm->encoding == 0) {
            if (ulen > p) {
                ch->data = (uint8_t*)malloc(ulen - p);
                if (!ch->data) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
                ch->data_cap = ulen - p;
            }
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs.data[i] == 0u) {
                    ++ch->null_count;
                    ch->offsets[ch->offs_len++] = (int32_t)ch->data_len;
                    continue;
                }
                if (!all_valid) ch->validity[i >> 3] |= (uint8_t)(1u << (i & 7));
                if (p + 4u > ulen) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
                uint32_t slen = 0u;
                memcpy(&slen, uncomp + p, 4u);
                p += 4u;
                if (p + slen > ulen ||
                    ch->data_len + slen > (size_t)HALO_INT32_OFFSET_LIMIT ||
                    !strchunk_append(ch, uncomp + p, slen)) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                p += slen;
                ch->offsets[ch->offs_len++] = (int32_t)ch->data_len;
            }
        } else {
            if (!sh->dict->raw || p >= ulen) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            uint8_t bw = uncomp[p++];
            size_t non_null = (size_t)nvals;
            if (!all_valid) {
                non_null = 0u;
                for (int32_t i = 0; i < nvals; ++i) non_null += (defs.data[i] != 0u ? 1u : 0u);
            }
            if (!decode_rle_hybrid(uncomp + p, ulen - p, bw, non_null, &indices)) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
            size_t idx_pos = 0u;
            for (int32_t i = 0; i < nvals; ++i) {
                if (!all_valid && defs.data[i] == 0u) {
                    ++ch->null_count;
                    ch->offsets[ch->offs_len++] = (int32_t)ch->data_len;
                    continue;
                }
                if (!all_valid) ch->validity[i >> 3] |= (uint8_t)(1u << (i & 7));
                uint32_t di = indices.data[idx_pos++];
                if (di >= sh->dict->count) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t ds = sh->dict->starts[di];
                uint32_t dl = sh->dict->lens[di];
                if (ch->data_len + dl > (size_t)HALO_INT32_OFFSET_LIMIT ||
                    !strchunk_append(ch, sh->dict->raw + ds, dl)) {
                    __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                    break;
                }
                ch->offsets[ch->offs_len++] = (int32_t)ch->data_len;
            }
        }
    }

    free(uncomp);
    free(defs.data);
    free(indices.data);
    return NULL;
}

int halo_parquet_snappy_read_string_column(
    const char* path,
    const char* col_name,
    int64_t start_offset,
    int64_t total_comp_size,
    int nullable,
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
    const size_t file_sz = (size_t)st.st_size;
    void* mapped = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;

    const uint8_t* buf = (const uint8_t*)mapped;
    const size_t end = (size_t)(start_offset + total_comp_size);
    size_t pos = (size_t)start_offset;

    RgDict dict;
    memset(&dict, 0, sizeof(dict));
    PageMeta* data_pages = NULL;
    size_t num_data_pages = 0u;
    size_t cap_data_pages = 0u;
    StringChunk* chunks = NULL;
    int rc = -1;
    int has_dict = 0;

    while (pos < end) {
        PageMeta pm;
        if (!parse_page_header(buf, end, &pos, &pm)) goto cleanup;
        if (pm.comp_size < 0 || pm.uncomp_size < 0 || pos + (size_t)pm.comp_size > end) goto cleanup;
        pm.data_off = pos;
        pos += (size_t)pm.comp_size;
        if (pm.type == 2) {
            if (has_dict || pm.encoding != 0) goto cleanup;
            has_dict = 1;
            dict.raw = (uint8_t*)malloc((size_t)pm.uncomp_size + 8u);
            dict.starts = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
            dict.lens = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
            if (!dict.raw || !dict.starts || !dict.lens) goto cleanup;
            size_t ulen = 0u;
            if (!snappy_decompress(buf + pm.data_off, (size_t)pm.comp_size,
                                   dict.raw, (size_t)pm.uncomp_size, &ulen) ||
                ulen != (size_t)pm.uncomp_size) {
                goto cleanup;
            }
            dict.raw_len = ulen;
            size_t dp = 0u;
            for (int32_t i = 0; i < pm.num_values; ++i) {
                if (dp + 4u > ulen) goto cleanup;
                uint32_t slen = 0u;
                memcpy(&slen, dict.raw + dp, 4u);
                dp += 4u;
                if (dp + slen > ulen) goto cleanup;
                dict.starts[i] = (uint32_t)dp;
                dict.lens[i] = slen;
                dp += slen;
            }
            dict.count = (size_t)pm.num_values;
        } else if (pm.type == 0) {
            if ((pm.encoding != 0 && pm.encoding != 8) || pm.def_enc != 3) goto cleanup;
            if (num_data_pages == cap_data_pages) {
                size_t nc = cap_data_pages ? (cap_data_pages << 1u) : 128u;
                PageMeta* np = (PageMeta*)realloc(data_pages, nc * sizeof(PageMeta));
                if (!np) goto cleanup;
                data_pages = np;
                cap_data_pages = nc;
            }
            data_pages[num_data_pages++] = pm;
        } else {
            goto cleanup;
        }
    }

    if (num_data_pages == 0u) goto cleanup;
    chunks = (StringChunk*)calloc(num_data_pages, sizeof(StringChunk));
    if (!chunks) goto cleanup;

    StrWorkerShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.file_buf = buf;
    sh.data_pages = data_pages;
    sh.num_data_pages = num_data_pages;
    sh.dict = &dict;
    sh.nullable = nullable;
    sh.chunks = chunks;

    int threads = n_threads < 1 ? 1 : n_threads;
    if ((size_t)threads > num_data_pages) threads = (int)num_data_pages;

    if (threads == 1) {
        str_parquet_worker(&sh);
    } else {
        pthread_t* pool = (pthread_t*)calloc((size_t)(threads - 1), sizeof(pthread_t));
        if (!pool) goto cleanup;
        for (int t = 1; t < threads; ++t) {
            if (pthread_create(&pool[t - 1], NULL, str_parquet_worker, &sh) != 0) {
                pool[t - 1] = (pthread_t)0;
            }
        }
        str_parquet_worker(&sh);
        for (int t = 1; t < threads; ++t) {
            if (pool[t - 1]) pthread_join(pool[t - 1], NULL);
        }
        free(pool);
    }

    if (__atomic_load_n(&sh.failed, __ATOMIC_RELAXED)) goto cleanup;

    StringStreamState* state = (StringStreamState*)calloc(1u, sizeof(StringStreamState));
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
    chunks = NULL;

    out_stream->get_schema = str_stream_get_schema;
    out_stream->get_next = str_stream_get_next;
    out_stream->get_last_error = stream_last_error_empty;
    out_stream->release = str_stream_release;
    out_stream->private_data = state;
    rc = 0;

cleanup:
    if (chunks) {
        for (size_t i = 0u; i < num_data_pages; ++i) {
            free(chunks[i].data);
            free(chunks[i].offsets);
            free(chunks[i].validity);
        }
        free(chunks);
    }
    free(data_pages);
    free(dict.raw);
    free(dict.starts);
    free(dict.lens);
    munmap(mapped, file_sz);
    return rc;
}
