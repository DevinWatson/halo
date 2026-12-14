// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Parallel SNAPPY Parquet string-column reader (fallback).

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "parquet_l2_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void release_leaf_schema(struct ArrowSchema* s) {
    if (s) s->release = NULL;
}

static void release_noop_array(struct ArrowArray* a) {
    if (a) a->release = NULL;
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
            uint8_t* np = (uint8_t*)realloc(uncomp, need + 64u);
            if (!np) { __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED); break; }
            uncomp = np;
            uncomp_cap = need;
        }
        size_t ulen = 0u;
        if (!halo_pq_snappy_decompress(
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
                !halo_pq_decode_rle_hybrid(uncomp + p, def_len, 1u, (size_t)nvals, &defs)) {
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
            if (!halo_pq_decode_rle_hybrid(uncomp + p, ulen - p, bw, non_null, &indices)) {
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
        if (!halo_pq_parse_page_header(buf, end, &pos, &pm)) goto cleanup;
        if (pm.comp_size < 0 || pm.uncomp_size < 0 || pos + (size_t)pm.comp_size > end) goto cleanup;
        pm.data_off = pos;
        pos += (size_t)pm.comp_size;
        if (pm.type == 2) {
            if (has_dict || pm.encoding != 0) goto cleanup;
            has_dict = 1;
            dict.raw = (uint8_t*)malloc((size_t)pm.uncomp_size + 64u);
            dict.starts = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
            dict.lens = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
            if (!dict.raw || !dict.starts || !dict.lens) goto cleanup;
            size_t ulen = 0u;
            if (!halo_pq_snappy_decompress(buf + pm.data_off, (size_t)pm.comp_size,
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
    out_stream->get_last_error = halo_pq_stream_last_error_empty;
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
