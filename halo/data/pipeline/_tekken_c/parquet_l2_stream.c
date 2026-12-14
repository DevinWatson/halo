// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: L2-hot fused Parquet SNAPPY -> TokenChunk Arrow C Stream.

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

// ============================================================================
// Part 1: L2-Hot Fused Parquet SNAPPY -> TokenChunk Arrow C Stream
// ============================================================================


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
    const size_t* page_order;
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
        size_t ord_i = __atomic_fetch_add(&sh->next_page, 1u, __ATOMIC_RELAXED);
        if (ord_i >= sh->num_data_pages) break;
        size_t out_i = sh->page_order ? sh->page_order[ord_i] : ord_i;

        const PageMeta* pm = &sh->data_pages[out_i];
        const size_t need = (size_t)pm->uncomp_size;
        if (need > uncomp_cap) {
            uint8_t* np = (uint8_t*)realloc(uncomp, need + 64u);
            if (!np) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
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
            if (p + 4u > ulen) {
                __atomic_store_n(&sh->failed, 1, __ATOMIC_RELAXED);
                break;
            }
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
            if (!halo_pq_decode_rle_hybrid(uncomp + p, ulen - p, bw, non_null, &indices)) {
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
    size_t* page_order = NULL;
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
            if (!halo_pq_parse_page_header(buf, end, &pos, &pm)) goto cleanup;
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
                d->raw = (uint8_t*)malloc((size_t)pm.uncomp_size + 64u);
                d->starts = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
                d->lens = (uint32_t*)malloc((size_t)pm.num_values * sizeof(uint32_t));
                if (!d->raw || !d->starts || !d->lens) goto cleanup;
                size_t ulen = 0u;
                if (!halo_pq_snappy_decompress(buf + pm.data_off, (size_t)pm.comp_size,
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
    page_order = (size_t*)malloc(num_data_pages * sizeof(size_t));
    if (!chunks || !page_order) goto cleanup;
    for (size_t i = 0u; i < num_data_pages; ++i) page_order[i] = i;
    // LPT scheduling: insertion sort page indices by uncomp_size descending to minimize tail imbalance.
    for (size_t i = 1u; i < num_data_pages; ++i) {
        size_t key = page_order[i];
        int32_t kv = data_pages[key].uncomp_size;
        size_t j = i;
        while (j > 0u && data_pages[page_order[j - 1u]].uncomp_size < kv) {
            page_order[j] = page_order[j - 1u];
            --j;
        }
        page_order[j] = key;
    }

    FusedWorkerShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.file_buf = buf;
    sh.data_pages = data_pages;
    sh.page_order = page_order;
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
    out_stream->get_last_error = halo_pq_stream_last_error_empty;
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
    free(page_order);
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

