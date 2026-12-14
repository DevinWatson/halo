// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 zero-copy Apache Arrow C Data / C Stream Interface bulk output builder.

#ifndef HALO_TEKKEN_ARROW_OUTPUT_H
#define HALO_TEKKEN_ARROW_OUTPUT_H

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tekken_c_api.h"

typedef struct {
    int32_t* ids;
    size_t ids_len;
    size_t ids_cap;
    int32_t* offsets;
    size_t offs_len;
    size_t offs_cap;
    int64_t* offsets64;
    size_t offs64_len;
} HaloTokenChunk;

static inline void halo_tc_init(HaloTokenChunk* tc) {
    memset(tc, 0, sizeof(*tc));
}

static inline void halo_tc_free(HaloTokenChunk* tc) {
    free(tc->ids);
    free(tc->offsets);
    free(tc->offsets64);
    memset(tc, 0, sizeof(*tc));
}

static inline size_t halo_tc_num_rows(const HaloTokenChunk* tc) {
    if (tc->offs64_len > 0u) return tc->offs64_len - 1u;
    return tc->offs_len > 0u ? tc->offs_len - 1u : 0u;
}

static inline bool halo_tc_reserve_ids(HaloTokenChunk* tc, size_t need) {
    if (need <= tc->ids_cap) return true;
    size_t ncap = tc->ids_cap ? tc->ids_cap : 1024u;
    while (ncap < need) ncap <<= 1u;
    int32_t* p = (int32_t*)realloc(tc->ids, ncap * sizeof(int32_t));
    if (!p) return false;
    tc->ids = p;
    tc->ids_cap = ncap;
    return true;
}

static inline bool halo_tc_push_id(HaloTokenChunk* tc, int32_t val) {
    if (tc->ids_len == tc->ids_cap && !halo_tc_reserve_ids(tc, tc->ids_len + 1u)) return false;
    tc->ids[tc->ids_len++] = val;
    return true;
}

static inline bool halo_tc_push_offset(HaloTokenChunk* tc, int32_t val) {
    if (tc->offs_len == tc->offs_cap) {
        size_t ncap = tc->offs_cap ? (tc->offs_cap << 1u) : 257u;
        int32_t* p = (int32_t*)realloc(tc->offsets, ncap * sizeof(int32_t));
        if (!p) return false;
        tc->offsets = p;
        tc->offs_cap = ncap;
    }
    tc->offsets[tc->offs_len++] = val;
    return true;
}

#ifndef HALO_ARROW_TYPES_ONLY
typedef struct {
    _Atomic int32_t refcount;
    size_t len;
    int8_t data[];
} HaloSharedOnes;

static HaloSharedOnes* halo_shared_ones_new(size_t n) {
    if (n == 0u) return NULL;
    HaloSharedOnes* s = (HaloSharedOnes*)malloc(sizeof(HaloSharedOnes) + n);
    if (!s) return NULL;
    atomic_init(&s->refcount, 1);
    s->len = n;
    memset(s->data, 1, n);
    return s;
}

static inline HaloSharedOnes* halo_shared_ones_retain(HaloSharedOnes* s) {
    if (s) atomic_fetch_add_explicit(&s->refcount, 1, memory_order_relaxed);
    return s;
}

static inline void halo_shared_ones_release(HaloSharedOnes* s) {
    if (s && atomic_fetch_sub_explicit(&s->refcount, 1, memory_order_acq_rel) == 1) {
        free(s);
    }
}

typedef struct {
    struct ArrowSchema item_storage;
    struct ArrowSchema* item_ptr;
} HaloOwnedListSchemaChild;

typedef struct {
    struct ArrowSchema child_storage[2];
    struct ArrowSchema* child_ptrs[2];
} HaloOwnedSchemaChildren;

static void halo_release_leaf_schema(struct ArrowSchema* s) {
    if (s && s->release) s->release = NULL;
}

static void halo_release_list_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children && s->n_children == 1 && s->children[0] && s->children[0]->release) {
        s->children[0]->release(s->children[0]);
    }
    free(s->private_data);
    s->private_data = NULL;
    s->children = NULL;
    s->n_children = 0;
    s->release = NULL;
}

static void halo_release_struct_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children) {
        for (int64_t i = 0; i < s->n_children; ++i) {
            if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
        }
    }
    free(s->private_data);
    s->private_data = NULL;
    s->children = NULL;
    s->n_children = 0;
    s->release = NULL;
}

static int halo_init_list_field_schema(
    struct ArrowSchema* out, const char* col_name, const char* item_format, bool large_list) {
    HaloOwnedListSchemaChild* holder = (HaloOwnedListSchemaChild*)calloc(1, sizeof(HaloOwnedListSchemaChild));
    if (!holder) return ENOMEM;
    holder->item_storage.format = item_format;
    holder->item_storage.name = "item";
    holder->item_storage.flags = ARROW_FLAG_NULLABLE;
    holder->item_storage.release = halo_release_leaf_schema;
    holder->item_ptr = &holder->item_storage;

    memset(out, 0, sizeof(*out));
    out->format = large_list ? "+L" : "+l";
    out->name = col_name;
    out->flags = ARROW_FLAG_NULLABLE;
    out->n_children = 1;
    out->children = &holder->item_ptr;
    out->release = halo_release_list_schema;
    out->private_data = holder;
    return 0;
}

static int halo_init_tokenized_struct_schema(struct ArrowSchema* out, bool large_list) {
    HaloOwnedSchemaChildren* holder = (HaloOwnedSchemaChildren*)calloc(1, sizeof(HaloOwnedSchemaChildren));
    if (!holder) return ENOMEM;
    if (halo_init_list_field_schema(&holder->child_storage[0], "input_ids", "i", large_list) != 0) {
        free(holder);
        return ENOMEM;
    }
    if (halo_init_list_field_schema(&holder->child_storage[1], "attention_mask", "c", large_list) != 0) {
        holder->child_storage[0].release(&holder->child_storage[0]);
        free(holder);
        return ENOMEM;
    }
    holder->child_ptrs[0] = &holder->child_storage[0];
    holder->child_ptrs[1] = &holder->child_storage[1];

    memset(out, 0, sizeof(*out));
    out->format = "+s";
    out->name = "";
    out->n_children = 2;
    out->children = holder->child_ptrs;
    out->release = halo_release_struct_schema;
    out->private_data = holder;
    return 0;
}

typedef struct {
    HaloTokenChunk chunk;
    HaloSharedOnes* shared_ones;
    struct ArrowArray col_arrays[2];
    struct ArrowArray* col_ptrs[2];
    struct ArrowArray leaf_arrays[2];
    struct ArrowArray* leaf_ptrs[2];
    const void* struct_buffers[1];
    const void* ids_list_buffers[2];
    const void* mask_list_buffers[2];
    const void* ids_leaf_buffers[2];
    const void* mask_leaf_buffers[2];
} HaloExportedBatchHolder;

static void halo_release_noop_child_array(struct ArrowArray* a) {
    if (a && a->release) a->release = NULL;
}

static void halo_release_list_child_array(struct ArrowArray* a) {
    if (!a || !a->release) return;
    if (a->children && a->n_children == 1 && a->children[0] && a->children[0]->release) {
        a->children[0]->release(a->children[0]);
    }
    a->release = NULL;
}

static void halo_release_batch_struct_array(struct ArrowArray* a) {
    if (!a || !a->release) return;
    if (a->children) {
        for (int64_t i = 0; i < a->n_children; ++i) {
            if (a->children[i] && a->children[i]->release) a->children[i]->release(a->children[i]);
        }
    }
    HaloExportedBatchHolder* h = (HaloExportedBatchHolder*)a->private_data;
    if (h) {
        halo_tc_free(&h->chunk);
        halo_shared_ones_release(h->shared_ones);
        free(h);
    }
    a->private_data = NULL;
    a->children = NULL;
    a->buffers = NULL;
    a->n_children = 0;
    a->n_buffers = 0;
    a->release = NULL;
}

static int halo_build_batch_array(
    HaloTokenChunk* chunk_in, HaloSharedOnes* shared_ones, bool large_list, struct ArrowArray* out) {
    HaloExportedBatchHolder* h = (HaloExportedBatchHolder*)calloc(1, sizeof(HaloExportedBatchHolder));
    if (!h) return ENOMEM;
    h->chunk = *chunk_in;
    memset(chunk_in, 0, sizeof(*chunk_in));
    h->shared_ones = halo_shared_ones_retain(shared_ones);

    if (large_list && h->chunk.offs64_len == 0u && h->chunk.offs_len > 0u) {
        h->chunk.offsets64 = (int64_t*)malloc(h->chunk.offs_len * sizeof(int64_t));
        if (!h->chunk.offsets64) {
            halo_tc_free(&h->chunk);
            halo_shared_ones_release(h->shared_ones);
            free(h);
            return ENOMEM;
        }
        for (size_t i = 0; i < h->chunk.offs_len; ++i) h->chunk.offsets64[i] = (int64_t)h->chunk.offsets[i];
        h->chunk.offs64_len = h->chunk.offs_len;
        free(h->chunk.offsets);
        h->chunk.offsets = NULL;
        h->chunk.offs_len = 0;
        h->chunk.offs_cap = 0;
    }

    int64_t n_rows = (int64_t)halo_tc_num_rows(&h->chunk);
    int64_t n_tokens = (int64_t)h->chunk.ids_len;
    if (n_rows == 0) {
        if (large_list && h->chunk.offs64_len == 0u) {
            h->chunk.offsets64 = (int64_t*)calloc(1, sizeof(int64_t));
            if (!h->chunk.offsets64) {
                halo_tc_free(&h->chunk);
                halo_shared_ones_release(h->shared_ones);
                free(h);
                return ENOMEM;
            }
            h->chunk.offs64_len = 1u;
        } else if (!large_list && h->chunk.offs_len == 0u) {
            if (!halo_tc_push_offset(&h->chunk, 0)) {
                halo_tc_free(&h->chunk);
                halo_shared_ones_release(h->shared_ones);
                free(h);
                return ENOMEM;
            }
        }
    }

    const void* offs_ptr = large_list ? (const void*)h->chunk.offsets64 : (const void*)h->chunk.offsets;
    const void* ids_ptr = (const void*)h->chunk.ids;
    const void* ones_ptr = (n_tokens > 0 && h->shared_ones) ? (const void*)h->shared_ones->data : NULL;

    h->ids_leaf_buffers[0] = NULL;
    h->ids_leaf_buffers[1] = ids_ptr;
    h->leaf_arrays[0].length = n_tokens;
    h->leaf_arrays[0].n_buffers = 2;
    h->leaf_arrays[0].buffers = h->ids_leaf_buffers;
    h->leaf_arrays[0].release = halo_release_noop_child_array;
    h->leaf_ptrs[0] = &h->leaf_arrays[0];

    h->mask_leaf_buffers[0] = NULL;
    h->mask_leaf_buffers[1] = ones_ptr;
    h->leaf_arrays[1].length = n_tokens;
    h->leaf_arrays[1].n_buffers = 2;
    h->leaf_arrays[1].buffers = h->mask_leaf_buffers;
    h->leaf_arrays[1].release = halo_release_noop_child_array;
    h->leaf_ptrs[1] = &h->leaf_arrays[1];

    h->ids_list_buffers[0] = NULL;
    h->ids_list_buffers[1] = offs_ptr;
    h->col_arrays[0].length = n_rows;
    h->col_arrays[0].n_buffers = 2;
    h->col_arrays[0].n_children = 1;
    h->col_arrays[0].buffers = h->ids_list_buffers;
    h->col_arrays[0].children = &h->leaf_ptrs[0];
    h->col_arrays[0].release = halo_release_list_child_array;
    h->col_ptrs[0] = &h->col_arrays[0];

    h->mask_list_buffers[0] = NULL;
    h->mask_list_buffers[1] = offs_ptr;
    h->col_arrays[1].length = n_rows;
    h->col_arrays[1].n_buffers = 2;
    h->col_arrays[1].n_children = 1;
    h->col_arrays[1].buffers = h->mask_list_buffers;
    h->col_arrays[1].children = &h->leaf_ptrs[1];
    h->col_arrays[1].release = halo_release_list_child_array;
    h->col_ptrs[1] = &h->col_arrays[1];

    h->struct_buffers[0] = NULL;
    memset(out, 0, sizeof(*out));
    out->length = n_rows;
    out->n_buffers = 1;
    out->n_children = 2;
    out->buffers = h->struct_buffers;
    out->children = h->col_ptrs;
    out->release = halo_release_batch_struct_array;
    out->private_data = h;
    return 0;
}

typedef struct {
    HaloTokenChunk* chunks;
    size_t num_chunks;
    HaloSharedOnes* shared_ones;
    size_t cursor;
    bool large_list;
    const char* last_error;
} HaloTokenStreamState;

static int halo_stream_get_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    HaloTokenStreamState* st = (HaloTokenStreamState*)stream->private_data;
    if (!st) return EINVAL;
    int rc = halo_init_tokenized_struct_schema(out, st->large_list);
    if (rc != 0) st->last_error = "out of memory allocating ArrowSchema";
    return rc;
}

static int halo_stream_get_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    HaloTokenStreamState* st = (HaloTokenStreamState*)stream->private_data;
    if (!st) return EINVAL;
    while (st->cursor < st->num_chunks && halo_tc_num_rows(&st->chunks[st->cursor]) == 0u) ++st->cursor;
    if (st->cursor >= st->num_chunks) {
        memset(out, 0, sizeof(*out));
        out->release = NULL;
        return 0;
    }
    int rc = halo_build_batch_array(&st->chunks[st->cursor++], st->shared_ones, st->large_list, out);
    if (rc != 0) st->last_error = "out of memory allocating ArrowArray batch";
    return rc;
}

static const char* halo_stream_get_last_error(struct ArrowArrayStream* stream) {
    HaloTokenStreamState* st = (HaloTokenStreamState*)stream->private_data;
    return st ? st->last_error : NULL;
}

static void halo_stream_release(struct ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    HaloTokenStreamState* st = (HaloTokenStreamState*)stream->private_data;
    if (st) {
        for (size_t i = st->cursor; i < st->num_chunks; ++i) halo_tc_free(&st->chunks[i]);
        free(st->chunks);
        halo_shared_ones_release(st->shared_ones);
        free(st);
    }
    stream->private_data = NULL;
    stream->release = NULL;
}

static int halo_export_token_chunks_to_stream(
    HaloTokenChunk* chunks, size_t num_chunks, struct ArrowArrayStream* out_stream) {
    if (!out_stream) {
        for (size_t i = 0; i < num_chunks; ++i) halo_tc_free(&chunks[i]);
        free(chunks);
        return EINVAL;
    }
    HaloTokenStreamState* st = (HaloTokenStreamState*)calloc(1, sizeof(HaloTokenStreamState));
    if (!st) {
        for (size_t i = 0; i < num_chunks; ++i) halo_tc_free(&chunks[i]);
        free(chunks);
        memset(out_stream, 0, sizeof(*out_stream));
        return ENOMEM;
    }
    st->chunks = chunks;
    st->num_chunks = num_chunks;
    size_t max_tokens = 0;
    bool large_list = false;
    for (size_t i = 0; i < num_chunks; ++i) {
        size_t nt = chunks[i].ids_len;
        if (nt > max_tokens) max_tokens = nt;
        if (chunks[i].offs64_len > 0u || (int64_t)nt > HALO_ARROW_INT32_OFFSET_LIMIT) large_list = true;
    }
    st->large_list = large_list;
    if (max_tokens > 0u) {
        st->shared_ones = halo_shared_ones_new(max_tokens);
        if (!st->shared_ones) {
            for (size_t i = 0; i < num_chunks; ++i) halo_tc_free(&chunks[i]);
            free(chunks);
            free(st);
            memset(out_stream, 0, sizeof(*out_stream));
            return ENOMEM;
        }
    }
    out_stream->get_schema = halo_stream_get_schema;
    out_stream->get_next = halo_stream_get_next;
    out_stream->get_last_error = halo_stream_get_last_error;
    out_stream->release = halo_stream_release;
    out_stream->private_data = st;
    return 0;
}

typedef struct {
    const uint32_t* flat_u32;
    const int64_t* in_offs;
    const size_t* kept_rows;
    const int64_t* kept_eff_lens;
    size_t n_kept;
    size_t rows_per_chunk;
    size_t active_chunks;
    size_t n_workers;
    int32_t eos_id;
    bool add_eos;
    HaloTokenChunk* chunks;
    _Atomic int failed;
} HaloPackShared;

typedef struct {
    HaloPackShared* sh;
    size_t wid;
} HaloPackArg;

static void* halo_pack_worker(void* arg) {
    HaloPackArg* pa = (HaloPackArg*)arg;
    HaloPackShared* sh = pa->sh;
    for (size_t c_idx = pa->wid; c_idx < sh->active_chunks; c_idx += sh->n_workers) {
        if (atomic_load_explicit(&sh->failed, memory_order_relaxed)) return NULL;
        size_t k0 = c_idx * sh->rows_per_chunk;
        if (k0 >= sh->n_kept) continue;
        size_t k1 = k0 + sh->rows_per_chunk;
        if (k1 > sh->n_kept) k1 = sh->n_kept;
        size_t nr = k1 - k0;

        int64_t chunk_tokens = 0;
        for (size_t k = k0; k < k1; ++k) chunk_tokens += sh->kept_eff_lens[k] + (sh->add_eos ? 1 : 0);

        HaloTokenChunk c;
        halo_tc_init(&c);
        if (chunk_tokens > 0) {
            c.ids = (int32_t*)malloc((size_t)chunk_tokens * sizeof(int32_t));
            if (!c.ids) {
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                return NULL;
            }
            c.ids_len = (size_t)chunk_tokens;
            c.ids_cap = (size_t)chunk_tokens;
        }
        bool use_large = chunk_tokens > HALO_ARROW_INT32_OFFSET_LIMIT;
        if (use_large) {
            c.offsets64 = (int64_t*)malloc((nr + 1u) * sizeof(int64_t));
            if (!c.offsets64) {
                halo_tc_free(&c);
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                return NULL;
            }
            c.offs64_len = nr + 1u;
            c.offsets64[0] = 0;
        } else {
            c.offsets = (int32_t*)malloc((nr + 1u) * sizeof(int32_t));
            if (!c.offsets) {
                halo_tc_free(&c);
                atomic_store_explicit(&sh->failed, 1, memory_order_relaxed);
                return NULL;
            }
            c.offs_len = nr + 1u;
            c.offs_cap = nr + 1u;
            c.offsets[0] = 0;
        }

        int64_t pos = 0;
        for (size_t i = 0; i < nr; ++i) {
            size_t r = sh->kept_rows[k0 + i];
            int64_t src_off = sh->in_offs[r];
            int64_t eff = sh->kept_eff_lens[k0 + i];
            if (eff > 0) {
                memcpy(c.ids + pos, sh->flat_u32 + src_off, (size_t)eff * sizeof(int32_t));
                pos += eff;
            }
            if (sh->add_eos) c.ids[pos++] = sh->eos_id;
            if (use_large) c.offsets64[i + 1u] = pos;
            else c.offsets[i + 1u] = (int32_t)pos;
        }
        sh->chunks[c_idx] = c;
    }
    return NULL;
}

static int halo_pack_flat_u32_to_arrow_stream(
    const uint32_t* flat_u32,
    const int64_t* counts_i64,
    size_t n_rows,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    size_t n_threads,
    size_t target_chunks,
    size_t* out_n_kept,
    struct ArrowArrayStream* out_stream) {
    if (!out_stream || !out_n_kept) return EINVAL;
    *out_n_kept = 0;
    if (n_rows == 0u) return halo_export_token_chunks_to_stream(NULL, 0u, out_stream);

    int64_t* in_offs = (int64_t*)malloc((n_rows + 1u) * sizeof(int64_t));
    size_t* kept_rows = (size_t*)malloc(n_rows * sizeof(size_t));
    int64_t* kept_eff = (int64_t*)malloc(n_rows * sizeof(int64_t));
    if (!in_offs || !kept_rows || !kept_eff) {
        free(in_offs);
        free(kept_rows);
        free(kept_eff);
        return ENOMEM;
    }

    int64_t in_pos = 0;
    size_t n_kept = 0;
    for (size_t r = 0; r < n_rows; ++r) {
        int64_t cnt = counts_i64[r];
        in_offs[r] = in_pos;
        in_pos += cnt;
        int64_t eff = (cap >= 0 && cnt > cap) ? cap : cnt;
        if (eff + (add_eos ? 1 : 0) > 0) {
            kept_rows[n_kept] = r;
            kept_eff[n_kept] = eff;
            ++n_kept;
        }
    }
    in_offs[n_rows] = in_pos;
    *out_n_kept = n_kept;
    if (n_kept == 0u) {
        free(in_offs);
        free(kept_rows);
        free(kept_eff);
        return halo_export_token_chunks_to_stream(NULL, 0u, out_stream);
    }

    size_t threads = n_threads > 0u ? n_threads : 1u;
    size_t want_chunks = threads > target_chunks ? threads : target_chunks;
    if (want_chunks > n_kept) want_chunks = n_kept;
    if (want_chunks == 0u) want_chunks = 1u;
    size_t rows_per_chunk = (n_kept + want_chunks - 1u) / want_chunks;
    size_t active_chunks = (n_kept + rows_per_chunk - 1u) / rows_per_chunk;

    HaloTokenChunk* chunks = (HaloTokenChunk*)calloc(active_chunks, sizeof(HaloTokenChunk));
    if (!chunks) {
        free(in_offs);
        free(kept_rows);
        free(kept_eff);
        return ENOMEM;
    }

    size_t n_workers = threads < active_chunks ? threads : active_chunks;
    HaloPackShared sh = {
        flat_u32, in_offs, kept_rows, kept_eff, n_kept, rows_per_chunk, active_chunks, n_workers, eos_id, add_eos,
        chunks, 0,
    };
    atomic_init(&sh.failed, 0);

    if (n_workers <= 1u) {
        HaloPackArg a0 = {&sh, 0u};
        halo_pack_worker(&a0);
    } else {
        pthread_t* ths = (pthread_t*)malloc((n_workers - 1u) * sizeof(pthread_t));
        HaloPackArg* args = (HaloPackArg*)malloc(n_workers * sizeof(HaloPackArg));
        if (!ths || !args) {
            free(ths);
            free(args);
            for (size_t i = 0; i < active_chunks; ++i) halo_tc_free(&chunks[i]);
            free(chunks);
            free(in_offs);
            free(kept_rows);
            free(kept_eff);
            return ENOMEM;
        }
        size_t spawned = 0;
        for (size_t w = 1u; w < n_workers; ++w) {
            args[w].sh = &sh;
            args[w].wid = w;
            if (pthread_create(&ths[spawned], NULL, halo_pack_worker, &args[w]) == 0) ++spawned;
        }
        args[0].sh = &sh;
        args[0].wid = 0u;
        halo_pack_worker(&args[0]);
        for (size_t i = 0; i < spawned; ++i) pthread_join(ths[i], NULL);
        free(ths);
        free(args);
    }

    free(in_offs);
    free(kept_rows);
    free(kept_eff);

    if (atomic_load(&sh.failed)) {
        for (size_t i = 0; i < active_chunks; ++i) halo_tc_free(&chunks[i]);
        free(chunks);
        return ENOMEM;
    }
    return halo_export_token_chunks_to_stream(chunks, active_chunks, out_stream);
}
#endif  // !HALO_ARROW_TYPES_ONLY

#endif  // HALO_TEKKEN_ARROW_OUTPUT_H
