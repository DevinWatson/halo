// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Pure-C11 L2-hot fused Parquet-Snappy-to-TokenChunk Arrow C Stream pipeline
// and parallel Snappy Parquet string-column reader (zero C++ STL, zero <Python.h>).

#ifndef HALO_TEKKEN_C11_PARQUET_L2_STREAM_H
#define HALO_TEKKEN_C11_PARQUET_L2_STREAM_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

#endif  // ARROW_C_DATA_INTERFACE

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};

#endif  // ARROW_C_STREAM_INTERFACE

typedef struct HaloInt32Buf {
    int32_t* data;
    size_t len;
    size_t cap;
} HaloInt32Buf;

static inline int halo_i32buf_reserve(HaloInt32Buf* b, size_t need) {
    if (need <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 256u;
    while (nc < need) {
        if (nc > (SIZE_MAX / sizeof(int32_t)) >> 1u) return 0;
        nc <<= 1u;
    }
    int32_t* p = (int32_t*)realloc(b->data, nc * sizeof(int32_t));
    if (!p) return 0;
    b->data = p;
    b->cap = nc;
    return 1;
}

static inline int halo_i32buf_push(HaloInt32Buf* b, int32_t v) {
    if (b->len == b->cap && !halo_i32buf_reserve(b, b->len + 1u)) return 0;
    b->data[b->len++] = v;
    return 1;
}

typedef void* (*HaloThreadWsCreateFn)(const void* engine_ctx);
typedef void (*HaloThreadWsDestroyFn)(void* thread_ws);

// Encodes one non-empty UTF-8 row `[text_ptr, text_ptr + text_len)` directly into `out_ids`.
// Must return 0 on success, non-zero on OOM/error.
typedef int (*HaloEncodeRowFn)(
    const void* engine_ctx,
    void* thread_ws,
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* slab_end,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    HaloInt32Buf* out_ids);

// L2-hot zero-pass fused Parquet SNAPPY page decode -> row encoder -> Arrow C Stream.
// Decodes each ~1MB Parquet page into a thread-local L2-hot buffer, encodes all rows
// in-place before evicting from L2, and exports `(input_ids, attention_mask)` zero-copy.
// Returns 0 on success, non-zero on unsupported page type/encoding (caller falls back).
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
    struct ArrowArrayStream* out_stream);

// Pure-C11 parallel SNAPPY Parquet string-column reader -> Arrow C Stream (fallback materializer).
// Returns 0 on success, non-zero on unsupported page type/encoding.
int halo_parquet_snappy_read_string_column(
    const char* path,
    const char* col_name,
    int64_t start_offset,
    int64_t total_comp_size,
    int nullable,
    int n_threads,
    struct ArrowArrayStream* out_stream);

#ifdef __cplusplus
}
#endif

#endif  // HALO_TEKKEN_C11_PARQUET_L2_STREAM_H
