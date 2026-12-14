// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 ABI + Apache Arrow C Data / C Stream Interface for Halo's Tekken v15 engine.

#ifndef HALO_TEKKEN_C_API_H
#define HALO_TEKKEN_C_API_H

#include <stddef.h>
#include <stdint.h>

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

#define HALO_ARROW_INT32_OFFSET_LIMIT (((int64_t)1 << 31) - 1)

typedef struct HaloTekkenEngine HaloTekkenEngine;

typedef struct HaloRawArrowChunk {
    const uint8_t* data;
    size_t data_nbytes;
    const void* offsets;
    const uint8_t* validity;
    int64_t length;
    int64_t array_offset;
    int32_t is_large;
    int32_t _pad;
} HaloRawArrowChunk;

size_t halo_tekken_arrow_stream_size(void);

HaloTekkenEngine* halo_tekken_create_engine_from_json(
    const char* path,
    int include_specials,
    int require_v15,
    int n_threads,
    size_t* out_vocab_size);

void halo_tekken_destroy_engine(HaloTekkenEngine* eng);

int halo_tekken_encode_arrow_chunks_to_stream(
    const HaloTekkenEngine* eng,
    const HaloRawArrowChunk* chunks,
    size_t num_chunks,
    const int64_t* sel_ptr,
    int64_t num_selected,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    int64_t* out_kept,
    struct ArrowArrayStream* out_stream);

int halo_tekken_pack_flat_u32_to_stream(
    const uint32_t* flat_ptr,
    const int64_t* counts_ptr,
    size_t n_rows,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    size_t n_threads,
    size_t target_chunks,
    size_t* out_kept,
    struct ArrowArrayStream* out_stream);

int halo_tekken_encode_parquet_snappy_to_stream(
    const HaloTekkenEngine* eng,
    const char* path,
    const int64_t* rg_offsets,
    const int64_t* rg_comp_sizes,
    size_t num_row_groups,
    int nullable,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    int64_t* out_kept,
    struct ArrowArrayStream* out_stream);

int halo_tekken_read_parquet_snappy_string_column(
    const char* path,
    const char* col_name,
    int64_t start_off,
    int64_t comp_sz,
    int nullable,
    int n_threads,
    struct ArrowArrayStream* out_stream);

void halo_tekken_release_arrow_stream(struct ArrowArrayStream* stream);

#endif  // HALO_TEKKEN_C_API_H
