// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Internal shared declarations for split Parquet L2 streaming TUs.

#ifndef HALO_PARQUET_L2_INTERNAL_H
#define HALO_PARQUET_L2_INTERNAL_H

#include "parquet_l2_stream.h"

#define HALO_INT32_OFFSET_LIMIT 2147483647LL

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

typedef struct U32Buf {
    uint32_t* data;
    size_t len;
    size_t cap;
} U32Buf;

typedef struct RgDict {
    uint8_t* raw;
    size_t raw_len;
    uint32_t* starts;
    uint32_t* lens;
    size_t count;
} RgDict;

__attribute__((visibility("hidden")))
int halo_pq_snappy_decompress(
    const uint8_t* restrict src, size_t src_len, uint8_t* restrict dst, size_t dst_cap, size_t* out_len);

__attribute__((visibility("hidden")))
int halo_pq_parse_page_header(const uint8_t* p, size_t end, size_t* io_pos, PageMeta* out);

__attribute__((visibility("hidden")))
int halo_pq_decode_rle_hybrid(
    const uint8_t* src, size_t src_len, uint8_t bit_width, size_t nvals, U32Buf* out);

__attribute__((visibility("hidden")))
const char* halo_pq_stream_last_error_empty(struct ArrowArrayStream* s);

#endif  // HALO_PARQUET_L2_INTERNAL_H
