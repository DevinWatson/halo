#pragma once

#include <cstddef>
#include <cstdint>

struct ArrowArrayStream;

namespace halo_engine_api {

struct TekkenEngine;

struct RawArrowChunk {
    const uint8_t* data;
    size_t data_nbytes;
    const void* offsets;
    const uint8_t* validity;
    int64_t length;
    int64_t array_offset;
    int32_t is_large;
};

TekkenEngine* create_engine_from_json(
    const char* path, bool include_specials, bool require_v15, size_t* out_vocab_size);
void destroy_engine(TekkenEngine* eng);

int encode_arrow_chunks_to_stream(
    const TekkenEngine* eng,
    const RawArrowChunk* chunks,
    size_t num_chunks,
    const int64_t* sel_ptr,
    int64_t num_selected,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    int n_threads,
    int64_t* out_kept,
    ArrowArrayStream* out_stream);

int pack_flat_u32_to_stream(
    const uint32_t* flat_ptr,
    const int64_t* counts_ptr,
    size_t n_rows,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    size_t n_threads,
    size_t target_chunks,
    size_t* out_kept,
    ArrowArrayStream* out_stream);

int read_parquet_snappy_string_column(
    const char* path,
    const char* col_name,
    int64_t start_off,
    int64_t comp_sz,
    bool nullable,
    int n_threads,
    ArrowArrayStream* out_stream);

void release_arrow_stream(ArrowArrayStream* stream);

}  // namespace halo_engine_api
