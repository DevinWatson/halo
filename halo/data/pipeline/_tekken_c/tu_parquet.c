// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Parallel Snappy Parquet string column reader.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "parquet_snappy_reader.h"
#include "tekken_c_api.h"

int halo_tekken_read_parquet_snappy_string_column(
    const char* path,
    const char* col_name,
    int64_t start_off,
    int64_t comp_sz,
    int nullable,
    int n_threads,
    struct ArrowArrayStream* out_stream) {
    return halo_read_parquet_snappy_string_column_impl(
        path, col_name, start_off, comp_sz, nullable != 0, n_threads, out_stream);
}
