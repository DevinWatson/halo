// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Arrow C-Stream output builder & flat u32 packer.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "halo_arrow_output.h"
#include "tekken_c_api.h"

size_t halo_tekken_arrow_stream_size(void) {
    return sizeof(struct ArrowArrayStream);
}

__attribute__((visibility("hidden")))
int halo_internal_export_token_chunks(
    HaloTokenChunk* chunks,
    size_t num_chunks,
    struct ArrowArrayStream* out_stream) {
    return halo_export_token_chunks_to_stream(chunks, num_chunks, out_stream);
}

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
    struct ArrowArrayStream* out_stream) {
    return halo_pack_flat_u32_to_arrow_stream(
        flat_ptr, counts_ptr, n_rows, cap, eos_id, add_eos != 0, n_threads, target_chunks, out_kept, out_stream);
}

void halo_tekken_release_arrow_stream(struct ArrowArrayStream* stream) {
    if (stream != NULL && stream->release != NULL) {
        stream->release(stream);
    }
}
