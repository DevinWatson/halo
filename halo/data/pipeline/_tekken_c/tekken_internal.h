// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Internal shared declarations across freestanding C11 translation units.

#ifndef HALO_TEKKEN_INTERNAL_H
#define HALO_TEKKEN_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "arrow_scanner.h"
#include "halo_arrow_output.h"
#include "tekken_bpe.h"
#include "tekken_c_api.h"

struct HaloTekkenEngine {
    HaloTekkenVocab vocab;
    HaloSpecialTokenScanner scanner;
    bool has_specials;
    size_t vocab_size;
};

__attribute__((visibility("hidden")))
int halo_internal_export_token_chunks(
    HaloTokenChunk* chunks,
    size_t num_chunks,
    struct ArrowArrayStream* out_stream);

#endif  // HALO_TEKKEN_INTERNAL_H
