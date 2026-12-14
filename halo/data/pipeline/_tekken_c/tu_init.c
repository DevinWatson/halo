// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Tekken v15 16-pthread SIMD JSON tokenizer loader & engine lifecycle.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdlib.h>
#include <string.h>

#define HALO_BPE_BUILD_ONLY 1
#define HALO_SCANNER_BUILD 1
#define HALO_ARROW_TYPES_ONLY 1
#include "tekken_internal.h"

HaloTekkenEngine* halo_tekken_create_engine_from_json(
    const char* path,
    int include_specials,
    int require_v15,
    int n_threads,
    size_t* out_vocab_size) {
    if (!path) return NULL;
    HaloTekkenEngine* eng = (HaloTekkenEngine*)calloc(1, sizeof(HaloTekkenEngine));
    if (!eng) return NULL;

    TekkenSpecialTokens specials;
    memset(&specials, 0, sizeof(specials));
    int rc = tekken_vocab_parse_json_file(
        path,
        include_specials,
        require_v15,
        n_threads > 0 ? n_threads : 1,
        &eng->vocab,
        include_specials ? &specials : NULL);
    if (rc != 0) {
        tekken_specials_free(&specials);
        halo_tekken_destroy_engine(eng);
        return NULL;
    }

    eng->vocab_size = eng->vocab.total_vocab_entries;
    if (include_specials && specials.count > 0) {
        if (!halo_scanner_build(
                &eng->scanner, specials.bytes, specials.offs, specials.ids, specials.flags, specials.count)) {
            tekken_specials_free(&specials);
            halo_tekken_destroy_engine(eng);
            return NULL;
        }
        eng->has_specials = true;
    }
    tekken_specials_free(&specials);
    if (out_vocab_size) *out_vocab_size = eng->vocab_size;
    return eng;
}

void halo_tekken_destroy_engine(HaloTekkenEngine* eng) {
    if (!eng) return;
    tekken_vocab_free(&eng->vocab);
    halo_scanner_free(&eng->scanner);
    free(eng);
}
