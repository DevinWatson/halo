#pragma once

#include "arrow_scanner.hpp"
#include "tekken_bpe.hpp"
#include "tekken_engine_api.hpp"

namespace halo_engine_api {

struct TekkenEngine {
    halo_tekken::TekkenVocab vocab;
    halo::tok::SpecialTokenScanner scanner;
    bool has_specials = false;
    size_t vocab_size = 0;
};

}  // namespace halo_engine_api
