// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: BPE multi-token merge slow paths (compiled in parallel with tu_encode.c).

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#define HALO_BPE_IMPL 1
#include "tekken_bpe.h"
