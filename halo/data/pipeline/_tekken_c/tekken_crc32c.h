// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Hardware CRC32C (_mm_crc32_u64 / _mm_crc32_u8) with portable C11 software fallback
// and ASan/UBSan-clean 1..8-byte little-endian loads.

#ifndef HALO_TEKKEN_C11_CRC32C_H
#define HALO_TEKKEN_C11_CRC32C_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#define HALO_HAVE_HW_CRC32C 1
#else
#define HALO_HAVE_HW_CRC32C 0
#endif

static inline uint64_t tekken_load_u64_safe(const uint8_t* p, size_t len) {
    if (len >= 4u) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        memcpy(&lo, p, 4u);
        memcpy(&hi, p + len - 4u, 4u);
        return (uint64_t)lo | ((uint64_t)hi << ((len - 4u) * 8u));
    }
    if (len >= 2u) {
        uint16_t lo = 0;
        memcpy(&lo, p, 2u);
        uint64_t v = (uint64_t)lo;
        if (len == 3u) {
            v |= (uint64_t)p[2] << 16u;
        }
        return v;
    }
    return len == 1u ? (uint64_t)p[0] : 0ULL;
}

#if !HALO_HAVE_HW_CRC32C
static inline uint32_t tekken_sw_crc32c_u8(uint32_t crc, uint8_t b) {
    crc ^= (uint32_t)b;
    for (int i = 0; i < 8; ++i) {
        uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
        crc = (crc >> 1u) ^ (0x82F63B78u & mask);
    }
    return crc;
}

static inline uint64_t tekken_sw_crc32c_u64(uint64_t crc, uint64_t v) {
    uint32_t c = (uint32_t)crc;
    for (int i = 0; i < 8; ++i) {
        c = tekken_sw_crc32c_u8(c, (uint8_t)(v & 0xFFu));
        v >>= 8u;
    }
    return (uint64_t)c;
}
#endif

static inline uint64_t tekken_crc32c_step64(uint64_t crc, uint64_t v) {
#if HALO_HAVE_HW_CRC32C
    return (uint64_t)__builtin_ia32_crc32di(crc, v);
#else
    return tekken_sw_crc32c_u64(crc, v);
#endif
}

static inline uint32_t tekken_crc32c_step8(uint32_t crc, uint8_t b) {
#if HALO_HAVE_HW_CRC32C
    return __builtin_ia32_crc32qi(crc, b);
#else
    return tekken_sw_crc32c_u8(crc, b);
#endif
}

// 1-cycle hardware CRC32C hash for short tokens (3..8 bytes) packed into uint64_t.
// Combines two independent CRC32C seeds into a full 64-bit hash to minimize collisions.
static inline uint64_t tekken_crc32c_u64_len(uint64_t w, uint32_t len) {
    uint64_t h1 = tekken_crc32c_step64(0x9E3779B9u ^ len, w);
    uint64_t h2 = tekken_crc32c_step64(0x2D358DCCu ^ (len * 0x85EBCA6Bu), w ^ (h1 << 32u));
    return (h1 & 0xFFFFFFFFULL) | (h2 << 32u);
}

// Hardware CRC32C 64-bit hash for arbitrary byte slices (len > 8).
static inline uint64_t tekken_crc32c_bytes(const uint8_t* p, size_t len) {
    uint64_t h1 = 0x2D358DCCULL ^ (uint64_t)len;
    uint64_t h2 = 0x9E3779B9ULL ^ ((uint64_t)len * 0x85EBCA6BULL);
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t w = 0;
        memcpy(&w, p + i, 8u);
        h1 = tekken_crc32c_step64(h1, w);
        h2 = tekken_crc32c_step64(h2, w ^ 0xA0761D6478BD642FULL);
        i += 8u;
    }
    uint32_t c1 = (uint32_t)h1;
    uint32_t c2 = (uint32_t)h2;
    while (i < len) {
        c1 = tekken_crc32c_step8(c1, p[i]);
        c2 = tekken_crc32c_step8(c2, (uint8_t)(p[i] ^ 0x5Au));
        ++i;
    }
    c1 = (uint32_t)tekken_crc32c_step64((uint64_t)c1, (uint64_t)len);
    c2 = (uint32_t)tekken_crc32c_step64((uint64_t)c2, ((uint64_t)c1 << 32u) | (uint64_t)len);
    return (uint64_t)c1 | ((uint64_t)c2 << 32u);
}

#endif  // HALO_TEKKEN_C11_CRC32C_H
