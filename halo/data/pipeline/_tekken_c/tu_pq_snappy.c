// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Pure-C11 L2-hot fused Parquet-Snappy-to-TokenChunk Arrow C Stream pipeline
// and parallel Snappy Parquet string-column reader.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "parquet_l2_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>


// Fast bounds-checked Snappy raw block decompressor with 16-byte wild-copy fast path.
// Caller must allocate at least `dst_cap + 32u` bytes in `dst` so wild copies never write OOB.
__attribute__((visibility("hidden")))
int halo_pq_snappy_decompress(
    const uint8_t* restrict src, size_t src_len, uint8_t* restrict dst, size_t dst_cap, size_t* out_len) {
    size_t pos = 0u;
    uint32_t ulen = 0u;
    uint32_t shift = 0u;
    while (pos < src_len && shift < 35u) {
        uint8_t b = src[pos++];
        ulen |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) break;
        shift += 7u;
    }
    if (ulen > dst_cap) return 0;
    size_t op = 0u;
    const size_t src_fast_end = (src_len > 24u) ? (src_len - 24u) : 0u;
    const size_t dst_fast_end = (ulen > 32u) ? (ulen - 32u) : 0u;

    while (pos < src_fast_end && op < dst_fast_end) {
        uint8_t tag = src[pos++];
        uint8_t kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = (uint32_t)(tag >> 2u);
            if (len < 16u) {
                ++len;
                memcpy(dst + op, src + pos, 16u);
                pos += len;
                op += len;
                continue;
            }
            if (len < 60u) {
                ++len;
            } else {
                uint32_t extra = len - 59u;
                uint32_t raw = 0u;
                memcpy(&raw, src + pos, 4u);
                pos += extra;
                len = (raw & (extra == 4u ? 0xFFFFFFFFu : ((1u << (extra * 8u)) - 1u))) + 1u;
            }
            if (pos + len > src_len || op + len > ulen) return 0;
            memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            uint32_t len = 0u;
            uint32_t off = 0u;
            if (kind == 1u) {
                len = (uint32_t)((tag >> 2u) & 0x07u) + 4u;
                off = ((uint32_t)(tag & 0xE0u) << 3u) | (uint32_t)src[pos++];
            } else if (kind == 2u) {
                uint16_t off16 = 0u;
                memcpy(&off16, src + pos, 2u);
                pos += 2u;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)off16;
            } else {
                memcpy(&off, src + pos, 4u);
                pos += 4u;
                len = (uint32_t)(tag >> 2u) + 1u;
            }
            if (off == 0u || off > op || op + len > ulen) return 0;
            if (off >= 16u && len <= 16u) {
                memcpy(dst + op, dst + op - off, 16u);
                op += len;
            } else if (off >= 16u) {
                const uint8_t* sp = dst + op - off;
                uint8_t* dp = dst + op;
                size_t rem = len;
                while (rem > 16u) {
                    memcpy(dp, sp, 16u);
                    dp += 16u;
                    sp += 16u;
                    rem -= 16u;
                }
                memcpy(dp, sp, 16u);
                op += len;
            } else if (off >= 8u) {
                const uint8_t* sp = dst + op - off;
                uint8_t* dp = dst + op;
                size_t rem = len;
                while (rem > 8u) {
                    memcpy(dp, sp, 8u);
                    dp += 8u;
                    sp += 8u;
                    rem -= 8u;
                }
                memcpy(dp, sp, 8u);
                op += len;
            } else {
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            }
        }
    }

    while (pos < src_len) {
        uint8_t tag = src[pos++];
        uint8_t kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = (uint32_t)(tag >> 2u);
            if (len < 60u) {
                len += 1u;
            } else {
                uint32_t extra = len - 59u;
                if (pos + extra > src_len) return 0;
                len = 0u;
                for (uint32_t i = 0u; i < extra; ++i) {
                    len |= (uint32_t)src[pos++] << (i * 8u);
                }
                len += 1u;
            }
            if (pos + len > src_len || op + len > ulen) return 0;
            memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            uint32_t len = 0u;
            uint32_t off = 0u;
            if (kind == 1u) {
                if (pos >= src_len) return 0;
                len = (uint32_t)((tag >> 2u) & 0x07u) + 4u;
                off = ((uint32_t)(tag & 0xE0u) << 3u) | (uint32_t)src[pos++];
            } else if (kind == 2u) {
                if (pos + 2u > src_len) return 0;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u);
                pos += 2u;
            } else {
                if (pos + 4u > src_len) return 0;
                len = (uint32_t)(tag >> 2u) + 1u;
                off = (uint32_t)src[pos] | ((uint32_t)src[pos + 1u] << 8u) |
                      ((uint32_t)src[pos + 2u] << 16u) | ((uint32_t)src[pos + 3u] << 24u);
                pos += 4u;
            }
            if (off == 0u || off > op || op + len > ulen) return 0;
            if (off >= len) {
                memcpy(dst + op, dst + op - off, len);
                op += len;
            } else if (off >= 8u) {
                uint32_t rem = len;
                while (rem >= 8u) {
                    memcpy(dst + op, dst + op - off, 8u);
                    op += 8u;
                    rem -= 8u;
                }
                for (uint32_t i = 0u; i < rem; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            } else {
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            }
        }
    }
    if (op != ulen) return 0;
    *out_len = op;
    return 1;
}

