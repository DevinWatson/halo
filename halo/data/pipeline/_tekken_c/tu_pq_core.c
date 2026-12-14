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

// Thrift Compact Protocol helpers for Parquet PageHeader.
static inline int read_uvarint(const uint8_t* p, size_t end, size_t* io_pos, uint64_t* out) {
    uint64_t res = 0u;
    uint32_t shift = 0u;
    size_t pos = *io_pos;
    while (pos < end && shift < 64u) {
        uint8_t b = p[pos++];
        res |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *io_pos = pos;
            *out = res;
            return 1;
        }
        shift += 7u;
    }
    return 0;
}

static inline int read_zigzag(const uint8_t* p, size_t end, size_t* io_pos, int64_t* out) {
    uint64_t u = 0u;
    if (!read_uvarint(p, end, io_pos, &u)) return 0;
    *out = (int64_t)((u >> 1u) ^ (~(u & 1u) + 1u));
    return 1;
}

static int skip_thrift(const uint8_t* p, size_t end, size_t* io_pos, uint8_t ftype) {
    switch (ftype) {
        case 1:
        case 2:
            return 1;
        case 3:
            if (*io_pos + 1u > end) return 0;
            *io_pos += 1u;
            return 1;
        case 4:
        case 5:
        case 6: {
            uint64_t tmp = 0u;
            return read_uvarint(p, end, io_pos, &tmp);
        }
        case 7:
            if (*io_pos + 8u > end) return 0;
            *io_pos += 8u;
            return 1;
        case 8: {
            uint64_t ln = 0u;
            if (!read_uvarint(p, end, io_pos, &ln) || *io_pos + ln > end) return 0;
            *io_pos += (size_t)ln;
            return 1;
        }
        case 9:
        case 10: {
            if (*io_pos >= end) return 0;
            uint8_t b = p[(*io_pos)++];
            uint64_t sz = (uint64_t)(b >> 4u);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !read_uvarint(p, end, io_pos, &sz)) return 0;
            for (uint64_t i = 0u; i < sz; ++i) {
                if (!skip_thrift(p, end, io_pos, et)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t sz = 0u;
            if (!read_uvarint(p, end, io_pos, &sz)) return 0;
            if (sz == 0u) return 1;
            if (*io_pos >= end) return 0;
            uint8_t kv = p[(*io_pos)++];
            for (uint64_t i = 0u; i < sz; ++i) {
                if (!skip_thrift(p, end, io_pos, kv >> 4u) ||
                    !skip_thrift(p, end, io_pos, kv & 0x0Fu)) {
                    return 0;
                }
            }
            return 1;
        }
        case 12: {
            while (*io_pos < end) {
                uint8_t b = p[(*io_pos)++];
                if (b == 0u) return 1;
                if ((b >> 4u) == 0u) {
                    int64_t tmp = 0;
                    if (!read_zigzag(p, end, io_pos, &tmp)) return 0;
                }
                if (!skip_thrift(p, end, io_pos, b & 0x0Fu)) return 0;
            }
            return 0;
        }
        default:
            return 0;
    }
}


__attribute__((visibility("hidden")))
int halo_pq_parse_page_header(const uint8_t* p, size_t end, size_t* io_pos, PageMeta* out) {
    out->type = -1;
    out->uncomp_size = 0;
    out->comp_size = 0;
    out->num_values = 0;
    out->encoding = -1;
    out->def_enc = 3;
    out->data_off = 0u;

    int64_t fid = 0;
    while (*io_pos < end) {
        uint8_t b = p[(*io_pos)++];
        if (b == 0u) return 1;
        uint8_t delta = b >> 4u;
        uint8_t ft = b & 0x0Fu;
        if (delta != 0u) fid += delta;
        else if (!read_zigzag(p, end, io_pos, &fid)) return 0;

        int64_t v = 0;
        if (fid == 1 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->type = (int32_t)v;
        } else if (fid == 2 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->uncomp_size = (int32_t)v;
        } else if (fid == 3 && ft == 5) {
            if (!read_zigzag(p, end, io_pos, &v)) return 0;
            out->comp_size = (int32_t)v;
        } else if (fid == 5 && ft == 12) {
            int64_t sfid = 0;
            while (*io_pos < end) {
                uint8_t sb = p[(*io_pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, io_pos, &sfid)) return 0;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->encoding = (int32_t)v;
                } else if (sfid == 3 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->def_enc = (int32_t)v;
                } else if (!skip_thrift(p, end, io_pos, sft)) {
                    return 0;
                }
            }
        } else if (fid == 7 && ft == 12) {
            int64_t sfid = 0;
            while (*io_pos < end) {
                uint8_t sb = p[(*io_pos)++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4u;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, io_pos, &sfid)) return 0;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->num_values = (int32_t)v;
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, io_pos, &v)) return 0;
                    out->encoding = (int32_t)v;
                } else if (!skip_thrift(p, end, io_pos, sft)) {
                    return 0;
                }
            }
        } else if (!skip_thrift(p, end, io_pos, ft)) {
            return 0;
        }
    }
    return 0;
}


static int u32buf_ensure(U32Buf* b, size_t need) {
    if (need <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 256u;
    while (nc < need) nc <<= 1u;
    uint32_t* p = (uint32_t*)realloc(b->data, nc * sizeof(uint32_t));
    if (!p) return 0;
    b->data = p;
    b->cap = nc;
    return 1;
}

// Decode Parquet RLE/Bit-Packed Hybrid stream of `nvals` unsigned ints with `bit_width` bits.
__attribute__((visibility("hidden")))
int halo_pq_decode_rle_hybrid(
    const uint8_t* src, size_t src_len, uint8_t bit_width, size_t nvals, U32Buf* out) {
    out->len = 0u;
    if (!u32buf_ensure(out, nvals)) return 0;
    if (bit_width == 0u) {
        memset(out->data, 0, nvals * sizeof(uint32_t));
        out->len = nvals;
        return 1;
    }
    if (bit_width > 32u) return 0;
    const uint64_t mask = (bit_width == 32u) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    const size_t rle_bytes = ((size_t)bit_width + 7u) / 8u;
    size_t pos = 0u;
    while (out->len < nvals) {
        uint64_t hdr = 0u;
        if (!read_uvarint(src, src_len, &pos, &hdr)) return 0;
        if ((hdr & 1u) == 0u) {
            size_t count = (size_t)(hdr >> 1u);
            if (pos + rle_bytes > src_len) return 0;
            uint32_t val = 0u;
            for (size_t i = 0u; i < rle_bytes; ++i) {
                val |= (uint32_t)src[pos++] << (i * 8u);
            }
            size_t take = count < (nvals - out->len) ? count : (nvals - out->len);
            for (size_t i = 0u; i < take; ++i) out->data[out->len++] = val;
        } else {
            size_t groups = (size_t)(hdr >> 1u);
            size_t total_vals = groups * 8u;
            size_t bytes_needed = groups * (size_t)bit_width;
            if (pos + bytes_needed > src_len) return 0;
            size_t bit_pos = 0u;
            size_t take = total_vals < (nvals - out->len) ? total_vals : (nvals - out->len);
            for (size_t i = 0u; i < take; ++i) {
                size_t byte_idx = pos + (bit_pos >> 3u);
                size_t bit_off = bit_pos & 7u;
                uint64_t acc = 0u;
                size_t avail = (src_len - byte_idx) < 8u ? (src_len - byte_idx) : 8u;
                for (size_t k = 0u; k < avail; ++k) {
                    acc |= (uint64_t)src[byte_idx + k] << (k * 8u);
                }
                out->data[out->len++] = (uint32_t)((acc >> bit_off) & mask);
                bit_pos += bit_width;
            }
            pos += bytes_needed;
        }
    }
    return out->len == nvals;
}


__attribute__((visibility("hidden")))
const char* halo_pq_stream_last_error_empty(struct ArrowArrayStream* s) {
    (void)s;
    return "";
}
