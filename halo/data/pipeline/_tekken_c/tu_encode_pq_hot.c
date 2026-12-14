// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Hot fused AVX2 pre-tokenization + 2-way L2 piece-cache Parquet encoder.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HALO_ARROW_TYPES_ONLY 1
#include "parquet_l2_stream.h"
#include "piece_cache.h"
#include "tekken_internal.h"
#include "tekken_pretok.h"

typedef struct {
    HaloPieceCache256K* piece_cache;
    HaloTekkenWorkspace ws;
    uint32_t* long_tmp;
    size_t long_tmp_cap;
} HaloParquetThreadWs;

#if defined(__AVX2__)
static void halo_pq_emit_piece_nocap_slow(
    const HaloTekkenEngine* eng,
    HaloParquetThreadWs* tws,
    const uint8_t* slab_end,
    const uint8_t* piece,
    size_t plen,
    int32_t** io_dst) {
    int32_t* dst = *io_dst;
    if (plen <= 8u) {
        uint32_t tmp[8];
        bool has_8b_slack = (piece + 8 <= slab_end);
        uint32_t n_tok = (uint32_t)halo_vocab_encode_piece(&eng->vocab, piece, plen, tmp, &tws->ws);
        halo_pc_insert(tws->piece_cache, piece, plen, tmp, n_tok, has_8b_slack);
        for (uint32_t k = 0; k < n_tok; ++k) dst[k] = (int32_t)tmp[k];
        *io_dst = dst + n_tok;
        return;
    }
    if (plen <= 16u) {
        uint32_t tmp[16];
        bool has_8b_slack = (piece + 8 <= slab_end);
        uint32_t n_tok = halo_pc_lookup_copy(tws->piece_cache, piece, plen, tmp, has_8b_slack);
        if (n_tok == 0u) {
            n_tok = (uint32_t)halo_vocab_encode_piece(&eng->vocab, piece, plen, tmp, &tws->ws);
            halo_pc_insert(tws->piece_cache, piece, plen, tmp, n_tok, has_8b_slack);
        }
        for (uint32_t k = 0; k < n_tok; ++k) dst[k] = (int32_t)tmp[k];
        *io_dst = dst + n_tok;
        return;
    }
    if (plen > tws->long_tmp_cap) {
        size_t ncap = tws->long_tmp_cap ? tws->long_tmp_cap : 256u;
        while (ncap < plen) ncap <<= 1u;
        uint32_t* p = (uint32_t*)realloc(tws->long_tmp, ncap * sizeof(uint32_t));
        if (!p) return;
        tws->long_tmp = p;
        tws->long_tmp_cap = ncap;
    }
    size_t n_tok = halo_vocab_encode_piece(&eng->vocab, piece, plen, tws->long_tmp, &tws->ws);
    for (size_t k = 0; k < n_tok; ++k) dst[k] = (int32_t)tws->long_tmp[k];
    *io_dst = dst + n_tok;
}

static inline void halo_pq_emit_piece_nocap_inline(
    const HaloTekkenEngine* restrict eng,
    HaloParquetThreadWs* restrict tws,
    const uint8_t* slab_end,
    const uint8_t* restrict piece,
    size_t plen,
    int32_t** restrict io_dst) {
    int32_t* dst = *io_dst;
    if (plen == 1u) {
        *dst++ = (int32_t)tekken_vocab_byte_id(&eng->vocab, piece[0]);
        *io_dst = dst;
        return;
    }
    if (plen == 2u) {
        uint8_t b0 = piece[0], b1 = piece[1];
        uint32_t r = tekken_vocab_lookup_pair2(&eng->vocab, b0, b1);
        if (r != HALO_BPE_EMPTY_RANK) {
            *dst++ = (int32_t)r;
        } else {
            *dst++ = (int32_t)tekken_vocab_byte_id(&eng->vocab, b0);
            *dst++ = (int32_t)tekken_vocab_byte_id(&eng->vocab, b1);
        }
        *io_dst = dst;
        return;
    }
    if (plen <= 8u) {
        uint64_t w64 = (piece + 8 <= slab_end) ? halo_pc_load_u64_masked(piece, plen)
                                               : halo_pc_load_u64_exact(piece, plen);
        uint32_t n_tok = halo_pc_lookup_short_direct(tws->piece_cache, w64, plen, dst);
        if (n_tok != 0u) {
            *io_dst = dst + n_tok;
            return;
        }
    }
    halo_pq_emit_piece_nocap_slow(eng, tws, slab_end, piece, plen, io_dst);
}

static void halo_pq_pretok_encode_avx2_nocap(
    const HaloTekkenEngine* restrict eng,
    HaloParquetThreadWs* restrict tws,
    const uint8_t* restrict data,
    size_t len,
    const uint8_t* slab_end,
    int32_t** restrict io_dst) {
    const HaloUnicodeTable* tbl = halo_unicode_table();
    const halo_m256i v_off_lo = halo_mm256_set1_epi8((char)('a' - 128));
    const halo_m256i v_lim_lo = halo_mm256_set1_epi8((char)(-128 + 26));
    const halo_m256i v_off_hi = halo_mm256_set1_epi8((char)('A' - 128));
    const halo_m256i v_lim_hi = halo_mm256_set1_epi8((char)(-128 + 26));
    const halo_m256i v_off_dg = halo_mm256_set1_epi8((char)('0' - 128));
    const halo_m256i v_lim_dg = halo_mm256_set1_epi8((char)(-128 + 10));
    const halo_m256i v_low_lut = halo_mm256_setr_epi8(
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x04, 0x02, 0x04, 0x04, 0x02, 0x00, 0x08,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x04, 0x02, 0x04, 0x04, 0x02, 0x00, 0x08);
    const halo_m256i v_high_lut = halo_mm256_setr_epi8(
        0x06, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x06, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00);
    const halo_m256i v_0f = halo_mm256_set1_epi8(0x0F);
    const halo_m256i v_zero = halo_mm256_setzero_si256();
    const halo_m256i v_one = halo_mm256_set1_epi8(0x01);
    const halo_m256i v_two = halo_mm256_set1_epi8(0x02);
    const halo_m256i v_ws_bits = halo_mm256_set1_epi8(0x07);
    const halo_m256i v_nls_bits = halo_mm256_set1_epi8(0x0A);

    size_t pos = 0;
    while (pos + 32u <= len) {
        size_t win_base = pos;
        halo_m256i v = halo_mm256_loadu_si256(data + win_base);
        uint32_t m_nonascii = (uint32_t)halo_mm256_movemask_epi8(v);
        uint32_t limit = (m_nonascii == 0u) ? 32u : (uint32_t)__builtin_ctz(m_nonascii);
        if (limit < 2u) {
            size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
            halo_pq_emit_piece_nocap_inline(eng, tws, slab_end, data + pos, next_pos - pos, io_dst);
            pos = next_pos;
            continue;
        }
        uint32_t m_lower = (uint32_t)halo_mm256_movemask_epi8(
            halo_mm256_cmpgt_epi8(v_lim_lo, halo_mm256_sub_epi8(v, v_off_lo)));
        uint32_t m_upper = (uint32_t)halo_mm256_movemask_epi8(
            halo_mm256_cmpgt_epi8(v_lim_hi, halo_mm256_sub_epi8(v, v_off_hi)));
        uint32_t m_num = (uint32_t)halo_mm256_movemask_epi8(
            halo_mm256_cmpgt_epi8(v_lim_dg, halo_mm256_sub_epi8(v, v_off_dg)));

        halo_m256i v_lo = halo_mm256_and_si256(v, v_0f);
        halo_m256i v_hi = halo_mm256_and_si256(halo_mm256_srli_epi16(v, 4), v_0f);
        halo_m256i v_cls = halo_mm256_and_si256(
            halo_mm256_shuffle_epi8(v_low_lut, v_lo),
            halo_mm256_shuffle_epi8(v_high_lut, v_hi));

        uint32_t m_space = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(v_cls, v_one));
        uint32_t m_nl = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(v_cls, v_two));
        uint32_t m_ws = (uint32_t)halo_mm256_movemask_epi8(
            halo_mm256_cmpgt_epi8(halo_mm256_and_si256(v_cls, v_ws_bits), v_zero));
        uint32_t m_nl_slash = (uint32_t)halo_mm256_movemask_epi8(
            halo_mm256_cmpgt_epi8(halo_mm256_and_si256(v_cls, v_nls_bits), v_zero));
        uint32_t m_punct = ~(m_lower | m_upper | m_num | m_ws);
        uint32_t m_pre_lower = ~(m_lower | m_upper | m_num | m_nl) & (m_lower >> 1u);

        uint32_t bit = 0;
        while (bit < limit) {
            uint32_t end_bit = bit;
            if ((m_pre_lower >> bit) & 1u) {
                uint32_t b1 = bit + 1u;
                if (b1 >= limit) break;
                end_bit = b1 + halo_run_len32(m_lower, b1);
                if (end_bit >= limit) break;
            } else if ((m_lower >> bit) & 1u) {
                end_bit = bit + halo_run_len32(m_lower, bit);
                if (end_bit >= limit) break;
            } else if ((m_upper >> bit) & 1u) {
                uint32_t u = halo_run_len32(m_upper, bit);
                if (bit + u >= limit) break;
                end_bit = bit + u + halo_run_len32(m_lower, bit + u);
                if (end_bit >= limit) break;
            } else if ((m_num >> bit) & 1u) {
                end_bit = bit + 1u;
            } else if ((m_nl >> bit) & 1u) {
                uint32_t w = halo_run_len32(m_ws, bit);
                if (bit + w >= limit) break;
                uint32_t nl_in_run = (m_nl >> bit) & ((1u << w) - 1u);
                end_bit = bit + (32u - (uint32_t)__builtin_clz(nl_in_run));
            } else {
                uint32_t b1 = bit + 1u;
                if (b1 >= limit) break;
                if ((m_lower >> b1) & 1u) {
                    end_bit = b1 + halo_run_len32(m_lower, b1);
                    if (end_bit >= limit) break;
                } else if ((m_upper >> b1) & 1u) {
                    uint32_t u = halo_run_len32(m_upper, b1);
                    if (b1 + u >= limit) break;
                    end_bit = b1 + u + halo_run_len32(m_lower, b1 + u);
                    if (end_bit >= limit) break;
                } else if ((m_punct >> bit) & 1u) {
                    uint32_t p = halo_run_len32(m_punct, bit);
                    if (bit + p >= limit) break;
                    end_bit = bit + p + halo_run_len32(m_nl_slash, bit + p);
                    if (end_bit >= limit) break;
                } else if (((m_space >> bit) & 1u) && ((m_punct >> b1) & 1u)) {
                    uint32_t p = halo_run_len32(m_punct, b1);
                    if (b1 + p >= limit) break;
                    end_bit = b1 + p + halo_run_len32(m_nl_slash, b1 + p);
                    if (end_bit >= limit) break;
                } else {
                    uint32_t w = halo_run_len32(m_ws, bit);
                    if (bit + w >= limit) break;
                    uint32_t nl_in_run = (m_nl >> bit) & ((1u << w) - 1u);
                    if (nl_in_run != 0u) end_bit = bit + (32u - (uint32_t)__builtin_clz(nl_in_run));
                    else end_bit = bit + (w > 1u ? (w - 1u) : 1u);
                }
            }
            halo_pq_emit_piece_nocap_inline(eng, tws, slab_end, data + win_base + bit, (size_t)(end_bit - bit), io_dst);
            bit = end_bit;
        }
        pos = win_base + bit;
        if (bit == 0u) {
            size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
            halo_pq_emit_piece_nocap_inline(eng, tws, slab_end, data + pos, next_pos - pos, io_dst);
            pos = next_pos;
        }
    }
    while (pos < len) {
        size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
        halo_pq_emit_piece_nocap_inline(eng, tws, slab_end, data + pos, next_pos - pos, io_dst);
        pos = next_pos;
    }
}

typedef struct {
    const HaloTekkenEngine* eng;
    HaloParquetThreadWs* tws;
    const uint8_t* slab_end;
    int32_t* dst;
} HaloPqNoCapCtx;

static void halo_pq_nocap_on_plain(const uint8_t* ptr, size_t len, void* vctx) {
    HaloPqNoCapCtx* c = (HaloPqNoCapCtx*)vctx;
    halo_pq_pretok_encode_avx2_nocap(c->eng, c->tws, ptr, len, c->slab_end, &c->dst);
}

static void halo_pq_nocap_on_special(uint32_t spec_id, void* vctx) {
    HaloPqNoCapCtx* c = (HaloPqNoCapCtx*)vctx;
    *c->dst++ = (int32_t)spec_id;
}

__attribute__((visibility("hidden")))
int halo_pq_encode_row_avx2_nocap(
    const HaloTekkenEngine* eng,
    HaloParquetThreadWs* tws,
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* slab_end,
    int32_t eos_id,
    int add_eos,
    HaloInt32Buf* out_ids) {
    if (!halo_i32buf_reserve(out_ids, out_ids->len + text_len + (add_eos ? 1u : 0u))) {
        return ENOMEM;
    }
    HaloPqNoCapCtx nc = {eng, tws, slab_end, out_ids->data + out_ids->len};
    if (eng->has_specials) {
        halo_scanner_scan(&eng->scanner, text_ptr, text_len, halo_pq_nocap_on_plain, halo_pq_nocap_on_special, &nc);
    } else {
        halo_pq_pretok_encode_avx2_nocap(eng, tws, text_ptr, text_len, slab_end, &nc.dst);
    }
    if (add_eos) *nc.dst++ = eos_id;
    out_ids->len = (size_t)(nc.dst - out_ids->data);
    return 0;
}
#endif  // defined(__AVX2__)
