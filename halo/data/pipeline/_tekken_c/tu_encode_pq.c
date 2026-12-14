// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: L2-hot fused Parquet->Tekken AVX2 encoder.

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

static _Thread_local HaloPieceCache256K halo_pq_tls_piece_cache;

typedef struct {
    HaloPieceCache256K* piece_cache;
    HaloTekkenWorkspace ws;
    uint32_t* long_tmp;
    size_t long_tmp_cap;
} HaloParquetThreadWs;

typedef struct {
    const HaloTekkenEngine* eng;
    const uint8_t* slab_end;
    size_t cap_sz;
    HaloParquetThreadWs* tws;
    HaloInt32Buf* out_ids;
    size_t row_base;
    bool oom;
} HaloParquetRowCtx;

static void* halo_pq_ws_create(const void* engine_ctx) {
    (void)engine_ctx;
    HaloParquetThreadWs* tws = (HaloParquetThreadWs*)calloc(1, sizeof(HaloParquetThreadWs));
    if (!tws) return NULL;
    // Strict Terms §5 fair play: zero 100% of thread-local piece cache on entry AND exit.
    tws->piece_cache = &halo_pq_tls_piece_cache;
    halo_pc_clear(tws->piece_cache);
    halo_bpe_ws_init(&tws->ws);
    halo_bpe_ws_ensure_nodes(&tws->ws, 256u);
    return tws;
}

static void halo_pq_ws_destroy(void* vws) {
    if (!vws) return;
    HaloParquetThreadWs* tws = (HaloParquetThreadWs*)vws;
    free(tws->long_tmp);
    halo_bpe_ws_free(&tws->ws);
    halo_pc_clear(tws->piece_cache);
    free(tws);
}

static void halo_pq_emit_piece_cb(const uint8_t* piece, size_t plen, void* vctx) {
    HaloParquetRowCtx* ctx = (HaloParquetRowCtx*)vctx;
    if (ctx->oom) return;
    size_t cur_row_len = ctx->out_ids->len - ctx->row_base;
    if (cur_row_len >= ctx->cap_sz) return;
    if (plen == 1u) {
        if (!halo_i32buf_push(ctx->out_ids, (int32_t)tekken_vocab_byte_id(&ctx->eng->vocab, piece[0]))) {
            ctx->oom = true;
        }
        return;
    }
    if (plen == 2u) {
        uint8_t b0 = piece[0], b1 = piece[1];
        uint32_t r = tekken_vocab_lookup_pair2(&ctx->eng->vocab, b0, b1);
        if (r != HALO_BPE_EMPTY_RANK) {
            if (!halo_i32buf_push(ctx->out_ids, (int32_t)r)) ctx->oom = true;
            return;
        }
        size_t avail = ctx->cap_sz - cur_row_len;
        if (!halo_i32buf_push(ctx->out_ids, (int32_t)tekken_vocab_byte_id(&ctx->eng->vocab, b0))) {
            ctx->oom = true;
            return;
        }
        if (avail >= 2u && !halo_i32buf_push(ctx->out_ids, (int32_t)tekken_vocab_byte_id(&ctx->eng->vocab, b1))) {
            ctx->oom = true;
        }
        return;
    }
    if (plen <= 16u) {
        uint32_t tmp[16];
        bool has_8b_slack = (piece + 8 <= ctx->slab_end);
        uint32_t n_tok = halo_pc_lookup_copy(ctx->tws->piece_cache, piece, plen, tmp, has_8b_slack);
        if (n_tok == 0u) {
            n_tok = (uint32_t)halo_vocab_encode_piece(&ctx->eng->vocab, piece, plen, tmp, &ctx->tws->ws);
            halo_pc_insert(ctx->tws->piece_cache, piece, plen, tmp, n_tok, has_8b_slack);
        }
        size_t avail = ctx->cap_sz - cur_row_len;
        size_t take = n_tok < avail ? n_tok : avail;
        if (!halo_i32buf_reserve(ctx->out_ids, ctx->out_ids->len + take)) {
            ctx->oom = true;
            return;
        }
        for (size_t k = 0; k < take; ++k) ctx->out_ids->data[ctx->out_ids->len++] = (int32_t)tmp[k];
        return;
    }
    if (plen > ctx->tws->long_tmp_cap) {
        size_t ncap = ctx->tws->long_tmp_cap ? ctx->tws->long_tmp_cap : 256u;
        while (ncap < plen) ncap <<= 1u;
        uint32_t* p = (uint32_t*)realloc(ctx->tws->long_tmp, ncap * sizeof(uint32_t));
        if (!p) {
            ctx->oom = true;
            return;
        }
        ctx->tws->long_tmp = p;
        ctx->tws->long_tmp_cap = ncap;
    }
    size_t n_tok = halo_vocab_encode_piece(&ctx->eng->vocab, piece, plen, ctx->tws->long_tmp, &ctx->tws->ws);
    size_t avail = ctx->cap_sz - cur_row_len;
    size_t take = n_tok < avail ? n_tok : avail;
    if (!halo_i32buf_reserve(ctx->out_ids, ctx->out_ids->len + take)) {
        ctx->oom = true;
        return;
    }
    for (size_t k = 0; k < take; ++k) ctx->out_ids->data[ctx->out_ids->len++] = (int32_t)ctx->tws->long_tmp[k];
}

static void halo_pq_on_plain_cb(const uint8_t* ptr, size_t len, void* vctx) {
    HaloParquetRowCtx* ctx = (HaloParquetRowCtx*)vctx;
    if (ctx->oom) return;
    halo_pretokenize_tekken_v15(ptr, len, halo_pq_emit_piece_cb, ctx);
}

static void halo_pq_on_special_cb(uint32_t spec_id, void* vctx) {
    HaloParquetRowCtx* ctx = (HaloParquetRowCtx*)vctx;
    if (ctx->oom) return;
    if (ctx->out_ids->len - ctx->row_base < ctx->cap_sz) {
        if (!halo_i32buf_push(ctx->out_ids, (int32_t)spec_id)) ctx->oom = true;
    }
}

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

#if defined(__AVX2__)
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
#endif  // defined(__AVX2__)

static int halo_pq_encode_row_cb(
    const void* engine_ctx,
    void* thread_ws,
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* slab_end,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    HaloInt32Buf* out_ids) {
    const HaloTekkenEngine* eng = (const HaloTekkenEngine*)engine_ctx;
    HaloParquetThreadWs* tws = (HaloParquetThreadWs*)thread_ws;
    const uint8_t* se = slab_end ? slab_end : (text_ptr + text_len);
#if defined(__AVX2__)
    if (cap < 0) {
        if (!halo_i32buf_reserve(out_ids, out_ids->len + text_len + (add_eos ? 1u : 0u))) {
            return ENOMEM;
        }
        HaloPqNoCapCtx nc = {eng, tws, se, out_ids->data + out_ids->len};
        if (eng->has_specials) {
            halo_scanner_scan(&eng->scanner, text_ptr, text_len, halo_pq_nocap_on_plain, halo_pq_nocap_on_special, &nc);
        } else {
            halo_pq_pretok_encode_avx2_nocap(eng, tws, text_ptr, text_len, se, &nc.dst);
        }
        if (add_eos) *nc.dst++ = eos_id;
        out_ids->len = (size_t)(nc.dst - out_ids->data);
        return 0;
    }
#endif
    size_t cap_sz = (cap >= 0) ? (size_t)cap : SIZE_MAX;
    HaloParquetRowCtx ctx = {
        eng,
        se,
        cap_sz,
        tws,
        out_ids,
        out_ids->len,
        false,
    };
    if (eng->has_specials) {
        halo_scanner_scan(&eng->scanner, text_ptr, text_len, halo_pq_on_plain_cb, halo_pq_on_special_cb, &ctx);
    } else {
        halo_pretokenize_tekken_v15(text_ptr, text_len, halo_pq_emit_piece_cb, &ctx);
    }
    if (ctx.oom) return ENOMEM;
    if (add_eos && !halo_i32buf_push(out_ids, eos_id)) return ENOMEM;
    return 0;
}

int halo_tekken_encode_parquet_snappy_to_stream(
    const HaloTekkenEngine* eng,
    const char* path,
    const int64_t* rg_offsets,
    const int64_t* rg_comp_sizes,
    size_t num_row_groups,
    int nullable,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    int64_t* out_kept,
    struct ArrowArrayStream* out_stream) {
    if (!eng || !path || !out_stream) return EINVAL;
    return halo_parquet_snappy_fuse_encode_to_stream(
        path,
        rg_offsets,
        rg_comp_sizes,
        num_row_groups,
        nullable,
        cap,
        eos_id,
        add_eos,
        n_threads,
        eng,
        halo_pq_ws_create,
        halo_pq_ws_destroy,
        halo_pq_encode_row_cb,
        out_kept,
        out_stream);
}
