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


#if defined(__AVX2__)
__attribute__((visibility("hidden")))
int halo_pq_encode_row_avx2_nocap(
    const HaloTekkenEngine* eng,
    HaloParquetThreadWs* tws,
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* slab_end,
    int32_t eos_id,
    int add_eos,
    HaloInt32Buf* out_ids);
#endif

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
        return halo_pq_encode_row_avx2_nocap(eng, tws, text_ptr, text_len, se, eos_id, add_eos, out_ids);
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
