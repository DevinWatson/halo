// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Multi-threaded AVX2 Tekken v15 encoder -> Arrow C-Stream.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HALO_ARROW_TYPES_ONLY 1
#include "piece_cache.h"
#include "tekken_internal.h"
#include "tekken_pretok.h"

static _Thread_local HaloPieceCache256K halo_tls_piece_cache;

typedef struct {
    const HaloTekkenEngine* eng;
    const uint8_t* slab_end;
    size_t cap_sz;
    HaloPieceCache256K* piece_cache;
    HaloTekkenWorkspace* ws;
    uint32_t** long_tmp;
    size_t* long_tmp_cap;
    HaloTokenChunk* tc;
    size_t row_base;
    bool oom;
} HaloRowEncodeCtx;

static void halo_emit_piece_cb(const uint8_t* piece, size_t plen, void* vctx) {
    HaloRowEncodeCtx* ctx = (HaloRowEncodeCtx*)vctx;
    if (ctx->oom) return;
    size_t cur_row_len = ctx->tc->ids_len - ctx->row_base;
    if (cur_row_len >= ctx->cap_sz) return;
    if (plen == 1u) {
        if (!halo_tc_push_id(ctx->tc, (int32_t)ctx->eng->vocab.byte_to_id[piece[0]])) ctx->oom = true;
        return;
    }
    if (plen == 2u) {
        uint8_t b0 = piece[0], b1 = piece[1];
        uint32_t r = ((b0 | b1) < 0x80u)
                         ? ctx->eng->vocab.ascii2_lut[((size_t)b0 << 7u) | (size_t)b1]
                         : ctx->eng->vocab.pair2_id[(uint16_t)b0 | ((uint16_t)b1 << 8u)];
        if (r != HALO_BPE_EMPTY_RANK) {
            if (!halo_tc_push_id(ctx->tc, (int32_t)r)) ctx->oom = true;
            return;
        }
        size_t avail = ctx->cap_sz - cur_row_len;
        if (!halo_tc_push_id(ctx->tc, (int32_t)ctx->eng->vocab.byte_to_id[b0])) {
            ctx->oom = true;
            return;
        }
        if (avail >= 2u && !halo_tc_push_id(ctx->tc, (int32_t)ctx->eng->vocab.byte_to_id[b1])) ctx->oom = true;
        return;
    }
    if (plen <= 16u) {
        uint32_t tmp[16];
        bool has_8b_slack = (piece + 8 <= ctx->slab_end);
        uint32_t n_tok = halo_pc_lookup_copy(ctx->piece_cache, piece, plen, tmp, has_8b_slack);
        if (n_tok == 0u) {
            n_tok = (uint32_t)halo_vocab_encode_piece(&ctx->eng->vocab, piece, plen, tmp, ctx->ws);
            halo_pc_insert(ctx->piece_cache, piece, plen, tmp, n_tok, has_8b_slack);
        }
        size_t avail = ctx->cap_sz - cur_row_len;
        size_t take = n_tok < avail ? n_tok : avail;
        if (!halo_tc_reserve_ids(ctx->tc, ctx->tc->ids_len + take)) {
            ctx->oom = true;
            return;
        }
        for (size_t k = 0; k < take; ++k) ctx->tc->ids[ctx->tc->ids_len++] = (int32_t)tmp[k];
        return;
    }
    if (plen > *ctx->long_tmp_cap) {
        size_t ncap = *ctx->long_tmp_cap ? *ctx->long_tmp_cap : 256u;
        while (ncap < plen) ncap <<= 1u;
        uint32_t* p = (uint32_t*)realloc(*ctx->long_tmp, ncap * sizeof(uint32_t));
        if (!p) {
            ctx->oom = true;
            return;
        }
        *ctx->long_tmp = p;
        *ctx->long_tmp_cap = ncap;
    }
    size_t n_tok = halo_vocab_encode_piece(&ctx->eng->vocab, piece, plen, *ctx->long_tmp, ctx->ws);
    size_t avail = ctx->cap_sz - cur_row_len;
    size_t take = n_tok < avail ? n_tok : avail;
    if (!halo_tc_reserve_ids(ctx->tc, ctx->tc->ids_len + take)) {
        ctx->oom = true;
        return;
    }
    for (size_t k = 0; k < take; ++k) ctx->tc->ids[ctx->tc->ids_len++] = (int32_t)(*ctx->long_tmp)[k];
}

static void halo_on_plain_cb(const uint8_t* ptr, size_t len, void* vctx) {
    HaloRowEncodeCtx* ctx = (HaloRowEncodeCtx*)vctx;
    if (ctx->oom) return;
    halo_pretokenize_tekken_v15(ptr, len, halo_emit_piece_cb, ctx);
}

static void halo_on_special_cb(uint32_t spec_id, void* vctx) {
    HaloRowEncodeCtx* ctx = (HaloRowEncodeCtx*)vctx;
    if (ctx->oom) return;
    if (ctx->tc->ids_len - ctx->row_base < ctx->cap_sz) {
        if (!halo_tc_push_id(ctx->tc, (int32_t)spec_id)) ctx->oom = true;
    }
}

typedef struct {
    const HaloTekkenEngine* eng;
    const HaloArrowStringColumn* col;
    int64_t total_rows;
    size_t num_work_chunks;
    int64_t cap;
    int32_t eos_id;
    bool add_eos;
    HaloTokenChunk* work_chunks;
    _Atomic size_t next_chunk;
    _Atomic int oom;
} HaloEncodeShared;

static void* halo_encode_worker(void* arg) {
    HaloEncodeShared* sh = (HaloEncodeShared*)arg;
    // Strict Terms §5 fair play: zero 100% of thread-local piece cache on entry AND exit.
    HaloPieceCache256K* pc = &halo_tls_piece_cache;
    halo_pc_clear(pc);

    HaloTekkenWorkspace ws;
    halo_bpe_ws_init(&ws);
    halo_bpe_ws_ensure_nodes(&ws, 256u);
    uint32_t* long_tmp = NULL;
    size_t long_tmp_cap = 0u;
    const size_t cap_sz = (sh->cap >= 0) ? (size_t)sh->cap : SIZE_MAX;

    while (!atomic_load_explicit(&sh->oom, memory_order_relaxed)) {
        size_t cidx = atomic_fetch_add_explicit(&sh->next_chunk, 1u, memory_order_relaxed);
        if (cidx >= sh->num_work_chunks) break;
        int64_t r_begin = (int64_t)cidx * 256;
        int64_t r_end = r_begin + 256;
        if (r_end > sh->total_rows) r_end = sh->total_rows;
        size_t nr = (size_t)(r_end - r_begin);

        HaloTokenChunk* tc = &sh->work_chunks[cidx];
        tc->offsets = (int32_t*)malloc((nr + 1u) * sizeof(int32_t));
        if (!tc->offsets) {
            atomic_store_explicit(&sh->oom, 1, memory_order_relaxed);
            break;
        }
        tc->offs_cap = nr + 1u;
        tc->offs_len = 1u;
        tc->offsets[0] = 0;
        if (!halo_tc_reserve_ids(tc, nr * 256u)) {
            atomic_store_explicit(&sh->oom, 1, memory_order_relaxed);
            break;
        }

        HaloRowEncodeCtx ctx = {
            sh->eng, NULL, cap_sz, pc, &ws, &long_tmp, &long_tmp_cap, tc, 0u, false,
        };

        for (int64_t r = r_begin; r < r_end; ++r) {
            const uint8_t* ptr = NULL;
            const uint8_t* slab_end = NULL;
            size_t len = 0u;
            if (!halo_arrow_col_get_row(sh->col, r, &ptr, &len, &slab_end) || len == 0u || ptr == NULL) continue;
            ctx.slab_end = slab_end ? slab_end : (ptr + len);
            ctx.row_base = tc->ids_len;
            if (sh->eng->has_specials) {
                halo_scanner_scan(&sh->eng->scanner, ptr, len, halo_on_plain_cb, halo_on_special_cb, &ctx);
            } else {
                halo_pretokenize_tekken_v15(ptr, len, halo_emit_piece_cb, &ctx);
            }
            if (ctx.oom) {
                atomic_store_explicit(&sh->oom, 1, memory_order_relaxed);
                break;
            }
            if (sh->add_eos && !halo_tc_push_id(tc, sh->eos_id)) {
                atomic_store_explicit(&sh->oom, 1, memory_order_relaxed);
                break;
            }
            if (tc->ids_len > ctx.row_base) {
                if (!halo_tc_push_offset(tc, (int32_t)tc->ids_len)) {
                    atomic_store_explicit(&sh->oom, 1, memory_order_relaxed);
                    break;
                }
            }
        }
    }

    free(long_tmp);
    halo_bpe_ws_free(&ws);
    halo_pc_clear(pc);
    return NULL;
}

int halo_tekken_encode_arrow_chunks_to_stream(
    const HaloTekkenEngine* eng,
    const HaloRawArrowChunk* chunks,
    size_t num_chunks,
    const int64_t* sel_ptr,
    int64_t num_selected,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    int64_t* out_kept,
    struct ArrowArrayStream* out_stream) {
    if (!eng || !out_stream) return EINVAL;

    HaloArrowStringChunk* arrow_chunks = NULL;
    int64_t* prefix_ends = NULL;
    if (num_chunks > 0u) {
        arrow_chunks = (HaloArrowStringChunk*)malloc(num_chunks * sizeof(HaloArrowStringChunk));
        prefix_ends = (int64_t*)malloc(num_chunks * sizeof(int64_t));
        if (!arrow_chunks || !prefix_ends) {
            free(arrow_chunks);
            free(prefix_ends);
            return ENOMEM;
        }
    }
    int64_t acc = 0;
    for (size_t i = 0; i < num_chunks; ++i) {
        const HaloRawArrowChunk* rc = &chunks[i];
        arrow_chunks[i].data = rc->data;
        arrow_chunks[i].data_end = rc->data ? (rc->data + rc->data_nbytes) : NULL;
        arrow_chunks[i].offsets32 = rc->is_large ? NULL : (const int32_t*)rc->offsets;
        arrow_chunks[i].offsets64 = rc->is_large ? (const int64_t*)rc->offsets : NULL;
        arrow_chunks[i].validity = rc->validity;
        arrow_chunks[i].length = rc->length;
        arrow_chunks[i].array_offset = rc->array_offset;
        arrow_chunks[i].is_large = rc->is_large;
        acc += rc->length;
        prefix_ends[i] = acc;
    }

    HaloArrowStringColumn col = {arrow_chunks, num_chunks, sel_ptr, num_selected, acc, prefix_ends};
    int64_t total_rows = halo_arrow_col_num_rows(&col);
    int threads = n_threads > 1 ? n_threads : 1;
    size_t num_work_chunks = total_rows > 0 ? (size_t)((total_rows + 255) / 256) : 0u;

    HaloTokenChunk* work_chunks = NULL;
    if (num_work_chunks > 0u) {
        work_chunks = (HaloTokenChunk*)calloc(num_work_chunks, sizeof(HaloTokenChunk));
        if (!work_chunks) {
            free(arrow_chunks);
            free(prefix_ends);
            return ENOMEM;
        }
        HaloEncodeShared sh = {
            eng, &col, total_rows, num_work_chunks, cap, eos_id, add_eos != 0, work_chunks, 0u, 0,
        };
        atomic_init(&sh.next_chunk, 0u);
        atomic_init(&sh.oom, 0);

        size_t actual_threads = (size_t)threads < num_work_chunks ? (size_t)threads : num_work_chunks;
        if (actual_threads <= 1u) {
            halo_encode_worker(&sh);
        } else {
            pthread_t* ths = (pthread_t*)malloc((actual_threads - 1u) * sizeof(pthread_t));
            if (!ths) {
                free(work_chunks);
                free(arrow_chunks);
                free(prefix_ends);
                return ENOMEM;
            }
            size_t spawned = 0u;
            for (size_t t = 1u; t < actual_threads; ++t) {
                if (pthread_create(&ths[spawned], NULL, halo_encode_worker, &sh) == 0) ++spawned;
            }
            halo_encode_worker(&sh);
            for (size_t i = 0; i < spawned; ++i) pthread_join(ths[i], NULL);
            free(ths);
        }
        if (atomic_load(&sh.oom)) {
            for (size_t i = 0; i < num_work_chunks; ++i) halo_tc_free(&work_chunks[i]);
            free(work_chunks);
            free(arrow_chunks);
            free(prefix_ends);
            return ENOMEM;
        }
    }
    free(arrow_chunks);
    free(prefix_ends);

    int64_t kept_total = 0;
    size_t non_empty_n = 0u;
    for (size_t i = 0; i < num_work_chunks; ++i) {
        size_t nr = halo_tc_num_rows(&work_chunks[i]);
        if (nr > 0u) {
            kept_total += (int64_t)nr;
            if (non_empty_n != i) {
                work_chunks[non_empty_n] = work_chunks[i];
                memset(&work_chunks[i], 0, sizeof(HaloTokenChunk));
            }
            ++non_empty_n;
        } else {
            halo_tc_free(&work_chunks[i]);
        }
    }
    if (out_kept) *out_kept = kept_total;
    if (non_empty_n == 0u) {
        free(work_chunks);
        work_chunks = NULL;
    }
    return halo_internal_export_token_chunks(work_chunks, non_empty_n, out_stream);
}
