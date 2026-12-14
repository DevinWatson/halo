// Copyright 2026 Halo Contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Pure-C11 16-pthread AVX2 quote-scan + hardware CRC32C Tekken JSON vocab parser.
// Compiles cleanly with gcc -std=c11 -O3 under both -march=x86-64-v3 and -march=x86-64-v2.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tekken_vocab_json.h"

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include "mini_avx2.h"
#define HALO_HAVE_AVX2 1
#else
#define HALO_HAVE_AVX2 0
#endif

#define HALO_MAX_VOCAB_THREADS 16
#define HALO_CLAIMING_RANK 0xFFFFFFFFu

// Thread-safe one-time GPT-2 Unicode -> byte lookup table.
static int16_t g_gpt2_u2b[512];
static pthread_once_t g_gpt2_u2b_once = PTHREAD_ONCE_INIT;

static void init_gpt2_u2b_table(void) {
    for (int i = 0; i < 512; ++i) g_gpt2_u2b[i] = -1;
    uint8_t direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; ++b) direct[b] = 1;
    for (int b = 161; b <= 172; ++b) direct[b] = 1;
    for (int b = 174; b <= 255; ++b) direct[b] = 1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (direct[b]) g_gpt2_u2b[b] = (int16_t)b;
        else g_gpt2_u2b[256 + n++] = (int16_t)b;
    }
}

static const int16_t* get_gpt2_u2b(void) {
    pthread_once(&g_gpt2_u2b_once, init_gpt2_u2b_table);
    return g_gpt2_u2b;
}

typedef struct ByteBuf {
    uint8_t* data;
    size_t len;
    size_t cap;
} ByteBuf;

static int bytebuf_reserve(ByteBuf* b, size_t need) {
    if (need <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 64u;
    while (nc < need) {
        if (nc > (SIZE_MAX >> 1u)) return 0;
        nc <<= 1u;
    }
    uint8_t* p = (uint8_t*)realloc(b->data, nc);
    if (!p) return 0;
    b->data = p;
    b->cap = nc;
    return 1;
}

static inline int bytebuf_push(ByteBuf* b, uint8_t c) {
    if (b->len == b->cap && !bytebuf_reserve(b, b->len + 1u)) return 0;
    b->data[b->len++] = c;
    return 1;
}

static inline int bytebuf_append(ByteBuf* b, const void* src, size_t n) {
    if (n == 0u) return 1;
    if (b->len + n > b->cap && !bytebuf_reserve(b, b->len + n)) return 0;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 1;
}

static inline int hex_val(char h, uint32_t* out) {
    if (h >= '0' && h <= '9') { *out = (uint32_t)(h - '0'); return 1; }
    if (h >= 'a' && h <= 'f') { *out = (uint32_t)(10 + h - 'a'); return 1; }
    if (h >= 'A' && h <= 'F') { *out = (uint32_t)(10 + h - 'A'); return 1; }
    return 0;
}

static inline int parse_hex4(const char* s, uint32_t* out) {
    uint32_t v0, v1, v2, v3;
    if (!hex_val(s[0], &v0) || !hex_val(s[1], &v1) ||
        !hex_val(s[2], &v2) || !hex_val(s[3], &v3)) {
        return 0;
    }
    *out = (v0 << 12u) | (v1 << 8u) | (v2 << 4u) | v3;
    return 1;
}

static inline int emit_utf8(ByteBuf* out, uint32_t cp) {
    if (cp < 0x80u) {
        return bytebuf_push(out, (uint8_t)cp);
    }
    if (cp < 0x800u) {
        uint8_t tmp[2] = {(uint8_t)(0xC0u | (cp >> 6u)), (uint8_t)(0x80u | (cp & 0x3Fu))};
        return bytebuf_append(out, tmp, 2u);
    }
    if (cp < 0x10000u) {
        uint8_t tmp[3] = {
            (uint8_t)(0xE0u | (cp >> 12u)),
            (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
            (uint8_t)(0x80u | (cp & 0x3Fu)),
        };
        return bytebuf_append(out, tmp, 3u);
    }
    uint8_t tmp[4] = {
        (uint8_t)(0xF0u | (cp >> 18u)),
        (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu)),
        (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
        (uint8_t)(0x80u | (cp & 0x3Fu)),
    };
    return bytebuf_append(out, tmp, 4u);
}

// Fast SIMD quote/escape scanner. On an unescaped string, returns zero-copy view
// (*out_ptr, *out_len) directly into `s`. On an escaped string, decodes into `scratch`
// and sets (*out_ptr, *out_len) to scratch->data / scratch->len.
static int parse_json_string_simd(
    const char* s,
    size_t end,
    size_t* io_pos,
    ByteBuf* scratch,
    const char** out_ptr,
    size_t* out_len) {
    size_t pos = *io_pos;
    const size_t start = pos;

#if HALO_HAVE_AVX2
    const halo_m256i v_quote = halo_mm256_set1_epi8('"');
    const halo_m256i v_bs = halo_mm256_set1_epi8('\\');
    while (pos + 32u <= end) {
        halo_m256i v = halo_mm256_loadu_si256(s + pos);
        halo_m256i eq = halo_mm256_or_si256(halo_mm256_cmpeq_epi8(v, v_quote), halo_mm256_cmpeq_epi8(v, v_bs));
        uint32_t m = (uint32_t)halo_mm256_movemask_epi8(eq);
        if (m != 0u) {
            uint32_t tz = (uint32_t)__builtin_ctz(m);
            pos += tz;
            if (s[pos] == '"') {
                *out_ptr = s + start;
                *out_len = pos - start;
                *io_pos = pos + 1u;
                return 1;
            }
            goto escaped_path;
        }
        pos += 32u;
    }
#endif

    while (pos < end) {
        char c = s[pos];
        if (c == '"') {
            *out_ptr = s + start;
            *out_len = pos - start;
            *io_pos = pos + 1u;
            return 1;
        }
        if (c == '\\') {
            goto escaped_path;
        }
        ++pos;
    }
    return 0;

escaped_path:
    scratch->len = 0u;
    if (pos > start && !bytebuf_append(scratch, s + start, pos - start)) return 0;
    while (pos < end) {
        char c = s[pos++];
        if (c == '"') {
            *out_ptr = (const char*)scratch->data;
            *out_len = scratch->len;
            *io_pos = pos;
            return 1;
        }
        if (c != '\\') {
            if (!bytebuf_push(scratch, (uint8_t)c)) return 0;
            continue;
        }
        if (pos >= end) return 0;
        char esc = s[pos++];
        switch (esc) {
            case '"':  if (!bytebuf_push(scratch, '"')) return 0; break;
            case '\\': if (!bytebuf_push(scratch, '\\')) return 0; break;
            case '/':  if (!bytebuf_push(scratch, '/')) return 0; break;
            case 'b':  if (!bytebuf_push(scratch, '\b')) return 0; break;
            case 'f':  if (!bytebuf_push(scratch, '\f')) return 0; break;
            case 'n':  if (!bytebuf_push(scratch, '\n')) return 0; break;
            case 'r':  if (!bytebuf_push(scratch, '\r')) return 0; break;
            case 't':  if (!bytebuf_push(scratch, '\t')) return 0; break;
            case 'u': {
                if (pos + 4u > end) return 0;
                uint32_t cp = 0;
                if (!parse_hex4(s + pos, &cp)) return 0;
                pos += 4u;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    pos + 6u <= end && s[pos] == '\\' && s[pos + 1u] == 'u') {
                    uint32_t low = 0;
                    if (parse_hex4(s + pos + 2u, &low) && low >= 0xDC00u && low <= 0xDFFFu) {
                        pos += 6u;
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    }
                }
                if (!emit_utf8(scratch, cp)) return 0;
                break;
            }
            default:
                return 0;
        }
    }
    return 0;
}

static inline void skip_ws(const char* s, size_t end, size_t* io_pos) {
    size_t p = *io_pos;
    while (p < end) {
        char c = s[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p;
        else break;
    }
    *io_pos = p;
}

// SWAR + scalar unsigned 32-bit decimal integer parser.
static inline int parse_u32_swar(const char* s, size_t end, size_t* io_pos, uint32_t* out_val) {
    size_t p = *io_pos;
    if (p >= end || s[p] < '0' || s[p] > '9') return 0;
    uint32_t val = 0;
    if (p + 4u <= end) {
        uint32_t d4 = 0;
        memcpy(&d4, s + p, 4u);
        if ((d4 & 0x80808080u) == 0u &&
            (((d4 + 0x46464646u) | (d4 - 0x30303030u)) & 0x80808080u) == 0u) {
            uint32_t sub = d4 - 0x30303030u;
            val = (sub & 0xFFu) * 1000u +
                  ((sub >> 8u) & 0xFFu) * 100u +
                  ((sub >> 16u) & 0xFFu) * 10u +
                  ((sub >> 24u) & 0xFFu);
            p += 4u;
        }
    }
    while (p < end && s[p] >= '0' && s[p] <= '9') {
        uint32_t digit = (uint32_t)(s[p] - '0');
        if (val > (0xFFFFFFFFu - digit) / 10u) return 0;
        val = val * 10u + digit;
        ++p;
    }
    *io_pos = p;
    *out_val = val;
    return 1;
}

// Decode GPT-2 byte-level UTF-8 token string into raw bytes (max 255 bytes).
static inline int decode_bytelevel_raw(
    const char* utf8,
    size_t n,
    const int16_t* u2b,
    uint8_t* out,
    size_t out_cap,
    size_t* out_len) {
    const uint8_t* p = (const uint8_t*)utf8;
    size_t i = 0;
    size_t o = 0;
    while (i < n) {
        uint32_t cp = 0;
        uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            cp = b0;
            i += 1u;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < n) {
            cp = (((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)(p[i + 1u] & 0x3Fu));
            i += 2u;
        } else {
            return 0;
        }
        if (cp >= 512u || u2b[cp] < 0) return 0;
        if (o >= out_cap) return 0;
        out[o++] = (uint8_t)u2b[cp];
    }
    *out_len = o;
    return 1;
}

static size_t mem_find(const char* buf, size_t len, const char* needle, size_t start) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u || start + nlen > len) return SIZE_MAX;
    const char* cur = buf + start;
    const char* end = buf + len - nlen + 1u;
    while (cur < end) {
        const char* p = (const char*)memchr(cur, needle[0], (size_t)(end - cur));
        if (!p) return SIZE_MAX;
        if (memcmp(p, needle, nlen) == 0) return (size_t)(p - buf);
        cur = p + 1u;
    }
    return SIZE_MAX;
}

static int json_slice_has_kv(const char* buf, size_t lo, size_t hi, const char* key, const char* val) {
    const size_t klen = strlen(key);
    const size_t vlen = strlen(val);
    const char* cur = buf + lo;
    const char* end = buf + hi;
    while (cur + klen <= end) {
        const char* found = (const char*)memchr(cur, key[0], (size_t)(end - cur));
        if (!found || found + klen > end) return 0;
        if (memcmp(found, key, klen) == 0) {
            const char* q = found + klen;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
            if (q < end && *q == ':') {
                ++q;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
                if (q + vlen <= end && memcmp(q, val, vlen) == 0) return 1;
            }
        }
        cur = found + 1u;
    }
    return 0;
}

// Compute bitmask of escaped characters in a 32-byte chunk given backslash bitmask `bs_mask`.
static inline uint32_t compute_escaped_mask32(uint32_t bs_mask, uint32_t* io_prev_escaped) {
    uint32_t esc_mask = 0u;
    uint32_t cur_esc = *io_prev_escaped;
    uint32_t m = bs_mask;
    if (cur_esc) {
        esc_mask |= 1u;
        m &= ~1u;
        cur_esc = 0u;
    }
    while (m) {
        uint32_t bit = (uint32_t)__builtin_ctz(m);
        if (bit < 31u) {
            esc_mask |= (1u << (bit + 1u));
            m &= ~(1u << (bit + 1u));
        } else {
            cur_esc = 1u;
        }
        m &= ~(1u << bit);
    }
    *io_prev_escaped = cur_esc;
    return esc_mask;
}

static inline uint32_t prefix_xor32(uint32_t x) {
    x ^= x << 1u;
    x ^= x << 2u;
    x ^= x << 4u;
    x ^= x << 8u;
    x ^= x << 16u;
    return x;
}

// Exact structural scan of `"vocab": { ... }` to locate the exact unquoted closing `}`
// (`*out_vocab_end`) and compute exact unquoted entry-boundary cuts for `n_threads` threads.
// Uses AVX2 when available and an identical scalar state machine on x86-64-v2.
static int find_vocab_end_and_cuts(
    const char* s,
    size_t vocab_start,
    size_t file_len,
    int n_threads,
    size_t* out_vocab_end,
    size_t* cuts,
    int* out_actual_threads) {
    // Checkpoint (in_str | (escaped << 1)) every 16 KiB so cut alignment starts from exact state.
    const size_t max_rem = file_len - vocab_start;
    const size_t max_chks = (max_rem >> 14u) + 2u;
    uint8_t* chks = (uint8_t*)malloc(max_chks);
    if (!chks) return 0;

    size_t pos = vocab_start;
    uint32_t prev_escaped = 0u;
    uint32_t prev_in_str = 0u;
    size_t vocab_end = SIZE_MAX;
    size_t next_chk_pos = vocab_start;
    size_t chk_idx = 0u;

#if HALO_HAVE_AVX2
    const halo_m256i v_quote = halo_mm256_set1_epi8('"');
    const halo_m256i v_bs = halo_mm256_set1_epi8('\\');
    const halo_m256i v_rb = halo_mm256_set1_epi8('}');
    while (pos + 32u <= file_len) {
        if (pos == next_chk_pos) {
            chks[chk_idx++] = (uint8_t)(prev_in_str | (prev_escaped << 1u));
            next_chk_pos += 16384u;
        }
        halo_m256i v = halo_mm256_loadu_si256(s + pos);
        uint32_t q_mask = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(v, v_quote));
        uint32_t bs_mask = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(v, v_bs));
        uint32_t rb_mask = (uint32_t)halo_mm256_movemask_epi8(halo_mm256_cmpeq_epi8(v, v_rb));

        uint32_t esc_mask = 0u;
        if (bs_mask != 0u || prev_escaped != 0u) {
            esc_mask = compute_escaped_mask32(bs_mask, &prev_escaped);
        }
        uint32_t real_q = q_mask & ~esc_mask;
        uint32_t in_str = prefix_xor32(real_q) ^ (prev_in_str ? 0xFFFFFFFFu : 0u);
        prev_in_str = (in_str >> 31u) & 1u;

        uint32_t unq_rb = rb_mask & ~in_str;
        if (unq_rb != 0u) {
            vocab_end = pos + (size_t)__builtin_ctz(unq_rb);
            break;
        }
        pos += 32u;
    }
#endif

    if (vocab_end == SIZE_MAX) {
        while (pos < file_len) {
            if (pos == next_chk_pos) {
                chks[chk_idx++] = (uint8_t)(prev_in_str | (prev_escaped << 1u));
                next_chk_pos += 16384u;
            }
            char c = s[pos];
            if (prev_in_str) {
                if (prev_escaped) {
                    prev_escaped = 0u;
                } else if (c == '\\') {
                    prev_escaped = 1u;
                } else if (c == '"') {
                    prev_in_str = 0u;
                }
            } else {
                if (c == '"') {
                    prev_in_str = 1u;
                } else if (c == '}') {
                    vocab_end = pos;
                    break;
                }
            }
            ++pos;
        }
    }

    if (vocab_end == SIZE_MAX) {
        free(chks);
        return 0;
    }

    *out_vocab_end = vocab_end;
    const size_t span = vocab_end - vocab_start;
    int T = n_threads;
    if (T < 1) T = 1;
    if (T > HALO_MAX_VOCAB_THREADS) T = HALO_MAX_VOCAB_THREADS;
    if (span < 32768u) T = 1;

    cuts[0] = vocab_start;
    cuts[T] = vocab_end;

    for (int t = 1; t < T; ++t) {
        size_t target = vocab_start + (span * (size_t)t) / (size_t)T;
        size_t ci = (target - vocab_start) >> 14u;
        if (ci >= chk_idx) ci = chk_idx - 1u;
        size_t p = vocab_start + (ci << 14u);
        uint32_t in_s = chks[ci] & 1u;
        uint32_t esc = (chks[ci] >> 1u) & 1u;

        // Advance with exact quote/escape parity to `target`, then to first unquoted ','.
        size_t cut = vocab_end;
        while (p < vocab_end) {
            char c = s[p];
            if (in_s) {
                if (esc) {
                    esc = 0u;
                } else if (c == '\\') {
                    esc = 1u;
                } else if (c == '"') {
                    in_s = 0u;
                }
            } else {
                if (c == '"') {
                    in_s = 1u;
                } else if (c == ',' && p >= target) {
                    cut = p + 1u;
                    break;
                }
            }
            ++p;
        }
        if (cut < cuts[t - 1]) cut = cuts[t - 1];
        cuts[t] = cut;
    }

    free(chks);
    *out_actual_threads = T;
    return 1;
}

typedef struct ParsedEntry {
    uint64_t key_or_hash;
    uint32_t tid;
    uint32_t meta;  // len <= 8: len; len > 8: (local_arena_off << 8) | len
} ParsedEntry;

typedef struct SmallEntry {
    uint16_t key;
    uint16_t len;
    uint32_t tid;
} SmallEntry;

typedef struct ParseWorkerCtx {
    const char* buf;
    size_t slice_start;
    size_t slice_end;
    const int16_t* u2b;

    ParsedEntry* entries;
    size_t entries_len;
    size_t entries_cap;

    SmallEntry* smalls;
    size_t smalls_len;
    size_t smalls_cap;

    ByteBuf local_arena;
    size_t total_vocab_entries;
    uint32_t max_token_len;
    int failed;
} ParseWorkerCtx;

static int push_parsed_entry(ParseWorkerCtx* w, ParsedEntry e) {
    if (w->entries_len == w->entries_cap) {
        size_t nc = w->entries_cap ? (w->entries_cap << 1u) : 1024u;
        ParsedEntry* p = (ParsedEntry*)realloc(w->entries, nc * sizeof(ParsedEntry));
        if (!p) return 0;
        w->entries = p;
        w->entries_cap = nc;
    }
    w->entries[w->entries_len++] = e;
    return 1;
}

static int push_small_entry(ParseWorkerCtx* w, SmallEntry e) {
    if (w->smalls_len == w->smalls_cap) {
        size_t nc = w->smalls_cap ? (w->smalls_cap << 1u) : 256u;
        SmallEntry* p = (SmallEntry*)realloc(w->smalls, nc * sizeof(SmallEntry));
        if (!p) return 0;
        w->smalls = p;
        w->smalls_cap = nc;
    }
    w->smalls[w->smalls_len++] = e;
    return 1;
}

static void* parse_vocab_worker(void* arg) {
    ParseWorkerCtx* w = (ParseWorkerCtx*)arg;
    const char* s = w->buf;
    const size_t end = w->slice_end;
    size_t p = w->slice_start;
    const int16_t* u2b = w->u2b;

    ByteBuf scratch = {NULL, 0u, 0u};
    uint8_t raw_bytes[256];

    while (p < end) {
        skip_ws(s, end, &p);
        if (p >= end) break;
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '"') { w->failed = 1; break; }
        ++p;

        const char* tok_ptr = NULL;
        size_t tok_len = 0u;
        if (!parse_json_string_simd(s, end, &p, &scratch, &tok_ptr, &tok_len)) {
            w->failed = 1;
            break;
        }
        skip_ws(s, end, &p);
        if (p >= end || s[p] != ':') { w->failed = 1; break; }
        ++p;
        skip_ws(s, end, &p);
        uint32_t tid = 0u;
        if (!parse_u32_swar(s, end, &p, &tid)) { w->failed = 1; break; }

        ++w->total_vocab_entries;

        size_t raw_len = 0u;
        if (tid < HALO_TEKKEN_DEAD_TOKEN &&
            decode_bytelevel_raw(tok_ptr, tok_len, u2b, raw_bytes, 255u, &raw_len) &&
            raw_len > 0u) {
            if ((uint32_t)raw_len > w->max_token_len) w->max_token_len = (uint32_t)raw_len;
            if (raw_len == 1u) {
                SmallEntry se = {(uint16_t)raw_bytes[0], 1u, tid};
                if (!push_small_entry(w, se)) { w->failed = 1; break; }
            } else if (raw_len == 2u) {
                uint16_t k = (uint16_t)raw_bytes[0] | ((uint16_t)raw_bytes[1] << 8u);
                SmallEntry se = {k, 2u, tid};
                if (!push_small_entry(w, se)) { w->failed = 1; break; }
            } else if (raw_len <= 8u) {
                uint64_t key = tekken_load_u64_safe(raw_bytes, raw_len);
                ParsedEntry pe = {key, tid, (uint32_t)raw_len};
                if (!push_parsed_entry(w, pe)) { w->failed = 1; break; }
            } else {
                uint32_t local_off = (uint32_t)w->local_arena.len;
                if (!bytebuf_append(&w->local_arena, raw_bytes, raw_len)) {
                    w->failed = 1;
                    break;
                }
                uint64_t h = tekken_crc32c_bytes(raw_bytes, raw_len);
                ParsedEntry pe = {h, tid, (local_off << 8u) | (uint32_t)raw_len};
                if (!push_parsed_entry(w, pe)) { w->failed = 1; break; }
            }
        }
    }

    free(scratch.data);
    return NULL;
}

typedef struct ScatterWorkerCtx {
    const ParseWorkerCtx* src;
    TekkenVocabTable* dst;
    size_t arena_base;
    int parallel;
} ScatterWorkerCtx;

static void insert_slot_parallel(
    TekkenVocabTable* dst,
    uint64_t key_or_hash,
    uint32_t tid,
    uint32_t meta,
    uint32_t len,
    const uint8_t* long_ptr) {
    uint64_t h = (len <= 8u) ? tekken_crc32c_u64_len(key_or_hash, len) : key_or_hash;
    size_t idx = (size_t)h & dst->mask;
    TekkenVocabSlot* tbl = dst->slots;
    const size_t m = dst->mask;
    const uint32_t rp1_new = tid + 1u;

    for (;;) {
        TekkenVocabSlot* s = &tbl[idx];
        uint32_t cur = __atomic_load_n(&s->rank_plus_1, __ATOMIC_ACQUIRE);
        if (cur == 0u) {
            uint32_t expected = 0u;
            if (__atomic_compare_exchange_n(
                    &s->rank_plus_1, &expected, HALO_CLAIMING_RANK, 1, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                s->key_or_hash = key_or_hash;
                s->meta = meta;
                __atomic_store_n(&s->rank_plus_1, rp1_new, __ATOMIC_RELEASE);
                return;
            }
            cur = expected;
        }
        while (cur == HALO_CLAIMING_RANK) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            sched_yield();
#endif
            cur = __atomic_load_n(&s->rank_plus_1, __ATOMIC_ACQUIRE);
        }
        if (s->key_or_hash == key_or_hash && (s->meta & 0xFFu) == len) {
            if (len <= 8u || memcmp(dst->arena + (s->meta >> 8u), long_ptr, len) == 0) {
                while (rp1_new < cur) {
                    if (__atomic_compare_exchange_n(
                            &s->rank_plus_1, &cur, rp1_new, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                        break;
                    }
                }
                return;
            }
        }
        idx = (idx + 1u) & m;
    }
}

static void insert_slot_serial(
    TekkenVocabTable* dst,
    uint64_t key_or_hash,
    uint32_t tid,
    uint32_t meta,
    uint32_t len,
    const uint8_t* long_ptr) {
    uint64_t h = (len <= 8u) ? tekken_crc32c_u64_len(key_or_hash, len) : key_or_hash;
    size_t idx = (size_t)h & dst->mask;
    TekkenVocabSlot* tbl = dst->slots;
    const size_t m = dst->mask;
    const uint32_t rp1_new = tid + 1u;

    for (;;) {
        TekkenVocabSlot* s = &tbl[idx];
        if (s->rank_plus_1 == 0u) {
            s->key_or_hash = key_or_hash;
            s->meta = meta;
            s->rank_plus_1 = rp1_new;
            return;
        }
        if (s->key_or_hash == key_or_hash && (s->meta & 0xFFu) == len) {
            if (len <= 8u || memcmp(dst->arena + (s->meta >> 8u), long_ptr, len) == 0) {
                if (rp1_new < s->rank_plus_1) s->rank_plus_1 = rp1_new;
                return;
            }
        }
        idx = (idx + 1u) & m;
    }
}

static void* scatter_vocab_worker(void* arg) {
    ScatterWorkerCtx* sc = (ScatterWorkerCtx*)arg;
    const ParseWorkerCtx* w = sc->src;
    TekkenVocabTable* dst = sc->dst;
    const size_t abase = sc->arena_base;

    for (size_t i = 0u; i < w->entries_len; ++i) {
        const ParsedEntry* e = &w->entries[i];
        uint32_t len = e->meta & 0xFFu;
        uint32_t meta = e->meta;
        const uint8_t* long_ptr = NULL;
        if (len > 8u) {
            uint32_t global_off = (uint32_t)(abase + (e->meta >> 8u));
            meta = (global_off << 8u) | len;
            long_ptr = dst->arena + global_off;
        }
        if (sc->parallel) {
            insert_slot_parallel(dst, e->key_or_hash, e->tid, meta, len, long_ptr);
        } else {
            insert_slot_serial(dst, e->key_or_hash, e->tid, meta, len, long_ptr);
        }
    }
    return NULL;
}

static int parse_added_tokens(const char* s, size_t n, TekkenSpecialTokens* out) {
    memset(out, 0, sizeof(*out));
    size_t at_pos = mem_find(s, n, "\"added_tokens\"", 0u);
    if (at_pos == SIZE_MAX) return 1;
    const char* lb = (const char*)memchr(s + at_pos, '[', n - at_pos);
    if (!lb) return 1;

    size_t p = (size_t)(lb - s) + 1u;
    ByteBuf spec_bytes = {NULL, 0u, 0u};
    int32_t* spec_offs = (int32_t*)malloc(64u * sizeof(int32_t));
    uint32_t* spec_ids = (uint32_t*)malloc(64u * sizeof(uint32_t));
    uint8_t* spec_flags = (uint8_t*)malloc(64u * sizeof(uint8_t));
    size_t cap = 64u;
    size_t count = 0u;
    if (!spec_offs || !spec_ids || !spec_flags) goto fail;
    spec_offs[0] = 0;

    ByteBuf key_buf = {NULL, 0u, 0u};
    ByteBuf content_buf = {NULL, 0u, 0u};
    ByteBuf val_buf = {NULL, 0u, 0u};

    while (p < n) {
        skip_ws(s, n, &p);
        if (p >= n || s[p] == ']') break;
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '{') break;
        ++p;

        uint32_t id = 0u;
        int has_id = 0;
        const char* content_ptr = NULL;
        size_t content_len = 0u;
        uint8_t flags = 0u;

        while (p < n) {
            skip_ws(s, n, &p);
            if (p >= n || s[p] == '}') { ++p; break; }
            if (s[p] == ',') { ++p; continue; }
            if (s[p] != '"') goto fail_inner;
            ++p;
            const char* kptr = NULL;
            size_t klen = 0u;
            if (!parse_json_string_simd(s, n, &p, &key_buf, &kptr, &klen)) goto fail_inner;
            skip_ws(s, n, &p);
            if (p >= n || s[p] != ':') goto fail_inner;
            ++p;
            skip_ws(s, n, &p);

            if (klen == 2u && memcmp(kptr, "id", 2u) == 0) {
                if (!parse_u32_swar(s, n, &p, &id)) goto fail_inner;
                has_id = 1;
            } else if (klen == 7u && memcmp(kptr, "content", 7u) == 0) {
                if (p >= n || s[p] != '"') goto fail_inner;
                ++p;
                if (!parse_json_string_simd(s, n, &p, &content_buf, &content_ptr, &content_len)) {
                    goto fail_inner;
                }
            } else if ((klen == 11u && memcmp(kptr, "single_word", 11u) == 0) ||
                       (klen == 6u && memcmp(kptr, "lstrip", 6u) == 0) ||
                       (klen == 6u && memcmp(kptr, "rstrip", 6u) == 0) ||
                       (klen == 7u && memcmp(kptr, "special", 7u) == 0)) {
                int bval = (p < n && s[p] == 't');
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) ++p;
                if (bval) {
                    if (klen == 11u) flags |= HALO_TOK_FLAG_SINGLE_WORD;
                    else if (kptr[0] == 'l') flags |= HALO_TOK_FLAG_LSTRIP;
                    else if (kptr[0] == 'r') flags |= HALO_TOK_FLAG_RSTRIP;
                    else flags |= HALO_TOK_FLAG_SPECIAL;
                }
            } else if (p < n && s[p] == '"') {
                ++p;
                const char* vptr = NULL;
                size_t vlen = 0u;
                if (!parse_json_string_simd(s, n, &p, &val_buf, &vptr, &vlen)) goto fail_inner;
            } else {
                while (p < n && s[p] != ',' && s[p] != '}') ++p;
            }
        }

        if (has_id && content_len > 0u) {
            if (count + 1u >= cap) {
                size_t nc = cap << 1u;
                int32_t* no = (int32_t*)realloc(spec_offs, (nc + 1u) * sizeof(int32_t));
                uint32_t* ni = (uint32_t*)realloc(spec_ids, nc * sizeof(uint32_t));
                uint8_t* nf = (uint8_t*)realloc(spec_flags, nc * sizeof(uint8_t));
                if (!no || !ni || !nf) {
                    if (no) spec_offs = no;
                    if (ni) spec_ids = ni;
                    if (nf) spec_flags = nf;
                    goto fail_inner;
                }
                spec_offs = no;
                spec_ids = ni;
                spec_flags = nf;
                cap = nc;
            }
            if (!bytebuf_append(&spec_bytes, content_ptr, content_len)) goto fail_inner;
            spec_offs[count + 1u] = (int32_t)spec_bytes.len;
            spec_ids[count] = id;
            spec_flags[count] = flags;
            ++count;
        }
    }

    free(key_buf.data);
    free(content_buf.data);
    free(val_buf.data);

    out->bytes = spec_bytes.data;
    out->bytes_len = spec_bytes.len;
    out->offs = spec_offs;
    out->ids = spec_ids;
    out->flags = spec_flags;
    out->count = (int32_t)count;
    return 1;

fail_inner:
    free(key_buf.data);
    free(content_buf.data);
    free(val_buf.data);
fail:
    free(spec_bytes.data);
    free(spec_offs);
    free(spec_ids);
    free(spec_flags);
    return 0;
}

int tekken_vocab_parse_json_buffer(
    const char* s,
    size_t n,
    int include_specials,
    int require_v15,
    int n_threads,
    TekkenVocabTable* out_vocab,
    TekkenSpecialTokens* out_specials) {
    if (!s || n == 0u || !out_vocab) return -1;
    memset(out_vocab, 0, sizeof(*out_vocab));
    if (out_specials) memset(out_specials, 0, sizeof(*out_specials));

    size_t model_pos = mem_find(s, n, "\"model\"", 0u);
    if (model_pos == SIZE_MAX) return -1;
    size_t vocab_pos = mem_find(s, n, "\"vocab\"", model_pos);
    if (vocab_pos == SIZE_MAX) return -1;

    if (require_v15) {
        if (!json_slice_has_kv(s, 0u, model_pos, "\"normalizer\"", "null")) return -1;
        size_t pre_pos = mem_find(s, n, "\"pre_tokenizer\"", 0u);
        if (pre_pos == SIZE_MAX || pre_pos >= model_pos) return -1;
        const char* kJsonRegex =
            "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
        size_t rx_pos = mem_find(s, n, kJsonRegex, pre_pos);
        if (rx_pos == SIZE_MAX || rx_pos >= model_pos) return -1;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"behavior\"", "\"Isolated\"")) return -1;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"invert\"", "false")) return -1;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"type\"", "\"ByteLevel\"")) return -1;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"add_prefix_space\"", "false")) return -1;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"use_regex\"", "false")) return -1;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"type\"", "\"BPE\"")) return -1;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"ignore_merges\"", "true")) return -1;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"dropout\"", "null")) return -1;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"byte_fallback\"", "false")) return -1;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"fuse_unk\"", "false")) return -1;
    }

    if (include_specials && out_specials) {
        if (!parse_added_tokens(s, n, out_specials)) return -1;
    }

    const char* lbrace = (const char*)memchr(s + vocab_pos, '{', n - vocab_pos);
    if (!lbrace) goto fail_cleanup;
    const size_t vocab_start = (size_t)(lbrace - s) + 1u;

    size_t vocab_end = 0u;
    size_t cuts[HALO_MAX_VOCAB_THREADS + 1];
    int T = 1;
    if (!find_vocab_end_and_cuts(s, vocab_start, n, n_threads, &vocab_end, cuts, &T)) {
        goto fail_cleanup;
    }

    const int16_t* u2b = get_gpt2_u2b();
    ParseWorkerCtx workers[HALO_MAX_VOCAB_THREADS];
    memset(workers, 0, sizeof(workers));
    for (int t = 0; t < T; ++t) {
        workers[t].buf = s;
        workers[t].slice_start = cuts[t];
        workers[t].slice_end = cuts[t + 1];
        workers[t].u2b = u2b;
    }

    if (T == 1) {
        parse_vocab_worker(&workers[0]);
    } else {
        pthread_t threads[HALO_MAX_VOCAB_THREADS];
        int spawned = 0;
        for (int t = 1; t < T; ++t) {
            if (pthread_create(&threads[t], NULL, parse_vocab_worker, &workers[t]) == 0) {
                ++spawned;
            } else {
                parse_vocab_worker(&workers[t]);
                threads[t] = (pthread_t)0;
            }
        }
        parse_vocab_worker(&workers[0]);
        for (int t = 1; t < T; ++t) {
            if (spawned > 0 && threads[t]) pthread_join(threads[t], NULL);
        }
    }

    int any_failed = 0;
    size_t total_ge3 = 0u;
    size_t total_arena = 0u;
    size_t total_entries = 0u;
    uint32_t max_len = 0u;
    size_t arena_bases[HALO_MAX_VOCAB_THREADS];

    for (int t = 0; t < T; ++t) {
        if (workers[t].failed) any_failed = 1;
        arena_bases[t] = total_arena;
        total_arena += workers[t].local_arena.len;
        total_ge3 += workers[t].entries_len;
        total_entries += workers[t].total_vocab_entries;
        if (workers[t].max_token_len > max_len) max_len = workers[t].max_token_len;
    }

    if (any_failed || total_arena >= (1u << 24u)) {
        for (int t = 0; t < T; ++t) {
            free(workers[t].entries);
            free(workers[t].smalls);
            free(workers[t].local_arena.data);
        }
        goto fail_cleanup;
    }

    // Power-of-2 capacity with <= 50% load factor (for Mistral ~126k tokens -> 2^18 = 262,144 slots).
    size_t cap = 1024u;
    while (cap < total_ge3 * 2u) cap <<= 1u;

    out_vocab->ascii2_lut = (uint32_t*)calloc(16384u, sizeof(uint32_t));
    out_vocab->pair2_id = (uint32_t*)calloc(65536u, sizeof(uint32_t));
    out_vocab->slots = (TekkenVocabSlot*)calloc(cap, sizeof(TekkenVocabSlot));
    out_vocab->arena = (uint8_t*)malloc(total_arena + 8u);
    if (!out_vocab->ascii2_lut || !out_vocab->pair2_id || !out_vocab->slots || !out_vocab->arena) {
        for (int t = 0; t < T; ++t) {
            free(workers[t].entries);
            free(workers[t].smalls);
            free(workers[t].local_arena.data);
        }
        goto fail_cleanup;
    }

    out_vocab->capacity = cap;
    out_vocab->mask = cap - 1u;
    out_vocab->arena_size = total_arena;
    out_vocab->max_token_len = max_len;
    out_vocab->total_vocab_entries = total_entries;

    // Copy thread-local arenas into global arena and merge 1-byte / 2-byte tables.
    for (int t = 0; t < T; ++t) {
        if (workers[t].local_arena.len > 0u) {
            memcpy(out_vocab->arena + arena_bases[t], workers[t].local_arena.data, workers[t].local_arena.len);
        }
        for (size_t i = 0u; i < workers[t].smalls_len; ++i) {
            const SmallEntry* se = &workers[t].smalls[i];
            uint32_t rp1 = se->tid + 1u;
            if (se->len == 1u) {
                uint32_t* slot = &out_vocab->byte_to_id[se->key];
                if (*slot == 0u || rp1 < *slot) *slot = rp1;
            } else {
                uint32_t* slot = &out_vocab->pair2_id[se->key];
                if (*slot == 0u || rp1 < *slot) *slot = rp1;
                uint8_t b0 = (uint8_t)(se->key & 0xFFu);
                uint8_t b1 = (uint8_t)(se->key >> 8u);
                if (((b0 | b1) & 0x80u) == 0u) {
                    uint32_t* aslot = &out_vocab->ascii2_lut[((uint32_t)b0 << 7u) | (uint32_t)b1];
                    if (*aslot == 0u || rp1 < *aslot) *aslot = rp1;
                }
            }
        }
    }

    // Parallel lock-free scatter into the pre-zeroed 2^18 open-addressed hash table.
    ScatterWorkerCtx sc[HALO_MAX_VOCAB_THREADS];
    int parallel_scatter = (T > 1 && total_ge3 >= 8192u);
    for (int t = 0; t < T; ++t) {
        sc[t].src = &workers[t];
        sc[t].dst = out_vocab;
        sc[t].arena_base = arena_bases[t];
        sc[t].parallel = parallel_scatter;
    }

    if (!parallel_scatter) {
        for (int t = 0; t < T; ++t) scatter_vocab_worker(&sc[t]);
    } else {
        pthread_t threads[HALO_MAX_VOCAB_THREADS];
        int spawned = 0;
        for (int t = 1; t < T; ++t) {
            if (pthread_create(&threads[t], NULL, scatter_vocab_worker, &sc[t]) == 0) {
                ++spawned;
            } else {
                scatter_vocab_worker(&sc[t]);
                threads[t] = (pthread_t)0;
            }
        }
        scatter_vocab_worker(&sc[0]);
        for (int t = 1; t < T; ++t) {
            if (spawned > 0 && threads[t]) pthread_join(threads[t], NULL);
        }
    }

    for (int t = 0; t < T; ++t) {
        free(workers[t].entries);
        free(workers[t].smalls);
        free(workers[t].local_arena.data);
    }

    // Verify all 256 single bytes are present for byte-level BPE.
    for (size_t i = 0u; i < 256u; ++i) {
        if (out_vocab->byte_to_id[i] == 0u) goto fail_cleanup;
    }
    return 0;

fail_cleanup:
    tekken_vocab_free(out_vocab);
    if (out_specials) tekken_specials_free(out_specials);
    return -1;
}

int tekken_vocab_parse_json_file(
    const char* path,
    int include_specials,
    int require_v15,
    int n_threads,
    TekkenVocabTable* out_vocab,
    TekkenSpecialTokens* out_specials) {
    if (!path || !out_vocab) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    size_t n = (size_t)st.st_size;
    void* mapped = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;

    int rc = tekken_vocab_parse_json_buffer(
        (const char*)mapped, n, include_specials, require_v15, n_threads, out_vocab, out_specials);
    munmap(mapped, n);
    return rc;
}

void tekken_vocab_free(TekkenVocabTable* v) {
    if (!v) return;
    free(v->ascii2_lut);
    free(v->pair2_id);
    free(v->slots);
    free(v->arena);
    memset(v, 0, sizeof(*v));
}

void tekken_specials_free(TekkenSpecialTokens* s) {
    if (!s) return;
    free(s->bytes);
    free(s->offs);
    free(s->ids);
    free(s->flags);
    memset(s, 0, sizeof(*s));
}
