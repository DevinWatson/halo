// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 TU: Tekken v15 scalar + AVX2 pre-tokenizer implementations.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tekken_pretok.h"

__attribute__((visibility("hidden")))
size_t halo_next_token_scalar_utf8(
    const uint8_t* data, size_t len, size_t pos, const HaloUnicodeTable* tbl) {
    size_t adv0 = 0;
    uint8_t c0 = halo_decode_utf8_class(data, len, pos, tbl, &adv0);
    size_t p_next = pos + adv0;

    if (c0 == HALO_CLS_NUM) return p_next;
    if (c0 == HALO_CLS_NL) {
        size_t cur = p_next, last_nl_end = p_next;
        while (cur < len) {
            size_t adv = 0;
            uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
            if (!halo_cls_is_ws_any(c)) break;
            cur += adv;
            if (c == HALO_CLS_NL) last_nl_end = cur;
        }
        return last_nl_end;
    }
    if (c0 == HALO_CLS_LOWER) {
        size_t cur = p_next;
        while (cur < len) {
            size_t adv = 0;
            uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
            if (!halo_cls_is_L(c)) break;
            cur += adv;
        }
        return cur;
    }
    if (c0 == HALO_CLS_UPPER || c0 == HALO_CLS_CASELESS_L) {
        size_t b1_end = halo_match_U_star_L_plus(data, len, pos, tbl);
        if (b1_end > pos) return b1_end;
        size_t cur = p_next;
        while (cur < len) {
            size_t adv = 0;
            uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
            if (c != HALO_CLS_UPPER) break;
            cur += adv;
        }
        return cur;
    }
    if (p_next < len) {
        size_t b1_end = halo_match_U_star_L_plus(data, len, p_next, tbl);
        if (b1_end > p_next) return b1_end;
    }
    if (c0 == HALO_CLS_MARK) return p_next;
    if (p_next < len) {
        size_t adv1 = 0;
        uint8_t c1 = halo_decode_utf8_class(data, len, p_next, tbl, &adv1);
        if (c1 == HALO_CLS_UPPER) {
            size_t cur = p_next + adv1;
            while (cur < len) {
                size_t adv = 0;
                uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
                if (c != HALO_CLS_UPPER) break;
                cur += adv;
            }
            return cur;
        }
    }
    if (c0 == HALO_CLS_PUNCT || c0 == HALO_CLS_SLASH) {
        size_t cur = p_next;
        while (cur < len) {
            size_t adv = 0;
            uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
            if (!halo_cls_is_B4_body(c)) break;
            cur += adv;
        }
        while (cur < len) {
            size_t adv = 0;
            uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
            if (!halo_cls_is_B4_tail(c)) break;
            cur += adv;
        }
        return cur;
    }
    if (c0 == HALO_CLS_SPACE && p_next < len) {
        size_t adv1 = 0;
        uint8_t c1 = halo_decode_utf8_class(data, len, p_next, tbl, &adv1);
        if (halo_cls_is_B4_body(c1)) {
            size_t cur = p_next + adv1;
            while (cur < len) {
                size_t adv = 0;
                uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
                if (!halo_cls_is_B4_body(c)) break;
                cur += adv;
            }
            while (cur < len) {
                size_t adv = 0;
                uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
                if (!halo_cls_is_B4_tail(c)) break;
                cur += adv;
            }
            return cur;
        }
    }
    size_t cur = p_next, prev_end = pos, last_nl_end = 0;
    while (cur < len) {
        size_t adv = 0;
        uint8_t c = halo_decode_utf8_class(data, len, cur, tbl, &adv);
        if (!halo_cls_is_ws_any(c)) break;
        prev_end = cur;
        cur += adv;
        if (c == HALO_CLS_NL) last_nl_end = cur;
    }
    if (last_nl_end != 0u) return last_nl_end;
    if (cur == len) return cur;
    if (prev_end > pos) return prev_end;
    return cur;
}

#if HALO_TEKKEN_X86_64
static inline uint64_t halo_read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32u) | (uint64_t)eax;
}

static bool halo_avx2_supported_val = false;
static pthread_once_t halo_avx2_detect_once = PTHREAD_ONCE_INIT;

static void halo_detect_avx2_once(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) < 7u) return;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return;
    unsigned int osxsave_avx = (1u << 27u) | (1u << 28u);
    if ((ecx & osxsave_avx) != osxsave_avx) return;
    if ((halo_read_xcr0() & 0x6ULL) != 0x6ULL) return;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    halo_avx2_supported_val = (ebx & (1u << 5u)) != 0u;
}

static inline bool halo_pretok_cpu_supports_avx2(void) {
    pthread_once(&halo_avx2_detect_once, halo_detect_avx2_once);
    return halo_avx2_supported_val;
}
#else
static inline bool halo_pretok_cpu_supports_avx2(void) { return false; }
#endif


static void halo_pretokenize_scalar_impl(
    const uint8_t* data, size_t len, HaloPieceEmitFn emit, void* ctx) {
    const HaloUnicodeTable* tbl = halo_unicode_table();
    size_t pos = 0;
    while (pos < len) {
        size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
        emit(data + pos, next_pos - pos, ctx);
        pos = next_pos;
    }
}

#if HALO_TEKKEN_X86_64
__attribute__((target("avx2")))
static void halo_pretokenize_avx2_impl(
    const uint8_t* data, size_t len, HaloPieceEmitFn emit, void* ctx) {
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
            emit(data + pos, next_pos - pos, ctx);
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
            emit(data + win_base + bit, (size_t)(end_bit - bit), ctx);
            bit = end_bit;
        }
        pos = win_base + bit;
        if (bit == 0u) {
            size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
            emit(data + pos, next_pos - pos, ctx);
            pos = next_pos;
        }
    }
    while (pos < len) {
        size_t next_pos = halo_next_token_scalar_utf8(data, len, pos, tbl);
        emit(data + pos, next_pos - pos, ctx);
        pos = next_pos;
    }
}
#endif  // HALO_TEKKEN_X86_64

__attribute__((visibility("hidden")))
void halo_pretokenize_tekken_v15(
    const uint8_t* data, size_t len, HaloPieceEmitFn emit, void* ctx) {
    if (len == 0u) return;
#if HALO_TEKKEN_X86_64
    if (len >= 32u && halo_pretok_cpu_supports_avx2()) {
        halo_pretokenize_avx2_impl(data, len, emit, ctx);
        return;
    }
#endif
    halo_pretokenize_scalar_impl(data, len, emit, ctx);
}

