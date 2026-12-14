// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Minimal freestanding C11 AVX2/SSE2 shim replacing <immintrin.h> (~75,000 lines) for ~50ms cold gcc compiles.
// Uses GCC/Clang vector_size extensions and direct builtins; compiles cleanly under -march=x86-64,
// -march=x86-64-v2, and -march=x86-64-v3 with __attribute__((target("avx2"))).

#ifndef HALO_TEKKEN_MINI_AVX2_H
#define HALO_TEKKEN_MINI_AVX2_H

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))

#include <stdint.h>
#include <string.h>

typedef long long halo_m256i __attribute__((__vector_size__(32), __may_alias__));
typedef long long halo_m128i __attribute__((__vector_size__(16), __may_alias__));
typedef char halo_v32qi __attribute__((__vector_size__(32), __may_alias__));
typedef unsigned char halo_v32qu __attribute__((__vector_size__(32), __may_alias__));
typedef short halo_v16hi __attribute__((__vector_size__(32), __may_alias__));
typedef char halo_v16qi __attribute__((__vector_size__(16), __may_alias__));

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_loadu_si256(const void* p) {
    halo_m256i r;
    memcpy(&r, p, 32);
    return r;
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_setzero_si256(void) {
    halo_m256i r = {0, 0, 0, 0};
    return r;
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_set1_epi8(char a) {
    halo_v32qi r = {a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a,
                    a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a};
    return (halo_m256i)r;
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_setr_epi8(
    char q00, char q01, char q02, char q03, char q04, char q05, char q06, char q07,
    char q08, char q09, char q10, char q11, char q12, char q13, char q14, char q15,
    char q16, char q17, char q18, char q19, char q20, char q21, char q22, char q23,
    char q24, char q25, char q26, char q27, char q28, char q29, char q30, char q31) {
    halo_v32qi r = {q00, q01, q02, q03, q04, q05, q06, q07, q08, q09, q10, q11, q12, q13, q14, q15,
                    q16, q17, q18, q19, q20, q21, q22, q23, q24, q25, q26, q27, q28, q29, q30, q31};
    return (halo_m256i)r;
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_and_si256(halo_m256i a, halo_m256i b) { return a & b; }

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_or_si256(halo_m256i a, halo_m256i b) { return a | b; }

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_sub_epi8(halo_m256i a, halo_m256i b) {
    return (halo_m256i)((halo_v32qu)a - (halo_v32qu)b);
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_cmpeq_epi8(halo_m256i a, halo_m256i b) {
    return (halo_m256i)((halo_v32qi)a == (halo_v32qi)b);
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_cmpgt_epi8(halo_m256i a, halo_m256i b) {
    return (halo_m256i)((halo_v32qi)a > (halo_v32qi)b);
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_shuffle_epi8(halo_m256i a, halo_m256i b) {
    return (halo_m256i)__builtin_ia32_pshufb256((halo_v32qi)a, (halo_v32qi)b);
}

static __inline__ halo_m256i __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_srli_epi16(halo_m256i a, int count) {
    return (halo_m256i)__builtin_ia32_psrlwi256((halo_v16hi)a, count);
}

static __inline__ int __attribute__((__always_inline__, __target__("avx2")))
halo_mm256_movemask_epi8(halo_m256i a) {
    return __builtin_ia32_pmovmskb256((halo_v32qi)a);
}

static __inline__ halo_m128i __attribute__((__always_inline__))
halo_mm_loadu_si128(const void* p) {
    halo_m128i r;
    memcpy(&r, p, 16);
    return r;
}

static __inline__ halo_m128i __attribute__((__always_inline__))
halo_mm_set1_epi8(char a) {
    halo_v16qi r = {a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a};
    return (halo_m128i)r;
}

static __inline__ halo_m128i __attribute__((__always_inline__))
halo_mm_cmpeq_epi8(halo_m128i a, halo_m128i b) {
    return (halo_m128i)((halo_v16qi)a == (halo_v16qi)b);
}

static __inline__ halo_m128i __attribute__((__always_inline__))
halo_mm_or_si128(halo_m128i a, halo_m128i b) { return a | b; }

static __inline__ int __attribute__((__always_inline__))
halo_mm_movemask_epi8(halo_m128i a) {
    return __builtin_ia32_pmovmskb128((halo_v16qi)a);
}

#endif  // x86_64 GCC/Clang
#endif  // HALO_TEKKEN_MINI_AVX2_H
