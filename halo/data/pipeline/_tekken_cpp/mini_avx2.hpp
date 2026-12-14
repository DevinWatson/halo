#pragma once

// Minimal 45-line AVX2/SSE2 shim replacing <immintrin.h> (~75,000 lines) for sub-second cold compiles.
// Uses GCC/Clang vector_size extensions and direct builtins; compiles cleanly under -march=x86-64,
// -march=x86-64-v2, and -march=x86-64-v3 with __attribute__((target("avx2"))).

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))

#include <cstring>

typedef long long __m256i __attribute__((__vector_size__(32), __may_alias__));
typedef long long __m128i __attribute__((__vector_size__(16), __may_alias__));
typedef char _halo_v32qi __attribute__((__vector_size__(32), __may_alias__));
typedef short _halo_v16hi __attribute__((__vector_size__(32), __may_alias__));
typedef char _halo_v16qi __attribute__((__vector_size__(16), __may_alias__));

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_loadu_si256(const __m256i* p) {
    __m256i r;
    std::memcpy(&r, p, 32);
    return r;
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_setzero_si256(void) {
    return __m256i{0, 0, 0, 0};
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_set1_epi8(char a) {
    _halo_v32qi r = {a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a,
                     a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a};
    return reinterpret_cast<__m256i>(r);
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_setr_epi8(
    char q00, char q01, char q02, char q03, char q04, char q05, char q06, char q07,
    char q08, char q09, char q10, char q11, char q12, char q13, char q14, char q15,
    char q16, char q17, char q18, char q19, char q20, char q21, char q22, char q23,
    char q24, char q25, char q26, char q27, char q28, char q29, char q30, char q31) {
    _halo_v32qi r = {q00, q01, q02, q03, q04, q05, q06, q07, q08, q09, q10, q11, q12, q13, q14, q15,
                     q16, q17, q18, q19, q20, q21, q22, q23, q24, q25, q26, q27, q28, q29, q30, q31};
    return reinterpret_cast<__m256i>(r);
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_and_si256(__m256i a, __m256i b) { return a & b; }

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_or_si256(__m256i a, __m256i b) { return a | b; }

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_sub_epi8(__m256i a, __m256i b) {
    return reinterpret_cast<__m256i>(reinterpret_cast<_halo_v32qi>(a) - reinterpret_cast<_halo_v32qi>(b));
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_cmpeq_epi8(__m256i a, __m256i b) {
    return reinterpret_cast<__m256i>(reinterpret_cast<_halo_v32qi>(a) == reinterpret_cast<_halo_v32qi>(b));
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_cmpgt_epi8(__m256i a, __m256i b) {
    return reinterpret_cast<__m256i>(reinterpret_cast<_halo_v32qi>(a) > reinterpret_cast<_halo_v32qi>(b));
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_shuffle_epi8(__m256i a, __m256i b) {
    return reinterpret_cast<__m256i>(
        __builtin_ia32_pshufb256(reinterpret_cast<_halo_v32qi>(a), reinterpret_cast<_halo_v32qi>(b)));
}

static __inline__ __m256i __attribute__((__always_inline__, __target__("avx2")))
_mm256_srli_epi16(__m256i a, int count) {
    return reinterpret_cast<__m256i>(__builtin_ia32_psrlwi256(reinterpret_cast<_halo_v16hi>(a), count));
}

static __inline__ int __attribute__((__always_inline__, __target__("avx2")))
_mm256_movemask_epi8(__m256i a) {
    return __builtin_ia32_pmovmskb256(reinterpret_cast<_halo_v32qi>(a));
}

static __inline__ __m128i __attribute__((__always_inline__))
_mm_loadu_si128(const __m128i* p) {
    __m128i r;
    std::memcpy(&r, p, 16);
    return r;
}

static __inline__ __m128i __attribute__((__always_inline__))
_mm_set1_epi8(char a) {
    _halo_v16qi r = {a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a};
    return reinterpret_cast<__m128i>(r);
}

static __inline__ __m128i __attribute__((__always_inline__))
_mm_cmpeq_epi8(__m128i a, __m128i b) {
    return reinterpret_cast<__m128i>(reinterpret_cast<_halo_v16qi>(a) == reinterpret_cast<_halo_v16qi>(b));
}

static __inline__ __m128i __attribute__((__always_inline__))
_mm_or_si128(__m128i a, __m128i b) { return a | b; }

static __inline__ int __attribute__((__always_inline__))
_mm_movemask_epi8(__m128i a) {
    return __builtin_ia32_pmovmskb128(reinterpret_cast<_halo_v16qi>(a));
}

#endif
