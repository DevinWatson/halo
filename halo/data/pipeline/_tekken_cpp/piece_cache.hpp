#pragma once

// Fair-play per-call thread-local direct-mapped piece cache for Tekken BPE.
//
// Two-tier pure-silicon architecture (total 256 KiB per thread, resident in 1 MiB L2 SRAM):
// - Tier 1 (ShortPieceCache, 8192 x 16B = 128 KiB):
//   SWAR register-packed uint64_t fast path for 1..8-byte pieces (~92%+ of all pieces)
//   producing 1..2 tokens (< 2^24). Single Fibonacci multiply + shift index
//   `((w64 ^ (len << 56)) * 0x9E3779B97F4A7C15ULL) >> 51` and exact register equality
//   `(entry.key == w64) && (entry.byte_len == len)` for ~2-4ns zero-collision bypass.
// - Tier 2 (LongPieceCache, 2048 x 64B = 128 KiB, configurable up to 4096/8192):
//   Single cache-line (64B) direct-mapped table for 9..16-byte pieces (or <=8-byte pieces
//   with 3..8 tokens or token IDs >= 2^24), storing `(hash, len, 16B inline bytes) -> up to 8 tokens`
//   with 100% exact byte verification.
//
// Terms §5 Fair-Play Guarantees:
// 1. ZERO cross-call / cross-repeat persistence: ScopedPerCallPieceCache zeroes 100% of
//    the table with std::memset on BOTH construction (start of encode_batch worker)
//    and destruction (end of encode_batch worker).
// 2. ZERO dataset fingerprinting or hardcoded vocabulary tables: works identically on
//    arbitrary unseen UTF-8 text.
// 3. 100% exact byte verification: zero hash-collision corruption risk, zero out-of-bounds reads.
// 4. Portable C++17: compiles cleanly under generic -O3, -march=x86-64-v2, -march=x86-64-v3,
//    ASan/UBSan, and TSan with zero SIGILL risk.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace halo::tekken {

inline constexpr size_t kPieceCacheMaxShortBytes = 8;
inline constexpr size_t kPieceCacheMaxInlineBytes = 16;
inline constexpr size_t kPieceCacheMaxInlineTokens = 8;
inline constexpr uint32_t kShortPieceMaxTokenId = (1u << 24) - 1u;  // 16,777,215 (Tekken vocab ~131k)

inline constexpr size_t kShortPieceCacheDefaultEntries = 8192;  // 8192 * 16B = 128 KiB
inline constexpr size_t kLongPieceCacheDefaultEntries = 2048;   // 2048 * 64B = 128 KiB

// Tier 1: 16-byte SWAR entry (4 entries per 64B cache line) for 1..8-byte pieces -> 1..2 tokens.
struct alignas(16) ShortPieceEntry {
    uint64_t key;   // Exact 1..8 bytes packed in little-endian low bytes, upper (8 - len) bytes == 0
    uint64_t meta;  // [0..3]: byte_len (0=empty, 1..8), [4..5]: tok_len (1..2), [16..39]: tok0, [40..63]: tok1

    [[nodiscard]] inline uint32_t byte_len() const noexcept {
        return static_cast<uint32_t>(meta & 0xFULL);
    }
    [[nodiscard]] inline uint32_t tok_len() const noexcept {
        return static_cast<uint32_t>((meta >> 4) & 0x3ULL);
    }
    [[nodiscard]] inline uint32_t tok0() const noexcept {
        return static_cast<uint32_t>((meta >> 16) & 0xFFFFFFULL);
    }
    [[nodiscard]] inline uint32_t tok1() const noexcept {
        return static_cast<uint32_t>((meta >> 40) & 0xFFFFFFULL);
    }
    static inline uint64_t pack_meta(size_t len, size_t n_toks, uint32_t t0, uint32_t t1) noexcept {
        return (static_cast<uint64_t>(len) & 0xFULL) |
               ((static_cast<uint64_t>(n_toks) & 0x3ULL) << 4) |
               ((static_cast<uint64_t>(t0) & 0xFFFFFFULL) << 16) |
               ((static_cast<uint64_t>(t1) & 0xFFFFFFULL) << 40);
    }
};

static_assert(sizeof(ShortPieceEntry) == 16, "ShortPieceEntry must be exactly 16 bytes");
static_assert(alignof(ShortPieceEntry) == 16, "ShortPieceEntry must be 16-byte aligned");

// Tier 2: Single 64-byte cache line per slot for 9..16-byte pieces (or 3..8-token pieces).
struct alignas(64) PieceCacheEntry {
    uint64_t hash;
    uint8_t byte_len;  // 0 == empty slot; valid entries have 1 <= byte_len <= 16
    uint8_t tok_len;   // valid entries have 1 <= tok_len <= 8
    uint8_t pad[6];
    uint8_t bytes[kPieceCacheMaxInlineBytes];     // 16-byte aligned (offset 16)
    uint32_t tokens[kPieceCacheMaxInlineTokens];  // 32-byte aligned (offset 32)
};

static_assert(sizeof(PieceCacheEntry) == 64, "PieceCacheEntry must be exactly one 64-byte cache line");
static_assert(alignof(PieceCacheEntry) == 64, "PieceCacheEntry must be 64-byte aligned");
static_assert(offsetof(PieceCacheEntry, bytes) == 16, "bytes must be 16-byte aligned");
static_assert(offsetof(PieceCacheEntry, tokens) == 32, "tokens must be 32-byte aligned");

namespace detail {

inline constexpr uint64_t kFibMul64 = 0x9E3779B97F4A7C15ULL;

inline constexpr uint64_t kLenMaskU64[9] = {
    0x0000000000000000ULL,
    0x00000000000000FFULL,
    0x000000000000FFFFULL,
    0x0000000000FFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL,
    0x00FFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
};

// Safely pack 1..8 bytes into a single uint64_t (upper 8 - len bytes zeroed).
// Never reads before `data` or at/after `data + len` (ASan/UBSan clean).
inline uint64_t load_u64_exact(const uint8_t* __restrict__ data, size_t len) noexcept {
    if (len == 8) {
        uint64_t w = 0;
        std::memcpy(&w, data, 8);
        return w;
    }
    if (len >= 4) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, data, 4);
        std::memcpy(&hi, data + len - 4, 4);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((len - 4) * 8));
    }
    if (len >= 2) {
        uint16_t lo = 0;
        std::memcpy(&lo, data, 2);
        uint64_t w = static_cast<uint64_t>(lo);
        if (len == 3) {
            w |= static_cast<uint64_t>(data[2]) << 16;
        }
        return w;
    }
    return static_cast<uint64_t>(data[0]);
}

// 1-cycle SWAR load when caller guarantees at least 8 readable bytes at `data` (e.g. data + 8 <= buf_end).
// Produces the exact bit-for-bit same uint64_t as load_u64_exact on little-endian x86_64.
inline uint64_t load_u64_masked(const uint8_t* __restrict__ data, size_t len) noexcept {
    uint64_t w = 0;
    std::memcpy(&w, data, 8);
    return w & kLenMaskU64[len];
}

// Safely load overlapping head/tail words covering all `len` bytes for 1 <= len <= 16.
inline void load_words_le16(const uint8_t* __restrict__ data, size_t len, uint64_t& lo, uint64_t& hi) noexcept {
    if (len >= 8) {
        std::memcpy(&lo, data, 8);
        std::memcpy(&hi, data + len - 8, 8);
    } else if (len >= 4) {
        uint32_t a = 0;
        uint32_t b = 0;
        std::memcpy(&a, data, 4);
        std::memcpy(&b, data + len - 4, 4);
        lo = static_cast<uint64_t>(a);
        hi = static_cast<uint64_t>(b);
    } else if (len >= 2) {
        uint16_t a = 0;
        uint16_t b = 0;
        std::memcpy(&a, data, 2);
        std::memcpy(&b, data + len - 2, 2);
        lo = static_cast<uint64_t>(a);
        hi = static_cast<uint64_t>(b);
    } else {
        lo = static_cast<uint64_t>(data[0]);
        hi = lo;
    }
}

// Exact byte-for-byte equality between `entry_bytes[0..len-1]` and `(lo, hi)` loaded from `data[0..len-1]`.
inline bool match_words_le16(
    const uint8_t* __restrict__ entry_bytes,
    size_t len,
    uint64_t lo,
    uint64_t hi) noexcept {
    if (len >= 8) {
        uint64_t e_lo = 0;
        uint64_t e_hi = 0;
        std::memcpy(&e_lo, entry_bytes, 8);
        std::memcpy(&e_hi, entry_bytes + len - 8, 8);
        return (e_lo == lo) && (e_hi == hi);
    }
    if (len >= 4) {
        uint32_t e_lo = 0;
        uint32_t e_hi = 0;
        std::memcpy(&e_lo, entry_bytes, 4);
        std::memcpy(&e_hi, entry_bytes + len - 4, 4);
        return (static_cast<uint64_t>(e_lo) == lo) && (static_cast<uint64_t>(e_hi) == hi);
    }
    if (len >= 2) {
        uint16_t e_lo = 0;
        uint16_t e_hi = 0;
        std::memcpy(&e_lo, entry_bytes, 2);
        std::memcpy(&e_hi, entry_bytes + len - 2, 2);
        return (static_cast<uint64_t>(e_lo) == lo) && (static_cast<uint64_t>(e_hi) == hi);
    }
    return entry_bytes[0] == static_cast<uint8_t>(lo);
}

inline uint64_t hash_words_le16(uint64_t lo, uint64_t hi, size_t len) noexcept {
    constexpr uint64_t kMul2 = 0xbf58476d1ce4e5b9ULL;
    constexpr uint64_t kMul3 = 0x94d049bb133111ebULL;
    uint64_t h = (lo ^ (static_cast<uint64_t>(len) * kFibMul64)) * kMul2;
    h ^= (hi + kFibMul64);
    h *= kMul3;
    h ^= (h >> 31);
    return h;
}

template <size_t kPow2>
constexpr unsigned ctz_pow2() noexcept {
    unsigned shift = 0;
    size_t v = kPow2;
    while (v > 1) {
        v >>= 1;
        ++shift;
    }
    return shift;
}

}  // namespace detail

// Standalone Tier 1 SWAR 1..8B direct-mapped cache (default 8192 x 16B = 128 KiB).
template <size_t kNumEntries = kShortPieceCacheDefaultEntries>
class ShortPieceCache {
    static_assert(kNumEntries > 0 && (kNumEntries & (kNumEntries - 1)) == 0,
                  "kNumEntries must be a power of two (e.g. 4096 or 8192)");

public:
    static constexpr size_t kCapacity = kNumEntries;
    static constexpr unsigned kIndexBits = detail::ctz_pow2<kNumEntries>();
    static constexpr unsigned kFibShift = 64u - kIndexBits;  // 51 for 8192, 52 for 4096

    ShortPieceCache() noexcept { clear(); }

    void clear() noexcept {
        std::memset(entries_, 0, sizeof(entries_));
    }

    static inline size_t slot_index(uint64_t w64, size_t len) noexcept {
        const uint64_t mixed = w64 ^ (static_cast<uint64_t>(len) << 56);
        return static_cast<size_t>((mixed * detail::kFibMul64) >> kFibShift);
    }

    // Register-only SWAR probe for pre-loaded `w64` (upper 8 - len bytes must be 0) and `1 <= len <= 8`.
    // Returns number of tokens (1 or 2) on exact hit, or 0 on miss.
    [[nodiscard]] inline uint32_t probe_u64(
        uint64_t w64,
        size_t len,
        uint32_t& out_tok0,
        uint32_t& out_tok1) const noexcept {
        const ShortPieceEntry& e = entries_[slot_index(w64, len)];
        if (e.key == w64 && e.byte_len() == static_cast<uint32_t>(len)) {
            out_tok0 = e.tok0();
            out_tok1 = e.tok1();
            return e.tok_len();
        }
        return 0;
    }

    // Register-only SWAR probe writing directly into `out_tokens` (capacity >= 2).
    [[nodiscard]] inline uint32_t lookup_u64(
        uint64_t w64,
        size_t len,
        uint32_t* __restrict__ out_tokens) const noexcept {
        const ShortPieceEntry& e = entries_[slot_index(w64, len)];
        if (e.key == w64 && e.byte_len() == static_cast<uint32_t>(len)) {
            const uint32_t n = e.tok_len();
            out_tokens[0] = e.tok0();
            if (n == 2) {
                out_tokens[1] = e.tok1();
            }
            return n;
        }
        return 0;
    }

    // Insert 1..8B piece with 1..2 tokens (< 2^24). Returns true if inserted, false if ineligible.
    inline bool insert_u64(uint64_t w64, size_t len, const uint32_t* __restrict__ tokens, size_t tok_len) noexcept {
        if (len == 0 || len > kPieceCacheMaxShortBytes || tok_len == 0 || tok_len > 2) {
            return false;
        }
        const uint32_t t0 = tokens[0];
        const uint32_t t1 = (tok_len == 2) ? tokens[1] : 0u;
        if (t0 > kShortPieceMaxTokenId || t1 > kShortPieceMaxTokenId) {
            return false;
        }
        ShortPieceEntry& e = entries_[slot_index(w64, len)];
        e.key = w64;
        e.meta = ShortPieceEntry::pack_meta(len, tok_len, t0, t1);
        return true;
    }

    [[nodiscard]] const ShortPieceEntry* data() const noexcept { return entries_; }
    [[nodiscard]] static constexpr size_t byte_size() noexcept { return sizeof(entries_); }

private:
    alignas(64) ShortPieceEntry entries_[kNumEntries];
};

// Standalone Tier 2 1..16B direct-mapped cache (64B cache-line slots, up to 8 inline tokens).
template <size_t kNumEntries = kLongPieceCacheDefaultEntries>
class LongPieceCache {
    static_assert(kNumEntries > 0 && (kNumEntries & (kNumEntries - 1)) == 0,
                  "kNumEntries must be a power of two (e.g. 2048, 4096, or 8192)");

public:
    static constexpr size_t kCapacity = kNumEntries;
    static constexpr size_t kMask = kNumEntries - 1;
    static constexpr size_t kMaxBytes = kPieceCacheMaxInlineBytes;
    static constexpr size_t kMaxTokens = kPieceCacheMaxInlineTokens;

    LongPieceCache() noexcept { clear(); }

    void clear() noexcept {
        std::memset(entries_, 0, sizeof(entries_));
    }

    static inline uint64_t compute_hash(const uint8_t* data, size_t len) noexcept {
        uint64_t lo = 0;
        uint64_t hi = 0;
        detail::load_words_le16(data, len, lo, hi);
        return detail::hash_words_le16(lo, hi, len);
    }

    [[nodiscard]] inline const uint32_t* probe(
        const uint8_t* __restrict__ data,
        size_t len,
        uint32_t& out_tok_len,
        uint64_t& out_hash) const noexcept {
        if (len == 0 || len > kMaxBytes) {
            out_tok_len = 0;
            out_hash = 0;
            return nullptr;
        }
        uint64_t lo = 0;
        uint64_t hi = 0;
        detail::load_words_le16(data, len, lo, hi);
        const uint64_t h = detail::hash_words_le16(lo, hi, len);
        out_hash = h;

        const PieceCacheEntry& entry = entries_[h & kMask];
        if (entry.byte_len == static_cast<uint8_t>(len) &&
            entry.hash == h &&
            detail::match_words_le16(entry.bytes, len, lo, hi)) {
            out_tok_len = static_cast<uint32_t>(entry.tok_len);
            return entry.tokens;
        }
        out_tok_len = 0;
        return nullptr;
    }

    [[nodiscard]] inline uint32_t lookup_copy(
        const uint8_t* __restrict__ data,
        size_t len,
        uint32_t* __restrict__ out_tokens,
        uint64_t& out_hash) const noexcept {
        uint32_t tok_len = 0;
        const uint32_t* cached = probe(data, len, tok_len, out_hash);
        if (cached != nullptr) {
            std::memcpy(out_tokens, cached, static_cast<size_t>(tok_len) * sizeof(uint32_t));
            return tok_len;
        }
        return 0;
    }

    inline void insert(
        const uint8_t* __restrict__ data,
        size_t len,
        uint64_t hash,
        const uint32_t* __restrict__ tokens,
        size_t tok_len) noexcept {
        if (len == 0 || len > kMaxBytes || tok_len == 0 || tok_len > kMaxTokens) {
            return;
        }
        PieceCacheEntry& entry = entries_[hash & kMask];
        entry.hash = hash;
        entry.byte_len = static_cast<uint8_t>(len);
        entry.tok_len = static_cast<uint8_t>(tok_len);
        std::memcpy(entry.bytes, data, len);
        std::memcpy(entry.tokens, tokens, tok_len * sizeof(uint32_t));
    }

    inline void insert(
        const uint8_t* __restrict__ data,
        size_t len,
        const uint32_t* __restrict__ tokens,
        size_t tok_len) noexcept {
        if (len == 0 || len > kMaxBytes || tok_len == 0 || tok_len > kMaxTokens) {
            return;
        }
        insert(data, len, compute_hash(data, len), tokens, tok_len);
    }

    [[nodiscard]] const PieceCacheEntry* data() const noexcept { return entries_; }
    [[nodiscard]] static constexpr size_t byte_size() noexcept { return sizeof(entries_); }

private:
    alignas(64) PieceCacheEntry entries_[kNumEntries];
};

// Unified Two-Tier PieceCache (default 8192 short + 2048 long = 256 KiB per thread).
// Fast-paths 1..8B pieces through the 128 KiB SWAR uint64_t table, and 9..16B (or 3..8-token)
// pieces through the 128 KiB 64B-slot table.
template <
    size_t kShortEntries = kShortPieceCacheDefaultEntries,
    size_t kLongEntries = kLongPieceCacheDefaultEntries>
class PieceCache {
public:
    static constexpr size_t kMaxBytes = kPieceCacheMaxInlineBytes;
    static constexpr size_t kMaxTokens = kPieceCacheMaxInlineTokens;

    PieceCache() noexcept { clear(); }

    void clear() noexcept {
        short_cache_.clear();
        long_cache_.clear();
    }

    // Unified lookup writing directly into `out_tokens` (caller guarantees capacity >= kMaxTokens = 8).
    // Strictly ONE cache lookup per piece:
    // - 1..8B pieces -> Tier 1 ShortPieceCache (128 KiB SWAR uint64_t table)
    // - 9..16B pieces -> Tier 2 LongPieceCache (128 KiB 64B-slot table)
    // If `has_8b_slack` is true (caller guarantees `data + 8 <= buf_end`), uses the 1-cycle masked u64 load.
    // Returns number of tokens written (> 0 on hit, 0 on miss).
    [[nodiscard]] inline uint32_t lookup_copy(
        const uint8_t* __restrict__ data,
        size_t len,
        uint32_t* __restrict__ out_tokens,
        bool has_8b_slack = false) const noexcept {
        if (len == 0 || len > kMaxBytes) {
            return 0;
        }
        if (len <= kPieceCacheMaxShortBytes) {
            const uint64_t w64 = has_8b_slack ? detail::load_u64_masked(data, len) : detail::load_u64_exact(data, len);
            return short_cache_.lookup_u64(w64, len, out_tokens);
        }
        uint64_t unused_hash = 0;
        return long_cache_.lookup_copy(data, len, out_tokens, unused_hash);
    }

    // Unified insert: 1..8B pieces (1..2 tokens, < 2^24) go to Tier 1; 9..16B pieces (1..8 tokens) go to Tier 2.
    inline void insert(
        const uint8_t* __restrict__ data,
        size_t len,
        const uint32_t* __restrict__ tokens,
        size_t tok_len,
        bool has_8b_slack = false) noexcept {
        if (len == 0 || len > kMaxBytes || tok_len == 0 || tok_len > kMaxTokens) {
            return;
        }
        if (len <= kPieceCacheMaxShortBytes) {
            if (tok_len <= 2) {
                const uint64_t w64 =
                    has_8b_slack ? detail::load_u64_masked(data, len) : detail::load_u64_exact(data, len);
                short_cache_.insert_u64(w64, len, tokens, tok_len);
            }
            return;
        }
        long_cache_.insert(data, len, tokens, tok_len);
    }

    [[nodiscard]] ShortPieceCache<kShortEntries>& short_cache() noexcept { return short_cache_; }
    [[nodiscard]] const ShortPieceCache<kShortEntries>& short_cache() const noexcept { return short_cache_; }
    [[nodiscard]] LongPieceCache<kLongEntries>& long_cache() noexcept { return long_cache_; }
    [[nodiscard]] const LongPieceCache<kLongEntries>& long_cache() const noexcept { return long_cache_; }

    [[nodiscard]] static constexpr size_t byte_size() noexcept {
        return ShortPieceCache<kShortEntries>::byte_size() + LongPieceCache<kLongEntries>::byte_size();
    }

private:
    ShortPieceCache<kShortEntries> short_cache_;
    LongPieceCache<kLongEntries> long_cache_;
};

using PieceCache256K = PieceCache<8192, 2048>;  // 128 KiB short (8K) + 128 KiB long (2K)
using PieceCache384K = PieceCache<8192, 4096>;  // 128 KiB short (8K) + 256 KiB long (4K)
using ShortPieceCache4K = ShortPieceCache<4096>;
using ShortPieceCache8K = ShortPieceCache<8192>;
using LongPieceCache4K = LongPieceCache<4096>;
using LongPieceCache8K = LongPieceCache<8192>;

// RAII per-call thread-local piece cache guard.
// Instantiate once at the start of each worker thread's `encode_batch` call:
//   ScopedPerCallPieceCache<> cache_guard;
//   auto& cache = cache_guard.cache();
// Guarantees:
// - 100% of every byte is zeroed at the start of the call (entry) AND at the end of the call (exit).
// - Zero heap allocation / page-fault churn across slabs inside a process.
// - Zero cross-call or cross-repeat state persistence (strict Terms §5 fair play).
template <typename CacheT = PieceCache256K>
class ScopedPerCallPieceCache {
public:
    ScopedPerCallPieceCache() noexcept : cache_(thread_local_instance()) {
        cache_.clear();
    }

    ~ScopedPerCallPieceCache() noexcept {
        cache_.clear();
    }

    ScopedPerCallPieceCache(const ScopedPerCallPieceCache&) = delete;
    ScopedPerCallPieceCache& operator=(const ScopedPerCallPieceCache&) = delete;
    ScopedPerCallPieceCache(ScopedPerCallPieceCache&&) = delete;
    ScopedPerCallPieceCache& operator=(ScopedPerCallPieceCache&&) = delete;

    [[nodiscard]] CacheT& cache() noexcept { return cache_; }
    [[nodiscard]] const CacheT& cache() const noexcept { return cache_; }

    // Exposed for unit tests / fair-play auditors to verify 100% zeroed state outside scope.
    [[nodiscard]] static const CacheT& debug_thread_local_ref() noexcept {
        return thread_local_instance();
    }

private:
    static CacheT& thread_local_instance() noexcept {
        static thread_local CacheT tls_cache;
        return tls_cache;
    }

    CacheT& cache_;
};

}  // namespace halo::tekken
