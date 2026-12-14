// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Zero-allocation C++17 Tekken BPE encoder (SWAR uint64_t flat hash table +
// register/stack short-piece merge + O(n log n) linked-list/min-heap long-piece merge).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace halo_tekken {

inline constexpr uint32_t kEmptyRank = 0xFFFFFFFFu;
inline constexpr uint32_t kDeadToken = 0xFFFFFFFEu;

// Bitmasks for 0..8 little-endian bytes packed into uint64_t.
inline constexpr uint64_t kMask64[9] = {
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

static inline uint64_t wymix(uint64_t a, uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    unsigned __int128 r = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
    uint64_t x = a ^ b;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
#endif
}

// Bounds-safe (ASan/UBSan clean) little-endian load of 1..8 bytes into a zero-padded uint64_t.
static inline uint64_t load_u64_safe(const uint8_t* p, size_t len) noexcept {
    if (len >= 4) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + len - 4, 4);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((len - 4) * 8));
    }
    if (len >= 2) {
        uint16_t lo = 0;
        std::memcpy(&lo, p, 2);
        uint64_t v = static_cast<uint64_t>(lo);
        if (len == 3) {
            v |= static_cast<uint64_t>(p[2]) << 16;
        }
        return v;
    }
    return len == 1 ? static_cast<uint64_t>(p[0]) : 0ULL;
}

static inline uint64_t hash_u64_len(uint64_t w, uint32_t len) noexcept {
    return wymix(w ^ (static_cast<uint64_t>(len) << 56), 0x9E3779B97F4A7C15ULL);
}

static inline uint64_t hash_long_bytes(const uint8_t* p, size_t len) noexcept {
    uint64_t seed = 0x2D358DCCAA6C78A5ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
    size_t i = 0;
    while (i + 16 <= len) {
        uint64_t a = 0;
        uint64_t b = 0;
        std::memcpy(&a, p + i, 8);
        std::memcpy(&b, p + i + 8, 8);
        seed = wymix(seed ^ a, b ^ 0x8BB84B93962EACC9ULL);
        i += 16;
    }
    if (i + 8 <= len) {
        uint64_t a = 0;
        uint64_t b = 0;
        std::memcpy(&a, p + i, 8);
        std::memcpy(&b, p + len - 8, 8);
        seed = wymix(seed ^ a, b ^ 0xA0761D6478BD642FULL);
    } else if (i < len) {
        uint64_t a = load_u64_safe(p + i, len - i);
        seed = wymix(seed ^ a, 0xE7037ED1A0B428DBULL);
    }
    return wymix(seed, 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(len));
}

// 16-byte flat open-addressed hash table slot (4 slots per 64-byte cache line).
// For len <= 8: key_or_hash holds the exact zero-padded little-endian bytes -> zero arena reads!
// For len > 8:  key_or_hash holds the 64-bit hash; meta >> 8 indexes into vocab_arena.
struct alignas(16) VocabSlot {
    uint64_t key_or_hash = 0;
    uint32_t rank = kEmptyRank;
    uint32_t meta = 0;  // bits [0..7] = len (3..255), bits [8..31] = arena offset
};

// Reusable per-thread workspace for long pieces (> 64 bytes) so steady-state encoding
// performs zero heap allocations.
struct TekkenWorkspace {
    struct HeapEntry {
        uint64_t key;           // (uint64_t(rank) << 32) | start_offset  (min-rank, leftmost tie-break)
        uint32_t node;          // left node index
        uint32_t expected_mid;  // end[node] at push time
        uint32_t expected_end;  // end[next[node]] at push time
    };

    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint32_t> start;
    std::vector<uint32_t> end;
    std::vector<uint32_t> tok_id;
    std::vector<HeapEntry> heap;

    void reserve(size_t max_piece_len) {
        prev.reserve(max_piece_len);
        next.reserve(max_piece_len);
        start.reserve(max_piece_len);
        end.reserve(max_piece_len);
        tok_id.reserve(max_piece_len);
        heap.reserve(max_piece_len * 2);
    }

    inline void heap_push(const HeapEntry& e) {
        heap.push_back(e);
        size_t i = heap.size() - 1;
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (heap[p].key <= e.key) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = e;
    }

    inline HeapEntry heap_pop() noexcept {
        HeapEntry top = heap[0];
        HeapEntry last = heap.back();
        heap.pop_back();
        size_t n = heap.size();
        if (n > 0) {
            size_t i = 0;
            while (true) {
                size_t l = (i << 1) + 1;
                if (l >= n) break;
                size_t r = l + 1;
                size_t c = (r < n && heap[r].key < heap[l].key) ? r : l;
                if (last.key <= heap[c].key) break;
                heap[i] = heap[c];
                i = c;
            }
            heap[i] = last;
        }
        return top;
    }
};

// Immutable, thread-safe Tekken BPE vocabulary and zero-allocation piece encoder.
class TekkenVocab {
  public:
    TekkenVocab() {
        for (size_t i = 0; i < 256; ++i) byte_to_id_[i] = kEmptyRank;
        pair2_id_.assign(65536, kEmptyRank);
    }

    // Build from flat CSR arrays:
    //   bytes_blob: concatenated raw UTF-8 token bytes
    //   offsets:    length num_tokens + 1 (token i is bytes_blob[offsets[i] .. offsets[i+1]])
    //   token_ids:  length num_tokens (Tekken vocab IDs / BPE ranks)
    bool build(const uint8_t* bytes_blob,
               const uint32_t* offsets,
               const uint32_t* token_ids,
               uint32_t num_tokens) {
        for (size_t i = 0; i < 256; ++i) byte_to_id_[i] = kEmptyRank;
        pair2_id_.assign(65536, kEmptyRank);
        arena_.clear();
        max_token_len_ = 0;

        size_t count_ge3 = 0;
        size_t arena_bytes = 0;
        for (uint32_t i = 0; i < num_tokens; ++i) {
            uint32_t len = offsets[i + 1] - offsets[i];
            if (len == 0 || len > 255) continue;
            if (len > max_token_len_) max_token_len_ = len;
            if (len >= 3) {
                ++count_ge3;
                if (len > 8) arena_bytes += len;
            }
        }

        // Power-of-2 capacity with <= 50% load factor (for Tekken ~126k tokens -> 262,144 slots = 4 MB).
        size_t cap = 1024;
        while (cap < count_ge3 * 2) cap <<= 1;
        slots_.assign(cap, VocabSlot{});
        mask_ = cap - 1;
        arena_.reserve(arena_bytes + 8);

        for (uint32_t i = 0; i < num_tokens; ++i) {
            uint32_t off = offsets[i];
            uint32_t len = offsets[i + 1] - off;
            uint32_t tid = token_ids[i];
            if (len == 0 || len > 255 || tid >= kDeadToken) continue;
            const uint8_t* p = bytes_blob + off;

            if (len == 1) {
                byte_to_id_[p[0]] = tid;
            } else if (len == 2) {
                uint16_t k = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
                pair2_id_[k] = tid;
            } else if (len <= 8) {
                uint64_t w = load_u64_safe(p, len);
                uint64_t h = hash_u64_len(w, len);
                size_t idx = static_cast<size_t>(h) & mask_;
                while (slots_[idx].rank != kEmptyRank) {
                    if (slots_[idx].key_or_hash == w && (slots_[idx].meta & 0xFFu) == len) {
                        if (tid < slots_[idx].rank) slots_[idx].rank = tid;
                        break;
                    }
                    idx = (idx + 1) & mask_;
                }
                if (slots_[idx].rank == kEmptyRank) {
                    slots_[idx].key_or_hash = w;
                    slots_[idx].rank = tid;
                    slots_[idx].meta = len;
                }
            } else {
                uint64_t h = hash_long_bytes(p, len);
                size_t idx = static_cast<size_t>(h) & mask_;
                while (slots_[idx].rank != kEmptyRank) {
                    if (slots_[idx].key_or_hash == h && (slots_[idx].meta & 0xFFu) == len &&
                        std::memcmp(arena_.data() + (slots_[idx].meta >> 8), p, len) == 0) {
                        if (tid < slots_[idx].rank) slots_[idx].rank = tid;
                        break;
                    }
                    idx = (idx + 1) & mask_;
                }
                if (slots_[idx].rank == kEmptyRank) {
                    uint32_t arena_off = static_cast<uint32_t>(arena_.size());
                    if (arena_off >= (1u << 24)) return false;  // exceeds 24-bit arena offset
                    arena_.insert(arena_.end(), p, p + len);
                    slots_[idx].key_or_hash = h;
                    slots_[idx].rank = tid;
                    slots_[idx].meta = (arena_off << 8) | len;
                }
            }
        }

        // Verify all 256 single bytes are present for byte-level BPE.
        for (size_t i = 0; i < 256; ++i) {
            if (byte_to_id_[i] == kEmptyRank) return false;
        }
        return true;
    }

    inline uint32_t byte_id(uint8_t b) const noexcept { return byte_to_id_[b]; }
    inline uint32_t max_token_len() const noexcept { return max_token_len_; }
    inline size_t table_capacity() const noexcept { return slots_.size(); }

    inline uint32_t lookup_pair2(uint8_t b0, uint8_t b1) const noexcept {
        return pair2_id_[static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8)];
    }

    inline uint32_t lookup_short_u64(uint64_t w, uint32_t len) const noexcept {
        uint64_t h = hash_u64_len(w, len);
        size_t idx = static_cast<size_t>(h) & mask_;
        const VocabSlot* tbl = slots_.data();
        const size_t m = mask_;
        while (true) {
            const VocabSlot& s = tbl[idx];
            if (s.rank == kEmptyRank) return kEmptyRank;
            if (s.key_or_hash == w && (s.meta & 0xFFu) == len) return s.rank;
            idx = (idx + 1) & m;
        }
    }

    inline uint32_t lookup_long(const uint8_t* data, size_t len) const noexcept {
        uint64_t h = hash_long_bytes(data, len);
        size_t idx = static_cast<size_t>(h) & mask_;
        const VocabSlot* tbl = slots_.data();
        const uint8_t* ar = arena_.data();
        const size_t m = mask_;
        while (true) {
            const VocabSlot& s = tbl[idx];
            if (s.rank == kEmptyRank) return kEmptyRank;
            if (s.key_or_hash == h && (s.meta & 0xFFu) == len &&
                std::memcmp(ar + (s.meta >> 8), data, len) == 0) {
                return s.rank;
            }
            idx = (idx + 1) & m;
        }
    }

    inline uint32_t lookup(const uint8_t* data, size_t len) const noexcept {
        if (len == 1) return byte_to_id_[data[0]];
        if (len == 2) return lookup_pair2(data[0], data[1]);
        if (len == 0 || len > max_token_len_) return kEmptyRank;
        if (len <= 8) return lookup_short_u64(load_u64_safe(data, len), static_cast<uint32_t>(len));
        return lookup_long(data, len);
    }

    // Fast SWAR entry point when the caller (e.g. thread-local piece cache) already has a <=8-byte
    // piece packed into a zero-padded little-endian uint64_t register `w`.
    inline size_t encode_piece_u64(uint64_t w, size_t len, uint32_t* out) const noexcept {
        if (len == 0) return 0;
        if (len == 1) {
            out[0] = byte_to_id_[w & 0xFFu];
            return 1;
        }
        if (len == 2) {
            uint32_t r = pair2_id_[w & 0xFFFFu];
            if (r != kEmptyRank) {
                out[0] = r;
                return 1;
            }
            out[0] = byte_to_id_[w & 0xFFu];
            out[1] = byte_to_id_[(w >> 8) & 0xFFu];
            return 2;
        }
        if (len == 3) {
            uint32_t full = lookup_short_u64(w, 3);
            if (full != kEmptyRank) {
                out[0] = full;
                return 1;
            }
            uint32_t r0 = pair2_id_[w & 0xFFFFu];
            uint32_t r1 = pair2_id_[(w >> 8) & 0xFFFFu];
            if (r0 == kEmptyRank && r1 == kEmptyRank) {
                out[0] = byte_to_id_[w & 0xFFu];
                out[1] = byte_to_id_[(w >> 8) & 0xFFu];
                out[2] = byte_to_id_[(w >> 16) & 0xFFu];
                return 3;
            }
            if (r0 <= r1) {
                out[0] = r0;
                out[1] = byte_to_id_[(w >> 16) & 0xFFu];
            } else {
                out[0] = byte_to_id_[w & 0xFFu];
                out[1] = r1;
            }
            return 2;
        }
        if (len <= max_token_len_) {
            uint32_t full = lookup_short_u64(w, static_cast<uint32_t>(len));
            if (full != kEmptyRank) {
                out[0] = full;
                return 1;
            }
        }
        return encode_short_8(w, len, out);
    }

    // Encode a single pre-tokenized UTF-8 byte piece into `out` (caller guarantees `out` has capacity >= len).
    // Returns number of emitted token IDs. Zero heap allocations for len <= 64 (and steady-state len > 64).
    inline size_t encode_piece(const uint8_t* data,
                               size_t len,
                               uint32_t* out,
                               TekkenWorkspace& ws) const noexcept {
        if (len == 0) return 0;
        if (len <= 8) {
            return encode_piece_u64(load_u64_safe(data, len), len, out);
        }

        // Fast direct full-piece hit (ignore_merges = True): covers ~85-93% of all pieces in prose/code.
        if (len <= max_token_len_) {
            uint32_t full = lookup_long(data, len);
            if (full != kEmptyRank) {
                out[0] = full;
                return 1;
            }
        }

        if (len <= 16) {
            return encode_short_16(data, len, out);
        }
        if (len <= 64) {
            return encode_stack_64(data, len, out);
        }
        return encode_long_heap(data, len, out, ws);
    }

  private:
    // Ultra-fast SWAR single-register BPE merge for 4 <= len <= 8 bytes.
    size_t encode_short_8(uint64_t w, size_t len, uint32_t* out) const noexcept {
        uint8_t pos[9];
        uint32_t rank[8];
        uint32_t tok_id[8];

        size_t m = len;
        uint32_t best_rank = kEmptyRank;
        size_t best_idx = 0;

        for (size_t i = 0; i < len; ++i) {
            pos[i] = static_cast<uint8_t>(i);
            tok_id[i] = byte_to_id_[(w >> (i * 8)) & 0xFFu];
        }
        pos[len] = static_cast<uint8_t>(len);

        for (size_t i = 0; i + 1 < len; ++i) {
            uint32_t r = pair2_id_[(w >> (i * 8)) & 0xFFFFu];
            rank[i] = r;
            if (r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }

        while (best_rank != kEmptyRank) {
            tok_id[best_idx] = best_rank;
            --m;
            for (size_t k = best_idx + 1; k < m; ++k) {
                pos[k] = pos[k + 1];
                tok_id[k] = tok_id[k + 1];
            }
            pos[m] = static_cast<uint8_t>(len);
            for (size_t k = best_idx + 1; k + 1 < m; ++k) {
                rank[k] = rank[k + 1];
            }
            if (m <= 2) break;  // Full piece already known not in vocab.

            if (best_idx > 0) {
                size_t s = pos[best_idx - 1];
                size_t sublen = pos[best_idx + 1] - s;
                rank[best_idx - 1] = (sublen == len || sublen > max_token_len_)
                                         ? kEmptyRank
                                         : lookup_short_u64((w >> (s * 8)) & kMask64[sublen],
                                                            static_cast<uint32_t>(sublen));
            }
            if (best_idx + 1 < m) {
                size_t s = pos[best_idx];
                size_t sublen = pos[best_idx + 2] - s;
                rank[best_idx] = (sublen == len || sublen > max_token_len_)
                                     ? kEmptyRank
                                     : lookup_short_u64((w >> (s * 8)) & kMask64[sublen],
                                                        static_cast<uint32_t>(sublen));
            }

            best_rank = kEmptyRank;
            for (size_t k = 0; k + 1 < m; ++k) {
                uint32_t r = rank[k];
                if (r < best_rank) {
                    best_rank = r;
                    best_idx = k;
                }
            }
        }

        std::memcpy(out, tok_id, m * sizeof(uint32_t));
        return m;
    }

    // Ultra-fast SWAR register-packed BPE merge for 9 <= len <= 16 bytes (zero heap allocations,
    // substring extraction for sublen <= 8 directly from __uint128_t register pair).
    size_t encode_short_16(const uint8_t* data, size_t len, uint32_t* out) const noexcept {
#if defined(__SIZEOF_INT128__)
        uint64_t lo64 = (len >= 8) ? load_u64_safe(data, 8) : load_u64_safe(data, len);
        uint64_t hi64 = (len > 8) ? load_u64_safe(data + 8, len - 8) : 0ULL;
        const unsigned __int128 piece128 =
            static_cast<unsigned __int128>(lo64) | (static_cast<unsigned __int128>(hi64) << 64);
#endif
        uint8_t pos[17];
        uint32_t rank[16];
        uint32_t tok_id[16];

        size_t m = len;
        uint32_t best_rank = kEmptyRank;
        size_t best_idx = 0;

        for (size_t i = 0; i < len; ++i) {
            pos[i] = static_cast<uint8_t>(i);
            tok_id[i] = byte_to_id_[data[i]];
        }
        pos[len] = static_cast<uint8_t>(len);

        for (size_t i = 0; i + 1 < len; ++i) {
            uint32_t r = lookup_pair2(data[i], data[i + 1]);
            rank[i] = r;
            if (r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }

        auto lookup_sub = [&](size_t s, size_t sublen) noexcept -> uint32_t {
            if (sublen == len || sublen > max_token_len_) return kEmptyRank;
            if (sublen <= 8) {
#if defined(__SIZEOF_INT128__)
                uint64_t w = static_cast<uint64_t>(piece128 >> (s * 8)) & kMask64[sublen];
#else
                uint64_t w = load_u64_safe(data + s, sublen);
#endif
                return lookup_short_u64(w, static_cast<uint32_t>(sublen));
            }
            return lookup_long(data + s, sublen);
        };

        while (best_rank != kEmptyRank) {
            tok_id[best_idx] = best_rank;
            --m;
            for (size_t k = best_idx + 1; k < m; ++k) {
                pos[k] = pos[k + 1];
                tok_id[k] = tok_id[k + 1];
            }
            pos[m] = static_cast<uint8_t>(len);
            for (size_t k = best_idx + 1; k + 1 < m; ++k) {
                rank[k] = rank[k + 1];
            }
            if (m <= 2) break;  // Full piece already known not in vocab.

            if (best_idx > 0) {
                size_t s = pos[best_idx - 1];
                size_t sublen = pos[best_idx + 1] - s;
                rank[best_idx - 1] = lookup_sub(s, sublen);
            }
            if (best_idx + 1 < m) {
                size_t s = pos[best_idx];
                size_t sublen = pos[best_idx + 2] - s;
                rank[best_idx] = lookup_sub(s, sublen);
            }

            best_rank = kEmptyRank;
            for (size_t k = 0; k + 1 < m; ++k) {
                uint32_t r = rank[k];
                if (r < best_rank) {
                    best_rank = r;
                    best_idx = k;
                }
            }
        }

        std::memcpy(out, tok_id, m * sizeof(uint32_t));
        return m;
    }

    // Stack-allocated BPE merge for 17 <= len <= 64 bytes (zero heap allocations).
    size_t encode_stack_64(const uint8_t* data, size_t len, uint32_t* out) const noexcept {
        uint8_t pos[65];
        uint32_t rank[64];
        uint32_t tok_id[64];

        size_t m = len;
        uint32_t best_rank = kEmptyRank;
        size_t best_idx = 0;

        for (size_t i = 0; i < len; ++i) {
            pos[i] = static_cast<uint8_t>(i);
            tok_id[i] = byte_to_id_[data[i]];
        }
        pos[len] = static_cast<uint8_t>(len);

        for (size_t i = 0; i + 1 < len; ++i) {
            uint32_t r = lookup_pair2(data[i], data[i + 1]);
            rank[i] = r;
            if (r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }

        auto lookup_sub = [&](size_t s, size_t sublen) noexcept -> uint32_t {
            if (sublen == len || sublen > max_token_len_) return kEmptyRank;
            if (sublen <= 8) {
                return lookup_short_u64(load_u64_safe(data + s, sublen), static_cast<uint32_t>(sublen));
            }
            return lookup_long(data + s, sublen);
        };

        while (best_rank != kEmptyRank) {
            tok_id[best_idx] = best_rank;
            --m;
            for (size_t k = best_idx + 1; k < m; ++k) {
                pos[k] = pos[k + 1];
                tok_id[k] = tok_id[k + 1];
            }
            pos[m] = static_cast<uint8_t>(len);
            for (size_t k = best_idx + 1; k + 1 < m; ++k) {
                rank[k] = rank[k + 1];
            }
            if (m <= 2) break;

            if (best_idx > 0) {
                size_t s = pos[best_idx - 1];
                size_t sublen = pos[best_idx + 1] - s;
                rank[best_idx - 1] = lookup_sub(s, sublen);
            }
            if (best_idx + 1 < m) {
                size_t s = pos[best_idx];
                size_t sublen = pos[best_idx + 2] - s;
                rank[best_idx] = lookup_sub(s, sublen);
            }

            best_rank = kEmptyRank;
            for (size_t k = 0; k + 1 < m; ++k) {
                uint32_t r = rank[k];
                if (r < best_rank) {
                    best_rank = r;
                    best_idx = k;
                }
            }
        }

        std::memcpy(out, tok_id, m * sizeof(uint32_t));
        return m;
    }

    // O(n log n) doubly-linked list + binary min-heap merge for long pieces (len > 64).
    // Uses exact (rank, start_offset) key for 100% bit-identical leftmost tie-breaking.
    size_t encode_long_heap(const uint8_t* data,
                            size_t len,
                            uint32_t* out,
                            TekkenWorkspace& ws) const noexcept {
        const uint32_t n = static_cast<uint32_t>(len);
        ws.prev.resize(n);
        ws.next.resize(n);
        ws.start.resize(n);
        ws.end.resize(n);
        ws.tok_id.resize(n);
        ws.heap.clear();

        int32_t* prev = ws.prev.data();
        int32_t* next = ws.next.data();
        uint32_t* st = ws.start.data();
        uint32_t* en = ws.end.data();
        uint32_t* tid = ws.tok_id.data();

        for (uint32_t i = 0; i < n; ++i) {
            prev[i] = static_cast<int32_t>(i) - 1;
            next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
            st[i] = i;
            en[i] = i + 1;
            tid[i] = byte_to_id_[data[i]];
        }

        for (uint32_t i = 0; i + 1 < n; ++i) {
            uint32_t r = lookup_pair2(data[i], data[i + 1]);
            if (r != kEmptyRank) {
                ws.heap_push(TekkenWorkspace::HeapEntry{
                    (static_cast<uint64_t>(r) << 32) | static_cast<uint64_t>(i),
                    i,
                    i + 1,
                    i + 2,
                });
            }
        }

        while (!ws.heap.empty()) {
            TekkenWorkspace::HeapEntry e = ws.heap_pop();
            uint32_t i = e.node;
            if (tid[i] == kDeadToken) continue;
            int32_t r_idx = next[i];
            if (r_idx < 0) continue;
            uint32_t r = static_cast<uint32_t>(r_idx);
            if (en[i] != e.expected_mid || en[r] != e.expected_end) continue;

            // Merge r into i.
            uint32_t merged_rank = static_cast<uint32_t>(e.key >> 32);
            en[i] = en[r];
            tid[i] = merged_rank;
            tid[r] = kDeadToken;

            int32_t rr = next[r];
            next[i] = rr;
            if (rr >= 0) prev[rr] = static_cast<int32_t>(i);

            int32_t l = prev[i];
            if (l >= 0) {
                uint32_t ul = static_cast<uint32_t>(l);
                size_t sublen = en[i] - st[ul];
                if (sublen <= max_token_len_) {
                    uint32_t nr = (sublen <= 8)
                                      ? lookup_short_u64(load_u64_safe(data + st[ul], sublen),
                                                         static_cast<uint32_t>(sublen))
                                      : lookup_long(data + st[ul], sublen);
                    if (nr != kEmptyRank) {
                        ws.heap_push(TekkenWorkspace::HeapEntry{
                            (static_cast<uint64_t>(nr) << 32) | static_cast<uint64_t>(st[ul]),
                            ul,
                            en[ul],
                            en[i],
                        });
                    }
                }
            }
            if (rr >= 0) {
                uint32_t urr = static_cast<uint32_t>(rr);
                size_t sublen = en[urr] - st[i];
                if (sublen <= max_token_len_) {
                    uint32_t nr = (sublen <= 8)
                                      ? lookup_short_u64(load_u64_safe(data + st[i], sublen),
                                                         static_cast<uint32_t>(sublen))
                                      : lookup_long(data + st[i], sublen);
                    if (nr != kEmptyRank) {
                        ws.heap_push(TekkenWorkspace::HeapEntry{
                            (static_cast<uint64_t>(nr) << 32) | static_cast<uint64_t>(st[i]),
                            i,
                            en[i],
                            en[urr],
                        });
                    }
                }
            }
        }

        size_t out_n = 0;
        for (int32_t i = 0; i >= 0; i = next[i]) {
            out[out_n++] = tid[i];
        }
        return out_n;
    }

    uint32_t byte_to_id_[256];
    std::vector<uint32_t> pair2_id_;
    std::vector<VocabSlot> slots_;
    std::vector<uint8_t> arena_;
    size_t mask_ = 0;
    uint32_t max_token_len_ = 0;
};

}  // namespace halo_tekken
