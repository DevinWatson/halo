#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include "mini_avx2.hpp"
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace halo::tok {

// Special-token behavior flags matching HuggingFace `tokenizers` AddedToken.
constexpr uint8_t kTokFlagSingleWord = 1u << 0;
constexpr uint8_t kTokFlagLstrip = 1u << 1;
constexpr uint8_t kTokFlagRstrip = 1u << 2;
constexpr uint8_t kTokFlagSpecial = 1u << 3;

// Zero-copy view of a single Arrow string or large_string array chunk.
struct ArrowStringChunk {
    const uint8_t* data;       // Raw UTF-8 value buffer (may be nullptr if all empty)
    const int32_t* offsets32;  // Non-null when is_large == 0
    const int64_t* offsets64;  // Non-null when is_large != 0
    const uint8_t* validity;   // Arrow validity bitmap (nullptr => all valid)
    int64_t length;            // Number of elements in this chunk
    int64_t array_offset;      // PyArrow array.offset (slice offset)
    int32_t is_large;          // 0 = string (int32 offsets), 1 = large_string (int64 offsets)
    int32_t _pad;

    inline bool is_valid(int64_t local_idx) const noexcept {
        if (!validity) {
            return true;
        }
        const uint64_t bit_idx = static_cast<uint64_t>(array_offset + local_idx);
        return ((validity[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
    }

    inline bool get(int64_t local_idx, const uint8_t*& out_ptr, size_t& out_len) const noexcept {
        if (!is_valid(local_idx)) {
            out_ptr = nullptr;
            out_len = 0;
            return false;
        }
        const int64_t idx = array_offset + local_idx;
        int64_t start = 0;
        int64_t end = 0;
        if (is_large) {
            start = offsets64[idx];
            end = offsets64[idx + 1];
        } else {
            start = static_cast<int64_t>(offsets32[idx]);
            end = static_cast<int64_t>(offsets32[idx + 1]);
        }
        out_len = static_cast<size_t>(end - start);
        out_ptr = (out_len > 0 && data != nullptr) ? (data + start) : nullptr;
        return true;
    }
};

// Zero-copy view of a single Arrow list<string> or large_list<string> chunk.
struct ArrowListStringChunk {
    const int32_t* list_offsets32;
    const int64_t* list_offsets64;
    const uint8_t* list_validity;
    int64_t list_length;
    int64_t list_array_offset;
    int32_t list_is_large;
    int32_t _pad;
    ArrowStringChunk values;

    inline bool is_valid(int64_t local_idx) const noexcept {
        if (!list_validity) {
            return true;
        }
        const uint64_t bit_idx = static_cast<uint64_t>(list_array_offset + local_idx);
        return ((list_validity[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
    }

    inline bool get_range(int64_t local_idx, int64_t& out_start, int64_t& out_end) const noexcept {
        if (!is_valid(local_idx)) {
            out_start = 0;
            out_end = 0;
            return false;
        }
        const int64_t idx = list_array_offset + local_idx;
        if (list_is_large) {
            out_start = list_offsets64[idx];
            out_end = list_offsets64[idx + 1];
        } else {
            out_start = static_cast<int64_t>(list_offsets32[idx]);
            out_end = static_cast<int64_t>(list_offsets32[idx + 1]);
        }
        return true;
    }
};

// Zero-copy view of a single Arrow list<struct<role: string, content: string>> chunk.
struct ArrowChatChunk {
    const int32_t* list_offsets32;
    const int64_t* list_offsets64;
    const uint8_t* list_validity;
    int64_t list_length;
    int64_t list_array_offset;
    int32_t list_is_large;
    int32_t _pad;
    const uint8_t* struct_validity;
    int64_t struct_array_offset;
    ArrowStringChunk roles;
    ArrowStringChunk contents;

    inline bool is_list_valid(int64_t local_idx) const noexcept {
        if (!list_validity) {
            return true;
        }
        const uint64_t bit_idx = static_cast<uint64_t>(list_array_offset + local_idx);
        return ((list_validity[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
    }

    inline bool is_struct_valid(int64_t elem_idx) const noexcept {
        if (!struct_validity) {
            return true;
        }
        const uint64_t bit_idx = static_cast<uint64_t>(struct_array_offset + elem_idx);
        return ((struct_validity[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
    }

    inline bool get_message_range(int64_t local_idx, int64_t& out_start, int64_t& out_end) const noexcept {
        if (!is_list_valid(local_idx)) {
            out_start = 0;
            out_end = 0;
            return false;
        }
        const int64_t idx = list_array_offset + local_idx;
        if (list_is_large) {
            out_start = list_offsets64[idx];
            out_end = list_offsets64[idx + 1];
        } else {
            out_start = static_cast<int64_t>(list_offsets32[idx]);
            out_end = static_cast<int64_t>(list_offsets32[idx + 1]);
        }
        return true;
    }
};

// Multi-chunk zero-copy Arrow string column with optional row-index indirection.
class ArrowStringColumn {
public:
    ArrowStringColumn(
        const ArrowStringChunk* chunks,
        int32_t num_chunks,
        const int64_t* selected_indices = nullptr,
        int64_t num_selected = -1
    )
        : chunks_(chunks),
          num_chunks_(num_chunks),
          selected_indices_(selected_indices),
          num_selected_(num_selected) {
        prefix_ends_.reserve(static_cast<size_t>(std::max<int32_t>(0, num_chunks)));
        int64_t total = 0;
        for (int32_t i = 0; i < num_chunks_; ++i) {
            total += chunks_[i].length;
            prefix_ends_.push_back(total);
        }
        total_phys_rows_ = total;
    }

    inline int64_t num_rows() const noexcept {
        return (selected_indices_ != nullptr && num_selected_ >= 0) ? num_selected_ : total_phys_rows_;
    }

    inline bool get_row(int64_t logical_row, const uint8_t*& out_ptr, size_t& out_len) const noexcept {
        const int64_t phys_row = selected_indices_ ? selected_indices_[logical_row] : logical_row;
        if (phys_row < 0 || phys_row >= total_phys_rows_) {
            out_ptr = nullptr;
            out_len = 0;
            return false;
        }
        if (num_chunks_ == 1) {
            return chunks_[0].get(phys_row, out_ptr, out_len);
        }
        auto it = std::upper_bound(prefix_ends_.begin(), prefix_ends_.end(), phys_row);
        const size_t chunk_idx = static_cast<size_t>(it - prefix_ends_.begin());
        const int64_t chunk_base = (chunk_idx == 0) ? 0 : prefix_ends_[chunk_idx - 1];
        return chunks_[chunk_idx].get(phys_row - chunk_base, out_ptr, out_len);
    }

private:
    const ArrowStringChunk* chunks_;
    int32_t num_chunks_;
    const int64_t* selected_indices_;
    int64_t num_selected_;
    int64_t total_phys_rows_ = 0;
    std::vector<int64_t> prefix_ends_;
};

// Portable dynamic work-stealing parallel-for over [0, n_rows) using std::thread.
// Zero persistent thread-pool state across calls (Terms §5 clean, TSan clean).
template <typename Fn>
inline void parallel_for_rows(int64_t n_rows, int n_threads, int64_t chunk_size, Fn&& fn) {
    if (n_rows <= 0) {
        return;
    }
    if (chunk_size <= 0) {
        chunk_size = 64;
    }
    const int actual_threads = std::max(1, std::min<int>(n_threads, static_cast<int>((n_rows + chunk_size - 1) / chunk_size)));
    if (actual_threads == 1) {
        fn(0, static_cast<int64_t>(0), n_rows);
        return;
    }

    std::atomic<int64_t> next_row{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(actual_threads - 1));

    auto worker_loop = [&](int tid) {
        while (true) {
            const int64_t start = next_row.fetch_add(chunk_size, std::memory_order_relaxed);
            if (start >= n_rows) {
                break;
            }
            const int64_t end = std::min(start + chunk_size, n_rows);
            fn(tid, start, end);
        }
    };

    for (int t = 1; t < actual_threads; ++t) {
        workers.emplace_back(worker_loop, t);
    }
    worker_loop(0);
    for (auto& w : workers) {
        w.join();
    }
}

// Segment emitted by SpecialTokenScanner::scan.
struct ScanSegment {
    uint64_t offset;
    uint64_t length;
    uint32_t token_id;
    uint8_t is_special;
    uint8_t _pad[3];
};

// High-speed SIMD + compact-trie LeftmostLongest special-token scanner.
// Matches HuggingFace `tokenizers` AddedVocabulary semantics bit-for-bit.
class SpecialTokenScanner {
public:
    struct TokenMeta {
        uint32_t id;
        uint32_t length;
        uint8_t flags;
    };

    SpecialTokenScanner() {
        root_next_.fill(-1);
        is_trigger_.fill(0);
    }

    void build(
        const uint8_t* tok_bytes,
        const int32_t* tok_offsets,
        const uint32_t* tok_ids,
        const uint8_t* tok_flags,
        int32_t num_tokens
    ) {
        root_next_.fill(-1);
        is_trigger_.fill(0);
        triggers_.clear();
        tokens_.clear();
        nodes_.clear();
        edges_.clear();

        if (num_tokens <= 0 || !tok_offsets || !tok_ids) {
            return;
        }

        // Temporary builder trie using adjacency lists, then compacted into flat CSR edges.
        struct BuildNode {
            std::vector<std::pair<uint8_t, int32_t>> children;
            int32_t match_idx = -1;
        };
        std::vector<BuildNode> bnodes(1);

        tokens_.reserve(static_cast<size_t>(num_tokens));
        for (int32_t i = 0; i < num_tokens; ++i) {
            const int32_t start = tok_offsets[i];
            const int32_t end = tok_offsets[i + 1];
            if (end <= start || !tok_bytes) {
                continue;
            }
            const size_t len = static_cast<size_t>(end - start);
            const uint8_t* ptr = tok_bytes + start;

            const uint8_t first = ptr[0];
            if (!is_trigger_[first]) {
                is_trigger_[first] = 1;
                triggers_.push_back(first);
            }

            int32_t cur = 0;
            for (size_t k = 0; k < len; ++k) {
                const uint8_t b = ptr[k];
                int32_t next = -1;
                for (const auto& kv : bnodes[cur].children) {
                    if (kv.first == b) {
                        next = kv.second;
                        break;
                    }
                }
                if (next < 0) {
                    next = static_cast<int32_t>(bnodes.size());
                    bnodes[cur].children.emplace_back(b, next);
                    bnodes.emplace_back();
                }
                cur = next;
            }
            if (bnodes[cur].match_idx < 0) {
                const int32_t tidx = static_cast<int32_t>(tokens_.size());
                tokens_.push_back(TokenMeta{
                    tok_ids[i],
                    static_cast<uint32_t>(len),
                    tok_flags ? tok_flags[i] : static_cast<uint8_t>(kTokFlagSpecial),
                });
                bnodes[cur].match_idx = tidx;
            }
        }

        // Compact into flat array-based CSR trie for cache-friendly lookups.
        nodes_.resize(bnodes.size());
        size_t total_edges = 0;
        for (size_t i = 1; i < bnodes.size(); ++i) {
            total_edges += bnodes[i].children.size();
        }
        edges_.reserve(total_edges);

        // Root uses direct 256-entry table.
        for (const auto& kv : bnodes[0].children) {
            root_next_[kv.first] = kv.second;
        }
        nodes_[0] = TrieNode{0, 0, bnodes[0].match_idx};

        for (size_t i = 1; i < bnodes.size(); ++i) {
            auto& ch = bnodes[i].children;
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            const uint32_t edge_start = static_cast<uint32_t>(edges_.size());
            for (const auto& kv : ch) {
                edges_.push_back(TrieEdge{kv.first, kv.second});
            }
            nodes_[i] = TrieNode{edge_start, static_cast<uint32_t>(ch.size()), bnodes[i].match_idx};
        }
    }

    inline bool empty() const noexcept { return triggers_.empty(); }
    inline size_t num_tokens() const noexcept { return tokens_.size(); }
    inline size_t num_triggers() const noexcept { return triggers_.size(); }

    static inline int simd_level() noexcept {
#if defined(__AVX2__)
        return 2;
#elif defined(__SSE2__)
        return 1;
#else
        return 0;
#endif
    }

    // Zero-allocation visitor scan:
    //   on_plain(const uint8_t* ptr, size_t len)
    //   on_special(uint32_t token_id)
    template <typename PlainFn, typename SpecialFn>
    inline void scan(const uint8_t* data, size_t len, PlainFn&& on_plain, SpecialFn&& on_special) const {
        if (len == 0) {
            return;
        }
        if (triggers_.empty()) {
            on_plain(data, len);
            return;
        }

        size_t pos = find_next_trigger(data, 0, len);
        if (pos == len) {
            // Ultra-fast common path: zero special-token trigger bytes in entire document.
            on_plain(data, len);
            return;
        }

        size_t last_end = 0;
        while (pos < len) {
            int32_t node = root_next_[data[pos]];
            int32_t best_match = -1;
            size_t best_end = pos;

            if (node >= 0) {
                size_t cur = pos + 1;
                if (nodes_[node].match_idx >= 0) {
                    const int32_t midx = nodes_[node].match_idx;
                    if (check_single_word(data, len, pos, cur, tokens_[midx].flags)) {
                        best_match = midx;
                        best_end = cur;
                    }
                }
                while (cur < len) {
                    const int32_t next = find_child(node, data[cur]);
                    if (next < 0) {
                        break;
                    }
                    node = next;
                    ++cur;
                    if (nodes_[node].match_idx >= 0) {
                        const int32_t midx = nodes_[node].match_idx;
                        if (check_single_word(data, len, pos, cur, tokens_[midx].flags)) {
                            best_match = midx;
                            best_end = cur;
                        }
                    }
                }
            }

            if (best_match >= 0) {
                const TokenMeta& tok = tokens_[best_match];
                size_t m_start = pos;
                size_t m_end = best_end;

                if (tok.flags & kTokFlagLstrip) {
                    while (m_start > last_end && is_ascii_ws(data[m_start - 1])) {
                        --m_start;
                    }
                }
                if (tok.flags & kTokFlagRstrip) {
                    while (m_end < len && is_ascii_ws(data[m_end])) {
                        ++m_end;
                    }
                }

                if (m_start > last_end) {
                    on_plain(data + last_end, m_start - last_end);
                }
                on_special(tok.id);
                last_end = m_end;
                pos = find_next_trigger(data, m_end, len);
            } else {
                pos = find_next_trigger(data, pos + 1, len);
            }
        }

        if (last_end < len) {
            on_plain(data + last_end, len - last_end);
        }
    }

private:
    struct TrieNode {
        uint32_t edge_start;
        uint32_t edge_count;
        int32_t match_idx;
    };

    struct TrieEdge {
        uint8_t byte;
        int32_t child;
    };

    static inline bool is_ascii_ws(uint8_t c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }

    static inline bool is_word_byte(uint8_t c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    }

    static inline bool check_single_word(
        const uint8_t* data,
        size_t len,
        size_t start,
        size_t end,
        uint8_t flags
    ) noexcept {
        if ((flags & kTokFlagSingleWord) == 0) {
            return true;
        }
        if (start > 0 && is_word_byte(data[start - 1])) {
            return false;
        }
        if (end < len && is_word_byte(data[end])) {
            return false;
        }
        return true;
    }

    inline int32_t find_child(int32_t node_idx, uint8_t b) const noexcept {
        const TrieNode& n = nodes_[node_idx];
        const uint32_t count = n.edge_count;
        if (count == 0) {
            return -1;
        }
        const TrieEdge* e = edges_.data() + n.edge_start;
        if (count <= 8) {
            for (uint32_t i = 0; i < count; ++i) {
                if (e[i].byte == b) {
                    return e[i].child;
                }
            }
            return -1;
        }
        // Binary search for nodes with higher fan-out.
        uint32_t lo = 0;
        uint32_t hi = count;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const uint8_t mb = e[mid].byte;
            if (mb == b) {
                return e[mid].child;
            }
            if (mb < b) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return -1;
    }

    inline size_t find_next_trigger(const uint8_t* data, size_t pos, size_t len) const noexcept {
        const size_t nt = triggers_.size();
        if (nt == 0) {
            return len;
        }

#if defined(__AVX2__)
        if (nt == 1) {
            const __m256i v0 = _mm256_set1_epi8(static_cast<char>(triggers_[0]));
            while (pos + 32 <= len) {
                const __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
                const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v0)));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 32;
            }
        } else if (nt == 2) {
            const __m256i v0 = _mm256_set1_epi8(static_cast<char>(triggers_[0]));
            const __m256i v1 = _mm256_set1_epi8(static_cast<char>(triggers_[1]));
            while (pos + 32 <= len) {
                const __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
                const __m256i cmp = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v0), _mm256_cmpeq_epi8(chunk, v1));
                const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 32;
            }
        } else if (nt <= 4) {
            const __m256i v0 = _mm256_set1_epi8(static_cast<char>(triggers_[0]));
            const __m256i v1 = _mm256_set1_epi8(static_cast<char>(triggers_[1]));
            const __m256i v2 = _mm256_set1_epi8(static_cast<char>(triggers_[2]));
            const __m256i v3 = _mm256_set1_epi8(static_cast<char>(triggers_[nt == 4 ? 3 : 2]));
            while (pos + 32 <= len) {
                const __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
                const __m256i c01 = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v0), _mm256_cmpeq_epi8(chunk, v1));
                const __m256i c23 = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v2), _mm256_cmpeq_epi8(chunk, v3));
                const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(c01, c23)));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 32;
            }
        }
#elif defined(__SSE2__)
        if (nt == 1) {
            const __m128i v0 = _mm_set1_epi8(static_cast<char>(triggers_[0]));
            while (pos + 16 <= len) {
                const __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + pos));
                const uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v0)));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 16;
            }
        } else if (nt == 2) {
            const __m128i v0 = _mm_set1_epi8(static_cast<char>(triggers_[0]));
            const __m128i v1 = _mm_set1_epi8(static_cast<char>(triggers_[1]));
            while (pos + 16 <= len) {
                const __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + pos));
                const __m128i cmp = _mm_or_si128(_mm_cmpeq_epi8(chunk, v0), _mm_cmpeq_epi8(chunk, v1));
                const uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(cmp));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 16;
            }
        } else if (nt <= 4) {
            const __m128i v0 = _mm_set1_epi8(static_cast<char>(triggers_[0]));
            const __m128i v1 = _mm_set1_epi8(static_cast<char>(triggers_[1]));
            const __m128i v2 = _mm_set1_epi8(static_cast<char>(triggers_[2]));
            const __m128i v3 = _mm_set1_epi8(static_cast<char>(triggers_[nt == 4 ? 3 : 2]));
            while (pos + 16 <= len) {
                const __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + pos));
                const __m128i c01 = _mm_or_si128(_mm_cmpeq_epi8(chunk, v0), _mm_cmpeq_epi8(chunk, v1));
                const __m128i c23 = _mm_or_si128(_mm_cmpeq_epi8(chunk, v2), _mm_cmpeq_epi8(chunk, v3));
                const uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_or_si128(c01, c23)));
                if (mask != 0u) {
                    return pos + static_cast<size_t>(__builtin_ctz(mask));
                }
                pos += 16;
            }
        }
#endif

        // 4x unrolled scalar table lookup for tail or >4 trigger bytes.
        const uint8_t* trig = is_trigger_.data();
        while (pos + 4 <= len) {
            if (trig[data[pos]]) return pos;
            if (trig[data[pos + 1]]) return pos + 1;
            if (trig[data[pos + 2]]) return pos + 2;
            if (trig[data[pos + 3]]) return pos + 3;
            pos += 4;
        }
        while (pos < len) {
            if (trig[data[pos]]) return pos;
            ++pos;
        }
        return len;
    }

    std::array<int32_t, 256> root_next_;
    std::array<uint8_t, 256> is_trigger_;
    std::vector<uint8_t> triggers_;
    std::vector<TokenMeta> tokens_;
    std::vector<TrieNode> nodes_;
    std::vector<TrieEdge> edges_;
};

// Zero-copy Mistral4 chat-template renderer operating directly on raw ArrowChatChunk buffers.
// Writes UTF-8 bytes into a caller-owned reusable `out_buf` (zero per-row heap allocations).
inline bool render_mistral4_chat_row(
    const ArrowChatChunk& chunk,
    int64_t local_row,
    const uint8_t* prefix_bytes,
    size_t prefix_len,
    std::vector<uint8_t>& out_buf
) {
    out_buf.clear();
    int64_t m_start = 0;
    int64_t m_end = 0;
    if (!chunk.get_message_range(local_row, m_start, m_end)) {
        return false;
    }
    if (m_end <= m_start) {
        return false;
    }

    auto append = [&](const char* s, size_t n) {
        if (n > 0) {
            const size_t old = out_buf.size();
            out_buf.resize(old + n);
            std::memcpy(out_buf.data() + old, s, n);
        }
    };

    if (prefix_bytes && prefix_len > 0) {
        append(reinterpret_cast<const char*>(prefix_bytes), prefix_len);
    }

    for (int64_t m = m_start; m < m_end; ++m) {
        if (!chunk.is_struct_valid(m)) {
            continue;
        }
        const uint8_t* role_ptr = nullptr;
        size_t role_len = 0;
        const uint8_t* content_ptr = nullptr;
        size_t content_len = 0;
        if (!chunk.roles.get(m, role_ptr, role_len)) {
            continue;
        }
        chunk.contents.get(m, content_ptr, content_len);

        if (role_len == 4 && std::memcmp(role_ptr, "user", 4) == 0) {
            append("[INST]", 6);
            if (content_ptr && content_len > 0) {
                append(reinterpret_cast<const char*>(content_ptr), content_len);
            }
            append("[/INST]", 7);
        } else if (role_len == 9 && std::memcmp(role_ptr, "assistant", 9) == 0) {
            if (content_ptr && content_len > 0) {
                append(reinterpret_cast<const char*>(content_ptr), content_len);
            }
            append("</s>", 4);
        } else if (role_len == 6 && std::memcmp(role_ptr, "system", 6) == 0) {
            append("[SYSTEM_PROMPT]", 15);
            if (content_ptr && content_len > 0) {
                append(reinterpret_cast<const char*>(content_ptr), content_len);
            }
            append("[/SYSTEM_PROMPT]", 16);
        }
    }
    return !out_buf.empty();
}

}  // namespace halo::tok
