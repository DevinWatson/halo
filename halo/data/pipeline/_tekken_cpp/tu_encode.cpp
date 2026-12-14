#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "halo_arrow_output.hpp"
#include "piece_cache.hpp"
#include "tekken_engine_internal.hpp"
#include "tekken_pretok.hpp"

namespace halo_engine_api {

namespace {

inline void encode_plain_segment(
    const TekkenEngine& eng,
    const uint8_t* seg_ptr,
    size_t seg_len,
    const uint8_t* slab_end,
    int64_t cap,
    halo::tekken::PieceCache256K& piece_cache,
    halo_tekken::TekkenWorkspace& ws,
    std::vector<uint32_t>& long_tmp,
    std::vector<int32_t>& out_ids,
    size_t row_base) {
    const size_t cap_sz = (cap >= 0) ? static_cast<size_t>(cap) : SIZE_MAX;
    halo_tekken::pretokenize_tekken_v15(
        seg_ptr,
        seg_len,
        [&](const uint8_t* piece, size_t plen) noexcept {
            if (out_ids.size() - row_base >= cap_sz) return;
            if (plen == 1u) {
                out_ids.push_back(static_cast<int32_t>(eng.vocab.byte_id(piece[0])));
                return;
            }
            if (plen <= 16u) {
                uint32_t tmp[16];
                const bool has_8b_slack = (piece + 8 <= slab_end);
                uint32_t n_tok = piece_cache.lookup_copy(piece, plen, tmp, has_8b_slack);
                if (n_tok == 0u) {
                    n_tok = static_cast<uint32_t>(eng.vocab.encode_piece(piece, plen, tmp, ws));
                    piece_cache.insert(piece, plen, tmp, n_tok, has_8b_slack);
                }
                const size_t avail = cap_sz - (out_ids.size() - row_base);
                const size_t take = std::min<size_t>(n_tok, avail);
                for (size_t k = 0; k < take; ++k) out_ids.push_back(static_cast<int32_t>(tmp[k]));
                return;
            }
            if (long_tmp.size() < plen) long_tmp.resize(plen);
            const size_t n_tok = eng.vocab.encode_piece(piece, plen, long_tmp.data(), ws);
            const size_t avail = cap_sz - (out_ids.size() - row_base);
            const size_t take = std::min<size_t>(n_tok, avail);
            for (size_t k = 0; k < take; ++k) out_ids.push_back(static_cast<int32_t>(long_tmp[k]));
        });
}

}  // namespace

int encode_arrow_chunks_to_stream(
    const TekkenEngine* eng,
    const RawArrowChunk* chunks,
    size_t num_chunks,
    const int64_t* sel_ptr,
    int64_t num_selected,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    int n_threads,
    int64_t* out_kept,
    ArrowArrayStream* out_stream) {
    std::vector<halo::tok::ArrowStringChunk> arrow_chunks;
    std::vector<const uint8_t*> chunk_ends;
    arrow_chunks.reserve(num_chunks);
    chunk_ends.reserve(num_chunks);
    for (size_t i = 0; i < num_chunks; ++i) {
        const auto& rc = chunks[i];
        halo::tok::ArrowStringChunk c{};
        c.data = rc.data;
        c.offsets32 = rc.is_large ? nullptr : static_cast<const int32_t*>(rc.offsets);
        c.offsets64 = rc.is_large ? static_cast<const int64_t*>(rc.offsets) : nullptr;
        c.validity = rc.validity;
        c.length = rc.length;
        c.array_offset = rc.array_offset;
        c.is_large = rc.is_large;
        arrow_chunks.push_back(c);
        chunk_ends.push_back(rc.data ? (rc.data + rc.data_nbytes) : nullptr);
    }

    halo::tok::ArrowStringColumn col(
        arrow_chunks.data(), static_cast<int32_t>(arrow_chunks.size()), sel_ptr, num_selected);
    const int64_t total_rows = col.num_rows();
    const int threads = std::max(1, n_threads);
    constexpr int64_t kRowsPerChunk = 256;
    const size_t num_work_chunks =
        total_rows > 0 ? static_cast<size_t>((total_rows + kRowsPerChunk - 1) / kRowsPerChunk) : 0;
    std::vector<halo_arrow::TokenChunk> work_chunks(num_work_chunks);

    if (num_work_chunks > 0) {
        std::vector<int64_t> phys_ends;
        phys_ends.reserve(arrow_chunks.size());
        int64_t acc = 0;
        for (const auto& c : arrow_chunks) {
            acc += c.length;
            phys_ends.push_back(acc);
        }
        alignas(64) std::atomic<size_t> next_chunk{0};
        const int actual_threads = static_cast<int>(std::min<size_t>(static_cast<size_t>(threads), num_work_chunks));

        auto worker = [&]() {
            halo::tekken::ScopedPerCallPieceCache<halo::tekken::PieceCache256K> cache_guard;
            auto& piece_cache = cache_guard.cache();
            halo_tekken::TekkenWorkspace ws;
            ws.reserve(256);
            std::vector<uint32_t> long_tmp;

            while (true) {
                const size_t cidx = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (cidx >= num_work_chunks) break;
                const int64_t r_begin = static_cast<int64_t>(cidx) * kRowsPerChunk;
                const int64_t r_end = std::min<int64_t>(r_begin + kRowsPerChunk, total_rows);

                halo_arrow::TokenChunk& tc = work_chunks[cidx];
                tc.offsets.reserve(static_cast<size_t>(r_end - r_begin) + 1);
                tc.offsets.push_back(0);
                tc.ids.reserve(static_cast<size_t>(r_end - r_begin) * 256);

                for (int64_t r = r_begin; r < r_end; ++r) {
                    const uint8_t* ptr = nullptr;
                    size_t len = 0;
                    if (!col.get_row(r, ptr, len) || len == 0 || ptr == nullptr) continue;
                    const uint8_t* slab_end = ptr + len;
                    if (arrow_chunks.size() == 1) {
                        slab_end = chunk_ends[0];
                    } else {
                        const int64_t phys = sel_ptr ? sel_ptr[r] : r;
                        auto it = std::upper_bound(phys_ends.begin(), phys_ends.end(), phys);
                        if (it != phys_ends.end()) slab_end = chunk_ends[static_cast<size_t>(it - phys_ends.begin())];
                    }
                    const size_t row_base = tc.ids.size();
                    if (eng->has_specials) {
                        eng->scanner.scan(
                            ptr,
                            len,
                            [&](const uint8_t* seg_p, size_t seg_n) {
                                encode_plain_segment(*eng, seg_p, seg_n, slab_end, cap, piece_cache, ws, long_tmp, tc.ids, row_base);
                            },
                            [&](uint32_t spec_id) {
                                if (cap < 0 || static_cast<int64_t>(tc.ids.size() - row_base) < cap) {
                                    tc.ids.push_back(static_cast<int32_t>(spec_id));
                                }
                            });
                    } else {
                        encode_plain_segment(*eng, ptr, len, slab_end, cap, piece_cache, ws, long_tmp, tc.ids, row_base);
                    }
                    if (add_eos) tc.ids.push_back(eos_id);
                    if (tc.ids.size() > row_base) tc.offsets.push_back(static_cast<int32_t>(tc.ids.size()));
                }
            }
        };

        if (actual_threads == 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(actual_threads - 1));
            for (int t = 1; t < actual_threads; ++t) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        }
    }

    int64_t kept_total = 0;
    std::vector<halo_arrow::TokenChunk> non_empty;
    non_empty.reserve(work_chunks.size());
    for (auto& tc : work_chunks) {
        const size_t nr = tc.num_rows();
        if (nr > 0) {
            kept_total += static_cast<int64_t>(nr);
            non_empty.push_back(std::move(tc));
        }
    }
    if (out_kept) *out_kept = kept_total;
    return halo_arrow::export_token_chunks_to_arrow_stream(std::move(non_empty), out_stream);
}

}  // namespace halo_engine_api
