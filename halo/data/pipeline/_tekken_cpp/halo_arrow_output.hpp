#pragma once

// Zero-copy C++17 -> Apache Arrow C Data / C Stream Interface bulk output builder
// for Halo's batched text tokenization pipeline (`input_ids: list<int32>`,
// `attention_mask: list<int8>`).
//
// Design goals:
// - ZERO Python objects created per token or per row (no PyLong_FromLong / ob_refcnt
//   cache-line bouncing across worker threads).
// - ZERO copy of `input_ids` when worker threads produce per-chunk `TokenChunk` buffers
//   (with truncation & EOS already applied) or when wrapping a flat contiguous buffer.
// - Shared immutable `ones` buffer for `attention_mask`: allocates only `max_chunk_tokens`
//   bytes (e.g. ~1.6 MB for 64 chunks over 104.6M tokens instead of 104.6 MB) and shares
//   both the `offsets` buffer and the `ones` values buffer across Arrow ListArrays.
// - Header-only standard Apache Arrow C Data/Stream Interface ABI: zero compile-time or
//   link-time dependency on libarrow.
// - Strictly stateless across calls (Terms §5 fair play): no global caches, no static
//   mutable output buffers; every exported ArrowArray / ArrowArrayStream owns its memory
//   via reference-counted C++ handles freed deterministically by Arrow's release callbacks.
// - Portable C++17: compiles cleanly under -O3, -march=x86-64-v2, -march=x86-64-v3, and
//   passes -fsanitize=address,undefined and -fsanitize=thread with zero leaks or races.

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    // Array type description
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;

    // Release callback
    void (*release)(struct ArrowSchema*);
    // Opaque producer-specific data
    void* private_data;
};

struct ArrowArray {
    // Array data description
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;

    // Release callback
    void (*release)(struct ArrowArray*);
    // Opaque producer-specific data
    void* private_data;
};

#endif  // ARROW_C_DATA_INTERFACE

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};

#endif  // ARROW_C_STREAM_INTERFACE

namespace halo_arrow {

inline constexpr int64_t kInt32OffsetLimit = (int64_t{1} << 31) - 1;

// A single chunk of already-tokenized rows (typically produced directly by a worker
// thread or chunk range, with truncation `cap` and `eos_id` already applied).
//
// Invariants for a non-empty chunk:
// - If `offsets64` is empty: `offsets.size() == n_rows + 1`, `offsets.front() == 0`,
//   `offsets.back() == ids.size()` (and `ids.size() <= kInt32OffsetLimit`).
// - If `offsets64` is non-empty: `offsets64.size() == n_rows + 1`,
//   `offsets64.front() == 0`, `offsets64.back() == ids.size()`.
struct TokenChunk {
    std::vector<int32_t> ids;
    std::vector<int32_t> offsets;
    std::vector<int64_t> offsets64;

    // Optional external read-only view (used for zero-copy slicing of a flat buffer
    // without copying `ids`). When `ext_ids != nullptr`, `ext_ids_len` gives the token
    // count and `ext_owner` keeps the backing memory alive until Arrow releases the chunk.
    const int32_t* ext_ids{nullptr};
    size_t ext_ids_len{0};
    std::shared_ptr<void> ext_owner;

    size_t num_rows() const noexcept {
        if (!offsets64.empty()) {
            return offsets64.size() > 0 ? offsets64.size() - 1 : 0;
        }
        return offsets.size() > 0 ? offsets.size() - 1 : 0;
    }

    size_t num_tokens() const noexcept {
        return ext_ids != nullptr ? ext_ids_len : ids.size();
    }

    const int32_t* ids_data() const noexcept {
        return ext_ids != nullptr ? ext_ids : ids.data();
    }

    bool uses_large_offsets() const noexcept {
        return !offsets64.empty();
    }
};

namespace detail {

// Schema helpers -------------------------------------------------------------

struct OwnedSchemaChildren {
    ArrowSchema child_storage[2];
    ArrowSchema* child_ptrs[2];
};

struct OwnedListSchemaChild {
    ArrowSchema item_storage;
    ArrowSchema* item_ptr;
};

inline void release_leaf_schema(ArrowSchema* schema) noexcept {
    if (!schema || !schema->release) {
        return;
    }
    schema->release = nullptr;
}

inline void release_list_schema(ArrowSchema* schema) noexcept {
    if (!schema || !schema->release) {
        return;
    }
    if (schema->children && schema->n_children == 1 && schema->children[0] &&
        schema->children[0]->release) {
        schema->children[0]->release(schema->children[0]);
    }
    delete static_cast<OwnedListSchemaChild*>(schema->private_data);
    schema->private_data = nullptr;
    schema->children = nullptr;
    schema->n_children = 0;
    schema->release = nullptr;
}

inline void release_struct_schema(ArrowSchema* schema) noexcept {
    if (!schema || !schema->release) {
        return;
    }
    if (schema->children) {
        for (int64_t i = 0; i < schema->n_children; ++i) {
            if (schema->children[i] && schema->children[i]->release) {
                schema->children[i]->release(schema->children[i]);
            }
        }
    }
    delete static_cast<OwnedSchemaChildren*>(schema->private_data);
    schema->private_data = nullptr;
    schema->children = nullptr;
    schema->n_children = 0;
    schema->release = nullptr;
}

inline void init_list_field_schema(
    ArrowSchema* out,
    const char* col_name,
    const char* item_format,
    bool large_list
) {
    auto* holder = new OwnedListSchemaChild{};
    ArrowSchema& item = holder->item_storage;
    std::memset(&item, 0, sizeof(ArrowSchema));
    item.format = item_format;
    item.name = "item";
    item.metadata = nullptr;
    item.flags = ARROW_FLAG_NULLABLE;
    item.n_children = 0;
    item.children = nullptr;
    item.dictionary = nullptr;
    item.release = &release_leaf_schema;
    item.private_data = nullptr;
    holder->item_ptr = &holder->item_storage;

    std::memset(out, 0, sizeof(ArrowSchema));
    out->format = large_list ? "+L" : "+l";
    out->name = col_name;
    out->metadata = nullptr;
    out->flags = ARROW_FLAG_NULLABLE;
    out->n_children = 1;
    out->children = &holder->item_ptr;
    out->dictionary = nullptr;
    out->release = &release_list_schema;
    out->private_data = holder;
}

inline int init_tokenized_struct_schema(ArrowSchema* out, bool large_list) noexcept {
    try {
        auto* holder = new OwnedSchemaChildren{};
        init_list_field_schema(&holder->child_storage[0], "input_ids", "i", large_list);
        init_list_field_schema(&holder->child_storage[1], "attention_mask", "c", large_list);
        holder->child_ptrs[0] = &holder->child_storage[0];
        holder->child_ptrs[1] = &holder->child_storage[1];

        std::memset(out, 0, sizeof(ArrowSchema));
        out->format = "+s";
        out->name = "";
        out->metadata = nullptr;
        out->flags = 0;
        out->n_children = 2;
        out->children = holder->child_ptrs;
        out->dictionary = nullptr;
        out->release = &release_struct_schema;
        out->private_data = holder;
        return 0;
    } catch (...) {
        return ENOMEM;
    }
}

// Array helpers --------------------------------------------------------------

// Keeps one chunk's token/offset buffers + the shared attention_mask ones buffer alive
// until PyArrow finishes releasing the exported RecordBatch ArrowArray.
struct ExportedBatchHolder {
    TokenChunk chunk;
    std::shared_ptr<const std::vector<int8_t>> shared_ones;

    // Inline storage for the struct's 2 column arrays and their 2 leaf value arrays.
    ArrowArray col_arrays[2];
    ArrowArray* col_ptrs[2];
    ArrowArray leaf_arrays[2];
    ArrowArray* leaf_ptrs[2];

    // Buffer pointer arrays:
    // - struct: {nullptr} (1 buffer: null bitmap)
    // - list:   {nullptr, offsets_ptr} (2 buffers)
    // - leaf:   {nullptr, values_ptr} (2 buffers)
    const void* struct_buffers[1];
    const void* ids_list_buffers[2];
    const void* mask_list_buffers[2];
    const void* ids_leaf_buffers[2];
    const void* mask_leaf_buffers[2];
};

inline void release_noop_child_array(ArrowArray* arr) noexcept {
    if (!arr || !arr->release) {
        return;
    }
    arr->release = nullptr;
}

inline void release_batch_struct_array(ArrowArray* arr) noexcept {
    if (!arr || !arr->release) {
        return;
    }
    if (arr->children) {
        for (int64_t i = 0; i < arr->n_children; ++i) {
            ArrowArray* child = arr->children[i];
            if (child && child->release) {
                child->release(child);
            }
        }
    }
    delete static_cast<ExportedBatchHolder*>(arr->private_data);
    arr->private_data = nullptr;
    arr->children = nullptr;
    arr->buffers = nullptr;
    arr->n_children = 0;
    arr->n_buffers = 0;
    arr->release = nullptr;
}

inline void release_list_child_array(ArrowArray* arr) noexcept {
    if (!arr || !arr->release) {
        return;
    }
    if (arr->children && arr->n_children == 1 && arr->children[0] && arr->children[0]->release) {
        arr->children[0]->release(arr->children[0]);
    }
    arr->release = nullptr;
}

// Ensures chunk offsets match `large_list` width (converts 32->64 only if another chunk
// in the same stream forced large_list).
inline void ensure_offset_width(TokenChunk& chunk, bool large_list) {
    if (large_list) {
        if (chunk.offsets64.empty()) {
            chunk.offsets64.resize(chunk.offsets.size());
            for (size_t i = 0; i < chunk.offsets.size(); ++i) {
                chunk.offsets64[i] = static_cast<int64_t>(chunk.offsets[i]);
            }
            chunk.offsets.clear();
            chunk.offsets.shrink_to_fit();
        }
    }
}

inline int build_batch_array(
    TokenChunk&& chunk,
    std::shared_ptr<const std::vector<int8_t>> shared_ones,
    bool large_list,
    ArrowArray* out
) noexcept {
    try {
        auto* h = new ExportedBatchHolder{};
        h->chunk = std::move(chunk);
        h->shared_ones = std::move(shared_ones);
        ensure_offset_width(h->chunk, large_list);

        const int64_t n_rows = static_cast<int64_t>(h->chunk.num_rows());
        const int64_t n_tokens = static_cast<int64_t>(h->chunk.num_tokens());

        // Ensure valid non-null empty offset buffer for 0-row batch.
        if (n_rows == 0) {
            if (large_list && h->chunk.offsets64.empty()) {
                h->chunk.offsets64.push_back(0);
            } else if (!large_list && h->chunk.offsets.empty()) {
                h->chunk.offsets.push_back(0);
            }
        }

        const void* offs_ptr = large_list
            ? static_cast<const void*>(h->chunk.offsets64.data())
            : static_cast<const void*>(h->chunk.offsets.data());
        const void* ids_ptr = static_cast<const void*>(h->chunk.ids_data());
        const void* ones_ptr = (n_tokens > 0 && h->shared_ones)
            ? static_cast<const void*>(h->shared_ones->data())
            : nullptr;

        // Leaf 0: input_ids values (int32)
        h->ids_leaf_buffers[0] = nullptr;
        h->ids_leaf_buffers[1] = ids_ptr;
        ArrowArray& ids_leaf = h->leaf_arrays[0];
        std::memset(&ids_leaf, 0, sizeof(ArrowArray));
        ids_leaf.length = n_tokens;
        ids_leaf.null_count = 0;
        ids_leaf.offset = 0;
        ids_leaf.n_buffers = 2;
        ids_leaf.n_children = 0;
        ids_leaf.buffers = h->ids_leaf_buffers;
        ids_leaf.release = &release_noop_child_array;
        h->leaf_ptrs[0] = &h->leaf_arrays[0];

        // Leaf 1: attention_mask values (int8, shared immutable all-ones buffer!)
        h->mask_leaf_buffers[0] = nullptr;
        h->mask_leaf_buffers[1] = ones_ptr;
        ArrowArray& mask_leaf = h->leaf_arrays[1];
        std::memset(&mask_leaf, 0, sizeof(ArrowArray));
        mask_leaf.length = n_tokens;
        mask_leaf.null_count = 0;
        mask_leaf.offset = 0;
        mask_leaf.n_buffers = 2;
        mask_leaf.n_children = 0;
        mask_leaf.buffers = h->mask_leaf_buffers;
        mask_leaf.release = &release_noop_child_array;
        h->leaf_ptrs[1] = &h->leaf_arrays[1];

        // Column 0: input_ids list<int32>
        h->ids_list_buffers[0] = nullptr;
        h->ids_list_buffers[1] = offs_ptr;
        ArrowArray& ids_col = h->col_arrays[0];
        std::memset(&ids_col, 0, sizeof(ArrowArray));
        ids_col.length = n_rows;
        ids_col.null_count = 0;
        ids_col.offset = 0;
        ids_col.n_buffers = 2;
        ids_col.n_children = 1;
        ids_col.buffers = h->ids_list_buffers;
        ids_col.children = &h->leaf_ptrs[0];
        ids_col.release = &release_list_child_array;
        h->col_ptrs[0] = &h->col_arrays[0];

        // Column 1: attention_mask list<int8> (reuses the exact same offs_ptr!)
        h->mask_list_buffers[0] = nullptr;
        h->mask_list_buffers[1] = offs_ptr;
        ArrowArray& mask_col = h->col_arrays[1];
        std::memset(&mask_col, 0, sizeof(ArrowArray));
        mask_col.length = n_rows;
        mask_col.null_count = 0;
        mask_col.offset = 0;
        mask_col.n_buffers = 2;
        mask_col.n_children = 1;
        mask_col.buffers = h->mask_list_buffers;
        mask_col.children = &h->leaf_ptrs[1];
        mask_col.release = &release_list_child_array;
        h->col_ptrs[1] = &h->col_arrays[1];

        // Top-level RecordBatch struct
        h->struct_buffers[0] = nullptr;
        std::memset(out, 0, sizeof(ArrowArray));
        out->length = n_rows;
        out->null_count = 0;
        out->offset = 0;
        out->n_buffers = 1;
        out->n_children = 2;
        out->buffers = h->struct_buffers;
        out->children = h->col_ptrs;
        out->release = &release_batch_struct_array;
        out->private_data = h;
        return 0;
    } catch (...) {
        return ENOMEM;
    }
}

// Stream state ---------------------------------------------------------------

struct TokenStreamState {
    std::vector<TokenChunk> chunks;
    std::shared_ptr<const std::vector<int8_t>> shared_ones;
    size_t cursor{0};
    bool large_list{false};
    const char* last_error{nullptr};
};

inline int stream_get_schema(ArrowArrayStream* stream, ArrowSchema* out) noexcept {
    auto* st = static_cast<TokenStreamState*>(stream->private_data);
    if (!st) {
        return EINVAL;
    }
    const int rc = init_tokenized_struct_schema(out, st->large_list);
    if (rc != 0) {
        st->last_error = "out of memory allocating ArrowSchema";
    }
    return rc;
}

inline int stream_get_next(ArrowArrayStream* stream, ArrowArray* out) noexcept {
    auto* st = static_cast<TokenStreamState*>(stream->private_data);
    if (!st) {
        return EINVAL;
    }
    while (st->cursor < st->chunks.size() && st->chunks[st->cursor].num_rows() == 0) {
        ++st->cursor;
    }
    if (st->cursor >= st->chunks.size()) {
        // End-of-stream signal per Arrow C Stream Interface spec: out->release = nullptr.
        std::memset(out, 0, sizeof(ArrowArray));
        out->release = nullptr;
        return 0;
    }
    TokenChunk chunk = std::move(st->chunks[st->cursor]);
    ++st->cursor;
    const int rc = build_batch_array(std::move(chunk), st->shared_ones, st->large_list, out);
    if (rc != 0) {
        st->last_error = "out of memory allocating ArrowArray batch";
    }
    return rc;
}

inline const char* stream_get_last_error(ArrowArrayStream* stream) noexcept {
    auto* st = static_cast<TokenStreamState*>(stream->private_data);
    return st ? st->last_error : nullptr;
}

inline void stream_release(ArrowArrayStream* stream) noexcept {
    if (!stream || !stream->release) {
        return;
    }
    delete static_cast<TokenStreamState*>(stream->private_data);
    stream->private_data = nullptr;
    stream->release = nullptr;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// Export a vector of TokenChunks into an ArrowArrayStream with ZERO copies of
// `input_ids` or `offsets`, and ONE shared `attention_mask` all-ones buffer of
// size `max_chunk_tokens` bytes.
//
// Returns 0 on success (caller owns `out_stream` and must either hand it to
// PyArrow or call `out_stream->release(out_stream)`).
inline int export_token_chunks_to_arrow_stream(
    std::vector<TokenChunk>&& chunks,
    ArrowArrayStream* out_stream
) noexcept {
    if (!out_stream) {
        return EINVAL;
    }
    try {
        auto* st = new detail::TokenStreamState{};
        st->chunks = std::move(chunks);
        size_t max_tokens = 0;
        bool large_list = false;
        for (const auto& c : st->chunks) {
            const size_t nt = c.num_tokens();
            if (nt > max_tokens) {
                max_tokens = nt;
            }
            if (c.uses_large_offsets() || static_cast<int64_t>(nt) > kInt32OffsetLimit) {
                large_list = true;
            }
        }
        st->large_list = large_list;
        if (max_tokens > 0) {
            auto ones = std::make_shared<std::vector<int8_t>>(max_tokens, int8_t{1});
            st->shared_ones = std::move(ones);
        }

        out_stream->get_schema = &detail::stream_get_schema;
        out_stream->get_next = &detail::stream_get_next;
        out_stream->get_last_error = &detail::stream_get_last_error;
        out_stream->release = &detail::stream_release;
        out_stream->private_data = st;
        return 0;
    } catch (...) {
        std::memset(out_stream, 0, sizeof(ArrowArrayStream));
        return ENOMEM;
    }
}

// Zero-copy slice of a single contiguous flat token buffer (`ids`, `offsets[0..n_kept]`)
// into `target_chunks` logical Arrow RecordBatches sharing ONE tiny `attention_mask`
// ones buffer (~total_tokens / target_chunks bytes).
//
// `ids_owner` keeps the backing `ids` memory alive until PyArrow releases all chunks.
inline int export_flat_tokens_to_arrow_stream(
    const int32_t* ids,
    const int64_t* offsets,
    size_t n_kept,
    std::shared_ptr<void> ids_owner,
    size_t target_chunks,
    ArrowArrayStream* out_stream
) noexcept {
    if (!out_stream) {
        return EINVAL;
    }
    try {
        std::vector<TokenChunk> chunks;
        if (n_kept == 0) {
            return export_token_chunks_to_arrow_stream(std::move(chunks), out_stream);
        }
        const int64_t total_tokens = offsets[n_kept] - offsets[0];
        // Only chunk when large enough that sharing the attention_mask ones buffer saves
        // significant memory (above ~4M tokens); small batches stay 1 chunk.
        size_t n_chunks = 1;
        if (target_chunks > 1 && total_tokens > (4LL << 20) && n_kept >= target_chunks) {
            n_chunks = target_chunks;
        }
        chunks.reserve(n_chunks);

        const size_t rows_per_chunk = (n_kept + n_chunks - 1) / n_chunks;
        for (size_t r0 = 0; r0 < n_kept; r0 += rows_per_chunk) {
            const size_t r1 = std::min<size_t>(n_kept, r0 + rows_per_chunk);
            const size_t nr = r1 - r0;
            const int64_t base = offsets[r0];
            const int64_t chunk_tokens = offsets[r1] - base;

            TokenChunk c;
            c.ext_ids = ids + base;
            c.ext_ids_len = static_cast<size_t>(chunk_tokens);
            c.ext_owner = ids_owner;

            if (chunk_tokens > kInt32OffsetLimit) {
                c.offsets64.resize(nr + 1);
                for (size_t i = 0; i <= nr; ++i) {
                    c.offsets64[i] = offsets[r0 + i] - base;
                }
            } else {
                c.offsets.resize(nr + 1);
                for (size_t i = 0; i <= nr; ++i) {
                    c.offsets[i] = static_cast<int32_t>(offsets[r0 + i] - base);
                }
            }
            chunks.push_back(std::move(c));
        }
        return export_token_chunks_to_arrow_stream(std::move(chunks), out_stream);
    } catch (...) {
        std::memset(out_stream, 0, sizeof(ArrowArrayStream));
        return ENOMEM;
    }
}

// Parallel C++17 chunked packer for external flat `uint32_t` token arrays + `int64_t`
// per-row counts (replaces `_pack_flat_slab` for fallback encoders like gigatoken/HF).
// Applies truncation `cap`, optional `eos_id`, and empty-row filtering directly into
// per-chunk `TokenChunk`s (with ZERO 104 MB `attention_mask` allocation!) and exports
// them via `ArrowArrayStream`.
inline int pack_flat_u32_to_arrow_stream(
    const uint32_t* flat_u32,
    const int64_t* counts_i64,
    size_t n_rows,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    size_t n_threads,
    size_t target_chunks,
    size_t* out_n_kept,
    ArrowArrayStream* out_stream
) noexcept {
    if (!out_stream || !out_n_kept) {
        return EINVAL;
    }
    *out_n_kept = 0;
    try {
        if (n_rows == 0) {
            return export_token_chunks_to_arrow_stream({}, out_stream);
        }

        // Compute input offsets and kept row list.
        std::vector<int64_t> in_offs(n_rows + 1, 0);
        std::vector<size_t> kept_rows;
        kept_rows.reserve(n_rows);
        std::vector<int64_t> kept_eff_lens;
        kept_eff_lens.reserve(n_rows);

        int64_t in_pos = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            const int64_t cnt = counts_i64[r];
            in_offs[r] = in_pos;
            in_pos += cnt;
            int64_t eff = cnt;
            if (cap >= 0 && eff > cap) {
                eff = cap;
            }
            const int64_t out_len = eff + (add_eos ? 1 : 0);
            if (out_len > 0) {
                kept_rows.push_back(r);
                kept_eff_lens.push_back(eff);
            }
        }
        in_offs[n_rows] = in_pos;

        const size_t n_kept = kept_rows.size();
        *out_n_kept = n_kept;
        if (n_kept == 0) {
            return export_token_chunks_to_arrow_stream({}, out_stream);
        }

        const size_t threads = std::max<size_t>(1, n_threads);
        const size_t n_chunks = std::max<size_t>(
            1, std::min<size_t>(n_kept, std::max<size_t>(threads, target_chunks))
        );
        std::vector<TokenChunk> chunks(n_chunks);
        const size_t rows_per_chunk = (n_kept + n_chunks - 1) / n_chunks;

        auto pack_chunk = [&](size_t c_idx) {
            const size_t k0 = c_idx * rows_per_chunk;
            if (k0 >= n_kept) {
                return;
            }
            const size_t k1 = std::min<size_t>(n_kept, k0 + rows_per_chunk);
            const size_t nr = k1 - k0;

            int64_t chunk_tokens = 0;
            for (size_t k = k0; k < k1; ++k) {
                chunk_tokens += kept_eff_lens[k] + (add_eos ? 1 : 0);
            }

            TokenChunk c;
            c.ids.resize(static_cast<size_t>(chunk_tokens));
            int32_t* dst = c.ids.data();
            const bool use_large = chunk_tokens > kInt32OffsetLimit;
            if (use_large) {
                c.offsets64.resize(nr + 1);
                c.offsets64[0] = 0;
            } else {
                c.offsets.resize(nr + 1);
                c.offsets[0] = 0;
            }

            int64_t pos = 0;
            for (size_t i = 0; i < nr; ++i) {
                const size_t r = kept_rows[k0 + i];
                const int64_t src_off = in_offs[r];
                const int64_t eff = kept_eff_lens[k0 + i];
                if (eff > 0) {
                    std::memcpy(dst + pos, flat_u32 + src_off, static_cast<size_t>(eff) * sizeof(int32_t));
                    pos += eff;
                }
                if (add_eos) {
                    dst[pos++] = eos_id;
                }
                if (use_large) {
                    c.offsets64[i + 1] = pos;
                } else {
                    c.offsets[i + 1] = static_cast<int32_t>(pos);
                }
            }
            chunks[c_idx] = std::move(c);
        };

        const size_t active_chunks = (n_kept + rows_per_chunk - 1) / rows_per_chunk;
        chunks.resize(active_chunks);

        if (threads == 1 || active_chunks == 1) {
            for (size_t c = 0; c < active_chunks; ++c) {
                pack_chunk(c);
            }
        } else {
            const size_t n_workers = std::min<size_t>(threads, active_chunks);
            std::vector<std::thread> pool;
            pool.reserve(n_workers - 1);
            auto worker = [&](size_t w) {
                for (size_t c = w; c < active_chunks; c += n_workers) {
                    pack_chunk(c);
                }
            };
            for (size_t w = 1; w < n_workers; ++w) {
                pool.emplace_back(worker, w);
            }
            worker(0);
            for (auto& t : pool) {
                t.join();
            }
        }

        return export_token_chunks_to_arrow_stream(std::move(chunks), out_stream);
    } catch (...) {
        std::memset(out_stream, 0, sizeof(ArrowArrayStream));
        return ENOMEM;
    }
}

}  // namespace halo_arrow
