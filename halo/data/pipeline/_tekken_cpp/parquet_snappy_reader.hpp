#pragma once

// Portable C++17 16-thread parallel Snappy Parquet string-column reader -> Arrow C Stream Interface.
// Decodes SNAPPY-compressed Parquet v1 DATA_PAGE (PLAIN & RLE_DICTIONARY) pages of a single
// UTF-8 BYTE_ARRAY column across `std::thread`s with zero external library dependencies.
// Returns non-zero on any unsupported page type/encoding so caller falls back to PyArrow.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "halo_arrow_output.hpp"

namespace halo_parquet {

// Bounds-checked Snappy raw block decompressor (standard Google Snappy framing).
inline bool snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, size_t& out_len) {
    size_t pos = 0;
    uint32_t ulen = 0;
    uint32_t shift = 0;
    while (pos < src_len && shift < 35) {
        uint8_t b = src[pos++];
        ulen |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) break;
        shift += 7;
    }
    if (ulen > dst_cap) return false;
    size_t op = 0;
    while (pos < src_len) {
        uint8_t tag = src[pos++];
        uint8_t kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = static_cast<uint32_t>(tag >> 2);
            if (len < 60u) {
                len += 1u;
            } else {
                uint32_t extra = len - 59u;
                if (pos + extra > src_len) return false;
                len = 0;
                for (uint32_t i = 0; i < extra; ++i) {
                    len |= static_cast<uint32_t>(src[pos++]) << (i * 8u);
                }
                len += 1u;
            }
            if (pos + len > src_len || op + len > ulen) return false;
            std::memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            uint32_t len = 0;
            uint32_t off = 0;
            if (kind == 1u) {
                if (pos >= src_len) return false;
                len = static_cast<uint32_t>((tag >> 2) & 0x07u) + 4u;
                off = (static_cast<uint32_t>(tag & 0xE0u) << 3) | static_cast<uint32_t>(src[pos++]);
            } else if (kind == 2u) {
                if (pos + 2 > src_len) return false;
                len = static_cast<uint32_t>(tag >> 2) + 1u;
                off = static_cast<uint32_t>(src[pos]) | (static_cast<uint32_t>(src[pos + 1]) << 8);
                pos += 2;
            } else {
                if (pos + 4 > src_len) return false;
                len = static_cast<uint32_t>(tag >> 2) + 1u;
                off = static_cast<uint32_t>(src[pos]) | (static_cast<uint32_t>(src[pos + 1]) << 8) |
                      (static_cast<uint32_t>(src[pos + 2]) << 16) | (static_cast<uint32_t>(src[pos + 3]) << 24);
                pos += 4;
            }
            if (off == 0u || off > op || op + len > ulen) return false;
            if (off >= len) {
                std::memcpy(dst + op, dst + op - off, len);
                op += len;
            } else {
                for (uint32_t i = 0; i < len; ++i) {
                    dst[op] = dst[op - off];
                    ++op;
                }
            }
        }
    }
    if (op != ulen) return false;
    out_len = op;
    return true;
}

// Thrift Compact Protocol helpers for Parquet PageHeader.
inline bool read_uvarint(const uint8_t* p, size_t end, size_t& pos, uint64_t& out) noexcept {
    uint64_t res = 0;
    uint32_t shift = 0;
    while (pos < end && shift < 64) {
        uint8_t b = p[pos++];
        res |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            out = res;
            return true;
        }
        shift += 7;
    }
    return false;
}

inline bool read_zigzag(const uint8_t* p, size_t end, size_t& pos, int64_t& out) noexcept {
    uint64_t u = 0;
    if (!read_uvarint(p, end, pos, u)) return false;
    out = static_cast<int64_t>((u >> 1) ^ (~(u & 1u) + 1u));
    return true;
}

inline bool skip_thrift(const uint8_t* p, size_t end, size_t& pos, uint8_t ftype) noexcept {
    switch (ftype) {
        case 1:
        case 2:
            return true;
        case 3:
            if (pos + 1 > end) return false;
            pos += 1;
            return true;
        case 4:
        case 5:
        case 6: {
            uint64_t tmp = 0;
            return read_uvarint(p, end, pos, tmp);
        }
        case 7:
            if (pos + 8 > end) return false;
            pos += 8;
            return true;
        case 8: {
            uint64_t ln = 0;
            if (!read_uvarint(p, end, pos, ln) || pos + ln > end) return false;
            pos += static_cast<size_t>(ln);
            return true;
        }
        case 9:
        case 10: {
            if (pos >= end) return false;
            uint8_t b = p[pos++];
            uint64_t sz = static_cast<uint64_t>(b >> 4);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !read_uvarint(p, end, pos, sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) {
                if (!skip_thrift(p, end, pos, et)) return false;
            }
            return true;
        }
        case 11: {
            uint64_t sz = 0;
            if (!read_uvarint(p, end, pos, sz)) return false;
            if (sz == 0u) return true;
            if (pos >= end) return false;
            uint8_t kv = p[pos++];
            for (uint64_t i = 0; i < sz; ++i) {
                if (!skip_thrift(p, end, pos, kv >> 4) || !skip_thrift(p, end, pos, kv & 0x0Fu)) return false;
            }
            return true;
        }
        case 12: {
            while (pos < end) {
                uint8_t b = p[pos++];
                if (b == 0u) return true;
                if ((b >> 4) == 0u) {
                    int64_t tmp = 0;
                    if (!read_zigzag(p, end, pos, tmp)) return false;
                }
                if (!skip_thrift(p, end, pos, b & 0x0Fu)) return false;
            }
            return false;
        }
        default:
            return false;
    }
}

struct PageMeta {
    int32_t type = -1;       // 0 = DATA_PAGE, 2 = DICTIONARY_PAGE
    int32_t uncomp_size = 0;
    int32_t comp_size = 0;
    int32_t num_values = 0;
    int32_t encoding = -1;   // 0 = PLAIN, 8 = RLE_DICTIONARY
    int32_t def_enc = 3;     // 3 = RLE
    size_t data_off = 0;     // Offset within mmap'd file
};

inline bool parse_page_header(const uint8_t* p, size_t end, size_t& pos, PageMeta& out) noexcept {
    int64_t fid = 0;
    while (pos < end) {
        uint8_t b = p[pos++];
        if (b == 0u) return true;
        uint8_t delta = b >> 4;
        uint8_t ft = b & 0x0Fu;
        if (delta != 0u) {
            fid += delta;
        } else {
            if (!read_zigzag(p, end, pos, fid)) return false;
        }
        int64_t v = 0;
        if (fid == 1 && ft == 5) {
            if (!read_zigzag(p, end, pos, v)) return false;
            out.type = static_cast<int32_t>(v);
        } else if (fid == 2 && ft == 5) {
            if (!read_zigzag(p, end, pos, v)) return false;
            out.uncomp_size = static_cast<int32_t>(v);
        } else if (fid == 3 && ft == 5) {
            if (!read_zigzag(p, end, pos, v)) return false;
            out.comp_size = static_cast<int32_t>(v);
        } else if (fid == 5 && ft == 12) {
            int64_t sfid = 0;
            while (pos < end) {
                uint8_t sb = p[pos++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, pos, sfid)) return false;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, pos, v)) return false;
                    out.num_values = static_cast<int32_t>(v);
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, pos, v)) return false;
                    out.encoding = static_cast<int32_t>(v);
                } else if (sfid == 3 && sft == 5) {
                    if (!read_zigzag(p, end, pos, v)) return false;
                    out.def_enc = static_cast<int32_t>(v);
                } else if (!skip_thrift(p, end, pos, sft)) {
                    return false;
                }
            }
        } else if (fid == 7 && ft == 12) {
            int64_t sfid = 0;
            while (pos < end) {
                uint8_t sb = p[pos++];
                if (sb == 0u) break;
                uint8_t sd = sb >> 4;
                uint8_t sft = sb & 0x0Fu;
                if (sd != 0u) sfid += sd;
                else if (!read_zigzag(p, end, pos, sfid)) return false;
                if (sfid == 1 && sft == 5) {
                    if (!read_zigzag(p, end, pos, v)) return false;
                    out.num_values = static_cast<int32_t>(v);
                } else if (sfid == 2 && sft == 5) {
                    if (!read_zigzag(p, end, pos, v)) return false;
                    out.encoding = static_cast<int32_t>(v);
                } else if (!skip_thrift(p, end, pos, sft)) {
                    return false;
                }
            }
        } else if (!skip_thrift(p, end, pos, ft)) {
            return false;
        }
    }
    return false;
}

// Decode Parquet RLE/Bit-Packed Hybrid stream of `nvals` unsigned integers with `bit_width` bits.
inline bool decode_rle_hybrid(
    const uint8_t* src,
    size_t src_len,
    uint8_t bit_width,
    size_t nvals,
    std::vector<uint32_t>& out
) {
    out.clear();
    out.reserve(nvals);
    if (bit_width == 0u) {
        out.assign(nvals, 0u);
        return true;
    }
    if (bit_width > 32u) return false;
    const uint64_t mask = (bit_width == 32u) ? 0xFFFFFFFFull : ((uint64_t{1} << bit_width) - 1ull);
    const size_t rle_bytes = (static_cast<size_t>(bit_width) + 7u) / 8u;
    size_t pos = 0;
    while (out.size() < nvals) {
        uint64_t hdr = 0;
        if (!read_uvarint(src, src_len, pos, hdr)) return false;
        if ((hdr & 1u) == 0u) {
            size_t count = static_cast<size_t>(hdr >> 1);
            if (pos + rle_bytes > src_len) return false;
            uint32_t val = 0;
            for (size_t i = 0; i < rle_bytes; ++i) {
                val |= static_cast<uint32_t>(src[pos++]) << (i * 8u);
            }
            size_t take = std::min(count, nvals - out.size());
            out.insert(out.end(), take, val);
        } else {
            size_t groups = static_cast<size_t>(hdr >> 1);
            size_t total_vals = groups * 8u;
            size_t bytes_needed = groups * static_cast<size_t>(bit_width);
            if (pos + bytes_needed > src_len) return false;
            size_t bit_pos = 0;
            size_t take = std::min(total_vals, nvals - out.size());
            for (size_t i = 0; i < take; ++i) {
                size_t byte_idx = pos + (bit_pos >> 3);
                size_t bit_off = bit_pos & 7u;
                uint64_t acc = 0;
                size_t avail = std::min<size_t>(8u, src_len - byte_idx);
                for (size_t k = 0; k < avail; ++k) {
                    acc |= static_cast<uint64_t>(src[byte_idx + k]) << (k * 8u);
                }
                out.push_back(static_cast<uint32_t>((acc >> bit_off) & mask));
                bit_pos += bit_width;
            }
            pos += bytes_needed;
        }
    }
    return out.size() == nvals;
}

struct StringChunk {
    std::vector<uint8_t> data;
    std::vector<int32_t> offsets;
    std::vector<uint8_t> validity;
    int64_t null_count = 0;
    int64_t length = 0;
};

struct StringStreamState {
    std::string col_name;
    std::vector<StringChunk> chunks;
    size_t next_idx = 0;
};

inline void release_string_schema(ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children) {
        for (int64_t i = 0; i < s->n_children; ++i) {
            if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
            delete s->children[i];
        }
        delete[] s->children;
    }
    delete static_cast<std::string*>(s->private_data);
    s->release = nullptr;
}

struct StringArrayOwner {
    std::vector<uint8_t> data;
    std::vector<int32_t> offsets;
    std::vector<uint8_t> validity;
    const void* child_bufs[3] = {nullptr, nullptr, nullptr};
    const void* struct_bufs[1] = {nullptr};
    ArrowArray child{};
    ArrowArray* child_ptrs[1] = {nullptr};
};

inline void release_string_child(ArrowArray* a) {
    if (!a || !a->release) return;
    a->release = nullptr;
}

inline void release_string_struct(ArrowArray* a) {
    if (!a || !a->release) return;
    delete static_cast<StringArrayOwner*>(a->private_data);
    a->release = nullptr;
}

inline int string_stream_get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
    auto* st = static_cast<StringStreamState*>(stream->private_data);
    std::memset(out, 0, sizeof(ArrowSchema));
    auto* name_copy = new std::string(st->col_name);
    auto* child = new ArrowSchema{};
    child->format = "u";  // utf8 (int32 offsets)
    child->name = name_copy->c_str();
    child->flags = ARROW_FLAG_NULLABLE;
    child->release = [](ArrowSchema* c) { c->release = nullptr; };

    out->format = "+s";
    out->name = "";
    out->n_children = 1;
    out->children = new ArrowSchema*[1]{child};
    out->private_data = name_copy;
    out->release = release_string_schema;
    return 0;
}

inline int string_stream_get_next(ArrowArrayStream* stream, ArrowArray* out) {
    auto* st = static_cast<StringStreamState*>(stream->private_data);
    std::memset(out, 0, sizeof(ArrowArray));
    if (st->next_idx >= st->chunks.size()) return 0;
    StringChunk& c = st->chunks[st->next_idx++];

    auto* owner = new StringArrayOwner();
    owner->data = std::move(c.data);
    owner->offsets = std::move(c.offsets);
    owner->validity = std::move(c.validity);
    owner->child_bufs[0] = owner->validity.empty() ? nullptr : owner->validity.data();
    owner->child_bufs[1] = owner->offsets.data();
    owner->child_bufs[2] = owner->data.empty() ? reinterpret_cast<const void*>(1) : owner->data.data();

    owner->child.length = c.length;
    owner->child.null_count = c.null_count;
    owner->child.offset = 0;
    owner->child.n_buffers = 3;
    owner->child.n_children = 0;
    owner->child.buffers = owner->child_bufs;
    owner->child.release = release_string_child;
    owner->child_ptrs[0] = &owner->child;

    out->length = c.length;
    out->null_count = 0;
    out->offset = 0;
    out->n_buffers = 1;
    out->n_children = 1;
    out->buffers = owner->struct_bufs;
    out->children = owner->child_ptrs;
    out->private_data = owner;
    out->release = release_string_struct;
    return 0;
}

inline const char* string_stream_last_error(ArrowArrayStream*) { return ""; }

inline void string_stream_release(ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    delete static_cast<StringStreamState*>(stream->private_data);
    stream->private_data = nullptr;
    stream->release = nullptr;
}

// Read a single SNAPPY-compressed UTF-8 BYTE_ARRAY Parquet column chunk in parallel across `n_threads`.
// Returns 0 on success, non-zero to fall back to PyArrow.
inline int read_parquet_snappy_string_column(
    const char* path,
    const char* col_name,
    int64_t start_offset,
    int64_t total_comp_size,
    bool nullable,
    int n_threads,
    ArrowArrayStream* out_stream
) {
    if (!path || !col_name || start_offset < 0 || total_comp_size <= 0 || !out_stream) return -1;
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || start_offset + total_comp_size > st.st_size) {
        ::close(fd);
        return -1;
    }
    const size_t file_sz = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return -1;

    struct MunmapGuard {
        void* p;
        size_t sz;
        ~MunmapGuard() { ::munmap(p, sz); }
    } guard{mapped, file_sz};

    const auto* buf = static_cast<const uint8_t*>(mapped);
    const size_t end = static_cast<size_t>(start_offset + total_comp_size);
    size_t pos = static_cast<size_t>(start_offset);

    std::vector<PageMeta> pages;
    pages.reserve(128);
    int dict_idx = -1;
    while (pos < end) {
        PageMeta pm{};
        if (!parse_page_header(buf, end, pos, pm)) return -1;
        if (pm.comp_size < 0 || pm.uncomp_size < 0 || pos + static_cast<size_t>(pm.comp_size) > end) return -1;
        pm.data_off = pos;
        pos += static_cast<size_t>(pm.comp_size);
        if (pm.type == 2) {
            if (dict_idx >= 0 || pm.encoding != 0) return -1;
            dict_idx = static_cast<int>(pages.size());
            pages.push_back(pm);
        } else if (pm.type == 0) {
            if ((pm.encoding != 0 && pm.encoding != 8) || pm.def_enc != 3) return -1;
            pages.push_back(pm);
        } else {
            return -1;
        }
    }
    if (pages.empty()) return -1;

    // Decode optional dictionary page first.
    std::vector<uint8_t> dict_raw;
    std::vector<uint32_t> dict_starts;
    std::vector<uint32_t> dict_lens;
    if (dict_idx >= 0) {
        const PageMeta& dm = pages[static_cast<size_t>(dict_idx)];
        dict_raw.resize(static_cast<size_t>(dm.uncomp_size));
        size_t ulen = 0;
        if (!snappy_decompress(buf + dm.data_off, static_cast<size_t>(dm.comp_size),
                               dict_raw.data(), dict_raw.size(), ulen) ||
            ulen != dict_raw.size()) {
            return -1;
        }
        dict_starts.reserve(static_cast<size_t>(dm.num_values));
        dict_lens.reserve(static_cast<size_t>(dm.num_values));
        size_t dp = 0;
        for (int32_t i = 0; i < dm.num_values; ++i) {
            if (dp + 4 > ulen) return -1;
            uint32_t slen = 0;
            std::memcpy(&slen, dict_raw.data() + dp, 4);
            dp += 4;
            if (dp + slen > ulen) return -1;
            dict_starts.push_back(static_cast<uint32_t>(dp));
            dict_lens.push_back(slen);
            dp += slen;
        }
    }

    // Collect data pages in order.
    std::vector<size_t> data_page_indices;
    data_page_indices.reserve(pages.size());
    for (size_t i = 0; i < pages.size(); ++i) {
        if (pages[i].type == 0) data_page_indices.push_back(i);
    }
    if (data_page_indices.empty()) return -1;

    std::vector<StringChunk> chunks(data_page_indices.size());
    std::atomic<bool> failed{false};
    alignas(64) std::atomic<size_t> next_page{0};
    const int threads = std::max(1, std::min(n_threads, static_cast<int>(data_page_indices.size())));

    auto worker = [&]() {
        std::vector<uint8_t> uncomp;
        std::vector<uint32_t> defs;
        std::vector<uint32_t> indices;
        while (!failed.load(std::memory_order_relaxed)) {
            size_t out_i = next_page.fetch_add(1, std::memory_order_relaxed);
            if (out_i >= data_page_indices.size()) break;
            const PageMeta& pm = pages[data_page_indices[out_i]];
            uncomp.resize(static_cast<size_t>(pm.uncomp_size));
            size_t ulen = 0;
            if (!snappy_decompress(buf + pm.data_off, static_cast<size_t>(pm.comp_size),
                                   uncomp.data(), uncomp.size(), ulen) ||
                ulen != uncomp.size()) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            size_t p = 0;
            const int32_t nvals = pm.num_values;
            bool all_valid = true;
            if (nullable) {
                if (p + 4 > ulen) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                uint32_t def_len = 0;
                std::memcpy(&def_len, uncomp.data() + p, 4);
                p += 4;
                if (p + def_len > ulen) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (!decode_rle_hybrid(uncomp.data() + p, def_len, 1, static_cast<size_t>(nvals), defs)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                p += def_len;
                for (uint32_t d : defs) {
                    if (d == 0u) {
                        all_valid = false;
                        break;
                    }
                }
            }

            StringChunk& ch = chunks[out_i];
            ch.length = nvals;
            ch.offsets.reserve(static_cast<size_t>(nvals) + 1);
            ch.offsets.push_back(0);
            if (!all_valid) {
                ch.validity.assign((static_cast<size_t>(nvals) + 7u) / 8u, 0u);
            }

            if (pm.encoding == 0) {
                // PLAIN BYTE_ARRAY: 4-byte little-endian length + bytes.
                ch.data.reserve(ulen > p ? (ulen - p) : 0);
                for (int32_t i = 0; i < nvals; ++i) {
                    if (!all_valid && defs[static_cast<size_t>(i)] == 0u) {
                        ++ch.null_count;
                        ch.offsets.push_back(static_cast<int32_t>(ch.data.size()));
                        continue;
                    }
                    if (!all_valid) {
                        ch.validity[static_cast<size_t>(i) >> 3] |= static_cast<uint8_t>(1u << (i & 7));
                    }
                    if (p + 4 > ulen) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    uint32_t slen = 0;
                    std::memcpy(&slen, uncomp.data() + p, 4);
                    p += 4;
                    if (p + slen > ulen || ch.data.size() + slen > static_cast<size_t>(halo_arrow::kInt32OffsetLimit)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    ch.data.insert(ch.data.end(), uncomp.data() + p, uncomp.data() + p + slen);
                    p += slen;
                    ch.offsets.push_back(static_cast<int32_t>(ch.data.size()));
                }
            } else {
                // RLE_DICTIONARY: 1-byte bit_width + RLE/Bit-Packed indices.
                if (dict_idx < 0 || p >= ulen) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                uint8_t bw = uncomp[p++];
                size_t non_null = static_cast<size_t>(nvals);
                if (!all_valid) {
                    non_null = 0;
                    for (uint32_t d : defs) non_null += (d != 0u ? 1u : 0u);
                }
                if (!decode_rle_hybrid(uncomp.data() + p, ulen - p, bw, non_null, indices)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                size_t idx_pos = 0;
                for (int32_t i = 0; i < nvals; ++i) {
                    if (!all_valid && defs[static_cast<size_t>(i)] == 0u) {
                        ++ch.null_count;
                        ch.offsets.push_back(static_cast<int32_t>(ch.data.size()));
                        continue;
                    }
                    if (!all_valid) {
                        ch.validity[static_cast<size_t>(i) >> 3] |= static_cast<uint8_t>(1u << (i & 7));
                    }
                    uint32_t di = indices[idx_pos++];
                    if (di >= dict_starts.size()) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const uint32_t ds = dict_starts[di];
                    const uint32_t dl = dict_lens[di];
                    if (ch.data.size() + dl > static_cast<size_t>(halo_arrow::kInt32OffsetLimit)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    ch.data.insert(ch.data.end(), dict_raw.data() + ds, dict_raw.data() + ds + dl);
                    ch.offsets.push_back(static_cast<int32_t>(ch.data.size()));
                }
            }
        }
    };

    if (threads == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads - 1));
        for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }
    if (failed.load(std::memory_order_relaxed)) return -1;

    auto* state = new StringStreamState{col_name, std::move(chunks), 0};
    out_stream->get_schema = string_stream_get_schema;
    out_stream->get_next = string_stream_get_next;
    out_stream->get_last_error = string_stream_last_error;
    out_stream->release = string_stream_release;
    out_stream->private_data = state;
    return 0;
}

}  // namespace halo_parquet
