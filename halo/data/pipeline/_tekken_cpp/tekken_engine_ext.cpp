// Unified CPython C-API C++17 Tekken v15 tokenization engine for Halo.
// Integrates:
//   - arrow_scanner.hpp   (Slice 2: zero-copy Arrow string column & special-token scanner)
//   - tekken_pretok.hpp   (Slice 3: AVX2 + full-Unicode Tekken v15 regex DFA)
//   - tekken_bpe.hpp      (Slice 4: zero-allocation SWAR Tekken BPE encoder)
//   - piece_cache.hpp     (Slice 5: fair-play per-call thread-local 256 KiB SWAR piece cache)
//   - halo_arrow_output.hpp (Slice 6: zero-copy Arrow C Stream Interface exporter)
//
// Terms §5 fair play: zero cross-call token caches or static mutable token state.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "arrow_scanner.hpp"
#include "halo_arrow_output.hpp"
#include "parquet_snappy_reader.hpp"
#include "piece_cache.hpp"
#include "tekken_bpe.hpp"
#include "tekken_pretok.hpp"

namespace {

constexpr const char* kEngineCapsuleName = "halo_tekken_engine";
constexpr const char* kArrowStreamCapsuleName = "arrow_array_stream";

struct TekkenEngine {
    halo_tekken::TekkenVocab vocab;
    halo::tok::SpecialTokenScanner scanner;
    bool has_specials = false;
    size_t vocab_size = 0;
};

void engine_capsule_destructor(PyObject* cap) {
    auto* eng = static_cast<TekkenEngine*>(PyCapsule_GetPointer(cap, kEngineCapsuleName));
    delete eng;
}

void arrow_stream_capsule_destructor(PyObject* cap) {
    auto* stream = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(cap, kArrowStreamCapsuleName));
    if (stream != nullptr) {
        if (stream->release != nullptr) {
            stream->release(stream);
        }
        delete stream;
    }
}

struct PyBufferOwner {
    Py_buffer view{};
    bool valid{false};

    ~PyBufferOwner() {
        if (valid) {
            PyGILState_STATE gstate = PyGILState_Ensure();
            PyBuffer_Release(&view);
            PyGILState_Release(gstate);
        }
    }
};

// GPT-2 ByteLevel Unicode codepoint -> raw byte table (returns -1 if unmapped).
const int16_t* gpt2_unicode_to_byte_table() noexcept {
    static int16_t table[512];
    static bool initialized = false;
    if (!initialized) {
        for (int i = 0; i < 512; ++i) table[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) {
                table[b] = static_cast<int16_t>(b);
            } else {
                table[256 + n] = static_cast<int16_t>(b);
                ++n;
            }
        }
        initialized = true;
    }
    return table;
}

// Decode a JSON string literal starting just after the opening '"', advancing pos past the closing '"'.
inline bool parse_json_string(const char* s, size_t n, size_t& pos, std::string& out) {
    out.clear();
    while (pos < n) {
        unsigned char c = static_cast<unsigned char>(s[pos++]);
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (pos >= n) return false;
        char esc = s[pos++];
        switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (pos + 4 > n) return false;
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = s[pos++];
                    uint32_t v = 0;
                    if (h >= '0' && h <= '9') v = static_cast<uint32_t>(h - '0');
                    else if (h >= 'a' && h <= 'f') v = static_cast<uint32_t>(10 + h - 'a');
                    else if (h >= 'A' && h <= 'F') v = static_cast<uint32_t>(10 + h - 'A');
                    else return false;
                    cp = (cp << 4) | v;
                }
                // Surrogate pair
                if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= n && s[pos] == '\\' && s[pos + 1] == 'u') {
                    pos += 2;
                    uint32_t low = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[pos++];
                        uint32_t v = 0;
                        if (h >= '0' && h <= '9') v = static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') v = static_cast<uint32_t>(10 + h - 'a');
                        else if (h >= 'A' && h <= 'F') v = static_cast<uint32_t>(10 + h - 'A');
                        else return false;
                        low = (low << 4) | v;
                    }
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    }
                }
                if (cp < 0x80u) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp < 0x800u) {
                    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else if (cp < 0x10000u) {
                    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else {
                    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

inline void skip_ws(const char* s, size_t n, size_t& pos) noexcept {
    while (pos < n) {
        char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
        else break;
    }
}

// Decode a ByteLevel-encoded UTF-8 token string into raw bytes.
inline bool decode_bytelevel_str(const std::string& utf8, const int16_t* u2b, std::vector<uint8_t>& out) {
    out.clear();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(utf8.data());
    size_t i = 0;
    const size_t n = utf8.size();
    while (i < n) {
        uint32_t cp = 0;
        uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(p[i + 1] & 0x3Fu));
            i += 2;
        } else {
            return false;
        }
        if (cp >= 512u || u2b[cp] < 0) return false;
        out.push_back(static_cast<uint8_t>(u2b[cp]));
    }
    return true;
}

// Fast whitespace-tolerant key:value check in a bounded JSON slice.
inline bool json_slice_has_kv(const char* buf, size_t lo, size_t hi, const char* key, const char* val) {
    const size_t klen = std::strlen(key);
    const size_t vlen = std::strlen(val);
    const char* cur = buf + lo;
    const char* end = buf + hi;
    while (cur + klen <= end) {
        const char* found = static_cast<const char*>(std::memchr(cur, key[0], static_cast<size_t>(end - cur)));
        if (!found || found + klen > end) return false;
        if (std::memcmp(found, key, klen) == 0) {
            const char* q = found + klen;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
            if (q < end && *q == ':') {
                ++q;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
                if (q + vlen <= end && std::memcmp(q, val, vlen) == 0) return true;
            }
        }
        cur = found + 1;
    }
    return false;
}

inline size_t mem_find(const char* buf, size_t len, const char* needle, size_t start = 0) noexcept {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || start + nlen > len) return std::string::npos;
    const char* cur = buf + start;
    const char* end = buf + len - nlen + 1;
    while (cur < end) {
        const char* p = static_cast<const char*>(std::memchr(cur, needle[0], static_cast<size_t>(end - cur)));
        if (!p) return std::string::npos;
        if (std::memcmp(p, needle, nlen) == 0) return static_cast<size_t>(p - buf);
        cur = p + 1;
    }
    return std::string::npos;
}

// Fast native C++17 validator + parser for HF Tekken v15 tokenizer.json (zero-copy mmap).
bool build_engine_from_tokenizer_json(const char* path, bool include_specials, bool require_tekken_v15, TekkenEngine& eng) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    const size_t n = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return false;
    struct MGuard {
        void* p;
        size_t sz;
        ~MGuard() { ::munmap(p, sz); }
    } mguard{mapped, n};

    const char* s = static_cast<const char*>(mapped);

    size_t model_pos = mem_find(s, n, "\"model\"");
    if (model_pos == std::string::npos) return false;
    size_t vocab_pos = mem_find(s, n, "\"vocab\"", model_pos);
    if (vocab_pos == std::string::npos) return false;

    if (require_tekken_v15) {
        if (!json_slice_has_kv(s, 0, model_pos, "\"normalizer\"", "null")) return false;
        size_t pre_pos = mem_find(s, n, "\"pre_tokenizer\"");
        if (pre_pos == std::string::npos || pre_pos >= model_pos) return false;
        const char* kJsonRegex =
            "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
        size_t rx_pos = mem_find(s, n, kJsonRegex, pre_pos);
        if (rx_pos == std::string::npos || rx_pos >= model_pos) return false;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"behavior\"", "\"Isolated\"")) return false;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"invert\"", "false")) return false;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"type\"", "\"ByteLevel\"")) return false;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"add_prefix_space\"", "false")) return false;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"use_regex\"", "false")) return false;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"type\"", "\"BPE\"")) return false;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"ignore_merges\"", "true")) return false;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"dropout\"", "null")) return false;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"byte_fallback\"", "false")) return false;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"fuse_unk\"", "false")) return false;
    }

    // 1. Parse "added_tokens": [ { "id": ..., "content": ..., "single_word": ..., "lstrip": ..., "rstrip": ... }, ... ]
    std::vector<uint8_t> spec_bytes;
    std::vector<int32_t> spec_offs;
    std::vector<uint32_t> spec_ids;
    std::vector<uint8_t> spec_flags;
    spec_offs.push_back(0);

    if (include_specials) {
        size_t at_pos = mem_find(s, n, "\"added_tokens\"");
        if (at_pos != std::string::npos) {
            const char* lb = static_cast<const char*>(std::memchr(s + at_pos, '[', n - at_pos));
            size_t p = lb ? static_cast<size_t>(lb - s) : std::string::npos;
            if (p != std::string::npos) {
                ++p;
                std::string key, val;
                while (p < n) {
                    skip_ws(s, n, p);
                    if (p >= n || s[p] == ']') break;
                    if (s[p] == ',') { ++p; continue; }
                    if (s[p] != '{') break;
                    ++p;
                    uint32_t id = 0;
                    bool has_id = false;
                    std::string content;
                    uint8_t flags = 0;
                    while (p < n) {
                        skip_ws(s, n, p);
                        if (p >= n || s[p] == '}') { ++p; break; }
                        if (s[p] == ',') { ++p; continue; }
                        if (s[p] != '"') return false;
                        ++p;
                        if (!parse_json_string(s, n, p, key)) return false;
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != ':') return false;
                        ++p;
                        skip_ws(s, n, p);
                        if (key == "id") {
                            id = 0;
                            while (p < n && s[p] >= '0' && s[p] <= '9') {
                                id = id * 10u + static_cast<uint32_t>(s[p++] - '0');
                            }
                            has_id = true;
                        } else if (key == "content") {
                            if (p >= n || s[p] != '"') return false;
                            ++p;
                            if (!parse_json_string(s, n, p, content)) return false;
                        } else if (key == "single_word" || key == "lstrip" || key == "rstrip" || key == "special") {
                            bool bval = (p < n && s[p] == 't');
                            while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) ++p;
                            if (bval) {
                                if (key == "single_word") flags |= halo::tok::kTokFlagSingleWord;
                                else if (key == "lstrip") flags |= halo::tok::kTokFlagLstrip;
                                else if (key == "rstrip") flags |= halo::tok::kTokFlagRstrip;
                                else if (key == "special") flags |= halo::tok::kTokFlagSpecial;
                            }
                        } else {
                            // Skip string, bool, null, or number
                            if (p < n && s[p] == '"') {
                                ++p;
                                if (!parse_json_string(s, n, p, val)) return false;
                            } else {
                                while (p < n && s[p] != ',' && s[p] != '}') ++p;
                            }
                        }
                    }
                    if (has_id && !content.empty()) {
                        spec_bytes.insert(spec_bytes.end(), content.begin(), content.end());
                        spec_offs.push_back(static_cast<int32_t>(spec_bytes.size()));
                        spec_ids.push_back(id);
                        spec_flags.push_back(flags);
                    }
                }
            }
        }
    }

    // 2. Parse "vocab": { "tok": id, ... } inside "model"
    const char* lbrace = static_cast<const char*>(std::memchr(s + vocab_pos, '{', n - vocab_pos));
    if (!lbrace) return false;
    size_t p = static_cast<size_t>(lbrace - s) + 1;

    const int16_t* u2b = gpt2_unicode_to_byte_table();
    std::vector<uint8_t> vocab_bytes;
    std::vector<uint32_t> vocab_offs;
    std::vector<uint32_t> vocab_ids;
    vocab_bytes.reserve(1 << 20);
    vocab_offs.reserve(140000);
    vocab_ids.reserve(140000);
    vocab_offs.push_back(0);
    size_t total_vocab_entries = 0;

    std::string tok_str;
    std::vector<uint8_t> raw_bytes;
    while (p < n) {
        skip_ws(s, n, p);
        if (p >= n || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '"') return false;
        ++p;
        if (!parse_json_string(s, n, p, tok_str)) return false;
        skip_ws(s, n, p);
        if (p >= n || s[p] != ':') return false;
        ++p;
        skip_ws(s, n, p);
        if (p >= n || s[p] < '0' || s[p] > '9') return false;
        uint32_t tid = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') {
            tid = tid * 10u + static_cast<uint32_t>(s[p++] - '0');
        }
        ++total_vocab_entries;
        if (decode_bytelevel_str(tok_str, u2b, raw_bytes) && !raw_bytes.empty()) {
            vocab_bytes.insert(vocab_bytes.end(), raw_bytes.begin(), raw_bytes.end());
            vocab_offs.push_back(static_cast<uint32_t>(vocab_bytes.size()));
            vocab_ids.push_back(tid);
        }
    }

    if (!eng.vocab.build(
            vocab_bytes.data(), vocab_offs.data(), vocab_ids.data(), static_cast<uint32_t>(vocab_ids.size()))) {
        return false;
    }
    eng.vocab_size = total_vocab_entries;
    if (!spec_ids.empty()) {
        eng.scanner.build(
            spec_bytes.data(),
            spec_offs.data(),
            spec_ids.data(),
            spec_flags.data(),
            static_cast<int32_t>(spec_ids.size()));
        eng.has_specials = true;
    } else {
        eng.has_specials = false;
    }
    return true;
}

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
    size_t row_base
) {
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
                for (size_t k = 0; k < take; ++k) {
                    out_ids.push_back(static_cast<int32_t>(tmp[k]));
                }
                return;
            }
            if (long_tmp.size() < plen) {
                long_tmp.resize(plen);
            }
            const size_t n_tok = eng.vocab.encode_piece(piece, plen, long_tmp.data(), ws);
            const size_t avail = cap_sz - (out_ids.size() - row_base);
            const size_t take = std::min<size_t>(n_tok, avail);
            for (size_t k = 0; k < take; ++k) {
                out_ids.push_back(static_cast<int32_t>(long_tmp[k]));
            }
        });
}

// Python API: create_engine_from_json(json_path: str, include_specials: bool = True, require_v15: bool = True)
// -> (PyCapsule, vocab_size: int) or None if not Tekken v15.
PyObject* py_create_engine_from_json(PyObject* /*self*/, PyObject* args) {
    const char* path = nullptr;
    int include_specials = 1;
    int require_v15 = 1;
    if (!PyArg_ParseTuple(args, "s|pp", &path, &include_specials, &require_v15)) {
        return nullptr;
    }
    auto eng = std::make_unique<TekkenEngine>();
    bool ok = false;
    Py_BEGIN_ALLOW_THREADS;
    ok = build_engine_from_tokenizer_json(path, include_specials != 0, require_v15 != 0, *eng);
    Py_END_ALLOW_THREADS;
    if (!ok) {
        Py_RETURN_NONE;
    }
    const size_t vsz = eng->vocab_size;
    PyObject* cap_obj = PyCapsule_New(eng.release(), kEngineCapsuleName, engine_capsule_destructor);
    if (!cap_obj) return nullptr;
    return Py_BuildValue("(NK)", cap_obj, static_cast<unsigned long long>(vsz));
}

// Python API: read_parquet_snappy_string_column(path, col_name, start_off, comp_sz, nullable, n_threads)
// -> PyCapsule("arrow_array_stream") or None on fallback.
PyObject* py_read_parquet_snappy_string_column(PyObject* /*self*/, PyObject* args) {
    const char* path = nullptr;
    const char* col_name = nullptr;
    long long start_off = 0;
    long long comp_sz = 0;
    int nullable = 1;
    int n_threads = 1;
    if (!PyArg_ParseTuple(args, "ssLLpi", &path, &col_name, &start_off, &comp_sz, &nullable, &n_threads)) {
        return nullptr;
    }
    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));
    int rc = -1;
    Py_BEGIN_ALLOW_THREADS;
    rc = halo_parquet::read_parquet_snappy_string_column(
        path,
        col_name,
        static_cast<int64_t>(start_off),
        static_cast<int64_t>(comp_sz),
        nullable != 0,
        std::max(1, n_threads),
        stream.get());
    Py_END_ALLOW_THREADS;
    if (rc != 0) {
        Py_RETURN_NONE;
    }
    return PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
}

// Python API:
// encode_arrow_chunks_to_stream(
//     engine_cap,
//     chunks_meta,   # list of (data_ptr, data_nbytes, offs_ptr, val_ptr, length, array_offset, is_large)
//     selected_ptr,  # int (0 if None)
//     num_selected,  # int (-1 if None)
//     cap,           # int (-1 if no truncation)
//     eos_id,        # int
//     add_eos,       # int (0/1)
//     n_threads,     # int
// ) -> (PyCapsule("arrow_array_stream"), kept_rows: int)
PyObject* py_encode_arrow_chunks_to_stream(PyObject* /*self*/, PyObject* args) {
    PyObject* eng_cap = nullptr;
    PyObject* chunks_seq = nullptr;
    unsigned long long sel_ptr_u64 = 0;
    long long num_selected = -1;
    long long cap = -1;
    int eos_id = 0;
    int add_eos = 0;
    int n_threads = 1;
    if (!PyArg_ParseTuple(
            args,
            "OOKLLiii",
            &eng_cap,
            &chunks_seq,
            &sel_ptr_u64,
            &num_selected,
            &cap,
            &eos_id,
            &add_eos,
            &n_threads)) {
        return nullptr;
    }
    auto* eng = static_cast<TekkenEngine*>(PyCapsule_GetPointer(eng_cap, kEngineCapsuleName));
    if (!eng) return nullptr;

    Py_ssize_t n_chunks_py = PySequence_Fast_GET_SIZE(chunks_seq);
    if (!PyList_Check(chunks_seq) && !PyTuple_Check(chunks_seq)) {
        PyErr_SetString(PyExc_TypeError, "chunks_meta must be a list or tuple");
        return nullptr;
    }
    std::vector<halo::tok::ArrowStringChunk> arrow_chunks;
    std::vector<const uint8_t*> chunk_ends;
    arrow_chunks.reserve(static_cast<size_t>(n_chunks_py));
    chunk_ends.reserve(static_cast<size_t>(n_chunks_py));

    for (Py_ssize_t i = 0; i < n_chunks_py; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(chunks_seq, i);
        unsigned long long data_u64 = 0, data_nbytes = 0, offs_u64 = 0, val_u64 = 0;
        long long length = 0, arr_off = 0;
        int is_large = 0;
        if (!PyArg_ParseTuple(
                item, "KKKKLLi", &data_u64, &data_nbytes, &offs_u64, &val_u64, &length, &arr_off, &is_large)) {
            return nullptr;
        }
        halo::tok::ArrowStringChunk c{};
        c.data = reinterpret_cast<const uint8_t*>(data_u64);
        c.offsets32 = is_large ? nullptr : reinterpret_cast<const int32_t*>(offs_u64);
        c.offsets64 = is_large ? reinterpret_cast<const int64_t*>(offs_u64) : nullptr;
        c.validity = reinterpret_cast<const uint8_t*>(val_u64);
        c.length = static_cast<int64_t>(length);
        c.array_offset = static_cast<int64_t>(arr_off);
        c.is_large = is_large;
        c._pad = 0;
        arrow_chunks.push_back(c);
        chunk_ends.push_back(c.data ? (c.data + data_nbytes) : nullptr);
    }

    const auto* sel_ptr = reinterpret_cast<const int64_t*>(sel_ptr_u64);
    halo::tok::ArrowStringColumn col(
        arrow_chunks.data(),
        static_cast<int32_t>(arrow_chunks.size()),
        sel_ptr,
        static_cast<int64_t>(num_selected));

    const int64_t total_rows = col.num_rows();
    const int threads = std::max(1, n_threads);
    constexpr int64_t kRowsPerChunk = 256;
    const size_t num_work_chunks =
        total_rows > 0 ? static_cast<size_t>((total_rows + kRowsPerChunk - 1) / kRowsPerChunk) : 0;

    std::vector<halo_arrow::TokenChunk> work_chunks(num_work_chunks);
    int64_t kept_total = 0;
    int export_rc = 0;
    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));

    Py_BEGIN_ALLOW_THREADS;
    if (num_work_chunks > 0) {
        // Precompute chunk prefix ends for slab_end lookup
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
            // Terms §5 fair play: fresh thread-local piece cache zeroed on entry AND exit.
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
                    if (!col.get_row(r, ptr, len) || len == 0 || ptr == nullptr) {
                        continue;
                    }
                    // Determine slab_end for safe 8B SWAR masked loads.
                    const uint8_t* slab_end = ptr + len;
                    if (arrow_chunks.size() == 1) {
                        slab_end = chunk_ends[0];
                    } else {
                        const int64_t phys = sel_ptr ? sel_ptr[r] : r;
                        auto it = std::upper_bound(phys_ends.begin(), phys_ends.end(), phys);
                        if (it != phys_ends.end()) {
                            slab_end = chunk_ends[static_cast<size_t>(it - phys_ends.begin())];
                        }
                    }

                    const size_t row_base = tc.ids.size();
                    if (eng->has_specials) {
                        eng->scanner.scan(
                            ptr,
                            len,
                            [&](const uint8_t* seg_p, size_t seg_n) {
                                encode_plain_segment(
                                    *eng, seg_p, seg_n, slab_end, cap, piece_cache, ws, long_tmp, tc.ids, row_base);
                            },
                            [&](uint32_t spec_id) {
                                if (cap < 0 || static_cast<int64_t>(tc.ids.size() - row_base) < cap) {
                                    tc.ids.push_back(static_cast<int32_t>(spec_id));
                                }
                            });
                    } else {
                        encode_plain_segment(
                            *eng, ptr, len, slab_end, cap, piece_cache, ws, long_tmp, tc.ids, row_base);
                    }

                    if (add_eos) {
                        tc.ids.push_back(static_cast<int32_t>(eos_id));
                    }
                    if (tc.ids.size() > row_base) {
                        tc.offsets.push_back(static_cast<int32_t>(tc.ids.size()));
                    }
                }
            }
        };

        if (actual_threads == 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(actual_threads - 1));
            for (int t = 1; t < actual_threads; ++t) {
                pool.emplace_back(worker);
            }
            worker();
            for (auto& th : pool) {
                th.join();
            }
        }
    }

    std::vector<halo_arrow::TokenChunk> non_empty;
    non_empty.reserve(work_chunks.size());
    for (auto& tc : work_chunks) {
        const size_t nr = tc.num_rows();
        if (nr > 0) {
            kept_total += static_cast<int64_t>(nr);
            non_empty.push_back(std::move(tc));
        }
    }
    export_rc = halo_arrow::export_token_chunks_to_arrow_stream(std::move(non_empty), stream.get());
    Py_END_ALLOW_THREADS;

    if (export_rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "export_token_chunks_to_arrow_stream failed");
        return nullptr;
    }
    PyObject* cap_obj = PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
    if (!cap_obj) return nullptr;
    PyObject* res = Py_BuildValue("(NL)", cap_obj, static_cast<long long>(kept_total));
    return res;
}

// Python API: pack_flat_u32_to_stream (for fallback gigatoken / HF paths)
PyObject* py_pack_flat_u32_to_stream(PyObject* /*self*/, PyObject* args) {
    PyObject* flat_obj = nullptr;
    PyObject* counts_obj = nullptr;
    long long cap = -1;
    int eos_id = 0;
    int add_eos = 0;
    int n_threads = 1;
    int target_chunks = 64;
    if (!PyArg_ParseTuple(
            args, "OOLiiii", &flat_obj, &counts_obj, &cap, &eos_id, &add_eos, &n_threads, &target_chunks)) {
        return nullptr;
    }
    auto flat_owner = std::make_shared<PyBufferOwner>();
    auto counts_owner = std::make_shared<PyBufferOwner>();
    if (PyObject_GetBuffer(flat_obj, &flat_owner->view, PyBUF_SIMPLE) != 0) return nullptr;
    flat_owner->valid = true;
    if (PyObject_GetBuffer(counts_obj, &counts_owner->view, PyBUF_SIMPLE) != 0) return nullptr;
    counts_owner->valid = true;

    const auto* flat_ptr = static_cast<const uint32_t*>(flat_owner->view.buf);
    const auto* counts_ptr = static_cast<const int64_t*>(counts_owner->view.buf);
    const size_t n_rows = static_cast<size_t>(counts_owner->view.len) / sizeof(int64_t);

    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));
    size_t kept = 0;
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS;
    rc = halo_arrow::pack_flat_u32_to_arrow_stream(
        flat_ptr,
        counts_ptr,
        n_rows,
        static_cast<int64_t>(cap),
        static_cast<int32_t>(eos_id),
        add_eos != 0,
        static_cast<size_t>(std::max(1, n_threads)),
        static_cast<size_t>(std::max(1, target_chunks)),
        &kept,
        stream.get());
    Py_END_ALLOW_THREADS;
    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "pack_flat_u32_to_arrow_stream failed");
        return nullptr;
    }
    PyObject* cap_obj = PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
    if (!cap_obj) return nullptr;
    return Py_BuildValue("(NL)", cap_obj, static_cast<long long>(kept));
}

PyMethodDef kMethods[] = {
    {"create_engine_from_json", py_create_engine_from_json, METH_VARARGS,
     "Validate and build a TekkenEngine capsule directly from HF tokenizer.json."},
    {"encode_arrow_chunks_to_stream", py_encode_arrow_chunks_to_stream, METH_VARARGS,
     "Zero-copy 16-thread Tekken v15 tokenization from Arrow string buffers to ArrowArrayStream."},
    {"pack_flat_u32_to_stream", py_pack_flat_u32_to_stream, METH_VARARGS,
     "Parallel chunked flat u32 packer to ArrowArrayStream for fallback encoders."},
    {"read_parquet_snappy_string_column", py_read_parquet_snappy_string_column, METH_VARARGS,
     "Parallel 16-thread Snappy Parquet string column reader to ArrowArrayStream."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_halo_tekken_cpp",
    "Unified C++17 SIMD zero-copy Tekken v15 tokenization engine for Halo.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__halo_tekken_cpp(void) {
    return PyModule_Create(&kModuleDef);
}
