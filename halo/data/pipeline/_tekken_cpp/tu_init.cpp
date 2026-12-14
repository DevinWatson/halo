#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "halo_arrow_output.hpp"
#include "tekken_engine_internal.hpp"

namespace halo_engine_api {

namespace {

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
            if (direct[b]) table[b] = static_cast<int16_t>(b);
            else table[256 + n++] = static_cast<int16_t>(b);
        }
        initialized = true;
    }
    return table;
}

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

}  // namespace

TekkenEngine* create_engine_from_json(
    const char* path, bool include_specials, bool require_v15, size_t* out_vocab_size) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return nullptr;
    }
    const size_t n = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return nullptr;
    struct MGuard {
        void* p;
        size_t sz;
        ~MGuard() { ::munmap(p, sz); }
    } mguard{mapped, n};

    const char* s = static_cast<const char*>(mapped);
    size_t model_pos = mem_find(s, n, "\"model\"");
    if (model_pos == std::string::npos) return nullptr;
    size_t vocab_pos = mem_find(s, n, "\"vocab\"", model_pos);
    if (vocab_pos == std::string::npos) return nullptr;

    if (require_v15) {
        if (!json_slice_has_kv(s, 0, model_pos, "\"normalizer\"", "null")) return nullptr;
        size_t pre_pos = mem_find(s, n, "\"pre_tokenizer\"");
        if (pre_pos == std::string::npos || pre_pos >= model_pos) return nullptr;
        const char* kJsonRegex =
            "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
        size_t rx_pos = mem_find(s, n, kJsonRegex, pre_pos);
        if (rx_pos == std::string::npos || rx_pos >= model_pos) return nullptr;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"behavior\"", "\"Isolated\"")) return nullptr;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"invert\"", "false")) return nullptr;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"type\"", "\"ByteLevel\"")) return nullptr;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"add_prefix_space\"", "false")) return nullptr;
        if (!json_slice_has_kv(s, pre_pos, model_pos, "\"use_regex\"", "false")) return nullptr;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"type\"", "\"BPE\"")) return nullptr;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"ignore_merges\"", "true")) return nullptr;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"dropout\"", "null")) return nullptr;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"byte_fallback\"", "false")) return nullptr;
        if (!json_slice_has_kv(s, model_pos, vocab_pos, "\"fuse_unk\"", "false")) return nullptr;
    }

    auto eng = std::make_unique<TekkenEngine>();
    std::vector<uint8_t> spec_bytes;
    std::vector<int32_t> spec_offs(1, 0);
    std::vector<uint32_t> spec_ids;
    std::vector<uint8_t> spec_flags;

    if (include_specials) {
        size_t at_pos = mem_find(s, n, "\"added_tokens\"");
        if (at_pos != std::string::npos) {
            const char* lb = static_cast<const char*>(std::memchr(s + at_pos, '[', n - at_pos));
            if (lb) {
                size_t p = static_cast<size_t>(lb - s) + 1;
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
                        if (s[p] != '"') return nullptr;
                        ++p;
                        if (!parse_json_string(s, n, p, key)) return nullptr;
                        skip_ws(s, n, p);
                        if (p >= n || s[p] != ':') return nullptr;
                        ++p;
                        skip_ws(s, n, p);
                        if (key == "id") {
                            id = 0;
                            while (p < n && s[p] >= '0' && s[p] <= '9') id = id * 10u + static_cast<uint32_t>(s[p++] - '0');
                            has_id = true;
                        } else if (key == "content") {
                            if (p >= n || s[p] != '"') return nullptr;
                            ++p;
                            if (!parse_json_string(s, n, p, content)) return nullptr;
                        } else if (key == "single_word" || key == "lstrip" || key == "rstrip" || key == "special") {
                            bool bval = (p < n && s[p] == 't');
                            while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) ++p;
                            if (bval) {
                                if (key == "single_word") flags |= halo::tok::kTokFlagSingleWord;
                                else if (key == "lstrip") flags |= halo::tok::kTokFlagLstrip;
                                else if (key == "rstrip") flags |= halo::tok::kTokFlagRstrip;
                                else if (key == "special") flags |= halo::tok::kTokFlagSpecial;
                            }
                        } else if (p < n && s[p] == '"') {
                            ++p;
                            if (!parse_json_string(s, n, p, val)) return nullptr;
                        } else {
                            while (p < n && s[p] != ',' && s[p] != '}') ++p;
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

    const char* lbrace = static_cast<const char*>(std::memchr(s + vocab_pos, '{', n - vocab_pos));
    if (!lbrace) return nullptr;
    size_t p = static_cast<size_t>(lbrace - s) + 1;

    const int16_t* u2b = gpt2_unicode_to_byte_table();
    std::vector<uint8_t> vocab_bytes;
    std::vector<uint32_t> vocab_offs(1, 0);
    std::vector<uint32_t> vocab_ids;
    vocab_bytes.reserve(1 << 20);
    vocab_offs.reserve(140000);
    vocab_ids.reserve(140000);
    size_t total_vocab_entries = 0;

    std::string tok_str;
    std::vector<uint8_t> raw_bytes;
    while (p < n) {
        skip_ws(s, n, p);
        if (p >= n || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '"') return nullptr;
        ++p;
        if (!parse_json_string(s, n, p, tok_str)) return nullptr;
        skip_ws(s, n, p);
        if (p >= n || s[p] != ':') return nullptr;
        ++p;
        skip_ws(s, n, p);
        if (p >= n || s[p] < '0' || s[p] > '9') return nullptr;
        uint32_t tid = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') tid = tid * 10u + static_cast<uint32_t>(s[p++] - '0');
        ++total_vocab_entries;
        if (decode_bytelevel_str(tok_str, u2b, raw_bytes) && !raw_bytes.empty()) {
            vocab_bytes.insert(vocab_bytes.end(), raw_bytes.begin(), raw_bytes.end());
            vocab_offs.push_back(static_cast<uint32_t>(vocab_bytes.size()));
            vocab_ids.push_back(tid);
        }
    }
    if (!eng->vocab.build(
            vocab_bytes.data(), vocab_offs.data(), vocab_ids.data(), static_cast<uint32_t>(vocab_ids.size()))) {
        return nullptr;
    }
    eng->vocab_size = total_vocab_entries;
    if (!spec_ids.empty()) {
        eng->scanner.build(
            spec_bytes.data(), spec_offs.data(), spec_ids.data(), spec_flags.data(), static_cast<int32_t>(spec_ids.size()));
        eng->has_specials = true;
    }
    if (out_vocab_size) *out_vocab_size = eng->vocab_size;
    return eng.release();
}

void destroy_engine(TekkenEngine* eng) { delete eng; }

int pack_flat_u32_to_stream(
    const uint32_t* flat_ptr,
    const int64_t* counts_ptr,
    size_t n_rows,
    int64_t cap,
    int32_t eos_id,
    bool add_eos,
    size_t n_threads,
    size_t target_chunks,
    size_t* out_kept,
    ArrowArrayStream* out_stream) {
    return halo_arrow::pack_flat_u32_to_arrow_stream(
        flat_ptr, counts_ptr, n_rows, cap, eos_id, add_eos, n_threads, target_chunks, out_kept, out_stream);
}

}  // namespace halo_engine_api
