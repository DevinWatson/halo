// Copyright 2026 Halo Contributors. Licensed under the Apache License, Version 2.0.
// Freestanding C11 Tekken v15 JSON tokenizer loader & engine lifecycle.
// Cleanly modularized so the 16-core SIMD JSON vocab parser (Slice 2) can plug in directly.

#ifndef HALO_TEKKEN_INIT_H
#define HALO_TEKKEN_INIT_H

#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tekken_internal.h"

static int16_t halo_gpt2_u2b_table[512];
static pthread_once_t halo_gpt2_u2b_once = PTHREAD_ONCE_INIT;

static void halo_init_gpt2_u2b_once(void) {
    for (int i = 0; i < 512; ++i) halo_gpt2_u2b_table[i] = -1;
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (direct[b]) halo_gpt2_u2b_table[b] = (int16_t)b;
        else halo_gpt2_u2b_table[256 + n++] = (int16_t)b;
    }
}

static inline const int16_t* halo_gpt2_u2b(void) {
    pthread_once(&halo_gpt2_u2b_once, halo_init_gpt2_u2b_once);
    return halo_gpt2_u2b_table;
}

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} HaloByteBuf;

static inline bool halo_bb_push(HaloByteBuf* b, uint8_t c) {
    if (b->len == b->cap) {
        size_t ncap = b->cap ? (b->cap << 1u) : 256u;
        uint8_t* p = (uint8_t*)realloc(b->data, ncap);
        if (!p) return false;
        b->data = p;
        b->cap = ncap;
    }
    b->data[b->len++] = c;
    return true;
}

static inline bool halo_bb_append(HaloByteBuf* b, const uint8_t* src, size_t n) {
    if (n == 0u) return true;
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap : 256u;
        while (ncap < b->len + n) ncap <<= 1u;
        uint8_t* p = (uint8_t*)realloc(b->data, ncap);
        if (!p) return false;
        b->data = p;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static bool halo_parse_json_string(const char* s, size_t n, size_t* pos, HaloByteBuf* out) {
    out->len = 0;
    while (*pos < n) {
        unsigned char c = (unsigned char)s[(*pos)++];
        if (c == '"') return true;
        if (c != '\\') {
            if (!halo_bb_push(out, c)) return false;
            continue;
        }
        if (*pos >= n) return false;
        char esc = s[(*pos)++];
        switch (esc) {
            case '"': if (!halo_bb_push(out, '"')) return false; break;
            case '\\': if (!halo_bb_push(out, '\\')) return false; break;
            case '/': if (!halo_bb_push(out, '/')) return false; break;
            case 'b': if (!halo_bb_push(out, '\b')) return false; break;
            case 'f': if (!halo_bb_push(out, '\f')) return false; break;
            case 'n': if (!halo_bb_push(out, '\n')) return false; break;
            case 'r': if (!halo_bb_push(out, '\r')) return false; break;
            case 't': if (!halo_bb_push(out, '\t')) return false; break;
            case 'u': {
                if (*pos + 4u > n) return false;
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = s[(*pos)++];
                    uint32_t v = 0;
                    if (h >= '0' && h <= '9') v = (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') v = (uint32_t)(10 + h - 'a');
                    else if (h >= 'A' && h <= 'F') v = (uint32_t)(10 + h - 'A');
                    else return false;
                    cp = (cp << 4u) | v;
                }
                if (cp >= 0xD800u && cp <= 0xDBFFu && *pos + 6u <= n && s[*pos] == '\\' && s[*pos + 1u] == 'u') {
                    *pos += 2u;
                    uint32_t low = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[(*pos)++];
                        uint32_t v = 0;
                        if (h >= '0' && h <= '9') v = (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') v = (uint32_t)(10 + h - 'a');
                        else if (h >= 'A' && h <= 'F') v = (uint32_t)(10 + h - 'A');
                        else return false;
                        low = (low << 4u) | v;
                    }
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    }
                }
                if (cp < 0x80u) {
                    if (!halo_bb_push(out, (uint8_t)cp)) return false;
                } else if (cp < 0x800u) {
                    uint8_t tmp[2] = {(uint8_t)(0xC0u | (cp >> 6u)), (uint8_t)(0x80u | (cp & 0x3Fu))};
                    if (!halo_bb_append(out, tmp, 2u)) return false;
                } else if (cp < 0x10000u) {
                    uint8_t tmp[3] = {
                        (uint8_t)(0xE0u | (cp >> 12u)),
                        (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
                        (uint8_t)(0x80u | (cp & 0x3Fu)),
                    };
                    if (!halo_bb_append(out, tmp, 3u)) return false;
                } else {
                    uint8_t tmp[4] = {
                        (uint8_t)(0xF0u | (cp >> 18u)),
                        (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu)),
                        (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
                        (uint8_t)(0x80u | (cp & 0x3Fu)),
                    };
                    if (!halo_bb_append(out, tmp, 4u)) return false;
                }
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

static inline void halo_skip_ws(const char* s, size_t n, size_t* pos) {
    while (*pos < n) {
        char c = s[*pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++(*pos);
        else break;
    }
}

static bool halo_decode_bytelevel(const uint8_t* p, size_t n, const int16_t* u2b, HaloByteBuf* out) {
    out->len = 0;
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            cp = b0;
            i += 1u;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < n) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)(p[i + 1u] & 0x3Fu);
            i += 2u;
        } else {
            return false;
        }
        if (cp >= 512u || u2b[cp] < 0) return false;
        if (!halo_bb_push(out, (uint8_t)u2b[cp])) return false;
    }
    return true;
}

static bool halo_json_slice_has_kv(const char* buf, size_t lo, size_t hi, const char* key, const char* val) {
    size_t klen = strlen(key), vlen = strlen(val);
    const char* cur = buf + lo;
    const char* end = buf + hi;
    while (cur + klen <= end) {
        const char* found = (const char*)memchr(cur, key[0], (size_t)(end - cur));
        if (!found || found + klen > end) return false;
        if (memcmp(found, key, klen) == 0) {
            const char* q = found + klen;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
            if (q < end && *q == ':') {
                ++q;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
                if (q + vlen <= end && memcmp(q, val, vlen) == 0) return true;
            }
        }
        cur = found + 1;
    }
    return false;
}

static size_t halo_mem_find(const char* buf, size_t len, const char* needle, size_t start) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || start + nlen > len) return SIZE_MAX;
    const char* cur = buf + start;
    const char* end = buf + len - nlen + 1u;
    while (cur < end) {
        const char* p = (const char*)memchr(cur, needle[0], (size_t)(end - cur));
        if (!p) return SIZE_MAX;
        if (memcmp(p, needle, nlen) == 0) return (size_t)(p - buf);
        cur = p + 1;
    }
    return SIZE_MAX;
}

static inline bool halo_bb_eq(const HaloByteBuf* b, const char* lit) {
    size_t n = strlen(lit);
    return b->len == n && memcmp(b->data, lit, n) == 0;
}

HaloTekkenEngine* halo_tekken_create_engine_from_json(
    const char* path, int include_specials, int require_v15, size_t* out_vocab_size) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t n = (size_t)st.st_size;
    void* mapped = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;

    const char* s = (const char*)mapped;
    HaloTekkenEngine* eng = NULL;
    HaloByteBuf spec_bytes = {0}, key = {0}, val = {0}, content = {0};
    HaloByteBuf vocab_bytes = {0}, tok_str = {0}, raw_bytes = {0};
    int32_t* spec_offs = NULL;
    uint32_t* spec_ids = NULL;
    uint8_t* spec_flags = NULL;
    size_t spec_len = 0, spec_cap = 0;
    uint32_t* vocab_offs = NULL;
    uint32_t* vocab_ids = NULL;
    size_t vocab_len = 0, vocab_cap = 140000u;

    size_t model_pos = halo_mem_find(s, n, "\"model\"", 0u);
    if (model_pos == SIZE_MAX) goto fail;
    size_t vocab_pos = halo_mem_find(s, n, "\"vocab\"", model_pos);
    if (vocab_pos == SIZE_MAX) goto fail;

    if (require_v15) {
        if (!halo_json_slice_has_kv(s, 0u, model_pos, "\"normalizer\"", "null")) goto fail;
        size_t pre_pos = halo_mem_find(s, n, "\"pre_tokenizer\"", 0u);
        if (pre_pos == SIZE_MAX || pre_pos >= model_pos) goto fail;
        static const char kJsonRegex[] =
            "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"
            "[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
            "|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
        size_t rx_pos = halo_mem_find(s, n, kJsonRegex, pre_pos);
        if (rx_pos == SIZE_MAX || rx_pos >= model_pos) goto fail;
        if (!halo_json_slice_has_kv(s, pre_pos, model_pos, "\"behavior\"", "\"Isolated\"")) goto fail;
        if (!halo_json_slice_has_kv(s, pre_pos, model_pos, "\"invert\"", "false")) goto fail;
        if (!halo_json_slice_has_kv(s, pre_pos, model_pos, "\"type\"", "\"ByteLevel\"")) goto fail;
        if (!halo_json_slice_has_kv(s, pre_pos, model_pos, "\"add_prefix_space\"", "false")) goto fail;
        if (!halo_json_slice_has_kv(s, pre_pos, model_pos, "\"use_regex\"", "false")) goto fail;
        if (!halo_json_slice_has_kv(s, model_pos, vocab_pos, "\"type\"", "\"BPE\"")) goto fail;
        if (!halo_json_slice_has_kv(s, model_pos, vocab_pos, "\"ignore_merges\"", "true")) goto fail;
        if (!halo_json_slice_has_kv(s, model_pos, vocab_pos, "\"dropout\"", "null")) goto fail;
        if (!halo_json_slice_has_kv(s, model_pos, vocab_pos, "\"byte_fallback\"", "false")) goto fail;
        if (!halo_json_slice_has_kv(s, model_pos, vocab_pos, "\"fuse_unk\"", "false")) goto fail;
    }

    eng = (HaloTekkenEngine*)calloc(1, sizeof(HaloTekkenEngine));
    if (!eng) goto fail;
    halo_scanner_init(&eng->scanner);

    if (include_specials) {
        size_t at_pos = halo_mem_find(s, n, "\"added_tokens\"", 0u);
        if (at_pos != SIZE_MAX) {
            const char* lb = (const char*)memchr(s + at_pos, '[', n - at_pos);
            if (lb) {
                size_t p = (size_t)(lb - s) + 1u;
                while (p < n) {
                    halo_skip_ws(s, n, &p);
                    if (p >= n || s[p] == ']') break;
                    if (s[p] == ',') { ++p; continue; }
                    if (s[p] != '{') break;
                    ++p;
                    uint32_t id = 0;
                    bool has_id = false;
                    content.len = 0;
                    uint8_t flags = 0;
                    while (p < n) {
                        halo_skip_ws(s, n, &p);
                        if (p >= n || s[p] == '}') { ++p; break; }
                        if (s[p] == ',') { ++p; continue; }
                        if (s[p] != '"') goto fail;
                        ++p;
                        if (!halo_parse_json_string(s, n, &p, &key)) goto fail;
                        halo_skip_ws(s, n, &p);
                        if (p >= n || s[p] != ':') goto fail;
                        ++p;
                        halo_skip_ws(s, n, &p);
                        if (halo_bb_eq(&key, "id")) {
                            id = 0;
                            while (p < n && s[p] >= '0' && s[p] <= '9') id = id * 10u + (uint32_t)(s[p++] - '0');
                            has_id = true;
                        } else if (halo_bb_eq(&key, "content")) {
                            if (p >= n || s[p] != '"') goto fail;
                            ++p;
                            if (!halo_parse_json_string(s, n, &p, &content)) goto fail;
                        } else if (halo_bb_eq(&key, "single_word") || halo_bb_eq(&key, "lstrip") ||
                                   halo_bb_eq(&key, "rstrip") || halo_bb_eq(&key, "special")) {
                            bool bval = (p < n && s[p] == 't');
                            while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) ++p;
                            if (bval) {
                                if (halo_bb_eq(&key, "single_word")) flags |= HALO_TOK_FLAG_SINGLE_WORD;
                                else if (halo_bb_eq(&key, "lstrip")) flags |= HALO_TOK_FLAG_LSTRIP;
                                else if (halo_bb_eq(&key, "rstrip")) flags |= HALO_TOK_FLAG_RSTRIP;
                                else if (halo_bb_eq(&key, "special")) flags |= HALO_TOK_FLAG_SPECIAL;
                            }
                        } else if (p < n && s[p] == '"') {
                            ++p;
                            if (!halo_parse_json_string(s, n, &p, &val)) goto fail;
                        } else {
                            while (p < n && s[p] != ',' && s[p] != '}') ++p;
                        }
                    }
                    if (has_id && content.len > 0u) {
                        if (spec_len == spec_cap) {
                            size_t ncap = spec_cap ? (spec_cap << 1u) : 1024u;
                            int32_t* no = (int32_t*)realloc(spec_offs, (ncap + 1u) * sizeof(int32_t));
                            uint32_t* ni = (uint32_t*)realloc(spec_ids, ncap * sizeof(uint32_t));
                            uint8_t* nf = (uint8_t*)realloc(spec_flags, ncap * sizeof(uint8_t));
                            if (!no || !ni || !nf) {
                                free(no ? no : spec_offs);
                                free(ni ? ni : spec_ids);
                                free(nf ? nf : spec_flags);
                                spec_offs = NULL;
                                spec_ids = NULL;
                                spec_flags = NULL;
                                goto fail;
                            }
                            spec_offs = no;
                            spec_ids = ni;
                            spec_flags = nf;
                            if (spec_cap == 0u) spec_offs[0] = 0;
                            spec_cap = ncap;
                        }
                        if (!halo_bb_append(&spec_bytes, content.data, content.len)) goto fail;
                        spec_offs[spec_len + 1u] = (int32_t)spec_bytes.len;
                        spec_ids[spec_len] = id;
                        spec_flags[spec_len] = flags;
                        ++spec_len;
                    }
                }
            }
        }
    }

    const char* lbrace = (const char*)memchr(s + vocab_pos, '{', n - vocab_pos);
    if (!lbrace) goto fail;
    size_t p = (size_t)(lbrace - s) + 1u;

    const int16_t* u2b = halo_gpt2_u2b();
    vocab_bytes.data = (uint8_t*)malloc(1u << 20u);
    vocab_bytes.cap = vocab_bytes.data ? (1u << 20u) : 0u;
    vocab_offs = (uint32_t*)malloc((vocab_cap + 1u) * sizeof(uint32_t));
    vocab_ids = (uint32_t*)malloc(vocab_cap * sizeof(uint32_t));
    if (!vocab_bytes.data || !vocab_offs || !vocab_ids) goto fail;
    vocab_offs[0] = 0u;

    size_t total_vocab_entries = 0u;
    while (p < n) {
        halo_skip_ws(s, n, &p);
        if (p >= n || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '"') goto fail;
        ++p;
        if (!halo_parse_json_string(s, n, &p, &tok_str)) goto fail;
        halo_skip_ws(s, n, &p);
        if (p >= n || s[p] != ':') goto fail;
        ++p;
        halo_skip_ws(s, n, &p);
        if (p >= n || s[p] < '0' || s[p] > '9') goto fail;
        uint32_t tid = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') tid = tid * 10u + (uint32_t)(s[p++] - '0');
        ++total_vocab_entries;
        if (halo_decode_bytelevel(tok_str.data, tok_str.len, u2b, &raw_bytes) && raw_bytes.len > 0u) {
            if (vocab_len == vocab_cap) {
                size_t ncap = vocab_cap << 1u;
                uint32_t* no = (uint32_t*)realloc(vocab_offs, (ncap + 1u) * sizeof(uint32_t));
                uint32_t* ni = (uint32_t*)realloc(vocab_ids, ncap * sizeof(uint32_t));
                if (!no || !ni) {
                    free(no ? no : vocab_offs);
                    free(ni ? ni : vocab_ids);
                    vocab_offs = NULL;
                    vocab_ids = NULL;
                    goto fail;
                }
                vocab_offs = no;
                vocab_ids = ni;
                vocab_cap = ncap;
            }
            if (!halo_bb_append(&vocab_bytes, raw_bytes.data, raw_bytes.len)) goto fail;
            vocab_offs[vocab_len + 1u] = (uint32_t)vocab_bytes.len;
            vocab_ids[vocab_len] = tid;
            ++vocab_len;
        }
    }

    if (!halo_vocab_build(&eng->vocab, vocab_bytes.data, vocab_offs, vocab_ids, (uint32_t)vocab_len)) goto fail;
    eng->vocab_size = total_vocab_entries;
    if (spec_len > 0u) {
        if (!halo_scanner_build(&eng->scanner, spec_bytes.data, spec_offs, spec_ids, spec_flags, (int32_t)spec_len)) {
            goto fail;
        }
        eng->has_specials = true;
    }
    if (out_vocab_size) *out_vocab_size = eng->vocab_size;
    goto done;

fail:
    if (eng) {
        halo_tekken_destroy_engine(eng);
        eng = NULL;
    }
done:
    free(spec_bytes.data);
    free(key.data);
    free(val.data);
    free(content.data);
    free(vocab_bytes.data);
    free(tok_str.data);
    free(raw_bytes.data);
    free(spec_offs);
    free(spec_ids);
    free(spec_flags);
    free(vocab_offs);
    free(vocab_ids);
    munmap(mapped, n);
    return eng;
}

void halo_tekken_destroy_engine(HaloTekkenEngine* eng) {
    if (!eng) return;
    halo_vocab_free(&eng->vocab);
    halo_scanner_free(&eng->scanner);
    free(eng);
}

#endif  // HALO_TEKKEN_INIT_H
