#include "fk/qwen3_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace fk {

namespace {

bool read_file_to_string(const std::string& path, std::string& out, std::string* err_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size < 0) {
        if (err_out) *err_out = "Failed to query file size: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0 && !ifs.read(out.data(), size)) {
        if (err_out) *err_out = "Failed to read file: " + path;
        return false;
    }
    return true;
}

std::string join_path(const std::string& dir, const char* filename) {
    if (dir.empty()) return filename;
    const char back = dir.back();
    if (back == '/' || back == '\\') return dir + filename;
    return dir + "/" + filename;
}

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool decode_utf8_next(std::string_view s, size_t& pos, uint32_t& cp_out) {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        cp_out = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            cp_out = ((uint32_t(b0 & 0x1Fu) << 6) | uint32_t(b1 & 0x3Fu));
            pos += 2;
            return true;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            cp_out = ((uint32_t(b0 & 0x0Fu) << 12) |
                      (uint32_t(b1 & 0x3Fu) << 6) |
                      uint32_t(b2 & 0x3Fu));
            pos += 3;
            return true;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            cp_out = ((uint32_t(b0 & 0x07u) << 18) |
                      (uint32_t(b1 & 0x3Fu) << 12) |
                      (uint32_t(b2 & 0x3Fu) << 6) |
                      uint32_t(b3 & 0x3Fu));
            pos += 4;
            return true;
        }
    }
    // Invalid UTF-8 byte: consume 1 byte as replacement codepoint
    cp_out = 0xFFFDu;
    pos += 1;
    return true;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Parse a JSON string starting at `pos` (which must point to '"').
// Advances `pos` past the closing '"'.
bool parse_json_string(std::string_view s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (pos >= s.size()) return false;
        const char esc = s[pos++];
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
                if (pos + 4 > s.size()) return false;
                uint32_t cp = 0;
                for (int i = 0; i < 4; ++i) {
                    const int d = hex_digit(s[pos++]);
                    if (d < 0) return false;
                    cp = (cp << 4) | static_cast<uint32_t>(d);
                }
                // Handle UTF-16 surrogate pair
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = 0;
                        bool ok = true;
                        for (int i = 0; i < 4; ++i) {
                            const int d = hex_digit(s[pos + 2 + i]);
                            if (d < 0) { ok = false; break; }
                            lo = (lo << 4) | static_cast<uint32_t>(d);
                        }
                        if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                }
                append_utf8(cp, out);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

void skip_ws(std::string_view s, size_t& pos) {
    while (pos < s.size()) {
        const char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++pos;
        } else {
            break;
        }
    }
}

bool parse_json_int(std::string_view s, size_t& pos, int32_t& out) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    int64_t val = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        val = val * 10 + (s[pos] - '0');
        ++pos;
    }
    out = static_cast<int32_t>(neg ? -val : val);
    return true;
}

bool skip_json_value(std::string_view s, size_t& pos);

bool skip_json_object(std::string_view s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') {
        ++pos;
        return true;
    }
    std::string dummy;
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (!parse_json_string(s, pos, dummy)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
        if (!skip_json_value(s, pos)) return false;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

bool skip_json_array(std::string_view s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return true;
    }
    while (pos < s.size()) {
        if (!skip_json_value(s, pos)) return false;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

bool skip_json_value(std::string_view s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') {
        std::string dummy;
        return parse_json_string(s, pos, dummy);
    }
    if (c == '{') return skip_json_object(s, pos);
    if (c == '[') return skip_json_array(s, pos);
    if (s.substr(pos, 4) == "true") { pos += 4; return true; }
    if (s.substr(pos, 5) == "false") { pos += 5; return true; }
    if (s.substr(pos, 4) == "null") { pos += 4; return true; }
    // Number
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        ++pos;
        while (pos < s.size()) {
            const char ch = s[pos];
            if (std::isdigit(static_cast<unsigned char>(ch)) ||
                ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') {
                ++pos;
            } else {
                break;
            }
        }
        return true;
    }
    return false;
}

// Unicode character classification matching Qwen2 pre-tokenization regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
bool is_unicode_space(uint32_t cp) noexcept {
    if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du)) return true;
    if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u) return true;
    if (cp >= 0x2000u && cp <= 0x200Au) return true;
    if (cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return false;
}

bool is_cr_lf(uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

bool is_unicode_number(uint32_t cp) noexcept {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) return true;
    if (cp >= 0x0966u && cp <= 0x096Fu) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    return false;
}

bool is_unicode_letter(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    // Latin-1 Supplement
    if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
    if ((cp >= 0x00C0u && cp <= 0x00D6u) ||
        (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu)) return true;
    // Greek, Cyrillic, Armenian, Hebrew, Arabic
    if ((cp >= 0x0370u && cp <= 0x0377u) || (cp >= 0x037Au && cp <= 0x037Fu) ||
        (cp >= 0x0386u && cp <= 0x03FFu)) return true;
    if (cp >= 0x0400u && cp <= 0x052Fu) return true;
    if (cp >= 0x0531u && cp <= 0x0587u) return true;
    if (cp >= 0x05D0u && cp <= 0x05EAu) return true;
    if ((cp >= 0x0620u && cp <= 0x064Au) || (cp >= 0x066Eu && cp <= 0x06D5u) ||
        (cp >= 0x06EEu && cp <= 0x06FFu)) return true;
    // Indic & Southeast Asian scripts
    if ((cp >= 0x0904u && cp <= 0x0939u) || (cp >= 0x0958u && cp <= 0x0961u)) return true;
    if (cp >= 0x0E01u && cp <= 0x0E30u) return true;
    // Latin Extended Additional, Greek Extended
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;
    // Hangul Jamo
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;
    // Hiragana, Katakana, Bopomofo, Hangul Compat
    if ((cp >= 0x3041u && cp <= 0x3096u) || (cp >= 0x30A1u && cp <= 0x30FAu) ||
        (cp >= 0x3105u && cp <= 0x312Fu) || (cp >= 0x3131u && cp <= 0x318Eu) ||
        (cp >= 0x31F0u && cp <= 0x31FFu)) return true;
    // CJK Unified Ideographs & Extensions
    if ((cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2CEAFu)) return true;
    // Hangul Syllables
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;
    // Fullwidth Latin letters
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    return false;
}

uint32_t ascii_tolower(uint32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z') return cp + ('a' - 'A');
    return cp;
}

struct DecodedChar {
    uint32_t cp = 0;
    size_t byte_offset = 0;
};

} // namespace

void Qwen3Tokenizer::init_byte_tables() {
    std::array<bool, 256> direct{};
    for (int b = 0x21; b <= 0x7E; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    unicode_to_byte_.clear();
    unicode_to_byte_.reserve(256);

    uint32_t extra_cp = 256u;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = 0;
        if (direct[b]) {
            cp = static_cast<uint32_t>(b);
        } else {
            cp = extra_cp++;
        }
        unicode_to_byte_[cp] = static_cast<uint8_t>(b);

        std::string utf8_sym;
        append_utf8(cp, utf8_sym);
        auto it = token_to_id_.find(utf8_sym);
        byte_to_token_id_[b] = (it != token_to_id_.end()) ? it->second : -1;
    }
}

bool Qwen3Tokenizer::parse_vocab_json(const std::string& path, std::string* err_out) {
    std::string json;
    if (!read_file_to_string(path, json, err_out)) return false;

    std::string_view sv(json);
    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        if (err_out) *err_out = "vocab.json does not start with '{'";
        return false;
    }
    ++pos;

    token_to_id_.clear();
    token_to_id_.reserve(160000);
    int32_t max_id = -1;

    std::string key;
    skip_ws(sv, pos);
    if (pos < sv.size() && sv[pos] == '}') {
        ++pos;
    } else {
        while (pos < sv.size()) {
            skip_ws(sv, pos);
            if (!parse_json_string(sv, pos, key)) {
                if (err_out) *err_out = "Failed to parse key in vocab.json at offset " + std::to_string(pos);
                return false;
            }
            skip_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != ':') {
                if (err_out) *err_out = "Expected ':' in vocab.json at offset " + std::to_string(pos);
                return false;
            }
            ++pos;
            int32_t id = -1;
            if (!parse_json_int(sv, pos, id) || id < 0) {
                if (err_out) *err_out = "Failed to parse integer ID in vocab.json at offset " + std::to_string(pos);
                return false;
            }
            token_to_id_.emplace(key, id);
            if (id > max_id) max_id = id;

            skip_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == '}') {
                ++pos;
                break;
            }
            if (err_out) *err_out = "Unexpected character in vocab.json at offset " + std::to_string(pos);
            return false;
        }
    }

    if (max_id < 0) {
        if (err_out) *err_out = "vocab.json is empty";
        return false;
    }

    id_to_token_.assign(static_cast<size_t>(max_id) + 1, std::string{});
    for (const auto& kv : token_to_id_) {
        id_to_token_[static_cast<size_t>(kv.second)] = kv.first;
    }
    return true;
}

bool Qwen3Tokenizer::parse_merges_txt(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open merges.txt: " + path;
        return false;
    }

    merge_table_.clear();
    merge_table_.reserve(160000);

    std::string line;
    uint32_t rank = 0;
    bool first_line = true;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (first_line) {
            first_line = false;
            if (line.rfind("#version:", 0) == 0) continue;
        }
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) continue;

        const std::string left = line.substr(0, sp);
        const std::string right = line.substr(sp + 1);
        const auto it_a = token_to_id_.find(left);
        const auto it_b = token_to_id_.find(right);
        if (it_a == token_to_id_.end() || it_b == token_to_id_.end()) {
            ++rank;
            continue;
        }
        const std::string merged = left + right;
        const auto it_m = token_to_id_.find(merged);
        if (it_m == token_to_id_.end()) {
            ++rank;
            continue;
        }

        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(it_b->second));
        merge_table_.emplace(key, MergeEntry{rank, it_m->second});
        ++rank;
    }

    if (merge_table_.empty()) {
        if (err_out) *err_out = "No valid BPE merges loaded from " + path;
        return false;
    }
    return true;
}

bool Qwen3Tokenizer::parse_added_tokens(const std::string& tokenizer_dir, std::string* err_out) {
    added_tokens_.clear();
    is_special_id_.clear();

    const std::string cfg_path = join_path(tokenizer_dir, "tokenizer_config.json");
    std::string json;
    if (!read_file_to_string(cfg_path, json, err_out)) return false;

    std::string_view sv(json);
    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        if (err_out) *err_out = "tokenizer_config.json does not start with '{'";
        return false;
    }
    ++pos;

    std::string top_key;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') break;
        if (!parse_json_string(sv, pos, top_key)) {
            if (err_out) *err_out = "Failed parsing top-level key in tokenizer_config.json";
            return false;
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') return false;
        ++pos;
        skip_ws(sv, pos);

        if (top_key == "added_tokens_decoder" && pos < sv.size() && sv[pos] == '{') {
            ++pos;
            std::string id_str;
            while (pos < sv.size()) {
                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
                if (!parse_json_string(sv, pos, id_str)) {
                    if (err_out) *err_out = "Failed parsing added_tokens_decoder ID key";
                    return false;
                }
                const int32_t tok_id = static_cast<int32_t>(std::stoi(id_str));
                skip_ws(sv, pos);
                if (pos >= sv.size() || sv[pos] != ':') return false;
                ++pos;
                skip_ws(sv, pos);
                if (pos >= sv.size() || sv[pos] != '{') return false;
                ++pos;

                AddedToken at;
                at.id = tok_id;
                std::string field;
                while (pos < sv.size()) {
                    skip_ws(sv, pos);
                    if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
                    if (!parse_json_string(sv, pos, field)) return false;
                    skip_ws(sv, pos);
                    if (pos >= sv.size() || sv[pos] != ':') return false;
                    ++pos;
                    skip_ws(sv, pos);
                    if (field == "content") {
                        if (!parse_json_string(sv, pos, at.content)) return false;
                    } else if (field == "special") {
                        if (sv.substr(pos, 4) == "true") { at.special = true; pos += 4; }
                        else if (sv.substr(pos, 5) == "false") { at.special = false; pos += 5; }
                        else return false;
                    } else {
                        if (!skip_json_value(sv, pos)) return false;
                    }
                    skip_ws(sv, pos);
                    if (pos < sv.size() && sv[pos] == ',') ++pos;
                }

                if (!at.content.empty() && at.id >= 0) {
                    added_tokens_.push_back(at);
                    is_special_id_[at.id] = at.special;
                    token_to_id_[at.content] = at.id;
                    if (static_cast<size_t>(at.id) >= id_to_token_.size()) {
                        id_to_token_.resize(static_cast<size_t>(at.id) + 1);
                    }
                    id_to_token_[static_cast<size_t>(at.id)] = at.content;
                }

                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == ',') ++pos;
            }
        } else {
            if (!skip_json_value(sv, pos)) {
                if (err_out) *err_out = "Failed skipping field in tokenizer_config.json: " + top_key;
                return false;
            }
        }

        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == ',') ++pos;
    }

    // Sort added tokens by descending length so longest match wins first.
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  return a.content.size() > b.content.size();
              });
    return true;
}

bool Qwen3Tokenizer::parse_tokenizer_json(const std::string& path, std::string* err_out) {
    std::string json;
    if (!read_file_to_string(path, json, err_out)) return false;

    token_to_id_.clear();
    token_to_id_.reserve(160000);
    merge_table_.clear();
    merge_table_.reserve(160000);
    added_tokens_.clear();
    is_special_id_.clear();

    std::string_view sv(json);
    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        if (err_out) *err_out = "tokenizer.json does not start with '{'";
        return false;
    }
    ++pos;

    int32_t max_id = -1;
    std::vector<std::pair<std::string, std::string>> raw_merges;
    raw_merges.reserve(160000);

    std::string top_key;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
        if (!parse_json_string(sv, pos, top_key)) {
            if (err_out) *err_out = "Failed parsing top-level key in tokenizer.json";
            return false;
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') return false;
        ++pos;
        skip_ws(sv, pos);

        if (top_key == "added_tokens" && pos < sv.size() && sv[pos] == '[') {
            ++pos;
            while (pos < sv.size()) {
                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == ']') { ++pos; break; }
                if (sv[pos] != '{') return false;
                ++pos;
                AddedToken at;
                std::string field;
                while (pos < sv.size()) {
                    skip_ws(sv, pos);
                    if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
                    if (!parse_json_string(sv, pos, field)) return false;
                    skip_ws(sv, pos);
                    if (pos >= sv.size() || sv[pos] != ':') return false;
                    ++pos;
                    skip_ws(sv, pos);
                    if (field == "id") {
                        if (!parse_json_int(sv, pos, at.id)) return false;
                    } else if (field == "content") {
                        if (!parse_json_string(sv, pos, at.content)) return false;
                    } else if (field == "special") {
                        if (sv.substr(pos, 4) == "true") { at.special = true; pos += 4; }
                        else if (sv.substr(pos, 5) == "false") { at.special = false; pos += 5; }
                        else return false;
                    } else {
                        if (!skip_json_value(sv, pos)) return false;
                    }
                    skip_ws(sv, pos);
                    if (pos < sv.size() && sv[pos] == ',') ++pos;
                }
                if (!at.content.empty() && at.id >= 0) {
                    added_tokens_.push_back(at);
                    is_special_id_[at.id] = at.special;
                    if (at.id > max_id) max_id = at.id;
                }
                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == ',') ++pos;
            }
        } else if (top_key == "model" && pos < sv.size() && sv[pos] == '{') {
            ++pos;
            std::string mkey;
            while (pos < sv.size()) {
                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
                if (!parse_json_string(sv, pos, mkey)) return false;
                skip_ws(sv, pos);
                if (pos >= sv.size() || sv[pos] != ':') return false;
                ++pos;
                skip_ws(sv, pos);

                if (mkey == "vocab" && pos < sv.size() && sv[pos] == '{') {
                    ++pos;
                    std::string tok;
                    while (pos < sv.size()) {
                        skip_ws(sv, pos);
                        if (pos < sv.size() && sv[pos] == '}') { ++pos; break; }
                        if (!parse_json_string(sv, pos, tok)) return false;
                        skip_ws(sv, pos);
                        if (pos >= sv.size() || sv[pos] != ':') return false;
                        ++pos;
                        int32_t id = -1;
                        if (!parse_json_int(sv, pos, id)) return false;
                        token_to_id_.emplace(std::move(tok), id);
                        if (id > max_id) max_id = id;
                        skip_ws(sv, pos);
                        if (pos < sv.size() && sv[pos] == ',') ++pos;
                    }
                } else if (mkey == "merges" && pos < sv.size() && sv[pos] == '[') {
                    ++pos;
                    while (pos < sv.size()) {
                        skip_ws(sv, pos);
                        if (pos < sv.size() && sv[pos] == ']') { ++pos; break; }
                        if (sv[pos] == '[') {
                            ++pos;
                            skip_ws(sv, pos);
                            std::string left, right;
                            if (!parse_json_string(sv, pos, left)) return false;
                            skip_ws(sv, pos);
                            if (pos >= sv.size() || sv[pos] != ',') return false;
                            ++pos;
                            skip_ws(sv, pos);
                            if (!parse_json_string(sv, pos, right)) return false;
                            skip_ws(sv, pos);
                            if (pos >= sv.size() || sv[pos] != ']') return false;
                            ++pos;
                            raw_merges.emplace_back(std::move(left), std::move(right));
                        } else if (sv[pos] == '"') {
                            std::string pair_str;
                            if (!parse_json_string(sv, pos, pair_str)) return false;
                            const size_t sp = pair_str.find(' ');
                            if (sp != std::string::npos && sp > 0 && sp + 1 < pair_str.size()) {
                                raw_merges.emplace_back(pair_str.substr(0, sp), pair_str.substr(sp + 1));
                            }
                        } else {
                            return false;
                        }
                        skip_ws(sv, pos);
                        if (pos < sv.size() && sv[pos] == ',') ++pos;
                    }
                } else {
                    if (!skip_json_value(sv, pos)) return false;
                }
                skip_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == ',') ++pos;
            }
        } else {
            if (!skip_json_value(sv, pos)) return false;
        }

        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == ',') ++pos;
    }

    if (token_to_id_.empty() || max_id < 0) {
        if (err_out) *err_out = "tokenizer.json has empty vocab: " + path;
        return false;
    }

    // Register added tokens into token_to_id_ and id_to_token_.
    for (const auto& at : added_tokens_) {
        token_to_id_[at.content] = at.id;
        if (at.id > max_id) max_id = at.id;
    }

    id_to_token_.assign(static_cast<size_t>(max_id) + 1, std::string{});
    for (const auto& kv : token_to_id_) {
        id_to_token_[static_cast<size_t>(kv.second)] = kv.first;
    }

    uint32_t rank = 0;
    for (const auto& [left, right] : raw_merges) {
        const auto it_a = token_to_id_.find(left);
        const auto it_b = token_to_id_.find(right);
        if (it_a != token_to_id_.end() && it_b != token_to_id_.end()) {
            const auto it_m = token_to_id_.find(left + right);
            if (it_m != token_to_id_.end()) {
                const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                                     static_cast<uint64_t>(static_cast<uint32_t>(it_b->second));
                merge_table_.emplace(key, MergeEntry{rank, it_m->second});
            }
        }
        ++rank;
    }

    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  return a.content.size() > b.content.size();
              });
    return !merge_table_.empty();
}

bool Qwen3Tokenizer::load(const std::string& tokenizer_dir, std::string* err_out) {
    loaded_ = false;
    const std::string vocab_path = join_path(tokenizer_dir, "vocab.json");
    const std::string merges_path = join_path(tokenizer_dir, "merges.txt");
    const std::string tok_json_path = join_path(tokenizer_dir, "tokenizer.json");

    std::error_code ec;
    if (std::filesystem::exists(vocab_path, ec) && std::filesystem::exists(merges_path, ec)) {
        if (!parse_vocab_json(vocab_path, err_out)) return false;
        if (!parse_merges_txt(merges_path, err_out)) return false;
        if (!parse_added_tokens(tokenizer_dir, err_out)) return false;
    } else if (std::filesystem::exists(tok_json_path, ec)) {
        if (!parse_tokenizer_json(tok_json_path, err_out)) return false;
    } else {
        if (err_out) *err_out = "Neither vocab.json+merges.txt nor tokenizer.json found in: " + tokenizer_dir;
        return false;
    }
    init_byte_tables();

    for (int b = 0; b < 256; ++b) {
        if (byte_to_token_id_[b] < 0) {
            if (err_out) *err_out = "Missing byte-level base token for byte " + std::to_string(b);
            return false;
        }
    }

    loaded_ = true;
    return true;
}

void Qwen3Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    std::vector<int32_t> ids;
    ids.reserve(piece.size());
    for (unsigned char b : piece) {
        ids.push_back(byte_to_token_id_[b]);
    }

    while (ids.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t best_a = -1;
        int32_t best_b = -1;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) << 32) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(ids[i + 1]));
            const auto it = merge_table_.find(key);
            if (it != merge_table_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_a = ids[i];
                best_b = ids[i + 1];
                best_merged = it->second.merged_id;
            }
        }

        if (best_merged < 0) break;

        size_t w = 0;
        for (size_t r = 0; r < ids.size(); ) {
            if (r + 1 < ids.size() && ids[r] == best_a && ids[r + 1] == best_b) {
                ids[w++] = best_merged;
                r += 2;
            } else {
                ids[w++] = ids[r++];
            }
        }
        ids.resize(w);
    }

    out.insert(out.end(), ids.begin(), ids.end());
}

void Qwen3Tokenizer::encode_ordinary_segment(std::string_view segment, std::vector<int32_t>& out) const {
    if (segment.empty()) return;

    // Decode UTF-8 into codepoint + byte offset array for exact Qwen2 regex scanning.
    std::vector<DecodedChar> chars;
    chars.reserve(segment.size());
    size_t byte_pos = 0;
    while (byte_pos < segment.size()) {
        const size_t start = byte_pos;
        uint32_t cp = 0;
        decode_utf8_next(segment, byte_pos, cp);
        chars.push_back(DecodedChar{cp, start});
    }
    const size_t n = chars.size();

    auto byte_end_of = [&](size_t idx_end) -> size_t {
        return (idx_end < n) ? chars[idx_end].byte_offset : segment.size();
    };

    size_t i = 0;
    while (i < n) {
        size_t next_i = i + 1;
        const uint32_t c0 = chars[i].cp;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        bool matched = false;
        if (c0 == '\'' && i + 1 < n) {
            const uint32_t c1 = ascii_tolower(chars[i + 1].cp);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                next_i = i + 2;
                matched = true;
            } else if (i + 2 < n) {
                const uint32_t c2 = ascii_tolower(chars[i + 2].cp);
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    next_i = i + 3;
                    matched = true;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (!matched) {
            if (is_unicode_letter(c0)) {
                size_t j = i + 1;
                while (j < n && is_unicode_letter(chars[j].cp)) ++j;
                next_i = j;
                matched = true;
            } else if (!is_cr_lf(c0) && !is_unicode_number(c0) &&
                       i + 1 < n && is_unicode_letter(chars[i + 1].cp)) {
                size_t j = i + 2;
                while (j < n && is_unicode_letter(chars[j].cp)) ++j;
                next_i = j;
                matched = true;
            }
        }

        // 3. \p{N} (single digit in Qwen2/Qwen3)
        if (!matched && is_unicode_number(c0)) {
            next_i = i + 1;
            matched = true;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (!matched) {
            auto is_punct_or_sym = [](uint32_t cp) {
                return !is_unicode_space(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
            };
            if (c0 == ' ' && i + 1 < n && is_punct_or_sym(chars[i + 1].cp)) {
                size_t j = i + 2;
                while (j < n && is_punct_or_sym(chars[j].cp)) ++j;
                while (j < n && is_cr_lf(chars[j].cp)) ++j;
                next_i = j;
                matched = true;
            } else if (is_punct_or_sym(c0)) {
                size_t j = i + 1;
                while (j < n && is_punct_or_sym(chars[j].cp)) ++j;
                while (j < n && is_cr_lf(chars[j].cp)) ++j;
                next_i = j;
                matched = true;
            }
        }

        // 5. \s*[\r\n]+
        if (!matched && is_unicode_space(c0)) {
            size_t j = i;
            size_t last_crlf_end = 0;
            while (j < n && is_unicode_space(chars[j].cp)) {
                if (is_cr_lf(chars[j].cp)) last_crlf_end = j + 1;
                ++j;
            }
            if (last_crlf_end > i) {
                next_i = last_crlf_end;
                matched = true;
            } else {
                // 6. \s+(?!\S)
                if (j == n) {
                    next_i = n;
                    matched = true;
                } else if (j - i > 1) {
                    next_i = j - 1;
                    matched = true;
                } else {
                    // 7. \s+
                    next_i = j;
                    matched = true;
                }
            }
        }

        const size_t b_start = chars[i].byte_offset;
        const size_t b_end = byte_end_of(next_i);
        bpe_encode_piece(segment.substr(b_start, b_end - b_start), out);
        i = next_i;
    }
}

std::vector<int32_t> Qwen3Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        // All Qwen3 added tokens start with '<'; fast-path skip non-'<' characters.
        bool found_added = false;
        if (text[pos] == '<') {
            for (const auto& at : added_tokens_) {
                if (pos + at.content.size() <= text.size() &&
                    text.substr(pos, at.content.size()) == at.content) {
                    if (pos > seg_start) {
                        encode_ordinary_segment(text.substr(seg_start, pos - seg_start), out);
                    }
                    out.push_back(at.id);
                    pos += at.content.size();
                    seg_start = pos;
                    found_added = true;
                    break;
                }
            }
        }
        if (!found_added) ++pos;
    }

    if (pos > seg_start) {
        encode_ordinary_segment(text.substr(seg_start, pos - seg_start), out);
    }
    return out;
}

std::vector<int32_t> Qwen3Tokenizer::encode_krea2_prompt(
    std::string_view user_prompt,
    int max_output_tokens) const {
    const size_t max_total = static_cast<size_t>(std::max(1, max_output_tokens) + kPrefixDropTokens);

    std::string full;
    full.reserve(std::char_traits<char>::length(kKrea2PromptPrefix) +
                 user_prompt.size() +
                 std::char_traits<char>::length(kKrea2PromptSuffix));
    full.append(kKrea2PromptPrefix);
    full.append(user_prompt);
    full.append(kKrea2PromptSuffix);

    std::vector<int32_t> tokens = encode(full);
    if (tokens.size() <= max_total) {
        return tokens;
    }

    // Truncate user prompt while preserving exact prefix and suffix.
    std::vector<int32_t> prefix_ids = encode(kKrea2PromptPrefix);
    std::vector<int32_t> user_ids = encode(user_prompt);
    std::vector<int32_t> suffix_ids = encode(kKrea2PromptSuffix);

    const size_t budget_user = (max_total > prefix_ids.size() + suffix_ids.size())
                                   ? (max_total - prefix_ids.size() - suffix_ids.size())
                                   : 0;
    if (user_ids.size() > budget_user) {
        user_ids.resize(budget_user);
    }

    std::vector<int32_t> result;
    result.reserve(prefix_ids.size() + user_ids.size() + suffix_ids.size());
    result.insert(result.end(), prefix_ids.begin(), prefix_ids.end());
    result.insert(result.end(), user_ids.begin(), user_ids.end());
    result.insert(result.end(), suffix_ids.begin(), suffix_ids.end());
    return result;
}

std::vector<int32_t> Qwen3Tokenizer::encode_qwen21_t2i_prompt(
    std::string_view user_prompt,
    int* drop_prefix_out,
    int max_output_tokens) const {
    // Qwen-Image-2.1 pipeline replaces empty prompt with a single space.
    std::string_view effective = user_prompt.empty() ? std::string_view(" ") : user_prompt;
    const std::vector<int32_t> sys_ids = encode(kQwen21SystemBlock);
    const int drop_prefix = static_cast<int>(sys_ids.size());
    if (drop_prefix_out) *drop_prefix_out = drop_prefix;

    const size_t max_total = static_cast<size_t>(std::max(1, max_output_tokens) + drop_prefix);

    std::string full;
    full.reserve(std::char_traits<char>::length(kQwen21PromptPrefix) +
                 effective.size() +
                 std::char_traits<char>::length(kQwen21PromptSuffix));
    full.append(kQwen21PromptPrefix);
    full.append(effective);
    full.append(kQwen21PromptSuffix);

    std::vector<int32_t> tokens = encode(full);
    if (tokens.size() <= max_total) {
        return tokens;
    }

    std::vector<int32_t> prefix_ids = encode(kQwen21PromptPrefix);
    std::vector<int32_t> user_ids = encode(effective);
    std::vector<int32_t> suffix_ids = encode(kQwen21PromptSuffix);

    const size_t budget_user = (max_total > prefix_ids.size() + suffix_ids.size())
                                   ? (max_total - prefix_ids.size() - suffix_ids.size())
                                   : 0;
    if (user_ids.size() > budget_user) {
        user_ids.resize(budget_user);
    }

    std::vector<int32_t> result;
    result.reserve(prefix_ids.size() + user_ids.size() + suffix_ids.size());
    result.insert(result.end(), prefix_ids.begin(), prefix_ids.end());
    result.insert(result.end(), user_ids.begin(), user_ids.end());
    result.insert(result.end(), suffix_ids.begin(), suffix_ids.end());
    return result;
}

std::vector<int32_t> Qwen3Tokenizer::encode_qwen21_i2i_prompt(
    std::string_view user_prompt,
    const std::vector<int>& image_token_counts,
    int* drop_prefix_out,
    std::vector<uint8_t>* post_drop_img_mask_out) const {
    std::string_view effective = user_prompt.empty() ? std::string_view(" ") : user_prompt;
    const std::vector<int32_t> sys_ids = encode(kQwen21SystemBlock);
    const int drop_prefix = static_cast<int>(sys_ids.size());
    if (drop_prefix_out) *drop_prefix_out = drop_prefix;

    // Build exact QwenImage21Pipeline TI2I template:
    //   <|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n
    //   <|im_start|>user\n<image1><|vision_start|><|image_pad|>...<|vision_end|> ... {prompt}<|im_end|>\n
    //   <|im_start|>assistant\n
    std::vector<int32_t> tokens = encode(kQwen21PromptPrefix);
    for (size_t i = 0; i < image_token_counts.size(); ++i) {
        std::string tag = (i == 0 ? "<image1>" : (" <image" + std::to_string(i + 1) + ">"));
        auto tag_ids = encode(tag);
        tokens.insert(tokens.end(), tag_ids.begin(), tag_ids.end());
        tokens.push_back(kVisionStartId);
        for (int p = 0; p < image_token_counts[i]; ++p) {
            tokens.push_back(kImagePadId);
        }
        tokens.push_back(kVisionEndId);
    }
    auto user_ids = encode(effective);
    auto suffix_ids = encode(kQwen21PromptSuffix);
    tokens.insert(tokens.end(), user_ids.begin(), user_ids.end());
    tokens.insert(tokens.end(), suffix_ids.begin(), suffix_ids.end());

    if (post_drop_img_mask_out) {
        const size_t n_out = (tokens.size() > static_cast<size_t>(drop_prefix))
                                 ? (tokens.size() - static_cast<size_t>(drop_prefix))
                                 : 0;
        post_drop_img_mask_out->resize(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            (*post_drop_img_mask_out)[i] = (tokens[static_cast<size_t>(drop_prefix) + i] == kImagePadId) ? 1 : 0;
        }
    }
    return tokens;
}

std::string Qwen3Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : token_ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
        const auto sp_it = is_special_id_.find(id);
        if (sp_it != is_special_id_.end()) {
            if (skip_special_tokens && sp_it->second) continue;
            out.append(id_to_token_[static_cast<size_t>(id)]);
            continue;
        }
        const std::string& tok = id_to_token_[static_cast<size_t>(id)];
        size_t pos = 0;
        while (pos < tok.size()) {
            uint32_t cp = 0;
            decode_utf8_next(tok, pos, cp);
            const auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                append_utf8(cp, out);
            }
        }
    }
    return out;
}

std::string Qwen3Tokenizer::id_to_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    return id_to_token_[static_cast<size_t>(id)];
}

} // namespace fk
