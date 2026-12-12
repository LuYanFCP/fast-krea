#include "fk/json_mini.h"

#include <cstdio>
#include <cstdlib>

namespace fk {
namespace {

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

void skip_ws(std::string_view t, size_t& i) {
    while (i < t.size() && is_ws(t[i])) ++i;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool hex4(std::string_view t, size_t pos, uint32_t& out) {
    if (pos + 4 > t.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
        const char c = t[pos + k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

// Parses a JSON string literal starting at t[i] == '"'; advances i past the closing quote.
bool parse_string(std::string_view t, size_t& i, std::string& out, std::string* err) {
    if (i >= t.size() || t[i] != '"') {
        if (err) *err = "expected '\"'";
        return false;
    }
    ++i;
    out.clear();
    while (i < t.size()) {
        const char c = t[i++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= t.size()) break;
        const char e = t[i++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!hex4(t, i, cp)) {
                    if (err) *err = "invalid \\u escape";
                    return false;
                }
                i += 4;
                // Combine UTF-16 surrogate pairs into a single code point.
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= t.size() && t[i] == '\\' && t[i + 1] == 'u') {
                    uint32_t lo = 0;
                    if (hex4(t, i + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        i += 6;
                    }
                }
                append_utf8(out, cp);
                break;
            }
            default:
                if (err) *err = "invalid escape sequence";
                return false;
        }
    }
    if (err) *err = "unterminated string";
    return false;
}

// Skips any JSON value (string, scalar, object or array); advances i past it.
bool skip_value(std::string_view t, size_t& i, std::string* err) {
    skip_ws(t, i);
    if (i >= t.size()) {
        if (err) *err = "unexpected end of input";
        return false;
    }
    const char c = t[i];
    if (c == '"') {
        std::string tmp;
        return parse_string(t, i, tmp, err);
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        while (i < t.size()) {
            const char d = t[i];
            if (d == '"') {
                std::string tmp;
                if (!parse_string(t, i, tmp, err)) return false;
                continue;
            }
            if (d == '{' || d == '[') ++depth;
            if (d == '}' || d == ']') {
                --depth;
                ++i;
                if (depth == 0) return true;
                continue;
            }
            ++i;
        }
        if (err) *err = "unterminated object/array";
        return false;
    }
    const size_t start = i;
    while (i < t.size() && !is_ws(t[i]) && t[i] != ',' && t[i] != '}') ++i;
    if (start == i) {
        if (err) *err = "empty value";
        return false;
    }
    return true;
}

const std::string* find_token(const std::map<std::string, std::string>& values,
                              const std::map<std::string, bool>& is_string,
                              const std::string& key, bool want_string) {
    auto it = values.find(key);
    if (it == values.end()) return nullptr;
    auto st = is_string.find(key);
    const bool str = (st != is_string.end() && st->second);
    if (str != want_string) return nullptr;
    return &it->second;
}

} // namespace

bool JsonObject::parse(std::string_view text, std::string* err_out) {
    values_.clear();
    is_string_.clear();
    size_t i = 0;
    skip_ws(text, i);
    if (i >= text.size() || text[i] != '{') {
        if (err_out) *err_out = "expected '{'";
        return false;
    }
    ++i;
    skip_ws(text, i);
    if (i < text.size() && text[i] == '}') return true;

    while (true) {
        skip_ws(text, i);
        std::string key;
        if (!parse_string(text, i, key, err_out)) return false;
        skip_ws(text, i);
        if (i >= text.size() || text[i] != ':') {
            if (err_out) *err_out = "expected ':'";
            return false;
        }
        ++i;
        skip_ws(text, i);
        if (i < text.size() && text[i] == '"') {
            std::string val;
            if (!parse_string(text, i, val, err_out)) return false;
            values_[key] = std::move(val);
            is_string_[key] = true;
        } else {
            const size_t start = i;
            if (!skip_value(text, i, err_out)) return false;
            values_[key] = std::string(text.substr(start, i - start));
            is_string_[key] = false;
        }
        skip_ws(text, i);
        if (i < text.size() && text[i] == ',') {
            ++i;
            continue;
        }
        if (i < text.size() && text[i] == '}') return true;
        if (err_out) *err_out = "expected ',' or '}'";
        return false;
    }
}

bool JsonObject::get_string(const std::string& key, std::string& out) const {
    const std::string* v = find_token(values_, is_string_, key, /*want_string=*/true);
    if (!v) return false;
    out = *v;
    return true;
}

bool JsonObject::get_int(const std::string& key, long long& out) const {
    const std::string* v = find_token(values_, is_string_, key, /*want_string=*/false);
    if (!v) return false;
    char* end = nullptr;
    const long long parsed = std::strtoll(v->c_str(), &end, 10);
    if (end == v->c_str() || (end && *end != '\0')) {
        // Accept integral floats such as 8.0
        char* fend = nullptr;
        const double d = std::strtod(v->c_str(), &fend);
        if (fend == v->c_str() || (fend && *fend != '\0')) return false;
        out = static_cast<long long>(d);
        return true;
    }
    out = parsed;
    return true;
}

bool JsonObject::get_uint(const std::string& key, unsigned long long& out) const {
    const std::string* v = find_token(values_, is_string_, key, /*want_string=*/false);
    if (!v) return false;
    if (!v->empty() && v->front() == '-') return false;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v->c_str(), &end, 10);
    if (end == v->c_str() || (end && *end != '\0')) return false;
    out = parsed;
    return true;
}

bool JsonObject::get_double(const std::string& key, double& out) const {
    const std::string* v = find_token(values_, is_string_, key, /*want_string=*/false);
    if (!v) return false;
    char* end = nullptr;
    const double parsed = std::strtod(v->c_str(), &end);
    if (end == v->c_str() || (end && *end != '\0')) return false;
    out = parsed;
    return true;
}

bool JsonObject::get_bool(const std::string& key, bool& out) const {
    const std::string* v = find_token(values_, is_string_, key, /*want_string=*/false);
    if (!v) return false;
    if (*v == "true" || *v == "1") { out = true; return true; }
    if (*v == "false" || *v == "0") { out = false; return true; }
    return false;
}

bool JsonObject::is_string(const std::string& key) const {
    auto it = is_string_.find(key);
    return it != is_string_.end() && it->second;
}

std::string JsonObject::raw(const std::string& key) const {
    auto it = values_.find(key);
    if (it == values_.end()) return "null";
    if (is_string(key)) return "\"" + json_escape(it->second) + "\"";
    return it->second;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

} // namespace fk
