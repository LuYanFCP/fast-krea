#pragma once

// Minimal dependency-free JSON helpers for the `--serve` request/response protocol.
// Only what fast-krea needs: parse a *flat* JSON object (string / number / bool / null
// values, nested objects and arrays are skipped) and escape strings for output.

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace fk {

class JsonObject {
public:
    // Parses a flat JSON object. Returns false (with a message) on malformed input.
    bool parse(std::string_view text, std::string* err_out = nullptr);

    bool has(const std::string& key) const { return values_.count(key) != 0; }

    bool get_string(const std::string& key, std::string& out) const;
    bool get_int(const std::string& key, long long& out) const;
    bool get_uint(const std::string& key, unsigned long long& out) const;
    bool get_double(const std::string& key, double& out) const;
    bool get_bool(const std::string& key, bool& out) const;

    // Raw JSON token of a value (strings are returned quoted and escaped), or "null".
    std::string raw(const std::string& key) const;

    // True when the value was a JSON string (as opposed to number/bool/null).
    bool is_string(const std::string& key) const;

private:
    std::map<std::string, std::string> values_; // unescaped string contents or raw scalar tokens
    std::map<std::string, bool> is_string_;
};

// Escapes a UTF-8 string for embedding in a JSON string literal (without quotes).
std::string json_escape(std::string_view s);

} // namespace fk
