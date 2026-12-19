#include "fk/prompt_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace fk {

namespace {

constexpr float kParenWeight = 1.1f;
constexpr float kBracketWeight = 1.0f / 1.1f;
constexpr float kWeightEps = 1e-5f;

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Parse a finite float strictly from the entire view `s` (rejecting empty or trailing junk).
bool parse_strict_float(std::string_view s, float& out) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    float val = std::strtof(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size()) return false;
    if (!std::isfinite(val)) return false;
    out = val;
    return true;
}

void append_segment(std::vector<PromptSegment>& segs, std::string_view text, float weight) {
    if (text.empty()) return;
    if (!segs.empty() && std::fabs(segs.back().weight - weight) <= kWeightEps) {
        segs.back().text.append(text.data(), text.size());
    } else {
        PromptSegment seg;
        seg.text.assign(text.data(), text.size());
        seg.weight = weight;
        segs.push_back(std::move(seg));
    }
}

void parse_recursive(std::string_view text, float base_weight, std::vector<PromptSegment>& out) {
    std::string literal;
    literal.reserve(text.size());

    auto flush_literal = [&]() {
        if (!literal.empty()) {
            append_segment(out, literal, base_weight);
            literal.clear();
        }
    };

    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const char ch = text[i];
        if (ch == '\\' && i + 1 < n) {
            const char nxt = text[i + 1];
            if (nxt == '(' || nxt == ')' || nxt == '[' || nxt == ']' || nxt == '\\') {
                literal.push_back(nxt);
                i += 2;
                continue;
            }
        }
        if (ch == '(' || ch == '[') {
            const char open = ch;
            const char close = (open == '(') ? ')' : ']';
            int depth = 1;
            size_t j = i + 1;
            while (j < n && depth > 0) {
                if (text[j] == '\\' && j + 1 < n) {
                    j += 2;
                    continue;
                }
                if (text[j] == open) ++depth;
                else if (text[j] == close) --depth;
                ++j;
            }
            if (depth != 0) {
                // Unmatched opening delimiter: emit literally
                literal.push_back(open);
                ++i;
                continue;
            }

            // Matching close is at j - 1
            std::string_view inner = text.substr(i + 1, (j - 1) - (i + 1));
            float factor = (open == '(') ? kParenWeight : kBracketWeight;
            if (open == '(') {
                // Look for top-level ':' splitting phrase and numeric weight
                int pdepth = 0;
                int bdepth = 0;
                size_t last_colon = std::string_view::npos;
                for (size_t k = 0; k < inner.size(); ++k) {
                    if (inner[k] == '\\' && k + 1 < inner.size()) {
                        ++k;
                        continue;
                    }
                    if (inner[k] == '(') ++pdepth;
                    else if (inner[k] == ')' && pdepth > 0) --pdepth;
                    else if (inner[k] == '[') ++bdepth;
                    else if (inner[k] == ']' && bdepth > 0) --bdepth;
                    else if (inner[k] == ':' && pdepth == 0 && bdepth == 0) {
                        last_colon = k;
                    }
                }
                if (last_colon != std::string_view::npos) {
                    const std::string_view w_str = inner.substr(last_colon + 1);
                    const bool looks_like_ratio =
                        (last_colon > 0 && inner[last_colon - 1] >= '0' && inner[last_colon - 1] <= '9' &&
                         w_str.find('.') == std::string_view::npos);
                    float parsed_w = 1.0f;
                    if (!looks_like_ratio && parse_strict_float(w_str, parsed_w)) {
                        factor = parsed_w;
                        inner = inner.substr(0, last_colon);
                    }
                }
            }

            flush_literal();
            parse_recursive(inner, base_weight * factor, out);
            i = j;
            continue;
        }
        literal.push_back(ch);
        ++i;
    }
    flush_literal();
}

} // namespace

ParsedPrompt parse_prompt_weights(std::string_view prompt) {
    ParsedPrompt result;
    parse_recursive(prompt, 1.0f, result.segments);
    result.plain_text.reserve(prompt.size());
    for (const auto& seg : result.segments) {
        result.plain_text.append(seg.text);
        if (std::fabs(seg.weight - 1.0f) > kWeightEps) {
            result.has_weights = true;
        }
    }
    return result;
}

double compute_rms_bf16(const uint16_t* data, size_t count) {
    if (!data || count == 0) return 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(bf16_to_f32(data[i]));
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
}

float apply_token_weights_bf16(
    uint16_t* hiddens_bf16,
    int num_tokens,
    int hidden_stride,
    const std::vector<float>& token_weights,
    bool preserve_rms) {
    if (!hiddens_bf16 || num_tokens <= 0 || hidden_stride <= 0) return 1.0f;
    const size_t n_tok = static_cast<size_t>(num_tokens);
    const size_t stride = static_cast<size_t>(hidden_stride);
    const size_t total = n_tok * stride;

    bool any_non_unit = false;
    for (size_t t = 0; t < n_tok; ++t) {
        const float w = (t < token_weights.size()) ? token_weights[t] : 1.0f;
        if (std::fabs(w - 1.0f) > kWeightEps) {
            any_non_unit = true;
            break;
        }
    }
    if (!any_non_unit) return 1.0f;

    double sum_sq_before = 0.0;
    double sum_sq_after = 0.0;
    for (size_t t = 0; t < n_tok; ++t) {
        const float w = (t < token_weights.size()) ? token_weights[t] : 1.0f;
        uint16_t* row = hiddens_bf16 + t * stride;
        if (std::fabs(w - 1.0f) <= kWeightEps) {
            if (preserve_rms) {
                for (size_t d = 0; d < stride; ++d) {
                    const double v = static_cast<double>(bf16_to_f32(row[d]));
                    sum_sq_before += v * v;
                    sum_sq_after += v * v;
                }
            }
        } else {
            for (size_t d = 0; d < stride; ++d) {
                const float v = bf16_to_f32(row[d]);
                const float vw = v * w;
                if (preserve_rms) {
                    sum_sq_before += static_cast<double>(v) * static_cast<double>(v);
                    sum_sq_after += static_cast<double>(vw) * static_cast<double>(vw);
                }
                row[d] = f32_to_bf16(vw);
            }
        }
    }

    if (!preserve_rms || sum_sq_before <= 1e-20 || sum_sq_after <= 1e-20) {
        return 1.0f;
    }

    const double scale = std::sqrt(sum_sq_before / sum_sq_after);
    if (std::fabs(scale - 1.0) <= 1e-5) return 1.0f;

    const float fscale = static_cast<float>(scale);
    for (size_t i = 0; i < total; ++i) {
        hiddens_bf16[i] = f32_to_bf16(bf16_to_f32(hiddens_bf16[i]) * fscale);
    }
    return fscale;
}

} // namespace fk
