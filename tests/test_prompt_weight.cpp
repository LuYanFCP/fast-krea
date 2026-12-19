#include "fk/prompt_weight.h"
#include "fk/qwen3_tokenizer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void check_near(double a, double b, double tol, const char* msg) {
    if (std::fabs(a - b) > tol) {
        std::fprintf(stderr, "FAIL: %s (got %.6f, expected %.6f, tol %.6f)\n", msg, a, b, tol);
        ++g_failures;
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void test_parser() {
    // Plain text
    {
        auto p = fk::parse_prompt_weights("a cute cat sitting on grass");
        check_true(!p.has_weights, "plain prompt has_weights == false");
        check_true(p.segments.size() == 1, "plain prompt 1 segment");
        check_true(p.plain_text == "a cute cat sitting on grass", "plain prompt text preserved");
    }

    // Explicit weight
    {
        auto p = fk::parse_prompt_weights("a (red vase:1.4) on table");
        check_true(p.has_weights, "explicit weight has_weights == true");
        check_true(p.segments.size() == 3, "explicit weight 3 segments");
        check_true(p.plain_text == "a red vase on table", "explicit weight plain text");
        check_near(p.segments[0].weight, 1.0, 1e-5, "prefix weight 1.0");
        check_near(p.segments[1].weight, 1.4, 1e-5, "weighted span 1.4");
        check_near(p.segments[2].weight, 1.0, 1e-5, "suffix weight 1.0");
    }

    // Default () and []
    {
        auto p = fk::parse_prompt_weights("(bright) [dark]");
        check_true(p.has_weights, "default paren/bracket has_weights");
        check_true(p.plain_text == "bright dark", "default paren/bracket plain text");
        check_near(p.segments[0].weight, 1.1, 1e-5, "() weight 1.1");
        check_near(p.segments[2].weight, 1.0 / 1.1, 1e-5, "[] weight 1/1.1");
    }

    // Nested multiplicative weights
    {
        auto p = fk::parse_prompt_weights("((gold:1.2) ring)");
        check_true(p.has_weights, "nested has_weights");
        check_true(p.plain_text == "gold ring", "nested plain text");
        check_near(p.segments[0].weight, 1.2 * 1.1, 1e-5, "nested inner weight 1.32");
        check_near(p.segments[1].weight, 1.1, 1e-5, "nested outer weight 1.1");
    }

    // Escaped delimiters
    {
        auto p = fk::parse_prompt_weights("a \\(literal\\) \\[box\\] \\\\ path");
        check_true(!p.has_weights, "escaped delimiters not treated as weights");
        check_true(p.plain_text == "a (literal) [box] \\ path", "escaped delimiters unescaped");
    }

    // Non-numeric colon inside parens (e.g. aspect ratio)
    {
        auto p = fk::parse_prompt_weights("(aspect 16:9)");
        check_true(p.has_weights, "aspect ratio inside () uses default 1.1");
        check_true(p.plain_text == "aspect 16:9", "aspect ratio preserved literally");
        check_near(p.segments[0].weight, 1.1, 1e-5, "aspect ratio weight 1.1");
    }

    // Unclosed delimiter graceful handling
    {
        auto p = fk::parse_prompt_weights("unclosed (paren text");
        check_true(!p.has_weights, "unclosed paren ignored safely");
        check_true(p.plain_text == "unclosed (paren text", "unclosed paren preserved");
    }
}

void test_bf16_weight_scaling() {
    constexpr int kTokens = 4;
    constexpr int kStride = 16;
    std::vector<uint16_t> buf(kTokens * kStride);
    for (int t = 0; t < kTokens; ++t) {
        for (int d = 0; d < kStride; ++d) {
            buf[t * kStride + d] = f32_to_bf16(0.5f + 0.05f * static_cast<float>(d));
        }
    }

    const double rms_before = fk::compute_rms_bf16(buf.data(), buf.size());
    std::vector<float> weights = {1.0f, 1.5f, 0.5f, 1.0f};
    const float rscale = fk::apply_token_weights_bf16(buf.data(), kTokens, kStride, weights, true);
    const double rms_after = fk::compute_rms_bf16(buf.data(), buf.size());

    check_true(rscale > 0.0f && std::isfinite(rscale), "rms scale finite and positive");
    check_near(rms_after, rms_before, rms_before * 0.02, "global RMS preserved after weighting");

    // Token 1 (1.5x) should be ~3x larger than token 2 (0.5x)
    const float v1 = bf16_to_f32(buf[1 * kStride + 4]);
    const float v2 = bf16_to_f32(buf[2 * kStride + 4]);
    check_near(v1 / v2, 3.0, 0.1, "relative token weight ratio 1.5 / 0.5 == 3.0");
}

void test_long_text_tokenizer() {
    check_true(fk::Qwen3Tokenizer::kDefaultMaxOutputTokens >= 1024,
               "kDefaultMaxOutputTokens >= 1024");
    fk::Qwen3Tokenizer tok;
    std::string err;
    if (!tok.load("models/text_encoders/qwen3vl_tokenizer", &err)) {
        std::printf("SKIP: tokenizer not found (%s)\n", err.c_str());
        return;
    }
    std::string long_prompt;
    long_prompt.reserve(10000);
    for (int i = 0; i < 600; ++i) {
        long_prompt += "colorful mountain landscape ";
    }
    const auto ids = tok.encode_krea2_prompt(long_prompt);
    const int out_tokens = static_cast<int>(ids.size()) - fk::Qwen3Tokenizer::kPrefixDropTokens;
    std::printf("Long prompt tokenized: total=%zu, out_tokens=%d\n", ids.size(), out_tokens);
    check_true(out_tokens > 512, "long prompt exceeds legacy 512 token cap");
    check_true(out_tokens == fk::Qwen3Tokenizer::kDefaultMaxOutputTokens,
               "long prompt caps cleanly at kDefaultMaxOutputTokens (1024)");
}

} // namespace

int main() {
    test_parser();
    test_bf16_weight_scaling();
    test_long_text_tokenizer();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_prompt_weight: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_prompt_weight: ALL PASSED\n");
    return 0;
}
