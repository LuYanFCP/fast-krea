#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace fk {

// A contiguous slice of a prompt paired with its multiplicative attention/embedding weight.
struct PromptSegment {
    std::string text;
    float weight = 1.0f;
};

struct ParsedPrompt {
    std::vector<PromptSegment> segments;
    std::string plain_text;   // Concatenation of segments with weighting syntax stripped
    bool has_weights = false; // True if any segment has |weight - 1.0f| > 1e-5f
};

// Parse ComfyUI / A1111 prompt weighting syntax:
//   (phrase:1.2) -> multiply weight by 1.2
//   (phrase)     -> multiply weight by 1.1
//   [phrase]     -> multiply weight by 1.0 / 1.1
// Supports nested groups and backslash escapes (\(, \), \[, \], \\).
// Non-numeric colons inside parens (e.g. "(16:9)") are preserved literally with default 1.1 weight.
ParsedPrompt parse_prompt_weights(std::string_view prompt);

// Apply per-token weights in-place to a contiguous BF16 hidden tensor [num_tokens, hidden_stride].
// When `preserve_rms` is true, rescales the entire tensor so its global RMS norm stays identical
// to the unweighted tensor (preventing activation drift in TextFusion / DiT).
// Returns the global RMS rescale factor applied (1.0f if skipped).
float apply_token_weights_bf16(
    uint16_t* hiddens_bf16,
    int num_tokens,
    int hidden_stride,
    const std::vector<float>& token_weights,
    bool preserve_rms = true);

// Compute global RMS of a BF16 buffer (for unit tests and diagnostics).
double compute_rms_bf16(const uint16_t* data, size_t count);

} // namespace fk
