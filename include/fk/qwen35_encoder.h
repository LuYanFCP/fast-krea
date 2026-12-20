#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

// Verified Qwen3.5-9B Text Backbone Configuration (from OpenMOSS-Team/MOSS-Image-SFT/text_encoder/config.json).
// Hybrid 3:1 architecture: 24 Gated DeltaNet (linear_attention) + 8 Full GQA Attention layers.
struct Qwen35Config {
    int vocab_size = 248320;
    int hidden_size = 4096;
    int intermediate_size = 12288;
    int num_hidden_layers = 32;
    int full_attention_interval = 4; // Layers 3, 7, 11, 15, 19, 23, 27, 31 are full attention

    // Full attention (GQA with attn_output_gate=true and partial RoPE)
    int num_attention_heads = 16;
    int num_key_value_heads = 4;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f; // rotary_dim = 64
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;

    // Gated DeltaNet linear attention
    int linear_conv_kernel_dim = 4;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;

    bool is_full_attention_layer(int layer_idx) const noexcept {
        return ((layer_idx + 1) % full_attention_interval) == 0;
    }
    int rotary_dim() const noexcept {
        return static_cast<int>(head_dim * partial_rotary_factor); // 64
    }
    int qk_dim() const noexcept {
        return linear_num_key_heads * linear_key_head_dim; // 2048
    }
    int v_dim() const noexcept {
        return linear_num_value_heads * linear_value_head_dim; // 4096
    }
};

struct Qwen35EncodeStats {
    double load_ms = 0.0;
    double encode_ms = 0.0;
    int seq_len = 0;
    size_t peak_vram_bytes = 0;
};

// Standalone C++20/CUDA Qwen3.5-9B Text Encoder for MOSS-Image.
// Runs hybrid Gated DeltaNet (24 layers) + Gated Full GQA (8 layers) in BF16 (or online FP8),
// outputs post-final-RMSNorm last_hidden_state [seq_len, 4096] in FP32.
class Qwen35TextEncoder {
public:
    Qwen35TextEncoder();
    ~Qwen35TextEncoder();

    Qwen35TextEncoder(const Qwen35TextEncoder&) = delete;
    Qwen35TextEncoder& operator=(const Qwen35TextEncoder&) = delete;

    // Load from text_encoder directory containing config.json + model-0000X-of-00004.safetensors.
    // Ignores vision weights completely for T2I.
    bool load(const std::string& text_encoder_dir,
              bool online_fp8 = true,
              std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    const Qwen35Config& config() const noexcept;

    // Encode token IDs -> host FP32 hidden states [seq_len * hidden_size].
    bool encode(
        const std::vector<int32_t>& token_ids,
        std::vector<float>& hidden_states_out,
        Qwen35EncodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
