#pragma once

#include "fk/krea2_dit.h"
#include "fk/memory.h"
#include "fk/safetensors.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

// Verified Qwen-Image-2.1-Turbo Transformer Configuration
// (confirmed against Qwen/Qwen-Image-2.1-Turbo transformer/config.json & safetensors shards).
struct QwenImage21Config {
    // Main DiT backbone (32 single-stream blocks: transformer_blocks.0 .. 31)
    int num_layers = 32;
    int hidden_size = 4096;
    int num_attention_heads = 32;
    int num_kv_heads = 32;         // Full MHA (32 * 128 = 4096)
    int head_dim = 128;
    int mlp_ratio = 3;             // SwiGLU intermediate_size = 12288

    // Text encoder input (Qwen3-VL-8B last decoder layer, pre-final-RMSNorm)
    int context_in_dim = 4096;

    // Timestep embedder & single shared modulation across all 32 blocks
    // modulation.1.weight: [4 * hidden_size, hidden_size] = [16384, 4096]
    // Chunks: (mod1.scale, mod1.gate, mod2.scale, mod2.gate), NO shift, tanh on gates.
    int time_freq_dim = 256;
    int mod_chunks = 4;

    // Latent space (AutoencoderKLQwenImage21: z_dim=64, spatial_scale=16, unpatched patch_size=1)
    int vae_latent_channels = 64;
    int vae_spatial_scale = 16;
    int patch_size = 1;
    int in_channels = 64;
    int out_channels = 64;

    // 3-Axis RoPE (frame, height, width), theta = 10000
    std::array<int, 3> axes_dims_rope = {16, 56, 56};
    float rope_theta = 10000.0f;

    float eps = 1e-6f;
    bool causal_condition = true; // Text/cond-image tokens modulated from t=0 (enables prefix KV cache)

    // Official 8-step Turbo schedule from model_index.json ("sample_sigmas")
    static constexpr int kTurboSteps = 8;
    static constexpr std::array<float, kTurboSteps> kDefaultSampleSigmas = {
        1.0f,
        0.978453f,
        0.95418f,
        0.926626f,
        0.89508f,
        0.845148f,
        0.704534f,
        0.414568f,
    };

    int ffn_hidden_size() const noexcept { return hidden_size * mlp_ratio; } // 12288
};

struct QwenImage21BlockDesc {
    std::string prefix;
    int layer_idx = 0;

    LinearWeightDesc attn_to_q;   // [4096, 4096]
    LinearWeightDesc attn_to_k;   // [4096, 4096]
    LinearWeightDesc attn_to_v;   // [4096, 4096]
    LinearWeightDesc attn_to_out; // [4096, 4096]

    LinearWeightDesc mlp_gate;    // [12288, 4096] (img_mlp.gate_layer)
    LinearWeightDesc mlp_proj;    // [12288, 4096] (img_mlp.proj)
    LinearWeightDesc mlp_out;     // [4096, 12288] (img_mlp.out)

    std::string norm_q;           // [128] standard multiplicative RMSNorm
    std::string norm_k;           // [128] standard multiplicative RMSNorm

    size_t norm_bytes = 0;
    size_t estimated_bytes() const noexcept;
};

struct QwenImage21ResidentDesc {
    LinearWeightDesc img_in;         // [4096, 64]
    std::string txt_in_norm;         // [4096] ZeroCenterRMSNorm (weight + 1)
    LinearWeightDesc txt_in_layer;   // [4096, 4096]
    LinearWeightDesc txt_out_layer;  // [4096, 4096]

    LinearWeightDesc time_linear_1;  // [4096, 256]
    LinearWeightDesc time_linear_2;  // [4096, 4096]
    LinearWeightDesc modulation_1;   // [16384, 4096] (shared across all 32 blocks)

    LinearWeightDesc norm_out_linear; // [4096, 4096] (scale-only AdaLN)
    LinearWeightDesc proj_out;        // [64, 4096]

    size_t extra_bytes = 0;
    size_t total_bytes() const noexcept;
};

// Exact Qwen-Image-2.1-Turbo Flow Matching Euler Scheduler.
// Uses checkpoint sample_sigmas (no dynamic shifting, shift=1.0) with terminal sigma=0.0.
class QwenImage21Scheduler {
public:
    std::vector<float> build_sigmas(const std::vector<float>& custom_sigmas = {}) const;

    // Single Euler step: sample[i] += (sigma_next - sigma_curr) * model_output[i]
    static void euler_step_host(
        float* sample,
        const float* model_output,
        size_t numel,
        float sigma_curr,
        float sigma_next) noexcept;
};

// 3-axis RoPE position IDs (frame, height, width) for a single T2I joint sequence:
//   - Text tokens [0, text_len): frame = height = width = pos
//   - Target image tokens [text_len, text_len + h_lat * w_lat):
//       frame = text_len
//       height in [-(h_lat - h_lat / 2), h_lat / 2)
//       width  in [-(w_lat - w_lat / 2), w_lat / 2)
struct QwenImage21RopeIds {
    std::vector<int32_t> frame;
    std::vector<int32_t> height;
    std::vector<int32_t> width;
};

QwenImage21RopeIds build_qwen21_t2i_rope_ids(int text_len, int h_lat, int w_lat);

// Qwen-Image-2.1 DiT schema binder & VRAM residency planner.
class QwenImage21DitModel {
public:
    QwenImage21DitModel() = default;

    // Bind & strictly validate all 297 tensors from a sharded or single-file checkpoint.
    bool bind(const ShardedSafetensors& st, std::string* err_out = nullptr);

    bool is_bound() const noexcept { return bound_; }
    const QwenImage21Config& config() const noexcept { return cfg_; }
    const QwenImage21ResidentDesc& resident() const noexcept { return resident_; }
    const std::vector<QwenImage21BlockDesc>& blocks() const noexcept { return blocks_; }

    size_t bound_tensor_count() const noexcept { return bound_tensor_count_; }
    size_t single_block_bytes() const noexcept;
    size_t resident_bytes() const noexcept { return resident_.total_bytes(); }
    size_t total_model_bytes() const noexcept;

    // Estimate activation + prefix KV-cache VRAM needed for (h_lat, w_lat, text_len).
    size_t estimate_activation_bytes(int h_lat, int w_lat, int text_len) const noexcept;

    // Compute WDDM-safe VRAM residency plan (resident blocks vs streamed blocks).
    ResidencyPlan plan_residency(
        const WddmVramBudget& budget,
        int h_lat,
        int w_lat,
        int text_len,
        size_t cublas_workspace_bytes = 32ULL * 1024ULL * 1024ULL) const noexcept;

    std::string summary() const;

private:
    QwenImage21Config cfg_;
    QwenImage21ResidentDesc resident_;
    std::vector<QwenImage21BlockDesc> blocks_;
    size_t bound_tensor_count_ = 0;
    bool bound_ = false;
};

} // namespace fk
