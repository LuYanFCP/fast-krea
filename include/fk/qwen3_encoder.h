#pragma once

#include "fk/qwen3_vision.h"
#include "fk/safetensors.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

enum class Qwen3OutputMode : uint8_t {
    Tapped12 = 0,         // Krea-2: stack 12 tapped layers -> [L_out, 12, hidden_size] BF16
    LastLayerPreNorm = 1  // Qwen-Image-2.1: last decoder layer (layers.35) pre-norm -> [L_out, hidden_size] BF16
};

// Verified Qwen3-VL Text Backbone Configuration
// Supports both Qwen3-VL-4B FP8 (Krea-2: hidden=2560, inter=9728, Tapped12)
// and Qwen3-VL-8B BF16 (Qwen-Image-2.1: hidden=4096, inter=12288, LastLayerPreNorm).
struct Qwen3TextConfig {
    int vocab_size = 151936;
    int hidden_size = 2560;
    int intermediate_size = 9728;
    int num_layers_total = 36;      // layers.0 .. layers.35 in checkpoint
    int num_layers_run = 35;        // 35 for Tapped12 (layers.0..34), 36 for LastLayerPreNorm (layers.0..35)
    int num_q_heads = 32;
    int num_kv_heads = 8;           // 4:1 GQA
    int head_dim = 128;             // q_dim = 4096, kv_dim = 1024
    float rms_norm_eps = 1e-6f;
    double rope_theta = 5000000.0;
    Qwen3OutputMode output_mode = Qwen3OutputMode::Tapped12;
    bool is_bf16 = false;

    // Krea-2 exact 12 tapped layers:
    // HF hidden_states indices {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}
    // correspond to outputs after 0-based transformer layers:
    static constexpr int kNumTappedLayers = 12;
    static constexpr std::array<int, kNumTappedLayers> kTappedLayerIndices = {
        1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34
    };
    static constexpr int kDefaultPrefixDrop = 34;

    int q_dim() const noexcept { return num_q_heads * head_dim; }   // 4096
    int kv_dim() const noexcept { return num_kv_heads * head_dim; } // 1024
};

struct TextEncodeResult {
    int num_input_tokens = 0;
    int num_output_tokens = 0;
    int num_tapped_layers = Qwen3TextConfig::kNumTappedLayers;
    int hidden_size = 2560;
    float prefill_ms = 0.0f;
};

// Zero-Python C++20/CUDA Qwen3-VL-4B FP8 Text Encoder.
// - Skips all model.visual.*, layers.35.*, and model.norm.* tensors.
// - Keeps model.embed_tokens.weight [151936, 2560] BF16 on CPU via mmap (saves 742 MiB VRAM).
// - Keeps layers.0..34 FP8 E4M3 weights + BF16 norms resident on GPU (~3.29 GiB).
// - Outputs [L_out, 12, 2560] BF16 directly on GPU for Krea2DiT::encode_txtfusion().
class Qwen3TextEncoder {
public:
    Qwen3TextEncoder() = default;
    ~Qwen3TextEncoder();

    Qwen3TextEncoder(const Qwen3TextEncoder&) = delete;
    Qwen3TextEncoder& operator=(const Qwen3TextEncoder&) = delete;

    // Load FP8 or BF16 text backbone weights onto GPU and mmap embed_tokens on CPU.
    // Auto-detects 4B FP8 (model.*) vs 8B BF16 (model.language_model.*).
    bool load(
        const std::string& safetensors_path,
        int max_seq_len = 1058,
        std::string* err_out = nullptr,
        Qwen3OutputMode output_mode = Qwen3OutputMode::Tapped12);

    // Free all GPU weights, workspaces, cuBLAS handle, and close mmap (for staged low-VRAM mode).
    void unload() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    const Qwen3TextConfig& config() const noexcept { return cfg_; }

    size_t weight_vram_bytes() const noexcept { return weight_vram_bytes_; }
    size_t workspace_vram_bytes() const noexcept { return workspace_vram_bytes_; }
    size_t total_vram_bytes() const noexcept { return weight_vram_bytes_ + workspace_vram_bytes_; }
    size_t cpu_embed_bytes() const noexcept { return cpu_embed_bytes_; }
    double last_load_ms() const noexcept { return last_load_ms_; }

    // Required output buffer size in bytes for [L - drop_prefix, 12, 2560] BF16.
    size_t output_bytes(int num_input_tokens, int drop_prefix = Qwen3TextConfig::kDefaultPrefixDrop) const noexcept;

    // Run causal prefill on `token_ids` and write tapped hidden states [L_out, 12, 2560] BF16
    // (row-major [token][layer_slot][dim]) into caller-allocated GPU buffer `d_out_bf16`.
    bool encode_tokens(
        const std::vector<int32_t>& token_ids,
        void* d_out_bf16,
        int drop_prefix = Qwen3TextConfig::kDefaultPrefixDrop,
        cudaStream_t stream = nullptr,
        TextEncodeResult* result_out = nullptr,
        std::string* err_out = nullptr);

    // Multimodal causal prefill for Qwen3-VL-8B (Qwen-Image-2.1 I2I):
    // Replaces <|image_pad|> tokens with vision_outputs[k].pooler_bf16, applies 3D Interleaved MRoPE,
    // and injects DeepStack visual features after decoder layers 0, 1, 2.
    bool encode_tokens_multimodal(
        const std::vector<int32_t>& token_ids,
        const std::vector<Qwen3VisionOutput>& vision_outputs,
        void* d_out_bf16,
        int drop_prefix,
        cudaStream_t stream = nullptr,
        TextEncodeResult* result_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Fp8Linear {
        const uint8_t* d_weight = nullptr; // [out_features, in_features] F8_E4M3
        float weight_scale = 1.0f;         // Scalar F32 scale: w_real = fp8 * weight_scale
        int out_features = 0;
        int in_features = 0;
    };

    struct LayerWeights {
        const void* d_input_layernorm = nullptr;          // [2560] BF16
        const void* d_post_attention_layernorm = nullptr; // [2560] BF16
        const void* d_q_norm = nullptr;                   // [128] BF16
        const void* d_k_norm = nullptr;                   // [128] BF16
        Fp8Linear q_proj;                                 // [4096, 2560]
        Fp8Linear k_proj;                                 // [1024, 2560]
        Fp8Linear v_proj;                                 // [1024, 2560]
        Fp8Linear o_proj;                                 // [2560, 4096]
        Fp8Linear gate_proj;                              // [9728, 2560]
        Fp8Linear up_proj;                                // [9728, 2560]
        Fp8Linear down_proj;                              // [2560, 9728]
    };

    bool allocate_workspace(int seq_len, std::string* err_out);
    bool run_fp8_linear(
        const Fp8Linear& lin,
        const void* d_in_bf16,
        void* d_out_bf16,
        int M,
        float beta,
        cudaStream_t stream,
        std::string* err_out);

    Qwen3TextConfig cfg_;
    bool loaded_ = false;

    // CPU mmap for embed_tokens [151936, 2560] BF16
    SafetensorsFile safetensors_;
    const uint16_t* embed_tokens_host_ = nullptr;
    size_t cpu_embed_bytes_ = 0;

    // Single contiguous GPU buffer for layers 0..34 weights & norms
    uint8_t* d_weights_ = nullptr;
    size_t weight_vram_bytes_ = 0;
    std::vector<LayerWeights> layers_;

    // Reusable GPU workspace (FP8->BF16 dequant scratch + activations + RoPE cos/sin)
    uint8_t* d_workspace_ = nullptr;
    size_t workspace_vram_bytes_ = 0;
    int workspace_max_seq_len_ = 0;
    int rope_cached_seq_len_ = 0;

    // Sub-pointers into d_workspace_
    void* d_dequant_w_ = nullptr; // [9728 * 2560] BF16 (~47.5 MiB)
    void* d_h_ = nullptr;         // [max_L, 2560] BF16
    void* d_xnorm_ = nullptr;     // [max_L, 2560] BF16
    void* d_q_ = nullptr;         // [max_L, 4096] BF16
    void* d_k_ = nullptr;         // [max_L, 1024] BF16
    void* d_v_ = nullptr;         // [max_L, 1024] BF16
    void* d_attn_ctx_ = nullptr;  // [max_L, 4096] BF16
    void* d_gate_ = nullptr;      // [max_L, 9728] BF16
    void* d_up_ = nullptr;        // [max_L, 9728] BF16
    float* d_rope_cos_ = nullptr; // [max_L, 64] FP32
    float* d_rope_sin_ = nullptr; // [max_L, 64] FP32

    // Host staging buffer for gathering L token embeddings
    std::vector<uint16_t> host_embed_stage_;

    // Opaque cuBLAS handle (cublasHandle_t) stored as void* to keep header lightweight
    void* cublas_handle_ = nullptr;

    double last_load_ms_ = 0.0;
};

} // namespace fk
