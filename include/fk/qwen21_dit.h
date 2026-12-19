#pragma once

#include "fk/krea2_dit.h"
#include "fk/lora.h"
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

struct QwenImage21PrefixSegment {
    int start = 0;
    int end = 0;
    bool is_text = true;
    int img_h = 0;
    int img_w = 0;
};

struct QwenImage21RefLatent {
    int h_lat = 0;
    int w_lat = 0;
    std::vector<float> nchw_f32; // [64, h_lat, w_lat]
};

QwenImage21RopeIds build_qwen21_t2i_rope_ids(int text_len, int h_lat, int w_lat);
QwenImage21RopeIds build_qwen21_i2i_rope_ids(
    const std::vector<QwenImage21PrefixSegment>& prefix_segments,
    int target_h_lat,
    int target_w_lat);

// Qwen-Image-2.1 DiT schema binder & VRAM residency planner.
class QwenImage21DitModel {
public:
    QwenImage21DitModel() = default;

    // Bind & strictly validate all 297 tensors from a sharded or single-file checkpoint.
    bool bind(const ShardedSafetensors& st, std::string* err_out = nullptr);

    bool is_bound() const noexcept { return bound_; }
    bool is_fp8() const noexcept { return is_fp8_; }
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
    bool is_fp8_ = false;
    bool bound_ = false;
};

struct QwenImage21DenoiseStats {
    double load_ms = 0.0;
    double step0_prefill_ms = 0.0;
    double decode_steps_avg_ms = 0.0;
    double total_denoise_ms = 0.0;
    int num_steps = 0;
    int num_resident_blocks = 0;
    int num_streamed_blocks = 0;
    size_t peak_vram_bytes = 0;
};

// Full CUDA execution engine for Qwen-Image-2.1-Turbo T2I denoising.
// Supports:
// - 100% ResidentAll (32/32 BF16 blocks at 1024x1024 on 16GB RTX 5080)
// - Hybrid Resident + PinnedRingStreamer + AsyncWeightStreamer (e.g. 27+5 at 2048x2048)
// - Block-causal prefill on Step 0 + Prefix KV Cache on Steps 1..7
class QwenImage21DitEngine {
public:
    QwenImage21DitEngine() = default;
    ~QwenImage21DitEngine();

    QwenImage21DitEngine(const QwenImage21DitEngine&) = delete;
    QwenImage21DitEngine& operator=(const QwenImage21DitEngine&) = delete;

    // Load sharded or single-file DiT checkpoint with WDDM-safe VRAM planning for (height, width, max_text_len).
    // Pass max_resident_blocks >= 0 to cap resident blocks explicitly (-1 = auto from WddmVramBudget).
    // Optional LoRAs:
    //   - LoraMode::Merge (default for BF16): lossless GPU weight-space merge on resident misc + resident blocks,
    //     and zero-host-RAM GPU BF16 side-branch on streamed blocks.
    //   - LoraMode::Side: GPU BF16 side-branch on all transformer blocks (resident misc still merged).
    bool load(
        const std::string& dit_file_or_dir,
        int width,
        int height,
        int max_text_len = 1024,
        int max_resident_blocks = -1,
        std::string* err_out = nullptr,
        const std::vector<LoraSpec>& loras = {},
        LoraMode lora_mode = LoraMode::Merge);

    void unload() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    bool is_fp8() const noexcept { return model_.is_fp8(); }
    const QwenImage21DitModel& model() const noexcept { return model_; }
    int num_resident_blocks() const noexcept { return num_resident_blocks_; }
    int num_streamed_blocks() const noexcept { return model_.config().num_layers - num_resident_blocks_; }
    double last_load_ms() const noexcept { return last_load_ms_; }
    size_t lora_matched_pairs() const noexcept { return lora_matched_pairs_; }
    size_t lora_unmatched_pairs() const noexcept { return lora_unmatched_pairs_; }
    size_t lora_merged_layers() const noexcept { return lora_merged_layers_; }
    size_t lora_side_layers() const noexcept { return lora_side_layers_; }
    size_t lora_vram_bytes() const noexcept { return lora_vram_bytes_; }
    void set_lora_scale(float s) noexcept {
        if (lora_scale_ != s) {
            lora_scale_ = s;
            destroy_decode_graph();
        }
    }
    float lora_scale() const noexcept { return lora_scale_; }
    using StepProgressFn = void (*)(int step, int total, void* user);
    void set_step_progress_callback(StepProgressFn fn, void* user = nullptr) noexcept {
        step_progress_fn_ = fn;
        step_progress_user_ = user;
    }

    // Run full T2I flow-matching denoising loop:
    // - d_prompt_embeds_bf16: [text_len, 4096] BF16 on GPU (from Qwen3-VL-8B LastLayerPreNorm)
    // - h_latents_nchw_f32: [64, h_lat, w_lat] FP32 host buffer (input = initial Gaussian noise, output = denoised latent)
    // - custom_sigmas: empty -> default 8-step Turbo schedule from model_index.json
    bool denoise_t2i(
        const void* d_prompt_embeds_bf16,
        int text_len,
        int width,
        int height,
        float* h_latents_nchw_f32,
        const std::vector<float>& custom_sigmas = {},
        QwenImage21DenoiseStats* stats_out = nullptr,
        std::string* err_out = nullptr);

    // Run full I2I (reference-image editing) flow-matching denoising loop with Block-Causal Prefix KV Cache:
    // - d_vlm_embeds_bf16: [vlm_seq_len, 4096] BF16 from Qwen3-VL-8B multimodal prefill (post-drop)
    // - vlm_img_mask: [vlm_seq_len] (1 at <|image_pad|> slots, 0 at text tokens)
    // - ref_latents: VAE-encoded normalized reference latents (each 64xHxW, where H*W == 4 * slots_for_image)
    // - h_latents_nchw_f32: [64, height/16, width/16] FP32 host buffer (in=noise, out=denoised)
    bool denoise_i2i(
        const void* d_vlm_embeds_bf16,
        int vlm_seq_len,
        const std::vector<uint8_t>& vlm_img_mask,
        const std::vector<QwenImage21RefLatent>& ref_latents,
        int width,
        int height,
        float* h_latents_nchw_f32,
        const std::vector<float>& custom_sigmas = {},
        QwenImage21DenoiseStats* stats_out = nullptr,
        std::string* err_out = nullptr,
        const float* inpaint_init_nchw_f32 = nullptr,
        const float* inpaint_mask_hw_f32 = nullptr);

private:
    struct BlockLayout {
        size_t norm_q = 0;
        size_t norm_k = 0;
        size_t to_q = 0;
        size_t to_k = 0;
        size_t to_v = 0;
        size_t to_out = 0;
        size_t mlp_gate = 0;
        size_t mlp_proj = 0;
        size_t mlp_out = 0;
        // FP8 row-wise F32 scale offsets (0 when BF16)
        size_t scale_q = 0;
        size_t scale_k = 0;
        size_t scale_v = 0;
        size_t scale_out = 0;
        size_t scale_gate = 0;
        size_t scale_proj = 0;
        size_t scale_mlpout = 0;
        // Per-group scalar max weight scale offsets (4 floats packed in block slab for cuBLASLt FP8 GEMM)
        size_t smax_qkv = 0;
        size_t smax_out = 0;
        size_t smax_gp = 0;
        size_t smax_mlpout = 0;
        size_t smax_q = 0;
        size_t smax_k = 0;
        size_t smax_v = 0;
        size_t smax_gate = 0;
        size_t smax_proj = 0;
        size_t total_bytes = 0;
    };

    struct ResidentPtrs {
        __nv_bfloat16* img_in = nullptr;
        const __nv_bfloat16* txt_in_norm = nullptr;
        __nv_bfloat16* txt_in_layer = nullptr;
        __nv_bfloat16* txt_out_layer = nullptr;
        __nv_bfloat16* time_linear_1 = nullptr;
        __nv_bfloat16* time_linear_2 = nullptr;
        __nv_bfloat16* modulation_1 = nullptr;
        __nv_bfloat16* norm_out_linear = nullptr;
        __nv_bfloat16* proj_out = nullptr;
    };

    struct Q21LoraBranch {
        __nv_bfloat16* d_a = nullptr; // [rank, in_features]
        __nv_bfloat16* d_b = nullptr; // [out_features, rank]
        int rank = 0;
        int out_features = 0;
        int in_features = 0;
        float scale = 1.0f;
    };

    struct Q21BlockLora {
        std::vector<Q21LoraBranch> to_q;
        std::vector<Q21LoraBranch> to_k;
        std::vector<Q21LoraBranch> to_v;
        std::vector<Q21LoraBranch> to_out;
        std::vector<Q21LoraBranch> mlp_gate;
        std::vector<Q21LoraBranch> mlp_proj;
        std::vector<Q21LoraBranch> mlp_out;
    };

    void destroy_decode_graph() noexcept;
    void pack_block_to_host(int blk_idx, uint8_t* dst) const;
    bool ensure_workspace(int text_len, int h_lat, int w_lat, std::string* err_out);
    bool ensure_lora_scratch(int seq_m, std::string* err_out);
    bool merge_lora_to_bf16_weight(
        const std::string& canonical_key,
        const LoraBundle& bundle,
        __nv_bfloat16* d_w,
        int out_features,
        int in_features,
        std::string* err_out);
    bool upload_lora_side_branches(
        const std::string& canonical_key,
        const LoraBundle& bundle,
        int out_features,
        int in_features,
        std::vector<Q21LoraBranch>& dst,
        std::string* err_out);
    bool apply_lora_branches(
        const std::vector<Q21LoraBranch>& branches,
        const __nv_bfloat16* d_x,
        __nv_bfloat16* d_y,
        int seq_m,
        cudaStream_t stream,
        std::string* err_out);
    bool run_block(
        const uint8_t* d_blk_base,
        int layer_idx,
        __nv_bfloat16* d_h,
        int seq_m,
        int prefix_len,
        bool is_prefill,
        const std::vector<QwenImage21PrefixSegment>& prefix_segments,
        const __nv_bfloat16* d_mod_real,
        const __nv_bfloat16* d_mod_zero,
        const float* d_rope_cos,
        const float* d_rope_sin,
        cudaStream_t stream,
        std::string* err_out);

    ShardedSafetensors st_;
    QwenImage21DitModel model_;
    CublasLtEngine cublas_;
    WddmVramBudget budget_;
    BlockLayout blk_layout_;
    ResidentPtrs res_;

    uint8_t* d_resident_misc_ = nullptr;
    uint8_t* d_resident_blocks_ = nullptr;
    __nv_fp8_e4m3* d_fp8_x_ = nullptr; // Reusable FP8 activation scratch for SM120 cuBLASLt W8A8 GEMM
    size_t fp8_x_elems_ = 0;
    float* d_fp8_amax_ = nullptr;
    float* d_fp8_scale_x_ = nullptr;
    int num_resident_blocks_ = 0;
    size_t resident_vram_bytes_ = 0;

    AsyncWeightStreamer gpu_streamer_;
    PinnedRingStreamer host_ring_;

    // Reusable activation & KV-cache workspace
    uint8_t* d_workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    int ws_max_text_ = 0;
    int ws_max_img_ = 0;

    // Sub-pointers into d_workspace_
    __nv_bfloat16* d_h_ = nullptr;           // [L_total, 4096]
    __nv_bfloat16* d_xmod_ = nullptr;        // [L_total, 4096]
    __nv_bfloat16* d_q_ = nullptr;           // [L_total, 4096]
    __nv_bfloat16* d_k_ = nullptr;           // [L_total, 4096]
    __nv_bfloat16* d_v_ = nullptr;           // [L_total, 4096]
    __nv_bfloat16* d_attn_out_ = nullptr;    // [L_total, 4096]
    __nv_bfloat16* d_mlp_gate_ = nullptr;    // [L_total, 12288]
    __nv_bfloat16* d_mlp_up_ = nullptr;      // [L_total, 12288]
    __nv_bfloat16* d_kv_cache_k_ = nullptr;  // [32, L_txt, 4096]
    __nv_bfloat16* d_kv_cache_v_ = nullptr;  // [32, L_txt, 4096]
    __nv_bfloat16* d_txt_proj_ = nullptr;    // [L_txt, 4096]
    __nv_bfloat16* d_lat_bf16_ = nullptr;    // [L_img, 64]
    __nv_bfloat16* d_vpred_bf16_ = nullptr;  // [L_img, 64]
    float* d_lat_f32_ = nullptr;             // [L_img, 64]
    __nv_bfloat16* d_t_sin_ = nullptr;       // [2, 256]
    __nv_bfloat16* d_temb_ = nullptr;        // [2, 4096]
    __nv_bfloat16* d_temb_silu_ = nullptr;   // [2, 4096]
    __nv_bfloat16* d_mod_ = nullptr;         // [2, 16384]
    __nv_bfloat16* d_scale_out_ = nullptr;   // [4096]
    float* d_rope_cos_ = nullptr;            // [L_total, 64]
    float* d_rope_sin_ = nullptr;            // [L_total, 64]

    cudaStream_t compute_stream_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    int decode_graph_w_ = 0;
    int decode_graph_h_ = 0;
    int decode_graph_prefix_ = -1;
    std::vector<Q21BlockLora> block_loras_;
    __nv_bfloat16* d_lora_scratch_ = nullptr;
    size_t lora_scratch_elems_ = 0;
    int lora_max_rank_ = 0;
    size_t lora_matched_pairs_ = 0;
    size_t lora_unmatched_pairs_ = 0;
    size_t lora_merged_layers_ = 0;
    size_t lora_side_layers_ = 0;
    size_t lora_vram_bytes_ = 0;
    float lora_scale_ = 1.0f;
    StepProgressFn step_progress_fn_ = nullptr;
    void* step_progress_user_ = nullptr;
    double last_load_ms_ = 0.0;
    bool loaded_ = false;
};

} // namespace fk
