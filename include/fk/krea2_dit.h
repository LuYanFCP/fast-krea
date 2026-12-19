#pragma once

#include "fk/cuda_ops.cuh"
#include "fk/flash_attn.cuh"
#include "fk/lora.h"
#include "fk/memory.h"
#include "fk/safetensors.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fk {

// Verified Krea-2-Turbo Transformer Configuration (confirmed against krea2_turbo_nvfp4.safetensors & mmdit.py)
struct Krea2Config {
    // Main DiT backbone (28 blocks: blocks.0 .. blocks.27)
    int num_layers = 28;
    int hidden_size = 6144;
    int num_attention_heads = 48;
    int num_kv_heads = 12;          // 4:1 Grouped-Query Attention
    int head_dim = 128;             // 48 * 128 = 6144
    int ffn_hidden_size = 16384;    // SwiGLU intermediate_size

    // Text Fusion (txtfusion.layerwise_blocks.{0,1}, txtfusion.refiner_blocks.{0,1})
    int text_hidden_dim = 2560;     // Qwen3-VL-4B hidden_size
    int num_text_layers = 12;       // 12 tapped layers -> txtfusion.projector.weight [1, 12]
    int txtfusion_layerwise_blocks = 2;
    int txtfusion_refiner_blocks = 2;
    int txtfusion_num_heads = 20;   // 20 * 128 = 2560 (MHA)
    int txtfusion_ffn_hidden = 6912;

    // Timestep MLP (tmlp.0: 256->6144, tmlp.2: 6144->6144, tproj.1: 6144->36864)
    int time_freq_dim = 256;
    int mod_chunks = 6;             // 6 * 6144 = 36864

    // Latent patchification (16-ch VAE, 2x2 patch -> 64 channels)
    int vae_latent_channels = 16;
    int patch_size = 2;
    int in_channels = 64;
    int out_channels = 64;

    // 3-Axis RoPE
    std::array<int, 3> axes_dims_rope = {32, 48, 48};
    float rope_theta = 1000.0f;

    // Exact Krea-2 DiT RMSNorm eps (with weight = scale + 1.0)
    float rms_norm_eps = 1e-5f;
    float vae_scaling_factor = 0.3611f;
    float vae_shift_factor = 0.1159f;

    // Krea-2-Turbo flow-matching defaults (sampling.py: mu = 1.15)
    int turbo_default_steps = 8;
    float turbo_mu = 1.15f;

    int kv_dim() const noexcept { return num_kv_heads * head_dim; } // 1536
};

enum class QuantFormat : uint8_t {
    BF16 = 0,
    FP8_E4M3 = 1,
    NVFP4 = 2
};

const char* quant_format_name(QuantFormat fmt) noexcept;

// Controls how layers with _quantization_metadata full_precision_matrix_mult=true are executed.
enum class Fp4Mode : uint8_t {
    AllFp4 = 0,               // W4A4 NVFP4 Tensor Cores on all 8 block linears (max speed)
    MixedRespectMetadata = 1  // W4A4 on wq/wk/wv/mlp.{gate,up}; W4A16 dequant+BF16 on attn.{gate,wo}, mlp.down
};

const char* fp4_mode_name(Fp4Mode mode) noexcept;

// Descriptor for a single linear layer weight (supports BF16, FP8, and NVFP4).
struct LinearWeightDesc {
    std::string weight_name;
    std::string scale_name;         // Local block scale (NVFP4 F8_E4M3 [out, in/16])
    std::string global_scale_name;  // Secondary FP32 scalar scale (weight_scale_2, shape [])
    std::string bias_name;          // Optional BF16 bias
    QuantFormat format = QuantFormat::NVFP4;
    bool full_precision_matmul = false; // True on attn.gate, attn.wo, mlp.down
    int out_features = 0;
    int in_features = 0;
    size_t weight_bytes = 0;
    size_t scale_bytes = 0;
    size_t global_scale_bytes = 0;
    size_t bias_bytes = 0;

    size_t total_bytes() const noexcept {
        return weight_bytes + scale_bytes + global_scale_bytes + bias_bytes;
    }
};

struct Krea2BlockDesc {
    std::string prefix;
    int layer_idx = 0;
    bool has_mod_lin = true;

    LinearWeightDesc attn_wq;
    LinearWeightDesc attn_wk;
    LinearWeightDesc attn_wv;
    LinearWeightDesc attn_gate;
    LinearWeightDesc attn_wo;

    LinearWeightDesc mlp_gate;
    LinearWeightDesc mlp_up;
    LinearWeightDesc mlp_down;

    std::string prenorm_scale;
    std::string postnorm_scale;
    std::string qnorm_scale;
    std::string knorm_scale;
    std::string mod_lin;

    size_t norm_and_mod_bytes = 0;
    size_t estimated_bytes() const noexcept;
};

struct Krea2ResidentDesc {
    LinearWeightDesc first;
    LinearWeightDesc last_linear;
    std::string last_norm_scale;
    std::string last_mod_lin;

    LinearWeightDesc tmlp_0;
    LinearWeightDesc tmlp_2;
    LinearWeightDesc tproj_1;

    std::string txtfusion_projector;
    std::string txtmlp_0_scale;
    LinearWeightDesc txtmlp_1;
    LinearWeightDesc txtmlp_3;

    size_t extra_bf16_bytes = 0;
    size_t total_bytes() const noexcept;
};

// Exact Krea-2-Turbo Flow Matching Euler Discrete Scheduler (sampling.py)
//   ts_raw[k] = 1.0 - k / steps
//   t[k] = exp(mu) / (exp(mu) + (1 / ts_raw[k] - 1)), with mu = 1.15 for Turbo (exp(1.15) = 3.158193)
float compute_dynamic_mu(
    int L_img,
    int minres = 256,
    int maxres = 1280,
    float y1 = 0.5f,
    float y2 = 1.15f) noexcept;

class FlowMatchEulerScheduler {
public:
    explicit FlowMatchEulerScheduler(float mu = 1.15f) : mu_(mu) {}

    static float compute_dynamic_mu(
        int L_img,
        int minres = 256,
        int maxres = 1280,
        float y1 = 0.5f,
        float y2 = 1.15f) noexcept;

    std::vector<float> build_sigmas(int num_steps) const;

    static void step_cpu(
        float* sample,
        const float* model_output,
        size_t numel,
        float sigma_curr,
        float sigma_next);

    float mu() const noexcept { return mu_; }
    void set_mu(float mu) noexcept { mu_ = mu; }

private:
    float mu_ = 1.15f;
};

struct SampleConfig {
    int num_steps = 8;
    Fp4Mode fp4_mode = Fp4Mode::AllFp4;
    bool use_cuda_graph = true;
    bool use_fp8_attn = false;
    float guidance_scale = 0.0f; // 0.0 = no CFG; > 0.0 = v_cond + guidance_scale * (v_cond - v_uncond)
    float mu = -1.0f;            // < 0 = auto (1.15 for steps <= 12, dynamic mu for steps > 12)
    float lora_scale = 1.0f;     // runtime multiplier for LoraMode::Side branches (per-request strength)
    float denoise = 1.0f;        // Img2Img denoise strength in [0, 1]; < 1 truncates the FlowMatch schedule
    // Optional latent mask inpainting buffers (device pointers, [16, H_lat, W_lat] and [H_lat, W_lat] FP32)
    const float* d_inpaint_z0 = nullptr;
    const float* d_inpaint_noise = nullptr;
    const float* d_inpaint_mask = nullptr;
};

struct SampleTimings {
    double load_ms = 0.0;
    double txtfusion_ms = 0.0;
    double step0_ms = 0.0;
    double total_steps_ms = 0.0;
    double avg_step_ms = 0.0;
    double graph_step_ms = 0.0;
    int num_steps = 0;
    size_t weight_vram_bytes = 0;
    size_t peak_arena_bytes = 0;
    // Hybrid async weight streaming & scheduler metrics
    int num_resident_blocks = 0;
    int num_streamed_blocks = 0;
    size_t pinned_host_bytes = 0;
    size_t streamed_h2d_bytes = 0;
    double streamed_h2d_ms = 0.0;
    float effective_mu = 1.15f;
    float guidance_scale = 0.0f;
};

// Complete Native CUDA Krea-2-Turbo DiT Execution Engine
class Krea2DitEngine {
public:
    explicit Krea2DitEngine(Krea2Config config = {});
    ~Krea2DitEngine();

    Krea2DitEngine(const Krea2DitEngine&) = delete;
    Krea2DitEngine& operator=(const Krea2DitEngine&) = delete;

    const Krea2Config& config() const noexcept { return config_; }
    bool is_loaded() const noexcept { return weight_pool_ != nullptr; }
    QuantFormat loaded_format() const noexcept { return loaded_format_; }
    int num_resident_blocks() const noexcept { return num_resident_blocks_; }
    int num_streamed_blocks() const noexcept {
        return is_loaded() ? (static_cast<int>(blocks_.size()) - num_resident_blocks_) : 0;
    }
    bool is_all_resident() const noexcept {
        return is_loaded() && num_resident_blocks_ == static_cast<int>(blocks_.size());
    }
    size_t block_blob_bytes() const noexcept { return block_blob_layout_.total_bytes; }
    size_t pinned_host_bytes() const noexcept {
        return use_pinned_ring_ ? pinned_ring_.total_pinned_bytes() : pinned_stream_blocks_.size();
    }
    bool uses_pinned_ring() const noexcept { return use_pinned_ring_; }
    int pinned_ring_slots() const noexcept { return pinned_ring_.num_slots(); }
    size_t loaded_vram_bytes() const noexcept {
        const size_t stream_slots =
            (num_streamed_blocks() > 0) ? (streamer_.slot_capacity() * AsyncWeightStreamer::kNumSlots) : 0ULL;
        return weight_pool_bytes_ + stream_slots;
    }
    double last_lora_merge_ms() const noexcept { return last_lora_merge_ms_; }

    static QuantFormat detect_checkpoint_format(const SafetensorsFile& sf) noexcept;

    size_t estimate_single_block_bytes(QuantFormat fmt) const noexcept;
    size_t estimate_total_model_bytes(QuantFormat fmt) const noexcept;
    size_t estimate_activation_arena_bytes(int latent_h, int latent_w, int txt_tokens) const noexcept;

    // Bind schema descriptors from an opened SafetensorsFile (gracefully ignores optional *.comfy_quant metadata).
    size_t bind_from_safetensors(const SafetensorsFile& sf, QuantFormat preferred_fmt = QuantFormat::NVFP4);

    // Unified multi-format weight loader (auto-detects NVFP4 / FP8_E4M3 / BF16 from blocks.0.attn.wq.weight).
    // Supports All-Resident (28/28 VRAM) and Hybrid Async Double-Buffered Weight Streaming (R VRAM + (28-R) Pinned RAM).
    // `max_resident_blocks`: -1 = auto from WddmVramBudget, 0..N = explicit cap on resident blocks in VRAM.
    // Optional `loras` are fused in GPU weight-space and re-quantized to target format (zero inference overhead).
    bool load_weights(
        const std::string& safetensors_path,
        WddmVramBudget* budget = nullptr,
        int max_resident_blocks = -1,
        double* load_ms_out = nullptr,
        std::string* err_out = nullptr,
        const std::vector<LoraSpec>& loras = {},
        LoraMode lora_mode = LoraMode::Side,
        int reserve_latent_h = 128,
        int reserve_latent_w = 128,
        int reserve_txt_tokens = 256);

    // Runtime multiplier applied on top of every LoraMode::Side branch scale.
    void set_lora_scale(float s) noexcept { lora_runtime_scale_ = s; }
    LoraMode lora_mode() const noexcept { return lora_mode_; }
    size_t lora_branch_bytes() const noexcept { return lora_branch_bytes_; }

    using StepProgressFn = void (*)(int step, int total, void* user);
    void set_step_progress_callback(StepProgressFn fn, void* user = nullptr) noexcept {
        step_progress_fn_ = fn;
        step_progress_user_ = user;
    }

    // Backward-compatible wrapper calling load_weights(safetensors_path, budget, -1, load_ms_out, err_out).
    bool load_nvfp4_weights(
        const std::string& safetensors_path,
        WddmVramBudget* budget = nullptr,
        double* load_ms_out = nullptr,
        std::string* err_out = nullptr);

    void unload() noexcept;

    // Run TextFusion + txtmlp ONCE per prompt and cache `[L_txt, 6144]` BF16 on GPU.
    // Input `d_hiddens_L_12_2560`: `[L_txt, 12, 2560]` BF16 (compact non-pad tokens).
    bool encode_txtfusion(
        const __nv_bfloat16* d_hiddens_L_12_2560,
        int L_txt,
        __nv_bfloat16* d_cached_ctx_out,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Execute a single DiT velocity prediction step:
    //   d_latent_f32 [16, H_lat, W_lat] -> d_vel_f32_out [16, H_lat, W_lat]
    bool forward_step(
        const float* d_latent_f32,
        const __nv_bfloat16* d_cached_ctx,
        int L_txt,
        int H_lat,
        int W_lat,
        float t,
        float* d_vel_f32_out,
        Fp4Mode fp4_mode = Fp4Mode::AllFp4,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr,
        bool use_fp8_attn = false);

    // Execute full N-step FlowMatch Euler sampling (supports CFG, dynamic mu, Hybrid Streaming, and CUDA Graph).
    bool sample(
        float* d_latent_f32,
        const __nv_bfloat16* d_cached_ctx,
        int L_txt,
        int H_lat,
        int W_lat,
        const SampleConfig& cfg = {},
        const __nv_bfloat16* d_cached_uncond_ctx = nullptr,
        int L_uncond = 0,
        SampleTimings* timings_out = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Execute full N-step Turbo FlowMatch Euler sampling in-place on `d_latent_f32 [16, H_lat, W_lat]`.
    // When `use_cuda_graph == true` and all blocks are resident, step 0 warms cuBLASLt algo cache and
    // step 1 captures a static CUDA Graph reused across steps 1..(N-1) with zero CPU/WDDM launch overhead.
    bool sample_turbo(
        float* d_latent_f32,
        const __nv_bfloat16* d_cached_ctx,
        int L_txt,
        int H_lat,
        int W_lat,
        int num_steps = 8,
        Fp4Mode fp4_mode = Fp4Mode::AllFp4,
        bool use_cuda_graph = true,
        SampleTimings* timings_out = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr,
        bool use_fp8_attn = false,
        const __nv_bfloat16* d_cached_uncond_ctx = nullptr,
        int L_uncond = 0,
        float guidance_scale = 0.0f,
        float mu = -1.0f);

    ResidencyPlan compute_residency_plan(
        const WddmVramBudget& budget,
        QuantFormat fmt,
        int image_height = 1024,
        int image_width = 1024,
        int txt_tokens = 256) const noexcept;

    std::string describe_plan(const ResidencyPlan& plan, QuantFormat fmt) const;

    const std::vector<Krea2BlockDesc>& blocks() const noexcept { return blocks_; }
    const std::vector<Krea2BlockDesc>& txtfusion_layerwise() const noexcept { return txtfusion_layerwise_; }
    const std::vector<Krea2BlockDesc>& txtfusion_refiner() const noexcept { return txtfusion_refiner_; }
    const Krea2ResidentDesc& resident() const noexcept { return resident_; }

private:
    struct DeviceLinearBf16 {
        __nv_bfloat16* weight = nullptr;
        __nv_bfloat16* bias = nullptr;
        int out_features = 0;
        int in_features = 0;
    };

    // One runtime LoRA side branch: y += scale * B (A x), with A [rank, in] and B [out, rank] in BF16.
    struct LoraBranch {
        __nv_bfloat16* d_a = nullptr;
        __nv_bfloat16* d_b = nullptr;
        int rank = 0;
        int out_features = 0;
        int in_features = 0;
        float scale = 1.0f; // strength * (alpha / rank)
    };

    // Unified device linear view supporting NVFP4, FP8_E4M3, and BF16 weights.
    struct DeviceLinear {
        QuantFormat format = QuantFormat::NVFP4;
        uint8_t* weight = nullptr;         // NVFP4: U8 [out, in/2]; FP8: F8_E4M3 [out, in]; BF16: BF16 [out, in]
        uint8_t* scale_swizzled = nullptr; // NVFP4 only: UE4M3 Blackwell 128x4 swizzled
        float weight_scale = 1.0f;         // NVFP4: weight_scale_2; FP8: weight_scale (default 1.0f); BF16: 1.0f
        int out_features = 0;
        int in_features = 0;
        bool full_precision_matmul = false;
        const std::vector<LoraBranch>* lora = nullptr; // LoraMode::Side branches (nullptr = none)
    };

    // Per-block side-branch pointers, indexed like DeviceBlock's linears.
    struct BlockLoraPtrs {
        const std::vector<LoraBranch>* attn_wq = nullptr;
        const std::vector<LoraBranch>* attn_wk = nullptr;
        const std::vector<LoraBranch>* attn_wv = nullptr;
        const std::vector<LoraBranch>* attn_gate = nullptr;
        const std::vector<LoraBranch>* attn_wo = nullptr;
        const std::vector<LoraBranch>* mlp_gate = nullptr;
        const std::vector<LoraBranch>* mlp_up = nullptr;
        const std::vector<LoraBranch>* mlp_down = nullptr;
    };

    struct DeviceBlock {
        DeviceLinear attn_wq;
        DeviceLinear attn_wk;
        DeviceLinear attn_wv;
        DeviceLinear attn_gate;
        DeviceLinear attn_wo;
        DeviceLinear mlp_gate;
        DeviceLinear mlp_up;
        DeviceLinear mlp_down;

        __nv_bfloat16* prenorm_scale = nullptr;
        __nv_bfloat16* postnorm_scale = nullptr;
        __nv_bfloat16* qnorm_scale = nullptr;
        __nv_bfloat16* knorm_scale = nullptr;
        __nv_bfloat16* mod_lin = nullptr; // nullptr for txtfusion blocks
    };

    // Uniform contiguous byte-blob layout for main DiT blocks (blocks.0..27).
    // Enables zero-overhead pointer materialization in both VRAM resident blocks and 2-slot ring buffer.
    struct LinearBlobOffsets {
        QuantFormat format = QuantFormat::NVFP4;
        size_t weight_off = 0;
        size_t weight_bytes = 0;
        size_t scale_off = 0;
        size_t scale_bytes = 0;
        int out_features = 0;
        int in_features = 0;
        bool full_precision_matmul = false;
    };

    struct BlockBlobLayout {
        LinearBlobOffsets attn_wq;
        LinearBlobOffsets attn_wk;
        LinearBlobOffsets attn_wv;
        LinearBlobOffsets attn_gate;
        LinearBlobOffsets attn_wo;
        LinearBlobOffsets mlp_gate;
        LinearBlobOffsets mlp_up;
        LinearBlobOffsets mlp_down;

        size_t prenorm_scale_off = 0;
        size_t postnorm_scale_off = 0;
        size_t qnorm_scale_off = 0;
        size_t knorm_scale_off = 0;
        size_t mod_lin_off = 0;
        size_t total_bytes = 0;
    };

    struct BlockScalarScales {
        float attn_wq = 1.0f;
        float attn_wk = 1.0f;
        float attn_wv = 1.0f;
        float attn_gate = 1.0f;
        float attn_wo = 1.0f;
        float mlp_gate = 1.0f;
        float mlp_up = 1.0f;
        float mlp_down = 1.0f;
    };

    struct DeviceResident {
        DeviceLinearBf16 first;
        DeviceLinearBf16 last_linear;
        __nv_bfloat16* last_norm_scale = nullptr;
        __nv_bfloat16* last_mod_lin = nullptr; // [2, 6144]

        DeviceLinearBf16 tmlp_0;
        DeviceLinearBf16 tmlp_2;
        DeviceLinearBf16 tproj_1;

        __nv_bfloat16* txtfusion_projector = nullptr; // [1, 12]
        __nv_bfloat16* txtmlp_0_scale = nullptr;      // [2560]
        DeviceLinearBf16 txtmlp_1;
        DeviceLinearBf16 txtmlp_3;
    };

    struct StepWorkspace {
        float* d_t = nullptr;
        float* d_dt = nullptr;
        int32_t* d_pos_ids = nullptr;     // [L_pad, 3]
        float* d_rope_cos = nullptr;      // [L_pad, head_dim/2]
        float* d_rope_sin = nullptr;      // [L_pad, head_dim/2]
        __nv_bfloat16* d_temb = nullptr;  // [256]
        __nv_bfloat16* d_tvec1 = nullptr; // [6144]
        __nv_bfloat16* d_tvec2 = nullptr; // [6144]
        __nv_bfloat16* d_tvec_gelu = nullptr; // [6144]
        __nv_bfloat16* d_tproj = nullptr; // [36864]
        __nv_bfloat16* d_mod = nullptr;   // [36864]
        __nv_bfloat16* d_last_scale = nullptr; // [6144]
        __nv_bfloat16* d_last_shift = nullptr; // [6144]
        __nv_bfloat16* d_img_64 = nullptr;     // [L_img, 64]
        __nv_bfloat16* d_img_proj = nullptr;   // [L_img, 6144]
        __nv_bfloat16* d_x = nullptr;          // [L_pad, 6144]
        __nv_bfloat16* d_h = nullptr;          // [L_pad, 6144]
        __nv_bfloat16* d_q = nullptr;          // [L_pad, 6144]
        __nv_bfloat16* d_k = nullptr;          // [L_pad, 1536]
        __nv_bfloat16* d_v = nullptr;          // [L_pad, 1536]
        __nv_bfloat16* d_agate = nullptr;      // [L_pad, 6144]
        __nv_bfloat16* d_aout = nullptr;       // [L_pad, 6144]
        __nv_bfloat16* d_wo = nullptr;         // [L_pad, 6144]
        __nv_bfloat16* d_mgate = nullptr;      // [L_pad, 16384]
        __nv_bfloat16* d_mup = nullptr;        // [L_pad, 16384]
        uint8_t* d_act_fp4 = nullptr;          // [L_pad, 16384/2] (NVFP4)
        uint8_t* d_act_sf = nullptr;           // swizzled scales for [L_pad, 16384] (NVFP4)
        __nv_fp8_e4m3* d_act_fp8 = nullptr;    // [L_pad, 16384] (FP8_E4M3)
        float* d_act_amax = nullptr;           // device scalar amax scratch (FP8_E4M3)
        float* d_act_scale = nullptr;          // device scalar per-tensor scale (FP8_E4M3)
        __nv_bfloat16* d_dequant_w = nullptr;  // [6144 * 16384] BF16 for MixedRespectMetadata / dequant fallback
    };

    static DeviceBlock materialize_block_view(
        uint8_t* blob_base,
        const BlockBlobLayout& layout,
        const BlockScalarScales& scales,
        const BlockLoraPtrs* lora = nullptr) noexcept;

    void build_default_block_graph(QuantFormat fmt);
    static Krea2BlockDesc make_block_desc(
        const std::string& prefix,
        int idx,
        int dim,
        int kv_dim,
        int ffn_dim,
        bool has_mod_lin,
        QuantFormat fmt);

    bool ensure_arena(size_t required_bytes, std::string* err_out);
    bool linear_bf16_in(
        int M,
        const __nv_bfloat16* d_in,
        const DeviceLinear& w,
        __nv_bfloat16* d_dequant_scratch,
        __nv_bfloat16* d_out,
        cudaStream_t stream,
        std::string* err_out);

    // LoraMode::Side: y[rows, out] += scale * (x[rows, in] @ A^T) @ B^T for every stacked branch.
    bool apply_lora_branches(
        const std::vector<LoraBranch>& branches,
        int rows,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        cudaStream_t stream,
        std::string* err_out);
    bool ensure_lora_scratch(int rows, int rank, std::string* err_out);
    bool run_txtfusion_block(
        const DeviceBlock& blk,
        __nv_bfloat16* d_x,
        int batch_size,
        int seq_len,
        __nv_bfloat16* d_h,
        __nv_bfloat16* d_q,
        __nv_bfloat16* d_k,
        __nv_bfloat16* d_v,
        __nv_bfloat16* d_agate,
        __nv_bfloat16* d_aout,
        __nv_bfloat16* d_wo,
        __nv_bfloat16* d_mgate,
        __nv_bfloat16* d_mup,
        __nv_bfloat16* d_dequant_w,
        cudaStream_t stream,
        std::string* err_out);
    struct StreamPassState {
        int preloaded_gpu_slot = -1;
        int pending_ring_slot = -1;
        int pending_ring_blk = -1;
    };

    void pack_block_from_mmap(int blk_idx, uint8_t* h_blob) const noexcept;
    bool read_tensor_unbuffered(const TensorInfo& ti, uint8_t* dst, size_t nbytes) const noexcept;
    StepWorkspace alloc_step_workspace(int L_img, int L_pad, bool need_dequant);
    bool emit_step_kernels(
        float* d_latent_f32,
        const __nv_bfloat16* d_cached_ctx,
        float* d_vel_f32_out,
        int L_txt,
        int H_lat,
        int W_lat,
        int L_img,
        int L_total,
        int L_pad,
        Fp4Mode fp4_mode,
        bool apply_euler_inplace,
        const StepWorkspace& ws,
        cudaStream_t stream,
        std::string* err_out,
        bool use_fp8_attn = false,
        std::vector<std::pair<cudaEvent_t, cudaEvent_t>>* dma_events = nullptr,
        bool has_next_pass = false,
        StreamPassState* stream_state = nullptr);

    Krea2Config config_;
    Krea2ResidentDesc resident_;
    std::vector<Krea2BlockDesc> blocks_;
    std::vector<Krea2BlockDesc> txtfusion_layerwise_;
    std::vector<Krea2BlockDesc> txtfusion_refiner_;

    // Loaded GPU + Pinned Host Streaming state
    WddmVramBudget* budget_ = nullptr;
    QuantFormat loaded_format_ = QuantFormat::NVFP4;
    uint8_t* weight_pool_ = nullptr;
    size_t weight_pool_bytes_ = 0;
    int num_resident_blocks_ = 0;
    double last_lora_merge_ms_ = 0.0;
    BlockBlobLayout block_blob_layout_{};
    std::vector<BlockScalarScales> block_scales_;
    SafetensorsFile stream_sf_;
    PinnedHostBuffer pinned_stream_blocks_;
    PinnedRingStreamer pinned_ring_;
    bool use_pinned_ring_ = false;
    int num_pagecache_blocks_ = 0; // First K streamed blocks stay hot in OS page cache; tail uses unbuffered I/O
    void* direct_file_handle_ = nullptr; // Win32 HANDLE opened with FILE_FLAG_NO_BUFFERING
    mutable uint8_t* direct_io_buf_ = nullptr; // 16 MiB 4KB-aligned bounce buffer for unbuffered reads
    AsyncWeightStreamer streamer_;
    DeviceResident dev_resident_;
    std::vector<DeviceBlock> dev_blocks_;
    std::vector<DeviceBlock> dev_txt_layerwise_;
    std::vector<DeviceBlock> dev_txt_refiner_;

    CublasLtEngine cublas_lt_;
    VramArena arena_;

    // LoraMode::Side state: canonical key -> stacked branches, owned device buffers, scratch.
    LoraMode lora_mode_ = LoraMode::Merge;
    std::unordered_map<std::string, std::vector<LoraBranch>> lora_branches_;
    std::vector<void*> lora_allocs_;
    size_t lora_branch_bytes_ = 0;
    __nv_bfloat16* d_lora_scratch_ = nullptr;
    size_t lora_scratch_rows_ = 0;
    int lora_scratch_rank_ = 0;
    float lora_runtime_scale_ = 1.0f;
    std::vector<BlockLoraPtrs> block_lora_ptrs_;
    StepProgressFn step_progress_fn_ = nullptr;
    void* step_progress_user_ = nullptr;
};

} // namespace fk
