#pragma once

#include "fk/memory.h"
#include "fk/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

// Verified OpenMOSS-Team/MOSS-Image-SFT Transformer configuration
// (matches pipeline_moss_image.py MOSSImageTransformer defaults).
struct MossConfig {
    int dim = 3072;
    int ffn_dim = 8192;
    int num_heads = 24;          // head_dim = 3072 / 24 = 128
    int num_layers = 42;         // 42 single-stream DiT blocks
    int num_text_layers = 2;     // 2 _TextBlock refinement layers inside text_embedder
    int text_dim = 4096;         // Qwen3.5-9B hidden_size
    int freq_dim = 256;          // Sinusoidal timestep embedding dim (computed in FP64)
    int latent_channels = 128;   // Packed FLUX.2 latent channels (32 * 2 * 2)
    int spatial_scale = 16;      // 8x VAE * 2x2 patchify
    float rope_base = 10000.0f;
    float eps = 1e-6f;

    int head_dim() const noexcept { return dim / num_heads; } // 128
    int rope_num_bands() const noexcept { return head_dim() / 8; } // 16
};

struct MossSampleConfig {
    int width = 1024;
    int height = 1024;
    int steps = 50;
    float guidance_scale = 3.0f;
    float shift = 5.0f;
    float training_shift = 1.0f;
    int num_train_timesteps = 1000;
    std::vector<int> uncond_skip_layers = {22}; // Official default: skip block 22 in uncond branch
    std::vector<int> slg_layers;
    float slg_scale = 0.0f;
    float slg_start = 0.0f;
    float slg_stop = 1.0f;
    int max_resident_blocks = -1; // -1 = auto from WddmVramBudget
    bool fp8_attn = false;
    uint64_t seed = 42;
    void (*on_step)(int step, int total_steps, void* user) = nullptr;
    void* on_step_user = nullptr;
};

struct MossSchedule {
    std::vector<float> sigmas;     // Length N+1 (ends at 0.0f)
    std::vector<float> timesteps;  // Length N (sigmas[i] * num_train_timesteps)
};

// Exact MOSSImageScheduler (V2 nearest-grid snapped FlowMatch schedule).
// Mirrors pipeline_moss_image.py lines 271-287.
MossSchedule build_moss_schedule(
    int num_inference_steps = 50,
    float shift = 5.0f,
    float training_shift = 1.0f,
    int num_train_timesteps = 1000);

// Build 4D axial RoPE table [seq_len, head_dim] in FP32, laid out as (sin[head_dim/2], cos[head_dim/2]).
// Sequence order matches pipeline_moss_image.py: image [0, h*w) followed by text [h*w, h*w + text_len).
// Coordinates: (r, f, h, w) with num_bands = head_dim / 8.
//   image: (0, text_len, y - (h-1)/2, x - (w-1)/2)
//   text:  (0, idx,      0,           0)
void build_moss_rope_sin_cos(
    int height,
    int width,
    int text_len,
    int head_dim,
    float rope_base,
    std::vector<float>& sin_cos_out);

// Build FP32 sinusoidal timestep embedding (computed in double precision, matching pipeline_moss_image.py).
// Output layout: [cos(phase[0..half-1]), sin(phase[0..half-1])].
void build_moss_timestep_embedding(
    float timestep,
    int freq_dim,
    std::vector<float>& emb_out);

struct MossDitRunStats {
    double load_ms = 0.0;
    double denoise_ms = 0.0;
    double step_avg_ms = 0.0;
    int resident_blocks = 0;
    int streamed_blocks = 0;
    size_t peak_vram_bytes = 0;
};

// Standalone C++20/CUDA inference engine for OpenMOSS MOSS-Image 5B DiT.
class MossDitEngine {
public:
    MossDitEngine();
    ~MossDitEngine();

    MossDitEngine(const MossDitEngine&) = delete;
    MossDitEngine& operator=(const MossDitEngine&) = delete;

    bool load(const std::string& transformer_dir_or_file,
              const MossConfig& cfg = {},
              int max_resident_blocks = -1,
              std::string* err_out = nullptr,
              bool online_fp8 = false);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    bool is_fp8() const noexcept;
    const MossConfig& config() const noexcept;
    int resident_blocks() const noexcept;
    int streamed_blocks() const noexcept;

    // Run full denoising loop starting from host FP32 initial noise [latent_channels, h_lat, w_lat].
    // positive_embeds: [pos_len, text_dim] BF16 (or FP32 converted internally).
    // negative_embeds: [neg_len, text_dim] (only used when cfg.guidance_scale != 1.0f).
    // Returns denoised FP32 latent [latent_channels, h_lat, w_lat] in latents_out.
    bool sample(
        const float* init_latents_nchw,
        int h_lat,
        int w_lat,
        const float* positive_embeds,
        int pos_len,
        const float* negative_embeds,
        int neg_len,
        const MossSampleConfig& cfg,
        std::vector<float>& latents_out,
        MossDitRunStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
