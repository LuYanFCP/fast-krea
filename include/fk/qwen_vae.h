#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

struct QwenVaeDecodeConfig {
    bool enable_tiling = true;
    int tile_size = 64;     // Latent tile size (64 -> 512 px RGB)
    int tile_overlap = 8;   // Latent overlap (8 -> 64 px RGB)
    bool apply_denorm = true;
};

struct QwenVaeGammaStats {
    std::string name;
    int count = 0;
    float min_val = 0.0f;
    float max_val = 0.0f;
    float mean_val = 0.0f;
};

struct QwenVaeDecodeStats {
    float total_ms = 0.0f;
    float middle_ms = 0.0f;
    float upsample_ms = 0.0f;
    int num_tiles_y = 1;
    int num_tiles_x = 1;
    size_t weight_vram_bytes = 0;
    size_t workspace_vram_bytes = 0;
    size_t peak_vram_bytes = 0;
};

// Standalone C++/CUDA Tiled VAE Decoder for Qwen-Image (AutoencoderKLQwenImage / WanVAE, T=1).
class QwenImageVaeDecoder {
public:
    static constexpr int kLatentChannels = 16;
    static constexpr int kSpatialScale = 8;

    QwenImageVaeDecoder();
    ~QwenImageVaeDecoder();

    QwenImageVaeDecoder(const QwenImageVaeDecoder&) = delete;
    QwenImageVaeDecoder& operator=(const QwenImageVaeDecoder&) = delete;

    // Load decoder weights from qwen_image_vae.safetensors (extracts kT=2 temporal slice for T=1).
    bool load(const std::string& safetensors_path, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    // Statistics of all loaded RMSNorm gamma tensors (for checkpoint convention verification).
    const std::vector<QwenVaeGammaStats>& gamma_stats() const noexcept;

    // Decode device NCHW FP32 latent [16, h_lat, w_lat] -> device NHWC FP32 RGB [h_lat*8, w_lat*8, 3].
    // Output is raw model RGB (roughly in [-1, 1], unclamped).
    bool decode_to_device_rgb_f32(
        const float* d_latent_nchw,
        int h_lat,
        int w_lat,
        float* d_rgb_nhwc_out,
        const QwenVaeDecodeConfig& cfg = {},
        QwenVaeDecodeStats* stats_out = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Decode device NCHW BF16 latent [16, h_lat, w_lat] -> device NHWC FP32 RGB [h_lat*8, w_lat*8, 3].
    bool decode_bf16_to_device_rgb_f32(
        const __nv_bfloat16* d_latent_nchw,
        int h_lat,
        int w_lat,
        float* d_rgb_nhwc_out,
        const QwenVaeDecodeConfig& cfg = {},
        QwenVaeDecodeStats* stats_out = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Decode host NCHW FP32 latent [16, h_lat, w_lat] -> host NHWC uint8 RGB [h_img * w_img * 3].
    bool decode_to_rgb_u8(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        std::vector<uint8_t>& rgb_u8_out,
        const QwenVaeDecodeConfig& cfg = {},
        QwenVaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

    // Decode host NCHW FP32 latent [16, h_lat, w_lat] and write directly to a PNG file.
    bool decode_to_png(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        const std::string& png_path,
        const QwenVaeDecodeConfig& cfg = {},
        QwenVaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

struct QwenVaeEncodeStats {
    float total_ms = 0.0f;
    size_t weight_vram_bytes = 0;
};

// Standalone C++/CUDA VAE Encoder for Qwen-Image (AutoencoderKLQwenImage / WanVAE, T=1).
// Encodes RGB uint8 [H, W, 3] -> normalized deterministic latent mu [16, H/8, W/8] FP32 NCHW.
class QwenImageVaeEncoder {
public:
    static constexpr int kLatentChannels = 16;
    static constexpr int kSpatialScale = 8;

    QwenImageVaeEncoder();
    ~QwenImageVaeEncoder();

    QwenImageVaeEncoder(const QwenImageVaeEncoder&) = delete;
    QwenImageVaeEncoder& operator=(const QwenImageVaeEncoder&) = delete;

    bool load(const std::string& safetensors_path, std::string* err_out = nullptr);
    void unload() noexcept;
    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    bool encode_rgb_u8(
        const uint8_t* rgb_nhwc,
        int width,
        int height,
        std::vector<float>& latent_nchw_out,
        bool apply_norm = true,
        QwenVaeEncodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
