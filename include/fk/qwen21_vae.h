#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

struct Qwen21VaeDecodeConfig {
    bool enable_tiling = true;
    int tile_size = 64;     // Latent tile size (64 -> 1024 px untiled; >1024 px tiles seamlessly)
    int tile_overlap = 8;   // Latent overlap (8 -> 128 px RGBA)
    bool apply_denorm = true;
};

struct Qwen21VaeDecodeStats {
    double total_ms = 0.0;
    int num_tiles_y = 1;
    int num_tiles_x = 1;
    size_t weight_vram_bytes = 0;
};

// Standalone C++/CUDA Tiled 2D VAE Decoder for AutoencoderKLQwenImage21:
// - 64 latent channels (z_dim=64), 16x spatial compression, 4-channel RGBA output
// - decoder_base_dim=144, dim_mult=[1,2,4,8,8], is_residual=true (QwenImage21DupUp3D shortcuts)
// - All 134 decoder weights loaded in BF16 (~380 MiB VRAM), tiled decode uses < 1 GiB VRAM.
class Qwen21VaeDecoder {
public:
    static constexpr int kLatentChannels = 64;
    static constexpr int kSpatialScale = 16;
    static constexpr int kOutChannels = 4; // RGBA

    Qwen21VaeDecoder();
    ~Qwen21VaeDecoder();

    Qwen21VaeDecoder(const Qwen21VaeDecoder&) = delete;
    Qwen21VaeDecoder& operator=(const Qwen21VaeDecoder&) = delete;

    bool load(const std::string& safetensors_path, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    // Decode host NCHW FP32 latent [64, h_lat, w_lat] -> host NHWC uint8 RGBA [h_img * w_img * 4].
    bool decode_to_rgba_u8(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        std::vector<uint8_t>& rgba_u8_out,
        const Qwen21VaeDecodeConfig& cfg = {},
        Qwen21VaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

    // Decode host NCHW FP32 latent [64, h_lat, w_lat] and write directly to an RGBA PNG file.
    bool decode_to_png(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        const std::string& png_path,
        const Qwen21VaeDecodeConfig& cfg = {},
        Qwen21VaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

struct Qwen21VaeEncodeStats {
    double total_ms = 0.0;
    size_t weight_vram_bytes = 0;
};

// Standalone C++/CUDA 2D VAE Encoder for AutoencoderKLQwenImage21:
// - 4-channel RGBA -> 64-channel 16x downsampled latent (mean / argmax mode)
// - base_dim=96, dim_mult=[1,2,4,8,8], is_residual=true (QwenImage21AvgDown3D shortcuts)
// - Applies official 64-channel (z - latents_mean) / latents_std normalization.
class Qwen21VaeEncoder {
public:
    static constexpr int kLatentChannels = 64;
    static constexpr int kSpatialScale = 16;
    static constexpr int kInChannels = 4; // RGBA

    Qwen21VaeEncoder();
    ~Qwen21VaeEncoder();

    Qwen21VaeEncoder(const Qwen21VaeEncoder&) = delete;
    Qwen21VaeEncoder& operator=(const Qwen21VaeEncoder&) = delete;

    bool load(const std::string& safetensors_path, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    // Encode host NHWC uint8 RGBA [height * width * 4] -> host NCHW FP32 latent [64, height/16, width/16].
    // Requires height and width divisible by 16.
    bool encode_rgba_u8(
        const uint8_t* h_rgba_u8,
        int width,
        int height,
        std::vector<float>& latent_nchw_out,
        bool apply_norm = true,
        Qwen21VaeEncodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
