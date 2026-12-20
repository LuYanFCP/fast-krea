#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

struct Flux2VaeDecodeConfig {
    bool apply_bn_denorm = true;
    bool apply_unpatchify = true; // [B, 128, H, W] -> [B, 32, 2H, 2W]
};

struct Flux2VaeDecodeStats {
    double total_ms = 0.0;
    size_t weight_vram_bytes = 0;
};

// Standalone C++20/CUDA 2D VAE Decoder for AutoencoderKLFlux2 (used by MOSS-Image).
// Expects packed [128, h_lat, w_lat] latents, applies BN denormalization + 2x2 unpatchify
// to [32, 2*h_lat, 2*w_lat], and decodes via 2D ResNet + mid-attention to RGB [16*h_lat, 16*w_lat].
class Flux2VaeDecoder {
public:
    static constexpr int kPackedChannels = 128;
    static constexpr int kLatentChannels = 32;
    static constexpr int kSpatialScale = 16; // 2x2 unpatchify * 8x VAE decoder

    Flux2VaeDecoder();
    ~Flux2VaeDecoder();

    Flux2VaeDecoder(const Flux2VaeDecoder&) = delete;
    Flux2VaeDecoder& operator=(const Flux2VaeDecoder&) = delete;

    bool load(const std::string& vae_dir_or_file, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    // Decode host NCHW FP32 latent [128, h_lat, w_lat] -> host NHWC uint8 RGB [h_img * w_img * 3].
    bool decode_to_rgb_u8(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        std::vector<uint8_t>& rgb_u8_out,
        const Flux2VaeDecodeConfig& cfg = {},
        Flux2VaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

    // Decode host NCHW FP32 latent [128, h_lat, w_lat] directly to an RGB PNG file.
    bool decode_to_png(
        const float* h_latent_nchw,
        int h_lat,
        int w_lat,
        const std::string& png_path,
        const Flux2VaeDecodeConfig& cfg = {},
        Flux2VaeDecodeStats* stats_out = nullptr,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
