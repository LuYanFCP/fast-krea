#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fk {

struct Qwen3VisionOutput {
    int num_merged_tokens = 0; // (H/32) * (W/32)
    int merged_h = 0;          // H / 32
    int merged_w = 0;          // W / 32
    int out_dim = 4096;
    std::vector<uint16_t> pooler_bf16;               // [num_merged_tokens, 4096] BF16
    std::vector<std::vector<uint16_t>> deepstack_bf16; // 3 x [num_merged_tokens, 4096] BF16 (depths 8, 16, 24)
    double encode_ms = 0.0;
};

// Standalone C++/CUDA Qwen3-VL-8B Vision Encoder (model.visual.*):
// - 27 ViT blocks (dim=1152, 16 heads x 72, mlp=4304 GELU-tanh, axial 2D RoPE)
// - Bilinear 48x48 pos_embed interpolation (align_corners=True)
// - Main patch merger + 3 DeepStack mergers (at blocks 8, 16, 24)
// - Loads ~1.1 GiB VRAM and unloads completely before the 36-layer 8B LLM runs.
class Qwen3VLVisionEncoder {
public:
    Qwen3VLVisionEncoder();
    ~Qwen3VLVisionEncoder();

    Qwen3VLVisionEncoder(const Qwen3VLVisionEncoder&) = delete;
    Qwen3VLVisionEncoder& operator=(const Qwen3VLVisionEncoder&) = delete;

    bool load(const std::string& safetensors_path, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept;
    size_t weight_vram_bytes() const noexcept;

    // Encode an RGB8 image (width & height divisible by 32) -> merged visual tokens + 3 DeepStack feature sets.
    bool encode_rgb_u8(
        const uint8_t* rgb_u8,
        int width,
        int height,
        Qwen3VisionOutput& out,
        std::string* err_out = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fk
