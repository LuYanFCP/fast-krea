#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fk {

// Zero-dependency image loader (PNG/JPEG/BMP/WebP/TIFF via Windows WIC).
// Always returns tightly packed row-major 8-bit RGBA [height * width * 4].
bool load_image_rgba(
    const std::string& path,
    int& width_out,
    int& height_out,
    std::vector<uint8_t>& rgba_out,
    std::string* err_out = nullptr);

// High-quality bicubic resize for tightly packed 8-bit RGBA images.
bool resize_image_rgba(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& dst_rgba,
    std::string* err_out = nullptr);

// Composite RGBA over solid white (255, 255, 255) -> RGB (used by Qwen3-VL vision encoder).
void flatten_rgba_over_white_rgb(
    const uint8_t* rgba,
    int width,
    int height,
    std::vector<uint8_t>& rgb_out);

// Exact Qwen-Image-2.1 aspect-ratio dimension calculator (multiples of 32):
//   width = round(sqrt(target_area * ratio) / 32) * 32
//   height = round((width / ratio) / 32) * 32
std::pair<int, int> calculate_qwen21_dimensions(int target_area, double ratio);

} // namespace fk
