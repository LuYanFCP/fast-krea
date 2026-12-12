#pragma once

#include <cstdint>
#include <string>

namespace fk {

// Zero-dependency standards-compliant PNG writer (RFC 2083 + RFC 1950 zlib stored blocks).
// Supports 8-bit RGB (channels == 3) and RGBA (channels == 4), tightly packed row-major.
bool write_png(
    const std::string& path,
    int width,
    int height,
    int channels,
    const uint8_t* pixels,
    std::string* err_out = nullptr);

inline bool write_png_rgb(
    const std::string& path,
    int width,
    int height,
    const uint8_t* rgb,
    std::string* err_out = nullptr) {
    return write_png(path, width, height, 3, rgb, err_out);
}

} // namespace fk
