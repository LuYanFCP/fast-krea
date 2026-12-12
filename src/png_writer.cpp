#include "fk/png_writer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <vector>

namespace fk {
namespace {

const std::array<uint32_t, 256>& crc32_table() noexcept {
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                if (c & 1U) {
                    c = 0xEDB88320U ^ (c >> 1);
                } else {
                    c >>= 1;
                }
            }
            t[n] = c;
        }
        return t;
    }();
    return table;
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    const auto& table = crc32_table();
    uint32_t c = crc ^ 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

void append_le16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
}

void append_chunk(
    std::vector<uint8_t>& out,
    const char type[4],
    const uint8_t* data,
    size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const size_t type_pos = out.size();
    out.push_back(static_cast<uint8_t>(type[0]));
    out.push_back(static_cast<uint8_t>(type[1]));
    out.push_back(static_cast<uint8_t>(type[2]));
    out.push_back(static_cast<uint8_t>(type[3]));
    if (len > 0 && data != nullptr) {
        out.insert(out.end(), data, data + len);
    }
    const uint32_t crc = crc32_update(0U, out.data() + type_pos, 4 + len);
    append_be32(out, crc);
}

struct Adler32 {
    static constexpr uint32_t kMod = 65521U;
    uint32_t s1 = 1U;
    uint32_t s2 = 0U;

    void update(const uint8_t* data, size_t len) noexcept {
        // Process in chunks of <= 5552 bytes to defer modulo without 32-bit overflow.
        size_t offset = 0;
        while (offset < len) {
            const size_t chunk = std::min<size_t>(len - offset, 5552U);
            for (size_t i = 0; i < chunk; ++i) {
                s1 += data[offset + i];
                s2 += s1;
            }
            s1 %= kMod;
            s2 %= kMod;
            offset += chunk;
        }
    }

    uint32_t digest() const noexcept {
        return (s2 << 16) | s1;
    }
};

} // namespace

bool write_png(
    const std::string& path,
    int width,
    int height,
    int channels,
    const uint8_t* pixels,
    std::string* err_out) {
    if (width <= 0 || height <= 0) {
        if (err_out) *err_out = "write_png: invalid dimensions";
        return false;
    }
    if (channels != 3 && channels != 4) {
        if (err_out) *err_out = "write_png: channels must be 3 (RGB) or 4 (RGBA)";
        return false;
    }
    if (pixels == nullptr) {
        if (err_out) *err_out = "write_png: null pixel buffer";
        return false;
    }

    const size_t row_bytes = static_cast<size_t>(width) * static_cast<size_t>(channels);
    const size_t scanline_bytes = 1U + row_bytes;
    const size_t raw_size = static_cast<size_t>(height) * scanline_bytes;

    // Build unfiltered PNG scanlines (filter type 0x00 per row) and compute Adler-32.
    std::vector<uint8_t> raw;
    raw.resize(raw_size);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * scanline_bytes;
        dst[0] = 0x00; // Filter type 0: None
        const uint8_t* src = pixels + static_cast<size_t>(y) * row_bytes;
        std::copy(src, src + row_bytes, dst + 1);
    }

    Adler32 adler;
    adler.update(raw.data(), raw.size());

    // Build zlib stream using RFC 1951 uncompressed (stored) DEFLATE blocks (max 65535 bytes each).
    constexpr size_t kMaxBlock = 65535U;
    const size_t num_blocks = std::max<size_t>(1U, (raw.size() + kMaxBlock - 1U) / kMaxBlock);
    std::vector<uint8_t> zlib_stream;
    zlib_stream.reserve(2U + raw.size() + num_blocks * 5U + 4U);

    // Zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (FCHECK=1 -> (0x7801 % 31 == 0)).
    zlib_stream.push_back(0x78);
    zlib_stream.push_back(0x01);

    size_t pos = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const size_t remaining = raw.size() - pos;
        const uint16_t block_len = static_cast<uint16_t>(std::min<size_t>(remaining, kMaxBlock));
        const bool is_final = (b + 1 == num_blocks);
        zlib_stream.push_back(is_final ? 0x01 : 0x00); // BFINAL | BTYPE=00 (stored)
        append_le16(zlib_stream, block_len);
        append_le16(zlib_stream, static_cast<uint16_t>(~block_len));
        if (block_len > 0) {
            zlib_stream.insert(zlib_stream.end(), raw.data() + pos, raw.data() + pos + block_len);
            pos += block_len;
        }
    }
    append_be32(zlib_stream, adler.digest());

    // Assemble complete PNG byte buffer.
    std::vector<uint8_t> png;
    png.reserve(8U + 25U + 12U + zlib_stream.size() + 12U);

    // 8-byte PNG signature.
    static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    png.insert(png.end(), kPngSig, kPngSig + 8);

    // IHDR chunk (13 bytes).
    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    append_be32(ihdr, static_cast<uint32_t>(width));
    append_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);                                  // bit depth
    ihdr.push_back(channels == 3 ? 2 : 6);              // color type: 2=Truecolor, 6=Truecolor+Alpha
    ihdr.push_back(0);                                  // compression method (deflate)
    ihdr.push_back(0);                                  // filter method (adaptive)
    ihdr.push_back(0);                                  // interlace method (none)
    append_chunk(png, "IHDR", ihdr.data(), ihdr.size());

    // IDAT chunk.
    append_chunk(png, "IDAT", zlib_stream.data(), zlib_stream.size());

    // IEND chunk.
    append_chunk(png, "IEND", nullptr, 0);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "write_png: failed to open output file: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!ofs) {
        if (err_out) *err_out = "write_png: failed to write PNG data to: " + path;
        return false;
    }
    return true;
}

} // namespace fk
