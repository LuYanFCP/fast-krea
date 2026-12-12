#include "fk/png_writer.h"
#include "fk/qwen_vae.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

bool verify_png_file(const std::string& path, int expected_w, int expected_h, std::string* err_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_out) *err_out = "Failed to open PNG file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 57) {
        if (err_out) *err_out = "PNG file too small";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (err_out) *err_out = "Failed to read PNG file";
        return false;
    }

    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    for (int i = 0; i < 8; ++i) {
        if (buf[i] != kSig[i]) {
            if (err_out) *err_out = "Invalid PNG signature";
            return false;
        }
    }

    // IHDR must be first chunk at offset 8
    const uint32_t ihdr_len = read_be32(buf.data() + 8);
    if (ihdr_len != 13 || std::memcmp(buf.data() + 12, "IHDR", 4) != 0) {
        if (err_out) *err_out = "Invalid IHDR chunk";
        return false;
    }
    const int w = static_cast<int>(read_be32(buf.data() + 16));
    const int h = static_cast<int>(read_be32(buf.data() + 20));
    const uint8_t bit_depth = buf[24];
    const uint8_t color_type = buf[25];
    if (w != expected_w || h != expected_h || bit_depth != 8 || color_type != 2) {
        if (err_out) {
            *err_out = "Unexpected IHDR params: " + std::to_string(w) + "x" + std::to_string(h) +
                       " depth=" + std::to_string(bit_depth) + " type=" + std::to_string(color_type);
        }
        return false;
    }

    // Walk chunks to verify IDAT + IEND framing
    size_t pos = 8;
    bool saw_idat = false;
    bool saw_iend = false;
    while (pos + 12 <= buf.size()) {
        const uint32_t clen = read_be32(buf.data() + pos);
        const char* ctype = reinterpret_cast<const char*>(buf.data() + pos + 4);
        if (pos + 12 + clen > buf.size()) {
            if (err_out) *err_out = "Truncated PNG chunk";
            return false;
        }
        if (std::memcmp(ctype, "IDAT", 4) == 0) saw_idat = true;
        if (std::memcmp(ctype, "IEND", 4) == 0) {
            saw_iend = true;
            pos += 12 + clen;
            break;
        }
        pos += 12 + clen;
    }
    if (!saw_idat || !saw_iend || pos != buf.size()) {
        if (err_out) *err_out = "Missing IDAT/IEND or trailing garbage";
        return false;
    }
    return true;
}

// Generate a smooth structured synthetic latent [16, H, W] (simulating a realistic denoised latent).
std::vector<float> make_synthetic_latent(int h_lat, int w_lat) {
    std::vector<float> lat(16ULL * static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat));
    const size_t hw = static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
    for (int c = 0; c < 16; ++c) {
        const float freq_y = 0.08f + 0.02f * static_cast<float>(c % 5);
        const float freq_x = 0.07f + 0.025f * static_cast<float>((c * 3) % 5);
        const float phase = 0.7f * static_cast<float>(c);
        for (int y = 0; y < h_lat; ++y) {
            for (int x = 0; x < w_lat; ++x) {
                const float v =
                    0.55f * std::sin(static_cast<float>(y) * freq_y + phase) *
                        std::cos(static_cast<float>(x) * freq_x - phase * 0.5f) +
                    0.25f * std::cos(static_cast<float>(x + y) * 0.05f + phase);
                lat[static_cast<size_t>(c) * hw + static_cast<size_t>(y) * static_cast<size_t>(w_lat) +
                    static_cast<size_t>(x)] = v;
            }
        }
    }
    return lat;
}

struct DiffMetrics {
    float max_abs_diff = 0.0f;
    float mean_abs_diff = 0.0f;
    float rmse = 0.0f;
    double cos_sim = 0.0;
    size_t nan_count_a = 0;
    size_t nan_count_b = 0;
};

DiffMetrics compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffMetrics m;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float va = a[i];
        const float vb = b[i];
        if (!std::isfinite(va)) {
            ++m.nan_count_a;
            continue;
        }
        if (!std::isfinite(vb)) {
            ++m.nan_count_b;
            continue;
        }
        const float d = std::fabs(va - vb);
        if (d > m.max_abs_diff) m.max_abs_diff = d;
        sum_abs += d;
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
        dot += static_cast<double>(va) * static_cast<double>(vb);
        norm_a += static_cast<double>(va) * static_cast<double>(va);
        norm_b += static_cast<double>(vb) * static_cast<double>(vb);
    }
    const double n = static_cast<double>(a.size());
    m.mean_abs_diff = static_cast<float>(sum_abs / n);
    m.rmse = static_cast<float>(std::sqrt(sum_sq / n));
    m.cos_sim = (norm_a > 0.0 && norm_b > 0.0) ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_b))) : 0.0;
    return m;
}

void print_f32_stats(const char* label, const std::vector<float>& v) {
    float vmin = 1e30f, vmax = -1e30f;
    double vsum = 0.0;
    size_t nans = 0;
    for (float x : v) {
        if (!std::isfinite(x)) {
            ++nans;
            continue;
        }
        if (x < vmin) vmin = x;
        if (x > vmax) vmax = x;
        vsum += x;
    }
    std::printf(
        "  %s: count=%zu, min=%.4f, max=%.4f, mean=%.4f, non_finite=%zu\n",
        label,
        v.size(),
        vmin,
        vmax,
        static_cast<float>(vsum / static_cast<double>(v.size())),
        nans);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: No CUDA device available\n");
        return 1;
    }
    std::printf("GPU: %s (SM %d.%d, %.2f GiB VRAM)\n",
                prop.name,
                prop.major,
                prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    size_t free_before_load = 0, total_mem = 0;
    cudaMemGetInfo(&free_before_load, &total_mem);

    // -------------------------------------------------------------------------
    // 1. Load real qwen_image_vae.safetensors and verify RMSNorm gamma stats
    // -------------------------------------------------------------------------
    const std::string vae_path = "models/vae/qwen_image_vae.safetensors";
    fk::QwenImageVaeDecoder vae;
    std::string err;

    auto t_load0 = std::chrono::high_resolution_clock::now();
    if (!vae.load(vae_path, &err)) {
        std::fprintf(stderr, "FAIL: vae.load(%s): %s\n", vae_path.c_str(), err.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::high_resolution_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    std::printf("\n[1] Loaded %s in %.2f ms (weight VRAM = %.2f MiB, %zu gamma tensors)\n",
                vae_path.c_str(),
                load_ms,
                static_cast<double>(vae.weight_vram_bytes()) / (1024.0 * 1024.0),
                vae.gamma_stats().size());

    float global_gmin = 1e30f, global_gmax = -1e30f;
    double global_gsum = 0.0;
    size_t global_gcnt = 0;
    for (const auto& gs : vae.gamma_stats()) {
        global_gmin = std::min(global_gmin, gs.min_val);
        global_gmax = std::max(global_gmax, gs.max_val);
        global_gsum += static_cast<double>(gs.mean_val) * gs.count;
        global_gcnt += static_cast<size_t>(gs.count);
        if (gs.name == "decoder.middle.0.residual.0.gamma" ||
            gs.name == "decoder.middle.1.norm.gamma" ||
            gs.name == "decoder.upsamples.0.residual.0.gamma" ||
            gs.name == "decoder.head.0.gamma") {
            std::printf("  %-38s (n=%3d): min=%+.4f max=%+.4f mean=%+.4f\n",
                        gs.name.c_str(),
                        gs.count,
                        gs.min_val,
                        gs.max_val,
                        gs.mean_val);
        }
    }
    const float global_gmean = static_cast<float>(global_gsum / static_cast<double>(global_gcnt));
    std::printf("  ALL %zu gamma tensors (total %zu elems): min=%+.4f max=%+.4f mean=%+.4f\n",
                vae.gamma_stats().size(),
                global_gcnt,
                global_gmin,
                global_gmax,
                global_gmean);

    // -------------------------------------------------------------------------
    // 2. Tiled vs Untiled consistency on 64x64 latent (512x512 RGB image)
    // -------------------------------------------------------------------------
    std::printf("\n[2] Tiled vs Untiled consistency test (64x64 latent -> 512x512 RGB)\n");
    {
        constexpr int h_lat = 64, w_lat = 64;
        constexpr int h_img = h_lat * 8, w_img = w_lat * 8;
        const auto h_lat_buf = make_synthetic_latent(h_lat, w_lat);

        float* d_lat = nullptr;
        float* d_rgb_untiled = nullptr;
        float* d_rgb_tiled8 = nullptr;
        float* d_rgb_tiled16 = nullptr;
        cudaMalloc(&d_lat, h_lat_buf.size() * sizeof(float));
        cudaMalloc(&d_rgb_untiled, static_cast<size_t>(h_img) * w_img * 3 * sizeof(float));
        cudaMalloc(&d_rgb_tiled8, static_cast<size_t>(h_img) * w_img * 3 * sizeof(float));
        cudaMalloc(&d_rgb_tiled16, static_cast<size_t>(h_img) * w_img * 3 * sizeof(float));
        cudaMemcpy(d_lat, h_lat_buf.data(), h_lat_buf.size() * sizeof(float), cudaMemcpyHostToDevice);

        fk::QwenVaeDecodeConfig cfg_untiled;
        cfg_untiled.enable_tiling = false;
        // Warmup cuBLAS & CUDA kernels before timing
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb_untiled, cfg_untiled, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: untiled 64x64 warmup: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();

        fk::QwenVaeDecodeStats st_untiled;
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb_untiled, cfg_untiled, &st_untiled, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: untiled 64x64 decode: %s\n", err.c_str());
            return 1;
        }

        fk::QwenVaeDecodeConfig cfg_tiled8;
        cfg_tiled8.enable_tiling = true;
        cfg_tiled8.tile_size = 40;
        cfg_tiled8.tile_overlap = 8;
        fk::QwenVaeDecodeStats st_tiled8;
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb_tiled8, cfg_tiled8, &st_tiled8, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: tiled(40,8) 64x64 decode: %s\n", err.c_str());
            return 1;
        }

        fk::QwenVaeDecodeConfig cfg_tiled16;
        cfg_tiled16.enable_tiling = true;
        cfg_tiled16.tile_size = 40;
        cfg_tiled16.tile_overlap = 16;
        fk::QwenVaeDecodeStats st_tiled16;
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb_tiled16, cfg_tiled16, &st_tiled16, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: tiled(40,16) 64x64 decode: %s\n", err.c_str());
            return 1;
        }

        std::vector<float> h_untiled(static_cast<size_t>(h_img) * w_img * 3);
        std::vector<float> h_tiled8(static_cast<size_t>(h_img) * w_img * 3);
        std::vector<float> h_tiled16(static_cast<size_t>(h_img) * w_img * 3);
        cudaMemcpy(h_untiled.data(), d_rgb_untiled, h_untiled.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_tiled8.data(), d_rgb_tiled8, h_tiled8.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_tiled16.data(), d_rgb_tiled16, h_tiled16.size() * sizeof(float), cudaMemcpyDeviceToHost);

        print_f32_stats("untiled 512x512", h_untiled);
        auto m8 = compare_f32(h_untiled, h_tiled8);
        auto m16 = compare_f32(h_untiled, h_tiled16);
        std::printf("  Untiled vs Tiled(tile=40, ov=8,  %dx%d tiles): max_diff=%.5f mean_diff=%.6f rmse=%.6f cos_sim=%.7f (nans=%zu,%zu) [%.2f ms vs %.2f ms]\n",
                    st_tiled8.num_tiles_y, st_tiled8.num_tiles_x,
                    m8.max_abs_diff, m8.mean_abs_diff, m8.rmse, m8.cos_sim,
                    m8.nan_count_a, m8.nan_count_b, st_untiled.total_ms, st_tiled8.total_ms);
        std::printf("  Untiled vs Tiled(tile=40, ov=16, %dx%d tiles): max_diff=%.5f mean_diff=%.6f rmse=%.6f cos_sim=%.7f (nans=%zu,%zu) [%.2f ms vs %.2f ms]\n",
                    st_tiled16.num_tiles_y, st_tiled16.num_tiles_x,
                    m16.max_abs_diff, m16.mean_abs_diff, m16.rmse, m16.cos_sim,
                    m16.nan_count_a, m16.nan_count_b, st_untiled.total_ms, st_tiled16.total_ms);

        // Also test BF16 device input parity
        std::vector<__nv_bfloat16> h_lat_bf16(h_lat_buf.size());
        for (size_t i = 0; i < h_lat_buf.size(); ++i) {
            h_lat_bf16[i] = __float2bfloat16(h_lat_buf[i]);
        }
        __nv_bfloat16* d_lat_bf16 = nullptr;
        cudaMalloc(&d_lat_bf16, h_lat_bf16.size() * sizeof(__nv_bfloat16));
        cudaMemcpy(d_lat_bf16, h_lat_bf16.data(), h_lat_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        if (!vae.decode_bf16_to_device_rgb_f32(d_lat_bf16, h_lat, w_lat, d_rgb_tiled8, cfg_untiled, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: bf16 device input decode: %s\n", err.c_str());
            return 1;
        }
        cudaMemcpy(h_tiled8.data(), d_rgb_tiled8, h_tiled8.size() * sizeof(float), cudaMemcpyDeviceToHost);
        auto m_bf16 = compare_f32(h_untiled, h_tiled8);
        std::printf("  FP32 vs BF16 latent input parity: max_diff=%.5f rmse=%.6f cos_sim=%.7f\n",
                    m_bf16.max_abs_diff, m_bf16.rmse, m_bf16.cos_sim);

        cudaFree(d_lat_bf16);
        cudaFree(d_lat);
        cudaFree(d_rgb_untiled);
        cudaFree(d_rgb_tiled8);
        cudaFree(d_rgb_tiled16);

        if (m8.nan_count_a > 0 || m8.nan_count_b > 0 || m8.cos_sim < 0.995) {
            std::fprintf(stderr, "FAIL: Tiled vs untiled consistency below threshold!\n");
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Benchmark 16x128x128 -> 1024x1024 RGB PNG (Tiled & Untiled)
    // -------------------------------------------------------------------------
    std::printf("\n[3] 1024x1024 Benchmark (16x128x128 latent -> build/test_vae_out.png)\n");
    {
        constexpr int h_lat = 128, w_lat = 128;
        constexpr int h_img = h_lat * 8, w_img = w_lat * 8;
        const auto h_lat_buf = make_synthetic_latent(h_lat, w_lat);

        float* d_lat = nullptr;
        float* d_rgb = nullptr;
        cudaMalloc(&d_lat, h_lat_buf.size() * sizeof(float));
        cudaMalloc(&d_rgb, static_cast<size_t>(h_img) * w_img * 3 * sizeof(float));
        cudaMemcpy(d_lat, h_lat_buf.data(), h_lat_buf.size() * sizeof(float), cudaMemcpyHostToDevice);

        // 3a. Tiled (tile_size=64, overlap=8)
        fk::QwenVaeDecodeConfig cfg_tiled;
        cfg_tiled.enable_tiling = true;
        cfg_tiled.tile_size = 64;
        cfg_tiled.tile_overlap = 8;

        // Warmup
        fk::QwenVaeDecodeStats st_warm;
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb, cfg_tiled, &st_warm, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: 1024x1024 tiled warmup: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();

        size_t free_after_tiled = 0;
        cudaMemGetInfo(&free_after_tiled, &total_mem);

        constexpr int kIters = 3;
        double sum_total = 0.0, sum_mid = 0.0, sum_up = 0.0, sum_wall = 0.0;
        fk::QwenVaeDecodeStats st_last;
        for (int i = 0; i < kIters; ++i) {
            auto w0 = std::chrono::high_resolution_clock::now();
            if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb, cfg_tiled, &st_last, nullptr, &err)) {
                std::fprintf(stderr, "FAIL: 1024x1024 tiled bench: %s\n", err.c_str());
                return 1;
            }
            cudaDeviceSynchronize();
            auto w1 = std::chrono::high_resolution_clock::now();
            sum_total += st_last.total_ms;
            sum_mid += st_last.middle_ms;
            sum_up += st_last.upsample_ms;
            sum_wall += std::chrono::duration<double, std::milli>(w1 - w0).count();
        }

        std::printf("  Tiled (tile=64, ov=8, %dx%d tiles) avg over %d runs:\n",
                    st_last.num_tiles_y, st_last.num_tiles_x, kIters);
        std::printf("    GPU total = %.2f ms (middle=%.2f ms, upsample=%.2f ms), wall = %.2f ms\n",
                    sum_total / kIters, sum_mid / kIters, sum_up / kIters, sum_wall / kIters);
        std::printf("    VRAM: weights=%.2f MiB, workspace=%.2f MiB, tracked_peak=%.2f MiB, cudaMemDelta=%.2f MiB\n",
                    static_cast<double>(st_last.weight_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st_last.workspace_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st_last.peak_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(free_before_load - free_after_tiled) / (1024.0 * 1024.0));

        std::vector<float> h_rgb_tiled(static_cast<size_t>(h_img) * w_img * 3);
        cudaMemcpy(h_rgb_tiled.data(), d_rgb, h_rgb_tiled.size() * sizeof(float), cudaMemcpyDeviceToHost);
        print_f32_stats("1024x1024 tiled RGB f32", h_rgb_tiled);

        // 3b. Untiled 1024x1024 comparison
        fk::QwenVaeDecodeConfig cfg_untiled;
        cfg_untiled.enable_tiling = false;
        fk::QwenVaeDecodeStats st_untiled;
        auto w0 = std::chrono::high_resolution_clock::now();
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb, cfg_untiled, &st_untiled, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: 1024x1024 untiled: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();
        auto w1 = std::chrono::high_resolution_clock::now();
        const double untiled_wall = std::chrono::duration<double, std::milli>(w1 - w0).count();

        std::vector<float> h_rgb_untiled(static_cast<size_t>(h_img) * w_img * 3);
        cudaMemcpy(h_rgb_untiled.data(), d_rgb, h_rgb_untiled.size() * sizeof(float), cudaMemcpyDeviceToHost);
        auto m1024 = compare_f32(h_rgb_untiled, h_rgb_tiled);
        std::printf("  Untiled 1024x1024: GPU total=%.2f ms (middle=%.2f ms, upsample=%.2f ms), wall=%.2f ms, peak=%.2f MiB\n",
                    st_untiled.total_ms, st_untiled.middle_ms, st_untiled.upsample_ms, untiled_wall,
                    static_cast<double>(st_untiled.peak_vram_bytes) / (1024.0 * 1024.0));
        std::printf("  1024x1024 Untiled vs Tiled(64,8): max_diff=%.5f mean_diff=%.6f rmse=%.6f cos_sim=%.7f\n",
                    m1024.max_abs_diff, m1024.mean_abs_diff, m1024.rmse, m1024.cos_sim);

        cudaFree(d_lat);
        cudaFree(d_rgb);

        // 3c. End-to-end decode_to_png -> build/test_vae_out.png
        const std::string png_path = "build/test_vae_out.png";
        auto p0 = std::chrono::high_resolution_clock::now();
        fk::QwenVaeDecodeStats st_png;
        if (!vae.decode_to_png(h_lat_buf.data(), h_lat, w_lat, png_path, cfg_tiled, &st_png, &err)) {
            std::fprintf(stderr, "FAIL: decode_to_png: %s\n", err.c_str());
            return 1;
        }
        auto p1 = std::chrono::high_resolution_clock::now();
        const double e2e_png_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

        if (!verify_png_file(png_path, w_img, h_img, &err)) {
            std::fprintf(stderr, "FAIL: verify_png_file: %s\n", err.c_str());
            return 1;
        }
        std::ifstream ifs(png_path, std::ios::binary | std::ios::ate);
        std::printf("  Wrote & verified %s (%dx%d 8-bit RGB PNG, %lld bytes, e2e=%.2f ms)\n",
                    png_path.c_str(), w_img, h_img, static_cast<long long>(ifs.tellg()), e2e_png_ms);

        if (m1024.nan_count_a > 0 || m1024.nan_count_b > 0 || m1024.cos_sim < 0.995) {
            std::fprintf(stderr, "FAIL: 1024x1024 tiled vs untiled check failed!\n");
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // 4. 2048x2048 VRAM Budget Stress Check (16x256x256 latent -> 2048x2048)
    // -------------------------------------------------------------------------
    std::printf("\n[4] 2048x2048 Tiled VRAM Budget Check (16x256x256 latent)\n");
    {
        constexpr int h_lat = 256, w_lat = 256;
        constexpr int h_img = h_lat * 8, w_img = w_lat * 8;
        const auto h_lat_buf = make_synthetic_latent(h_lat, w_lat);

        float* d_lat = nullptr;
        float* d_rgb = nullptr;
        cudaMalloc(&d_lat, h_lat_buf.size() * sizeof(float));
        cudaMalloc(&d_rgb, static_cast<size_t>(h_img) * w_img * 3 * sizeof(float));
        cudaMemcpy(d_lat, h_lat_buf.data(), h_lat_buf.size() * sizeof(float), cudaMemcpyHostToDevice);

        fk::QwenVaeDecodeConfig cfg_2k;
        cfg_2k.enable_tiling = true;
        cfg_2k.tile_size = 64;
        cfg_2k.tile_overlap = 8;

        fk::QwenVaeDecodeStats st_2k;
        if (!vae.decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb, cfg_2k, &st_2k, nullptr, &err)) {
            std::fprintf(stderr, "FAIL: 2048x2048 tiled decode: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();
        std::printf("  2048x2048 Tiled (%dx%d tiles): GPU total=%.2f ms (middle=%.2f ms, upsample=%.2f ms), peak_vram=%.2f MiB\n",
                    st_2k.num_tiles_y, st_2k.num_tiles_x,
                    st_2k.total_ms, st_2k.middle_ms, st_2k.upsample_ms,
                    static_cast<double>(st_2k.peak_vram_bytes) / (1024.0 * 1024.0));

        cudaFree(d_lat);
        cudaFree(d_rgb);

        if (st_2k.peak_vram_bytes > 1024ULL * 1024ULL * 1024ULL) {
            std::fprintf(stderr, "FAIL: 2048x2048 peak VRAM exceeded 1 GiB!\n");
            return 1;
        }
    }

    std::printf("\nALL VAE & PNG TESTS PASSED!\n");
    return 0;
}
