#include "fk/image_io.h"
#include "fk/png_writer.h"
#include "fk/qwen21_vae.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

} // namespace

int main() {
    const std::string vae_path = "models/qwen_image_2.1_turbo/vae/diffusion_pytorch_model.safetensors";
    if (!std::filesystem::exists(vae_path)) {
        std::printf("[SKIP] %s not found\n", vae_path.c_str());
        return 0;
    }

    std::string img_path = "build/qwen21_dafeiyu_1024_fixed.png";
    if (!std::filesystem::exists(img_path)) img_path = "qwen21_test_1024.png";
    if (!std::filesystem::exists(img_path)) {
        std::printf("[SKIP] No test PNG found for roundtrip\n");
        return 0;
    }

    std::string err;
    int w = 0, h = 0;
    std::vector<uint8_t> src_rgba;
    if (!fk::load_image_rgba(img_path, w, h, src_rgba, &err)) {
        std::fprintf(stderr, "[FAIL] load_image_rgba(%s): %s\n", img_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded %s (%dx%d RGBA)\n", img_path.c_str(), w, h);

    fk::Qwen21VaeEncoder enc;
    if (!enc.load(vae_path, &err)) {
        std::fprintf(stderr, "[FAIL] Qwen21VaeEncoder::load: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> latent;
    fk::Qwen21VaeEncodeStats estats{};
    if (!enc.encode_rgba_u8(src_rgba.data(), w, h, latent, true, &estats, &err)) {
        std::fprintf(stderr, "[FAIL] encode_rgba_u8: %s\n", err.c_str());
        return 1;
    }
    enc.unload();

    size_t nan_cnt = 0;
    double l_sq = 0.0;
    for (float v : latent) {
        if (!std::isfinite(v)) ++nan_cnt;
        else l_sq += static_cast<double>(v) * v;
    }
    std::printf("[PASS] Encoded %dx%d -> [64, %d, %d] in %.1f ms (weights=%.1f MiB, nan=%zu, rms=%.4f)\n",
        w, h, h / 16, w / 16, estats.total_ms,
        static_cast<double>(estats.weight_vram_bytes) / (1024.0 * 1024.0),
        nan_cnt, std::sqrt(l_sq / static_cast<double>(latent.size())));
    if (!check(nan_cnt == 0, "Zero NaN in encoded latent")) return 1;

    fk::Qwen21VaeDecoder dec;
    if (!dec.load(vae_path, &err)) {
        std::fprintf(stderr, "[FAIL] Qwen21VaeDecoder::load: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> recon_rgba;
    fk::Qwen21VaeDecodeStats dstats{};
    if (!dec.decode_to_rgba_u8(latent.data(), h / 16, w / 16, recon_rgba, {}, &dstats, &err)) {
        std::fprintf(stderr, "[FAIL] decode_to_rgba_u8: %s\n", err.c_str());
        return 1;
    }
    dec.unload();

    // Compute RGB PSNR and cosine similarity
    double mse = 0.0, dot = 0.0, n_a = 0.0, n_b = 0.0;
    const size_t num_pix = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < num_pix; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double a = static_cast<double>(src_rgba[i * 4 + c]);
            const double b = static_cast<double>(recon_rgba[i * 4 + c]);
            const double d = a - b;
            mse += d * d;
            dot += a * b;
            n_a += a * a;
            n_b += b * b;
        }
    }
    mse /= static_cast<double>(num_pix * 3ULL);
    const double psnr = (mse > 0.0) ? (10.0 * std::log10(255.0 * 255.0 / mse)) : 99.0;
    const double cos_sim = dot / (std::sqrt(n_a) * std::sqrt(n_b) + 1e-12);
    std::printf("[PASS] Roundtrip encode->decode: decode=%.1f ms, PSNR=%.2f dB, cos_sim=%.6f\n",
        dstats.total_ms, psnr, cos_sim);

    fk::write_png("qwen21_vae_roundtrip.png", w, h, 4, recon_rgba.data(), nullptr);
    if (!check(psnr > 26.0, "Roundtrip PSNR > 26 dB")) return 1;
    if (!check(cos_sim > 0.99, "Roundtrip cosine similarity > 0.99")) return 1;
    return 0;
}
