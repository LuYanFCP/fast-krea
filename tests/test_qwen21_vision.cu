#include "fk/image_io.h"
#include "fk/qwen3_encoder.h"
#include "fk/qwen3_tokenizer.h"
#include "fk/qwen3_vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

int main() {
    const std::string te_path = "models/qwen_image_2.1_turbo/text_encoder/model.safetensors";
    const std::string proc_dir = "models/qwen_image_2.1_turbo/processor";
    std::string img_path = "build/qwen21_dafeiyu_1024_fixed.png";
    if (!std::filesystem::exists(img_path)) img_path = "qwen21_test_1024.png";
    if (!std::filesystem::exists(te_path) || !std::filesystem::exists(img_path)) {
        std::printf("[SKIP] Missing model or test image\n");
        return 0;
    }

    std::string err;
    int w = 0, h = 0;
    std::vector<uint8_t> rgba, rgb;
    if (!fk::load_image_rgba(img_path, w, h, rgba, &err)) {
        std::fprintf(stderr, "[FAIL] load_image_rgba: %s\n", err.c_str());
        return 1;
    }
    fk::flatten_rgba_over_white_rgb(rgba.data(), w, h, rgb);

    // 1. Vision encoder (~1.1 GiB) -> unload before LLM!
    fk::Qwen3VLVisionEncoder vis;
    if (!vis.load(te_path, &err)) {
        std::fprintf(stderr, "[FAIL] Qwen3VLVisionEncoder::load: %s\n", err.c_str());
        return 1;
    }
    fk::Qwen3VisionOutput vout;
    if (!vis.encode_rgb_u8(rgb.data(), w, h, vout, &err)) {
        std::fprintf(stderr, "[FAIL] encode_rgb_u8: %s\n", err.c_str());
        return 1;
    }
    vis.unload();

    size_t vnan = 0;
    double vsq = 0.0;
    for (uint16_t b : vout.pooler_bf16) {
        __nv_bfloat16 bv;
        std::memcpy(&bv, &b, 2);
        float f = __bfloat162float(bv);
        if (!std::isfinite(f)) ++vnan;
        else vsq += static_cast<double>(f) * f;
    }
    std::printf("[PASS] Qwen3VLVisionEncoder: %dx%d -> %d merged tokens (%dx%d), %.1f ms, nan=%zu, rms=%.4f\n",
        w, h, vout.num_merged_tokens, vout.merged_h, vout.merged_w,
        vout.encode_ms, vnan, std::sqrt(vsq / static_cast<double>(vout.pooler_bf16.size())));
    if (vnan != 0) return 1;

    // 2. Multimodal Qwen3-VL-8B LLM prefill with 3D Interleaved MRoPE + DeepStack
    fk::Qwen3Tokenizer tok;
    if (!tok.load(proc_dir, &err)) {
        std::fprintf(stderr, "[FAIL] tokenizer: %s\n", err.c_str());
        return 1;
    }
    int drop_prefix = 0;
    std::vector<uint8_t> img_mask;
    auto ids = tok.encode_qwen21_i2i_prompt("Change the background to a sunny beach", {vout.num_merged_tokens}, &drop_prefix, &img_mask);
    std::printf("[INFO] I2I prompt tokens: total=%zu, drop=%d, out=%zu, vis_slots=%d\n",
        ids.size(), drop_prefix, ids.size() - drop_prefix, vout.num_merged_tokens);

    fk::Qwen3TextEncoder enc;
    if (!enc.load(te_path, static_cast<int>(ids.size()) + 64, &err, fk::Qwen3OutputMode::LastLayerPreNorm)) {
        std::fprintf(stderr, "[FAIL] Qwen3TextEncoder::load: %s\n", err.c_str());
        return 1;
    }
    const size_t out_bytes = enc.output_bytes(static_cast<int>(ids.size()), drop_prefix);
    void* d_out = nullptr;
    cudaMalloc(&d_out, out_bytes);
    fk::TextEncodeResult res{};
    if (!enc.encode_tokens_multimodal(ids, {vout}, d_out, drop_prefix, nullptr, &res, &err)) {
        std::fprintf(stderr, "[FAIL] encode_tokens_multimodal: %s\n", err.c_str());
        cudaFree(d_out);
        return 1;
    }
    std::vector<__nv_bfloat16> h_out(out_bytes / 2);
    cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    enc.unload();

    size_t nan_cnt = 0;
    double sq = 0.0;
    for (auto bv : h_out) {
        float f = __bfloat162float(bv);
        if (!std::isfinite(f)) ++nan_cnt;
        else sq += static_cast<double>(f) * f;
    }
    std::printf("[PASS] Qwen3-VL-8B multimodal prefill: in=%d, out=%d, time=%.1f ms, nan=%zu, rms=%.4f\n",
        res.num_input_tokens, res.num_output_tokens, res.prefill_ms, nan_cnt,
        std::sqrt(sq / static_cast<double>(h_out.size())));
    return (nan_cnt == 0) ? 0 : 1;
}
