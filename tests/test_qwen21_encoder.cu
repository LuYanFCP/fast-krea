#include "fk/qwen3_encoder.h"
#include "fk/qwen3_tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
    const std::string proc_dir = "models/qwen_image_2.1_turbo/processor";
    const std::string te_path = "models/qwen_image_2.1_turbo/text_encoder/model.safetensors";

    if (!std::filesystem::exists(proc_dir) || !std::filesystem::exists(te_path)) {
        std::printf("[SKIP] Qwen-Image-2.1-Turbo processor/text_encoder not found\n");
        return 0;
    }

    std::string err;
    fk::Qwen3Tokenizer tok;
    if (!tok.load(proc_dir, &err)) {
        std::fprintf(stderr, "[FAIL] Qwen3Tokenizer::load(%s): %s\n", proc_dir.c_str(), err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded processor/tokenizer.json: vocab=%zu, merges=%zu, added=%zu\n",
        tok.vocab_size(), tok.num_merges(), tok.num_added_tokens());

    int drop_prefix = 0;
    const std::string prompt = "A capybara wearing a wizard hat, oil painting";
    const auto ids = tok.encode_qwen21_t2i_prompt(prompt, &drop_prefix);
    std::printf("[INFO] Qwen-Image-2.1 T2I prompt: total_tokens=%zu, drop_prefix=%d, output_tokens=%zu\n",
        ids.size(), drop_prefix, ids.size() - static_cast<size_t>(drop_prefix));
    if (!check(drop_prefix > 5 && drop_prefix < 25, "drop_prefix in expected range")) return 1;
    if (!check(ids.front() == fk::Qwen3Tokenizer::kImStartId, "Prompt starts with <|im_start|>")) return 1;

    fk::Qwen3TextEncoder enc;
    if (!enc.load(te_path, 512, &err, fk::Qwen3OutputMode::LastLayerPreNorm)) {
        std::fprintf(stderr, "[FAIL] Qwen3TextEncoder::load: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded Qwen3-VL-8B BF16 in %.1f ms: hidden=%d, inter=%d, layers=%d, "
                "weights=%.2f GiB, workspace=%.1f MiB, cpu_embed=%.2f GiB\n",
        enc.last_load_ms(),
        enc.config().hidden_size,
        enc.config().intermediate_size,
        enc.config().num_layers_run,
        static_cast<double>(enc.weight_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(enc.workspace_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(enc.cpu_embed_bytes()) / (1024.0 * 1024.0 * 1024.0));

    const size_t out_bytes = enc.output_bytes(static_cast<int>(ids.size()), drop_prefix);
    void* d_out = nullptr;
    if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] cudaMalloc out_bytes=%zu\n", out_bytes);
        return 1;
    }

    fk::TextEncodeResult res{};
    if (!enc.encode_tokens(ids, d_out, drop_prefix, nullptr, &res, &err)) {
        std::fprintf(stderr, "[FAIL] encode_tokens: %s\n", err.c_str());
        cudaFree(d_out);
        return 1;
    }

    std::vector<__nv_bfloat16> h_out(out_bytes / sizeof(__nv_bfloat16));
    cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    size_t nan_cnt = 0;
    double sum_sq = 0.0;
    float max_abs = 0.0f;
    for (const auto& v : h_out) {
        const float f = __bfloat162float(v);
        if (!std::isfinite(f)) {
            ++nan_cnt;
        } else {
            sum_sq += static_cast<double>(f) * static_cast<double>(f);
            max_abs = std::max(max_abs, std::fabs(f));
        }
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(h_out.size()));
    std::printf("[PASS] Qwen3-VL-8B prefill: in=%d, out=%d, dim=%d, layers_out=%d, time=%.2f ms, "
                "nan=%zu, rms=%.4f, max_abs=%.4f\n",
        res.num_input_tokens, res.num_output_tokens, res.hidden_size, res.num_tapped_layers,
        res.prefill_ms, nan_cnt, rms, max_abs);

    if (!check(nan_cnt == 0, "Zero NaN/Inf in Qwen3-VL-8B output")) return 1;
    if (!check(rms > 0.1 && rms < 100.0, "Output RMS in sane range")) return 1;

    enc.unload();
    return 0;
}
