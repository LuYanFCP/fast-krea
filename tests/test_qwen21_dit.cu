#include "fk/memory.h"
#include "fk/qwen21_dit.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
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
    // 1. Verify Qwen-Image-2.1-Turbo 8-step scheduler
    fk::QwenImage21Scheduler sched;
    auto sigmas = sched.build_sigmas();
    if (!check(sigmas.size() == 9, "Expected 8 sigmas + terminal 0.0")) return 1;
    if (!check(std::fabs(sigmas.front() - 1.0f) < 1e-6f, "First sigma must be 1.0")) return 1;
    if (!check(std::fabs(sigmas.back() - 0.0f) < 1e-6f, "Terminal sigma must be 0.0")) return 1;
    float x[2] = {1.0f, -2.0f};
    const float v[2] = {0.5f, -1.0f};
    fk::QwenImage21Scheduler::euler_step_host(x, v, 2, sigmas[0], sigmas[1]);
    const float expected_dt = sigmas[1] - sigmas[0];
    if (!check(std::fabs(x[0] - (1.0f + expected_dt * 0.5f)) < 1e-6f, "Euler step x[0]")) return 1;
    if (!check(std::fabs(x[1] - (-2.0f + expected_dt * -1.0f)) < 1e-6f, "Euler step x[1]")) return 1;
    std::printf("[PASS] QwenImage21Scheduler (8-step Turbo sigmas + Euler step)\n");

    // 2. Verify 3-axis T2I RoPE position IDs against QwenImage21Rope.forward
    // text_len=5, h_lat=4, w_lat=6 -> h in [-2, -1, 0, 1], w in [-3, -2, -1, 0, 1, 2]
    auto rope = fk::build_qwen21_t2i_rope_ids(5, 4, 6);
    if (!check(rope.frame.size() == 29, "RoPE total seq len")) return 1;
    if (!check(rope.frame[4] == 4 && rope.height[4] == 4 && rope.width[4] == 4, "Text token RoPE pos")) return 1;
    if (!check(rope.frame[5] == 5 && rope.height[5] == -2 && rope.width[5] == -3, "First img token RoPE pos")) return 1;
    if (!check(rope.frame[28] == 5 && rope.height[28] == 1 && rope.width[28] == 2, "Last img token RoPE pos")) return 1;
    std::printf("[PASS] QwenImage21RopeIds (3-axis text+image layout)\n");

    // 3. Bind real downloaded Qwen-Image-2.1-Turbo sharded checkpoint if present
    const std::string dit_dir = "models/qwen_image_2.1_turbo/transformer";
    if (!std::filesystem::exists(dit_dir)) {
        std::printf("[SKIP] %s not found; skipping real checkpoint bind test\n", dit_dir.c_str());
        return 0;
    }

    std::string err;
    fk::ShardedSafetensors st;
    if (!st.open(dit_dir, &err)) {
        std::fprintf(stderr, "[FAIL] ShardedSafetensors::open(%s): %s\n", dit_dir.c_str(), err.c_str());
        return 1;
    }
    std::printf("[INFO] Opened %zu shards, %zu total tensors (%.2f GiB)\n",
        st.num_shards(), st.tensor_count(),
        static_cast<double>(st.total_file_size()) / (1024.0 * 1024.0 * 1024.0));

    fk::QwenImage21DitModel model;
    if (!model.bind(st, &err)) {
        std::fprintf(stderr, "[FAIL] QwenImage21DitModel::bind: %s\n", err.c_str());
        return 1;
    }
    if (!check(model.bound_tensor_count() == st.tensor_count(), "All checkpoint tensors must be bound")) return 1;
    std::printf("[PASS] %s\n", model.summary().c_str());

    // 4. Plan WDDM-safe VRAM residency at 1024x1024 and 2048x2048
    fk::WddmVramBudget budget;
    if (budget.refresh(&err)) {
        std::printf("[INFO] %s\n", budget.summary().c_str());
        for (int res : {1024, 2048}) {
            const int lat = res / 16;
            auto plan = model.plan_residency(budget, lat, lat, 128);
            std::printf("[INFO] Plan %dx%d (lat=%dx%d): mode=%s, resident_blocks=%d, streamed_blocks=%d, "
                        "projected_vram=%.2f GiB, pinned_host=%.2f GiB\n",
                res, res, lat, lat,
                fk::residency_mode_name(plan.mode),
                plan.num_resident_blocks,
                plan.num_streamed_blocks,
                static_cast<double>(plan.projected_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(plan.pinned_host_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 5. Live 8-step 1024x1024 T2I denoising smoke test on RTX 5080 (real BF16 weights!)
    st.close();
    fk::QwenImage21DitEngine engine;
    if (!engine.load(dit_dir, 1024, 1024, 64, -1, &err)) {
        std::fprintf(stderr, "[FAIL] QwenImage21DitEngine::load: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded QwenImage21DitEngine in %.1f ms (resident=%d, streamed=%d)\n",
        engine.last_load_ms(), engine.num_resident_blocks(), engine.num_streamed_blocks());

    const int text_len = 24;
    const int h_lat = 64, w_lat = 64, C = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<__nv_bfloat16> h_prompt(static_cast<size_t>(text_len) * 4096);
    for (auto& v : h_prompt) v = __float2bfloat16(norm(rng) * 2.0f);
    void* d_prompt = nullptr;
    cudaMalloc(&d_prompt, h_prompt.size() * sizeof(__nv_bfloat16));
    cudaMemcpy(d_prompt, h_prompt.data(), h_prompt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    std::vector<float> h_latents(static_cast<size_t>(C) * h_lat * w_lat);
    for (auto& v : h_latents) v = norm(rng);

    fk::QwenImage21DenoiseStats stats{};
    if (!engine.denoise_t2i(d_prompt, text_len, 1024, 1024, h_latents.data(), {}, &stats, &err)) {
        std::fprintf(stderr, "[FAIL] denoise_t2i: %s\n", err.c_str());
        cudaFree(d_prompt);
        return 1;
    }
    cudaFree(d_prompt);

    size_t nan_cnt = 0;
    double sum_sq = 0.0;
    float max_abs = 0.0f;
    for (float v : h_latents) {
        if (!std::isfinite(v)) ++nan_cnt;
        else {
            sum_sq += static_cast<double>(v) * v;
            max_abs = std::max(max_abs, std::fabs(v));
        }
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(h_latents.size()));
    std::printf("[PASS] 8-step 1024x1024 T2I denoise: step0=%.1f ms, decode_avg=%.1f ms, total=%.1f ms, "
                "peak_vram=%.2f GiB, nan=%zu, rms=%.4f, max_abs=%.4f\n",
        stats.step0_prefill_ms, stats.decode_steps_avg_ms, stats.total_denoise_ms,
        static_cast<double>(stats.peak_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        nan_cnt, rms, max_abs);

    if (!check(nan_cnt == 0, "Zero NaN/Inf in denoised latents")) return 1;
    if (!check(rms > 0.05 && rms < 100.0, "Denoised latent RMS in sane range")) return 1;

    engine.unload();
    return 0;
}
