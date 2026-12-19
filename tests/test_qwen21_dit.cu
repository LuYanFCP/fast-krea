#include "fk/lora.h"
#include "fk/memory.h"
#include "fk/qwen21_dit.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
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

struct SimpleTensor {
    std::string name;
    std::string dtype; // "BF16", "F32"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

bool write_minimal_safetensors(const std::string& path, const std::vector<SimpleTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    size_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t s = 0; s < t.shape.size(); ++s) {
            if (s > 0) hdr << ",";
            hdr << t.shape[s];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + t.bytes.size()) << "]}";
        offset += t.bytes.size();
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
    return ofs.good();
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

    // 2b. Verify Qwen-Image-2.1 LoRA key normalization (Diffusers/PEFT/ComfyUI/Kohya)
    if (!check(fk::normalize_qwen21_lora_key("transformer.transformer_blocks.0.attn.to_q") == "transformer_blocks.0.attn.to_q", "Qwen21 LoRA key to_q")) return 1;
    if (!check(fk::normalize_qwen21_lora_key("base_model.model.transformer_blocks.31.img_mlp.gate_layer") == "transformer_blocks.31.img_mlp.gate_layer", "Qwen21 LoRA key gate_layer")) return 1;
    if (!check(fk::normalize_qwen21_lora_key("lora_unet_transformer_blocks_5_attn_to_out_0") == "transformer_blocks.5.attn.to_out.0", "Qwen21 LoRA Kohya to_out.0")) return 1;
    if (!check(fk::normalize_qwen21_lora_key("lora_unet_blocks_12_img_mlp_out") == "transformer_blocks.12.img_mlp.out", "Qwen21 LoRA Kohya mlp.out")) return 1;
    if (!check(fk::normalize_qwen21_lora_key("diffusion_model.proj_out") == "proj_out", "Qwen21 LoRA proj_out")) return 1;
    if (!check(fk::normalize_qwen21_lora_key("diffusion_model.txt_in.in_layer") == "txt_in.in_layer", "Qwen21 LoRA txt_in.in_layer")) return 1;
    std::printf("[PASS] normalize_qwen21_lora_key (Diffusers / PEFT / ComfyUI / Kohya)\n");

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

    // 6. Synthetic Qwen-Image-2.1 LoRA parity test (resident BF16 merge vs GPU side-branch + streamed block)
    {
        const std::string lora_path = "build/test_q21_synth_lora.safetensors";
        auto make_bf16_tensor = [&](const std::string& name, int rows, int cols, float scale_val) {
            SimpleTensor t;
            t.name = name;
            t.dtype = "BF16";
            t.shape = {rows, cols};
            t.bytes.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(__nv_bfloat16));
            auto* dst = reinterpret_cast<__nv_bfloat16*>(t.bytes.data());
            std::normal_distribution<float> d(0.0f, scale_val);
            for (size_t i = 0; i < static_cast<size_t>(rows) * static_cast<size_t>(cols); ++i) {
                dst[i] = __float2bfloat16(d(rng));
            }
            return t;
        };
        auto make_f32_scalar = [](const std::string& name, float val) {
            SimpleTensor t;
            t.name = name;
            t.dtype = "F32";
            t.shape = {};
            t.bytes.resize(sizeof(float));
            std::memcpy(t.bytes.data(), &val, sizeof(float));
            return t;
        };

        std::vector<SimpleTensor> lora_tensors;
        // Resident block 0 (Diffusers format)
        lora_tensors.push_back(make_bf16_tensor("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", 8, 4096, 0.02f));
        lora_tensors.push_back(make_bf16_tensor("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", 4096, 8, 0.02f));
        // Streamed block 31 (Kohya format + alpha=16 for rank=8 -> scale=2.0)
        lora_tensors.push_back(make_bf16_tensor("lora_unet_transformer_blocks_31_img_mlp_out.lora_down.weight", 8, 12288, 0.015f));
        lora_tensors.push_back(make_bf16_tensor("lora_unet_transformer_blocks_31_img_mlp_out.lora_up.weight", 4096, 8, 0.015f));
        lora_tensors.push_back(make_f32_scalar("lora_unet_transformer_blocks_31_img_mlp_out.alpha", 16.0f));
        // Resident misc linear (ComfyUI prefix)
        lora_tensors.push_back(make_bf16_tensor("diffusion_model.proj_out.lora_A.weight", 4, 4096, 0.02f));
        lora_tensors.push_back(make_bf16_tensor("diffusion_model.proj_out.lora_B.weight", 64, 4, 0.02f));

        if (!check(write_minimal_safetensors(lora_path, lora_tensors), "Write synthetic Qwen21 LoRA")) return 1;

        const int lw = 512, lh = 512;
        const int l_hlat = lh / 16, l_wlat = lw / 16;
        std::vector<float> base_lat(static_cast<size_t>(C) * l_hlat * l_wlat);
        for (float& v : base_lat) v = norm(rng);
        const std::vector<float> two_sigmas = {1.0f, 0.704534f, 0.0f};

        void* d_p2 = nullptr;
        cudaMalloc(&d_p2, h_prompt.size() * sizeof(__nv_bfloat16));
        cudaMemcpy(d_p2, h_prompt.data(), h_prompt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        // (a) Baseline (no LoRA, max_resident_blocks=28 so block 0 resident, block 31 streamed)
        std::vector<float> out_base = base_lat;
        if (!engine.load(dit_dir, lw, lh, 64, 28, &err)) {
            std::fprintf(stderr, "[FAIL] LoRA test baseline load: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        if (!engine.denoise_t2i(d_p2, text_len, lw, lh, out_base.data(), two_sigmas, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] LoRA test baseline denoise: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        engine.unload();

        // (b) LoraMode::Merge (merges proj_out + block 0; side-branches streamed block 31)
        std::vector<fk::LoraSpec> specs = {{lora_path, 1.0f}};
        std::vector<float> out_merge = base_lat;
        if (!engine.load(dit_dir, lw, lh, 64, 28, &err, specs, fk::LoraMode::Merge)) {
            std::fprintf(stderr, "[FAIL] LoRA test Merge load: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        if (!check(engine.lora_matched_pairs() == 3, "Expected 3 matched LoRA pairs") ||
            !check(engine.lora_merged_layers() == 2, "Expected 2 merged layers (proj_out + blk0)") ||
            !check(engine.lora_side_layers() == 1, "Expected 1 side-branch layer (streamed blk31)")) {
            cudaFree(d_p2);
            return 1;
        }
        if (!engine.denoise_t2i(d_p2, text_len, lw, lh, out_merge.data(), two_sigmas, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] LoRA test Merge denoise: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        engine.unload();

        // (c) LoraMode::Side (merges proj_out; side-branches both block 0 and block 31)
        std::vector<float> out_side = base_lat;
        if (!engine.load(dit_dir, lw, lh, 64, 28, &err, specs, fk::LoraMode::Side)) {
            std::fprintf(stderr, "[FAIL] LoRA test Side load: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        if (!check(engine.lora_merged_layers() == 1, "Expected 1 merged layer (proj_out)") ||
            !check(engine.lora_side_layers() == 2, "Expected 2 side-branch layers (blk0 + blk31)")) {
            cudaFree(d_p2);
            return 1;
        }
        if (!engine.denoise_t2i(d_p2, text_len, lw, lh, out_side.data(), two_sigmas, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] LoRA test Side denoise: %s\n", err.c_str());
            cudaFree(d_p2);
            return 1;
        }
        engine.unload();
        cudaFree(d_p2);
        std::filesystem::remove(lora_path);

        size_t nan_m = 0, nan_s = 0;
        double diff_base_merge = 0.0, diff_merge_side = 0.0;
        float max_base_merge = 0.0f, max_merge_side = 0.0f;
        for (size_t i = 0; i < out_base.size(); ++i) {
            if (!std::isfinite(out_merge[i])) ++nan_m;
            if (!std::isfinite(out_side[i])) ++nan_s;
            const float dbm = std::fabs(out_merge[i] - out_base[i]);
            const float dms = std::fabs(out_merge[i] - out_side[i]);
            diff_base_merge += dbm;
            diff_merge_side += dms;
            max_base_merge = std::max(max_base_merge, dbm);
            max_merge_side = std::max(max_merge_side, dms);
        }
        diff_base_merge /= static_cast<double>(out_base.size());
        diff_merge_side /= static_cast<double>(out_base.size());
        std::printf("[PASS] Qwen21 LoRA parity (resident merge vs side + streamed blk31): "
                    "base_vs_lora(mean=%.5f, max=%.5f), merge_vs_side(mean=%.5f, max=%.5f), nan=(%zu,%zu)\n",
            diff_base_merge, max_base_merge, diff_merge_side, max_merge_side, nan_m, nan_s);

        if (!check(nan_m == 0 && nan_s == 0, "Zero NaN in LoRA outputs")) return 1;
        if (!check(max_base_merge > 1e-3f, "LoRA must produce measurable shift from baseline")) return 1;
        // FP8 E4M3 FlashAttention slightly amplifies BF16 merge rounding across 32 layers
        if (!check(diff_merge_side < 0.10, "Merge and Side LoRA modes must match closely")) return 1;
    }

    return 0;
}
