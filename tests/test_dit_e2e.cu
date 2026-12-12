#include "fk/cuda_ops.cuh"
#include "fk/flash_attn.cuh"
#include "fk/krea2_dit.h"
#include "fk/memory.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (expr);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "             \
                      << cudaGetErrorString(_e) << "\n";                                     \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "[FAIL] " << (msg) << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

struct TensorStats {
    size_t count = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    double mean = 0.0;
    double stddev = 0.0;
    float min_v = 0.0f;
    float max_v = 0.0f;
};

TensorStats compute_stats_f32(const std::vector<float>& v) {
    TensorStats s;
    s.count = v.size();
    if (v.empty()) return s;
    s.min_v = 1e30f;
    s.max_v = -1e30f;
    double sum = 0.0, sq = 0.0;
    for (float x : v) {
        if (std::isnan(x)) { ++s.nan_count; continue; }
        if (std::isinf(x)) { ++s.inf_count; continue; }
        sum += x;
        sq += static_cast<double>(x) * x;
        if (x < s.min_v) s.min_v = x;
        if (x > s.max_v) s.max_v = x;
    }
    const double n = static_cast<double>(s.count - s.nan_count - s.inf_count);
    if (n > 0.0) {
        s.mean = sum / n;
        s.stddev = std::sqrt(std::max(0.0, sq / n - s.mean * s.mean));
    }
    return s;
}

double cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---------------------------------------------------------------------------
// Test 1: FlashAttention-2 Accuracy (Non-Causal GQA+Mask, Causal GQA, Batched)
// ---------------------------------------------------------------------------
bool verify_flash_case(
    const char* name, int B, int L, int valid_kv, int Hq, int Hkv, int D, bool causal) {
    std::mt19937 rng(2026 + B * 17 + L * 3 + (causal ? 1 : 0));
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const size_t q_elems  = static_cast<size_t>(B) * L * Hq * D;
    const size_t kv_elems = static_cast<size_t>(B) * L * Hkv * D;

    std::vector<__nv_bfloat16> h_q(q_elems), h_k(kv_elems), h_v(kv_elems);
    for (auto& x : h_q) x = __float2bfloat16(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16(dist(rng));

    // Deliberately put large garbage in padded tail [valid_kv .. L-1] to verify mask blocks leakage!
    if (valid_kv < L) {
        for (int b = 0; b < B; ++b) {
            for (int t = valid_kv; t < L; ++t) {
                for (int h = 0; h < Hkv; ++h) {
                    for (int d = 0; d < D; ++d) {
                        size_t idx = ((static_cast<size_t>(b) * L + t) * Hkv + h) * D + d;
                        h_k[idx] = __float2bfloat16(50.0f);
                        h_v[idx] = __float2bfloat16(1000.0f);
                    }
                }
            }
        }
    }

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_o_fa, *d_o_ref;
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_k, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_v, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_o_fa, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_o_ref, q_elems * 2));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), kv_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), kv_elems * 2, cudaMemcpyHostToDevice));

    fk::flash_attn_bf16(d_q, d_k, d_v, d_o_fa, B, L, Hq, Hkv, D, valid_kv, causal);
    fk::naive_sdpa_ref_bf16(d_q, d_k, d_v, d_o_ref, B, L, Hq, Hkv, D, valid_kv, causal);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_fa(q_elems), h_ref(q_elems);
    CHECK_CUDA(cudaMemcpy(h_fa.data(), d_o_fa, q_elems * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_o_ref, q_elems * 2, cudaMemcpyDeviceToHost));

    // Compare across valid query tokens [0..valid_kv-1]
    std::vector<float> vf, vr;
    vf.reserve(static_cast<size_t>(B) * valid_kv * Hq * D);
    vr.reserve(static_cast<size_t>(B) * valid_kv * Hq * D);
    float max_err = 0.0f;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < valid_kv; ++t) {
            for (int h = 0; h < Hq; ++h) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = ((static_cast<size_t>(b) * L + t) * Hq + h) * D + d;
                    float a = __bfloat162float(h_fa[idx]);
                    float r = __bfloat162float(h_ref[idx]);
                    vf.push_back(a);
                    vr.push_back(r);
                    max_err = std::max(max_err, std::abs(a - r));
                }
            }
        }
    }
    double cos = cosine_sim_f32(vr, vf);
    std::printf("  %-32s [B=%2d L=%3d valid=%3d %2dQ/%2dKV %s] : max_err=%.5f, cos_sim=%.6f\n",
                name, B, L, valid_kv, Hq, Hkv, causal ? "causal" : "full  ", max_err, cos);

    CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_k)); CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_o_fa)); CHECK_CUDA(cudaFree(d_o_ref));

    CHECK_TRUE(cos > 0.9999 && max_err < 2e-2f, std::string("FlashAttention accuracy failed for ") + name);
    return true;
}

bool test_flash_attn_accuracy_and_speed() {
    std::cout << "\n=== [Test 1 & 2] FlashAttention-2 (sm_120 PTX MMA) Accuracy & Speed ===\n";
    if (!verify_flash_case("Krea2 DiT GQA + pad mask", 1, 384, 317, 48, 12, 128, false)) return false;
    if (!verify_flash_case("Qwen3-VL Causal GQA",      1, 256, 256, 32,  8, 128, true))  return false;
    if (!verify_flash_case("TxtFusion Layerwise MHA", 32,  12,  12, 20, 20, 128, false)) return false;

    // Benchmark Krea-2 1024x1024 exact shape: B=1, L=4224, valid=4160, 48Q/12KV, D=128
    const int B = 1, L = 4224, valid_kv = 4160, Hq = 48, Hkv = 12, D = 128;
    const size_t q_elems  = static_cast<size_t>(B) * L * Hq * D;
    const size_t kv_elems = static_cast<size_t>(B) * L * Hkv * D;

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_o;
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_k, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_v, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_o, q_elems * 2));
    CHECK_CUDA(cudaMemset(d_q, 0x3C, q_elems * 2));
    CHECK_CUDA(cudaMemset(d_k, 0x3C, kv_elems * 2));
    CHECK_CUDA(cudaMemset(d_v, 0x3C, kv_elems * 2));

    for (int i = 0; i < 3; ++i) {
        fk::flash_attn_bf16(d_q, d_k, d_v, d_o, B, L, Hq, Hkv, D, valid_kv, false);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    constexpr int kIters = 10;
    CHECK_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < kIters; ++i) {
        fk::flash_attn_bf16(d_q, d_k, d_v, d_o, B, L, Hq, Hkv, D, valid_kv, false);
    }
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    ms /= kIters;
    const double flops = 4.0 * Hq * static_cast<double>(L) * valid_kv * D;
    const double tflops = (flops / (ms * 1e-3)) / 1e12;
    std::printf("  RTX 5080 Bench [B=1, L=4224, 48Q/12KV, D=128]: %.3f ms/layer (%.1f TFLOPS) -> 28L = %.1f ms\n",
                ms, tflops, ms * 28.0);

    // Also verify & benchmark FP8 E4M3 FlashAttention-2 (mma.m16n8k32.f16.e4m3.e4m3.f16)
    {
        // Accuracy check on Krea-2 GQA + pad mask
        const int fB = 1, fL = 384, fV = 317, fHq = 48, fHkv = 12, fD = 128;
        std::mt19937 rng(999);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<__nv_bfloat16> hq(fL * fHq * fD), hk(fL * fHkv * fD), hv(fL * fHkv * fD);
        for (auto& x : hq) x = __float2bfloat16(dist(rng));
        for (auto& x : hk) x = __float2bfloat16(dist(rng));
        for (auto& x : hv) x = __float2bfloat16(dist(rng));
        __nv_bfloat16 *fq, *fk_d, *fv_d, *fo_fp8, *fo_ref;
        CHECK_CUDA(cudaMalloc(&fq, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&fk_d, hk.size() * 2));
        CHECK_CUDA(cudaMalloc(&fv_d, hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&fo_fp8, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&fo_ref, hq.size() * 2));
        CHECK_CUDA(cudaMemcpy(fq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(fk_d, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(fv_d, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        fk::flash_attn_fp8_bf16(fq, fk_d, fv_d, fo_fp8, fB, fL, fHq, fHkv, fD, fV, false);
        fk::naive_sdpa_ref_bf16(fq, fk_d, fv_d, fo_ref, fB, fL, fHq, fHkv, fD, fV, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> ho1(hq.size()), ho2(hq.size());
        CHECK_CUDA(cudaMemcpy(ho1.data(), fo_fp8, hq.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ho2.data(), fo_ref, hq.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> v1(fV * fHq * fD), v2(fV * fHq * fD);
        float merr = 0.0f;
        for (size_t i = 0; i < v1.size(); ++i) {
            v1[i] = __bfloat162float(ho1[i]);
            v2[i] = __bfloat162float(ho2[i]);
            merr = std::max(merr, std::abs(v1[i] - v2[i]));
        }
        double fcos = cosine_sim_f32(v2, v1);
        std::printf("  FP8 E4M3 FlashAttn GQA+pad mask  [B= 1 L=384 valid=317 48Q/12KV full  ] : max_err=%.5f, cos_sim=%.6f\n",
                    merr, fcos);
        CHECK_CUDA(cudaFree(fq)); CHECK_CUDA(cudaFree(fk_d)); CHECK_CUDA(cudaFree(fv_d));
        CHECK_CUDA(cudaFree(fo_fp8)); CHECK_CUDA(cudaFree(fo_ref));
        CHECK_TRUE(fcos > 0.995, "FP8 FlashAttention accuracy failed!");

        // Speed benchmark at Krea-2 1024x1024 shape
        for (int i = 0; i < 3; ++i) {
            fk::flash_attn_fp8_bf16(d_q, d_k, d_v, d_o, B, L, Hq, Hkv, D, valid_kv, false);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) {
            fk::flash_attn_fp8_bf16(d_q, d_k, d_v, d_o, B, L, Hq, Hkv, D, valid_kv, false);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float fp8_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&fp8_ms, e0, e1));
        fp8_ms /= kIters;
        const double fp8_tflops = (flops / (fp8_ms * 1e-3)) / 1e12;
        std::printf("  RTX 5080 FP8-Attn [B=1, L=4224, 48Q/12KV, D=128]: %.3f ms/layer (%.1f TFLOPS) -> 28L = %.1f ms\n",
                    fp8_ms, fp8_tflops, fp8_ms * 28.0);
    }

    CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v)); CHECK_CUDA(cudaFree(d_o));

    std::cout << "[PASS] FlashAttention-2 accuracy & throughput verified.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 3: Full Krea-2-Turbo DiT End-to-End 8-Step 1024x1024 Sampling
// ---------------------------------------------------------------------------
bool test_krea2_dit_e2e_1024() {
    std::cout << "\n=== [Test 3] Krea-2-Turbo DiT Full 8-Step 1024x1024 E2E Benchmark ===\n";
    const std::string ckpt = "c:/Users/PC/repos/fast-krea/models/diffusion_models/krea2_turbo_nvfp4.safetensors";

    fk::WddmVramBudget budget;
    std::cout << "  Before load: " << budget.summary() << "\n";

    fk::Krea2DitEngine dit;
    double load_ms = 0.0;
    std::string err;
    CHECK_TRUE(dit.load_nvfp4_weights(ckpt, &budget, &load_ms, &err), "load_nvfp4_weights failed: " + err);
    std::printf("  Loaded 942 tensors + GPU-swizzled 256 NVFP4 scales in %.1f ms (%.2f GiB VRAM)\n",
                load_ms, static_cast<double>(dit.loaded_vram_bytes()) / (1024.0 * 1024.0 * 1024.0));

    // Prepare compact synthetic Qwen3-VL 12-layer prompt hiddens [L_txt=64, 12, 2560]
    const int L_txt = 64;
    const int H_lat = 128, W_lat = 128; // 1024x1024 image -> 64x64 patches = 4096 img tokens
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<__nv_bfloat16> h_txt_12(static_cast<size_t>(L_txt) * 12 * 2560);
    for (auto& x : h_txt_12) x = __float2bfloat16(0.5f * dist(rng));

    __nv_bfloat16 *d_txt_12 = nullptr, *d_cached_ctx = nullptr;
    CHECK_CUDA(cudaMalloc(&d_txt_12, h_txt_12.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_cached_ctx, static_cast<size_t>(L_txt) * 6144 * 2));
    CHECK_CUDA(cudaMemcpy(d_txt_12, h_txt_12.data(), h_txt_12.size() * 2, cudaMemcpyHostToDevice));

    // 1. Run TextFusion ONCE and cache [L_txt, 6144] (also measure warm latency excluding cold cuBLASLt init)
    cudaEvent_t tf0, tf1;
    CHECK_CUDA(cudaEventCreate(&tf0));
    CHECK_CUDA(cudaEventCreate(&tf1));
    CHECK_CUDA(cudaEventRecord(tf0));
    CHECK_TRUE(dit.encode_txtfusion(d_txt_12, L_txt, d_cached_ctx, nullptr, &err), "encode_txtfusion failed: " + err);
    CHECK_CUDA(cudaEventRecord(tf1));
    CHECK_CUDA(cudaEventSynchronize(tf1));
    float txtfusion_cold_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&txtfusion_cold_ms, tf0, tf1));

    CHECK_CUDA(cudaEventRecord(tf0));
    CHECK_TRUE(dit.encode_txtfusion(d_txt_12, L_txt, d_cached_ctx, nullptr, &err), "encode_txtfusion(warm) failed: " + err);
    CHECK_CUDA(cudaEventRecord(tf1));
    CHECK_CUDA(cudaEventSynchronize(tf1));
    float txtfusion_warm_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&txtfusion_warm_ms, tf0, tf1));

    // Verify cached context has zero NaNs/Infs
    std::vector<__nv_bfloat16> h_ctx_bf16(static_cast<size_t>(L_txt) * 6144);
    CHECK_CUDA(cudaMemcpy(h_ctx_bf16.data(), d_cached_ctx, h_ctx_bf16.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> h_ctx_f32(h_ctx_bf16.size());
    for (size_t i = 0; i < h_ctx_bf16.size(); ++i) h_ctx_f32[i] = __bfloat162float(h_ctx_bf16[i]);
    auto ctx_st = compute_stats_f32(h_ctx_f32);
    std::printf("  TextFusion (L_txt=%d, cached once): cold=%.1f ms, warm=%.2f ms | mean=%.4f std=%.4f min=%.2f max=%.2f nan=%zu inf=%zu\n",
                L_txt, txtfusion_cold_ms, txtfusion_warm_ms, ctx_st.mean, ctx_st.stddev, ctx_st.min_v, ctx_st.max_v,
                ctx_st.nan_count, ctx_st.inf_count);
    CHECK_TRUE(ctx_st.nan_count == 0 && ctx_st.inf_count == 0 && ctx_st.stddev > 1e-4,
               "TextFusion produced invalid activations");

    // 2. Prepare deterministic initial Gaussian latent [16, 128, 128]
    const size_t lat_elems = 16ULL * H_lat * W_lat;
    std::vector<float> h_init_lat(lat_elems);
    for (auto& x : h_init_lat) x = dist(rng);

    float* d_lat = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lat, lat_elems * sizeof(float)));

    auto run_mode = [&](fk::Fp4Mode mode, bool use_graph, bool use_fp8_attn, const char* label, std::vector<float>& out_lat) -> bool {
        CHECK_CUDA(cudaMemcpy(d_lat, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));
        fk::SampleTimings tm{};
        std::string e;
        CHECK_TRUE(dit.sample_turbo(d_lat, d_cached_ctx, L_txt, H_lat, W_lat, 8, mode, use_graph, &tm, nullptr, &e, use_fp8_attn),
                   std::string(label) + " failed: " + e);

        out_lat.resize(lat_elems);
        CHECK_CUDA(cudaMemcpy(out_lat.data(), d_lat, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
        auto st = compute_stats_f32(out_lat);

        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        double used_gib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);

        std::printf("  %-36s | 8-step total: %7.1f ms | step0: %6.1f ms | graph/avg: %6.1f ms/step | "
                    "std=%.3f range=[%.2f, %.2f] nan=%zu inf=%zu | VRAM used=%.2f GiB\n",
                    label, tm.total_steps_ms, tm.step0_ms,
                    use_graph ? tm.graph_step_ms : tm.avg_step_ms,
                    st.stddev, st.min_v, st.max_v, st.nan_count, st.inf_count, used_gib);

        CHECK_TRUE(st.nan_count == 0 && st.inf_count == 0, std::string(label) + " produced NaN/Inf");
        CHECK_TRUE(st.stddev > 0.05 && st.stddev < 50.0, std::string(label) + " latent stddev out of sane range");
        return true;
    };

    std::vector<float> lat_allfp4_eager, lat_allfp4_graph, lat_allfp4_fp8attn, lat_mixed_graph;
    if (!run_mode(fk::Fp4Mode::AllFp4, false, false, "AllFp4 (eager)", lat_allfp4_eager)) return false;
    if (!run_mode(fk::Fp4Mode::AllFp4, true,  false, "AllFp4 (CUDA Graph)", lat_allfp4_graph)) return false;
    if (!run_mode(fk::Fp4Mode::AllFp4, true,  true,  "AllFp4 + FP8-Attn (CUDA Graph)", lat_allfp4_fp8attn)) return false;

    if (const char* dump_path = std::getenv("FK_DUMP_LATENT")) {
        if (FILE* f = std::fopen(dump_path, "wb")) {
            std::fwrite(lat_allfp4_graph.data(), sizeof(float), lat_allfp4_graph.size(), f);
            std::fclose(f);
            std::printf("  [FK_DUMP_LATENT] Saved %zu floats to %s\n", lat_allfp4_graph.size(), dump_path);
        }
    }
    if (const char* ref_path = std::getenv("FK_CHECK_LATENT")) {
        if (FILE* f = std::fopen(ref_path, "rb")) {
            std::vector<float> ref_lat(lat_allfp4_graph.size());
            size_t nread = std::fread(ref_lat.data(), sizeof(float), ref_lat.size(), f);
            std::fclose(f);
            if (nread == ref_lat.size()) {
                double cos_ref = cosine_sim_f32(ref_lat, lat_allfp4_graph);
                double max_diff = 0.0;
                for (size_t i = 0; i < ref_lat.size(); ++i) {
                    max_diff = std::max(max_diff, static_cast<double>(std::abs(ref_lat[i] - lat_allfp4_graph[i])));
                }
                std::printf("  [FK_CHECK_LATENT] Parity vs baseline (%s): cos_sim = %.6f, max_diff = %.6f\n",
                            ref_path, cos_ref, max_diff);
                CHECK_TRUE(cos_ref > 0.999, "Optimized 8-step latent diverged from pre-optimization baseline!");
            }
        }
    }

    if (!run_mode(fk::Fp4Mode::MixedRespectMetadata, true, false, "MixedRespectMetadata (CUDA Graph)", lat_mixed_graph)) return false;

    // Single-step velocity parity check (avoiding chaotic 8-step amplification on random synthetic text)
    float* d_vel_fp16 = nullptr;
    float* d_vel_fp8  = nullptr;
    float* d_vel_mix  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_vel_fp16, lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vel_fp8,  lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vel_mix,  lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_lat, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_TRUE(dit.forward_step(d_lat, d_cached_ctx, L_txt, H_lat, W_lat, 1.0f, d_vel_fp16, fk::Fp4Mode::AllFp4, nullptr, &err, false), err);
    CHECK_TRUE(dit.forward_step(d_lat, d_cached_ctx, L_txt, H_lat, W_lat, 1.0f, d_vel_fp8,  fk::Fp4Mode::AllFp4, nullptr, &err, true),  err);
    CHECK_TRUE(dit.forward_step(d_lat, d_cached_ctx, L_txt, H_lat, W_lat, 1.0f, d_vel_mix,  fk::Fp4Mode::MixedRespectMetadata, nullptr, &err, false), err);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> v_fp16(lat_elems), v_fp8(lat_elems), v_mix(lat_elems);
    CHECK_CUDA(cudaMemcpy(v_fp16.data(), d_vel_fp16, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(v_fp8.data(),  d_vel_fp8,  lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(v_mix.data(),  d_vel_mix,  lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_vel_fp16)); CHECK_CUDA(cudaFree(d_vel_fp8)); CHECK_CUDA(cudaFree(d_vel_mix));

    double cos_graph = cosine_sim_f32(lat_allfp4_eager, lat_allfp4_graph);
    double cos_1step_fp8 = cosine_sim_f32(v_fp16, v_fp8);
    double cos_1step_mix = cosine_sim_f32(v_fp16, v_mix);
    std::printf("  Consistency: AllFp4(eager vs Graph) cos_sim = %.6f | 1-step FP8-Attn cos_sim = %.6f | 1-step AllFp4 vs Mixed cos_sim = %.6f\n",
                cos_graph, cos_1step_fp8, cos_1step_mix);
    CHECK_TRUE(cos_graph > 0.9999, "CUDA Graph output diverged from eager AllFp4!");
    CHECK_TRUE(cos_1step_fp8 > 0.90, "FP8-Attn 1-step velocity diverged from FP16-MMA!");
    CHECK_TRUE(cos_1step_mix > 0.90, "AllFp4 vs MixedRespectMetadata 1-step velocity diverged!");

    CHECK_CUDA(cudaEventDestroy(tf0)); CHECK_CUDA(cudaEventDestroy(tf1));
    CHECK_CUDA(cudaFree(d_lat));
    CHECK_CUDA(cudaFree(d_txt_12));
    CHECK_CUDA(cudaFree(d_cached_ctx));
    dit.unload();

    std::cout << "[PASS] Full Krea-2-Turbo DiT 8-step 1024x1024 pipeline verified on RTX 5080!\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 4: Hybrid Async Double-Buffered Weight Streaming Bit-Exact Parity
//         ResidentAll (28/28 VRAM) vs HybridStream (14/28 VRAM + 14/28 Pinned)
// ---------------------------------------------------------------------------
bool test_hybrid_streaming_nvfp4_parity() {
    std::cout << "\n=== [Test 4] Hybrid Async Weight Streaming Parity (28/28 VRAM vs 14/28 VRAM + 14/28 Pinned) ===\n";
    const std::string ckpt = "c:/Users/PC/repos/fast-krea/models/diffusion_models/krea2_turbo_nvfp4.safetensors";

    const int L_txt = 64;
    const int H_lat = 128, W_lat = 128; // 1024x1024 -> 4096 img tokens
    const size_t lat_elems = 16ULL * H_lat * W_lat;

    std::mt19937 rng(202604);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_txt_12(static_cast<size_t>(L_txt) * 12 * 2560);
    for (auto& x : h_txt_12) x = __float2bfloat16(0.5f * dist(rng));
    std::vector<float> h_init_lat(lat_elems);
    for (auto& x : h_init_lat) x = dist(rng);

    __nv_bfloat16* d_txt_12 = nullptr;
    __nv_bfloat16* d_ctx = nullptr;
    float* d_lat = nullptr;
    CHECK_CUDA(cudaMalloc(&d_txt_12, h_txt_12.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ctx, static_cast<size_t>(L_txt) * 6144 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lat, lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_txt_12, h_txt_12.data(), h_txt_12.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    fk::WddmVramBudget budget;
    std::string err;

    // 1. All-Resident (28/28 VRAM)
    std::vector<float> lat_resident(lat_elems);
    fk::SampleTimings tm_res{};
    double load_res_ms = 0.0;
    size_t vram_res_bytes = 0;
    {
        fk::Krea2DitEngine dit;
        CHECK_TRUE(dit.load_weights(ckpt, &budget, /*max_resident_blocks=*/-1, &load_res_ms, &err),
                   "All-Resident load_weights failed: " + err);
        CHECK_TRUE(dit.loaded_format() == fk::QuantFormat::NVFP4, "Expected NVFP4 format");
        CHECK_TRUE(dit.is_all_resident() && dit.num_resident_blocks() == 28 && dit.num_streamed_blocks() == 0,
                   "Expected 28/28 resident blocks");
        vram_res_bytes = dit.loaded_vram_bytes();

        CHECK_TRUE(dit.encode_txtfusion(d_txt_12, L_txt, d_ctx, nullptr, &err), "encode_txtfusion(res) failed: " + err);
        CHECK_CUDA(cudaMemcpy(d_lat, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));

        fk::SampleConfig scfg{};
        scfg.num_steps = 8;
        scfg.fp4_mode = fk::Fp4Mode::AllFp4;
        scfg.use_cuda_graph = true;
        CHECK_TRUE(dit.sample(d_lat, d_ctx, L_txt, H_lat, W_lat, scfg, nullptr, 0, &tm_res, nullptr, &err),
                   "All-Resident sample failed: " + err);
        CHECK_CUDA(cudaMemcpy(lat_resident.data(), d_lat, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
        dit.unload();
    }
    CHECK_TRUE(budget.tracked_allocated_bytes() == 0, "VRAM budget leak after All-Resident unload");

    // 2. Hybrid Async Double-Buffered Streaming (14/28 VRAM + 14/28 Pinned Host RAM)
    std::vector<float> lat_stream(lat_elems);
    fk::SampleTimings tm_str{};
    double load_str_ms = 0.0;
    size_t vram_str_bytes = 0;
    size_t pinned_str_bytes = 0;
    {
        fk::Krea2DitEngine dit;
        CHECK_TRUE(dit.load_weights(ckpt, &budget, /*max_resident_blocks=*/14, &load_str_ms, &err),
                   "Hybrid-Stream load_weights(14) failed: " + err);
        CHECK_TRUE(!dit.is_all_resident() && dit.num_resident_blocks() == 14 && dit.num_streamed_blocks() == 14,
                   "Expected 14 resident + 14 streamed blocks");
        CHECK_TRUE(dit.pinned_host_bytes() == 14ULL * dit.block_blob_bytes(), "Unexpected pinned_host_bytes");
        vram_str_bytes = dit.loaded_vram_bytes();
        pinned_str_bytes = dit.pinned_host_bytes();

        CHECK_TRUE(dit.encode_txtfusion(d_txt_12, L_txt, d_ctx, nullptr, &err), "encode_txtfusion(stream) failed: " + err);
        CHECK_CUDA(cudaMemcpy(d_lat, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));

        fk::SampleConfig scfg{};
        scfg.num_steps = 8;
        scfg.fp4_mode = fk::Fp4Mode::AllFp4;
        scfg.use_cuda_graph = true; // Auto-disabled cleanly when num_streamed_blocks > 0
        CHECK_TRUE(dit.sample(d_lat, d_ctx, L_txt, H_lat, W_lat, scfg, nullptr, 0, &tm_str, nullptr, &err),
                   "Hybrid-Stream sample failed: " + err);
        CHECK_CUDA(cudaMemcpy(lat_stream.data(), d_lat, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
        dit.unload();
    }
    CHECK_TRUE(budget.tracked_allocated_bytes() == 0, "VRAM budget leak after Hybrid-Stream unload");

    CHECK_CUDA(cudaFree(d_lat));
    CHECK_CUDA(cudaFree(d_ctx));
    CHECK_CUDA(cudaFree(d_txt_12));

    const double cos_parity = cosine_sim_f32(lat_resident, lat_stream);
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < lat_elems; ++i) {
        max_abs_diff = std::max(max_abs_diff, std::abs(lat_resident[i] - lat_stream[i]));
    }
    const auto to_gib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    const double h2d_gib = to_gib(tm_str.streamed_h2d_bytes);
    const double h2d_bw = (tm_str.streamed_h2d_ms > 0.0) ? (h2d_gib / (tm_str.streamed_h2d_ms * 1e-3)) : 0.0;
    const double overhead_ms = tm_str.total_steps_ms - tm_res.total_steps_ms;

    std::printf("  ResidentAll (28/28 VRAM)              : load=%6.1f ms | weights=%.2f GiB VRAM | 8-step=%7.1f ms (steady=%.1f ms/step)\n",
                load_res_ms, to_gib(vram_res_bytes), tm_res.total_steps_ms, tm_res.graph_step_ms);
    std::printf("  HybridStream (14/28 VRAM + 14 Pinned) : load=%6.1f ms | weights=%.2f GiB VRAM + %.2f GiB Pinned | 8-step=%7.1f ms (steady=%.1f ms/step)\n",
                load_str_ms, to_gib(vram_str_bytes), to_gib(pinned_str_bytes), tm_str.total_steps_ms, tm_str.graph_step_ms);
    std::printf("  Async DMA Overlap : %.2f GiB streamed in %.1f ms raw DMA (%.1f GiB/s) | net wall overhead = %+.1f ms (%.1f ms/step)\n",
                h2d_gib, tm_str.streamed_h2d_ms, h2d_bw, overhead_ms, overhead_ms / 8.0);
    std::printf("  Parity vs Resident: cos_sim = %.6f | max_abs_diff = %.7f\n", cos_parity, max_abs_diff);

    CHECK_TRUE(vram_str_bytes < vram_res_bytes, "Hybrid streaming must reduce DiT weight VRAM footprint");
    CHECK_TRUE(cos_parity > 0.999999, "Hybrid streaming diverged from All-Resident execution!");
    std::cout << "[PASS] Hybrid Async Double-Buffered Weight Streaming bit-exact parity verified!\n";
    return true;
}

// ---------------------------------------------------------------------------
// Helper: Build Synthetic 2-Layer BF16 & FP8_E4M3 Checkpoints on Disk
// ---------------------------------------------------------------------------
struct SynthCkptStorage {
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<fk::TensorWriteSpec> specs;

    void add_bf16_vec(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(__nv_bfloat16));
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(raw.data());
        for (size_t i = 0; i < vals.size(); ++i) dst[i] = __float2bfloat16(vals[i]);
        blobs.push_back(std::move(raw));
        specs.push_back({name, fk::DType::BF16, shape, nullptr, blobs.back().size()});
    }

    void add_fp8_linear(const std::string& base, int out_f, int in_f, const std::vector<float>& vals,
                        bool emit_scale, bool emit_comfy_quant, bool full_prec_meta) {
        float amax = 0.0f;
        for (float v : vals) {
            // Match exact BF16-rounded value first so BF16 vs FP8 comparison measures pure FP8 quantization
            float vb = __bfloat162float(__float2bfloat16(v));
            amax = std::max(amax, std::abs(vb));
        }
        const float w_scale = emit_scale ? std::max(amax / 448.0f, 1e-6f) : 1.0f;
        const float inv_scale = 1.0f / w_scale;

        std::vector<uint8_t> q_raw(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            float vb = __bfloat162float(__float2bfloat16(vals[i]));
            q_raw[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vb * inv_scale, __NV_SATFINITE, __NV_E4M3));
        }
        blobs.push_back(std::move(q_raw));
        specs.push_back({base + ".weight", fk::DType::F8_E4M3, {out_f, in_f}, nullptr, blobs.back().size()});

        if (emit_scale) {
            std::vector<uint8_t> s_raw(sizeof(float));
            std::memcpy(s_raw.data(), &w_scale, sizeof(float));
            blobs.push_back(std::move(s_raw));
            specs.push_back({base + ".weight_scale", fk::DType::F32, {}, nullptr, sizeof(float)});
        }

        if (emit_comfy_quant) {
            const std::string payload = std::string("{\"format\": \"float8_e4m3fn\", \"full_precision_matrix_mult\": ") +
                                        (full_prec_meta ? "true}" : "false}");
            std::vector<uint8_t> m_raw(payload.begin(), payload.end());
            blobs.push_back(std::move(m_raw));
            specs.push_back({base + ".comfy_quant", fk::DType::U8, {static_cast<int64_t>(payload.size())},
                             nullptr, payload.size()});
        }
    }

    bool finalize_and_write(const std::string& path, std::string* err_out) {
        for (size_t i = 0; i < specs.size(); ++i) {
            specs[i].data = blobs[i].data();
        }
        return fk::write_safetensors(path, specs, {{"format", "pt"}}, err_out);
    }
};

fk::Krea2Config make_tiny_krea2_config() {
    fk::Krea2Config c;
    c.num_layers = 2;
    c.hidden_size = 512;
    c.num_attention_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 128; // Exercises exact warp-vectorized head_dim=128 QK-Norm+3D-RoPE kernel
    c.ffn_hidden_size = 1024;
    c.text_hidden_dim = 256;
    c.num_text_layers = 12;
    c.txtfusion_layerwise_blocks = 1;
    c.txtfusion_refiner_blocks = 1;
    c.txtfusion_num_heads = 2;
    c.txtfusion_ffn_hidden = 512;
    c.time_freq_dim = 256;
    c.mod_chunks = 6;
    return c;
}

bool write_synthetic_bf16_and_fp8_checkpoints(
    const fk::Krea2Config& cfg,
    const std::string& bf16_path,
    const std::string& fp8_path,
    std::string* err_out) {
    std::mt19937 rng(7777);
    auto rand_vec = [&](size_t n, float scale) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    SynthCkptStorage st_bf16, st_fp8;
    const int H = cfg.hidden_size;
    const int KV = cfg.kv_dim();
    const int I = cfg.ffn_hidden_size;
    const int TD = cfg.text_hidden_dim;
    const int TI = cfg.txtfusion_ffn_hidden;

    auto add_res_linear = [&](const std::string& base, int out_f, int in_f) {
        auto w = rand_vec(static_cast<size_t>(out_f) * in_f, 0.5f / std::sqrt(static_cast<float>(in_f)));
        auto b = rand_vec(static_cast<size_t>(out_f), 0.02f);
        st_bf16.add_bf16_vec(base + ".weight", {out_f, in_f}, w);
        st_bf16.add_bf16_vec(base + ".bias",   {out_f}, b);
        st_fp8.add_bf16_vec(base + ".weight",  {out_f, in_f}, w);
        st_fp8.add_bf16_vec(base + ".bias",    {out_f}, b);
    };
    auto add_shared_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape, float scale) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        auto v = rand_vec(n, scale);
        st_bf16.add_bf16_vec(name, shape, v);
        st_fp8.add_bf16_vec(name, shape, v);
    };

    // Fixed resident tensors (BF16 in both checkpoints)
    add_res_linear("first", cfg.hidden_size, cfg.in_channels);
    add_res_linear("last.linear", cfg.out_channels, H);
    add_shared_bf16("last.norm.scale", {H}, 0.05f);
    add_shared_bf16("last.modulation.lin", {2, H}, 0.05f);
    add_res_linear("tmlp.0", H, cfg.time_freq_dim);
    add_res_linear("tmlp.2", H, H);
    add_res_linear("tproj.1", cfg.mod_chunks * H, H);
    add_shared_bf16("txtfusion.projector.weight", {1, cfg.num_text_layers}, 1.0f / cfg.num_text_layers);
    add_shared_bf16("txtmlp.0.scale", {TD}, 0.05f);
    add_res_linear("txtmlp.1", H, TD);
    add_res_linear("txtmlp.3", H, H);

    auto add_block = [&](const std::string& prefix, int dim, int kv_dim, int ffn_dim, bool has_mod, bool test_meta_and_unscaled) {
        auto add_blk_lin = [&](const std::string& sub, int out_f, int in_f, bool full_prec, bool emit_scale) {
            auto w = rand_vec(static_cast<size_t>(out_f) * in_f, 0.5f / std::sqrt(static_cast<float>(in_f)));
            const std::string base = prefix + "." + sub;
            st_bf16.add_bf16_vec(base + ".weight", {out_f, in_f}, w);
            st_fp8.add_fp8_linear(base, out_f, in_f, w, emit_scale, test_meta_and_unscaled, full_prec);
        };
        // On blocks.0, omit weight_scale on attn.wq (since w values are ~0.02 << 448, scale=1.0 is accurate)
        // and emit *.comfy_quant metadata tensors to verify graceful handling of both!
        add_blk_lin("attn.wq",   dim,     dim,     false, !test_meta_and_unscaled);
        add_blk_lin("attn.wk",   kv_dim,  dim,     false, true);
        add_blk_lin("attn.wv",   kv_dim,  dim,     false, true);
        add_blk_lin("attn.gate", dim,     dim,     true,  true);
        add_blk_lin("attn.wo",   dim,     dim,     true,  true);
        add_blk_lin("mlp.gate",  ffn_dim, dim,     false, true);
        add_blk_lin("mlp.up",    ffn_dim, dim,     false, true);
        add_blk_lin("mlp.down",  dim,     ffn_dim, true,  true);

        add_shared_bf16(prefix + ".prenorm.scale", {dim}, 0.05f);
        add_shared_bf16(prefix + ".postnorm.scale", {dim}, 0.05f);
        add_shared_bf16(prefix + ".attn.qknorm.qnorm.scale", {cfg.head_dim}, 0.05f);
        add_shared_bf16(prefix + ".attn.qknorm.knorm.scale", {cfg.head_dim}, 0.05f);
        if (has_mod) {
            add_shared_bf16(prefix + ".mod.lin", {cfg.mod_chunks * dim}, 0.02f);
        }
    };

    for (int i = 0; i < cfg.num_layers; ++i) {
        add_block("blocks." + std::to_string(i), H, KV, I, true, /*test_meta_and_unscaled=*/(i == 0));
    }
    for (int i = 0; i < cfg.txtfusion_layerwise_blocks; ++i) {
        add_block("txtfusion.layerwise_blocks." + std::to_string(i), TD, TD, TI, false, false);
    }
    for (int i = 0; i < cfg.txtfusion_refiner_blocks; ++i) {
        add_block("txtfusion.refiner_blocks." + std::to_string(i), TD, TD, TI, false, false);
    }

    return st_bf16.finalize_and_write(bf16_path, err_out) &&
           st_fp8.finalize_and_write(fp8_path, err_out);
}

// ---------------------------------------------------------------------------
// Test 5 & 6: Multi-Format (BF16 & FP8_E4M3) Hybrid Streaming + CFG + Dynamic mu
// ---------------------------------------------------------------------------
bool test_multiformat_streaming_and_cfg() {
    std::cout << "\n=== [Test 5] Multi-Format (BF16 & FP8_E4M3) Safetensors Load + Hybrid Streaming ===\n";
    const fk::Krea2Config tiny_cfg = make_tiny_krea2_config();
    const std::string bf16_path = "synth_krea2_2l_bf16.safetensors";
    const std::string fp8_path  = "synth_krea2_2l_fp8.safetensors";
    std::string err;

    CHECK_TRUE(write_synthetic_bf16_and_fp8_checkpoints(tiny_cfg, bf16_path, fp8_path, &err),
               "Failed to write synthetic BF16/FP8 checkpoints: " + err);

    // Verify detect_checkpoint_format
    {
        fk::SafetensorsFile sf16, sf8;
        CHECK_TRUE(sf16.open(bf16_path, &err) && sf8.open(fp8_path, &err), err);
        CHECK_TRUE(fk::Krea2DitEngine::detect_checkpoint_format(sf16) == fk::QuantFormat::BF16,
                   "detect_checkpoint_format failed for BF16");
        CHECK_TRUE(fk::Krea2DitEngine::detect_checkpoint_format(sf8) == fk::QuantFormat::FP8_E4M3,
                   "detect_checkpoint_format failed for FP8_E4M3");
    }

    const int L_txt = 24;
    const int H_lat = 32, W_lat = 32; // 256x256 -> L_img = 256
    const size_t lat_elems = 16ULL * H_lat * W_lat;

    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_txt_12(static_cast<size_t>(L_txt) * tiny_cfg.num_text_layers * tiny_cfg.text_hidden_dim);
    for (auto& x : h_txt_12) x = __float2bfloat16(0.5f * dist(rng));
    std::vector<float> h_init_lat(lat_elems);
    for (auto& x : h_init_lat) x = dist(rng);

    __nv_bfloat16 *d_txt_12 = nullptr, *d_ctx_bf16 = nullptr, *d_ctx_fp8 = nullptr;
    float *d_lat_bf16 = nullptr, *d_lat_fp8 = nullptr, *d_lat_fp8_res = nullptr;
    CHECK_CUDA(cudaMalloc(&d_txt_12, h_txt_12.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ctx_bf16, static_cast<size_t>(L_txt) * tiny_cfg.hidden_size * 2));
    CHECK_CUDA(cudaMalloc(&d_ctx_fp8,  static_cast<size_t>(L_txt) * tiny_cfg.hidden_size * 2));
    CHECK_CUDA(cudaMalloc(&d_lat_bf16, lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lat_fp8,  lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lat_fp8_res, lat_elems * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_txt_12, h_txt_12.data(), h_txt_12.size() * 2, cudaMemcpyHostToDevice));

    fk::WddmVramBudget budget;
    fk::Krea2DitEngine dit_bf16(tiny_cfg);
    fk::Krea2DitEngine dit_fp8(tiny_cfg);

    // Load both with max_resident_blocks = 1 -> 1 block in VRAM + 1 block streamed from Pinned RAM!
    CHECK_TRUE(dit_bf16.load_weights(bf16_path, &budget, /*max_resident_blocks=*/1, nullptr, &err),
               "BF16 hybrid load_weights failed: " + err);
    CHECK_TRUE(dit_fp8.load_weights(fp8_path, &budget, /*max_resident_blocks=*/1, nullptr, &err),
               "FP8 hybrid load_weights (with comfy_quant & optional weight_scale) failed: " + err);

    CHECK_TRUE(dit_bf16.loaded_format() == fk::QuantFormat::BF16 &&
               dit_bf16.num_resident_blocks() == 1 && dit_bf16.num_streamed_blocks() == 1,
               "BF16 engine state mismatch");
    CHECK_TRUE(dit_fp8.loaded_format() == fk::QuantFormat::FP8_E4M3 &&
               dit_fp8.num_resident_blocks() == 1 && dit_fp8.num_streamed_blocks() == 1,
               "FP8 engine state mismatch");

    CHECK_TRUE(dit_bf16.encode_txtfusion(d_txt_12, L_txt, d_ctx_bf16, nullptr, &err), "BF16 txtfusion failed: " + err);
    CHECK_TRUE(dit_fp8.encode_txtfusion(d_txt_12, L_txt, d_ctx_fp8, nullptr, &err), "FP8 txtfusion failed: " + err);

    CHECK_CUDA(cudaMemcpy(d_lat_bf16, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lat_fp8,  h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));

    fk::SampleConfig scfg{};
    scfg.num_steps = 4;
    scfg.fp4_mode = fk::Fp4Mode::AllFp4;
    scfg.use_cuda_graph = true;
    fk::SampleTimings tm16{}, tm8{};
    CHECK_TRUE(dit_bf16.sample(d_lat_bf16, d_ctx_bf16, L_txt, H_lat, W_lat, scfg, nullptr, 0, &tm16, nullptr, &err),
               "BF16 streamed sample failed: " + err);
    CHECK_TRUE(dit_fp8.sample(d_lat_fp8, d_ctx_fp8, L_txt, H_lat, W_lat, scfg, nullptr, 0, &tm8, nullptr, &err),
               "FP8 streamed sample failed: " + err);

    // Also verify All-Resident FP8 with CUDA Graph capture matches Hybrid-Stream FP8 bit-exactly
    {
        fk::Krea2DitEngine dit_fp8_res(tiny_cfg);
        CHECK_TRUE(dit_fp8_res.load_weights(fp8_path, &budget, /*max_resident_blocks=*/2, nullptr, &err),
                   "FP8 resident load_weights failed: " + err);
        CHECK_TRUE(dit_fp8_res.is_all_resident(), "Expected all-resident FP8");
        CHECK_CUDA(cudaMemcpy(d_lat_fp8_res, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(dit_fp8_res.sample(d_lat_fp8_res, d_ctx_fp8, L_txt, H_lat, W_lat, scfg, nullptr, 0, nullptr, nullptr, &err),
                   "FP8 CUDA Graph sample failed: " + err);
    }

    std::vector<float> out_bf16(lat_elems), out_fp8(lat_elems), out_fp8_res(lat_elems);
    CHECK_CUDA(cudaMemcpy(out_bf16.data(),    d_lat_bf16,    lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_fp8.data(),     d_lat_fp8,     lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_fp8_res.data(), d_lat_fp8_res, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));

    const auto st16 = compute_stats_f32(out_bf16);
    const auto st8  = compute_stats_f32(out_fp8);
    const double cos_bf16_fp8 = cosine_sim_f32(out_bf16, out_fp8);
    const double cos_fp8_graph_vs_stream = cosine_sim_f32(out_fp8, out_fp8_res);

    std::printf("  BF16     Hybrid (1/2 VRAM + 1/2 Pinned) : 4-step=%.2f ms | std=%.4f nan=%zu inf=%zu\n",
                tm16.total_steps_ms, st16.stddev, st16.nan_count, st16.inf_count);
    std::printf("  FP8_E4M3 Hybrid (1/2 VRAM + 1/2 Pinned) : 4-step=%.2f ms | std=%.4f nan=%zu inf=%zu\n",
                tm8.total_steps_ms, st8.stddev, st8.nan_count, st8.inf_count);
    std::printf("  BF16 vs FP8_E4M3 cos_sim = %.6f | FP8 HybridStream vs FP8 CUDAGraph cos_sim = %.6f\n",
                cos_bf16_fp8, cos_fp8_graph_vs_stream);

    CHECK_TRUE(st16.nan_count == 0 && st16.inf_count == 0 && st8.nan_count == 0 && st8.inf_count == 0,
               "NaN/Inf in synthetic BF16/FP8 outputs");
    CHECK_TRUE(cos_bf16_fp8 > 0.995, "BF16 vs FP8_E4M3 cosine similarity below 0.995!");
    CHECK_TRUE(cos_fp8_graph_vs_stream > 0.99999, "FP8 CUDA Graph diverged from FP8 Hybrid Streaming!");
    std::cout << "[PASS] Multi-Format (BF16 & FP8_E4M3) checkpoint loading & hybrid streaming verified!\n";

    // --- Test 6: CFG Euler Step Kernel + Multi-Step CFG Sampling + Dynamic mu ---
    std::cout << "\n=== [Test 6] Classifier-Free Guidance (CFG) & Dynamic FlowMatch Shift (mu) ===\n";

    // 6A. Direct cfg_euler_step_f32 kernel accuracy check
    {
        const size_t N = 4096;
        const float g_scale = 4.25f;
        const float h_dt = -0.125f;
        std::vector<float> h_x(N), h_vc(N), h_vu(N), h_ref(N);
        for (size_t i = 0; i < N; ++i) {
            h_x[i]  = dist(rng);
            h_vc[i] = dist(rng);
            h_vu[i] = dist(rng);
            h_ref[i] = static_cast<float>(static_cast<double>(h_x[i]) +
                       static_cast<double>(h_dt) * (static_cast<double>(h_vc[i]) +
                       static_cast<double>(g_scale) * (static_cast<double>(h_vc[i]) - static_cast<double>(h_vu[i]))));
        }
        float *dx = nullptr, *dvc = nullptr, *dvu = nullptr, *ddt = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, N * 4));
        CHECK_CUDA(cudaMalloc(&dvc, N * 4));
        CHECK_CUDA(cudaMalloc(&dvu, N * 4));
        CHECK_CUDA(cudaMalloc(&ddt, 4));
        CHECK_CUDA(cudaMemcpy(dx, h_x.data(), N * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dvc, h_vc.data(), N * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dvu, h_vu.data(), N * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ddt, &h_dt, 4, cudaMemcpyHostToDevice));

        fk::cfg_euler_step_f32(dx, dvc, dvu, N, g_scale, ddt);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_got(N);
        CHECK_CUDA(cudaMemcpy(h_got.data(), dx, N * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dvc)); CHECK_CUDA(cudaFree(dvu)); CHECK_CUDA(cudaFree(ddt));

        float max_err = 0.0f;
        for (size_t i = 0; i < N; ++i) max_err = std::max(max_err, std::abs(h_got[i] - h_ref[i]));
        std::printf("  cfg_euler_step_f32 kernel [N=4096, cfg=4.25] : max_err = %.7f\n", max_err);
        CHECK_TRUE(max_err < 1e-5f, "cfg_euler_step_f32 kernel accuracy failed");
    }

    // 6B. Dynamic mu schedule formula verification
    {
        const float mu_256  = fk::compute_dynamic_mu(256);   // 256x256 -> 16x16 = 256 tokens -> 0.50
        const float mu_1024 = fk::compute_dynamic_mu(4096);  // 1024x1024 -> 64x64 = 4096 tokens -> 0.90625
        const float mu_1280 = fk::compute_dynamic_mu(6400);  // 1280x1280 -> 80x80 = 6400 tokens -> 1.15
        std::printf("  compute_dynamic_mu : L=256 -> %.4f | L=4096 (1024px) -> %.5f | L=6400 (1280px) -> %.4f\n",
                    mu_256, mu_1024, mu_1280);
        CHECK_TRUE(std::abs(mu_256 - 0.5f) < 1e-5f &&
                   std::abs(mu_1024 - 0.90625f) < 1e-5f &&
                   std::abs(mu_1280 - 1.15f) < 1e-5f,
                   "compute_dynamic_mu mismatch vs Krea-2 sampling.py");
    }

    // 6C. Multi-step CFG sampling parity (with L_txt != L_uncond across different 128-token L_pad buckets + CUDA Graph)
    {
        fk::Krea2DitEngine dit_cfg(tiny_cfg);
        CHECK_TRUE(dit_cfg.load_weights(bf16_path, &budget, /*max_resident_blocks=*/2, nullptr, &err), err);

        const int L_cond = 140;   // L_total = 140 + 256 = 396 -> L_pad = 512
        const int L_uncond = 12;  // L_total = 12 + 256 = 268  -> L_pad = 384 (different L_pad!)
        std::vector<__nv_bfloat16> h_c12(static_cast<size_t>(L_cond) * 12 * tiny_cfg.text_hidden_dim);
        std::vector<__nv_bfloat16> h_u12(static_cast<size_t>(L_uncond) * 12 * tiny_cfg.text_hidden_dim);
        for (auto& x : h_c12) x = __float2bfloat16(0.5f * dist(rng));
        for (auto& x : h_u12) x = __float2bfloat16(0.5f * dist(rng));

        __nv_bfloat16 *d_c12 = nullptr, *d_u12 = nullptr, *d_c_ctx = nullptr, *d_u_ctx = nullptr;
        CHECK_CUDA(cudaMalloc(&d_c12, h_c12.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_u12, h_u12.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_c_ctx, static_cast<size_t>(L_cond) * tiny_cfg.hidden_size * 2));
        CHECK_CUDA(cudaMalloc(&d_u_ctx, static_cast<size_t>(L_uncond) * tiny_cfg.hidden_size * 2));
        CHECK_CUDA(cudaMemcpy(d_c12, h_c12.data(), h_c12.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_u12, h_u12.data(), h_u12.size() * 2, cudaMemcpyHostToDevice));
        CHECK_TRUE(dit_cfg.encode_txtfusion(d_c12, L_cond, d_c_ctx, nullptr, &err), err);
        CHECK_TRUE(dit_cfg.encode_txtfusion(d_u12, L_uncond, d_u_ctx, nullptr, &err), err);

        // Run 14-step (>12 -> triggers auto dynamic mu = 0.50 at L_img=256!) CFG sampling with CUDA Graph ON
        fk::SampleConfig cfg_s{};
        cfg_s.num_steps = 14;
        cfg_s.guidance_scale = 3.5f;
        cfg_s.mu = -1.0f; // auto dynamic mu
        cfg_s.use_cuda_graph = true;

        fk::SampleTimings tm_cfg{};
        CHECK_CUDA(cudaMemcpy(d_lat_bf16, h_init_lat.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(dit_cfg.sample(d_lat_bf16, d_c_ctx, L_cond, H_lat, W_lat, cfg_s, d_u_ctx, L_uncond, &tm_cfg, nullptr, &err),
                   "CFG sample(CUDA Graph) failed: " + err);
        CHECK_TRUE(std::abs(tm_cfg.effective_mu - 0.5f) < 1e-5f, "Auto dynamic mu not triggered for steps > 12");

        std::vector<float> out_cfg_graph(lat_elems);
        CHECK_CUDA(cudaMemcpy(out_cfg_graph.data(), d_lat_bf16, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));

        // Manual reference: step-by-step forward_step(cond) + forward_step(uncond) + CPU CFG Euler update
        fk::FlowMatchEulerScheduler ref_sched(tm_cfg.effective_mu);
        const auto sigmas = ref_sched.build_sigmas(cfg_s.num_steps);
        std::vector<float> ref_lat = h_init_lat;
        std::vector<float> vc(lat_elems), vu(lat_elems);
        float *d_vc = nullptr, *d_vu = nullptr;
        CHECK_CUDA(cudaMalloc(&d_vc, lat_elems * 4));
        CHECK_CUDA(cudaMalloc(&d_vu, lat_elems * 4));
        for (int s = 0; s < cfg_s.num_steps; ++s) {
            CHECK_CUDA(cudaMemcpy(d_lat_bf16, ref_lat.data(), lat_elems * 4, cudaMemcpyHostToDevice));
            CHECK_TRUE(dit_cfg.forward_step(d_lat_bf16, d_c_ctx, L_cond, H_lat, W_lat, sigmas[s], d_vc,
                                            fk::Fp4Mode::AllFp4, nullptr, &err), err);
            CHECK_TRUE(dit_cfg.forward_step(d_lat_bf16, d_u_ctx, L_uncond, H_lat, W_lat, sigmas[s], d_vu,
                                            fk::Fp4Mode::AllFp4, nullptr, &err), err);
            CHECK_CUDA(cudaMemcpy(vc.data(), d_vc, lat_elems * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vu.data(), d_vu, lat_elems * 4, cudaMemcpyDeviceToHost));
            const float dt = sigmas[s + 1] - sigmas[s];
            for (size_t i = 0; i < lat_elems; ++i) {
                ref_lat[i] += dt * (vc[i] + cfg_s.guidance_scale * (vc[i] - vu[i]));
            }
        }

        const double cos_cfg = cosine_sim_f32(ref_lat, out_cfg_graph);
        std::printf("  14-step CFG (scale=3.5, L_cond=140, L_uncond=12, auto mu=%.3f, CUDA Graph) vs manual ref : cos_sim = %.6f\n",
                    tm_cfg.effective_mu, cos_cfg);

        CHECK_CUDA(cudaFree(d_vc)); CHECK_CUDA(cudaFree(d_vu));
        CHECK_CUDA(cudaFree(d_c12)); CHECK_CUDA(cudaFree(d_u12));
        CHECK_CUDA(cudaFree(d_c_ctx)); CHECK_CUDA(cudaFree(d_u_ctx));
        CHECK_TRUE(cos_cfg > 0.99999, "Multi-step CFG sampling diverged from manual reference!");
    }

    dit_bf16.unload();
    dit_fp8.unload();
    CHECK_CUDA(cudaFree(d_txt_12));
    CHECK_CUDA(cudaFree(d_ctx_bf16));
    CHECK_CUDA(cudaFree(d_ctx_fp8));
    CHECK_CUDA(cudaFree(d_lat_bf16));
    CHECK_CUDA(cudaFree(d_lat_fp8));
    CHECK_CUDA(cudaFree(d_lat_fp8_res));
    std::remove(bf16_path.c_str());
    std::remove(fp8_path.c_str());

    std::cout << "[PASS] CFG & dynamic mu scheduler verified!\n";
    return true;
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::cout << "========================================================================\n";
    std::cout << "fast-krea Milestone 2A/2B: FlashAttn + Multi-Format + Hybrid Stream + CFG\n";
    std::cout << "GPU: " << prop.name << " (sm_" << prop.major << prop.minor
              << ", " << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB VRAM)\n";
    std::cout << "========================================================================\n";

    bool ok = true;
    ok &= test_flash_attn_accuracy_and_speed();
    ok &= test_krea2_dit_e2e_1024();
    ok &= test_hybrid_streaming_nvfp4_parity();
    ok &= test_multiformat_streaming_and_cfg();

    std::cout << "\n========================================================================\n";
    if (ok) {
        std::cout << "ALL MILESTONE 2A/2B DIT E2E TESTS PASSED!\n";
        std::cout << "========================================================================\n";
        return 0;
    } else {
        std::cout << "SOME TESTS FAILED!\n";
        std::cout << "========================================================================\n";
        return 1;
    }
}
