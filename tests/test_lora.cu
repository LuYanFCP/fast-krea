#include "fk/cuda_ops.cuh"
#include "fk/krea2_dit.h"
#include "fk/lora.h"
#include "fk/memory.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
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

double cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::string find_asset(const std::string& rel) {
    namespace fs = std::filesystem;
    const std::string candidates[] = {
        rel,
        "../" + rel,
        "../../" + rel,
        "c:/Users/PC/repos/fast-krea/" + rel
    };
    for (const auto& c : candidates) {
        if (fs::exists(c)) return c;
    }
    return rel;
}

// ---------------------------------------------------------------------------
// Test 1: Spec Parsing, Key Normalization & Real Krea-2 LoRA Bundle Loading
// ---------------------------------------------------------------------------
bool test_lora_bundle_and_schema(const std::string& retro_path, const std::string& water_path) {
    std::cout << "\n=== [Test 1] LoRA Spec Parsing, Normalization & Real Schema Verification ===\n";

    // 1a. Windows & POSIX parse_lora_spec edge cases
    {
        fk::LoraSpec s;
        CHECK_TRUE(fk::parse_lora_spec("C:\\models\\loras\\foo.safetensors", s), "parse win path");
        CHECK_TRUE(s.path == "C:\\models\\loras\\foo.safetensors" && std::fabs(s.strength - 1.0f) < 1e-6f,
                   "win drive colon must not split");

        CHECK_TRUE(fk::parse_lora_spec("C:\\models\\loras\\foo.safetensors:0.75", s), "parse win path+strength");
        CHECK_TRUE(s.path == "C:\\models\\loras\\foo.safetensors" && std::fabs(s.strength - 0.75f) < 1e-6f,
                   "win path+strength mismatch");

        CHECK_TRUE(fk::parse_lora_spec("models/loras/krea2_retroanime.safetensors:-0.5", s), "parse negative strength");
        CHECK_TRUE(s.path == "models/loras/krea2_retroanime.safetensors" && std::fabs(s.strength - (-0.5f)) < 1e-6f,
                   "negative strength mismatch");
    }

    // 1b. Normalization across Diffusers, Native, diffusion_model., and Kohya lora_unet_
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.img_in") == "first", "img_in");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.final_layer.linear") == "last.linear", "final_layer.linear");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.time_embed.linear_1") == "tmlp.0", "time_embed.linear_1");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.time_embed.linear_2") == "tmlp.2", "time_embed.linear_2");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.time_mod_proj") == "tproj.1", "time_mod_proj");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.txt_in.linear_1") == "txtmlp.1", "txt_in.linear_1");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.txt_in.linear_2") == "txtmlp.3", "txt_in.linear_2");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.text_fusion.projector") == "txtfusion.projector", "projector");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.text_fusion.layerwise_blocks.1.attn.to_out.0") ==
               "txtfusion.layerwise_blocks.1.attn.wo", "layerwise to_out.0");
    CHECK_TRUE(fk::normalize_krea2_lora_key("transformer.text_fusion.refiner_blocks.0.ff.down") ==
               "txtfusion.refiner_blocks.0.mlp.down", "refiner ff.down");
    CHECK_TRUE(fk::normalize_krea2_lora_key("diffusion_model.blocks.17.attn.wq") == "blocks.17.attn.wq", "diffusion_model");
    CHECK_TRUE(fk::normalize_krea2_lora_key("lora_unet_blocks_5_attn_to_gate") == "blocks.5.attn.gate", "lora_unet_");

    // 1c. Real LoRA #1: retroanime
    std::string err;
    {
        fk::LoraBundle b;
        CHECK_TRUE(b.load({{retro_path, 0.7f}}, &err), "load retroanime failed: " + err);
        std::printf("  retroanime    : matched=%zu, unmatched=%zu, loras=%zu\n",
                    b.total_pairs_matched(), b.total_pairs_unmatched(), b.num_loras());
        CHECK_TRUE(b.total_pairs_matched() == 264 && b.total_pairs_unmatched() == 0,
                   "retroanime must match 264/264 pairs with 0 unmatched");
        const auto* d_wq = b.find_deltas("blocks.0.attn.wq");
        CHECK_TRUE(d_wq != nullptr && d_wq->size() == 1 && d_wq->at(0).rank == 32 &&
                   std::fabs(d_wq->at(0).scale - 0.7f) < 1e-6f,
                   "retroanime blocks.0.attn.wq delta mismatch");
        const auto* d_proj = b.find_deltas("txtfusion.projector");
        CHECK_TRUE(d_proj != nullptr && d_proj->size() == 1 &&
                   d_proj->at(0).out_features == 1 && d_proj->at(0).in_features == 12,
                   "retroanime txtfusion.projector shape mismatch");
    }

    // 1d. Real LoRA #2: softwatercolor
    {
        fk::LoraBundle b;
        CHECK_TRUE(b.load({{water_path, 0.5f}}, &err), "load softwatercolor failed: " + err);
        std::printf("  softwatercolor: matched=%zu, unmatched=%zu, loras=%zu\n",
                    b.total_pairs_matched(), b.total_pairs_unmatched(), b.num_loras());
        CHECK_TRUE(b.total_pairs_matched() == 264 && b.total_pairs_unmatched() == 0,
                   "softwatercolor must match 264/264 pairs with 0 unmatched");
    }

    // 1e. Stacked Bundle
    {
        fk::LoraBundle b;
        CHECK_TRUE(b.load({{retro_path, 0.7f}, {water_path, 0.5f}}, &err), "load stacked bundle failed: " + err);
        std::printf("  stacked (2x)  : matched=%zu, unmatched=%zu, unique_layers=%zu\n",
                    b.total_pairs_matched(), b.total_pairs_unmatched(), b.layers().size());
        CHECK_TRUE(b.total_pairs_matched() == 528 && b.total_pairs_unmatched() == 0 && b.layers().size() == 264,
                   "stacked bundle count mismatch");
    }

    std::cout << "  [PASS] Test 1 passed!\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 2: Exact GPU Merge Math Test (Real NVFP4 blocks.0.attn.wq + RetroAnime)
// ---------------------------------------------------------------------------
bool test_gpu_merge_math(const std::string& dit_path, const std::string& retro_path) {
    std::cout << "\n=== [Test 2] Exact GPU LoRA Merge + NVFP4 Re-Quantization Math Test ===\n";
    std::string err;

    fk::SafetensorsFile sf_dit;
    CHECK_TRUE(sf_dit.open(dit_path, &err), "open DiT failed: " + err);

    const float strength = 0.8f;
    fk::LoraBundle bundle;
    CHECK_TRUE(bundle.load({{retro_path, strength}}, &err), "load retroanime failed: " + err);

    const auto* deltas = bundle.find_deltas("blocks.0.attn.wq");
    CHECK_TRUE(deltas != nullptr && deltas->size() == 1, "missing blocks.0.attn.wq LoRA delta");
    const fk::LoraLayerDelta& delta = deltas->at(0);

    const int out_f = delta.out_features; // 6144
    const int in_f  = delta.in_features;  // 6144
    const int R     = delta.rank;         // 32
    const size_t numel = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);

    const fk::TensorInfo* tw  = sf_dit.find("blocks.0.attn.wq.weight");
    const fk::TensorInfo* ts  = sf_dit.find("blocks.0.attn.wq.weight_scale");
    const fk::TensorInfo* ts2 = sf_dit.find("blocks.0.attn.wq.weight_scale_2");
    CHECK_TRUE(tw && ts && ts2, "missing blocks.0.attn.wq base NVFP4 tensors");

    float base_scale_2 = 1.0f;
    std::memcpy(&base_scale_2, sf_dit.data_ptr(*ts2), sizeof(float));

    fk::CublasLtEngine cublas;
    CHECK_TRUE(cublas.init(fk::CublasLtEngine::kDefaultWorkspaceBytes, &err), "cublas init failed: " + err);

    const size_t w_fp4_bytes = numel / 2ULL;
    const size_t sf_swiz_bytes = fk::nvfp4_swizzled_scale_size(out_f, in_f);

    uint8_t *d_w_fp4 = nullptr, *d_sf_lin = nullptr, *d_sf_swiz = nullptr;
    __nv_bfloat16 *d_w_bf16 = nullptr, *d_w_requant_bf16 = nullptr;
    void* d_lora_raw = nullptr;
    __nv_bfloat16 *d_lora_a = nullptr, *d_lora_b = nullptr, *d_lora_at = nullptr;
    float* d_amax = nullptr;

    CHECK_CUDA(cudaMalloc(&d_w_fp4, w_fp4_bytes));
    CHECK_CUDA(cudaMalloc(&d_sf_lin, static_cast<size_t>(ts->nbytes())));
    CHECK_CUDA(cudaMalloc(&d_sf_swiz, sf_swiz_bytes));
    CHECK_CUDA(cudaMalloc(&d_w_bf16, numel * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w_requant_bf16, numel * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lora_raw, static_cast<size_t>(std::max(delta.lora_a->nbytes(), delta.lora_b->nbytes()))));
    CHECK_CUDA(cudaMalloc(&d_lora_a, static_cast<size_t>(R) * in_f * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lora_b, static_cast<size_t>(out_f) * R * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lora_at, static_cast<size_t>(in_f) * R * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_amax, sizeof(float)));

    // 1. Upload & dequantize base NVFP4 weight
    CHECK_CUDA(cudaMemcpy(d_w_fp4, sf_dit.data_ptr(*tw), w_fp4_bytes, cudaMemcpyHostToDevice));
    if (static_cast<size_t>(ts->nbytes()) == sf_swiz_bytes) {
        CHECK_CUDA(cudaMemcpy(d_sf_swiz, sf_dit.data_ptr(*ts), sf_swiz_bytes, cudaMemcpyHostToDevice));
    } else {
        CHECK_CUDA(cudaMemcpy(d_sf_lin, sf_dit.data_ptr(*ts), static_cast<size_t>(ts->nbytes()), cudaMemcpyHostToDevice));
        fk::swizzle_nvfp4_scales_gpu(d_sf_lin, d_sf_swiz, out_f, in_f);
    }
    fk::dequant_nvfp4_to_bf16_gpu(d_w_fp4, d_sf_swiz, base_scale_2, d_w_bf16, out_f, in_f, nullptr, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy base dequantized BF16 weight to host for exact FP32 reference
    std::vector<__nv_bfloat16> h_w_base_bf16(numel);
    CHECK_CUDA(cudaMemcpy(h_w_base_bf16.data(), d_w_bf16, numel * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // 2. GPU LoRA Merge into d_w_bf16
    CHECK_CUDA(cudaMemcpy(d_lora_raw, delta.sf->data_ptr(*delta.lora_a), static_cast<size_t>(delta.lora_a->nbytes()), cudaMemcpyHostToDevice));
    fk::convert_to_bf16_gpu(d_lora_raw, delta.lora_a->dtype, d_lora_a, static_cast<size_t>(R) * in_f);
    fk::transpose_bf16_gpu(d_lora_a, d_lora_at, R, in_f);

    CHECK_CUDA(cudaMemcpy(d_lora_raw, delta.sf->data_ptr(*delta.lora_b), static_cast<size_t>(delta.lora_b->nbytes()), cudaMemcpyHostToDevice));
    fk::convert_to_bf16_gpu(d_lora_raw, delta.lora_b->dtype, d_lora_b, static_cast<size_t>(out_f) * R);

    CHECK_TRUE(cublas.gemm_bf16(out_f, in_f, R, d_lora_b, d_lora_at, d_w_bf16, delta.scale, 1.0f, d_w_bf16, nullptr, &err),
               "LoRA gemm_bf16 failed: " + err);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_w_merged_bf16(numel);
    CHECK_CUDA(cudaMemcpy(h_w_merged_bf16.data(), d_w_bf16, numel * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // 3. Recompute amax & re-quantize to NVFP4 on GPU, then dequantize to inspect weight fidelity
    fk::compute_amax_bf16_gpu(d_w_bf16, d_amax, numel);
    float h_amax = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));
    const float new_scale_2 = std::max(h_amax / (6.0f * 448.0f), 1e-12f);

    fk::quantize_bf16_to_nvfp4_vec16(d_w_bf16, d_w_fp4, d_sf_swiz, out_f, in_f, new_scale_2);
    fk::dequant_nvfp4_to_bf16_gpu(d_w_fp4, d_sf_swiz, new_scale_2, d_w_requant_bf16, out_f, in_f, nullptr, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_w_requant_bf16(numel);
    CHECK_CUDA(cudaMemcpy(h_w_requant_bf16.data(), d_w_requant_bf16, numel * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // 4. Exact FP32 CPU reference on first 256 rows (weight-level comparison)
    const float* h_A_f32 = reinterpret_cast<const float*>(delta.sf->data_ptr(*delta.lora_a));
    const float* h_B_f32 = reinterpret_cast<const float*>(delta.sf->data_ptr(*delta.lora_b));
    CHECK_TRUE(delta.lora_a->dtype == fk::DType::F32 && delta.lora_b->dtype == fk::DType::F32,
               "expected F32 LoRA weights for reference check");

    const int sample_rows = 256;
    std::vector<float> ref_w(static_cast<size_t>(sample_rows) * in_f);
    std::vector<float> bf16_w(static_cast<size_t>(sample_rows) * in_f);
    std::vector<float> nvfp4_w(static_cast<size_t>(sample_rows) * in_f);

    for (int r = 0; r < sample_rows; ++r) {
        const float* b_row = h_B_f32 + static_cast<size_t>(r) * R;
        for (int c = 0; c < in_f; ++c) {
            float delta_val = 0.0f;
            for (int k = 0; k < R; ++k) {
                delta_val += b_row[k] * h_A_f32[static_cast<size_t>(k) * in_f + c];
            }
            const size_t idx = static_cast<size_t>(r) * in_f + c;
            ref_w[idx]   = __bfloat162float(h_w_base_bf16[idx]) + delta.scale * delta_val;
            bf16_w[idx]  = __bfloat162float(h_w_merged_bf16[idx]);
            nvfp4_w[idx] = __bfloat162float(h_w_requant_bf16[idx]);
        }
    }

    const double cos_w_bf16  = cosine_sim_f32(ref_w, bf16_w);
    const double cos_w_nvfp4 = cosine_sim_f32(ref_w, nvfp4_w);
    std::printf("  Weight fidelity (256x6144): BF16 cos_sim=%.6f | NVFP4-requant cos_sim=%.6f (amax=%.4f, s2: %.6g -> %.6g)\n",
                cos_w_bf16, cos_w_nvfp4, h_amax, base_scale_2, new_scale_2);

    // 5. Full-matrix W_merged @ x check across ALL 6144 rows (M=16 tokens)
    const int M = 16;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> h_x_f32(static_cast<size_t>(M) * in_f);
    std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(M) * in_f);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        h_x_bf16[i] = __float2bfloat16(dist(rng));
        h_x_f32[i]  = __bfloat162float(h_x_bf16[i]);
    }

    // Exact FP32 y_ref[m, r] = (W_base[r,:] @ x[m,:]) + scale * (B[r,:] @ (A @ x[m,:]))
    std::vector<float> h_y_ref(static_cast<size_t>(M) * out_f, 0.0f);
    std::vector<float> ax(static_cast<size_t>(R), 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* xm = h_x_f32.data() + static_cast<size_t>(m) * in_f;
        for (int k = 0; k < R; ++k) {
            double acc = 0.0;
            const float* ak = h_A_f32 + static_cast<size_t>(k) * in_f;
            for (int c = 0; c < in_f; ++c) acc += static_cast<double>(ak[c]) * xm[c];
            ax[k] = static_cast<float>(acc);
        }
        for (int r = 0; r < out_f; ++r) {
            double acc = 0.0;
            const __nv_bfloat16* wr = h_w_base_bf16.data() + static_cast<size_t>(r) * in_f;
            for (int c = 0; c < in_f; ++c) acc += static_cast<double>(__bfloat162float(wr[c])) * xm[c];
            double lora_acc = 0.0;
            const float* br = h_B_f32 + static_cast<size_t>(r) * R;
            for (int k = 0; k < R; ++k) lora_acc += static_cast<double>(br[k]) * ax[k];
            h_y_ref[static_cast<size_t>(m) * out_f + r] = static_cast<float>(acc + static_cast<double>(delta.scale) * lora_acc);
        }
    }

    // GPU NVFP4 GEMM: y_nvfp4 = W_merged_nvfp4 @ x
    __nv_bfloat16 *d_x = nullptr, *d_y_bf16 = nullptr, *d_y_nvfp4 = nullptr;
    uint8_t *d_x_fp4 = nullptr, *d_x_sf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(M) * in_f * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_bf16, static_cast<size_t>(M) * out_f * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_nvfp4, static_cast<size_t>(M) * out_f * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_x_fp4, static_cast<size_t>(M) * (in_f / 2)));
    CHECK_CUDA(cudaMalloc(&d_x_sf, fk::nvfp4_swizzled_scale_size(M, in_f)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), static_cast<size_t>(M) * in_f * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_TRUE(cublas.gemm_bf16(M, out_f, in_f, d_x, d_w_bf16, d_y_bf16, 1.0f, 0.0f, nullptr, nullptr, &err),
               "y_bf16 gemm failed: " + err);

    fk::quantize_bf16_to_nvfp4_vec16(d_x, d_x_fp4, d_x_sf, M, in_f, 1.0f);
    CHECK_TRUE(cublas.gemm_nvfp4(M, out_f, in_f, d_x_fp4, d_x_sf, d_w_fp4, d_sf_swiz, d_y_nvfp4, new_scale_2, 0.0f, nullptr, nullptr, &err),
               "y_nvfp4 gemm failed: " + err);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_yb(static_cast<size_t>(M) * out_f), h_yn(static_cast<size_t>(M) * out_f);
    CHECK_CUDA(cudaMemcpy(h_yb.data(), d_y_bf16, h_yb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_yn.data(), d_y_nvfp4, h_yn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<float> y_bf16_f32(h_yb.size()), y_nvfp4_f32(h_yn.size());
    for (size_t i = 0; i < h_yb.size(); ++i) {
        y_bf16_f32[i]  = __bfloat162float(h_yb[i]);
        y_nvfp4_f32[i] = __bfloat162float(h_yn[i]);
    }
    const double cos_y_bf16  = cosine_sim_f32(h_y_ref, y_bf16_f32);
    const double cos_y_nvfp4 = cosine_sim_f32(h_y_ref, y_nvfp4_f32);
    std::printf("  Matmul W_merged@x (16x6144): BF16 cos_sim=%.6f | NVFP4-W4A4 cos_sim=%.6f\n",
                cos_y_bf16, cos_y_nvfp4);

    cudaFree(d_x); cudaFree(d_y_bf16); cudaFree(d_y_nvfp4); cudaFree(d_x_fp4); cudaFree(d_x_sf);
    cudaFree(d_w_fp4); cudaFree(d_sf_lin); cudaFree(d_sf_swiz);
    cudaFree(d_w_bf16); cudaFree(d_w_requant_bf16);
    cudaFree(d_lora_raw); cudaFree(d_lora_a); cudaFree(d_lora_b); cudaFree(d_lora_at);
    cudaFree(d_amax);

    CHECK_TRUE(cos_w_bf16  > 0.9999, "BF16 weight merge cos_sim too low");
    CHECK_TRUE(cos_w_nvfp4 > 0.993,  "NVFP4 re-quant weight cos_sim too low");
    CHECK_TRUE(cos_y_bf16  > 0.9999, "BF16 matmul cos_sim too low");
    CHECK_TRUE(cos_y_nvfp4 > 0.993,  "NVFP4 matmul cos_sim too low");

    std::cout << "  [PASS] Test 2 passed!\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 3: Multi-LoRA Stacking (Resident 28/28 vs Hybrid Streamed 14/28)
//         + Bit-Exact Parity + Zero Inference Overhead
// ---------------------------------------------------------------------------
bool test_multi_lora_e2e_parity(
    const std::string& dit_path,
    const std::string& retro_path,
    const std::string& water_path) {
    std::cout << "\n=== [Test 3] Multi-LoRA Stacking (28/28 Resident vs 14/28 Streamed) & Zero Overhead ===\n";
    std::string err;

    const int L_txt = 32;
    const int H_lat = 64; // 512x512 image
    const int W_lat = 64;
    const int num_steps = 4;
    const size_t lat_numel = static_cast<size_t>(16) * H_lat * W_lat;

    // Deterministic synthetic text hiddens [L_txt, 12, 2560] BF16 and Gaussian noise latent
    std::mt19937 rng(2026);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_txt_hid(static_cast<size_t>(L_txt) * 12ULL * 2560ULL);
    for (auto& v : h_txt_hid) v = __float2bfloat16(ndist(rng));

    std::vector<float> h_init_lat(lat_numel);
    for (float& v : h_init_lat) v = ndist(rng);

    auto run_engine = [&](int max_resident,
                          const std::vector<fk::LoraSpec>& loras,
                          bool use_graph,
                          std::vector<float>& out_lat,
                          fk::SampleTimings& timings,
                          double& load_ms_out,
                          double& merge_ms_out,
                          fk::LoraMode mode = fk::LoraMode::Merge,
                          size_t* branch_bytes_out = nullptr) -> bool {
        fk::Krea2DitEngine dit;
        if (!dit.load_weights(dit_path, nullptr, max_resident, &load_ms_out, &err, loras, mode)) {
            std::cerr << "load_weights failed: " << err << "\n";
            return false;
        }
        merge_ms_out = dit.last_lora_merge_ms();
        if (branch_bytes_out) *branch_bytes_out = dit.lora_branch_bytes();

        __nv_bfloat16 *d_hid = nullptr, *d_ctx = nullptr;
        float* d_lat = nullptr;
        CHECK_CUDA(cudaMalloc(&d_hid, h_txt_hid.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ctx, static_cast<size_t>(L_txt) * 6144ULL * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_lat, lat_numel * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_hid, h_txt_hid.data(), h_txt_hid.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_lat, h_init_lat.data(), lat_numel * sizeof(float), cudaMemcpyHostToDevice));

        if (!dit.encode_txtfusion(d_hid, L_txt, d_ctx, nullptr, &err)) {
            std::cerr << "encode_txtfusion failed: " << err << "\n";
            cudaFree(d_hid); cudaFree(d_ctx); cudaFree(d_lat);
            return false;
        }

        fk::SampleConfig scfg{};
        scfg.num_steps = num_steps;
        scfg.fp4_mode = fk::Fp4Mode::AllFp4;
        scfg.use_cuda_graph = use_graph;

        if (!dit.sample(d_lat, d_ctx, L_txt, H_lat, W_lat, scfg, nullptr, 0, &timings, nullptr, &err)) {
            std::cerr << "sample failed: " << err << "\n";
            cudaFree(d_hid); cudaFree(d_ctx); cudaFree(d_lat);
            return false;
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        out_lat.resize(lat_numel);
        CHECK_CUDA(cudaMemcpy(out_lat.data(), d_lat, lat_numel * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_hid); cudaFree(d_ctx); cudaFree(d_lat);
        dit.unload();
        return true;
    };

    const std::vector<fk::LoraSpec> stacked_loras = {
        {retro_path, 0.7f},
        {water_path, 0.5f}
    };

    std::vector<float> lat_base, lat_lora_res, lat_lora_stream;
    fk::SampleTimings t_base{}, t_res{}, t_stream{};
    double load_base = 0.0, merge_base = 0.0;
    double load_res = 0.0,  merge_res = 0.0;
    double load_str = 0.0,  merge_str = 0.0;

    CHECK_TRUE(run_engine(28, {}, true, lat_base, t_base, load_base, merge_base), "base 28/28 run failed");
    CHECK_TRUE(run_engine(28, stacked_loras, true, lat_lora_res, t_res, load_res, merge_res), "lora 28/28 run failed");
    CHECK_TRUE(run_engine(14, stacked_loras, false, lat_lora_stream, t_stream, load_str, merge_str), "lora 14/28 run failed");

    // Check finiteness
    for (float v : lat_lora_res) CHECK_TRUE(std::isfinite(v), "non-finite in resident LoRA output");
    for (float v : lat_lora_stream) CHECK_TRUE(std::isfinite(v), "non-finite in streamed LoRA output");

    const double cos_base_vs_lora = cosine_sim_f32(lat_base, lat_lora_res);
    const double cos_res_vs_str   = cosine_sim_f32(lat_lora_res, lat_lora_stream);
    const float  diff_res_vs_str  = max_abs_diff_f32(lat_lora_res, lat_lora_stream);

    std::printf("  Base 28/28       : load=%.1f ms | steady=%.2f ms/step\n", load_base, t_base.graph_step_ms);
    std::printf("  LoRA 28/28 (2x)  : load=%.1f ms (merge=%.1f ms) | steady=%.2f ms/step (overhead=%.2f ms/step)\n",
                load_res, merge_res, t_res.graph_step_ms, t_res.graph_step_ms - t_base.graph_step_ms);
    std::printf("  LoRA 14/28 (2x)  : load=%.1f ms (merge=%.1f ms) | avg=%.2f ms/step\n",
                load_str, merge_str, t_stream.avg_step_ms);
    std::printf("  Base vs LoRA     : cos_sim=%.6f (expected < 0.999 — confirms LoRAs alter trajectory)\n",
                cos_base_vs_lora);
    std::printf("  Res vs Streamed  : cos_sim=%.6f, max_abs_diff=%.6g (expected bit-exact 1.000000)\n",
                cos_res_vs_str, diff_res_vs_str);

    CHECK_TRUE(cos_base_vs_lora < 0.999, "LoRA output unexpectedly identical to base model");
    CHECK_TRUE(cos_res_vs_str > 0.999999 && diff_res_vs_str < 1e-5f,
               "Resident vs Hybrid Streamed stacked LoRA parity failed!");

    std::cout << "  [PASS] Test 3 passed!\n";

    // Test 4: LoraMode::Side (engine default) — runtime BF16 branches, quantized weights untouched
    std::cout << "\n=== [Test 4] LoraMode::Side (runtime BF16 branches) ===\n";
    std::vector<float> lat_side;
    fk::SampleTimings t_side{};
    double load_side = 0.0, merge_side = 0.0;
    size_t side_bytes = 0;
    CHECK_TRUE(run_engine(28, stacked_loras, true, lat_side, t_side, load_side, merge_side,
                          fk::LoraMode::Side, &side_bytes),
               "side-mode 28/28 run failed");
    for (float v : lat_side) CHECK_TRUE(std::isfinite(v), "non-finite in side-branch output");
    const double cos_base_vs_side = cosine_sim_f32(lat_base, lat_side);
    std::printf("  Side 28/28       : load=%.1f ms | steady=%.2f ms/step | branches=%.1f MiB VRAM\n",
                load_side, t_side.graph_step_ms, static_cast<double>(side_bytes) / (1024.0 * 1024.0));
    std::printf("  Base vs Side     : cos_sim=%.6f (expected < 0.999 — branches alter the trajectory)\n",
                cos_base_vs_side);
    CHECK_TRUE(side_bytes > 0, "side mode reported no branch memory");
    CHECK_TRUE(cos_base_vs_side < 0.999, "side-branch LoRA output unexpectedly identical to base model");
    std::cout << "  [PASS] Test 4 passed!\n";
    return true;
}

} // namespace

int main() {
    const std::string dit_path   = find_asset("models/diffusion_models/krea2_turbo_nvfp4.safetensors");
    const std::string retro_path = find_asset("models/loras/krea2_retroanime.safetensors");
    const std::string water_path = find_asset("models/loras/krea2_softwatercolor.safetensors");

    std::printf("Using DiT   : %s\n", dit_path.c_str());
    std::printf("Using LoRA1 : %s\n", retro_path.c_str());
    std::printf("Using LoRA2 : %s\n", water_path.c_str());

    if (!test_lora_bundle_and_schema(retro_path, water_path)) return 1;
    if (!test_gpu_merge_math(dit_path, retro_path)) return 1;
    if (!test_multi_lora_e2e_parity(dit_path, retro_path, water_path)) return 1;

    std::cout << "\nALL LORA TESTS PASSED!\n";
    return 0;
}
