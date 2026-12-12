#include "fk/qwen3_encoder.h"
#include "fk/qwen3_tokenizer.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Independent IEEE/OCP FP8 E4M3FN -> FP32 decoder for CPU reference verification.
float fp8_e4m3_to_f32(uint8_t bits) noexcept {
    const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
    const int exp = (bits >> 3) & 0x0Fu;
    const int man = bits & 0x07u;
    if (exp == 0x0F && man == 0x07) return NAN;
    if (exp == 0) {
        return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

// Independent textbook FP32 CPU reference of Qwen3 layers 0..1 (produces HF hidden_states[2]).
bool run_cpu_fp32_2layer_ref(
    const fk::SafetensorsFile& sf,
    const std::vector<int32_t>& tokens,
    std::vector<float>& out_h) {
    constexpr int D = 2560;
    constexpr int I = 9728;
    constexpr int HQ = 32;
    constexpr int HKV = 8;
    constexpr int HD = 128;
    constexpr int QDIM = HQ * HD;
    constexpr int KVDIM = HKV * HD;
    constexpr float EPS = 1e-6f;
    constexpr double THETA = 5000000.0;

    const int L = static_cast<int>(tokens.size());
    out_h.assign(static_cast<size_t>(L) * D, 0.0f);

    const auto* emb_ti = sf.find("model.embed_tokens.weight");
    if (!emb_ti) return false;
    const auto* emb = reinterpret_cast<const uint16_t*>(sf.data_ptr(*emb_ti));
    for (int t = 0; t < L; ++t) {
        for (int d = 0; d < D; ++d) {
            out_h[static_cast<size_t>(t) * D + d] = bf16_bits_to_f32(emb[static_cast<size_t>(tokens[t]) * D + d]);
        }
    }

    auto rms_norm = [](const std::vector<float>& x, const uint16_t* w, std::vector<float>& y, int rows, int dim) {
        y.resize(static_cast<size_t>(rows) * dim);
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double v = x[static_cast<size_t>(r) * dim + d];
                sq += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / dim + EPS));
            for (int d = 0; d < dim; ++d) {
                y[static_cast<size_t>(r) * dim + d] =
                    x[static_cast<size_t>(r) * dim + d] * inv * bf16_bits_to_f32(w[d]);
            }
        }
    };

    auto fp8_matvec = [&](const std::string& w_name, const std::string& s_name,
                          const std::vector<float>& x, std::vector<float>& y,
                          int M, int N, int K, bool accumulate) -> bool {
        const auto* w_ti = sf.find(w_name);
        const auto* s_ti = sf.find(s_name);
        if (!w_ti || !s_ti) return false;
        const uint8_t* w_ptr = sf.data_ptr(*w_ti);
        float scale = 1.0f;
        std::memcpy(&scale, sf.data_ptr(*s_ti), sizeof(float));
        if (!accumulate) y.assign(static_cast<size_t>(M) * N, 0.0f);

        // Precompute FP8 LUT for speed
        float lut[256];
        for (int b = 0; b < 256; ++b) lut[b] = fp8_e4m3_to_f32(static_cast<uint8_t>(b)) * scale;

        for (int n = 0; n < N; ++n) {
            const uint8_t* w_row = w_ptr + static_cast<size_t>(n) * K;
            for (int m = 0; m < M; ++m) {
                const float* x_row = x.data() + static_cast<size_t>(m) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += x_row[k] * lut[w_row[k]];
                }
                if (accumulate) y[static_cast<size_t>(m) * N + n] += acc;
                else y[static_cast<size_t>(m) * N + n] = acc;
            }
        }
        return true;
    };

    std::vector<float> xnorm, q, k, v, attn_ctx, gate, up;
    for (int layer = 0; layer < 2; ++layer) {
        const std::string pfx = "model.layers." + std::to_string(layer) + ".";
        const auto* in_ln = reinterpret_cast<const uint16_t*>(sf.data_ptr(pfx + "input_layernorm.weight"));
        const auto* po_ln = reinterpret_cast<const uint16_t*>(sf.data_ptr(pfx + "post_attention_layernorm.weight"));
        const auto* q_nm  = reinterpret_cast<const uint16_t*>(sf.data_ptr(pfx + "self_attn.q_norm.weight"));
        const auto* k_nm  = reinterpret_cast<const uint16_t*>(sf.data_ptr(pfx + "self_attn.k_norm.weight"));
        if (!in_ln || !po_ln || !q_nm || !k_nm) return false;

        rms_norm(out_h, in_ln, xnorm, L, D);
        if (!fp8_matvec(pfx + "self_attn.q_proj.weight", pfx + "self_attn.q_proj.weight_scale", xnorm, q, L, QDIM, D, false)) return false;
        if (!fp8_matvec(pfx + "self_attn.k_proj.weight", pfx + "self_attn.k_proj.weight_scale", xnorm, k, L, KVDIM, D, false)) return false;
        if (!fp8_matvec(pfx + "self_attn.v_proj.weight", pfx + "self_attn.v_proj.weight_scale", xnorm, v, L, KVDIM, D, false)) return false;

        // Per-head QK RMSNorm + NeoX half-split RoPE
        auto qk_norm_rope = [&](std::vector<float>& buf, const uint16_t* nw, int n_heads) {
            for (int t = 0; t < L; ++t) {
                for (int h = 0; h < n_heads; ++h) {
                    float* p = buf.data() + (static_cast<size_t>(t) * n_heads + h) * HD;
                    double sq = 0.0;
                    for (int d = 0; d < HD; ++d) sq += static_cast<double>(p[d]) * p[d];
                    const float inv = static_cast<float>(1.0 / std::sqrt(sq / HD + EPS));
                    for (int d = 0; d < HD; ++d) p[d] = p[d] * inv * bf16_bits_to_f32(nw[d]);
                    for (int i = 0; i < HD / 2; ++i) {
                        const double inv_f = 1.0 / std::pow(THETA, (2.0 * i) / HD);
                        const double ang = t * inv_f;
                        const float c = static_cast<float>(std::cos(ang));
                        const float s = static_cast<float>(std::sin(ang));
                        const float x1 = p[i], x2 = p[i + HD / 2];
                        p[i] = x1 * c - x2 * s;
                        p[i + HD / 2] = x2 * c + x1 * s;
                    }
                }
            }
        };
        qk_norm_rope(q, q_nm, HQ);
        qk_norm_rope(k, k_nm, HKV);

        // Causal 4:1 GQA attention
        attn_ctx.assign(static_cast<size_t>(L) * QDIM, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        for (int t = 0; t < L; ++t) {
            for (int hq = 0; hq < HQ; ++hq) {
                const int hkv = hq / 4;
                const float* qp = q.data() + (static_cast<size_t>(t) * HQ + hq) * HD;
                std::vector<float> scores(t + 1);
                float mx = -1e30f;
                for (int s = 0; s <= t; ++s) {
                    const float* kp = k.data() + (static_cast<size_t>(s) * HKV + hkv) * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                    scores[s] = dot * sc;
                    if (scores[s] > mx) mx = scores[s];
                }
                float denom = 0.0f;
                for (int s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - mx); denom += scores[s]; }
                float* op = attn_ctx.data() + (static_cast<size_t>(t) * HQ + hq) * HD;
                for (int s = 0; s <= t; ++s) {
                    const float w = scores[s] / denom;
                    const float* vp = v.data() + (static_cast<size_t>(s) * HKV + hkv) * HD;
                    for (int d = 0; d < HD; ++d) op[d] += w * vp[d];
                }
            }
        }

        if (!fp8_matvec(pfx + "self_attn.o_proj.weight", pfx + "self_attn.o_proj.weight_scale", attn_ctx, out_h, L, D, QDIM, true)) return false;

        rms_norm(out_h, po_ln, xnorm, L, D);
        if (!fp8_matvec(pfx + "mlp.gate_proj.weight", pfx + "mlp.gate_proj.weight_scale", xnorm, gate, L, I, D, false)) return false;
        if (!fp8_matvec(pfx + "mlp.up_proj.weight", pfx + "mlp.up_proj.weight_scale", xnorm, up, L, I, D, false)) return false;
        for (size_t idx = 0; idx < gate.size(); ++idx) {
            const float g = gate[idx];
            gate[idx] = (g / (1.0f + std::exp(-g))) * up[idx];
        }
        if (!fp8_matvec(pfx + "mlp.down_proj.weight", pfx + "mlp.down_proj.weight_scale", gate, out_h, L, D, I, true)) return false;
    }
    return true;
}

double mib(size_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double gib(size_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string tokenizer_dir =
        (argc > 1) ? argv[1] : "models/text_encoders/qwen3vl_tokenizer";
    const std::string model_path =
        (argc > 2) ? argv[2] : "models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors";

    std::cout << "=== fast-krea Qwen3-VL-4B FP8 Text Encoder + BPE Tokenizer Test ===\n\n";

    // ------------------------------------------------------------------------
    // 1. Tokenizer Verification
    // ------------------------------------------------------------------------
    fk::Qwen3Tokenizer tokenizer;
    std::string err;
    if (!tokenizer.load(tokenizer_dir, &err)) {
        std::cerr << "[FAIL] Tokenizer load failed: " << err << "\n";
        return 1;
    }

    std::cout << "[OK] Tokenizer loaded from: " << tokenizer_dir << "\n"
              << "     vocab_size=" << tokenizer.vocab_size()
              << ", merges=" << tokenizer.num_merges()
              << ", added_tokens=" << tokenizer.num_added_tokens() << "\n";

    const auto prefix_ids = tokenizer.encode(fk::Qwen3Tokenizer::kKrea2PromptPrefix);
    const auto suffix_ids = tokenizer.encode(fk::Qwen3Tokenizer::kKrea2PromptSuffix);

    std::cout << "\n[Check] Krea-2 Prefix Tokens (" << prefix_ids.size() << ", expected 34):\n  ";
    for (size_t i = 0; i < prefix_ids.size(); ++i) {
        std::cout << prefix_ids[i] << "(" << tokenizer.id_to_token(prefix_ids[i]) << ")";
        if (i + 1 < prefix_ids.size()) std::cout << " ";
    }
    std::cout << "\n";

    std::cout << "[Check] Krea-2 Suffix Tokens (" << suffix_ids.size() << ", expected 5):\n  ";
    for (size_t i = 0; i < suffix_ids.size(); ++i) {
        std::cout << suffix_ids[i] << "(" << tokenizer.id_to_token(suffix_ids[i]) << ")";
        if (i + 1 < suffix_ids.size()) std::cout << " ";
    }
    std::cout << "\n";

    if (!check(prefix_ids.size() == 34, "Prefix MUST tokenize to exactly 34 tokens")) return 1;
    if (!check(suffix_ids.size() == 5, "Suffix MUST tokenize to exactly 5 tokens")) return 1;
    if (!check(prefix_ids.front() == fk::Qwen3Tokenizer::kImStartId, "Prefix starts with <|im_start|> (151644)")) return 1;
    if (!check(suffix_ids.front() == fk::Qwen3Tokenizer::kImEndId, "Suffix starts with <|im_end|> (151645)")) return 1;

    // Round-trip tests
    const std::string fox_prompt = "a red fox sitting in fresh snow, golden hour, photorealistic";
    const auto fox_user_ids = tokenizer.encode(fox_prompt);
    const std::string fox_decoded = tokenizer.decode(fox_user_ids);
    std::cout << "\n[Check] Prompt: \"" << fox_prompt << "\" -> " << fox_user_ids.size() << " tokens:\n  ";
    for (size_t i = 0; i < fox_user_ids.size(); ++i) {
        std::cout << fox_user_ids[i] << "(" << tokenizer.id_to_token(fox_user_ids[i]) << ")";
        if (i + 1 < fox_user_ids.size()) std::cout << " ";
    }
    std::cout << "\n";
    if (!check(fox_decoded == fox_prompt, "Fox prompt decode round-trip mismatch")) return 1;

    // Contractions, numbers, Unicode / CJK round-trip
    const std::string tricky = "It's 2026! Don't stop — 3.14x faster, 红色狐狸在雪地里.\nLine 2.";
    const auto tricky_ids = tokenizer.encode(tricky);
    if (!check(tokenizer.decode(tricky_ids) == tricky, "Tricky Unicode/contraction round-trip mismatch")) return 1;
    std::cout << "[OK] Round-trip verified on ASCII, contractions, digits, and UTF-8 CJK (" << tricky_ids.size() << " tokens)\n";

    // Full Krea-2 formatted prompt
    const auto full_fox_ids = tokenizer.encode_krea2_prompt(fox_prompt);
    const size_t expected_full = prefix_ids.size() + fox_user_ids.size() + suffix_ids.size();
    std::cout << "[OK] Full Krea-2 sequence length = " << full_fox_ids.size()
              << " (34 prefix + " << fox_user_ids.size() << " prompt + 5 suffix = " << expected_full
              << ", L_out = " << (full_fox_ids.size() - 34) << ")\n";
    if (!check(full_fox_ids.size() == expected_full, "Full Krea-2 prompt token count mismatch")) return 1;

    // Truncation test (>512 tokens)
    std::string huge_prompt;
    for (int i = 0; i < 650; ++i) huge_prompt += "fox ";
    const auto huge_ids = tokenizer.encode_krea2_prompt(huge_prompt, 512);
    if (!check(huge_ids.size() == 512 + 34, "Truncated prompt must cap at 512 + 34 = 546 tokens")) return 1;
    for (size_t i = 0; i < suffix_ids.size(); ++i) {
        if (!check(huge_ids[huge_ids.size() - suffix_ids.size() + i] == suffix_ids[i],
                   "Truncated prompt must preserve exact 5 suffix tokens")) return 1;
    }
    std::cout << "[OK] Truncation cap verified: " << huge_ids.size() << " tokens (suffix preserved)\n";

    // ------------------------------------------------------------------------
    // 2. Checkpoint Weight Scale & Norm Sanity Inspection
    // ------------------------------------------------------------------------
    {
        fk::SafetensorsFile sf;
        if (!sf.open(model_path, &err)) {
            std::cerr << "[FAIL] Could not open safetensors: " << err << "\n";
            return 1;
        }
        const auto* ln0 = sf.find("model.layers.0.input_layernorm.weight");
        const auto* qn0 = sf.find("model.layers.0.self_attn.q_norm.weight");
        const auto* qs0 = sf.find("model.layers.0.self_attn.q_proj.weight_scale");
        if (ln0 && qn0 && qs0) {
            const auto* ln_p = reinterpret_cast<const uint16_t*>(sf.data_ptr(*ln0));
            const auto* qn_p = reinterpret_cast<const uint16_t*>(sf.data_ptr(*qn0));
            double ln_sum = 0.0, qn_sum = 0.0;
            for (int i = 0; i < 2560; ++i) ln_sum += bf16_bits_to_f32(ln_p[i]);
            for (int i = 0; i < 128; ++i) qn_sum += bf16_bits_to_f32(qn_p[i]);
            float q_scale = 0.0f;
            std::memcpy(&q_scale, sf.data_ptr(*qs0), sizeof(float));
            std::cout << "\n[Info] Checkpoint sanity (layer 0): "
                      << "input_layernorm.mean=" << std::fixed << std::setprecision(4) << (ln_sum / 2560.0)
                      << ", q_norm.mean=" << (qn_sum / 128.0)
                      << ", q_proj.weight_scale=" << std::scientific << q_scale << std::fixed << "\n";
        }
    }

    // ------------------------------------------------------------------------
    // 3. Load Qwen3-VL-4B FP8 Text Encoder on RTX 5080
    // ------------------------------------------------------------------------
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    size_t vram_free_before = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free_before, &vram_total);
    std::cout << "\n[GPU] " << prop.name << " (CC " << prop.major << "." << prop.minor
              << "), VRAM total=" << std::setprecision(2) << gib(vram_total)
              << " GiB, free_before=" << gib(vram_free_before) << " GiB\n";

    fk::Qwen3TextEncoder encoder;
    if (!encoder.load(model_path, 546, &err)) {
        std::cerr << "[FAIL] Qwen3TextEncoder::load failed: " << err << "\n";
        return 1;
    }

    size_t vram_free_after = 0;
    cudaMemGetInfo(&vram_free_after, &vram_total);
    const size_t actual_vram_delta = (vram_free_before > vram_free_after) ? (vram_free_before - vram_free_after) : 0;

    std::cout << "[OK] Qwen3TextEncoder loaded in " << std::setprecision(1) << encoder.last_load_ms() << " ms\n"
              << "     Weight VRAM (layers 0..34 FP8+norms): " << std::setprecision(3) << gib(encoder.weight_vram_bytes())
              << " GiB (" << std::setprecision(1) << mib(encoder.weight_vram_bytes()) << " MiB)\n"
              << "     Workspace VRAM (dequant+acts, L<=546): " << mib(encoder.workspace_vram_bytes()) << " MiB\n"
              << "     Tracked Total VRAM: " << std::setprecision(3) << gib(encoder.total_vram_bytes()) << " GiB\n"
              << "     Actual GPU VRAM delta (incl. cuBLAS): " << gib(actual_vram_delta) << " GiB\n"
              << "     CPU mmap embed_tokens (0 VRAM): " << std::setprecision(1) << mib(encoder.cpu_embed_bytes()) << " MiB\n";

    // ------------------------------------------------------------------------
    // 4. Prefill Inference & Numerical Verification
    // ------------------------------------------------------------------------
    const size_t out_bytes = encoder.output_bytes(static_cast<int>(full_fox_ids.size()), 34);
    void* d_out = nullptr;
    if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
        std::cerr << "[FAIL] cudaMalloc d_out failed\n";
        return 1;
    }

    // Warmup run (triggers cuBLAS kernel selection)
    fk::TextEncodeResult res_warm{};
    if (!encoder.encode_tokens(full_fox_ids, d_out, 34, nullptr, &res_warm, &err)) {
        std::cerr << "[FAIL] Warmup encode_tokens failed: " << err << "\n";
        cudaFree(d_out);
        return 1;
    }

    // Timed run 1
    fk::TextEncodeResult res1{};
    if (!encoder.encode_tokens(full_fox_ids, d_out, 34, nullptr, &res1, &err)) {
        std::cerr << "[FAIL] Run 1 encode_tokens failed: " << err << "\n";
        cudaFree(d_out);
        return 1;
    }

    std::vector<uint16_t> host_out1(out_bytes / sizeof(uint16_t));
    cudaMemcpy(host_out1.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);

    // Timed run 2 (determinism check)
    fk::TextEncodeResult res2{};
    if (!encoder.encode_tokens(full_fox_ids, d_out, 34, nullptr, &res2, &err)) {
        std::cerr << "[FAIL] Run 2 encode_tokens failed: " << err << "\n";
        cudaFree(d_out);
        return 1;
    }

    std::vector<uint16_t> host_out2(out_bytes / sizeof(uint16_t));
    cudaMemcpy(host_out2.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    std::cout << "\n[OK] Prefill complete for L=" << res1.num_input_tokens
              << " -> output [" << res1.num_output_tokens << ", " << res1.num_tapped_layers
              << ", " << res1.hidden_size << "] BF16 (" << std::setprecision(2) << mib(out_bytes) << " MiB)\n"
              << "     Warmup latency: " << res_warm.prefill_ms << " ms\n"
              << "     Run 1 latency:  " << res1.prefill_ms << " ms\n"
              << "     Run 2 latency:  " << res2.prefill_ms << " ms\n";

    // Check determinism
    size_t diff_bits = 0;
    for (size_t i = 0; i < host_out1.size(); ++i) {
        if (host_out1[i] != host_out2[i]) ++diff_bits;
    }
    if (!check(diff_bits == 0, "Prefill output must be deterministic across runs")) return 1;
    std::cout << "[OK] Determinism verified (0 differing BF16 elements across 2 runs)\n";

    // Per-tapped-layer stats + NaN/Inf scan
    size_t total_nans = 0, total_infs = 0;
    const int L_out = res1.num_output_tokens;
    const int D = res1.hidden_size;

    std::cout << "\nPer-tapped-layer output statistics ([L_out=" << L_out << ", 12, 2560]):\n";
    std::cout << "  Slot | HF Layer | LayerIdx |    Mean   |    Std    |   AbsMax   | First 4 vals (tok 0)\n";
    std::cout << "  -----+----------+----------+-----------+-----------+------------+--------------------------------\n";

    for (int slot = 0; slot < fk::Qwen3TextConfig::kNumTappedLayers; ++slot) {
        const int layer_idx = fk::Qwen3TextConfig::kTappedLayerIndices[slot];
        const int hf_layer = layer_idx + 1;
        double sum = 0.0, sum_sq = 0.0;
        float abs_max = 0.0f;
        const size_t count = static_cast<size_t>(L_out) * D;

        for (int t = 0; t < L_out; ++t) {
            const size_t base = (static_cast<size_t>(t) * 12 + slot) * D;
            for (int d = 0; d < D; ++d) {
                const float v = bf16_bits_to_f32(host_out1[base + d]);
                if (std::isnan(v)) ++total_nans;
                else if (std::isinf(v)) ++total_infs;
                else {
                    sum += v;
                    sum_sq += static_cast<double>(v) * v;
                    const float av = std::fabs(v);
                    if (av > abs_max) abs_max = av;
                }
            }
        }
        const double mean = sum / static_cast<double>(count);
        const double var = std::max(0.0, (sum_sq / static_cast<double>(count)) - mean * mean);
        const double std_dev = std::sqrt(var);

        const size_t tok0_base = static_cast<size_t>(slot) * D;
        std::cout << "   " << std::setw(2) << slot << "  |    " << std::setw(2) << hf_layer
                  << "    |    " << std::setw(2) << layer_idx
                  << "    | " << std::setw(9) << std::setprecision(4) << mean
                  << " | " << std::setw(9) << std_dev
                  << " | " << std::setw(10) << std::setprecision(2) << abs_max
                  << " | [" << std::setprecision(3)
                  << bf16_bits_to_f32(host_out1[tok0_base + 0]) << ", "
                  << bf16_bits_to_f32(host_out1[tok0_base + 1]) << ", "
                  << bf16_bits_to_f32(host_out1[tok0_base + 2]) << ", "
                  << bf16_bits_to_f32(host_out1[tok0_base + 3]) << "]\n";

        if (!check(std_dev > 0.01 && abs_max < 1e5f, "Layer output std/abs_max out of healthy range")) {
            return 1;
        }
    }

    if (!check(total_nans == 0 && total_infs == 0, "Output contains NaNs or Infs!")) return 1;
    std::cout << "\n[OK] Zero NaNs, zero Infs across all " << host_out1.size() << " output elements!\n";

    // ------------------------------------------------------------------------
    // 5. Independent 2-Layer CPU FP32 Reference Verification (L=4, drop_prefix=0)
    // ------------------------------------------------------------------------
    {
        std::vector<int32_t> tiny_tokens(full_fox_ids.begin(), full_fox_ids.begin() + 4);
        const size_t tiny_out_bytes = encoder.output_bytes(4, 0);
        void* d_tiny_out = nullptr;
        cudaMalloc(&d_tiny_out, tiny_out_bytes);
        fk::TextEncodeResult res_tiny{};
        if (!encoder.encode_tokens(tiny_tokens, d_tiny_out, 0, nullptr, &res_tiny, &err)) {
            std::cerr << "[FAIL] Tiny ref encode_tokens failed: " << err << "\n";
            cudaFree(d_tiny_out);
            return 1;
        }
        std::vector<uint16_t> gpu_tiny(tiny_out_bytes / sizeof(uint16_t));
        cudaMemcpy(gpu_tiny.data(), d_tiny_out, tiny_out_bytes, cudaMemcpyDeviceToHost);
        cudaFree(d_tiny_out);

        fk::SafetensorsFile sf_ref;
        if (!sf_ref.open(model_path, &err)) {
            std::cerr << "[FAIL] Safetensors open for CPU ref failed: " << err << "\n";
            return 1;
        }
        std::vector<float> cpu_ref;
        if (!run_cpu_fp32_2layer_ref(sf_ref, tiny_tokens, cpu_ref)) {
            std::cerr << "[FAIL] CPU FP32 2-layer ref failed\n";
            return 1;
        }

        double dot = 0.0, norm_g = 0.0, norm_c = 0.0, sum_sq_err = 0.0;
        float max_abs_err = 0.0f;
        for (int t = 0; t < 4; ++t) {
            const size_t gpu_base = (static_cast<size_t>(t) * 12 + 0) * D; // slot 0 = after layer 1 (HF state 2)
            const size_t cpu_base = static_cast<size_t>(t) * D;
            for (int d = 0; d < D; ++d) {
                const float g = bf16_bits_to_f32(gpu_tiny[gpu_base + d]);
                const float c = cpu_ref[cpu_base + d];
                const float e = std::fabs(g - c);
                if (e > max_abs_err) max_abs_err = e;
                sum_sq_err += static_cast<double>(e) * e;
                dot += static_cast<double>(g) * c;
                norm_g += static_cast<double>(g) * g;
                norm_c += static_cast<double>(c) * c;
            }
        }
        const double cos_sim = dot / (std::sqrt(norm_g) * std::sqrt(norm_c));
        const double rel_l2 = std::sqrt(sum_sq_err / norm_c);
        std::cout << "\n[OK] 2-Layer GPU BF16 vs CPU FP32 Reference (L=4, slot 0 = HF hidden_states[2]):\n"
                  << "     cosine_similarity = " << std::setprecision(6) << cos_sim
                  << ", rel_L2_err = " << std::setprecision(5) << rel_l2
                  << ", max_abs_err = " << std::setprecision(4) << max_abs_err << "\n";
        if (!check(cos_sim > 0.9995 && rel_l2 < 0.02, "GPU vs CPU FP32 2-layer reference mismatch!")) {
            return 1;
        }
    }

    // ------------------------------------------------------------------------
    // 6. Longer Sequence Benchmark (L = 117)
    // ------------------------------------------------------------------------
    std::string medium_prompt =
        "A cinematic wide-angle photograph of a red fox sitting alertly in fresh untouched winter snow "
        "during golden hour, warm low sunlight illuminating the fine fur texture and frost on its whiskers, "
        "soft pine forest bokeh in the background, crisp shadows across undulating snowdrifts, "
        "shot on medium format film with natural colors, rich dynamic range, and razor-sharp focus on the fox.";
    const auto med_ids = tokenizer.encode_krea2_prompt(medium_prompt);
    const size_t med_out_bytes = encoder.output_bytes(static_cast<int>(med_ids.size()), 34);
    void* d_med_out = nullptr;
    cudaMalloc(&d_med_out, med_out_bytes);
    fk::TextEncodeResult res_med_warm{}, res_med{};
    if (!encoder.encode_tokens(med_ids, d_med_out, 34, nullptr, &res_med_warm, &err) ||
        !encoder.encode_tokens(med_ids, d_med_out, 34, nullptr, &res_med, &err)) {
        std::cerr << "[FAIL] Medium prompt encode_tokens failed: " << err << "\n";
        cudaFree(d_med_out);
        return 1;
    }
    cudaFree(d_med_out);
    std::cout << "[OK] Medium prompt prefill (L=" << res_med.num_input_tokens
              << ", L_out=" << res_med.num_output_tokens << "): "
              << std::setprecision(2) << res_med.prefill_ms << " ms (first=" << res_med_warm.prefill_ms << " ms)\n";

    // ------------------------------------------------------------------------
    // 7. Unload & VRAM Reclamation Verification
    // ------------------------------------------------------------------------
    encoder.unload();
    size_t vram_free_unloaded = 0;
    cudaMemGetInfo(&vram_free_unloaded, &vram_total);
    std::cout << "\n[OK] After unload(): free VRAM = " << std::setprecision(2) << gib(vram_free_unloaded)
              << " GiB (reclaimed " << gib((vram_free_unloaded > vram_free_after) ? (vram_free_unloaded - vram_free_after) : 0)
              << " GiB)\n";

    std::cout << "\n=== ALL ENCODER & TOKENIZER TESTS PASSED ===\n";
    return 0;
}
