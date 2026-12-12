#include "fk/krea2_dit.h"
#include "fk/lora.h"
#include "fk/memory.h"
#include "fk/png_writer.h"
#include "fk/qwen3_encoder.h"
#include "fk/qwen3_tokenizer.h"
#include "fk/qwen_vae.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int round_up(int val, int mult) {
    return ((val + mult - 1) / mult) * mult;
}

struct CliOptions {
    std::vector<std::string> prompts;
    std::string neg_prompt;
    std::string output_path = "output.png";
    std::string model_dir = "models";
    std::string dit_path;
    std::string te_path;
    std::string tokenizer_dir;
    std::string vae_path;
    std::vector<fk::LoraSpec> loras;

    int width = 1024;
    int height = 1024;
    int steps = 8;
    uint64_t seed = 42;
    float cfg_scale = 0.0f;
    float mu = -1.0f;            // < 0 = auto (1.15 for steps <= 12, dynamic mu for steps > 12)
    int max_resident_blocks = -1; // -1 = auto from WddmVramBudget, 0..28 = explicit VRAM block cap
    fk::Fp4Mode fp4_mode = fk::Fp4Mode::AllFp4;
    bool use_cuda_graph = true;
    bool use_fp8_attn = false;
    int staged_mode = -1; // -1 = auto, 0 = resident all, 1 = staged low-VRAM
    int tiled_vae = -1;   // -1 = auto (>1MP -> tiled), 0 = untiled, 1 = tiled
    int vae_tile_size = 64;
    int vae_tile_overlap = 8;
    bool interactive = false;
};

void print_usage(const char* argv0) {
    std::printf(
        "fast-krea — Native C++20/CUDA Krea-2 Inference Engine (Zero Python)\n"
        "\n"
        "Usage:\n"
        "  %s --prompt \"a red fox in fresh snow\" [options]\n"
        "\n"
        "Options:\n"
        "  -p, --prompt <text>           Text prompt (repeatable for batch / multi-prompt)\n"
        "  --neg-prompt <text>           Negative prompt for CFG (default: \"\")\n"
        "  --cfg <float>                 CFG guidance scale (0 = disabled/Turbo, >0 = Raw CFG)\n"
        "  --mu <float>                  FlowMatch shift mu (<0 = auto: 1.15 for <=12 steps, dynamic for >12)\n"
        "  --max-resident-blocks <int>   Cap DiT blocks resident in VRAM (-1 = auto, 0..28 = hybrid stream)\n"
        "  -o, --output <path>           Output PNG path (default: output.png)\n"
        "  -W, --width <int>             Image width, multiple of 16 (default: 1024)\n"
        "  -H, --height <int>            Image height, multiple of 16 (default: 1024)\n"
        "  -s, --steps <int>             Denoising steps (default: 8 for Turbo)\n"
        "  --seed <uint64>               Random seed (default: 42)\n"
        "  --fp4-mode <all|mixed>        all = quantized Tensor Cores on all linears (fastest)\n"
        "                                mixed = respect full_precision_matrix_mult metadata\n"
        "  --no-cuda-graph               Disable CUDA Graph capture for DiT steps\n"
        "  --fp8-attn                    Use Blackwell sm_120 FP8 E4M3 FlashAttention-2 (~290+ TFLOPS)\n"
        "  --staged                      Force staged low-VRAM residency (TE -> DiT -> VAE)\n"
        "  --resident                    Force all-resident VRAM mode (zero model swap)\n"
        "  --tiled-vae                   Force tiled VAE decoding\n"
        "  --no-tiled-vae                Force untiled VAE decoding (fastest at 1024x1024)\n"
        "  --model-dir <dir>             Base models directory (default: models)\n"
        "  --dit <path>                  Override DiT safetensors path (NVFP4 / FP8_E4M3 / BF16)\n"
        "  --lora <path>[:<strength>]    Stack LoRA safetensors (repeatable; default strength=1.0)\n"
        "  --te <path>                   Override Qwen3-VL FP8 safetensors path\n"
        "  --tokenizer <dir>             Override Qwen3-VL tokenizer directory\n"
        "  --vae <path>                  Override Qwen-Image VAE safetensors path\n"
        "  -i, --interactive             Keep models loaded and read prompts from stdin\n"
        "  -h, --help                    Show this help\n",
        argv0);
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "-p" || a == "--prompt") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.prompts.emplace_back(v);
        } else if (a == "--neg-prompt") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.neg_prompt = v;
        } else if (a == "--cfg") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.cfg_scale = static_cast<float>(std::atof(v));
        } else if (a == "--mu") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.mu = static_cast<float>(std::atof(v));
        } else if (a == "--max-resident-blocks") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.max_resident_blocks = std::atoi(v);
        } else if (a == "-o" || a == "--output") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.output_path = v;
        } else if (a == "-W" || a == "--width") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.width = std::atoi(v);
        } else if (a == "-H" || a == "--height") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.height = std::atoi(v);
        } else if (a == "-s" || a == "--steps") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.steps = std::atoi(v);
        } else if (a == "--seed") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.seed = std::strtoull(v, nullptr, 10);
        } else if (a == "--fp4-mode") {
            const char* v = need(a.c_str());
            if (!v) return false;
            std::string m = v;
            if (m == "all") opt.fp4_mode = fk::Fp4Mode::AllFp4;
            else if (m == "mixed") opt.fp4_mode = fk::Fp4Mode::MixedRespectMetadata;
            else {
                std::fprintf(stderr, "Invalid --fp4-mode '%s' (expected 'all' or 'mixed')\n", v);
                return false;
            }
        } else if (a == "--no-cuda-graph") {
            opt.use_cuda_graph = false;
        } else if (a == "--fp8-attn") {
            opt.use_fp8_attn = true;
        } else if (a == "--staged") {
            opt.staged_mode = 1;
        } else if (a == "--resident") {
            opt.staged_mode = 0;
        } else if (a == "--tiled-vae") {
            opt.tiled_vae = 1;
        } else if (a == "--no-tiled-vae") {
            opt.tiled_vae = 0;
        } else if (a == "--model-dir") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.model_dir = v;
        } else if (a == "--dit") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.dit_path = v;
        } else if (a == "--lora") {
            const char* v = need(a.c_str());
            if (!v) return false;
            fk::LoraSpec spec;
            std::string lerr;
            if (!fk::parse_lora_spec(v, spec, &lerr)) {
                std::fprintf(stderr, "Invalid --lora '%s': %s\n", v, lerr.c_str());
                return false;
            }
            opt.loras.push_back(std::move(spec));
        } else if (a == "--te") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.te_path = v;
        } else if (a == "--tokenizer") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.tokenizer_dir = v;
        } else if (a == "--vae") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.vae_path = v;
        } else if (a == "-i" || a == "--interactive") {
            opt.interactive = true;
        } else if (!a.empty() && a[0] != '-') {
            opt.prompts.push_back(a);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }

    namespace fs = std::filesystem;
    if (opt.dit_path.empty()) {
        opt.dit_path = (fs::path(opt.model_dir) / "diffusion_models" / "krea2_turbo_nvfp4.safetensors").string();
    }
    if (opt.te_path.empty()) {
        opt.te_path = (fs::path(opt.model_dir) / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors").string();
    }
    if (opt.tokenizer_dir.empty()) {
        opt.tokenizer_dir = (fs::path(opt.model_dir) / "text_encoders" / "qwen3vl_tokenizer").string();
    }
    if (opt.vae_path.empty()) {
        opt.vae_path = (fs::path(opt.model_dir) / "vae" / "qwen_image_vae.safetensors").string();
    }

    if (opt.prompts.empty() && !opt.interactive) {
        std::fprintf(stderr, "Error: provide at least one --prompt or use --interactive.\n");
        print_usage(argv[0]);
        return false;
    }
    if (opt.width < 64 || opt.height < 64 || opt.steps < 1) {
        std::fprintf(stderr, "Error: invalid dimensions or steps.\n");
        return false;
    }
    opt.width = round_up(opt.width, 16);
    opt.height = round_up(opt.height, 16);
    return true;
}

std::string indexed_output_path(const std::string& base, size_t idx, size_t total) {
    if (total <= 1) return base;
    namespace fs = std::filesystem;
    fs::path p(base);
    std::string stem = p.stem().string();
    std::string ext = p.extension().string();
    if (ext.empty()) ext = ".png";
    return (p.parent_path() / (stem + "_" + std::to_string(idx) + ext)).string();
}

void generate_gaussian_latent(std::vector<float>& out, int C, int H, int W, uint64_t seed) {
    out.resize(static_cast<size_t>(C) * H * W);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : out) v = dist(rng);
}

void print_vram(const char* tag) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        double used_g = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
        double total_g = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[VRAM %-14s] %.2f / %.2f GiB used (%.2f GiB free)\n",
                    tag, used_g, total_g, static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    }
}

std::string format_dit_residency(const fk::Krea2DitEngine& dit) {
    const int total = static_cast<int>(dit.blocks().size());
    const int R = dit.num_resident_blocks();
    const int S = dit.num_streamed_blocks();
    char buf[160];
    if (S == 0) {
        std::snprintf(buf, sizeof(buf), "All-Resident (%d/%d VRAM)", R, total);
    } else {
        std::snprintf(buf, sizeof(buf), "Hybrid-Stream (%d/%d VRAM + %d/%d Pinned, %.2f GiB host)",
                      R, total, S, total,
                      static_cast<double>(dit.pinned_host_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    std::vector<std::string> utf8_storage;
    std::vector<char*> utf8_argv;
    int w_argc = 0;
    if (LPWSTR* w_argv = CommandLineToArgvW(GetCommandLineW(), &w_argc)) {
        utf8_storage.reserve(static_cast<size_t>(w_argc));
        utf8_argv.reserve(static_cast<size_t>(w_argc));
        for (int i = 0; i < w_argc; ++i) {
            int bytes = WideCharToMultiByte(CP_UTF8, 0, w_argv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(bytes > 0 ? static_cast<size_t>(bytes - 1) : 0, '\0');
            if (bytes > 1) {
                WideCharToMultiByte(CP_UTF8, 0, w_argv[i], -1, s.data(), bytes, nullptr, nullptr);
            }
            utf8_storage.push_back(std::move(s));
        }
        LocalFree(w_argv);
        for (auto& s : utf8_storage) utf8_argv.push_back(s.data());
        argc = w_argc;
        argv = utf8_argv.data();
    }
#endif
    CliOptions opt;
    if (!parse_args(argc, argv, opt)) return 1;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "Error: no CUDA device found.\n");
        return 1;
    }

    // Peek DiT safetensors header (<1 ms mmap) to auto-detect NVFP4 / FP8_E4M3 / BF16
    fk::QuantFormat detected_fmt = fk::QuantFormat::NVFP4;
    {
        fk::SafetensorsFile sf_peek;
        if (sf_peek.open(opt.dit_path, nullptr)) {
            detected_fmt = fk::Krea2DitEngine::detect_checkpoint_format(sf_peek);
        }
    }

    fk::WddmVramBudget budget;
    budget.refresh();

    const size_t resident_threshold = static_cast<size_t>(11.5 * 1024.0 * 1024.0 * 1024.0);
    const bool use_staged = (opt.staged_mode == 1) ||
                            (opt.staged_mode < 0 &&
                             (budget.usable_bytes() < resident_threshold || detected_fmt != fk::QuantFormat::NVFP4));
    const bool use_tiled_vae = (opt.tiled_vae == 1) ||
                               (opt.tiled_vae < 0 && (use_staged || opt.width * opt.height > 1024 * 1024));

    const int H_lat = opt.height / 8;
    const int W_lat = opt.width / 8;
    const int L_img = (H_lat / 2) * (W_lat / 2);
    const float preview_mu = (opt.mu >= 0.0f) ? opt.mu
                                              : ((opt.steps <= 12) ? 1.15f : fk::compute_dynamic_mu(L_img));

    std::printf("================================================================\n");
    std::printf("  fast-krea — Native CUDA Krea-2 Engine\n");
    std::printf("  GPU: %s (SM %d.%d) | Usable VRAM: %.2f / %.2f GiB\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(budget.usable_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(budget.total_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  DiT Format: %s | Pipeline: %s | Mode: %s | Attn: %s\n",
                fk::quant_format_name(detected_fmt),
                use_staged ? "Staged (TE->DiT->VAE)" : "All-Loaded (Zero Swap)",
                fk::fp4_mode_name(opt.fp4_mode),
                opt.use_fp8_attn ? "FP8-E4M3" : "FP16-MMA");
    std::printf("  Resolution: %dx%d | Steps: %d | mu: %.4f | CFG: %.2f | Seed: %llu | VAE: %s\n",
                opt.width, opt.height, opt.steps, preview_mu, opt.cfg_scale,
                static_cast<unsigned long long>(opt.seed),
                use_tiled_vae ? "Tiled" : "Untiled");
    if (!opt.loras.empty()) {
        std::printf("  LoRAs (%zu):", opt.loras.size());
        for (const auto& l : opt.loras) {
            std::printf(" %s (%.2f)", std::filesystem::path(l.path).filename().string().c_str(), l.strength);
        }
        std::printf("\n");
    }
    std::printf("================================================================\n");

    std::string err;
    auto t_startup0 = Clock::now();

    // 1. Load Tokenizer (CPU, ~30ms)
    fk::Qwen3Tokenizer tokenizer;
    if (!tokenizer.load(opt.tokenizer_dir, &err)) {
        std::fprintf(stderr, "Failed to load tokenizer from '%s': %s\n", opt.tokenizer_dir.c_str(), err.c_str());
        return 1;
    }

    fk::Qwen3TextEncoder te;
    fk::Krea2DitEngine dit;
    fk::QwenImageVaeDecoder vae;

    if (!use_staged) {
        auto t0 = Clock::now();
        if (!te.load(opt.te_path, 546, &err)) {
            std::fprintf(stderr, "Failed to load Qwen3-VL text encoder: %s\n", err.c_str());
            return 1;
        }
        auto t1 = Clock::now();
        budget.refresh();
        double dit_load_ms = 0.0;
        if (!dit.load_weights(opt.dit_path, &budget, opt.max_resident_blocks, &dit_load_ms, &err, opt.loras)) {
            std::fprintf(stderr, "Failed to load Krea-2 DiT: %s\n", err.c_str());
            return 1;
        }
        auto t2 = Clock::now();
        if (!vae.load(opt.vae_path, &err)) {
            std::fprintf(stderr, "Failed to load Qwen-Image VAE: %s\n", err.c_str());
            return 1;
        }
        auto t3 = Clock::now();
        std::printf("[Load] TE=%.0f ms (%.2f GiB) | DiT=%.0f ms (%.2f GiB VRAM, %s) | VAE=%.0f ms (%.1f MiB) | Total=%.2f s\n",
                    elapsed_ms(t0, t1),
                    static_cast<double>(te.total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    dit_load_ms,
                    static_cast<double>(dit.loaded_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    format_dit_residency(dit).c_str(),
                    elapsed_ms(t2, t3),
                    static_cast<double>(vae.weight_vram_bytes()) / (1024.0 * 1024.0),
                    elapsed_ms(t_startup0, t3) / 1000.0);
        print_vram("AllLoaded");
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "Failed to create CUDA stream.\n");
        return 1;
    }

    const size_t latent_numel = static_cast<size_t>(16) * H_lat * W_lat;

    // Negative prompt cache (encoded ONCE across all prompts when --cfg > 0)
    const bool use_cfg = (opt.cfg_scale > 0.0f);
    std::vector<__nv_bfloat16> h_neg_hiddens_cache;
    int cached_L_neg_out = 0;
    __nv_bfloat16* d_persistent_uncond_ctx = nullptr; // Reused across prompts when !use_staged

    auto run_one = [&](const std::string& prompt, const std::string& out_png, uint64_t seed) -> bool {
        auto t_e2e0 = Clock::now();
        std::printf("\n--- Generating: \"%s\" -> %s (seed=%llu) ---\n",
                    prompt.c_str(), out_png.c_str(), static_cast<unsigned long long>(seed));

        // Tokenize positive prompt (and negative prompt if needed for first time)
        auto tokens = tokenizer.encode_krea2_prompt(prompt);
        int L_in = static_cast<int>(tokens.size());
        int L_out = L_in - fk::Qwen3Tokenizer::kPrefixDropTokens;
        if (L_out <= 0) {
            std::fprintf(stderr, "Error: tokenized prompt too short (%d tokens)\n", L_in);
            return false;
        }

        std::vector<int32_t> neg_tokens;
        int L_neg_in = 0;
        const bool need_te_neg = use_cfg && h_neg_hiddens_cache.empty() && (d_persistent_uncond_ctx == nullptr);
        if (need_te_neg) {
            neg_tokens = tokenizer.encode_krea2_prompt(opt.neg_prompt);
            L_neg_in = static_cast<int>(neg_tokens.size());
            cached_L_neg_out = L_neg_in - fk::Qwen3Tokenizer::kPrefixDropTokens;
            if (cached_L_neg_out <= 0) {
                std::fprintf(stderr, "Error: tokenized negative prompt too short (%d tokens)\n", L_neg_in);
                return false;
            }
        }

        // Stage 1: Qwen3-VL FP8 Text Encode -> [L_out, 12, 2560] BF16
        if (use_staged && !te.is_loaded()) {
            const int max_te_len = std::max({L_in, L_neg_in, 64});
            if (!te.load(opt.te_path, max_te_len, &err)) {
                std::fprintf(stderr, "TE load failed: %s\n", err.c_str());
                return false;
            }
        }
        size_t hiddens_bytes = te.output_bytes(L_in, fk::Qwen3Tokenizer::kPrefixDropTokens);
        __nv_bfloat16* d_hiddens = nullptr;
        if (cudaMalloc(&d_hiddens, hiddens_bytes) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc failed for TE hiddens (%zu bytes)\n", hiddens_bytes);
            return false;
        }

        fk::TextEncodeResult te_res{};
        auto t_te0 = Clock::now();
        if (!te.encode_tokens(tokens, d_hiddens, fk::Qwen3Tokenizer::kPrefixDropTokens, stream, &te_res, &err)) {
            std::fprintf(stderr, "TE encode failed: %s\n", err.c_str());
            cudaFree(d_hiddens);
            return false;
        }
        if (need_te_neg) {
            size_t neg_bytes = te.output_bytes(L_neg_in, fk::Qwen3Tokenizer::kPrefixDropTokens);
            __nv_bfloat16* d_neg_hid = nullptr;
            if (cudaMalloc(&d_neg_hid, neg_bytes) != cudaSuccess) {
                std::fprintf(stderr, "cudaMalloc failed for negative TE hiddens\n");
                cudaFree(d_hiddens);
                return false;
            }
            fk::TextEncodeResult neg_res{};
            if (!te.encode_tokens(neg_tokens, d_neg_hid, fk::Qwen3Tokenizer::kPrefixDropTokens, stream, &neg_res, &err)) {
                std::fprintf(stderr, "TE negative encode failed: %s\n", err.c_str());
                cudaFree(d_neg_hid);
                cudaFree(d_hiddens);
                return false;
            }
            h_neg_hiddens_cache.resize(neg_bytes / sizeof(__nv_bfloat16));
            cudaMemcpyAsync(h_neg_hiddens_cache.data(), d_neg_hid, neg_bytes, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_neg_hid);
        } else {
            cudaStreamSynchronize(stream);
        }
        double te_ms = elapsed_ms(t_te0, Clock::now());

        if (use_staged) {
            te.unload();
            budget.refresh();
        }

        // Stage 2: Krea-2 DiT TextFusion (cached once) + FlowMatch Euler Sampling
        if (use_staged && !dit.is_loaded()) {
            double dit_load_ms = 0.0;
            if (!dit.load_weights(opt.dit_path, &budget, opt.max_resident_blocks, &dit_load_ms, &err, opt.loras)) {
                std::fprintf(stderr, "DiT load failed: %s\n", err.c_str());
                cudaFree(d_hiddens);
                return false;
            }
            std::printf("  [Staged] Loaded DiT [%s] in %.0f ms (%s)\n",
                        fk::quant_format_name(dit.loaded_format()),
                        dit_load_ms,
                        format_dit_residency(dit).c_str());
        }

        __nv_bfloat16* d_ctx = nullptr;
        size_t ctx_bytes = static_cast<size_t>(L_out) * dit.config().hidden_size * sizeof(__nv_bfloat16);
        if (cudaMalloc(&d_ctx, ctx_bytes) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc failed for cached ctx\n");
            cudaFree(d_hiddens);
            return false;
        }

        __nv_bfloat16* d_uncond_ctx = d_persistent_uncond_ctx;
        bool free_uncond_after = false;

        auto t_tf0 = Clock::now();
        if (!dit.encode_txtfusion(d_hiddens, L_out, d_ctx, stream, &err)) {
            std::fprintf(stderr, "TextFusion failed: %s\n", err.c_str());
            cudaFree(d_ctx);
            cudaFree(d_hiddens);
            return false;
        }
        if (use_cfg && d_uncond_ctx == nullptr) {
            const size_t neg_hid_bytes = h_neg_hiddens_cache.size() * sizeof(__nv_bfloat16);
            __nv_bfloat16* d_neg_hid = nullptr;
            const size_t uncond_ctx_bytes =
                static_cast<size_t>(cached_L_neg_out) * dit.config().hidden_size * sizeof(__nv_bfloat16);
            if (cudaMalloc(&d_neg_hid, neg_hid_bytes) != cudaSuccess ||
                cudaMalloc(&d_uncond_ctx, uncond_ctx_bytes) != cudaSuccess) {
                if (d_neg_hid) cudaFree(d_neg_hid);
                if (d_uncond_ctx) cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                cudaFree(d_hiddens);
                std::fprintf(stderr, "cudaMalloc failed for negative TextFusion ctx\n");
                return false;
            }
            cudaMemcpyAsync(d_neg_hid, h_neg_hiddens_cache.data(), neg_hid_bytes, cudaMemcpyHostToDevice, stream);
            if (!dit.encode_txtfusion(d_neg_hid, cached_L_neg_out, d_uncond_ctx, stream, &err)) {
                std::fprintf(stderr, "Negative TextFusion failed: %s\n", err.c_str());
                cudaFree(d_neg_hid);
                cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                cudaFree(d_hiddens);
                return false;
            }
            cudaStreamSynchronize(stream);
            cudaFree(d_neg_hid);
            if (!use_staged) {
                d_persistent_uncond_ctx = d_uncond_ctx;
            } else {
                free_uncond_after = true;
            }
        } else {
            cudaStreamSynchronize(stream);
        }
        double tf_ms = elapsed_ms(t_tf0, Clock::now());
        cudaFree(d_hiddens);
        d_hiddens = nullptr;

        // Init seeded Gaussian noise latent [16, H_lat, W_lat]
        std::vector<float> h_latent;
        generate_gaussian_latent(h_latent, 16, H_lat, W_lat, seed);
        float* d_latent = nullptr;
        if (cudaMalloc(&d_latent, latent_numel * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc failed for latent\n");
            if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
            cudaFree(d_ctx);
            return false;
        }
        cudaMemcpyAsync(d_latent, h_latent.data(), latent_numel * sizeof(float), cudaMemcpyHostToDevice, stream);

        fk::SampleConfig scfg{};
        scfg.num_steps = opt.steps;
        scfg.fp4_mode = opt.fp4_mode;
        scfg.use_cuda_graph = opt.use_cuda_graph;
        scfg.use_fp8_attn = opt.use_fp8_attn;
        scfg.guidance_scale = opt.cfg_scale;
        scfg.mu = opt.mu;

        fk::SampleTimings dit_timings{};
        auto t_dit0 = Clock::now();
        if (!dit.sample(
                d_latent,
                d_ctx,
                L_out,
                H_lat,
                W_lat,
                scfg,
                use_cfg ? d_uncond_ctx : nullptr,
                use_cfg ? cached_L_neg_out : 0,
                &dit_timings,
                stream,
                &err)) {
            std::fprintf(stderr, "DiT sampling failed: %s\n", err.c_str());
            cudaFree(d_latent);
            if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
            cudaFree(d_ctx);
            return false;
        }
        cudaStreamSynchronize(stream);
        double dit_ms = elapsed_ms(t_dit0, Clock::now());

        if (free_uncond_after && d_uncond_ctx) {
            cudaFree(d_uncond_ctx);
            d_uncond_ctx = nullptr;
        }
        cudaFree(d_ctx);
        d_ctx = nullptr;

        cudaMemcpy(h_latent.data(), d_latent, latent_numel * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_latent);
        d_latent = nullptr;

        // Quick latent health check
        double sum = 0.0, sum2 = 0.0;
        int non_finite = 0;
        for (float v : h_latent) {
            if (!std::isfinite(v)) ++non_finite;
            else { sum += v; sum2 += static_cast<double>(v) * v; }
        }
        double mean = sum / static_cast<double>(latent_numel);
        double stdv = std::sqrt(std::max(0.0, sum2 / static_cast<double>(latent_numel) - mean * mean));

        if (use_staged) {
            dit.unload();
            budget.refresh();
        }

        // Stage 3: Qwen-Image Tiled/Untiled VAE Decode + PNG
        if (use_staged && !vae.is_loaded()) {
            if (!vae.load(opt.vae_path, &err)) {
                std::fprintf(stderr, "VAE load failed: %s\n", err.c_str());
                return false;
            }
        }

        fk::QwenVaeDecodeConfig vae_cfg{};
        vae_cfg.enable_tiling = use_tiled_vae;
        vae_cfg.tile_size = opt.vae_tile_size;
        vae_cfg.tile_overlap = opt.vae_tile_overlap;
        vae_cfg.apply_denorm = true;

        fk::QwenVaeDecodeStats vae_stats{};
        auto t_vae0 = Clock::now();
        if (!vae.decode_to_png(h_latent.data(), H_lat, W_lat, out_png, vae_cfg, &vae_stats, &err)) {
            std::fprintf(stderr, "VAE decode/PNG failed: %s\n", err.c_str());
            return false;
        }
        double vae_png_ms = elapsed_ms(t_vae0, Clock::now());

        if (use_staged) {
            vae.unload();
            budget.refresh();
        }

        double total_ms = elapsed_ms(t_e2e0, Clock::now());
        std::printf("  Tokens: %d in -> %d txt", L_in, L_out);
        if (use_cfg) std::printf(" (uncond=%d)", cached_L_neg_out);
        std::printf(" | mu=%.4f | CFG=%.2f | Latent: mean=%.3f std=%.3f nan=%d\n",
                    dit_timings.effective_mu, dit_timings.guidance_scale, mean, stdv, non_finite);
        std::printf("  Timings:\n");
        std::printf("    Qwen3-VL FP8 TextEncode : %7.1f ms\n", te_ms);
        std::printf("    Krea-2 TextFusion       : %7.1f ms\n", tf_ms);
        std::printf("    Krea-2 DiT (%d steps)    : %7.1f ms (step0=%.1f ms, steady=%.1f ms/step)\n",
                    opt.steps, dit_ms, dit_timings.step0_ms, dit_timings.graph_step_ms);
        if (dit_timings.num_streamed_blocks > 0) {
            const double h2d_gib = static_cast<double>(dit_timings.streamed_h2d_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double bw_gibs = (dit_timings.streamed_h2d_ms > 0.0)
                                       ? (h2d_gib / (dit_timings.streamed_h2d_ms * 1e-3))
                                       : 0.0;
            std::printf("    Hybrid Async Stream     : %d/%d VRAM + %d/%d Pinned | %.2f GiB H2D in %.1f ms DMA (%.1f GiB/s)\n",
                        dit_timings.num_resident_blocks,
                        dit_timings.num_resident_blocks + dit_timings.num_streamed_blocks,
                        dit_timings.num_streamed_blocks,
                        dit_timings.num_resident_blocks + dit_timings.num_streamed_blocks,
                        h2d_gib, dit_timings.streamed_h2d_ms, bw_gibs);
        }
        std::printf("    Qwen-Image VAE + PNG    : %7.1f ms (gpu=%.1f ms, tiles=%dx%d)\n",
                    vae_png_ms, vae_stats.total_ms, vae_stats.num_tiles_y, vae_stats.num_tiles_x);
        std::printf("    ----------------------------------------\n");
        std::printf("    TOTAL END-TO-END        : %7.1f ms (%.2f s)\n", total_ms, total_ms / 1000.0);
        print_vram("AfterGen");
        return true;
    };

    int exit_code = 0;
    for (size_t i = 0; i < opt.prompts.size(); ++i) {
        std::string out = indexed_output_path(opt.output_path, i, opt.prompts.size());
        if (!run_one(opt.prompts[i], out, opt.seed + i)) {
            exit_code = 1;
            break;
        }
    }

    if (opt.interactive && exit_code == 0) {
        std::printf("\nInteractive mode ready. Enter prompt per line (empty line or Ctrl+Z to exit):\n");
        std::string line;
        size_t idx = opt.prompts.size();
        while (true) {
            std::printf("fast-krea> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line) || line.empty()) break;
            std::string out = indexed_output_path(opt.output_path, idx, idx + 2);
            run_one(line, out, opt.seed + idx);
            ++idx;
        }
    }

    if (d_persistent_uncond_ctx) {
        cudaFree(d_persistent_uncond_ctx);
    }
    cudaStreamDestroy(stream);
    return exit_code;
}
