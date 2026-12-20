#include "fk/flux2_vae.h"
#include "fk/image_io.h"
#include "fk/json_mini.h"
#include "fk/krea2_dit.h"
#include "fk/lora.h"
#include "fk/memory.h"
#include "fk/moss_dit.h"
#include "fk/png_writer.h"
#include "fk/prompt_weight.h"
#include "fk/qwen21_dit.h"
#include "fk/qwen21_vae.h"
#include "fk/qwen3_encoder.h"
#include "fk/qwen3_tokenizer.h"
#include "fk/qwen3_vision.h"
#include "fk/qwen35_encoder.h"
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
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

namespace {

using Clock = std::chrono::steady_clock;

// Protocol lines emitted by --serve are prefixed with this sentinel so that the
// human-readable engine log (also on stdout) can be told apart from JSON replies.
constexpr const char* kProtocolPrefix = "@@FK@@";
constexpr const char* kEngineVersion = "0.1.0";

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int round_up(int val, int mult) {
    return ((val + mult - 1) / mult) * mult;
}

void emit_protocol(const std::string& json) {
    std::printf("%s%s\n", kProtocolPrefix, json.c_str());
    std::fflush(stdout);
}

struct CliOptions {
    std::string model_type = "krea2"; // "krea2" or "qwen21"
    std::vector<std::string> prompts;
    std::vector<std::string> ref_images; // --ref-image <path> (repeatable for --model qwen21 I2I)
    std::string mask_path;               // --mask <path> (white=inpaint, black=preserve for --model qwen21)
    int mask_blur = 1;                   // --mask-blur <int> (latent-space box-blur feather radius)
    std::string init_image_path;         // --init-image <path> (Krea-2 Img2Img initial image)
    float denoise = 1.0f;                // --denoise <float> (Krea-2 Img2Img denoise strength in [0, 1])
    std::string neg_prompt;
    std::string output_path = "output.png";
    std::string model_dir = "models";
    std::string qwen21_dir;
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
    bool use_fp8_dit = false;
    // MOSS-Image Skip-Layer Guidance (SLG) CLI options
    std::string uncond_skip_layers_str = "22"; // default: block 22; "none" or "" disables
    std::string slg_layers_str;
    float slg_scale = 0.0f;
    float slg_start = 0.0f;
    float slg_stop = 1.0f;
    int staged_mode = -1; // -1 = auto, 0 = resident all, 1 = staged low-VRAM
    int tiled_vae = -1;   // -1 = auto (>1MP -> tiled), 0 = untiled, 1 = tiled
    int vae_tile_size = 64;
    int vae_tile_overlap = 8;
    bool interactive = false;
    bool serve = false;   // JSON-lines request/response server on stdin/stdout
    bool enable_prompt_cache = true; // Cache Qwen3-VL tapped hiddens in RAM + temp disk
    fk::LoraMode lora_mode = fk::LoraMode::Side; // side = runtime BF16 branch (default), merge = fuse at load
    bool lora_mode_explicit = false;
};

// Two-tier Prompt Embedding Cache (in-memory map + temp-dir binary files) to skip Qwen3-VL
// cold load & encode (~9.7 s in Staged mode) when re-running the same prompt with new seeds/res/LoRA.
struct PromptCacheHeader {
    uint32_t magic = 0x43504B46u; // "FKPC"
    uint32_t version = 1u;
    uint64_t key_hash = 0;
    int32_t tokens_in = 0;
    int32_t tokens_out = 0;
    uint64_t payload_bytes = 0;
};

uint64_t fnv1a_hash64(std::string_view s, uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t h = seed;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

class PromptEmbeddingCache {
public:
    void init(const std::string& te_path, bool enabled) {
        enabled_ = enabled;
        if (!enabled_) return;
        std::error_code ec;
        const auto fsize = std::filesystem::file_size(te_path, ec);
        te_sig_ = std::filesystem::path(te_path).filename().string() + "|" +
                  std::to_string(ec ? 0ULL : static_cast<uint64_t>(fsize)) + "|";
        cache_dir_ = std::filesystem::temp_directory_path(ec) / "fast_krea_prompt_cache";
        if (!ec) {
            std::filesystem::create_directories(cache_dir_, ec);
        } else {
            cache_dir_.clear();
        }
    }

    uint64_t make_key(const std::string& prompt) const noexcept {
        return fnv1a_hash64(prompt, fnv1a_hash64(te_sig_));
    }

    // Returns "mem", "disk", or nullptr on miss.
    const char* try_get(
        const std::string& prompt,
        int expected_tokens_in,
        int expected_tokens_out,
        size_t expected_bytes,
        std::vector<uint8_t>& out_bytes) {
        if (!enabled_) return nullptr;
        const uint64_t key = make_key(prompt);
        auto it = mem_.find(key);
        if (it != mem_.end() &&
            it->second.tokens_in == expected_tokens_in &&
            it->second.tokens_out == expected_tokens_out &&
            it->second.bytes.size() == expected_bytes) {
            out_bytes = it->second.bytes;
            return "mem";
        }
        if (cache_dir_.empty()) return nullptr;
        const auto path = entry_path(key);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return nullptr;
        PromptCacheHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return nullptr;
        if (hdr.magic != 0x43504B46u || hdr.version != 1u || hdr.key_hash != key ||
            hdr.tokens_in != expected_tokens_in || hdr.tokens_out != expected_tokens_out ||
            hdr.payload_bytes != expected_bytes) {
            return nullptr;
        }
        out_bytes.resize(expected_bytes);
        if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), static_cast<std::streamsize>(expected_bytes))) {
            out_bytes.clear();
            return nullptr;
        }
        // Populate in-memory tier for subsequent requests in --serve / --interactive
        mem_[key] = MemEntry{expected_tokens_in, expected_tokens_out, out_bytes};
        return "disk";
    }

    void put(
        const std::string& prompt,
        int tokens_in,
        int tokens_out,
        const void* data,
        size_t nbytes) {
        if (!enabled_ || !data || nbytes == 0) return;
        const uint64_t key = make_key(prompt);
        std::vector<uint8_t> copy(nbytes);
        std::memcpy(copy.data(), data, nbytes);
        // Cap in-memory cache to 16 entries (~30-150 MiB) to keep host RAM lean
        if (mem_.size() >= 16 && mem_.find(key) == mem_.end()) {
            mem_.erase(mem_.begin());
        }
        mem_[key] = MemEntry{tokens_in, tokens_out, std::move(copy)};

        if (cache_dir_.empty()) return;
        const auto path = entry_path(key);
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        PromptCacheHeader hdr{};
        hdr.key_hash = key;
        hdr.tokens_in = tokens_in;
        hdr.tokens_out = tokens_out;
        hdr.payload_bytes = nbytes;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    }

private:
    struct MemEntry {
        int tokens_in = 0;
        int tokens_out = 0;
        std::vector<uint8_t> bytes;
    };

    std::filesystem::path entry_path(uint64_t key) const {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx.fkpc", static_cast<unsigned long long>(key));
        return cache_dir_ / buf;
    }

    bool enabled_ = false;
    std::string te_sig_;
    std::filesystem::path cache_dir_;
    std::unordered_map<uint64_t, MemEntry> mem_;
};

// One generation request (CLI batch prompt or a single --serve JSON request).
struct GenRequest {
    std::string prompt;
    std::string neg_prompt;
    std::string out_png;
    uint64_t seed = 42;
    int width = 1024;
    int height = 1024;
    int steps = 8;
    float cfg_scale = 0.0f;
    float mu = -1.0f;
    fk::Fp4Mode fp4_mode = fk::Fp4Mode::AllFp4;
    bool use_cuda_graph = true;
    bool use_fp8_attn = false;
    bool use_fp8_dit = false;
    // MOSS-Image Skip-Layer Guidance (SLG) CLI options
    std::string uncond_skip_layers_str = "22"; // default: block 22; "none" or "" disables
    std::string slg_layers_str;
    float slg_scale = 0.0f;
    float slg_start = 0.0f;
    float slg_stop = 1.0f;
    int tiled_vae = -1;
    float lora_scale = 1.0f; // runtime multiplier for --lora-mode side
    std::string init_image_path;
    float denoise = 1.0f;
    std::string mask_path;
    int mask_blur = 1;
};

struct GenResult {
    bool ok = false;
    std::string error;
    int width = 0;
    int height = 0;
    int steps = 0;
    uint64_t seed = 0;
    int tokens_in = 0;
    int tokens_out = 0;
    double effective_mu = 0.0;
    double guidance = 0.0;
    double te_ms = 0.0;
    double textfusion_ms = 0.0;
    double dit_ms = 0.0;
    double vae_ms = 0.0;
    double total_ms = 0.0;
    double vram_free_gib = 0.0;
};

double vram_free_gib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
}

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
        "  --no-prompt-cache             Disable Qwen3-VL prompt embedding cache (RAM + disk)\n"
        "  --fp8-attn                    Use Blackwell sm_120 FP8 E4M3 FlashAttention-2 (~290+ TFLOPS)\n"
        "  --staged                      Force staged low-VRAM residency (TE -> DiT -> VAE)\n"
        "  --resident                    Force all-resident VRAM mode (zero model swap)\n"
        "  --tiled-vae                   Force tiled VAE decoding\n"
        "  --no-tiled-vae                Force untiled VAE decoding (fastest at 1024x1024)\n"
        "  --model-dir <dir>             Base models directory (default: models)\n"
        "  --qwen21-dir <dir>            Override Qwen-Image-2.1-Turbo root directory\n"
        "  --model <krea2|qwen21>        Model family: krea2 (default) or qwen21 (Qwen-Image-2.1-Turbo T2I/I2I)\n"
        "  --ref-image <path>            Reference image for Qwen-Image-2.1 I2I editing (repeatable)\n"
        "  --mask <path>                 Inpainting mask PNG (white=regenerate, black=keep) for qwen21\n"
        "  --mask-blur <int>             Latent-space mask feather radius in patches (default: 1)\n"
        "  --init-image <path>           Initial image for Krea-2 Img2Img (encoded via Qwen-Image VAE)\n"
        "  --denoise <float>             Img2Img denoise strength in [0.0, 1.0] (default: 1.0)\n"
        "  --dit <path>                  Override DiT safetensors path (NVFP4 / FP8_E4M3 / BF16)\n"
        "  --lora <path>[:<strength>]    Stack LoRA safetensors (repeatable; default strength=1.0)\n"
        "  --lora-mode <side|merge>      side = runtime BF16 branch, quantized weights stay bit-exact (default)\n"
        "                                merge = fuse into weights at load (0 ms overhead, lossy on NVFP4)\n"
        "  --te <path>                   Override Qwen3-VL FP8 safetensors path\n"
        "  --tokenizer <dir>             Override Qwen3-VL tokenizer directory\n"
        "  --vae <path>                  Override Qwen-Image VAE safetensors path\n"
        "  -i, --interactive             Keep models loaded and read prompts from stdin\n"
        "  --serve                       Keep models loaded and serve JSON-lines requests on stdin\n"
        "                                (one JSON object per line; replies prefixed with @@FK@@)\n"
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
        } else if (a == "--no-prompt-cache") {
            opt.enable_prompt_cache = false;
        } else if (a == "--fp8-attn") {
            opt.use_fp8_attn = true;
        } else if (a == "--fp8-dit") {
            opt.use_fp8_dit = true;
        } else if (a == "--uncond-skip-layers") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.uncond_skip_layers_str = v;
        } else if (a == "--slg-layers") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.slg_layers_str = v;
        } else if (a == "--slg-scale") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.slg_scale = std::max(0.0f, static_cast<float>(std::atof(v)));
        } else if (a == "--slg-start") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.slg_start = std::clamp(static_cast<float>(std::atof(v)), 0.0f, 1.0f);
        } else if (a == "--slg-stop") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.slg_stop = std::clamp(static_cast<float>(std::atof(v)), 0.0f, 1.0f);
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
        } else if (a == "--qwen21-dir") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.qwen21_dir = v;
        } else if (a == "--model") {
            const char* v = need(a.c_str());
            if (!v) return false;
            std::string m = v;
            if (m == "krea2" || m == "qwen21" || m == "moss") opt.model_type = m;
            else {
                std::fprintf(stderr, "Invalid --model '%s' (expected 'krea2', 'qwen21', or 'moss')\n", v);
                return false;
            }
        } else if (a == "--ref-image") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.ref_images.emplace_back(v);
        } else if (a == "--mask") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.mask_path = v;
        } else if (a == "--mask-blur") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.mask_blur = std::max(0, std::atoi(v));
        } else if (a == "--init-image") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.init_image_path = v;
        } else if (a == "--denoise") {
            const char* v = need(a.c_str());
            if (!v) return false;
            opt.denoise = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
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
        } else if (a == "--lora-mode") {
            const char* v = need(a.c_str());
            if (!v) return false;
            std::string m = v;
            if (m == "merge") opt.lora_mode = fk::LoraMode::Merge;
            else if (m == "side") opt.lora_mode = fk::LoraMode::Side;
            else {
                std::fprintf(stderr, "Invalid --lora-mode '%s' (expected 'merge' or 'side')\n", v);
                return false;
            }
            opt.lora_mode_explicit = true;
        } else if (a == "--serve") {
            opt.serve = true;
        } else if (!a.empty() && a[0] != '-') {
            opt.prompts.push_back(a);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }

    namespace fs = std::filesystem;
    if (opt.model_type == "qwen21") {
        const fs::path base = !opt.qwen21_dir.empty()
            ? fs::path(opt.qwen21_dir)
            : (fs::path(opt.model_dir) / "qwen_image_2.1_turbo");
        if (opt.dit_path.empty()) opt.dit_path = (base / "transformer").string();
        if (opt.te_path.empty()) opt.te_path = (base / "text_encoder" / "model.safetensors").string();
        if (opt.tokenizer_dir.empty()) opt.tokenizer_dir = (base / "processor").string();
        if (opt.vae_path.empty()) opt.vae_path = (base / "vae" / "diffusion_pytorch_model.safetensors").string();
    } else if (opt.model_type == "moss") {
        const fs::path base = fs::path(opt.model_dir) / "moss_image_sft";
        if (opt.dit_path.empty()) opt.dit_path = (base / "transformer").string();
        if (opt.te_path.empty()) opt.te_path = (base / "text_encoder").string();
        if (opt.tokenizer_dir.empty()) opt.tokenizer_dir = (base / "tokenizer").string();
        if (opt.vae_path.empty()) opt.vae_path = (base / "vae" / "diffusion_pytorch_model.safetensors").string();
    } else {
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
    }

    if (opt.prompts.empty() && !opt.interactive && !opt.serve) {
        std::fprintf(stderr, "Error: provide at least one --prompt, or use --interactive / --serve.\n");
        print_usage(argv[0]);
        return false;
    }
    if (opt.width < 64 || opt.height < 64 || opt.steps < 1) {
        std::fprintf(stderr, "Error: invalid dimensions or steps.\n");
        return false;
    }
    const int align_mult = (opt.model_type == "qwen21") ? 32 : 16;
    opt.width = round_up(opt.width, align_mult);
    opt.height = round_up(opt.height, align_mult);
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
                    tag, used_g, total_g,
                    static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    }
}

std::string format_dit_residency(const fk::Krea2DitEngine& dit) {
    const int total = static_cast<int>(dit.blocks().size());
    const int R = dit.num_resident_blocks();
    const int S = dit.num_streamed_blocks();
    char buf[160];
    if (S == 0) {
        std::snprintf(buf, sizeof(buf), "All-Resident (%d/%d VRAM)", R, total);
    } else if (dit.uses_pinned_ring()) {
        std::snprintf(buf, sizeof(buf), "Hybrid-Ring (%d/%d VRAM + %d/%d mmap->%d-slot Pinned, %.2f GiB pinned)",
                      R, total, S, total, dit.pinned_ring_slots(),
                      static_cast<double>(dit.pinned_host_bytes()) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::snprintf(buf, sizeof(buf), "Hybrid-Stream (%d/%d VRAM + %d/%d Pinned, %.2f GiB host)",
                      R, total, S, total,
                      static_cast<double>(dit.pinned_host_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    return std::string(buf);
}

std::string format_double(double v, int precision = 3) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return std::string(buf);
}

bool load_qwen21_latent_mask(
    const std::string& path,
    int width,
    int height,
    int blur_radius,
    std::vector<float>& mask_hw_out,
    std::string* err_out,
    int stride = 16) {
    int mw = 0, mh = 0;
    std::vector<uint8_t> raw_rgba;
    if (!fk::load_image_rgba(path, mw, mh, raw_rgba, err_out)) {
        return false;
    }
    std::vector<uint8_t> rgba;
    if (mw != width || mh != height) {
        if (!fk::resize_image_rgba(raw_rgba.data(), mw, mh, width, height, rgba, err_out)) {
            return false;
        }
    } else {
        rgba = std::move(raw_rgba);
    }

    const int h_lat = height / stride;
    const int w_lat = width / stride;
    const double area = static_cast<double>(stride) * static_cast<double>(stride);
    mask_hw_out.assign(static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat), 0.0f);
    for (int ly = 0; ly < h_lat; ++ly) {
        for (int lx = 0; lx < w_lat; ++lx) {
            double sum = 0.0;
            for (int dy = 0; dy < stride; ++dy) {
                const int py = ly * stride + dy;
                for (int dx = 0; dx < stride; ++dx) {
                    const int px = lx * stride + dx;
                    const size_t idx = (static_cast<size_t>(py) * static_cast<size_t>(width) + static_cast<size_t>(px)) * 4ULL;
                    const double lum = (0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]) / 255.0;
                    sum += lum;
                }
            }
            mask_hw_out[static_cast<size_t>(ly) * static_cast<size_t>(w_lat) + static_cast<size_t>(lx)] =
                static_cast<float>(std::clamp(sum / area, 0.0, 1.0));
        }
    }

    // Optional separable box-blur feathering in latent space
    if (blur_radius > 0) {
        std::vector<float> tmp(mask_hw_out.size(), 0.0f);
        for (int ly = 0; ly < h_lat; ++ly) {
            for (int lx = 0; lx < w_lat; ++lx) {
                float acc = 0.0f;
                int cnt = 0;
                for (int dx = -blur_radius; dx <= blur_radius; ++dx) {
                    const int nx = std::clamp(lx + dx, 0, w_lat - 1);
                    acc += mask_hw_out[static_cast<size_t>(ly) * static_cast<size_t>(w_lat) + static_cast<size_t>(nx)];
                    ++cnt;
                }
                tmp[static_cast<size_t>(ly) * static_cast<size_t>(w_lat) + static_cast<size_t>(lx)] = acc / static_cast<float>(cnt);
            }
        }
        for (int ly = 0; ly < h_lat; ++ly) {
            for (int lx = 0; lx < w_lat; ++lx) {
                float acc = 0.0f;
                int cnt = 0;
                for (int dy = -blur_radius; dy <= blur_radius; ++dy) {
                    const int ny = std::clamp(ly + dy, 0, h_lat - 1);
                    acc += tmp[static_cast<size_t>(ny) * static_cast<size_t>(w_lat) + static_cast<size_t>(lx)];
                    ++cnt;
                }
                mask_hw_out[static_cast<size_t>(ly) * static_cast<size_t>(w_lat) + static_cast<size_t>(lx)] = acc / static_cast<float>(cnt);
            }
        }
    }
    return true;
}

int run_qwen21_t2i(const CliOptions& opt, const cudaDeviceProp& prop) {
    fk::WddmVramBudget budget;
    budget.refresh();
    std::printf("================================================================\n");
    std::printf("  fast-krea — Native CUDA Qwen-Image-2.1-Turbo T2I/I2I Engine\n");
    std::printf("  GPU: %s (SM %d.%d) | Usable VRAM: %.2f / %.2f GiB\n",
        prop.name, prop.major, prop.minor,
        static_cast<double>(budget.usable_bytes()) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(budget.total_bytes()) / (1024.0 * 1024.0 * 1024.0));
    if (!opt.serve) {
        std::printf("  Resolution: %dx%d | Schedule: 8-step Turbo | Seed: %llu\n",
            opt.width, opt.height, static_cast<unsigned long long>(opt.seed));
    } else {
        std::printf("  Mode: --serve (JSON-lines requests on stdin, replies prefixed with %s)\n",
            kProtocolPrefix);
    }
    if (!opt.loras.empty()) {
        std::printf("  LoRAs (%zu):", opt.loras.size());
        for (const auto& l : opt.loras) {
            std::printf(" %s (%.2f)", std::filesystem::path(l.path).filename().string().c_str(), l.strength);
        }
        std::printf("\n");
    }
    std::printf("================================================================\n");

    std::string err;
    fk::Qwen3Tokenizer tokenizer;
    if (!tokenizer.load(opt.tokenizer_dir, &err)) {
        std::fprintf(stderr, "Error loading tokenizer (%s): %s\n", opt.tokenizer_dir.c_str(), err.c_str());
        return 1;
    }

    PromptEmbeddingCache prompt_cache;
    prompt_cache.init(opt.te_path, opt.enable_prompt_cache);

    const fk::LoraMode q21_lora_mode = opt.lora_mode_explicit ? opt.lora_mode : fk::LoraMode::Merge;
    fk::QwenImage21DitEngine dit;
    int dit_loaded_w = 0;
    int dit_loaded_h = 0;
    int dit_loaded_max_prefix = 0;

    auto unload_dit = [&]() {
        if (dit.is_loaded()) {
            dit.unload();
            dit_loaded_w = 0;
            dit_loaded_h = 0;
            dit_loaded_max_prefix = 0;
        }
    };

    // Cached reference image encodings for CLI batch mode (same --ref-image across multiple --prompt)
    std::vector<std::string> cached_ref_paths;
    int cached_ref_area = 0;
    bool cached_ref_exact_first = false;
    std::vector<fk::QwenImage21RefLatent> ref_latents;
    std::vector<fk::Qwen3VisionOutput> vis_outputs;
    std::vector<int> vis_token_counts;
    int total_ref_latent_tokens = 0;

    auto encode_refs_if_needed = [&](const std::vector<std::string>& ref_images, int width, int height, bool exact_first, std::string* rerr) -> bool {
        const int target_area = width * height;
        if (ref_images.empty()) {
            cached_ref_paths.clear();
            cached_ref_area = 0;
            cached_ref_exact_first = false;
            ref_latents.clear();
            vis_outputs.clear();
            vis_token_counts.clear();
            total_ref_latent_tokens = 0;
            return true;
        }
        if (ref_images == cached_ref_paths && target_area == cached_ref_area &&
            exact_first == cached_ref_exact_first && !ref_latents.empty()) {
            return true;
        }
        unload_dit();

        struct LoadedRef {
            int w = 0, h = 0;
            std::vector<uint8_t> rgba;
            std::vector<uint8_t> rgb;
        };
        std::vector<LoadedRef> loaded_refs(ref_images.size());
        for (size_t ri = 0; ri < ref_images.size(); ++ri) {
            int sw = 0, sh = 0;
            std::vector<uint8_t> raw_rgba;
            if (!fk::load_image_rgba(ref_images[ri], sw, sh, raw_rgba, rerr)) {
                return false;
            }
            int rw = 0, rh = 0;
            if (exact_first && ri == 0) {
                rw = width;
                rh = height;
            } else {
                std::tie(rw, rh) = fk::calculate_qwen21_dimensions(target_area, static_cast<double>(sw) / static_cast<double>(sh));
            }
            loaded_refs[ri].w = rw;
            loaded_refs[ri].h = rh;
            if (!fk::resize_image_rgba(raw_rgba.data(), sw, sh, rw, rh, loaded_refs[ri].rgba, rerr)) {
                return false;
            }
            fk::flatten_rgba_over_white_rgb(loaded_refs[ri].rgba.data(), rw, rh, loaded_refs[ri].rgb);
            std::printf("[Stage 0] Loaded ref[%zu] %s (%dx%d -> %dx%d)\n", ri, ref_images[ri].c_str(), sw, sh, rw, rh);
        }

        ref_latents.clear();
        ref_latents.resize(loaded_refs.size());
        total_ref_latent_tokens = 0;
        {
            fk::Qwen21VaeEncoder vae_enc;
            if (!vae_enc.load(opt.vae_path, rerr)) return false;
            for (size_t ri = 0; ri < loaded_refs.size(); ++ri) {
                fk::Qwen21VaeEncodeStats es{};
                ref_latents[ri].h_lat = loaded_refs[ri].h / 16;
                ref_latents[ri].w_lat = loaded_refs[ri].w / 16;
                if (!vae_enc.encode_rgba_u8(loaded_refs[ri].rgba.data(), loaded_refs[ri].w, loaded_refs[ri].h,
                                            ref_latents[ri].nchw_f32, true, &es, rerr)) {
                    vae_enc.unload();
                    return false;
                }
                total_ref_latent_tokens += ref_latents[ri].h_lat * ref_latents[ri].w_lat;
                std::printf("[Stage 0a] VAE-encoded ref[%zu] -> [64, %d, %d] in %.1f ms\n",
                    ri, ref_latents[ri].h_lat, ref_latents[ri].w_lat, es.total_ms);
            }
            vae_enc.unload();
        }

        vis_outputs.clear();
        vis_outputs.resize(loaded_refs.size());
        vis_token_counts.clear();
        vis_token_counts.resize(loaded_refs.size());
        {
            fk::Qwen3VLVisionEncoder vis_enc;
            if (!vis_enc.load(opt.te_path, rerr)) return false;
            for (size_t ri = 0; ri < loaded_refs.size(); ++ri) {
                if (!vis_enc.encode_rgb_u8(loaded_refs[ri].rgb.data(), loaded_refs[ri].w, loaded_refs[ri].h,
                                           vis_outputs[ri], rerr)) {
                    vis_enc.unload();
                    return false;
                }
                vis_token_counts[ri] = vis_outputs[ri].num_merged_tokens;
                std::printf("[Stage 0b] Vision-encoded ref[%zu] -> %d slots (%dx%d) in %.1f ms\n",
                    ri, vis_outputs[ri].num_merged_tokens, vis_outputs[ri].merged_h, vis_outputs[ri].merged_w,
                    vis_outputs[ri].encode_ms);
            }
            vis_enc.unload();
        }

        cached_ref_paths = ref_images;
        cached_ref_area = target_area;
        cached_ref_exact_first = exact_first;
        return true;
    };

    struct Q21ReqResult {
        bool ok = false;
        std::string error;
        double te_ms = 0.0;
        double dit_ms = 0.0;
        double vae_ms = 0.0;
        double total_ms = 0.0;
        int tokens_in = 0;
        int tokens_out = 0;
        size_t nan_cnt = 0;
    };

    auto run_q21_one = [&](const std::string& prompt,
                           const std::string& out_png,
                           int width,
                           int height,
                           uint64_t seed,
                           int tiled_vae,
                           float lora_scale,
                           const std::vector<std::string>& ref_images,
                           const std::string& mask_path,
                           int mask_blur,
                           Q21ReqResult& res) -> bool {
        res = Q21ReqResult{};
        const auto t_all_0 = Clock::now();
        const bool is_i2i = !ref_images.empty();
        const bool use_inpaint = is_i2i && !mask_path.empty();
        std::string rerr;

        if (!encode_refs_if_needed(ref_images, width, height, use_inpaint, &rerr)) {
            res.error = rerr;
            std::fprintf(stderr, "Error encoding reference images: %s\n", rerr.c_str());
            return false;
        }

        std::vector<float> inpaint_mask_hw;
        if (use_inpaint) {
            if (!load_qwen21_latent_mask(mask_path, width, height, mask_blur, inpaint_mask_hw, &rerr)) {
                res.error = "Error loading --mask: " + rerr;
                std::fprintf(stderr, "%s\n", res.error.c_str());
                return false;
            }
            float sum_m = 0.0f;
            for (float m : inpaint_mask_hw) sum_m += m;
            std::printf("[Stage 0] Loaded inpaint mask %s (blur=%d, active=%.1f%%)\n",
                        mask_path.c_str(), mask_blur,
                        100.0f * (sum_m / static_cast<float>(std::max<size_t>(1, inpaint_mask_hw.size()))));
        }

        int drop_prefix = 0;
        std::vector<uint8_t> vlm_img_mask;
        std::vector<int32_t> tok_ids;
        std::vector<float> q21_token_weights;
        const fk::ParsedPrompt q21_parsed = fk::parse_prompt_weights(prompt);
        if (!q21_parsed.has_weights) {
            if (is_i2i) {
                tok_ids = tokenizer.encode_qwen21_i2i_prompt(prompt, vis_token_counts, &drop_prefix, &vlm_img_mask);
            } else {
                tok_ids = tokenizer.encode_qwen21_t2i_prompt(prompt, &drop_prefix);
                vlm_img_mask.assign(tok_ids.size() - static_cast<size_t>(drop_prefix), 0);
            }
        } else {
            const auto sys_ids = tokenizer.encode(fk::Qwen3Tokenizer::kQwen21SystemBlock);
            drop_prefix = static_cast<int>(sys_ids.size());
            tok_ids = tokenizer.encode(fk::Qwen3Tokenizer::kQwen21PromptPrefix);
            if (is_i2i) {
                for (size_t i = 0; i < vis_token_counts.size(); ++i) {
                    const std::string tag = (i == 0 ? "<image1>" : (" <image" + std::to_string(i + 1) + ">"));
                    const auto tag_ids = tokenizer.encode(tag);
                    tok_ids.insert(tok_ids.end(), tag_ids.begin(), tag_ids.end());
                    tok_ids.push_back(fk::Qwen3Tokenizer::kVisionStartId);
                    for (int p = 0; p < vis_token_counts[i]; ++p) {
                        tok_ids.push_back(fk::Qwen3Tokenizer::kImagePadId);
                    }
                    tok_ids.push_back(fk::Qwen3Tokenizer::kVisionEndId);
                }
            }
            const size_t pre_user_out = (tok_ids.size() > static_cast<size_t>(drop_prefix))
                                            ? (tok_ids.size() - static_cast<size_t>(drop_prefix))
                                            : 0;
            q21_token_weights.assign(pre_user_out, 1.0f);

            const auto suffix_ids = tokenizer.encode(fk::Qwen3Tokenizer::kQwen21PromptSuffix);
            const size_t max_user = is_i2i
                ? static_cast<size_t>(1024)
                : ((static_cast<size_t>(1024) > pre_user_out + suffix_ids.size())
                       ? (static_cast<size_t>(1024) - pre_user_out - suffix_ids.size())
                       : 0);
            size_t user_count = 0;
            for (const auto& seg : q21_parsed.segments) {
                if (user_count >= max_user) break;
                const auto seg_ids = tokenizer.encode(seg.text);
                for (int32_t tid : seg_ids) {
                    if (user_count >= max_user) break;
                    tok_ids.push_back(tid);
                    q21_token_weights.push_back(seg.weight);
                    ++user_count;
                }
            }
            tok_ids.insert(tok_ids.end(), suffix_ids.begin(), suffix_ids.end());
            q21_token_weights.insert(q21_token_weights.end(), suffix_ids.size(), 1.0f);

            const size_t n_out = (tok_ids.size() > static_cast<size_t>(drop_prefix))
                                     ? (tok_ids.size() - static_cast<size_t>(drop_prefix))
                                     : 0;
            vlm_img_mask.resize(n_out, 0);
            if (is_i2i) {
                for (size_t i = 0; i < n_out; ++i) {
                    vlm_img_mask[i] = (tok_ids[static_cast<size_t>(drop_prefix) + i] == fk::Qwen3Tokenizer::kImagePadId) ? 1 : 0;
                }
            }
            std::printf("[PromptWeight] Qwen-Image-2.1 active (%zu segments, %zu out tokens)\n",
                        q21_parsed.segments.size(), n_out);
        }
        const int tokens_in = static_cast<int>(tok_ids.size());
        const int tokens_out = tokens_in - drop_prefix;
        const size_t emb_bytes = static_cast<size_t>(tokens_out) * 4096ULL * sizeof(uint16_t);
        res.tokens_in = tokens_in;
        res.tokens_out = tokens_out;

        // Stage 1: Qwen3-VL-8B BF16 Text/Multimodal Encoder (or prompt cache hit for T2I)
        std::vector<uint8_t> h_prompt_embeds;
        double te_load_ms = 0.0, te_run_ms = 0.0;
        const char* cache_hit = is_i2i
            ? nullptr
            : prompt_cache.try_get("qwen21|" + prompt, tokens_in, tokens_out, emb_bytes, h_prompt_embeds);
        if (cache_hit) {
            std::printf("[Stage 1/3] Prompt cache hit (%s): tokens=%d->%d (0.0 ms)\n", cache_hit, tokens_in, tokens_out);
        } else {
            // Qwen3-VL-8B needs ~13 GiB VRAM, so unload DiT before loading TE
            unload_dit();
            const auto t_te0 = Clock::now();
            fk::Qwen3TextEncoder encoder;
            if (!encoder.load(opt.te_path, std::max(512, tokens_in + 64), &rerr, fk::Qwen3OutputMode::LastLayerPreNorm)) {
                res.error = "Error loading Qwen3-VL-8B: " + rerr;
                std::fprintf(stderr, "%s\n", res.error.c_str());
                return false;
            }
            te_load_ms = encoder.last_load_ms();
            void* d_emb = nullptr;
            if (cudaMalloc(&d_emb, emb_bytes) != cudaSuccess) {
                encoder.unload();
                res.error = "cudaMalloc failed for prompt embeds";
                std::fprintf(stderr, "%s\n", res.error.c_str());
                return false;
            }
            fk::TextEncodeResult te_res{};
            const bool enc_ok = is_i2i
                ? encoder.encode_tokens_multimodal(tok_ids, vis_outputs, d_emb, drop_prefix, nullptr, &te_res, &rerr)
                : encoder.encode_tokens(tok_ids, d_emb, drop_prefix, nullptr, &te_res, &rerr);
            if (!enc_ok) {
                cudaFree(d_emb);
                encoder.unload();
                res.error = "Error encoding prompt: " + rerr;
                std::fprintf(stderr, "%s\n", res.error.c_str());
                return false;
            }
            te_run_ms = te_res.prefill_ms;
            h_prompt_embeds.resize(emb_bytes);
            cudaMemcpy(h_prompt_embeds.data(), d_emb, emb_bytes, cudaMemcpyDeviceToHost);
            cudaFree(d_emb);
            encoder.unload();
            if (q21_parsed.has_weights) {
                const float rscale = fk::apply_token_weights_bf16(
                    reinterpret_cast<uint16_t*>(h_prompt_embeds.data()),
                    tokens_out, 4096, q21_token_weights, /*preserve_rms=*/true);
                std::printf("[PromptWeight] Applied Qwen-Image-2.1 token weights (rms_scale=%.4f)\n", rscale);
            }
            res.te_ms = elapsed_ms(t_te0, Clock::now());
            if (!is_i2i) {
                prompt_cache.put("qwen21|" + prompt, tokens_in, tokens_out, h_prompt_embeds.data(), emb_bytes);
            }
            std::printf("[Stage 1/3] Qwen3-VL-8B %s (%s): load=%.1f ms, prefill=%.1f ms, tokens=%d->%d, vram=%.2f GiB, free_vram=%.2f GiB\n",
                encoder.config().is_bf16 ? "BF16" : "FP8",
                is_i2i ? "multimodal" : "text", te_load_ms, te_run_ms, tokens_in, tokens_out,
                static_cast<double>(encoder.weight_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                vram_free_gib());
        }

        // Stage 2: Qwen-Image-2.1-Turbo 7B BF16 DiT (kept resident across --serve requests!)
        const int h_lat = height / 16;
        const int w_lat = width / 16;
        std::vector<float> h_latents;
        generate_gaussian_latent(h_latents, 64, h_lat, w_lat, seed);

        int total_vis_slots = 0;
        for (int c : vis_token_counts) total_vis_slots += c;
        const int total_prefix_tokens = std::max(64, (tokens_out - total_vis_slots) + total_ref_latent_tokens);

        const bool need_reload_dit = !dit.is_loaded() ||
                                     (dit_loaded_w != width) ||
                                     (dit_loaded_h != height) ||
                                     (total_prefix_tokens > dit_loaded_max_prefix);
        if (need_reload_dit) {
            unload_dit();
            int eff_max_res = opt.max_resident_blocks;
            if (opt.serve && eff_max_res < 0) {
                // In --serve mode, reserve ~1.7 GiB headroom for Qwen21VaeDecoder (483 MiB weights + tiled workspace)
                // + CUDA Graph executable so DiT stays resident with ZERO WDDM shared-memory spill.
                budget.refresh();
                constexpr size_t kQ21BlockBytes = 416ULL * 1024ULL * 1024ULL;
                constexpr size_t kQ21MiscAndVaeReserve = 3000ULL * 1024ULL * 1024ULL;
                const size_t usable = budget.usable_bytes();
                const int fit = (usable > kQ21MiscAndVaeReserve)
                    ? static_cast<int>((usable - kQ21MiscAndVaeReserve) / kQ21BlockBytes)
                    : 0;
                eff_max_res = std::clamp(fit, 0, 26);
            }
            if (!dit.load(opt.dit_path, width, height, total_prefix_tokens,
                          eff_max_res, &rerr, opt.loras, q21_lora_mode)) {
                res.error = "Error loading Qwen-Image-2.1 DiT: " + rerr;
                std::fprintf(stderr, "%s\n", res.error.c_str());
                return false;
            }
            dit_loaded_w = width;
            dit_loaded_h = height;
            dit_loaded_max_prefix = total_prefix_tokens;
            if (!opt.loras.empty()) {
                std::printf("[Stage 2/3] Qwen-Image-2.1 LoRA (%s): %zu file(s), matched=%zu, unmatched=%zu, "
                            "merged=%zu layers, side=%zu layers (%.1f MiB VRAM)\n",
                    q21_lora_mode == fk::LoraMode::Merge ? "merge+side" : "side",
                    opt.loras.size(), dit.lora_matched_pairs(), dit.lora_unmatched_pairs(),
                    dit.lora_merged_layers(), dit.lora_side_layers(),
                    static_cast<double>(dit.lora_vram_bytes()) / (1024.0 * 1024.0));
            }
        } else {
            std::printf("[Stage 2/3] Reusing resident Qwen-Image-2.1 DiT (0 ms load)\n");
        }

        void* d_prompt = nullptr;
        if (cudaMalloc(&d_prompt, emb_bytes) != cudaSuccess) {
            res.error = "cudaMalloc failed for d_prompt";
            std::fprintf(stderr, "%s\n", res.error.c_str());
            return false;
        }
        cudaMemcpy(d_prompt, h_prompt_embeds.data(), emb_bytes, cudaMemcpyHostToDevice);

        dit.set_lora_scale(lora_scale);
        if (opt.serve) {
            dit.set_step_progress_callback([](int step, int total, void*) {
                emit_protocol("{\"event\":\"progress\",\"step\":" + std::to_string(step) +
                              ",\"total\":" + std::to_string(total) + "}");
            }, nullptr);
        }
        fk::QwenImage21DenoiseStats dit_stats{};
        const auto t_dit0 = Clock::now();
        const bool denoise_ok = is_i2i
            ? dit.denoise_i2i(d_prompt, tokens_out, vlm_img_mask, ref_latents, width, height, h_latents.data(), {}, &dit_stats, &rerr,
                              use_inpaint ? ref_latents[0].nchw_f32.data() : nullptr,
                              use_inpaint ? inpaint_mask_hw.data() : nullptr)
            : dit.denoise_t2i(d_prompt, tokens_out, width, height, h_latents.data(), {}, &dit_stats, &rerr);
        cudaFree(d_prompt);
        if (!denoise_ok) {
            res.error = "Error in Qwen-Image-2.1 DiT denoise: " + rerr;
            std::fprintf(stderr, "%s\n", res.error.c_str());
            return false;
        }
        res.dit_ms = elapsed_ms(t_dit0, Clock::now());

        size_t nan_cnt = 0;
        for (float v : h_latents) if (!std::isfinite(v)) ++nan_cnt;
        res.nan_cnt = nan_cnt;
        std::printf("[Stage 2/3] Qwen-Image-2.1 DiT (%d res + %d stream): load=%.1f ms, step0=%.1f ms, "
                    "decode_avg=%.1f ms, denoise=%.1f ms, peak_vram=%.2f GiB, nan=%zu\n",
            dit_stats.num_resident_blocks, dit_stats.num_streamed_blocks,
            need_reload_dit ? dit_stats.load_ms : 0.0,
            dit_stats.step0_prefill_ms, dit_stats.decode_steps_avg_ms,
            dit_stats.total_denoise_ms,
            static_cast<double>(dit_stats.peak_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
            nan_cnt);

        // Stage 3: AutoencoderKLQwenImage21 64-ch 16x RGBA VAE Decoder
        // In --serve mode, try keeping DiT resident across VAE so subsequent cache-hit requests skip DiT reload.
        auto run_vae = [&](std::string* verr, fk::Qwen21VaeDecodeStats& vstats, double& vae_load_ms) -> bool {
            fk::Qwen21VaeDecoder vae;
            const auto tv0 = Clock::now();
            if (!vae.load(opt.vae_path, verr)) return false;
            vae_load_ms = elapsed_ms(tv0, Clock::now());
            fk::Qwen21VaeDecodeConfig vcfg{};
            if (tiled_vae == 0) {
                vcfg.enable_tiling = false;
            } else if (dit.is_loaded()) {
                // Keep activation peak well inside remaining VRAM so WDDM never spills VAE to shared memory.
                vcfg.enable_tiling = true;
                vcfg.tile_size = 32;
                vcfg.tile_overlap = 4;
            }
            const bool ok = vae.decode_to_png(h_latents.data(), h_lat, w_lat, out_png, vcfg, &vstats, verr);
            vae.unload();
            return ok;
        };

        const auto t_vae_all0 = Clock::now();
        double vae_load_ms = 0.0;
        fk::Qwen21VaeDecodeStats vstats{};
        bool vae_ok = false;

        if (!opt.serve) {
            unload_dit();
            vae_ok = run_vae(&rerr, vstats, vae_load_ms);
        } else {
            bool unloaded_for_vae = false;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t min_vae_headroom = 640ULL * 1024ULL * 1024ULL;
                if (free_b < min_vae_headroom) {
                    std::printf("[Stage 3/3] Free VRAM before VAE is %.0f MiB (<640 MiB); unloading DiT\n",
                                static_cast<double>(free_b) / (1024.0 * 1024.0));
                    unload_dit();
                    unloaded_for_vae = true;
                } else {
                    std::printf("[Stage 3/3] Trying VAE with DiT resident (%.0f MiB free VRAM)...\n",
                                static_cast<double>(free_b) / (1024.0 * 1024.0));
                }
            }
            if (run_vae(&rerr, vstats, vae_load_ms)) {
                vae_ok = true;
                if (dit.is_loaded()) {
                    std::printf("[Stage 3/3] Kept Qwen-Image-2.1 DiT resident across VAE\n");
                }
            } else if (!unloaded_for_vae && dit.is_loaded()) {
                std::printf("[Stage 3/3] VAE tight with DiT resident (%s); unloading DiT and retrying...\n", rerr.c_str());
                cudaGetLastError();
                unload_dit();
                rerr.clear();
                vstats = fk::Qwen21VaeDecodeStats{};
                vae_ok = run_vae(&rerr, vstats, vae_load_ms);
            }
        }
        if (!vae_ok) {
            res.error = "Error decoding Qwen-Image-2.1 VAE: " + rerr;
            std::fprintf(stderr, "%s\n", res.error.c_str());
            return false;
        }
        res.vae_ms = elapsed_ms(t_vae_all0, Clock::now());
        res.total_ms = elapsed_ms(t_all_0, Clock::now());
        res.ok = true;
        std::printf("[Stage 3/3] Qwen-Image-2.1 VAE (%dx%d tiles): load=%.1f ms, decode=%.1f ms, weights=%.1f MiB\n",
            vstats.num_tiles_x, vstats.num_tiles_y, vae_load_ms, vstats.total_ms,
            static_cast<double>(vstats.weight_vram_bytes) / (1024.0 * 1024.0));
        std::printf("[DONE] Saved %s (%dx%d RGBA PNG) in %.2f s\n",
            out_png.c_str(), width, height, res.total_ms / 1000.0);
        return true;
    };

    for (size_t pi = 0; pi < opt.prompts.size(); ++pi) {
        const std::string out_png = indexed_output_path(opt.output_path, pi, opt.prompts.size());
        Q21ReqResult res;
        if (!run_q21_one(opt.prompts[pi], out_png, opt.width, opt.height, opt.seed + pi, opt.tiled_vae, 1.0f,
                         opt.ref_images, opt.mask_path, opt.mask_blur, res)) {
            return 1;
        }
    }

    if (opt.serve) {
        std::string ready = "{\"event\":\"ready\",\"version\":\"" + std::string(kEngineVersion) +
                            "\",\"model\":\"qwen21\"" +
                            ",\"gpu\":\"" + fk::json_escape(prop.name) + "\"" +
                            ",\"sm\":\"" + std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\"" +
                            ",\"format\":\"BF16\",\"staged\":true" +
                            ",\"vram_free_gib\":" + format_double(vram_free_gib(), 2) + "}";
        emit_protocol(ready);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            fk::JsonObject req_json;
            std::string perr;
            if (!req_json.parse(line, &perr)) {
                emit_protocol("{\"id\":null,\"ok\":false,\"error\":\"invalid JSON request: " +
                              fk::json_escape(perr) + "\"}");
                continue;
            }
            const std::string id_raw = req_json.raw("id");

            std::string cmd = "generate";
            req_json.get_string("cmd", cmd);
            if (cmd == "quit") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"bye\":true}");
                break;
            }
            if (cmd == "ping") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"pong\":true}");
                continue;
            }
            if (cmd != "generate") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"unknown cmd '" +
                              fk::json_escape(cmd) + "'\"}");
                continue;
            }

            std::string prompt, out_png;
            std::string verr;
            if (!req_json.get_string("prompt", prompt) || prompt.empty()) {
                verr = "\"prompt\" must be a non-empty string";
            } else if (!req_json.get_string("out", out_png) || out_png.empty()) {
                verr = "\"out\" must be a non-empty output PNG path";
            }
            int width = opt.width, height = opt.height;
            uint64_t seed = opt.seed;
            int tiled_vae = opt.tiled_vae;
            float lora_scale = 1.0f;
            long long iv = 0;
            unsigned long long uv = 0;
            double dv = 0.0;
            bool bv = false;
            if (req_json.get_uint("seed", uv)) seed = static_cast<uint64_t>(uv);
            if (req_json.get_int("width", iv)) width = static_cast<int>(iv);
            if (req_json.get_int("height", iv)) height = static_cast<int>(iv);
            if (req_json.get_int("tiled_vae", iv)) tiled_vae = static_cast<int>(iv);
            if (req_json.get_bool("tiled_vae", bv)) tiled_vae = bv ? 1 : 0;
            if (req_json.get_double("lora_scale", dv)) lora_scale = static_cast<float>(dv);

            std::vector<std::string> req_refs;
            for (int ri = 1; ri <= 4; ++ri) {
                std::string rp;
                if (req_json.get_string("ref_image_" + std::to_string(ri), rp) && !rp.empty()) {
                    req_refs.push_back(rp);
                }
            }
            std::string req_mask;
            int req_mask_blur = opt.mask_blur;
            req_json.get_string("mask", req_mask);
            if (req_json.get_int("mask_blur", iv)) req_mask_blur = std::max(0, static_cast<int>(iv));

            if (verr.empty() && (width < 64 || height < 64)) {
                verr = "invalid dimensions (min 64x64)";
            }
            if (!verr.empty()) {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"" + fk::json_escape(verr) + "\"}");
                continue;
            }
            width = round_up(width, 32);
            height = round_up(height, 32);

            Q21ReqResult res;
            const bool ok = run_q21_one(prompt, out_png, width, height, seed, tiled_vae, lora_scale,
                                        req_refs, req_mask, req_mask_blur, res);
            std::string reply = "{\"id\":" + id_raw + ",\"ok\":" + (ok ? "true" : "false");
            if (ok) {
                reply += ",\"out\":\"" + fk::json_escape(out_png) + "\"";
                reply += ",\"width\":" + std::to_string(width);
                reply += ",\"height\":" + std::to_string(height);
                reply += ",\"seed\":" + std::to_string(seed);
                reply += ",\"tokens_in\":" + std::to_string(res.tokens_in);
                reply += ",\"tokens_out\":" + std::to_string(res.tokens_out);
                reply += ",\"timings_ms\":{\"te\":" + format_double(res.te_ms, 1) +
                         ",\"dit\":" + format_double(res.dit_ms, 1) +
                         ",\"vae\":" + format_double(res.vae_ms, 1) +
                         ",\"total\":" + format_double(res.total_ms, 1) + "}";
                reply += ",\"vram_free_gib\":" + format_double(vram_free_gib(), 2);
            } else {
                reply += ",\"error\":\"" + fk::json_escape(res.error) + "\"";
            }
            reply += "}";
            emit_protocol(reply);
        }
    }

    unload_dit();
    return 0;
}

} // namespace

int run_moss_t2i(const CliOptions& opt, const cudaDeviceProp& prop) {
    const float default_cfg = (opt.cfg_scale > 0.0f) ? opt.cfg_scale : 3.0f;
    const int default_steps = (opt.steps > 0) ? opt.steps : 50;

    std::string err;
    fk::Qwen3Tokenizer tok;
    if (!tok.load(opt.tokenizer_dir, &err)) {
        std::fprintf(stderr, "Failed to load MOSS tokenizer (%s): %s\n", opt.tokenizer_dir.c_str(), err.c_str());
        return 1;
    }

    PromptEmbeddingCache pcache;
    pcache.init(opt.te_path + "_moss_qwen35_fp8", opt.enable_prompt_cache);

    fk::Qwen35TextEncoder te;
    fk::MossDitEngine dit;
    fk::Flux2VaeDecoder vae;

    auto ensure_vae = [&](std::string* e) -> bool {
        if (vae.is_loaded()) return true;
        return vae.load(opt.vae_path, e);
    };
    auto ensure_dit = [&](std::string* e) -> bool {
        if (dit.is_loaded()) return true;
        return dit.load(opt.dit_path, {}, opt.max_resident_blocks, e, opt.use_fp8_dit);
    };
    auto ensure_te = [&](std::string* e) -> bool {
        if (te.is_loaded()) return true;
        return te.load(opt.te_path, /*online_fp8=*/true, e);
    };

    struct MossReqResult {
        int pos_tokens = 0;
        int neg_tokens = 0;
        double te_ms = 0.0;
        double dit_ms = 0.0;
        double vae_ms = 0.0;
        double total_ms = 0.0;
        double dit_step_ms = 0.0;
        double lat_mean = 0.0;
        double lat_std = 0.0;
        int lat_nan = 0;
        std::string error;
    };

    auto emit_moss_progress = [](int step, int total_steps, void* user) {
        if (user && *static_cast<const bool*>(user)) {
            emit_protocol("{\"event\":\"progress\",\"step\":" + std::to_string(step) +
                          ",\"total\":" + std::to_string(total_steps) + "}");
        }
    };

    auto parse_layer_list = [](const std::string& spec) -> std::vector<int> {
        std::vector<int> out;
        if (spec.empty() || spec == "none" || spec == "NONE") return out;
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                int idx = std::atoi(item.c_str());
                if (idx >= 0 && idx < 42) out.push_back(idx);
            }
        }
        return out;
    };

    auto encode_one_cached = [&](const std::string& raw_prompt,
                                 std::vector<float>& emb_out,
                                 int& tok_count_out,
                                 bool& hit_out,
                                 std::string* e) -> bool {
        // Parse ComfyUI/A1111 prompt weights: (phrase:1.2), (phrase), [phrase]
        const fk::ParsedPrompt parsed = fk::parse_prompt_weights(raw_prompt);
        const std::string prefix_str = "<|im_start|>user\n";
        const std::string suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        const std::vector<int32_t> prefix_ids = tok.encode(prefix_str);
        const std::vector<int32_t> suffix_ids = tok.encode(suffix_str);

        std::vector<int32_t> ids = prefix_ids;
        std::vector<float> weights(prefix_ids.size(), 1.0f);
        for (const auto& seg : parsed.segments) {
            if (seg.text.empty()) continue;
            auto seg_ids = tok.encode(seg.text);
            ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
            weights.insert(weights.end(), seg_ids.size(), seg.weight);
        }
        ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());
        weights.insert(weights.end(), suffix_ids.size(), 1.0f);

        const std::string cache_key = prefix_str + parsed.plain_text + suffix_str;
        tok_count_out = static_cast<int>(ids.size());
        const size_t expected_bytes = static_cast<size_t>(tok_count_out) * 4096ULL * sizeof(float);

        std::vector<uint8_t> cached;
        const char* tier = pcache.try_get(cache_key, tok_count_out, tok_count_out, expected_bytes, cached);
        if (tier) {
            emb_out.resize(static_cast<size_t>(tok_count_out) * 4096ULL);
            std::memcpy(emb_out.data(), cached.data(), expected_bytes);
            hit_out = true;
        } else {
            hit_out = false;
            if (!te.is_loaded() && dit.is_loaded() && vram_free_gib() < 7.2) {
                dit.unload();
            }
            if (!ensure_te(e)) return false;
            fk::Qwen35EncodeStats st{};
            if (!te.encode(ids, emb_out, &st, e)) return false;
            pcache.put(cache_key, tok_count_out, tok_count_out, emb_out.data(), expected_bytes);
        }

        // Apply RMS-preserving FP32 token weighting if any segment deviates from 1.0
        if (parsed.has_weights && !emb_out.empty()) {
            double sq_before = 0.0;
            for (float v : emb_out) sq_before += static_cast<double>(v) * v;
            for (int t = 0; t < tok_count_out; ++t) {
                const float wt = weights[t];
                if (std::fabs(wt - 1.0f) < 1e-5f) continue;
                float* row = emb_out.data() + static_cast<size_t>(t) * 4096ULL;
                for (int d = 0; d < 4096; ++d) row[d] *= wt;
            }
            double sq_after = 0.0;
            for (float v : emb_out) sq_after += static_cast<double>(v) * v;
            if (sq_after > 1e-12 && sq_before > 1e-12) {
                const float rescale = static_cast<float>(std::sqrt(sq_before / sq_after));
                for (float& v : emb_out) v *= rescale;
            }
        }
        return true;
    };

    auto run_moss_one = [&](const std::string& prompt,
                            const std::string& neg_prompt,
                            const std::string& out_png,
                            int width, int height,
                            int steps, float cfg_scale,
                            uint64_t seed,
                            bool fp8_attn,
                            const std::vector<int>& uncond_skip,
                            const std::vector<int>& slg_layers,
                            float slg_scale, float slg_start, float slg_stop,
                            bool serve_progress,
                            MossReqResult& res) -> bool {
        const auto t_req0 = std::chrono::steady_clock::now();
        const int h_lat = height / 16;
        const int w_lat = width / 16;
        const bool do_cfg = (cfg_scale != 1.0f);

        // Stage 1: Text Encoding (with two-tier RAM + disk .fkpc cache)
        const auto t_te0 = std::chrono::steady_clock::now();
        std::vector<float> pos_emb, neg_emb;
        bool pos_hit = false, neg_hit = false;
        if (!encode_one_cached(prompt, pos_emb, res.pos_tokens, pos_hit, &res.error)) return false;
        if (do_cfg) {
            if (!encode_one_cached(neg_prompt, neg_emb, res.neg_tokens, neg_hit, &res.error)) return false;
        }
        res.te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_te0).count();

        // Keep TE resident if DiT + VAE scratch fits; otherwise unload TE before loading DiT
        const double dit_need_gib = opt.use_fp8_dit ? 5.6 : 10.2;
        if (te.is_loaded() && !dit.is_loaded() && vram_free_gib() < dit_need_gib) {
            te.unload();
        }
        if (!ensure_dit(&res.error)) return false;

        // Stage 2: MOSS 5B DiT Sampling (hot resident reuse across requests!)
        const size_t lat_elems = static_cast<size_t>(128) * h_lat * w_lat;
        std::vector<float> init_lat(lat_elems);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < lat_elems; ++i) init_lat[i] = dist(rng);

        fk::MossSampleConfig scfg;
        scfg.width = width;
        scfg.height = height;
        scfg.steps = steps;
        scfg.guidance_scale = cfg_scale;
        scfg.fp8_attn = fp8_attn;
        scfg.uncond_skip_layers = uncond_skip;
        scfg.slg_layers = slg_layers;
        scfg.slg_scale = slg_scale;
        scfg.slg_start = slg_start;
        scfg.slg_stop = slg_stop;
        scfg.seed = seed;
        scfg.on_step = serve_progress ? emit_moss_progress : nullptr;
        scfg.on_step_user = &serve_progress;

        std::vector<float> latents_out;
        fk::MossDitRunStats dst{};
        if (!dit.sample(init_lat.data(), h_lat, w_lat,
                        pos_emb.data(), res.pos_tokens,
                        do_cfg ? neg_emb.data() : nullptr, res.neg_tokens,
                        scfg, latents_out, &dst, &res.error)) {
            return false;
        }
        res.dit_ms = dst.denoise_ms;
        res.dit_step_ms = dst.step_avg_ms;

        int nans = 0;
        double sum = 0.0, sq = 0.0;
        for (float v : latents_out) {
            if (!std::isfinite(v)) ++nans;
            else { sum += v; sq += static_cast<double>(v) * v; }
        }
        res.lat_nan = nans;
        res.lat_mean = latents_out.empty() ? 0.0 : sum / static_cast<double>(latents_out.size());
        res.lat_std = latents_out.empty() ? 0.0 : std::sqrt(std::max(0.0, sq / static_cast<double>(latents_out.size()) - res.lat_mean * res.lat_mean));

        // Stage 3: FLUX.2 VAE Decode (keep DiT hot; unload TE only if free VRAM is below VAE scratch need)
        const double vae_need_gib = (static_cast<double>(width) * height >= 1024.0 * 1024.0) ? 4.8 : 2.2;
        if (te.is_loaded() && vram_free_gib() < vae_need_gib) {
            te.unload();
        }
        if (!ensure_vae(&res.error)) return false;
        fk::Flux2VaeDecodeStats vst{};
        if (!vae.decode_to_png(latents_out.data(), h_lat, w_lat, out_png, {}, &vst, &res.error)) {
            return false;
        }
        res.vae_ms = vst.total_ms;
        res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req0).count();
        return true;
    };

    if (opt.serve) {
        // Pre-warm DiT + VAE once for instant hot serving (0 ms DiT load per request!)
        if (!ensure_dit(&err)) {
            std::fprintf(stderr, "Failed to pre-load MOSS DiT: %s\n", err.c_str());
            return 1;
        }
        if (!ensure_vae(&err)) {
            std::fprintf(stderr, "Failed to pre-load FLUX.2 VAE: %s\n", err.c_str());
            return 1;
        }
        std::string ready = "{\"event\":\"ready\",\"version\":\"" + std::string(kEngineVersion) +
                            "\",\"model\":\"moss\"" +
                            ",\"gpu\":\"" + fk::json_escape(prop.name) + "\"" +
                            ",\"sm\":\"" + std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\"" +
                            ",\"format\":\"" + std::string(dit.is_fp8() ? "FP8_W8A8_TC" : "BF16") + "\"" +
                            ",\"vram_free_gib\":" + format_double(vram_free_gib(), 2) + "}";
        emit_protocol(ready);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            fk::JsonObject req_json;
            std::string perr;
            if (!req_json.parse(line, &perr)) {
                emit_protocol("{\"id\":null,\"ok\":false,\"error\":\"invalid JSON request: " +
                              fk::json_escape(perr) + "\"}");
                continue;
            }
            const std::string id_raw = req_json.raw("id");
            std::string cmd = "generate";
            req_json.get_string("cmd", cmd);
            if (cmd == "quit") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"bye\":true}");
                break;
            }
            if (cmd == "ping") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"pong\":true}");
                continue;
            }
            if (cmd != "generate") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"unknown cmd '" +
                              fk::json_escape(cmd) + "'\"}");
                continue;
            }

            std::string prompt, neg_prompt = opt.neg_prompt, out_png;
            std::string verr;
            if (!req_json.get_string("prompt", prompt) || prompt.empty()) {
                verr = "\"prompt\" must be a non-empty string";
            } else if (!req_json.get_string("out", out_png) || out_png.empty()) {
                verr = "\"out\" must be a non-empty output PNG path";
            }
            req_json.get_string("neg_prompt", neg_prompt);

            int width = opt.width, height = opt.height, steps = default_steps;
            float cfg_scale = default_cfg;
            uint64_t seed = opt.seed;
            bool fp8_attn = opt.use_fp8_attn;
            long long iv = 0;
            unsigned long long uv = 0;
            double dv = 0.0;
            bool bv = false;
            if (req_json.get_int("width", iv)) width = static_cast<int>(iv);
            if (req_json.get_int("height", iv)) height = static_cast<int>(iv);
            if (req_json.get_int("steps", iv)) steps = std::max(1, static_cast<int>(iv));
            if (req_json.get_double("cfg", dv)) cfg_scale = static_cast<float>(dv);
            if (req_json.get_uint("seed", uv)) seed = static_cast<uint64_t>(uv);
            if (req_json.get_bool("fp8_attn", bv)) fp8_attn = bv;

            if (verr.empty() && (width < 64 || height < 64)) {
                verr = "invalid dimensions (min 64x64)";
            }
            if (!verr.empty()) {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"" + fk::json_escape(verr) + "\"}");
                continue;
            }
            width = round_up(width, 16);
            height = round_up(height, 16);

            std::string req_uncond_skip = opt.uncond_skip_layers_str;
            std::string req_slg_layers = opt.slg_layers_str;
            float req_slg_scale = opt.slg_scale;
            float req_slg_start = opt.slg_start;
            float req_slg_stop = opt.slg_stop;
            req_json.get_string("uncond_skip_layers", req_uncond_skip);
            req_json.get_string("slg_layers", req_slg_layers);
            if (req_json.get_double("slg_scale", dv)) req_slg_scale = std::max(0.0f, static_cast<float>(dv));
            if (req_json.get_double("slg_start", dv)) req_slg_start = std::clamp(static_cast<float>(dv), 0.0f, 1.0f);
            if (req_json.get_double("slg_stop", dv)) req_slg_stop = std::clamp(static_cast<float>(dv), 0.0f, 1.0f);

            MossReqResult res;
            const bool ok = run_moss_one(prompt, neg_prompt, out_png, width, height, steps, cfg_scale,
                                         seed, fp8_attn,
                                         parse_layer_list(req_uncond_skip), parse_layer_list(req_slg_layers),
                                         req_slg_scale, req_slg_start, req_slg_stop,
                                         /*serve_progress=*/true, res);
            std::string reply = "{\"id\":" + id_raw + ",\"ok\":" + (ok ? "true" : "false");
            if (ok) {
                reply += ",\"out\":\"" + fk::json_escape(out_png) + "\"";
                reply += ",\"width\":" + std::to_string(width);
                reply += ",\"height\":" + std::to_string(height);
                reply += ",\"steps\":" + std::to_string(steps);
                reply += ",\"seed\":" + std::to_string(seed);
                reply += ",\"pos_tokens\":" + std::to_string(res.pos_tokens);
                reply += ",\"neg_tokens\":" + std::to_string(res.neg_tokens);
                reply += ",\"timings_ms\":{\"te\":" + format_double(res.te_ms, 1) +
                         ",\"dit\":" + format_double(res.dit_ms, 1) +
                         ",\"vae\":" + format_double(res.vae_ms, 1) +
                         ",\"total\":" + format_double(res.total_ms, 1) + "}";
                reply += ",\"vram_free_gib\":" + format_double(vram_free_gib(), 2);
            } else {
                reply += ",\"error\":\"" + fk::json_escape(res.error) + "\"";
            }
            reply += "}";
            emit_protocol(reply);
        }
        return 0;
    }

    // One-shot CLI mode
    const std::string prompt = opt.prompts.empty() ? "" : opt.prompts[0];
    std::printf("================================================================\n");
    std::printf("  fast-krea — Native CUDA MOSS-Image-SFT Engine\n");
    std::printf("  GPU: %s (SM %d.%d) | Resolution: %dx%d | Steps: %d | CFG: %.2f | Seed: %llu\n",
                prop.name, prop.major, prop.minor, opt.width, opt.height, default_steps, default_cfg,
                static_cast<unsigned long long>(opt.seed));
    std::printf("================================================================\n");

    MossReqResult res;
    if (!run_moss_one(prompt, opt.neg_prompt, opt.output_path, opt.width, opt.height,
                      default_steps, default_cfg, opt.seed, opt.use_fp8_attn,
                      parse_layer_list(opt.uncond_skip_layers_str), parse_layer_list(opt.slg_layers_str),
                      opt.slg_scale, opt.slg_start, opt.slg_stop,
                      false, res)) {
        std::fprintf(stderr, "MOSS generation failed: %s\n", res.error.c_str());
        return 1;
    }
    std::printf("  Tokens: pos=%d, neg=%d\n", res.pos_tokens, res.neg_tokens);
    std::printf("  [Stage 1] Qwen3.5-9B (FP8): te=%.1f ms\n", res.te_ms);
    std::printf("  [Stage 2] MOSS 5B DiT (%s%s): denoise=%.1f ms (%.1f ms/step) | lat mean=%.3f std=%.3f nan=%d\n",
                dit.is_fp8() ? "FP8 W8A8 TC" : "BF16 fused",
                opt.use_fp8_attn ? "+FP8-FA" : "",
                res.dit_ms, res.dit_step_ms, res.lat_mean, res.lat_std, res.lat_nan);
    std::printf("  [Stage 3] FLUX.2 VAE (FP32): decode=%.1f ms -> %s\n", res.vae_ms, opt.output_path.c_str());
    std::printf("  TOTAL END-TO-END: %.2f s\n", res.total_ms / 1000.0);
    return 0;
}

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
            utf8_argv.push_back(utf8_storage.back().data());
        }
        LocalFree(w_argv);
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

    if (opt.model_type == "qwen21") {
        return run_qwen21_t2i(opt, prop);
    }
    if (opt.model_type == "moss") {
        return run_moss_t2i(opt, prop);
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

    const int H_lat_def = opt.height / 8;
    const int W_lat_def = opt.width / 8;
    const int L_img_def = (H_lat_def / 2) * (W_lat_def / 2);
    const float preview_mu = (opt.mu >= 0.0f) ? opt.mu
                                              : ((opt.steps <= 12) ? 1.15f : fk::compute_dynamic_mu(L_img_def));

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
    if (!opt.serve) {
        std::printf("  Resolution: %dx%d | Steps: %d | mu: %.4f | CFG: %.2f | Seed: %llu | VAE: %s\n",
                    opt.width, opt.height, opt.steps, preview_mu, opt.cfg_scale,
                    static_cast<unsigned long long>(opt.seed),
                    opt.tiled_vae == 1 ? "Tiled" : (opt.tiled_vae == 0 ? "Untiled" : "Auto"));
    } else {
        std::printf("  Mode: --serve (JSON-lines requests on stdin, replies prefixed with %s)\n",
                    kProtocolPrefix);
    }
    if (!opt.loras.empty() && opt.lora_mode == fk::LoraMode::Side) {
        std::printf("  LoRA mode: side-branch (quantized weights untouched, per-request strength)\n");
    }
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
    PromptEmbeddingCache prompt_cache;
    prompt_cache.init(opt.te_path, opt.enable_prompt_cache);

    if (!use_staged) {
        auto t0 = Clock::now();
        if (!te.load(opt.te_path, 1058, &err)) {
            std::fprintf(stderr, "Failed to load Qwen3-VL text encoder: %s\n", err.c_str());
            return 1;
        }
        auto t1 = Clock::now();
        budget.refresh();
        double dit_load_ms = 0.0;
        if (!dit.load_weights(opt.dit_path, &budget, opt.max_resident_blocks, &dit_load_ms, &err,
                              opt.loras, opt.lora_mode, opt.height / 8, opt.width / 8, 256)) {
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
                    static_cast<double>(vae.weight_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    elapsed_ms(t_startup0, t3) / 1000.0);
        print_vram("AllLoaded");
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "Failed to create CUDA stream.\n");
        return 1;
    }

    // Negative prompt cache (encoded once per distinct negative prompt when --cfg > 0)
    std::vector<__nv_bfloat16> h_neg_hiddens_cache;
    std::string cached_neg_prompt;
    int cached_L_neg_out = 0;
    __nv_bfloat16* d_persistent_uncond_ctx = nullptr; // Reused across requests when !use_staged

    auto run_one = [&](const GenRequest& req, GenResult& res) -> bool {
        auto t_e2e0 = Clock::now();
        res = GenResult{};
        res.width = req.width;
        res.height = req.height;
        res.steps = req.steps;
        res.seed = req.seed;
        err.clear();

        std::printf("\n--- Generating: \"%s\" -> %s (seed=%llu) ---\n",
                    req.prompt.c_str(), req.out_png.c_str(), static_cast<unsigned long long>(req.seed));

        auto fail = [&](const std::string& msg) -> bool {
            res.error = msg;
            std::fprintf(stderr, "%s\n", msg.c_str());
            return false;
        };

        const int H_lat = req.height / 8;
        const int W_lat = req.width / 8;
        const size_t latent_numel = static_cast<size_t>(16) * H_lat * W_lat;
        const bool use_cfg = (req.cfg_scale > 0.0f);
        const bool use_tiled_vae = (req.tiled_vae == 1) ||
                                   (req.tiled_vae < 0 &&
                                    (use_staged || static_cast<long long>(req.width) * req.height > 1024 * 1024));

        // Invalidate the cached uncond context when the negative prompt changes.
        if (use_cfg && req.neg_prompt != cached_neg_prompt) {
            h_neg_hiddens_cache.clear();
            h_neg_hiddens_cache.shrink_to_fit();
            if (d_persistent_uncond_ctx) {
                cudaFree(d_persistent_uncond_ctx);
                d_persistent_uncond_ctx = nullptr;
            }
            cached_L_neg_out = 0;
            cached_neg_prompt = req.neg_prompt;
        }

        // Tokenize positive prompt (and negative prompt if needed for the first time)
        auto tokenize_weighted_krea2 = [&](const fk::ParsedPrompt& pp,
                                           std::vector<float>& out_weights) -> std::vector<int32_t> {
            out_weights.clear();
            if (!pp.has_weights) {
                return tokenizer.encode_krea2_prompt(pp.plain_text);
            }
            const auto prefix = tokenizer.encode(fk::Qwen3Tokenizer::kKrea2PromptPrefix);
            const auto suffix = tokenizer.encode(fk::Qwen3Tokenizer::kKrea2PromptSuffix);
            const size_t max_total = static_cast<size_t>(
                fk::Qwen3Tokenizer::kDefaultMaxOutputTokens + fk::Qwen3Tokenizer::kPrefixDropTokens);
            const size_t max_user = (max_total > prefix.size() + suffix.size())
                                        ? (max_total - prefix.size() - suffix.size())
                                        : 0;
            std::vector<int32_t> ids;
            ids.reserve(prefix.size() + max_user + suffix.size());
            ids.insert(ids.end(), prefix.begin(), prefix.end());

            std::vector<float> user_weights;
            size_t user_count = 0;
            for (const auto& seg : pp.segments) {
                if (user_count >= max_user) break;
                const auto seg_ids = tokenizer.encode(seg.text);
                for (int32_t tid : seg_ids) {
                    if (user_count >= max_user) break;
                    ids.push_back(tid);
                    user_weights.push_back(seg.weight);
                    ++user_count;
                }
            }
            ids.insert(ids.end(), suffix.begin(), suffix.end());
            out_weights.assign(user_weights.begin(), user_weights.end());
            out_weights.insert(out_weights.end(), suffix.size(), 1.0f);
            return ids;
        };

        const fk::ParsedPrompt pos_parsed = fk::parse_prompt_weights(req.prompt);
        std::vector<float> pos_token_weights;
        auto tokens = tokenize_weighted_krea2(pos_parsed, pos_token_weights);
        int L_in = static_cast<int>(tokens.size());
        int L_out = L_in - fk::Qwen3Tokenizer::kPrefixDropTokens;
        if (L_out <= 0) {
            return fail("Error: tokenized prompt too short (" + std::to_string(L_in) + " tokens)");
        }
        if (pos_parsed.has_weights) {
            std::printf("  [PromptWeight] Active (%zu segments, %d tokens)\n",
                        pos_parsed.segments.size(), L_out);
        }

        std::vector<int32_t> neg_tokens;
        std::vector<float> neg_token_weights;
        fk::ParsedPrompt neg_parsed;
        int L_neg_in = 0;
        const bool need_te_neg = use_cfg && h_neg_hiddens_cache.empty() && (d_persistent_uncond_ctx == nullptr);
        if (need_te_neg) {
            neg_parsed = fk::parse_prompt_weights(req.neg_prompt);
            neg_tokens = tokenize_weighted_krea2(neg_parsed, neg_token_weights);
            L_neg_in = static_cast<int>(neg_tokens.size());
            cached_L_neg_out = L_neg_in - fk::Qwen3Tokenizer::kPrefixDropTokens;
            if (cached_L_neg_out <= 0) {
                return fail("Error: tokenized negative prompt too short (" + std::to_string(L_neg_in) + " tokens)");
            }
        }

        // Stage 1: Qwen3-VL FP8 Text Encode -> [L_out, 12, 2560] BF16 (with RAM + disk prompt cache)
        const size_t hiddens_bytes = te.output_bytes(L_in, fk::Qwen3Tokenizer::kPrefixDropTokens);
        __nv_bfloat16* d_hiddens = nullptr;
        if (cudaMalloc(&d_hiddens, hiddens_bytes) != cudaSuccess) {
            return fail("cudaMalloc failed for TE hiddens (" + std::to_string(hiddens_bytes) + " bytes)");
        }

        auto t_te0 = Clock::now();
        std::vector<uint8_t> cached_pos_bytes;
        const char* pos_hit = prompt_cache.try_get(req.prompt, L_in, L_out, hiddens_bytes, cached_pos_bytes);

        std::vector<uint8_t> cached_neg_bytes;
        const char* neg_hit = nullptr;
        size_t neg_bytes = 0;
        if (need_te_neg) {
            neg_bytes = te.output_bytes(L_neg_in, fk::Qwen3Tokenizer::kPrefixDropTokens);
            neg_hit = prompt_cache.try_get(req.neg_prompt, L_neg_in, cached_L_neg_out, neg_bytes, cached_neg_bytes);
            if (neg_hit) {
                h_neg_hiddens_cache.resize(neg_bytes / sizeof(__nv_bfloat16));
                std::memcpy(h_neg_hiddens_cache.data(), cached_neg_bytes.data(), neg_bytes);
            }
        }

        const bool need_te_run = (!pos_hit) || (need_te_neg && !neg_hit);
        if (need_te_run) {
            if (use_staged && dit.is_loaded()) {
                dit.unload();
                budget.refresh();
            }
            if (use_staged && !te.is_loaded()) {
                const int max_te_len = std::max({L_in, L_neg_in, 64});
                if (!te.load(opt.te_path, max_te_len, &err)) {
                    cudaFree(d_hiddens);
                    return fail("TE load failed: " + err);
                }
            }
            if (!pos_hit) {
                fk::TextEncodeResult te_res{};
                if (!te.encode_tokens(tokens, d_hiddens, fk::Qwen3Tokenizer::kPrefixDropTokens, stream, &te_res, &err)) {
                    cudaFree(d_hiddens);
                    return fail("TE encode failed: " + err);
                }
                if (opt.enable_prompt_cache || pos_parsed.has_weights) {
                    cached_pos_bytes.resize(hiddens_bytes);
                    cudaMemcpyAsync(cached_pos_bytes.data(), d_hiddens, hiddens_bytes, cudaMemcpyDeviceToHost, stream);
                }
            } else {
                cudaMemcpyAsync(d_hiddens, cached_pos_bytes.data(), hiddens_bytes, cudaMemcpyHostToDevice, stream);
            }
            if (need_te_neg && !neg_hit) {
                __nv_bfloat16* d_neg_hid = nullptr;
                if (cudaMalloc(&d_neg_hid, neg_bytes) != cudaSuccess) {
                    cudaFree(d_hiddens);
                    return fail("cudaMalloc failed for negative TE hiddens");
                }
                fk::TextEncodeResult neg_res{};
                if (!te.encode_tokens(neg_tokens, d_neg_hid, fk::Qwen3Tokenizer::kPrefixDropTokens, stream, &neg_res, &err)) {
                    cudaFree(d_neg_hid);
                    cudaFree(d_hiddens);
                    return fail("TE negative encode failed: " + err);
                }
                h_neg_hiddens_cache.resize(neg_bytes / sizeof(__nv_bfloat16));
                cudaMemcpyAsync(h_neg_hiddens_cache.data(), d_neg_hid, neg_bytes, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                cudaFree(d_neg_hid);
                if (neg_parsed.has_weights) {
                    const int stride = static_cast<int>(neg_bytes / (sizeof(uint16_t) * static_cast<size_t>(cached_L_neg_out)));
                    fk::apply_token_weights_bf16(
                        reinterpret_cast<uint16_t*>(h_neg_hiddens_cache.data()),
                        cached_L_neg_out, stride, neg_token_weights, /*preserve_rms=*/true);
                }
                prompt_cache.put(req.neg_prompt, L_neg_in, cached_L_neg_out, h_neg_hiddens_cache.data(), neg_bytes);
            } else {
                cudaStreamSynchronize(stream);
            }
            if (!pos_hit && pos_parsed.has_weights) {
                const int stride = static_cast<int>(hiddens_bytes / (sizeof(uint16_t) * static_cast<size_t>(L_out)));
                const float rscale = fk::apply_token_weights_bf16(
                    reinterpret_cast<uint16_t*>(cached_pos_bytes.data()),
                    L_out, stride, pos_token_weights, /*preserve_rms=*/true);
                cudaMemcpyAsync(d_hiddens, cached_pos_bytes.data(), hiddens_bytes, cudaMemcpyHostToDevice, stream);
                cudaStreamSynchronize(stream);
                std::printf("  [PromptWeight] Applied token weights (rms_scale=%.4f)\n", rscale);
            }
            if (!pos_hit && opt.enable_prompt_cache) {
                prompt_cache.put(req.prompt, L_in, L_out, cached_pos_bytes.data(), hiddens_bytes);
            }
            if (use_staged) {
                te.unload();
                budget.refresh();
            }
        } else {
            cudaMemcpyAsync(d_hiddens, cached_pos_bytes.data(), hiddens_bytes, cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
            std::printf("  [PromptCache] Hit (%s): skipped Qwen3-VL load & encode\n", pos_hit);
        }
        double te_ms = elapsed_ms(t_te0, Clock::now());

        // Stage 2: Krea-2 DiT TextFusion (cached once) + FlowMatch Euler Sampling
        if (use_staged && !dit.is_loaded()) {
            // Reserve headroom for tiled QwenImageVaeDecoder so DiT stays resident across VAE
            // and subsequent cache-hit requests skip the 5-14 s DiT reload.
            constexpr size_t kStagedVaeReserve = 1024ULL * 1024ULL * 1024ULL;
            bool vae_reserved = false;
            if (opt.max_resident_blocks < 0) {
                vae_reserved = budget.try_reserve(kStagedVaeReserve);
            }
            double dit_load_ms = 0.0;
            const bool load_ok = dit.load_weights(
                opt.dit_path, &budget, opt.max_resident_blocks, &dit_load_ms, &err,
                opt.loras, opt.lora_mode, req.height / 8, req.width / 8, std::max(L_out, 256));
            if (vae_reserved) {
                budget.release(kStagedVaeReserve);
            }
            if (!load_ok) {
                cudaFree(d_hiddens);
                return fail("DiT load failed: " + err);
            }
            std::printf("  [Staged] Loaded DiT [%s] in %.0f ms (%s)\n",
                        fk::quant_format_name(dit.loaded_format()),
                        dit_load_ms,
                        format_dit_residency(dit).c_str());
        }

        __nv_bfloat16* d_ctx = nullptr;
        size_t ctx_bytes = static_cast<size_t>(L_out) * dit.config().hidden_size * sizeof(__nv_bfloat16);
        if (cudaMalloc(&d_ctx, ctx_bytes) != cudaSuccess) {
            cudaFree(d_hiddens);
            return fail("cudaMalloc failed for cached ctx");
        }

        __nv_bfloat16* d_uncond_ctx = d_persistent_uncond_ctx;
        bool free_uncond_after = false;

        auto t_tf0 = Clock::now();
        if (!dit.encode_txtfusion(d_hiddens, L_out, d_ctx, stream, &err)) {
            cudaFree(d_ctx);
            cudaFree(d_hiddens);
            return fail("TextFusion failed: " + err);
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
                return fail("cudaMalloc failed for negative TextFusion ctx");
            }
            cudaMemcpyAsync(d_neg_hid, h_neg_hiddens_cache.data(), neg_hid_bytes, cudaMemcpyHostToDevice, stream);
            if (!dit.encode_txtfusion(d_neg_hid, cached_L_neg_out, d_uncond_ctx, stream, &err)) {
                cudaFree(d_neg_hid);
                cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                cudaFree(d_hiddens);
                return fail("Negative TextFusion failed: " + err);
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
        generate_gaussian_latent(h_latent, 16, H_lat, W_lat, req.seed);

        const bool has_init_img = !req.init_image_path.empty();
        const bool has_mask = has_init_img && !req.mask_path.empty();
        const float req_denoise = std::clamp(req.denoise, 0.0f, 1.0f);
        double dit_ms = 0.0;
        double enc_ms = 0.0;
        fk::SampleTimings dit_timings{};
        std::vector<float> h_inpaint_z0;
        std::vector<float> h_inpaint_noise;
        std::vector<float> h_inpaint_mask_hw;

        if (has_init_img && (req_denoise < 0.9999f || has_mask)) {
            std::vector<uint8_t> init_rgba;
            int iw = 0, ih = 0;
            if (!fk::load_image_rgba(req.init_image_path, iw, ih, init_rgba, &err)) {
                if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                return fail("Failed to load --init-image: " + err);
            }
            if (iw != req.width || ih != req.height) {
                std::vector<uint8_t> resized;
                if (!fk::resize_image_rgba(init_rgba.data(), iw, ih, req.width, req.height, resized, &err)) {
                    if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                    cudaFree(d_ctx);
                    return fail("Failed to resize --init-image: " + err);
                }
                init_rgba.swap(resized);
            }
            std::vector<uint8_t> init_rgb;
            fk::flatten_rgba_over_white_rgb(init_rgba.data(), req.width, req.height, init_rgb);

            // Encode init image via QwenImageVaeEncoder (loaded on demand and unloaded before DiT sampling)
            auto t_enc0 = Clock::now();
            fk::QwenImageVaeEncoder vae_enc;
            fk::QwenVaeEncodeStats enc_stats{};
            std::vector<float> z_init;
            const bool enc_loaded = vae_enc.load(opt.vae_path, &err);
            bool enc_ok = false;
            if (enc_loaded) {
                enc_ok = vae_enc.encode_rgb_u8(
                    init_rgb.data(), req.height, req.width, z_init, /*apply_norm=*/true, &enc_stats, &err);
                vae_enc.unload();
            }
            enc_ms = elapsed_ms(t_enc0, Clock::now());
            if (!enc_ok || z_init.size() != latent_numel) {
                if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                return fail("VAE encode failed: " + (err.empty() ? "latent size mismatch" : err));
            }
            std::printf("[Img2Img] VAE encode %dx%d -> [16,%d,%d] in %.1f ms (denoise=%.3f, mask=%s)\n",
                        req.width, req.height, H_lat, W_lat, enc_ms, req_denoise, has_mask ? "yes" : "no");
            std::fflush(stdout);

            if (has_mask) {
                if (!load_qwen21_latent_mask(req.mask_path, req.width, req.height, req.mask_blur,
                                             h_inpaint_mask_hw, &err, /*stride=*/8)) {
                    if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                    cudaFree(d_ctx);
                    return fail("Failed to load --mask: " + err);
                }
                float sum_m = 0.0f;
                for (float m : h_inpaint_mask_hw) sum_m += m;
                std::printf("[Inpaint] Loaded mask %s (blur=%d, active=%.1f%%)\n",
                            req.mask_path.c_str(), req.mask_blur,
                            100.0f * (sum_m / static_cast<float>(std::max<size_t>(1, h_inpaint_mask_hw.size()))));
                h_inpaint_z0 = z_init;
                h_inpaint_noise = h_latent;
            }

            if (req_denoise <= 0.0001f) {
                h_latent.swap(z_init);
                if (free_uncond_after && d_uncond_ctx) {
                    cudaFree(d_uncond_ctx);
                    d_uncond_ctx = nullptr;
                }
                cudaFree(d_ctx);
                d_ctx = nullptr;
            } else if (req_denoise < 0.9999f) {
                const int L_img = (H_lat / 2) * (W_lat / 2);
                float eff_mu = 1.15f;
                if (req.mu >= 0.0f) eff_mu = req.mu;
                else if (req.steps > 12) eff_mu = fk::compute_dynamic_mu(L_img);
                fk::FlowMatchEulerScheduler sched(eff_mu);
                const std::vector<float> sigmas = sched.build_sigmas(req.steps);
                const int eff_steps = std::clamp(static_cast<int>(std::lround(req.steps * req_denoise)), 1, req.steps);
                const int start_step = req.steps - eff_steps;
                const float sigma_start = sigmas[static_cast<size_t>(start_step)];
                const float one_minus_sigma = 1.0f - sigma_start;
                for (size_t i = 0; i < latent_numel; ++i) {
                    h_latent[i] = one_minus_sigma * z_init[i] + sigma_start * h_latent[i];
                }
                std::printf("[Img2Img] start_step=%d/%d (eff_steps=%d, sigma=%.4f, mu=%.3f)\n",
                            start_step, req.steps, eff_steps, sigma_start, eff_mu);
                std::fflush(stdout);
            }
        }

        if (!(has_init_img && req_denoise <= 0.0001f)) {
            float* d_latent = nullptr;
            float* d_inpaint_z0 = nullptr;
            float* d_inpaint_noise = nullptr;
            float* d_inpaint_mask = nullptr;
            auto free_inpaint_bufs = [&]() {
                if (d_inpaint_z0) { cudaFree(d_inpaint_z0); d_inpaint_z0 = nullptr; }
                if (d_inpaint_noise) { cudaFree(d_inpaint_noise); d_inpaint_noise = nullptr; }
                if (d_inpaint_mask) { cudaFree(d_inpaint_mask); d_inpaint_mask = nullptr; }
            };
            if (cudaMalloc(&d_latent, latent_numel * sizeof(float)) != cudaSuccess) {
                if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                return fail("cudaMalloc failed for latent");
            }
            cudaMemcpyAsync(d_latent, h_latent.data(), latent_numel * sizeof(float), cudaMemcpyHostToDevice, stream);

            if (has_mask && !h_inpaint_z0.empty() && !h_inpaint_mask_hw.empty()) {
                const size_t mask_bytes = h_inpaint_mask_hw.size() * sizeof(float);
                if (cudaMalloc(&d_inpaint_z0, latent_numel * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_inpaint_noise, latent_numel * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_inpaint_mask, mask_bytes) != cudaSuccess) {
                    free_inpaint_bufs();
                    cudaFree(d_latent);
                    if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                    cudaFree(d_ctx);
                    return fail("cudaMalloc failed for inpaint buffers");
                }
                cudaMemcpyAsync(d_inpaint_z0, h_inpaint_z0.data(), latent_numel * sizeof(float), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_inpaint_noise, h_inpaint_noise.data(), latent_numel * sizeof(float), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_inpaint_mask, h_inpaint_mask_hw.data(), mask_bytes, cudaMemcpyHostToDevice, stream);
            }

            fk::SampleConfig scfg{};
            scfg.num_steps = req.steps;
            scfg.fp4_mode = req.fp4_mode;
            scfg.use_cuda_graph = req.use_cuda_graph;
            scfg.use_fp8_attn = req.use_fp8_attn;
            scfg.guidance_scale = req.cfg_scale;
            scfg.mu = req.mu;
            scfg.lora_scale = req.lora_scale;
            scfg.denoise = has_init_img ? req_denoise : 1.0f;
            scfg.d_inpaint_z0 = d_inpaint_z0;
            scfg.d_inpaint_noise = d_inpaint_noise;
            scfg.d_inpaint_mask = d_inpaint_mask;
            dit.set_lora_scale(req.lora_scale);
            if (opt.serve) {
                dit.set_step_progress_callback([](int step, int total, void*) {
                    emit_protocol("{\"event\":\"progress\",\"step\":" + std::to_string(step) +
                                  ",\"total\":" + std::to_string(total) + "}");
                }, nullptr);
            } else {
                dit.set_step_progress_callback(nullptr, nullptr);
            }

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
                free_inpaint_bufs();
                cudaFree(d_latent);
                if (free_uncond_after && d_uncond_ctx) cudaFree(d_uncond_ctx);
                cudaFree(d_ctx);
                return fail("DiT sampling failed: " + err);
            }
            cudaStreamSynchronize(stream);
            dit_ms = elapsed_ms(t_dit0, Clock::now());
            free_inpaint_bufs();

            if (free_uncond_after && d_uncond_ctx) {
                cudaFree(d_uncond_ctx);
                d_uncond_ctx = nullptr;
            }
            cudaFree(d_ctx);
            d_ctx = nullptr;

            cudaMemcpy(h_latent.data(), d_latent, latent_numel * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_latent);
            d_latent = nullptr;
        }
        (void)enc_ms;

        // Quick latent health check
        double sum = 0.0, sum2 = 0.0;
        int non_finite = 0;
        for (float v : h_latent) {
            if (!std::isfinite(v)) ++non_finite;
            else { sum += v; sum2 += static_cast<double>(v) * v; }
        }
        double mean = sum / static_cast<double>(latent_numel);
        double stdv = std::sqrt(std::max(0.0, sum2 / static_cast<double>(latent_numel) - mean * mean));

        // Stage 3: Qwen-Image Tiled/Untiled VAE Decode + PNG
        // In Staged mode, try keeping DiT resident across requests (saves 5-10 s reload when PromptCache hits).
        // Only unload DiT if VRAM headroom is too tight for tiled VAE or if VAE load/decode fails.
        bool vae_ok = false;
        fk::QwenVaeDecodeConfig vae_cfg{};
        vae_cfg.enable_tiling = use_tiled_vae;
        vae_cfg.tile_size = opt.vae_tile_size;
        vae_cfg.tile_overlap = opt.vae_tile_overlap;
        vae_cfg.apply_denorm = true;
        fk::QwenVaeDecodeStats vae_stats{};
        auto t_vae0 = Clock::now();

        auto try_run_vae = [&](std::string* vae_err) -> bool {
            if (use_staged && !vae.is_loaded()) {
                if (!vae.load(opt.vae_path, vae_err)) return false;
            }
            return vae.decode_to_png(h_latent.data(), H_lat, W_lat, req.out_png, vae_cfg, &vae_stats, vae_err);
        };

        bool unloaded_dit_for_vae = false;
        if (use_staged && dit.is_loaded()) {
            size_t free_b = 0, total_b = 0;
            const size_t min_vae_headroom = 384ULL * 1024ULL * 1024ULL; // 384 MiB floor; OOM fallback handles tight cases
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const double free_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
                if (free_b < min_vae_headroom) {
                    std::printf("  [Staged] Free VRAM before VAE is %.0f MiB (<384 MiB); unloading DiT\n", free_mib);
                    dit.unload();
                    budget.refresh();
                    unloaded_dit_for_vae = true;
                } else {
                    std::printf("  [Staged] Trying VAE with DiT resident (%.0f MiB free VRAM)...\n", free_mib);
                }
            }
        }

        if (try_run_vae(&err)) {
            vae_ok = true;
            if (use_staged && dit.is_loaded()) {
                std::printf("  [Staged] Kept DiT resident across VAE (next cache-hit request skips DiT reload)\n");
            }
        } else if (use_staged && !unloaded_dit_for_vae && dit.is_loaded()) {
            std::printf("  [Staged] VAE tight with DiT resident (%s); unloading DiT and retrying VAE...\n", err.c_str());
            cudaGetLastError();
            vae.unload();
            dit.unload();
            budget.refresh();
            err.clear();
            t_vae0 = Clock::now();
            vae_ok = try_run_vae(&err);
        }
        if (!vae_ok) {
            return fail("VAE decode/PNG failed: " + err);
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
                    req.steps, dit_ms, dit_timings.step0_ms, dit_timings.graph_step_ms);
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

        res.ok = true;
        res.tokens_in = L_in;
        res.tokens_out = L_out;
        res.effective_mu = dit_timings.effective_mu;
        res.guidance = dit_timings.guidance_scale;
        res.te_ms = te_ms;
        res.textfusion_ms = tf_ms;
        res.dit_ms = dit_ms;
        res.vae_ms = vae_png_ms;
        res.total_ms = total_ms;
        res.vram_free_gib = vram_free_gib();
        return true;
    };

    auto request_from_cli = [&](const std::string& prompt, const std::string& out_png, uint64_t seed) {
        GenRequest req;
        req.prompt = prompt;
        req.neg_prompt = opt.neg_prompt;
        req.out_png = out_png;
        req.seed = seed;
        req.width = opt.width;
        req.height = opt.height;
        req.steps = opt.steps;
        req.cfg_scale = opt.cfg_scale;
        req.mu = opt.mu;
        req.fp4_mode = opt.fp4_mode;
        req.use_cuda_graph = opt.use_cuda_graph;
        req.use_fp8_attn = opt.use_fp8_attn;
        req.tiled_vae = opt.tiled_vae;
        req.lora_scale = 1.0f;
        req.init_image_path = opt.init_image_path;
        req.denoise = opt.denoise;
        req.mask_path = opt.mask_path;
        req.mask_blur = opt.mask_blur;
        return req;
    };

    int exit_code = 0;
    for (size_t i = 0; i < opt.prompts.size(); ++i) {
        std::string out = indexed_output_path(opt.output_path, i, opt.prompts.size());
        GenResult res;
        if (!run_one(request_from_cli(opt.prompts[i], out, opt.seed + i), res)) {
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
            GenResult res;
            run_one(request_from_cli(line, out, opt.seed + idx), res);
            ++idx;
        }
    }

    if (opt.serve && exit_code == 0) {
        {
            std::string ready = "{\"event\":\"ready\",\"version\":\"" + std::string(kEngineVersion) +
                                "\",\"gpu\":\"" + fk::json_escape(prop.name) + "\"" +
                                ",\"sm\":\"" + std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\"" +
                                ",\"format\":\"" + fk::json_escape(fk::quant_format_name(detected_fmt)) + "\"" +
                                ",\"staged\":" + (use_staged ? "true" : "false");
            if (!use_staged) {
                ready += ",\"resident_blocks\":" + std::to_string(dit.num_resident_blocks());
                ready += ",\"streamed_blocks\":" + std::to_string(dit.num_streamed_blocks());
            }
            ready += ",\"vram_free_gib\":" + format_double(vram_free_gib(), 2) + "}";
            emit_protocol(ready);
        }

        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            fk::JsonObject req_json;
            std::string perr;
            if (!req_json.parse(line, &perr)) {
                emit_protocol("{\"id\":null,\"ok\":false,\"error\":\"invalid JSON request: " +
                              fk::json_escape(perr) + "\"}");
                continue;
            }
            const std::string id_raw = req_json.raw("id");

            std::string cmd = "generate";
            req_json.get_string("cmd", cmd);
            if (cmd == "quit") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"bye\":true}");
                break;
            }
            if (cmd == "ping") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":true,\"pong\":true}");
                continue;
            }
            if (cmd != "generate") {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"unknown cmd '" +
                              fk::json_escape(cmd) + "'\"}");
                continue;
            }

            GenRequest req = request_from_cli(std::string(), std::string(), opt.seed);
            std::string verr;
            if (!req_json.get_string("prompt", req.prompt) || req.prompt.empty()) {
                verr = "\"prompt\" must be a non-empty string";
            } else if (!req_json.get_string("out", req.out_png) || req.out_png.empty()) {
                verr = "\"out\" must be a non-empty output PNG path";
            }
            if (verr.empty()) req_json.get_string("neg_prompt", req.neg_prompt);
            if (verr.empty()) {
                unsigned long long seed = 0;
                if (req_json.get_uint("seed", seed)) req.seed = static_cast<uint64_t>(seed);
                long long iv = 0;
                if (req_json.get_int("width", iv)) req.width = static_cast<int>(iv);
                if (req_json.get_int("height", iv)) req.height = static_cast<int>(iv);
                if (req_json.get_int("steps", iv)) req.steps = static_cast<int>(iv);
                if (req_json.get_int("tiled_vae", iv)) req.tiled_vae = static_cast<int>(iv);
                bool bv = false;
                if (req_json.get_bool("tiled_vae", bv)) req.tiled_vae = bv ? 1 : 0;
                double dv = 0.0;
                if (req_json.get_double("lora_scale", dv)) req.lora_scale = static_cast<float>(dv);
                if (req_json.get_double("denoise", dv)) req.denoise = std::clamp(static_cast<float>(dv), 0.0f, 1.0f);
                req_json.get_string("init_image", req.init_image_path);
                req_json.get_string("mask", req.mask_path);
                if (req_json.get_int("mask_blur", iv)) req.mask_blur = std::max(0, static_cast<int>(iv));
                if (req_json.get_double("cfg", dv)) req.cfg_scale = static_cast<float>(dv);
                if (req_json.get_double("mu", dv)) req.mu = static_cast<float>(dv);
                if (req_json.get_bool("fp8_attn", bv)) req.use_fp8_attn = bv;
                if (req_json.get_bool("cuda_graph", bv)) req.use_cuda_graph = bv;
                std::string mode;
                if (req_json.get_string("fp4_mode", mode)) {
                    if (mode == "all") req.fp4_mode = fk::Fp4Mode::AllFp4;
                    else if (mode == "mixed") req.fp4_mode = fk::Fp4Mode::MixedRespectMetadata;
                    else verr = "invalid \"fp4_mode\" (expected \"all\" or \"mixed\")";
                }
            }
            if (verr.empty() && (req.width < 64 || req.height < 64 || req.steps < 1)) {
                verr = "invalid dimensions or steps (min 64x64, steps >= 1)";
            }
            if (verr.empty() && req.cfg_scale < 0.0f) {
                verr = "\"cfg\" must be >= 0";
            }
            if (!verr.empty()) {
                emit_protocol("{\"id\":" + id_raw + ",\"ok\":false,\"error\":\"" + fk::json_escape(verr) + "\"}");
                continue;
            }
            req.width = round_up(req.width, 16);
            req.height = round_up(req.height, 16);

            GenResult res;
            const bool ok = run_one(req, res);
            std::string reply = "{\"id\":" + id_raw + ",\"ok\":" + (ok ? "true" : "false");
            if (ok) {
                reply += ",\"out\":\"" + fk::json_escape(req.out_png) + "\"";
                reply += ",\"width\":" + std::to_string(res.width);
                reply += ",\"height\":" + std::to_string(res.height);
                reply += ",\"steps\":" + std::to_string(res.steps);
                reply += ",\"seed\":" + std::to_string(res.seed);
                reply += ",\"tokens_in\":" + std::to_string(res.tokens_in);
                reply += ",\"tokens_out\":" + std::to_string(res.tokens_out);
                reply += ",\"mu\":" + format_double(res.effective_mu, 4);
                reply += ",\"cfg\":" + format_double(res.guidance, 3);
                reply += ",\"timings_ms\":{\"te\":" + format_double(res.te_ms, 1) +
                         ",\"textfusion\":" + format_double(res.textfusion_ms, 1) +
                         ",\"dit\":" + format_double(res.dit_ms, 1) +
                         ",\"vae\":" + format_double(res.vae_ms, 1) +
                         ",\"total\":" + format_double(res.total_ms, 1) + "}";
                reply += ",\"vram_free_gib\":" + format_double(res.vram_free_gib, 2);
            } else {
                reply += ",\"error\":\"" + fk::json_escape(res.error) + "\"";
            }
            reply += "}";
            emit_protocol(reply);
        }
    }

    if (d_persistent_uncond_ctx) {
        cudaFree(d_persistent_uncond_ctx);
    }
    cudaStreamDestroy(stream);
    return exit_code;
}
