#include "fk/krea2_dit.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fk {

const char* quant_format_name(QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::BF16:     return "BF16";
        case QuantFormat::FP8_E4M3: return "FP8_E4M3";
        case QuantFormat::NVFP4:    return "NVFP4";
        default:                    return "UNKNOWN";
    }
}

const char* fp4_mode_name(Fp4Mode mode) noexcept {
    switch (mode) {
        case Fp4Mode::AllFp4:               return "AllFp4";
        case Fp4Mode::MixedRespectMetadata: return "MixedRespectMetadata";
        default:                            return "Unknown";
    }
}

namespace {

constexpr size_t kAlign256 = 256ULL;
size_t align_up(size_t v, size_t a = kAlign256) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

size_t linear_weight_bytes(int out_f, int in_f, QuantFormat fmt) noexcept {
    const size_t elems = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);
    switch (fmt) {
        case QuantFormat::BF16:     return elems * 2ULL;
        case QuantFormat::FP8_E4M3: return elems * 1ULL;
        case QuantFormat::NVFP4:    return elems / 2ULL;
        default:                    return elems * 2ULL;
    }
}

size_t linear_scale_bytes(int out_f, int in_f, QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::BF16:     return 0ULL;
        case QuantFormat::FP8_E4M3: return 4ULL;
        case QuantFormat::NVFP4:    return nvfp4_swizzled_scale_size(out_f, in_f);
        default:                    return 0ULL;
    }
}

LinearWeightDesc make_linear_desc(
    const std::string& base_name,
    int out_f,
    int in_f,
    QuantFormat fmt,
    bool has_bias = false,
    bool full_precision_matmul = false) {
    LinearWeightDesc d;
    d.weight_name = base_name + ".weight";
    d.out_features = out_f;
    d.in_features = in_f;
    d.format = fmt;
    d.full_precision_matmul = full_precision_matmul;
    d.weight_bytes = linear_weight_bytes(out_f, in_f, fmt);
    d.scale_bytes = linear_scale_bytes(out_f, in_f, fmt);
    if (fmt == QuantFormat::NVFP4) {
        d.scale_name = base_name + ".weight_scale";
        d.global_scale_name = base_name + ".weight_scale_2";
        d.global_scale_bytes = 4ULL;
    } else if (fmt == QuantFormat::FP8_E4M3) {
        d.scale_name = base_name + ".weight_scale";
    }
    if (has_bias) {
        d.bias_name = base_name + ".bias";
        d.bias_bytes = static_cast<size_t>(out_f) * 2ULL;
    }
    return d;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string strip_weight_suffix(const std::string& weight_name) {
    constexpr std::string_view kSuffix = ".weight";
    if (ends_with(weight_name, kSuffix)) {
        return weight_name.substr(0, weight_name.size() - kSuffix.size());
    }
    return weight_name;
}

float read_scalar_scale(const SafetensorsFile& sf, const TensorInfo* ti) noexcept {
    if (!ti) return 1.0f;
    const uint8_t* p = sf.data_ptr(*ti);
    if (!p) return 1.0f;
    if (ti->dtype == DType::F32 && ti->nbytes() >= 4) {
        float v = 1.0f;
        std::memcpy(&v, p, sizeof(float));
        return v;
    }
    if (ti->dtype == DType::BF16 && ti->nbytes() >= 2) {
        __nv_bfloat16 b{};
        std::memcpy(&b, p, sizeof(__nv_bfloat16));
        return __bfloat162float(b);
    }
    if (ti->dtype == DType::F16 && ti->nbytes() >= 2) {
        __half h{};
        std::memcpy(&h, p, sizeof(__half));
        return __half2float(h);
    }
    return 1.0f;
}

inline __nv_bfloat16 float_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if (u & 0x007FFFFFu) u |= 0x00400000u; // preserve NaN as quiet NaN
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
    }
    const uint16_t b16 = static_cast<uint16_t>(u >> 16);
    __nv_bfloat16 out{};
    std::memcpy(&out, &b16, sizeof(uint16_t));
    return out;
}

inline bool is_float_bf16_convertible(DType dt) noexcept {
    return dt == DType::BF16 || dt == DType::F32 || dt == DType::F16;
}

inline size_t bf16_tensor_bytes(const TensorInfo& ti) noexcept {
    return static_cast<size_t>(ti.numel()) * sizeof(__nv_bfloat16);
}

void convert_slice_to_bf16_host(
    const uint8_t* src_base,
    DType src_dtype,
    size_t elem_offset,
    size_t elem_count,
    __nv_bfloat16* dst) noexcept {
    if (src_dtype == DType::BF16) {
        std::memcpy(dst, src_base + elem_offset * sizeof(__nv_bfloat16), elem_count * sizeof(__nv_bfloat16));
    } else if (src_dtype == DType::F32) {
        const uint8_t* p = src_base + elem_offset * sizeof(float);
        for (size_t i = 0; i < elem_count; ++i) {
            float v = 0.0f;
            std::memcpy(&v, p + i * sizeof(float), sizeof(float));
            dst[i] = float_to_bf16_rne(v);
        }
    } else if (src_dtype == DType::F16) {
        const uint8_t* p = src_base + elem_offset * sizeof(__half);
        for (size_t i = 0; i < elem_count; ++i) {
            __half h{};
            std::memcpy(&h, p + i * sizeof(__half), sizeof(__half));
            dst[i] = float_to_bf16_rne(__half2float(h));
        }
    }
}

void copy_tensor_as_bf16_host(const SafetensorsFile& sf, const TensorInfo& ti, __nv_bfloat16* dst) noexcept {
    convert_slice_to_bf16_host(sf.data_ptr(ti), ti.dtype, 0, static_cast<size_t>(ti.numel()), dst);
}

void build_rope_pos_ids_host(int L_txt, int H_p, int W_p, int L_pad, std::vector<int32_t>& h_pos) {
    h_pos.assign(static_cast<size_t>(L_pad) * 3ULL, 0);
    for (int py = 0; py < H_p; ++py) {
        for (int px = 0; px < W_p; ++px) {
            const size_t tok = static_cast<size_t>(L_txt + py * W_p + px);
            h_pos[tok * 3ULL + 0ULL] = 0;
            h_pos[tok * 3ULL + 1ULL] = py;
            h_pos[tok * 3ULL + 2ULL] = px;
        }
    }
}

// Persistent 4-thread (caller + 3 helpers) striped memcpy pool for saturating DDR5/PCIe host fill
// bandwidth in PinnedRingStreamer without per-block thread spawn overhead.
class ParallelMemcpyPool {
public:
    static constexpr int kTotalThreads = 4;
    static constexpr int kHelpers = kTotalThreads - 1;
    static constexpr size_t kMinParallelBytes = 16ULL * 1024ULL * 1024ULL;

    ParallelMemcpyPool() {
        for (int i = 0; i < kHelpers; ++i) {
            helpers_[i] = std::thread(&ParallelMemcpyPool::worker, this, i + 1);
        }
    }

    ~ParallelMemcpyPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : helpers_) {
            if (t.joinable()) t.join();
        }
    }

    void copy(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
        if (nbytes < kMinParallelBytes) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        dst_ = dst;
        src_ = src;
        nbytes_ = nbytes;
        remaining_.store(kHelpers, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_work_.notify_all();

        // Thread 0 (caller) copies chunk 0 immediately
        copy_chunk(0);

        // Wait for the 3 helper threads to finish
        std::unique_lock<std::mutex> lk(done_mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
    }

private:
    void copy_chunk(int tid) const noexcept {
        constexpr size_t kAlign = 4096ULL;
        const size_t total = nbytes_;
        const size_t chunk = ((total + kTotalThreads - 1) / kTotalThreads + kAlign - 1) & ~(kAlign - 1);
        const size_t beg = static_cast<size_t>(tid) * chunk;
        if (beg >= total) return;
        const size_t len = std::min(chunk, total - beg);
        std::memcpy(dst_ + beg, src_ + beg, len);
    }

    void worker(int tid) noexcept {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            copy_chunk(tid);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(done_mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<int> remaining_{0};
    uint64_t gen_ = 0;
    bool stop_ = false;
    uint8_t* dst_ = nullptr;
    const uint8_t* src_ = nullptr;
    size_t nbytes_ = 0;
    std::array<std::thread, kHelpers> helpers_;
};

void parallel_memcpy_host(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    static ParallelMemcpyPool pool;
    pool.copy(dst, src, nbytes);
}

} // namespace

size_t Krea2BlockDesc::estimated_bytes() const noexcept {
    return attn_wq.total_bytes() +
           attn_wk.total_bytes() +
           attn_wv.total_bytes() +
           attn_gate.total_bytes() +
           attn_wo.total_bytes() +
           mlp_gate.total_bytes() +
           mlp_up.total_bytes() +
           mlp_down.total_bytes() +
           norm_and_mod_bytes;
}

size_t Krea2ResidentDesc::total_bytes() const noexcept {
    return first.total_bytes() +
           last_linear.total_bytes() +
           tmlp_0.total_bytes() +
           tmlp_2.total_bytes() +
           tproj_1.total_bytes() +
           txtmlp_1.total_bytes() +
           txtmlp_3.total_bytes() +
           extra_bf16_bytes;
}

// ---------- FlowMatchEulerScheduler (Exact Krea-2 sampling.py) ----------

float compute_dynamic_mu(
    int L_img,
    int minres,
    int maxres,
    float y1,
    float y2) noexcept {
    const float min_tok = static_cast<float>(minres / 16);
    const float max_tok = static_cast<float>(maxres / 16);
    const float x1 = min_tok * min_tok;
    const float x2 = max_tok * max_tok;
    if (x2 <= x1) return y2;
    const float m = (y2 - y1) / (x2 - x1);
    const float b = y1 - m * x1;
    return m * static_cast<float>(L_img) + b;
}

float FlowMatchEulerScheduler::compute_dynamic_mu(
    int L_img,
    int minres,
    int maxres,
    float y1,
    float y2) noexcept {
    return fk::compute_dynamic_mu(L_img, minres, maxres, y1, y2);
}

std::vector<float> FlowMatchEulerScheduler::build_sigmas(int num_steps) const {
    std::vector<float> sigmas;
    if (num_steps <= 0) return sigmas;
    sigmas.reserve(static_cast<size_t>(num_steps) + 1);
    const double exp_mu = std::exp(static_cast<double>(mu_));
    for (int k = 0; k <= num_steps; ++k) {
        if (k == 0) {
            sigmas.push_back(1.0f);
        } else if (k == num_steps) {
            sigmas.push_back(0.0f);
        } else {
            const double ts_raw = 1.0 - static_cast<double>(k) / static_cast<double>(num_steps);
            const double t_shifted = exp_mu / (exp_mu + (1.0 / ts_raw - 1.0));
            sigmas.push_back(static_cast<float>(t_shifted));
        }
    }
    return sigmas;
}

void FlowMatchEulerScheduler::step_cpu(
    float* sample,
    const float* model_output,
    size_t numel,
    float sigma_curr,
    float sigma_next) {
    const float dt = sigma_next - sigma_curr;
    for (size_t i = 0; i < numel; ++i) {
        sample[i] += dt * model_output[i];
    }
}

// ---------- Krea2DitEngine ----------

Krea2DitEngine::Krea2DitEngine(Krea2Config config) : config_(config) {
    build_default_block_graph(QuantFormat::NVFP4);
}

Krea2DitEngine::~Krea2DitEngine() {
    unload();
}

void Krea2DitEngine::unload() noexcept {
    pinned_ring_.destroy();
    streamer_.destroy();
    pinned_stream_blocks_.free();
    stream_sf_.close();
#ifdef _WIN32
    if (direct_file_handle_) {
        CloseHandle(static_cast<HANDLE>(direct_file_handle_));
        direct_file_handle_ = nullptr;
    }
    if (direct_io_buf_) {
        VirtualFree(direct_io_buf_, 0, MEM_RELEASE);
        direct_io_buf_ = nullptr;
    }
#endif
    num_pagecache_blocks_ = 0;
    use_pinned_ring_ = false;
    arena_.destroy();
    cublas_lt_.destroy();

    for (void* p : lora_allocs_) {
        cudaFree(p);
    }
    lora_allocs_.clear();
    lora_branches_.clear();
    block_lora_ptrs_.clear();
    lora_branch_bytes_ = 0;
    if (d_lora_scratch_) {
        cudaFree(d_lora_scratch_);
        d_lora_scratch_ = nullptr;
    }
    lora_scratch_rows_ = 0;
    lora_scratch_rank_ = 0;
    lora_runtime_scale_ = 1.0f;
    lora_mode_ = LoraMode::Merge;
    if (weight_pool_) {
        cudaFree(weight_pool_);
        weight_pool_ = nullptr;
    }
    if (budget_ && weight_pool_bytes_ > 0) {
        budget_->release(weight_pool_bytes_);
    }
    weight_pool_bytes_ = 0;
    budget_ = nullptr;
    num_resident_blocks_ = 0;
    last_lora_merge_ms_ = 0.0;
    block_blob_layout_ = {};
    block_scales_.clear();
    dev_blocks_.clear();
    dev_txt_layerwise_.clear();
    dev_txt_refiner_.clear();
    dev_resident_ = {};
}

QuantFormat Krea2DitEngine::detect_checkpoint_format(const SafetensorsFile& sf) noexcept {
    if (const TensorInfo* ti = sf.find("blocks.0.attn.wq.weight")) {
        if (ti->dtype == DType::U8)      return QuantFormat::NVFP4;
        if (ti->dtype == DType::F8_E4M3) return QuantFormat::FP8_E4M3;
        if (ti->dtype == DType::BF16)    return QuantFormat::BF16;
    }
    return QuantFormat::NVFP4;
}

Krea2BlockDesc Krea2DitEngine::make_block_desc(
    const std::string& prefix,
    int idx,
    int dim,
    int kv_dim,
    int ffn_dim,
    bool has_mod_lin,
    QuantFormat fmt) {
    Krea2BlockDesc blk;
    blk.prefix = prefix;
    blk.layer_idx = idx;
    blk.has_mod_lin = has_mod_lin;

    blk.attn_wq   = make_linear_desc(prefix + ".attn.wq",   dim,     dim, fmt, false, false);
    blk.attn_wk   = make_linear_desc(prefix + ".attn.wk",   kv_dim,  dim, fmt, false, false);
    blk.attn_wv   = make_linear_desc(prefix + ".attn.wv",   kv_dim,  dim, fmt, false, false);
    blk.attn_gate = make_linear_desc(prefix + ".attn.gate", dim,     dim, fmt, false, true);
    blk.attn_wo   = make_linear_desc(prefix + ".attn.wo",   dim,     dim, fmt, false, true);

    blk.mlp_gate  = make_linear_desc(prefix + ".mlp.gate",  ffn_dim, dim,     fmt, false, false);
    blk.mlp_up    = make_linear_desc(prefix + ".mlp.up",    ffn_dim, dim,     fmt, false, false);
    blk.mlp_down  = make_linear_desc(prefix + ".mlp.down",  dim,     ffn_dim, fmt, false, true);

    blk.prenorm_scale  = prefix + ".prenorm.scale";
    blk.postnorm_scale = prefix + ".postnorm.scale";
    blk.qnorm_scale    = prefix + ".attn.qknorm.qnorm.scale";
    blk.knorm_scale    = prefix + ".attn.qknorm.knorm.scale";

    blk.norm_and_mod_bytes = static_cast<size_t>(dim) * 4ULL + 512ULL;
    if (has_mod_lin) {
        blk.mod_lin = prefix + ".mod.lin";
        blk.norm_and_mod_bytes += static_cast<size_t>(dim) * 6ULL * 2ULL;
    }
    return blk;
}

void Krea2DitEngine::build_default_block_graph(QuantFormat fmt) {
    const int H = config_.hidden_size;
    const int KV = config_.kv_dim();
    const int I = config_.ffn_hidden_size;
    const int TD = config_.text_hidden_dim;
    const int TI = config_.txtfusion_ffn_hidden;

    resident_.first       = make_linear_desc("first", H, config_.in_channels, QuantFormat::BF16, true, true);
    resident_.last_linear = make_linear_desc("last.linear", config_.out_channels, H, QuantFormat::BF16, true, true);
    resident_.last_norm_scale = "last.norm.scale";
    resident_.last_mod_lin    = "last.modulation.lin";

    resident_.tmlp_0  = make_linear_desc("tmlp.0", H, config_.time_freq_dim, QuantFormat::BF16, true, true);
    resident_.tmlp_2  = make_linear_desc("tmlp.2", H, H, QuantFormat::BF16, true, true);
    resident_.tproj_1 = make_linear_desc("tproj.1", config_.mod_chunks * H, H, QuantFormat::BF16, true, true);

    resident_.txtfusion_projector = "txtfusion.projector.weight";
    resident_.txtmlp_0_scale      = "txtmlp.0.scale";
    resident_.txtmlp_1 = make_linear_desc("txtmlp.1", H, TD, QuantFormat::BF16, true, true);
    resident_.txtmlp_3 = make_linear_desc("txtmlp.3", H, H, QuantFormat::BF16, true, true);
    resident_.extra_bf16_bytes =
        (static_cast<size_t>(H) * 2ULL) +
        (2ULL * static_cast<size_t>(H) * 2ULL) +
        (static_cast<size_t>(config_.num_text_layers) * 2ULL) +
        (static_cast<size_t>(TD) * 2ULL);

    blocks_.clear();
    blocks_.reserve(static_cast<size_t>(config_.num_layers));
    for (int i = 0; i < config_.num_layers; ++i) {
        blocks_.push_back(make_block_desc("blocks." + std::to_string(i), i, H, KV, I, true, fmt));
    }

    txtfusion_layerwise_.clear();
    for (int i = 0; i < config_.txtfusion_layerwise_blocks; ++i) {
        txtfusion_layerwise_.push_back(
            make_block_desc("txtfusion.layerwise_blocks." + std::to_string(i), i, TD, TD, TI, false, fmt));
    }
    txtfusion_refiner_.clear();
    for (int i = 0; i < config_.txtfusion_refiner_blocks; ++i) {
        txtfusion_refiner_.push_back(
            make_block_desc("txtfusion.refiner_blocks." + std::to_string(i), i, TD, TD, TI, false, fmt));
    }
}

size_t Krea2DitEngine::estimate_single_block_bytes(QuantFormat fmt) const noexcept {
    const auto blk = make_block_desc("blocks.0", 0, config_.hidden_size, config_.kv_dim(), config_.ffn_hidden_size, true, fmt);
    return blk.estimated_bytes();
}

size_t Krea2DitEngine::estimate_total_model_bytes(QuantFormat fmt) const noexcept {
    const size_t main_blocks = estimate_single_block_bytes(fmt) * static_cast<size_t>(config_.num_layers);
    const auto txt_blk = make_block_desc("txt", 0, config_.text_hidden_dim, config_.text_hidden_dim,
                                         config_.txtfusion_ffn_hidden, false, fmt);
    const size_t txt_blocks = txt_blk.estimated_bytes() *
                              static_cast<size_t>(config_.txtfusion_layerwise_blocks + config_.txtfusion_refiner_blocks);
    return main_blocks + txt_blocks + resident_.total_bytes();
}

size_t Krea2DitEngine::estimate_activation_arena_bytes(int latent_h, int latent_w, int txt_tokens) const noexcept {
    const int patch_h = latent_h / config_.patch_size;
    const int patch_w = latent_w / config_.patch_size;
    const size_t L_total = static_cast<size_t>(patch_h) * static_cast<size_t>(patch_w) + static_cast<size_t>(txt_tokens);
    const size_t L_pad = ((L_total + 127ULL) / 128ULL) * 128ULL;
    const size_t H = static_cast<size_t>(config_.hidden_size);
    const size_t I = static_cast<size_t>(config_.ffn_hidden_size);
    const size_t max_in = std::max(H, I);

    const size_t hidden_buf = L_pad * H * 2ULL;
    const size_t kv_buf     = L_pad * static_cast<size_t>(config_.kv_dim()) * 2ULL;
    const size_t ffn_buf    = L_pad * I * 2ULL;
    const size_t fp4_act    = L_pad * ((max_in + 1ULL) / 2ULL) +
                              nvfp4_swizzled_scale_size(static_cast<int>(L_pad), static_cast<int>(max_in));
    const size_t fp8_act    = L_pad * max_in;
    const size_t quant_act  = std::max(fp4_act, fp8_act);
    const size_t dequant_w  = H * max_in * 2ULL;
    const size_t cfg_vel    = 2ULL * static_cast<size_t>(config_.vae_latent_channels) *
                              static_cast<size_t>(latent_h) * static_cast<size_t>(latent_w) * sizeof(float);

    const size_t total = 7ULL * hidden_buf + 2ULL * kv_buf + 2ULL * ffn_buf +
                         quant_act + dequant_w + cfg_vel + 32ULL * 1024ULL * 1024ULL;
    const size_t align = 64ULL * 1024ULL * 1024ULL;
    return ((total + align - 1ULL) / align) * align;
}

size_t Krea2DitEngine::bind_from_safetensors(const SafetensorsFile& sf, QuantFormat preferred_fmt) {
    const QuantFormat actual_fmt = sf.find("blocks.0.attn.wq.weight")
                                       ? detect_checkpoint_format(sf)
                                       : preferred_fmt;
    build_default_block_graph(actual_fmt);
    size_t matched = 0;

    auto bind_scalar_or_vec = [&](const std::string& name, size_t& accum_bytes) {
        if (name.empty()) return;
        if (const TensorInfo* ti = sf.find(name)) {
            accum_bytes += is_float_bf16_convertible(ti->dtype)
                               ? bf16_tensor_bytes(*ti)
                               : static_cast<size_t>(ti->nbytes());
            ++matched;
        }
    };

    auto bind_linear = [&](LinearWeightDesc& d) {
        const std::string base = strip_weight_suffix(d.weight_name);
        if (const TensorInfo* ti = sf.find(d.weight_name)) {
            d.weight_bytes = static_cast<size_t>(ti->nbytes());
            if (is_float_bf16_convertible(ti->dtype)) {
                d.format = QuantFormat::BF16;
                d.weight_bytes = bf16_tensor_bytes(*ti);
                d.scale_name.clear();
                d.scale_bytes = 0;
                d.global_scale_name.clear();
                d.global_scale_bytes = 0;
            } else if (ti->dtype == DType::F8_E4M3) {
                d.format = QuantFormat::FP8_E4M3;
                d.scale_name = base + ".weight_scale";
                d.scale_bytes = 0;
                d.global_scale_name.clear();
                d.global_scale_bytes = 0;
            } else if (ti->dtype == DType::U8) {
                d.format = QuantFormat::NVFP4;
                d.scale_name = base + ".weight_scale";
                d.global_scale_name = base + ".weight_scale_2";
            }
            ++matched;
        }
        if (!d.scale_name.empty()) {
            if (const TensorInfo* si = sf.find(d.scale_name)) {
                d.scale_bytes = static_cast<size_t>(si->nbytes());
                ++matched;
            } else if (d.format == QuantFormat::FP8_E4M3) {
                // Unscaled FP8 E4M3 checkpoint (no .weight_scale tensor -> implicit scale 1.0f)
                d.scale_name.clear();
                d.scale_bytes = 0;
            }
        }
        if (!d.global_scale_name.empty()) {
            if (const TensorInfo* gi = sf.find(d.global_scale_name)) {
                d.global_scale_bytes = static_cast<size_t>(gi->nbytes());
                ++matched;
            }
        }
        if (!d.bias_name.empty()) {
            if (const TensorInfo* bi = sf.find(d.bias_name)) {
                d.bias_bytes = static_cast<size_t>(bi->nbytes());
                ++matched;
            }
        }
        // Optional ComfyUI *.comfy_quant JSON payload tensor (ignored in count, parsed for full_precision_matrix_mult)
        if (const TensorInfo* cq = sf.find(base + ".comfy_quant")) {
            if (cq->dtype == DType::U8 && cq->nbytes() > 0) {
                const char* raw = reinterpret_cast<const char*>(sf.data_ptr(*cq));
                if (raw) {
                    std::string_view sv(raw, static_cast<size_t>(cq->nbytes()));
                    if (sv.find("\"full_precision_matrix_mult\": true") != std::string_view::npos ||
                        sv.find("\"full_precision_matrix_mult\":true") != std::string_view::npos) {
                        d.full_precision_matmul = true;
                    } else if (sv.find("\"full_precision_matrix_mult\": false") != std::string_view::npos ||
                               sv.find("\"full_precision_matrix_mult\":false") != std::string_view::npos) {
                        d.full_precision_matmul = false;
                    }
                }
            }
        }
    };

    auto bind_block = [&](Krea2BlockDesc& blk) {
        bind_linear(blk.attn_wq);
        bind_linear(blk.attn_wk);
        bind_linear(blk.attn_wv);
        bind_linear(blk.attn_gate);
        bind_linear(blk.attn_wo);
        bind_linear(blk.mlp_gate);
        bind_linear(blk.mlp_up);
        bind_linear(blk.mlp_down);
        blk.norm_and_mod_bytes = 0;
        bind_scalar_or_vec(blk.prenorm_scale, blk.norm_and_mod_bytes);
        bind_scalar_or_vec(blk.postnorm_scale, blk.norm_and_mod_bytes);
        bind_scalar_or_vec(blk.qnorm_scale, blk.norm_and_mod_bytes);
        bind_scalar_or_vec(blk.knorm_scale, blk.norm_and_mod_bytes);
        if (blk.has_mod_lin) {
            bind_scalar_or_vec(blk.mod_lin, blk.norm_and_mod_bytes);
        }
    };

    bind_linear(resident_.first);
    bind_linear(resident_.last_linear);
    bind_linear(resident_.tmlp_0);
    bind_linear(resident_.tmlp_2);
    bind_linear(resident_.tproj_1);
    bind_linear(resident_.txtmlp_1);
    bind_linear(resident_.txtmlp_3);
    resident_.extra_bf16_bytes = 0;
    bind_scalar_or_vec(resident_.last_norm_scale, resident_.extra_bf16_bytes);
    bind_scalar_or_vec(resident_.last_mod_lin, resident_.extra_bf16_bytes);
    bind_scalar_or_vec(resident_.txtfusion_projector, resident_.extra_bf16_bytes);
    bind_scalar_or_vec(resident_.txtmlp_0_scale, resident_.extra_bf16_bytes);

    for (auto& blk : blocks_) bind_block(blk);
    for (auto& blk : txtfusion_layerwise_) bind_block(blk);
    for (auto& blk : txtfusion_refiner_) bind_block(blk);

    return matched;
}

Krea2DitEngine::DeviceBlock Krea2DitEngine::materialize_block_view(
    uint8_t* blob_base,
    const BlockBlobLayout& layout,
    const BlockScalarScales& scales,
    const BlockLoraPtrs* lora) noexcept {
    auto mat_lin = [&](const LinearBlobOffsets& lo, float w_scale,
                       const std::vector<LoraBranch>* branches) -> DeviceLinear {
        DeviceLinear dl;
        dl.format = lo.format;
        dl.weight = blob_base + lo.weight_off;
        dl.scale_swizzled = (lo.scale_bytes > 0) ? (blob_base + lo.scale_off) : nullptr;
        dl.weight_scale = w_scale;
        dl.out_features = lo.out_features;
        dl.in_features = lo.in_features;
        dl.full_precision_matmul = lo.full_precision_matmul;
        dl.lora = branches;
        return dl;
    };

    DeviceBlock db;
    db.attn_wq   = mat_lin(layout.attn_wq,   scales.attn_wq,   lora ? lora->attn_wq   : nullptr);
    db.attn_wk   = mat_lin(layout.attn_wk,   scales.attn_wk,   lora ? lora->attn_wk   : nullptr);
    db.attn_wv   = mat_lin(layout.attn_wv,   scales.attn_wv,   lora ? lora->attn_wv   : nullptr);
    db.attn_gate = mat_lin(layout.attn_gate, scales.attn_gate, lora ? lora->attn_gate : nullptr);
    db.attn_wo   = mat_lin(layout.attn_wo,   scales.attn_wo,   lora ? lora->attn_wo   : nullptr);
    db.mlp_gate  = mat_lin(layout.mlp_gate,  scales.mlp_gate,  lora ? lora->mlp_gate  : nullptr);
    db.mlp_up    = mat_lin(layout.mlp_up,    scales.mlp_up,    lora ? lora->mlp_up    : nullptr);
    db.mlp_down  = mat_lin(layout.mlp_down,  scales.mlp_down,  lora ? lora->mlp_down  : nullptr);

    db.prenorm_scale  = reinterpret_cast<__nv_bfloat16*>(blob_base + layout.prenorm_scale_off);
    db.postnorm_scale = reinterpret_cast<__nv_bfloat16*>(blob_base + layout.postnorm_scale_off);
    db.qnorm_scale    = reinterpret_cast<__nv_bfloat16*>(blob_base + layout.qnorm_scale_off);
    db.knorm_scale    = reinterpret_cast<__nv_bfloat16*>(blob_base + layout.knorm_scale_off);
    db.mod_lin        = reinterpret_cast<__nv_bfloat16*>(blob_base + layout.mod_lin_off);
    return db;
}

// ---------------------------------------------------------------------------
// Unified Multi-Format + Hybrid Async Double-Buffered Streaming Weight Loader
// ---------------------------------------------------------------------------
bool Krea2DitEngine::load_weights(
    const std::string& safetensors_path,
    WddmVramBudget* budget,
    int max_resident_blocks,
    double* load_ms_out,
    std::string* err_out,
    const std::vector<LoraSpec>& loras,
    LoraMode lora_mode,
    int reserve_latent_h,
    int reserve_latent_w,
    int reserve_txt_tokens) {
    unload();
    lora_mode_ = lora_mode;
    auto t0 = std::chrono::high_resolution_clock::now();

    LoraBundle lora_bundle;
    const bool has_loras = !loras.empty();
    if (has_loras) {
        if (!lora_bundle.load(loras, err_out)) {
            return false;
        }
    }

    if (!stream_sf_.open(safetensors_path, err_out)) {
        return false;
    }
    SafetensorsFile& sf = stream_sf_;

    const QuantFormat detected_fmt = detect_checkpoint_format(sf);
    const size_t bound = bind_from_safetensors(sf, detected_fmt);
    size_t ignored_meta_tensors = 0;
    for (const auto& t : sf.tensors()) {
        if (ends_with(t.name, ".comfy_quant")) {
            ++ignored_meta_tensors;
        }
    }
    if (bound + ignored_meta_tensors != sf.tensors().size()) {
        if (err_out) {
            *err_out = "Tensor bind count mismatch: bound " + std::to_string(bound) +
                       " (+ " + std::to_string(ignored_meta_tensors) + " comfy_quant) of " +
                       std::to_string(sf.tensors().size());
        }
        return false;
    }

    if (!cublas_lt_.init(CublasLtEngine::kDefaultWorkspaceBytes, err_out)) {
        return false;
    }

    loaded_format_ = detected_fmt;
    const int N_blocks = static_cast<int>(blocks_.size());

    // 1. Validate fixed resident + txtfusion tensors and compute fixed GPU pool bytes
    size_t fixed_pool_bytes = 0;
    bool need_sf_staging = false;

    auto count_bf16_tensor = [&](const std::string& name, size_t& accum) -> bool {
        const TensorInfo* ti = sf.find(name);
        if (!ti) {
            if (err_out) *err_out = "Missing BF16 tensor: " + name;
            return false;
        }
        if (!is_float_bf16_convertible(ti->dtype)) {
            if (err_out) *err_out = "Unsupported dtype for BF16 tensor: " + name;
            return false;
        }
        accum += align_up(bf16_tensor_bytes(*ti));
        return true;
    };
    auto count_bf16_linear = [&](const LinearWeightDesc& d, size_t& accum) -> bool {
        if (!count_bf16_tensor(d.weight_name, accum)) return false;
        if (!d.bias_name.empty() && !count_bf16_tensor(d.bias_name, accum)) return false;
        return true;
    };
    auto validate_linear = [&](const LinearWeightDesc& d, float* scalar_scale_out, bool on_gpu_CheckSwiz) -> bool {
        const TensorInfo* tw = sf.find(d.weight_name);
        if (!tw) {
            if (err_out) *err_out = "Missing linear weight: " + d.weight_name;
            return false;
        }
        const size_t expected_w = linear_weight_bytes(d.out_features, d.in_features, d.format);
        if (static_cast<size_t>(tw->nbytes()) != expected_w) {
            if (err_out) {
                *err_out = "Weight byte size mismatch for " + d.weight_name + ": got " +
                           std::to_string(tw->nbytes()) + ", expected " + std::to_string(expected_w);
            }
            return false;
        }
        float w_scale = 1.0f;
        if (d.format == QuantFormat::NVFP4) {
            const TensorInfo* ts = sf.find(d.scale_name);
            const TensorInfo* ts2 = sf.find(d.global_scale_name);
            if (!ts || !ts2) {
                if (err_out) *err_out = "Missing NVFP4 scale tensor(s) for: " + d.weight_name;
                return false;
            }
            const size_t s_swiz = nvfp4_swizzled_scale_size(d.out_features, d.in_features);
            if (on_gpu_CheckSwiz && static_cast<size_t>(ts->nbytes()) != s_swiz) {
                need_sf_staging = true;
            }
            w_scale = read_scalar_scale(sf, ts2);
        } else if (d.format == QuantFormat::FP8_E4M3) {
            if (!d.scale_name.empty()) {
                const TensorInfo* ts = sf.find(d.scale_name);
                if (!ts) {
                    if (err_out) *err_out = "Missing FP8 weight_scale tensor: " + d.scale_name;
                    return false;
                }
                w_scale = read_scalar_scale(sf, ts);
            }
        }
        if (scalar_scale_out) *scalar_scale_out = w_scale;
        return true;
    };
    auto count_txt_block = [&](const Krea2BlockDesc& b) -> bool {
        const LinearWeightDesc* lins[8] = {
            &b.attn_wq, &b.attn_wk, &b.attn_wv, &b.attn_gate,
            &b.attn_wo, &b.mlp_gate, &b.mlp_up, &b.mlp_down
        };
        for (const LinearWeightDesc* ld : lins) {
            if (!validate_linear(*ld, nullptr, true)) return false;
            fixed_pool_bytes += align_up(linear_weight_bytes(ld->out_features, ld->in_features, ld->format));
            fixed_pool_bytes += align_up(linear_scale_bytes(ld->out_features, ld->in_features, ld->format));
        }
        if (!count_bf16_tensor(b.prenorm_scale, fixed_pool_bytes) ||
            !count_bf16_tensor(b.postnorm_scale, fixed_pool_bytes) ||
            !count_bf16_tensor(b.qnorm_scale, fixed_pool_bytes) ||
            !count_bf16_tensor(b.knorm_scale, fixed_pool_bytes)) {
            return false;
        }
        if (b.has_mod_lin && !count_bf16_tensor(b.mod_lin, fixed_pool_bytes)) return false;
        return true;
    };

    if (!count_bf16_linear(resident_.first, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.last_linear, fixed_pool_bytes) ||
        !count_bf16_tensor(resident_.last_norm_scale, fixed_pool_bytes) ||
        !count_bf16_tensor(resident_.last_mod_lin, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.tmlp_0, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.tmlp_2, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.tproj_1, fixed_pool_bytes) ||
        !count_bf16_tensor(resident_.txtfusion_projector, fixed_pool_bytes) ||
        !count_bf16_tensor(resident_.txtmlp_0_scale, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.txtmlp_1, fixed_pool_bytes) ||
        !count_bf16_linear(resident_.txtmlp_3, fixed_pool_bytes)) {
        unload();
        return false;
    }
    for (const auto& b : txtfusion_layerwise_) {
        if (!count_txt_block(b)) { unload(); return false; }
    }
    for (const auto& b : txtfusion_refiner_) {
        if (!count_txt_block(b)) { unload(); return false; }
    }

    // 2. Compute uniform BlockBlobLayout for main DiT blocks (blocks.0 .. blocks.N-1)
    block_blob_layout_ = {};
    if (N_blocks > 0) {
        const Krea2BlockDesc& b0 = blocks_[0];
        size_t off = 0;
        auto make_lo = [&](const LinearWeightDesc& d) -> LinearBlobOffsets {
            LinearBlobOffsets lo;
            lo.format = d.format;
            lo.out_features = d.out_features;
            lo.in_features = d.in_features;
            lo.full_precision_matmul = d.full_precision_matmul;
            lo.weight_off = off;
            lo.weight_bytes = linear_weight_bytes(d.out_features, d.in_features, d.format);
            off += align_up(lo.weight_bytes);
            lo.scale_off = off;
            lo.scale_bytes = linear_scale_bytes(d.out_features, d.in_features, d.format);
            off += align_up(lo.scale_bytes);
            return lo;
        };
        block_blob_layout_.attn_wq   = make_lo(b0.attn_wq);
        block_blob_layout_.attn_wk   = make_lo(b0.attn_wk);
        block_blob_layout_.attn_wv   = make_lo(b0.attn_wv);
        block_blob_layout_.attn_gate = make_lo(b0.attn_gate);
        block_blob_layout_.attn_wo   = make_lo(b0.attn_wo);
        block_blob_layout_.mlp_gate  = make_lo(b0.mlp_gate);
        block_blob_layout_.mlp_up    = make_lo(b0.mlp_up);
        block_blob_layout_.mlp_down  = make_lo(b0.mlp_down);

        const auto add_norm_off = [&](const std::string& name, size_t& out_off) -> bool {
            const TensorInfo* ti = sf.find(name);
            if (!ti) {
                if (err_out) *err_out = "Missing block tensor: " + name;
                return false;
            }
            if (!is_float_bf16_convertible(ti->dtype)) {
                if (err_out) *err_out = "Unsupported dtype for block tensor: " + name;
                return false;
            }
            out_off = off;
            off += align_up(bf16_tensor_bytes(*ti));
            return true;
        };
        if (!add_norm_off(b0.prenorm_scale, block_blob_layout_.prenorm_scale_off) ||
            !add_norm_off(b0.postnorm_scale, block_blob_layout_.postnorm_scale_off) ||
            !add_norm_off(b0.qnorm_scale, block_blob_layout_.qnorm_scale_off) ||
            !add_norm_off(b0.knorm_scale, block_blob_layout_.knorm_scale_off) ||
            !add_norm_off(b0.mod_lin, block_blob_layout_.mod_lin_off)) {
            unload();
            return false;
        }
        block_blob_layout_.total_bytes = off;
    }

    // Validate all N_blocks and collect per-block scalar scales
    block_scales_.assign(static_cast<size_t>(N_blocks), BlockScalarScales{});
    for (int i = 0; i < N_blocks; ++i) {
        const Krea2BlockDesc& b = blocks_[i];
        BlockScalarScales& sc = block_scales_[i];
        if (!validate_linear(b.attn_wq,   &sc.attn_wq,   true) ||
            !validate_linear(b.attn_wk,   &sc.attn_wk,   true) ||
            !validate_linear(b.attn_wv,   &sc.attn_wv,   true) ||
            !validate_linear(b.attn_gate, &sc.attn_gate, true) ||
            !validate_linear(b.attn_wo,   &sc.attn_wo,   true) ||
            !validate_linear(b.mlp_gate,  &sc.mlp_gate,  true) ||
            !validate_linear(b.mlp_up,    &sc.mlp_up,    true) ||
            !validate_linear(b.mlp_down,  &sc.mlp_down,  true)) {
            unload();
            return false;
        }
        auto check_bf16_matches = [&](const std::string& name, const std::string& ref_name) -> bool {
            const TensorInfo* ti = sf.find(name);
            const TensorInfo* tr = sf.find(ref_name);
            if (!ti || !tr || !is_float_bf16_convertible(ti->dtype) || ti->numel() != tr->numel()) {
                if (err_out) *err_out = "Missing or mismatched block BF16 tensor: " + name;
                return false;
            }
            return true;
        };
        if (!check_bf16_matches(b.prenorm_scale,  blocks_[0].prenorm_scale) ||
            !check_bf16_matches(b.postnorm_scale, blocks_[0].postnorm_scale) ||
            !check_bf16_matches(b.qnorm_scale,    blocks_[0].qnorm_scale) ||
            !check_bf16_matches(b.knorm_scale,    blocks_[0].knorm_scale) ||
            !check_bf16_matches(b.mod_lin,        blocks_[0].mod_lin)) {
            unload();
            return false;
        }
    }

    // 3. Determine target num_resident_blocks_ from WDDM VRAM budget
    //    (actual allocation below gracefully steps down R if Windows WDDM commit charge is tight,
    //     so we never falsely starve VRAM via upfront ullAvailPageFile estimates AND never OOM).
    const size_t single_blk_bytes = block_blob_layout_.total_bytes;
    int R = N_blocks;
    if (max_resident_blocks >= 0) {
        R = std::min(max_resident_blocks, N_blocks);
    } else if (budget != nullptr) {
        const size_t avail = budget->remaining_budget_bytes();
        const int res_h = std::max(reserve_latent_h, 128);
        const int res_w = std::max(reserve_latent_w, 128);
        const int res_txt = std::max(reserve_txt_tokens, 256);
        const size_t runtime_reserve = estimate_activation_arena_bytes(res_h, res_w, res_txt) +
                                       CublasLtEngine::kDefaultWorkspaceBytes;
        const size_t all_res_need = fixed_pool_bytes + static_cast<size_t>(N_blocks) * single_blk_bytes + runtime_reserve;
        if (all_res_need <= avail) {
            R = N_blocks;
        } else {
            const size_t stream_base = fixed_pool_bytes +
                                       AsyncWeightStreamer::kNumSlots * single_blk_bytes +
                                       runtime_reserve;
            if (avail > stream_base && single_blk_bytes > 0 && N_blocks > 1) {
                const size_t fit = (avail - stream_base) / single_blk_bytes;
                R = static_cast<int>(std::min<size_t>(fit, static_cast<size_t>(N_blocks - 1)));
            } else {
                R = 0;
            }
        }
    }

    // 4. Allocate GPU weight_pool_, optional AsyncWeightStreamer (2 slots), and PinnedRingStreamer / PinnedHostBuffer
    //    with automatic R step-down if Windows WDDM commit charge or VRAM allocation fails.
    budget_ = budget;
    cudaError_t cerr = cudaSuccess;
    std::string alloc_err;
    bool alloc_ok = false;
    int S = 0;
    for (int try_R = R; try_R >= 0; --try_R) {
        alloc_err.clear();
        const int try_S = N_blocks - try_R;
        const size_t pool_size = fixed_pool_bytes + static_cast<size_t>(try_R) * single_blk_bytes;
        const bool try_ring = (try_S > PinnedRingStreamer::kNumSlots) &&
                              (!has_loras || lora_mode_ == LoraMode::Side);

        bool reserved = false;
        if (budget) {
            if (!budget->try_reserve(pool_size)) {
                alloc_err = "DiT resident weight pool exceeds WDDM VRAM budget";
                continue;
            }
            reserved = true;
        }

        void* raw_pool = nullptr;
        cerr = cudaMalloc(&raw_pool, pool_size);
        if (cerr != cudaSuccess) {
            cudaGetLastError();
            if (reserved) budget->release(pool_size);
            alloc_err = std::string("cudaMalloc(weight_pool) failed: ") + cudaGetErrorString(cerr);
            continue;
        }

        weight_pool_ = static_cast<uint8_t*>(raw_pool);
        weight_pool_bytes_ = pool_size;
        num_resident_blocks_ = try_R;
        use_pinned_ring_ = try_ring;
        S = try_S;

        bool stream_ok = true;
        if (try_S > 0) {
            if (!streamer_.init(single_blk_bytes, budget, &alloc_err)) {
                stream_ok = false;
            } else if (try_ring) {
                auto pack_cb = [this](int blk_idx, uint8_t* dst) {
                    this->pack_block_from_mmap(blk_idx, dst);
                };
                if (!pinned_ring_.init(single_blk_bytes, std::move(pack_cb), &alloc_err)) {
                    stream_ok = false;
                }
            } else {
                if (!pinned_stream_blocks_.allocate(static_cast<size_t>(try_S) * single_blk_bytes, &alloc_err)) {
                    stream_ok = false;
                }
            }
        }

        if (stream_ok) {
            alloc_ok = true;
            R = try_R;
            break;
        }

        // Release partial allocations and step down try_R to free WDDM commit charge + VRAM
        pinned_ring_.destroy();
        pinned_stream_blocks_.free();
        streamer_.destroy();
        cudaFree(weight_pool_);
        weight_pool_ = nullptr;
        weight_pool_bytes_ = 0;
        if (reserved) budget->release(pool_size);
        cudaGetLastError();
    }

    if (!alloc_ok) {
        if (err_out) *err_out = alloc_err.empty() ? "Failed to allocate DiT weight pool" : alloc_err;
        unload();
        return false;
    }

    if (S > 0 && use_pinned_ring_) {
        num_pagecache_blocks_ = S;
#ifdef _WIN32
        // Prevent OS page-cache LRU thrashing when streamed blocks exceed available physical RAM:
        // keep the front K blocks hot in mmap page cache and read overflow tail blocks with
        // FILE_FLAG_NO_BUFFERING so they never evict the hot front blocks.
        MEMORYSTATUSEX ms_phys{};
        ms_phys.dwLength = sizeof(ms_phys);
        if (GlobalMemoryStatusEx(&ms_phys) && single_blk_bytes > 0) {
            const size_t os_reserve =
                static_cast<size_t>(PinnedRingStreamer::kMaxSlots) * single_blk_bytes +
                2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB headroom for OS + working set
            const size_t cache_budget =
                (ms_phys.ullAvailPhys > os_reserve) ? (static_cast<size_t>(ms_phys.ullAvailPhys) - os_reserve) : 0ULL;
            const int fit_hot = static_cast<int>(cache_budget / single_blk_bytes);
            if (fit_hot < S) {
                HANDLE h = CreateFileA(
                    safetensors_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                    OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
                if (h != INVALID_HANDLE_VALUE) {
                    constexpr size_t kDirectBufBytes = 16ULL * 1024ULL * 1024ULL;
                    void* buf = VirtualAlloc(nullptr, kDirectBufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                    if (buf) {
                        direct_file_handle_ = static_cast<void*>(h);
                        direct_io_buf_ = static_cast<uint8_t*>(buf);
                        num_pagecache_blocks_ = std::max(0, fit_hot);
                        std::printf("  [PinnedRing] OS Page-Cache Guard: %d/%d streamed blocks hot in mmap, "
                                    "%d tail blocks unbuffered (FILE_FLAG_NO_BUFFERING)\n",
                                    num_pagecache_blocks_, S, S - num_pagecache_blocks_);
                    } else {
                        CloseHandle(h);
                    }
                }
            }
        }
#endif
    }

    uint8_t* d_sf_staging = nullptr;
    if (need_sf_staging) {
        constexpr size_t kSfStagingBytes = 16ULL * 1024ULL * 1024ULL;
        cerr = cudaMalloc(&d_sf_staging, kSfStagingBytes);
        if (cerr != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc(sf_staging) failed: ") + cudaGetErrorString(cerr);
            unload();
            return false;
        }
    }

    cudaStream_t load_stream = nullptr;
    cudaStreamCreateWithFlags(&load_stream, cudaStreamNonBlocking);

    // Optional temporary GPU merge buffers for Zero-Overhead Multi-LoRA Weight-Space Merge
    const bool active_lora_merge = has_loras && (lora_bundle.total_pairs_matched() > 0);
    __nv_bfloat16* d_merge_w = nullptr;
    void* d_lora_raw = nullptr;
    __nv_bfloat16* d_lora_a = nullptr;
    __nv_bfloat16* d_lora_b = nullptr;
    __nv_bfloat16* d_lora_at = nullptr;
    float* d_amax = nullptr;
    float* d_fp8_scale = nullptr;
    uint8_t* d_stream_w = nullptr;
    uint8_t* d_stream_sf = nullptr;

    auto cleanup_load_temps = [&]() noexcept {
        if (load_stream) { cudaStreamDestroy(load_stream); load_stream = nullptr; }
        if (d_sf_staging) { cudaFree(d_sf_staging); d_sf_staging = nullptr; }
        if (d_merge_w) { cudaFree(d_merge_w); d_merge_w = nullptr; }
        if (d_lora_raw) { cudaFree(d_lora_raw); d_lora_raw = nullptr; }
        if (d_lora_a) { cudaFree(d_lora_a); d_lora_a = nullptr; }
        if (d_lora_b) { cudaFree(d_lora_b); d_lora_b = nullptr; }
        if (d_lora_at) { cudaFree(d_lora_at); d_lora_at = nullptr; }
        if (d_amax) { cudaFree(d_amax); d_amax = nullptr; }
        if (d_fp8_scale) { cudaFree(d_fp8_scale); d_fp8_scale = nullptr; }
        if (d_stream_w) { cudaFree(d_stream_w); d_stream_w = nullptr; }
        if (d_stream_sf) { cudaFree(d_stream_sf); d_stream_sf = nullptr; }
    };

    if (active_lora_merge) {
        size_t max_block_elems = static_cast<size_t>(config_.ffn_hidden_size) * static_cast<size_t>(config_.hidden_size);
        max_block_elems = std::max(max_block_elems, static_cast<size_t>(config_.hidden_size) * static_cast<size_t>(config_.hidden_size));
        size_t max_raw_bytes = 4096ULL;
        size_t max_a_elems = 1024ULL;
        size_t max_b_elems = 1024ULL;
        for (const auto& kv : lora_bundle.layers()) {
            for (const LoraLayerDelta& d : kv.second) {
                max_raw_bytes = std::max(max_raw_bytes, static_cast<size_t>(std::max(d.lora_a->nbytes(), d.lora_b->nbytes())));
                max_a_elems = std::max(max_a_elems, static_cast<size_t>(d.rank) * static_cast<size_t>(d.in_features));
                max_b_elems = std::max(max_b_elems, static_cast<size_t>(d.out_features) * static_cast<size_t>(d.rank));
            }
        }

        size_t max_stream_w_bytes = 0;
        size_t max_stream_sf_bytes = 0;
        if (S > 0 && N_blocks > 0) {
            const LinearBlobOffsets* los[8] = {
                &block_blob_layout_.attn_wq, &block_blob_layout_.attn_wk, &block_blob_layout_.attn_wv,
                &block_blob_layout_.attn_gate, &block_blob_layout_.attn_wo, &block_blob_layout_.mlp_gate,
                &block_blob_layout_.mlp_up, &block_blob_layout_.mlp_down
            };
            for (const LinearBlobOffsets* lo : los) {
                if (lo->format != QuantFormat::BF16) {
                    max_stream_w_bytes = std::max(max_stream_w_bytes, lo->weight_bytes);
                }
                if (lo->format == QuantFormat::NVFP4) {
                    max_stream_sf_bytes = std::max(max_stream_sf_bytes, lo->scale_bytes);
                }
            }
        }

        auto alloc_temp = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
            if (bytes == 0) return true;
            cudaError_t e = cudaMalloc(ptr, bytes);
            if (e != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaMalloc(") + tag + ") failed: " + cudaGetErrorString(e);
                return false;
            }
            return true;
        };

        if (!alloc_temp(&d_merge_w, max_block_elems * sizeof(__nv_bfloat16), "d_merge_w") ||
            !alloc_temp(&d_lora_raw, align_up(max_raw_bytes), "d_lora_raw") ||
            !alloc_temp(&d_lora_a, max_a_elems * sizeof(__nv_bfloat16), "d_lora_a") ||
            !alloc_temp(&d_lora_b, max_b_elems * sizeof(__nv_bfloat16), "d_lora_b") ||
            !alloc_temp(&d_lora_at, max_a_elems * sizeof(__nv_bfloat16), "d_lora_at") ||
            !alloc_temp(&d_amax, sizeof(float), "d_amax") ||
            !alloc_temp(&d_fp8_scale, sizeof(float), "d_fp8_scale") ||
            !alloc_temp(&d_stream_w, max_stream_w_bytes, "d_stream_w") ||
            !alloc_temp(&d_stream_sf, max_stream_sf_bytes, "d_stream_sf")) {
            cleanup_load_temps();
            unload();
            return false;
        }
    }

    double lora_merge_ms = 0.0;
    size_t lora_layers_merged = 0;

    // Canonical key -> base weight format, so LoraMode::Side can tell which layers would lose
    // precision to a re-quantized merge (NVFP4 / FP8) and therefore need a runtime branch.
    std::unordered_map<std::string, QuantFormat> key_formats;
    std::unordered_map<std::string, bool> streamed_block_keys;
    {
        auto note = [&](const LinearWeightDesc& d, bool is_streamed_blk) {
            const std::string canon = strip_weight_suffix(d.weight_name);
            key_formats[canon] = d.format;
            if (is_streamed_blk) streamed_block_keys[canon] = true;
        };
        auto note_block = [&](const Krea2BlockDesc& b, bool is_streamed_blk) {
            note(b.attn_wq, is_streamed_blk); note(b.attn_wk, is_streamed_blk);
            note(b.attn_wv, is_streamed_blk); note(b.attn_gate, is_streamed_blk);
            note(b.attn_wo, is_streamed_blk); note(b.mlp_gate, is_streamed_blk);
            note(b.mlp_up, is_streamed_blk);  note(b.mlp_down, is_streamed_blk);
        };
        for (int i = 0; i < N_blocks; ++i) note_block(blocks_[i], i >= R);
        for (const auto& b : txtfusion_layerwise_) note_block(b, false);
        for (const auto& b : txtfusion_refiner_) note_block(b, false);
        note(resident_.first, false); note(resident_.last_linear, false);
        note(resident_.tmlp_0, false); note(resident_.tmlp_2, false); note(resident_.tproj_1, false);
        note(resident_.txtmlp_1, false); note(resident_.txtmlp_3, false);
    }
    // Use runtime side branches for quantized layers (zero re-quant loss) AND for streamed BF16
    // blocks when PinnedRingStreamer is active (keeps mmap base weights read-only & 0 ms merge!).
    auto is_quantized_key = [&](const std::string& canon) -> bool {
        auto it = key_formats.find(canon);
        if (it != key_formats.end() && it->second != QuantFormat::BF16) return true;
        if (use_pinned_ring_ && streamed_block_keys.find(canon) != streamed_block_keys.end()) return true;
        return false;
    };
    const bool side_mode = (lora_mode_ == LoraMode::Side) && has_loras;

    // LoraMode::Side: upload A/B for every quantized layer and keep the base weights bit-exact.
    if (side_mode) {
        int max_rank = 0;
        size_t branch_layers = 0, branch_count = 0;
        for (const auto& kv : lora_bundle.layers()) {
            const std::string& canon = kv.first;
            if (!is_quantized_key(canon)) continue; // BF16 layers keep the lossless load-time merge
            std::vector<LoraBranch>& out = lora_branches_[canon];
            for (const LoraLayerDelta& delta : kv.second) {
                const size_t a_elems = static_cast<size_t>(delta.rank) * static_cast<size_t>(delta.in_features);
                const size_t b_elems = static_cast<size_t>(delta.out_features) * static_cast<size_t>(delta.rank);
                LoraBranch br;
                br.rank = delta.rank;
                br.out_features = delta.out_features;
                br.in_features = delta.in_features;
                br.scale = delta.scale;
                if (cudaMalloc(reinterpret_cast<void**>(&br.d_a), a_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void**>(&br.d_b), b_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    if (err_out) *err_out = "cudaMalloc failed for LoRA side branch of '" + canon + "'";
                    return false;
                }
                lora_allocs_.push_back(br.d_a);
                lora_allocs_.push_back(br.d_b);
                auto upload = [&](const TensorInfo* ti, __nv_bfloat16* dst, size_t elems) {
                    const size_t nbytes = static_cast<size_t>(ti->nbytes());
                    if (ti->dtype == DType::BF16) {
                        cudaMemcpyAsync(dst, delta.sf->data_ptr(*ti), nbytes, cudaMemcpyHostToDevice, load_stream);
                    } else {
                        void* raw = nullptr;
                        if (cudaMalloc(&raw, align_up(nbytes)) != cudaSuccess) return false;
                        lora_allocs_.push_back(raw); // freed on unload(); tiny staging copy
                        cudaMemcpyAsync(raw, delta.sf->data_ptr(*ti), nbytes, cudaMemcpyHostToDevice, load_stream);
                        convert_to_bf16_gpu(raw, ti->dtype, dst, elems, load_stream);
                    }
                    return true;
                };
                if (!upload(delta.lora_a, br.d_a, a_elems) || !upload(delta.lora_b, br.d_b, b_elems)) {
                    if (err_out) *err_out = "Failed to stage LoRA side-branch tensors for '" + canon + "'";
                    return false;
                }
                out.push_back(br);
                lora_branch_bytes_ += (a_elems + b_elems) * sizeof(__nv_bfloat16);
                max_rank = std::max(max_rank, delta.rank);
                ++branch_count;
            }
            if (!out.empty()) ++branch_layers;
        }
        if (branch_count > 0) {
            if (!ensure_lora_scratch(4096, max_rank, err_out)) return false;
            cudaStreamSynchronize(load_stream);
            std::printf("[LoRA] Side-branch mode: %zu branch(es) on %zu quantized layer(s), %.1f MiB VRAM "
                        "(base weights untouched, ~1%% extra FLOPs, 0 quantization loss)\n",
                        branch_count, branch_layers, static_cast<double>(lora_branch_bytes_) / (1024.0 * 1024.0));
        }
    }

    auto apply_lora_deltas_bf16 = [&](const std::string& canon_key, __nv_bfloat16* d_w_bf16, int out_f, int in_f) -> bool {
        if (!active_lora_merge) return true;
        if (side_mode && is_quantized_key(canon_key)) return true; // handled by the runtime branch
        const std::vector<LoraLayerDelta>* deltas = lora_bundle.find_deltas(canon_key);
        if (!deltas) return true;

        for (const LoraLayerDelta& delta : *deltas) {
            if (delta.out_features != out_f || delta.in_features != in_f) {
                if (err_out) {
                    *err_out = "LoRA shape mismatch for '" + canon_key + "': LoRA [" +
                               std::to_string(delta.out_features) + ", " + std::to_string(delta.in_features) +
                               "] vs base [" + std::to_string(out_f) + ", " + std::to_string(in_f) + "]";
                }
                return false;
            }
            if (std::fabs(delta.scale) < 1e-12f) continue;

            // Upload & convert A [rank, in_f] -> BF16, then transpose -> A_T [in_f, rank]
            const size_t a_elems = static_cast<size_t>(delta.rank) * static_cast<size_t>(in_f);
            if (delta.lora_a->dtype == DType::BF16) {
                cudaMemcpyAsync(d_lora_a, delta.sf->data_ptr(*delta.lora_a),
                                static_cast<size_t>(delta.lora_a->nbytes()), cudaMemcpyHostToDevice, load_stream);
            } else {
                cudaMemcpyAsync(d_lora_raw, delta.sf->data_ptr(*delta.lora_a),
                                static_cast<size_t>(delta.lora_a->nbytes()), cudaMemcpyHostToDevice, load_stream);
                convert_to_bf16_gpu(d_lora_raw, delta.lora_a->dtype, d_lora_a, a_elems, load_stream);
            }
            transpose_bf16_gpu(d_lora_a, d_lora_at, delta.rank, in_f, load_stream);

            // Upload & convert B [out_f, rank] -> BF16
            const size_t b_elems = static_cast<size_t>(out_f) * static_cast<size_t>(delta.rank);
            if (delta.lora_b->dtype == DType::BF16) {
                cudaMemcpyAsync(d_lora_b, delta.sf->data_ptr(*delta.lora_b),
                                static_cast<size_t>(delta.lora_b->nbytes()), cudaMemcpyHostToDevice, load_stream);
            } else {
                cudaMemcpyAsync(d_lora_raw, delta.sf->data_ptr(*delta.lora_b),
                                static_cast<size_t>(delta.lora_b->nbytes()), cudaMemcpyHostToDevice, load_stream);
                convert_to_bf16_gpu(d_lora_raw, delta.lora_b->dtype, d_lora_b, b_elems, load_stream);
            }

            // W_bf16[out_f, in_f] += scale * (B[out_f, R] @ A_T[in_f, R]^T)
            if (!cublas_lt_.gemm_bf16(
                    out_f, in_f, delta.rank,
                    d_lora_b, d_lora_at, d_w_bf16,
                    delta.scale, 1.0f, d_w_bf16,
                    load_stream, err_out)) {
                return false;
            }
        }
        ++lora_layers_merged;
        return true;
    };

    // Per-block side-branch pointers (LoraMode::Side). Built once so the per-step block views
    // never touch the string map.
    if (side_mode) {
        block_lora_ptrs_.assign(static_cast<size_t>(N_blocks), BlockLoraPtrs{});
        for (int i = 0; i < N_blocks; ++i) {
            auto get = [&](const char* sub) -> const std::vector<LoraBranch>* {
                auto it = lora_branches_.find("blocks." + std::to_string(i) + "." + sub);
                return it == lora_branches_.end() ? nullptr : &it->second;
            };
            BlockLoraPtrs& p = block_lora_ptrs_[static_cast<size_t>(i)];
            p.attn_wq = get("attn.wq");
            p.attn_wk = get("attn.wk");
            p.attn_wv = get("attn.wv");
            p.attn_gate = get("attn.gate");
            p.attn_wo = get("attn.wo");
            p.mlp_gate = get("mlp.gate");
            p.mlp_up = get("mlp.up");
            p.mlp_down = get("mlp.down");
        }
    }

    // Pre-reserved host staging for FP8 device scale floats uploaded asynchronously on load_stream
    std::vector<float> fp8_scale_staging;
    fp8_scale_staging.reserve(static_cast<size_t>(
        (config_.txtfusion_layerwise_blocks + config_.txtfusion_refiner_blocks + R + 4) * 8));

    size_t cursor = 0;
    auto alloc_from_pool = [&](size_t nbytes) -> uint8_t* {
        uint8_t* p = weight_pool_ + cursor;
        cursor += align_up(nbytes);
        return p;
    };

    // Reusable 16 MiB host staging buffer for F32/F16 -> BF16 conversion during upload
    constexpr size_t kBf16ConvChunkElems = 8ULL * 1024ULL * 1024ULL;
    std::vector<__nv_bfloat16> bf16_conv_buf;

    auto upload_tensor_as_bf16 = [&](const TensorInfo* ti, uint8_t* dst) {
        if (ti->dtype == DType::BF16) {
            cudaMemcpyAsync(dst, sf.data_ptr(*ti), static_cast<size_t>(ti->nbytes()),
                            cudaMemcpyHostToDevice, load_stream);
            return;
        }
        const size_t total_elems = static_cast<size_t>(ti->numel());
        const size_t chunk_cap = std::min(total_elems, kBf16ConvChunkElems);
        if (bf16_conv_buf.size() < chunk_cap) {
            bf16_conv_buf.resize(chunk_cap);
        }
        const uint8_t* src_base = sf.data_ptr(*ti);
        size_t done = 0;
        while (done < total_elems) {
            const size_t n = std::min(total_elems - done, chunk_cap);
            convert_slice_to_bf16_host(src_base, ti->dtype, done, n, bf16_conv_buf.data());
            cudaMemcpyAsync(dst + done * sizeof(__nv_bfloat16), bf16_conv_buf.data(),
                            n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, load_stream);
            cudaStreamSynchronize(load_stream);
            done += n;
        }
    };

    auto upload_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        const TensorInfo* ti = sf.find(name);
        const size_t nb = bf16_tensor_bytes(*ti);
        uint8_t* dst = alloc_from_pool(nb);
        upload_tensor_as_bf16(ti, dst);
        return reinterpret_cast<__nv_bfloat16*>(dst);
    };

    auto upload_bf16_linear = [&](const LinearWeightDesc& d, DeviceLinearBf16& out) -> bool {
        out.weight = upload_bf16(d.weight_name);
        out.bias = d.bias_name.empty() ? nullptr : upload_bf16(d.bias_name);
        out.out_features = d.out_features;
        out.in_features = d.in_features;
        if (active_lora_merge) {
            const std::string canon = strip_weight_suffix(d.weight_name);
            if (lora_bundle.find_deltas(canon)) {
                auto tm0 = std::chrono::high_resolution_clock::now();
                if (!apply_lora_deltas_bf16(canon, out.weight, d.out_features, d.in_features)) {
                    return false;
                }
                auto tm1 = std::chrono::high_resolution_clock::now();
                lora_merge_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            }
        }
        return true;
    };

    auto upload_linear_to_gpu = [&](const LinearWeightDesc& d, uint8_t* w_dst, uint8_t* s_dst, float& w_scale_inout) -> bool {
        const TensorInfo* tw = sf.find(d.weight_name);
        const size_t w_nb = static_cast<size_t>(tw->nbytes());
        cudaMemcpyAsync(w_dst, sf.data_ptr(*tw), w_nb, cudaMemcpyHostToDevice, load_stream);

        if (d.format == QuantFormat::NVFP4) {
            const TensorInfo* ts = sf.find(d.scale_name);
            const size_t s_lin_nb = static_cast<size_t>(ts->nbytes());
            const size_t s_swiz_nb = nvfp4_swizzled_scale_size(d.out_features, d.in_features);
            if (s_lin_nb == s_swiz_nb) {
                cudaMemcpyAsync(s_dst, sf.data_ptr(*ts), s_swiz_nb, cudaMemcpyHostToDevice, load_stream);
            } else {
                cudaMemcpyAsync(d_sf_staging, sf.data_ptr(*ts), s_lin_nb, cudaMemcpyHostToDevice, load_stream);
                swizzle_nvfp4_scales_gpu(d_sf_staging, s_dst, d.out_features, d.in_features, load_stream);
            }
        } else if (d.format == QuantFormat::FP8_E4M3) {
            fp8_scale_staging.push_back(w_scale_inout);
            cudaMemcpyAsync(s_dst, &fp8_scale_staging.back(), sizeof(float), cudaMemcpyHostToDevice, load_stream);
        }

        if (!active_lora_merge) return true;
        const std::string canon = strip_weight_suffix(d.weight_name);
        if (!lora_bundle.find_deltas(canon)) return true;

        if (d.format == QuantFormat::BF16) {
            auto tm0 = std::chrono::high_resolution_clock::now();
            const bool ok = apply_lora_deltas_bf16(canon, reinterpret_cast<__nv_bfloat16*>(w_dst), d.out_features, d.in_features);
            auto tm1 = std::chrono::high_resolution_clock::now();
            lora_merge_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            return ok;
        }

        const size_t numel = static_cast<size_t>(d.out_features) * static_cast<size_t>(d.in_features);
        auto tm0 = std::chrono::high_resolution_clock::now();
        if (d.format == QuantFormat::FP8_E4M3) {
            dequant_fp8_e4m3_to_bf16_gpu(w_dst, w_scale_inout, d_merge_w, numel, load_stream);
            if (!apply_lora_deltas_bf16(canon, d_merge_w, d.out_features, d.in_features)) return false;
            quantize_bf16_to_fp8_e4m3_gpu(
                d_merge_w, reinterpret_cast<__nv_fp8_e4m3*>(w_dst),
                d_amax, reinterpret_cast<float*>(s_dst), numel, load_stream);
            float new_scale = 1.0f;
            cudaMemcpyAsync(&new_scale, s_dst, sizeof(float), cudaMemcpyDeviceToHost, load_stream);
            cudaStreamSynchronize(load_stream);
            w_scale_inout = new_scale;
        } else if (d.format == QuantFormat::NVFP4) {
            dequant_nvfp4_to_bf16_gpu(
                w_dst, s_dst, w_scale_inout, d_merge_w,
                d.out_features, d.in_features, load_stream, /*swizzled_scales=*/true);
            if (!apply_lora_deltas_bf16(canon, d_merge_w, d.out_features, d.in_features)) return false;
            // Keep the checkpoint's global scale and per-block UE4M3 scales; only blocks that no
            // longer fit the E2M1 grid are rescaled. Re-normalizing every block here would inject
            // quantization noise comparable to the LoRA delta itself.
            requantize_nvfp4_preserving_scales(
                d_merge_w, w_dst, s_dst, d.out_features, d.in_features, w_scale_inout, load_stream);
        }
        auto tm1 = std::chrono::high_resolution_clock::now();
        lora_merge_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        return true;
    };

    auto upload_txt_linear = [&](const LinearWeightDesc& d, DeviceLinear& out) -> bool {
        out = {};
        out.format = d.format;
        out.out_features = d.out_features;
        out.in_features = d.in_features;
        {
            auto it = lora_branches_.find(strip_weight_suffix(d.weight_name));
            if (it != lora_branches_.end()) out.lora = &it->second;
        }
        out.full_precision_matmul = d.full_precision_matmul;

        float w_scale = 1.0f;
        if (d.format == QuantFormat::NVFP4) {
            w_scale = read_scalar_scale(sf, sf.find(d.global_scale_name));
        } else if (d.format == QuantFormat::FP8_E4M3 && !d.scale_name.empty()) {
            w_scale = read_scalar_scale(sf, sf.find(d.scale_name));
        }

        const size_t w_nb = linear_weight_bytes(d.out_features, d.in_features, d.format);
        const size_t s_nb = linear_scale_bytes(d.out_features, d.in_features, d.format);
        out.weight = alloc_from_pool(w_nb);
        out.scale_swizzled = (s_nb > 0) ? alloc_from_pool(s_nb) : nullptr;
        if (!upload_linear_to_gpu(d, out.weight, out.scale_swizzled, w_scale)) {
            return false;
        }
        out.weight_scale = w_scale;
        return true;
    };

    auto upload_txt_block = [&](const Krea2BlockDesc& b, DeviceBlock& db) -> bool {
        db = {};
        if (!upload_txt_linear(b.attn_wq,   db.attn_wq) ||
            !upload_txt_linear(b.attn_wk,   db.attn_wk) ||
            !upload_txt_linear(b.attn_wv,   db.attn_wv) ||
            !upload_txt_linear(b.attn_gate, db.attn_gate) ||
            !upload_txt_linear(b.attn_wo,   db.attn_wo) ||
            !upload_txt_linear(b.mlp_gate,  db.mlp_gate) ||
            !upload_txt_linear(b.mlp_up,    db.mlp_up) ||
            !upload_txt_linear(b.mlp_down,  db.mlp_down)) {
            return false;
        }

        db.prenorm_scale  = upload_bf16(b.prenorm_scale);
        db.postnorm_scale = upload_bf16(b.postnorm_scale);
        db.qnorm_scale    = upload_bf16(b.qnorm_scale);
        db.knorm_scale    = upload_bf16(b.knorm_scale);
        db.mod_lin        = b.has_mod_lin ? upload_bf16(b.mod_lin) : nullptr;
        return true;
    };

    auto t_merge_wall0 = std::chrono::high_resolution_clock::now();

    // 5. Upload fixed resident + txtfusion blocks to GPU
    if (!upload_bf16_linear(resident_.first, dev_resident_.first) ||
        !upload_bf16_linear(resident_.last_linear, dev_resident_.last_linear)) {
        cleanup_load_temps(); unload(); return false;
    }
    dev_resident_.last_norm_scale = upload_bf16(resident_.last_norm_scale);
    dev_resident_.last_mod_lin    = upload_bf16(resident_.last_mod_lin);
    if (!upload_bf16_linear(resident_.tmlp_0, dev_resident_.tmlp_0) ||
        !upload_bf16_linear(resident_.tmlp_2, dev_resident_.tmlp_2) ||
        !upload_bf16_linear(resident_.tproj_1, dev_resident_.tproj_1)) {
        cleanup_load_temps(); unload(); return false;
    }
    dev_resident_.txtfusion_projector = upload_bf16(resident_.txtfusion_projector);
    if (active_lora_merge) {
        if (!apply_lora_deltas_bf16("txtfusion.projector", dev_resident_.txtfusion_projector, 1, config_.num_text_layers)) {
            cleanup_load_temps(); unload(); return false;
        }
    }
    dev_resident_.txtmlp_0_scale = upload_bf16(resident_.txtmlp_0_scale);
    if (!upload_bf16_linear(resident_.txtmlp_1, dev_resident_.txtmlp_1) ||
        !upload_bf16_linear(resident_.txtmlp_3, dev_resident_.txtmlp_3)) {
        cleanup_load_temps(); unload(); return false;
    }

    dev_txt_layerwise_.reserve(txtfusion_layerwise_.size());
    for (const auto& b : txtfusion_layerwise_) {
        DeviceBlock db;
        if (!upload_txt_block(b, db)) { cleanup_load_temps(); unload(); return false; }
        dev_txt_layerwise_.push_back(db);
    }
    dev_txt_refiner_.reserve(txtfusion_refiner_.size());
    for (const auto& b : txtfusion_refiner_) {
        DeviceBlock db;
        if (!upload_txt_block(b, db)) { cleanup_load_temps(); unload(); return false; }
        dev_txt_refiner_.push_back(db);
    }

    // 6. Upload resident DiT blocks [0 .. R-1] into contiguous BlockBlobLayout slots in weight_pool_
    dev_blocks_.reserve(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) {
        const Krea2BlockDesc& b = blocks_[i];
        BlockScalarScales& sc = block_scales_[i];
        uint8_t* blob = alloc_from_pool(single_blk_bytes);

        auto up_lo = [&](const LinearWeightDesc& d, const LinearBlobOffsets& lo, float& w_sc) -> bool {
            return upload_linear_to_gpu(d, blob + lo.weight_off, (lo.scale_bytes > 0) ? (blob + lo.scale_off) : nullptr, w_sc);
        };
        if (!up_lo(b.attn_wq,   block_blob_layout_.attn_wq,   sc.attn_wq) ||
            !up_lo(b.attn_wk,   block_blob_layout_.attn_wk,   sc.attn_wk) ||
            !up_lo(b.attn_wv,   block_blob_layout_.attn_wv,   sc.attn_wv) ||
            !up_lo(b.attn_gate, block_blob_layout_.attn_gate, sc.attn_gate) ||
            !up_lo(b.attn_wo,   block_blob_layout_.attn_wo,   sc.attn_wo) ||
            !up_lo(b.mlp_gate,  block_blob_layout_.mlp_gate,  sc.mlp_gate) ||
            !up_lo(b.mlp_up,    block_blob_layout_.mlp_up,    sc.mlp_up) ||
            !up_lo(b.mlp_down,  block_blob_layout_.mlp_down,  sc.mlp_down)) {
            cleanup_load_temps(); unload(); return false;
        }

        auto up_norm = [&](const std::string& name, size_t off) {
            const TensorInfo* ti = sf.find(name);
            upload_tensor_as_bf16(ti, blob + off);
        };
        up_norm(b.prenorm_scale,  block_blob_layout_.prenorm_scale_off);
        up_norm(b.postnorm_scale, block_blob_layout_.postnorm_scale_off);
        up_norm(b.qnorm_scale,    block_blob_layout_.qnorm_scale_off);
        up_norm(b.knorm_scale,    block_blob_layout_.knorm_scale_off);
        up_norm(b.mod_lin,        block_blob_layout_.mod_lin_off);

        dev_blocks_.push_back(materialize_block_view(
            blob, block_blob_layout_, sc,
            (i < static_cast<int>(block_lora_ptrs_.size())) ? &block_lora_ptrs_[i] : nullptr));
    }

    // 7. Pack streamed DiT blocks [R .. N_blocks-1] into static pinned host memory
    // (skipped when PinnedRingStreamer is active — blocks are packed on-the-fly from mmap!)
    if (!use_pinned_ring_) {
    for (int i = R; i < N_blocks; ++i) {
        const Krea2BlockDesc& b = blocks_[i];
        BlockScalarScales& sc = block_scales_[i];
        uint8_t* h_blob = pinned_stream_blocks_.data() + static_cast<size_t>(i - R) * single_blk_bytes;

        auto pack_lo_host = [&](const LinearWeightDesc& d, const LinearBlobOffsets& lo, float& w_sc) -> bool {
            const std::string canon = strip_weight_suffix(d.weight_name);
            const bool layer_has_lora = active_lora_merge && (lora_bundle.find_deltas(canon) != nullptr);

            const TensorInfo* tw = sf.find(d.weight_name);
            if (!layer_has_lora) {
                std::memcpy(h_blob + lo.weight_off, sf.data_ptr(*tw), lo.weight_bytes);
                if (d.format == QuantFormat::NVFP4) {
                    const TensorInfo* ts = sf.find(d.scale_name);
                    const size_t s_lin_nb = static_cast<size_t>(ts->nbytes());
                    if (s_lin_nb == lo.scale_bytes) {
                        std::memcpy(h_blob + lo.scale_off, sf.data_ptr(*ts), lo.scale_bytes);
                    } else {
                        swizzle_nvfp4_scales_host(sf.data_ptr(*ts), h_blob + lo.scale_off, d.out_features, d.in_features);
                    }
                } else if (d.format == QuantFormat::FP8_E4M3) {
                    std::memcpy(h_blob + lo.scale_off, &w_sc, sizeof(float));
                }
                return true;
            }

            // GPU Weight-Space LoRA Merge + Re-Quantize -> D2H into pinned host blob
            auto tm0 = std::chrono::high_resolution_clock::now();
            const size_t numel = static_cast<size_t>(d.out_features) * static_cast<size_t>(d.in_features);
            if (d.format == QuantFormat::BF16) {
                cudaMemcpyAsync(d_merge_w, sf.data_ptr(*tw), lo.weight_bytes, cudaMemcpyHostToDevice, load_stream);
                if (!apply_lora_deltas_bf16(canon, d_merge_w, d.out_features, d.in_features)) return false;
                cudaMemcpyAsync(h_blob + lo.weight_off, d_merge_w, lo.weight_bytes, cudaMemcpyDeviceToHost, load_stream);
                cudaStreamSynchronize(load_stream);
            } else if (d.format == QuantFormat::FP8_E4M3) {
                cudaMemcpyAsync(d_stream_w, sf.data_ptr(*tw), lo.weight_bytes, cudaMemcpyHostToDevice, load_stream);
                dequant_fp8_e4m3_to_bf16_gpu(d_stream_w, w_sc, d_merge_w, numel, load_stream);
                if (!apply_lora_deltas_bf16(canon, d_merge_w, d.out_features, d.in_features)) return false;
                quantize_bf16_to_fp8_e4m3_gpu(
                    d_merge_w, reinterpret_cast<__nv_fp8_e4m3*>(d_stream_w),
                    d_amax, d_fp8_scale, numel, load_stream);
                float new_scale = 1.0f;
                cudaMemcpyAsync(h_blob + lo.weight_off, d_stream_w, lo.weight_bytes, cudaMemcpyDeviceToHost, load_stream);
                cudaMemcpyAsync(&new_scale, d_fp8_scale, sizeof(float), cudaMemcpyDeviceToHost, load_stream);
                cudaStreamSynchronize(load_stream);
                w_sc = new_scale;
                std::memcpy(h_blob + lo.scale_off, &new_scale, sizeof(float));
            } else if (d.format == QuantFormat::NVFP4) {
                cudaMemcpyAsync(d_stream_w, sf.data_ptr(*tw), lo.weight_bytes, cudaMemcpyHostToDevice, load_stream);
                const TensorInfo* ts = sf.find(d.scale_name);
                const size_t s_lin_nb = static_cast<size_t>(ts->nbytes());
                if (s_lin_nb == lo.scale_bytes) {
                    cudaMemcpyAsync(d_stream_sf, sf.data_ptr(*ts), lo.scale_bytes, cudaMemcpyHostToDevice, load_stream);
                } else {
                    cudaMemcpyAsync(d_sf_staging, sf.data_ptr(*ts), s_lin_nb, cudaMemcpyHostToDevice, load_stream);
                    swizzle_nvfp4_scales_gpu(d_sf_staging, d_stream_sf, d.out_features, d.in_features, load_stream);
                }
                dequant_nvfp4_to_bf16_gpu(
                    d_stream_w, d_stream_sf, w_sc, d_merge_w,
                    d.out_features, d.in_features, load_stream, /*swizzled_scales=*/true);
                if (!apply_lora_deltas_bf16(canon, d_merge_w, d.out_features, d.in_features)) return false;
                // Preserve the checkpoint's global + per-block scales (see the resident path).
                requantize_nvfp4_preserving_scales(
                    d_merge_w, d_stream_w, d_stream_sf, d.out_features, d.in_features, w_sc, load_stream);
                cudaMemcpyAsync(h_blob + lo.weight_off, d_stream_w, lo.weight_bytes, cudaMemcpyDeviceToHost, load_stream);
                cudaMemcpyAsync(h_blob + lo.scale_off, d_stream_sf, lo.scale_bytes, cudaMemcpyDeviceToHost, load_stream);
                cudaStreamSynchronize(load_stream);
            }
            auto tm1 = std::chrono::high_resolution_clock::now();
            lora_merge_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            return true;
        };
        if (!pack_lo_host(b.attn_wq,   block_blob_layout_.attn_wq,   sc.attn_wq) ||
            !pack_lo_host(b.attn_wk,   block_blob_layout_.attn_wk,   sc.attn_wk) ||
            !pack_lo_host(b.attn_wv,   block_blob_layout_.attn_wv,   sc.attn_wv) ||
            !pack_lo_host(b.attn_gate, block_blob_layout_.attn_gate, sc.attn_gate) ||
            !pack_lo_host(b.attn_wo,   block_blob_layout_.attn_wo,   sc.attn_wo) ||
            !pack_lo_host(b.mlp_gate,  block_blob_layout_.mlp_gate,  sc.mlp_gate) ||
            !pack_lo_host(b.mlp_up,    block_blob_layout_.mlp_up,    sc.mlp_up) ||
            !pack_lo_host(b.mlp_down,  block_blob_layout_.mlp_down,  sc.mlp_down)) {
            cleanup_load_temps(); unload(); return false;
        }

        auto pack_norm_host = [&](const std::string& name, size_t off) {
            const TensorInfo* ti = sf.find(name);
            copy_tensor_as_bf16_host(sf, *ti, reinterpret_cast<__nv_bfloat16*>(h_blob + off));
        };
        pack_norm_host(b.prenorm_scale,  block_blob_layout_.prenorm_scale_off);
        pack_norm_host(b.postnorm_scale, block_blob_layout_.postnorm_scale_off);
        pack_norm_host(b.qnorm_scale,    block_blob_layout_.qnorm_scale_off);
        pack_norm_host(b.knorm_scale,    block_blob_layout_.knorm_scale_off);
        pack_norm_host(b.mod_lin,        block_blob_layout_.mod_lin_off);
    }
    } // end if (!use_pinned_ring_)

    if (!use_pinned_ring_) {
        stream_sf_.close();
    }

    cerr = cudaStreamSynchronize(load_stream);
    auto t_merge_wall1 = std::chrono::high_resolution_clock::now();
    cleanup_load_temps();
    if (cerr != cudaSuccess) {
        if (err_out) *err_out = std::string("load_weights stream sync failed: ") + cudaGetErrorString(cerr);
        unload();
        return false;
    }

    if (has_loras) {
        last_lora_merge_ms_ = lora_merge_ms;
        const double total_upload_merge_ms =
            std::chrono::duration<double, std::milli>(t_merge_wall1 - t_merge_wall0).count();
        std::printf("[LoRA] Merged %zu LoRA(s): %zu/%zu pairs matched (%zu layers updated) | merge=%.1f ms (upload+merge=%.1f ms, 0 ms inference overhead)\n",
                    lora_bundle.num_loras(),
                    lora_bundle.total_pairs_matched(),
                    lora_bundle.total_pairs_matched() + lora_bundle.total_pairs_unmatched(),
                    lora_layers_merged,
                    lora_merge_ms,
                    total_upload_merge_ms);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    if (load_ms_out) {
        *load_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return true;
}

bool Krea2DitEngine::load_nvfp4_weights(
    const std::string& safetensors_path,
    WddmVramBudget* budget,
    double* load_ms_out,
    std::string* err_out) {
    return load_weights(safetensors_path, budget, -1, load_ms_out, err_out);
}

bool Krea2DitEngine::ensure_arena(size_t required_bytes, std::string* err_out) {
    if (arena_.capacity() >= required_bytes) return true;
    return arena_.init(required_bytes, budget_, err_out);
}

bool Krea2DitEngine::ensure_lora_scratch(int rows, int rank, std::string* err_out) {
    if (rows <= 0 || rank <= 0) return true;
    if (d_lora_scratch_ &&
        static_cast<size_t>(rows) <= lora_scratch_rows_ && rank <= lora_scratch_rank_) {
        return true;
    }
    if (d_lora_scratch_) {
        cudaFree(d_lora_scratch_);
        d_lora_scratch_ = nullptr;
    }
    const size_t new_rows = std::max<size_t>(static_cast<size_t>(rows), 4096);
    const int new_rank = std::max(rank, 64);
    const size_t bytes = new_rows * static_cast<size_t>(new_rank) * sizeof(__nv_bfloat16);
    if (cudaMalloc(reinterpret_cast<void**>(&d_lora_scratch_), bytes) != cudaSuccess) {
        d_lora_scratch_ = nullptr;
        lora_scratch_rows_ = 0;
        lora_scratch_rank_ = 0;
        if (err_out) *err_out = "cudaMalloc failed for LoRA side-branch scratch (" + std::to_string(bytes) + " bytes)";
        return false;
    }
    lora_scratch_rows_ = new_rows;
    lora_scratch_rank_ = new_rank;
    return true;
}

bool Krea2DitEngine::apply_lora_branches(
    const std::vector<LoraBranch>& branches,
    int rows,
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_out,
    cudaStream_t stream,
    std::string* err_out) {
    for (const LoraBranch& br : branches) {
        const float scale = br.scale * lora_runtime_scale_;
        if (std::fabs(scale) < 1e-12f) continue;
        if (static_cast<size_t>(rows) > lora_scratch_rows_ || br.rank > lora_scratch_rank_) {
            if (!ensure_lora_scratch(rows, br.rank, err_out)) return false;
        }
        // t[rows, rank] = x[rows, in] @ A[rank, in]^T
        if (!cublas_lt_.gemm_bf16(rows, br.rank, br.in_features,
                                  d_in, br.d_a, d_lora_scratch_,
                                  1.0f, 0.0f, nullptr, stream, err_out)) {
            return false;
        }
        // y[rows, out] += scale * t[rows, rank] @ B[out, rank]^T
        if (!cublas_lt_.gemm_bf16(rows, br.out_features, br.rank,
                                  d_lora_scratch_, br.d_b, d_out,
                                  scale, 1.0f, d_out, stream, err_out)) {
            return false;
        }
    }
    return true;
}

bool Krea2DitEngine::linear_bf16_in(
    int M,
    const __nv_bfloat16* d_in,
    const DeviceLinear& w,
    __nv_bfloat16* d_dequant_scratch,
    __nv_bfloat16* d_out,
    cudaStream_t stream,
    std::string* err_out) {
    bool ok = false;
    if (w.format == QuantFormat::BF16) {
        ok = cublas_lt_.gemm_bf16(
            M, w.out_features, w.in_features,
            d_in, reinterpret_cast<const __nv_bfloat16*>(w.weight), d_out,
            1.0f, 0.0f, nullptr, stream, err_out);
    } else if (w.format == QuantFormat::FP8_E4M3) {
        const size_t numel = static_cast<size_t>(w.out_features) * static_cast<size_t>(w.in_features);
        dequant_fp8_e4m3_to_bf16_gpu(
            w.weight, w.weight_scale, d_dequant_scratch, numel, stream);
        ok = cublas_lt_.gemm_bf16(
            M, w.out_features, w.in_features,
            d_in, d_dequant_scratch, d_out,
            1.0f, 0.0f, nullptr, stream, err_out);
    } else {
        dequant_nvfp4_to_bf16_gpu(
            w.weight, w.scale_swizzled, w.weight_scale, d_dequant_scratch,
            w.out_features, w.in_features, stream, /*swizzled_scales=*/true);
        ok = cublas_lt_.gemm_bf16(
            M, w.out_features, w.in_features,
            d_in, d_dequant_scratch, d_out,
            1.0f, 0.0f, nullptr, stream, err_out);
    }
    if (!ok) return false;
    if (w.lora && !w.lora->empty()) {
        return apply_lora_branches(*w.lora, M, d_in, d_out, stream, err_out);
    }
    return true;
}

bool Krea2DitEngine::run_txtfusion_block(
    const DeviceBlock& blk,
    __nv_bfloat16* d_x,
    int batch_size,
    int seq_len,
    __nv_bfloat16* d_h,
    __nv_bfloat16* d_q,
    __nv_bfloat16* d_k,
    __nv_bfloat16* d_v,
    __nv_bfloat16* d_agate,
    __nv_bfloat16* d_aout,
    __nv_bfloat16* d_wo,
    __nv_bfloat16* d_mgate,
    __nv_bfloat16* d_mup,
    __nv_bfloat16* d_dequant_w,
    cudaStream_t stream,
    std::string* err_out) {
    const int total_tokens = batch_size * seq_len;
    const int D = config_.text_hidden_dim;       // 2560
    const int I = config_.txtfusion_ffn_hidden;  // 6912
    const int H = config_.txtfusion_num_heads;   // 20
    const int Hd = config_.head_dim;             // 128
    const float eps = config_.rms_norm_eps;      // 1e-5f

    // 1. Pre-norm (scale + 1, no AdaLN modulation)
    fused_rmsnorm_adaln_bf16(d_x, blk.prenorm_scale, nullptr, nullptr, d_h,
                             total_tokens, D, true, eps, stream, /*add_one=*/true);

    // 2. Q, K, V, Gate (BF16 / dequant+BF16 for exact prompt precision and arbitrary L_txt)
    if (!linear_bf16_in(total_tokens, d_h, blk.attn_wq,   d_dequant_w, d_q,     stream, err_out)) return false;
    if (!linear_bf16_in(total_tokens, d_h, blk.attn_wk,   d_dequant_w, d_k,     stream, err_out)) return false;
    if (!linear_bf16_in(total_tokens, d_h, blk.attn_wv,   d_dequant_w, d_v,     stream, err_out)) return false;
    if (!linear_bf16_in(total_tokens, d_h, blk.attn_gate, d_dequant_w, d_agate, stream, err_out)) return false;

    // 3. Per-head QK-Norm (scale + 1, NO RoPE -> pos_ids = nullptr)
    fused_qk_norm_rope3d_bf16(d_q, d_k, blk.qnorm_scale, blk.knorm_scale, nullptr,
                              total_tokens, H, H, Hd,
                              config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
                              config_.rope_theta, eps, true, stream, /*add_one=*/true);

    // 4. FlashAttention (MHA, non-causal)
    flash_attn_bf16(d_q, d_k, d_v, d_aout, batch_size, seq_len, H, H, Hd, seq_len, false, 0.0f, stream);

    // 5. Sigmoid Gate + wo + residual
    fused_sigmoid_gate_bf16(d_agate, d_aout, d_aout, static_cast<size_t>(total_tokens) * D, stream);
    if (!linear_bf16_in(total_tokens, d_aout, blk.attn_wo, d_dequant_w, d_wo, stream, err_out)) return false;
    vec_add_bf16(d_x, d_wo, d_x, static_cast<size_t>(total_tokens) * D, stream);

    // 6. Post-norm + SwiGLU MLP + residual
    fused_rmsnorm_adaln_bf16(d_x, blk.postnorm_scale, nullptr, nullptr, d_h,
                             total_tokens, D, true, eps, stream, /*add_one=*/true);
    if (!linear_bf16_in(total_tokens, d_h, blk.mlp_gate, d_dequant_w, d_mgate, stream, err_out)) return false;
    if (!linear_bf16_in(total_tokens, d_h, blk.mlp_up,   d_dequant_w, d_mup,   stream, err_out)) return false;
    fused_swiglu_bf16(d_mgate, d_mup, d_mgate, static_cast<size_t>(total_tokens) * I, stream);
    if (!linear_bf16_in(total_tokens, d_mgate, blk.mlp_down, d_dequant_w, d_wo, stream, err_out)) return false;
    vec_add_bf16(d_x, d_wo, d_x, static_cast<size_t>(total_tokens) * D, stream);

    return true;
}

// ---------------------------------------------------------------------------
// TextFusion + txtmlp (run ONCE per prompt & cached!)
// ---------------------------------------------------------------------------
bool Krea2DitEngine::encode_txtfusion(
    const __nv_bfloat16* d_hiddens_L_12_2560,
    int L_txt,
    __nv_bfloat16* d_cached_ctx_out,
    cudaStream_t stream,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "Krea2DitEngine weights not loaded";
        return false;
    }
    if (L_txt <= 0) {
        if (err_out) *err_out = "L_txt must be > 0";
        return false;
    }

    const int D = config_.text_hidden_dim;       // 2560
    const int I = config_.txtfusion_ffn_hidden;  // 6912
    const int H = config_.hidden_size;           // 6144
    const int lw_toks = L_txt * config_.num_text_layers; // L_txt * 12

    if (!lora_branches_.empty()) {
        int max_rank = 0;
        for (const auto& kv : lora_branches_) {
            for (const LoraBranch& br : kv.second) max_rank = std::max(max_rank, br.rank);
        }
        if (!ensure_lora_scratch(std::max(L_txt, lw_toks), max_rank, err_out)) return false;
    }

    const size_t dequant_elems = static_cast<size_t>(std::max(D, I)) * static_cast<size_t>(D);
    const size_t need_bytes =
        (static_cast<size_t>(lw_toks) * (8ULL * D + 2ULL * I) +
         static_cast<size_t>(L_txt) * (2ULL * D + H) +
         dequant_elems) * sizeof(__nv_bfloat16) + 16ULL * 1024ULL * 1024ULL;
    if (!ensure_arena(std::max(need_bytes, 256ULL * 1024ULL * 1024ULL), err_out)) {
        return false;
    }

    VramArena::Scope scope(arena_);
    __nv_bfloat16* d_x_lw      = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_h         = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_q         = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_k         = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_v         = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_agate     = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_aout      = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_wo        = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * D);
    __nv_bfloat16* d_mgate     = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * I);
    __nv_bfloat16* d_mup       = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(lw_toks) * I);
    __nv_bfloat16* d_x_ref     = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_txt) * D);
    __nv_bfloat16* d_txt_mid   = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_txt) * H);
    __nv_bfloat16* d_dequant_w = arena_.allocate_typed<__nv_bfloat16>(dequant_elems);

    cudaMemcpyAsync(d_x_lw, d_hiddens_L_12_2560,
                    static_cast<size_t>(lw_toks) * D * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream);

    // 1. Layerwise blocks: self-attention over the 12 layers per token (B = L_txt, L = 12)
    for (const auto& blk : dev_txt_layerwise_) {
        if (!run_txtfusion_block(blk, d_x_lw, L_txt, config_.num_text_layers,
                                 d_h, d_q, d_k, d_v, d_agate, d_aout, d_wo, d_mgate, d_mup,
                                 d_dequant_w, stream, err_out)) {
            return false;
        }
    }

    // 2. Projector: [L_txt, 12, D] -> [L_txt, D]
    txtfusion_project_layers_bf16(d_x_lw, dev_resident_.txtfusion_projector, d_x_ref, L_txt, D, stream);

    // 3. Refiner blocks: self-attention across L_txt tokens (B = 1, L = L_txt)
    for (const auto& blk : dev_txt_refiner_) {
        if (!run_txtfusion_block(blk, d_x_ref, 1, L_txt,
                                 d_h, d_q, d_k, d_v, d_agate, d_aout, d_wo, d_mgate, d_mup,
                                 d_dequant_w, stream, err_out)) {
            return false;
        }
    }

    // 4. txtmlp: RMSNorm(D, scale+1) -> txtmlp.1 (D->H) + GELU_tanh -> txtmlp.3 (H->H)
    fused_rmsnorm_adaln_bf16(d_x_ref, dev_resident_.txtmlp_0_scale, nullptr, nullptr, d_h,
                             L_txt, D, true, config_.rms_norm_eps, stream, /*add_one=*/true);
    if (!cublas_lt_.gemm_bf16(L_txt, H, D, d_h, dev_resident_.txtmlp_1.weight, d_txt_mid,
                              1.0f, 0.0f, nullptr, stream, err_out)) {
        return false;
    }
    add_bias_bf16(d_txt_mid, dev_resident_.txtmlp_1.bias, d_txt_mid, L_txt, H, /*apply_gelu_tanh=*/true, stream);

    if (!cublas_lt_.gemm_bf16(L_txt, H, H, d_txt_mid, dev_resident_.txtmlp_3.weight, d_cached_ctx_out,
                              1.0f, 0.0f, nullptr, stream, err_out)) {
        return false;
    }
    add_bias_bf16(d_cached_ctx_out, dev_resident_.txtmlp_3.bias, d_cached_ctx_out, L_txt, H, /*apply_gelu_tanh=*/false, stream);

    return true;
}

// ---------------------------------------------------------------------------
// Main DiT Step Execution (supports NVFP4/FP8/BF16, Hybrid Streaming, & CUDA Graph)
// ---------------------------------------------------------------------------
Krea2DitEngine::StepWorkspace Krea2DitEngine::alloc_step_workspace(int L_img, int L_pad, bool need_dequant) {
    const int H = config_.hidden_size;      // 6144
    const int KV = config_.kv_dim();        // 1536
    const int I = config_.ffn_hidden_size;  // 16384
    const int max_in = std::max(H, I);
    const size_t patch_ch = static_cast<size_t>(config_.in_channels);

    StepWorkspace ws;
    ws.d_t          = arena_.allocate_typed<float>(1);
    ws.d_dt         = arena_.allocate_typed<float>(1);
    ws.d_pos_ids    = arena_.allocate_typed<int32_t>(static_cast<size_t>(L_pad) * 3ULL);
    ws.d_rope_cos   = arena_.allocate_typed<float>(static_cast<size_t>(L_pad) * static_cast<size_t>(config_.head_dim / 2));
    ws.d_rope_sin   = arena_.allocate_typed<float>(static_cast<size_t>(L_pad) * static_cast<size_t>(config_.head_dim / 2));
    ws.d_temb       = arena_.allocate_typed<__nv_bfloat16>(config_.time_freq_dim);
    ws.d_tvec1      = arena_.allocate_typed<__nv_bfloat16>(H);
    ws.d_tvec2      = arena_.allocate_typed<__nv_bfloat16>(H);
    ws.d_tvec_gelu  = arena_.allocate_typed<__nv_bfloat16>(H);
    ws.d_tproj      = arena_.allocate_typed<__nv_bfloat16>(config_.mod_chunks * H);
    ws.d_mod        = arena_.allocate_typed<__nv_bfloat16>(config_.mod_chunks * H);
    ws.d_last_scale = arena_.allocate_typed<__nv_bfloat16>(H);
    ws.d_last_shift = arena_.allocate_typed<__nv_bfloat16>(H);
    ws.d_img_64     = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_img) * patch_ch);
    ws.d_img_proj   = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_img) * H);
    ws.d_x          = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_h          = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_q          = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_k          = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * KV);
    ws.d_v          = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * KV);
    ws.d_agate      = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_aout       = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_wo         = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * H);
    ws.d_mgate      = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * I);
    ws.d_mup        = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(L_pad) * I);

    if (loaded_format_ == QuantFormat::NVFP4) {
        ws.d_act_fp4 = arena_.allocate_typed<uint8_t>(static_cast<size_t>(L_pad) * static_cast<size_t>((max_in + 1) / 2));
        ws.d_act_sf  = arena_.allocate_typed<uint8_t>(nvfp4_swizzled_scale_size(L_pad, max_in));
    } else if (loaded_format_ == QuantFormat::FP8_E4M3) {
        ws.d_act_fp8   = arena_.allocate_typed<__nv_fp8_e4m3>(static_cast<size_t>(L_pad) * max_in);
        ws.d_act_amax  = arena_.allocate_typed<float>(1);
        ws.d_act_scale = arena_.allocate_typed<float>(1);
    }
    if (need_dequant && loaded_format_ != QuantFormat::BF16) {
        ws.d_dequant_w = arena_.allocate_typed<__nv_bfloat16>(static_cast<size_t>(H) * max_in);
    }
    return ws;
}

bool Krea2DitEngine::read_tensor_unbuffered(const TensorInfo& ti, uint8_t* dst, size_t nbytes) const noexcept {
#ifdef _WIN32
    if (!direct_file_handle_ || !direct_io_buf_ || nbytes == 0) return false;
    constexpr uint64_t kSector = 4096ULL;
    constexpr size_t kBufBytes = 16ULL * 1024ULL * 1024ULL;
    const uint64_t base_off = stream_sf_.data_section_offset() + ti.data_offset_start;
    const uint64_t file_size = stream_sf_.file_size();

    size_t done = 0;
    while (done < nbytes) {
        const uint64_t cur_off = base_off + static_cast<uint64_t>(done);
        const uint64_t aligned_off = cur_off & ~(kSector - 1ULL);
        const size_t lead = static_cast<size_t>(cur_off - aligned_off);
        const size_t rem = nbytes - done;
        const size_t max_payload = kBufBytes - lead;
        const size_t want_payload = std::min(rem, max_payload);
        const uint64_t raw_end = cur_off + static_cast<uint64_t>(want_payload);
        uint64_t aligned_end = (raw_end + kSector - 1ULL) & ~(kSector - 1ULL);
        if (aligned_end > file_size) {
            aligned_end = (file_size + kSector - 1ULL) & ~(kSector - 1ULL);
        }
        const DWORD to_read = static_cast<DWORD>(std::min<uint64_t>(aligned_end - aligned_off, kBufBytes));

        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((aligned_off >> 32) & 0xFFFFFFFFULL);
        DWORD got = 0;
        if (!ReadFile(static_cast<HANDLE>(direct_file_handle_), direct_io_buf_, to_read, &got, &ov)) {
            return false;
        }
        if (got < lead + want_payload) {
            return false;
        }
        std::memcpy(dst + done, direct_io_buf_ + lead, want_payload);
        done += want_payload;
    }
    return true;
#else
    (void)ti; (void)dst; (void)nbytes;
    return false;
#endif
}

void Krea2DitEngine::pack_block_from_mmap(int blk_idx, uint8_t* h_blob) const noexcept {
    const Krea2BlockDesc& b = blocks_[static_cast<size_t>(blk_idx)];
    const BlockScalarScales& sc = block_scales_[static_cast<size_t>(blk_idx)];
    const bool use_direct = (direct_file_handle_ != nullptr) &&
                            (blk_idx >= num_resident_blocks_ + num_pagecache_blocks_);
    const auto pack_lo = [&](const LinearWeightDesc& d, const LinearBlobOffsets& lo, float w_sc) {
        const TensorInfo* tw = stream_sf_.find(d.weight_name);
        if (!use_direct || !read_tensor_unbuffered(*tw, h_blob + lo.weight_off, lo.weight_bytes)) {
            parallel_memcpy_host(h_blob + lo.weight_off, stream_sf_.data_ptr(*tw), lo.weight_bytes);
        }
        if (d.format == QuantFormat::NVFP4) {
            const TensorInfo* ts = stream_sf_.find(d.scale_name);
            const size_t s_lin_nb = static_cast<size_t>(ts->nbytes());
            if (s_lin_nb == lo.scale_bytes) {
                std::memcpy(h_blob + lo.scale_off, stream_sf_.data_ptr(*ts), lo.scale_bytes);
            } else {
                swizzle_nvfp4_scales_host(stream_sf_.data_ptr(*ts), h_blob + lo.scale_off,
                                          d.out_features, d.in_features);
            }
        } else if (d.format == QuantFormat::FP8_E4M3) {
            std::memcpy(h_blob + lo.scale_off, &w_sc, sizeof(float));
        }
    };
    pack_lo(b.attn_wq,   block_blob_layout_.attn_wq,   sc.attn_wq);
    pack_lo(b.attn_wk,   block_blob_layout_.attn_wk,   sc.attn_wk);
    pack_lo(b.attn_wv,   block_blob_layout_.attn_wv,   sc.attn_wv);
    pack_lo(b.attn_gate, block_blob_layout_.attn_gate, sc.attn_gate);
    pack_lo(b.attn_wo,   block_blob_layout_.attn_wo,   sc.attn_wo);
    pack_lo(b.mlp_gate,  block_blob_layout_.mlp_gate,  sc.mlp_gate);
    pack_lo(b.mlp_up,    block_blob_layout_.mlp_up,    sc.mlp_up);
    pack_lo(b.mlp_down,  block_blob_layout_.mlp_down,  sc.mlp_down);

    const auto pack_norm = [&](const std::string& name, size_t off) {
        const TensorInfo* ti = stream_sf_.find(name);
        copy_tensor_as_bf16_host(stream_sf_, *ti, reinterpret_cast<__nv_bfloat16*>(h_blob + off));
    };
    pack_norm(b.prenorm_scale,  block_blob_layout_.prenorm_scale_off);
    pack_norm(b.postnorm_scale, block_blob_layout_.postnorm_scale_off);
    pack_norm(b.qnorm_scale,    block_blob_layout_.qnorm_scale_off);
    pack_norm(b.knorm_scale,    block_blob_layout_.knorm_scale_off);
    pack_norm(b.mod_lin,        block_blob_layout_.mod_lin_off);
}

bool Krea2DitEngine::emit_step_kernels(
    float* d_latent_f32,
    const __nv_bfloat16* d_cached_ctx,
    float* d_vel_f32_out,
    int L_txt,
    int H_lat,
    int W_lat,
    int L_img,
    int L_total,
    int L_pad,
    Fp4Mode fp4_mode,
    bool apply_euler_inplace,
    const StepWorkspace& ws,
    cudaStream_t stream,
    std::string* err_out,
    bool use_fp8_attn,
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>>* dma_events,
    bool has_next_pass,
    StreamPassState* stream_state) {
    const int H = config_.hidden_size;          // 6144
    const int I = config_.ffn_hidden_size;      // 16384
    const int Hq = config_.num_attention_heads; // 48
    const int Hkv = config_.num_kv_heads;       // 12
    const int Hd = config_.head_dim;            // 128
    const float eps = config_.rms_norm_eps;     // 1e-5f
    constexpr float kActGlobalScale = 0.25f;

    const int total_blocks = static_cast<int>(blocks_.size());
    const int R = num_resident_blocks_;
    const int S = total_blocks - R;

    const bool already_preloaded = (stream_state && stream_state->preloaded_gpu_slot >= 0);
    const int start_gpu_slot = already_preloaded ? stream_state->preloaded_gpu_slot : 0;
    if (already_preloaded) {
        stream_state->preloaded_gpu_slot = -1;
    }
    int pending_ring_slot = stream_state ? stream_state->pending_ring_slot : -1;
    int pending_ring_blk  = stream_state ? stream_state->pending_ring_blk  : -1;

    auto kick_prefetch = [&](int gpu_slot, int blk_idx, int next_fill_blk) -> bool {
        const uint8_t* src = nullptr;
        int used_ring_slot = -1;
        if (use_pinned_ring_) {
            if (pending_ring_slot < 0 || pending_ring_blk != blk_idx) {
                pending_ring_slot = pinned_ring_.enqueue_fill(blk_idx);
                pending_ring_blk = blk_idx;
            }
            used_ring_slot = pending_ring_slot;
            src = pinned_ring_.wait_ready(used_ring_slot, blk_idx);
            pending_ring_slot = -1;
            pending_ring_blk = -1;
        } else {
            src = pinned_stream_blocks_.data() +
                  static_cast<size_t>(blk_idx - R) * block_blob_layout_.total_bytes;
        }

        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        if (dma_events) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
        if (!streamer_.prefetch_async(gpu_slot, src, block_blob_layout_.total_bytes, err_out, ev0, ev1)) {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            return false;
        }
        if (use_pinned_ring_) {
            pinned_ring_.mark_dma_submitted(used_ring_slot, streamer_.copy_stream());
            if (next_fill_blk >= 0) {
                pending_ring_slot = pinned_ring_.enqueue_fill(next_fill_blk);
                pending_ring_blk = next_fill_blk;
            }
        }
        if (dma_events) {
            dma_events->emplace_back(ev0, ev1);
        }
        return true;
    };

    // Kick off async prefetch of first streamed block R before prelude & resident blocks 0..R-1!
    // In 3-slot PinnedRing mode with R > 0, enqueue CPU pack now and submit DMA at block R-1
    // so Blk 0..R-2 compute hides CPU mmap->Pinned packing completely.
    if (S > 0 && !already_preloaded) {
        const int after_r = (R + 1 < total_blocks) ? (R + 1) : (has_next_pass ? R : -1);
        if (use_pinned_ring_) {
            pending_ring_slot = pinned_ring_.enqueue_fill(R);
            pending_ring_blk = R;
            if (R == 0) {
                if (!kick_prefetch(0, R, after_r)) return false;
            }
        } else {
            if (!kick_prefetch(0, R, -1)) return false;
        }
    }

    // Optional exact GPU per-op profiler (enable with FK_PROFILE_STEP=1; skipped during CUDA Graph capture)
    bool do_prof = false;
    if (std::getenv("FK_PROFILE_STEP") != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            do_prof = true;
        }
    }
    struct ProfSpan {
        const char* cat;
        cudaEvent_t ev0;
        cudaEvent_t ev1;
    };
    std::vector<ProfSpan> prof_spans;
    if (do_prof) prof_spans.reserve(512);
    auto prof_begin = [&](const char* cat) {
        if (!do_prof) return;
        ProfSpan sp{cat, nullptr, nullptr};
        cudaEventCreate(&sp.ev0);
        cudaEventCreate(&sp.ev1);
        cudaEventRecord(sp.ev0, stream);
        prof_spans.push_back(sp);
    };
    auto prof_end = [&]() {
        if (!do_prof || prof_spans.empty()) return;
        cudaEventRecord(prof_spans.back().ev1, stream);
    };
    auto prof_finish_and_print = [&]() {
        if (!do_prof) return;
        cudaStreamSynchronize(stream);
        std::vector<std::string> order;
        std::unordered_map<std::string, std::pair<double, int>> agg;
        double total_ms = 0.0;
        for (auto& sp : prof_spans) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, sp.ev0, sp.ev1);
            cudaEventDestroy(sp.ev0);
            cudaEventDestroy(sp.ev1);
            auto it = agg.find(sp.cat);
            if (it == agg.end()) {
                order.emplace_back(sp.cat);
                agg.emplace(sp.cat, std::make_pair(static_cast<double>(ms), 1));
            } else {
                it->second.first += static_cast<double>(ms);
                it->second.second += 1;
            }
            total_ms += static_cast<double>(ms);
        }
        std::printf("\n  === [FK_PROFILE_STEP] Exact GPU Per-Op Breakdown (L_pad=%d, L_total=%d, fmt=%s, mode=%s) ===\n",
                    L_pad, L_total, quant_format_name(loaded_format_), fp4_mode_name(fp4_mode));
        for (const auto& k : order) {
            const auto& v = agg[k];
            std::printf("    %-26s : %7.3f ms (%5.1f%%) [%3d calls, %6.3f ms/call]\n",
                        k.c_str(), v.first, (total_ms > 0.0 ? 100.0 * v.first / total_ms : 0.0),
                        v.second, v.first / v.second);
        }
        std::printf("    ------------------------------------------------------------------------\n");
        std::printf("    %-26s : %7.3f ms (100.0%%)\n\n", "SUM OF MEASURED OPS", total_ms);
    };

    // 1. Timestep embedding -> tmlp -> tproj
    prof_begin("prelude");
    timestep_embedding_bf16(ws.d_t, ws.d_temb, stream);
    if (!cublas_lt_.gemm_bf16(1, H, config_.time_freq_dim, ws.d_temb, dev_resident_.tmlp_0.weight, ws.d_tvec1,
                              1.0f, 0.0f, nullptr, stream, err_out)) return false;
    add_bias_bf16(ws.d_tvec1, dev_resident_.tmlp_0.bias, ws.d_tvec1, 1, H, /*apply_gelu_tanh=*/true, stream);

    if (!cublas_lt_.gemm_bf16(1, H, H, ws.d_tvec1, dev_resident_.tmlp_2.weight, ws.d_tvec2,
                              1.0f, 0.0f, nullptr, stream, err_out)) return false;
    add_bias_bf16(ws.d_tvec2, dev_resident_.tmlp_2.bias, ws.d_tvec2, 1, H, /*apply_gelu_tanh=*/false, stream);

    gelu_tanh_bf16(ws.d_tvec2, ws.d_tvec_gelu, H, stream);
    if (!cublas_lt_.gemm_bf16(1, config_.mod_chunks * H, H, ws.d_tvec_gelu, dev_resident_.tproj_1.weight, ws.d_tproj,
                              1.0f, 0.0f, nullptr, stream, err_out)) return false;
    add_bias_bf16(ws.d_tproj, dev_resident_.tproj_1.bias, ws.d_tproj, 1, config_.mod_chunks * H, false, stream);

    // 2. Patchify latent -> first linear -> concat [ctx, img, zero-pad]
    patchify_f32_to_bf16(d_latent_f32, ws.d_img_64, H_lat, W_lat, stream);
    if (!cublas_lt_.gemm_bf16(L_img, H, config_.in_channels, ws.d_img_64, dev_resident_.first.weight, ws.d_img_proj,
                              1.0f, 0.0f, nullptr, stream, err_out)) return false;
    add_bias_bf16(ws.d_img_proj, dev_resident_.first.bias, ws.d_img_proj, L_img, H, false, stream);

    concat_ctx_img_pad_bf16(d_cached_ctx, L_txt, ws.d_img_proj, L_img, ws.d_x, L_pad, H, stream);
    prof_end();

    const bool dbg_first = (std::getenv("FK_DEBUG_STEP") != nullptr);
    auto dump_bf16 = [&](const char* tag, const __nv_bfloat16* ptr, size_t n) {
        if (!dbg_first) return;
        cudaStreamSynchronize(stream);
        size_t m = std::min<size_t>(n, 65536);
        std::vector<uint16_t> h(m);
        cudaMemcpy(h.data(), ptr, m * 2, cudaMemcpyDeviceToHost);
        double sq = 0.0, sum = 0.0, mx = 0.0;
        int bad = 0;
        for (uint16_t u : h) {
            uint32_t bits = static_cast<uint32_t>(u) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            if (!std::isfinite(f)) ++bad;
            else { sum += f; sq += static_cast<double>(f) * f; if (std::fabs(f) > mx) mx = std::fabs(f); }
        }
        std::printf("  [DBG %-16s] mean=%.4f rms=%.4f amax=%.4f bad=%d\n",
                    tag, sum / static_cast<double>(m), std::sqrt(sq / static_cast<double>(m)), mx, bad);
    };
    if (dbg_first) {
        dump_bf16("temb", ws.d_temb, 256);
        dump_bf16("tvec2", ws.d_tvec2, H);
        dump_bf16("tproj", ws.d_tproj, static_cast<size_t>(config_.mod_chunks) * H);
        dump_bf16("ctx", d_cached_ctx, static_cast<size_t>(L_txt) * H);
        dump_bf16("img_proj", ws.d_img_proj, static_cast<size_t>(L_img) * H);
    }

    auto run_proj_nvfp4 = [&](const __nv_bfloat16* d_in_bf16,
                              const uint8_t* d_in_fp4,
                              const uint8_t* d_in_sf,
                              const DeviceLinear& w,
                              __nv_bfloat16* d_out) -> bool {
        if ((fp4_mode == Fp4Mode::MixedRespectMetadata && w.full_precision_matmul) ||
            w.format != QuantFormat::NVFP4) {
            return linear_bf16_in(L_pad, d_in_bf16, w, ws.d_dequant_w, d_out, stream, err_out);
        }
        if (!cublas_lt_.gemm_nvfp4(
                L_pad, w.out_features, w.in_features,
                d_in_fp4, d_in_sf,
                w.weight, w.scale_swizzled,
                d_out,
                kActGlobalScale * w.weight_scale,
                0.0f, nullptr, stream, err_out)) {
            return false;
        }
        // LoraMode::Side: add the BF16 low-rank branch on the un-quantized activations.
        if (w.lora && !w.lora->empty()) {
            return apply_lora_branches(*w.lora, L_pad, d_in_bf16, d_out, stream, err_out);
        }
        return true;
    };

    auto run_proj_fp8 = [&](const __nv_bfloat16* d_in_bf16,
                            const __nv_fp8_e4m3* d_in_fp8,
                            const DeviceLinear& w,
                            __nv_bfloat16* d_out) -> bool {
        if ((fp4_mode == Fp4Mode::MixedRespectMetadata && w.full_precision_matmul) ||
            w.format != QuantFormat::FP8_E4M3) {
            return linear_bf16_in(L_pad, d_in_bf16, w, ws.d_dequant_w, d_out, stream, err_out);
        }
        const float* d_w_scale = reinterpret_cast<const float*>(w.scale_swizzled);
        if (!cublas_lt_.gemm_fp8_e4m3(
                L_pad, w.out_features, w.in_features,
                d_in_fp8, reinterpret_cast<const __nv_fp8_e4m3*>(w.weight),
                ws.d_act_scale, d_w_scale,
                d_out, 1.0f, stream, err_out)) {
            return false;
        }
        if (w.lora && !w.lora->empty()) {
            return apply_lora_branches(*w.lora, L_pad, d_in_bf16, d_out, stream, err_out);
        }
        return true;
    };

    // 3. N_blocks Single-Stream DiT Blocks (Resident [0..R-1] + Double-Buffered Streamed [R..N-1])
    for (int i = 0; i < total_blocks; ++i) {
        if (S > 0 && use_pinned_ring_ && R > 0 && i == R - 1 && !already_preloaded) {
            const int after_r = (R + 1 < total_blocks) ? (R + 1) : (has_next_pass ? R : -1);
            if (!kick_prefetch(0, R, after_r)) return false;
        }

        DeviceBlock streamed_blk_view{};
        const bool is_streamed = (i >= R);
        const int slot = is_streamed ? ((start_gpu_slot + (i - R)) & 1) : -1;

        if (is_streamed) {
            // Overlap H2D DMA of block (i + 1) (or Cross-Step Lookahead block R) into alternate slot
            int next_blk = -1;
            int after_next_blk = -1;
            if (i + 1 < total_blocks) {
                next_blk = i + 1;
                after_next_blk = (i + 2 < total_blocks) ? (i + 2) : (has_next_pass ? R : -1);
            } else if (has_next_pass) {
                next_blk = R;
                after_next_blk = (R + 1 < total_blocks) ? (R + 1) : -1;
            }
            if (next_blk >= 0) {
                if (!kick_prefetch(slot ^ 1, next_blk, after_next_blk)) return false;
                if (i + 1 == total_blocks && has_next_pass && stream_state) {
                    stream_state->preloaded_gpu_slot = slot ^ 1;
                }
            }
            uint8_t* slot_ptr = static_cast<uint8_t*>(streamer_.acquire_for_compute(slot, stream));
            streamed_blk_view = materialize_block_view(
                slot_ptr, block_blob_layout_, block_scales_[i],
                (i < static_cast<int>(block_lora_ptrs_.size())) ? &block_lora_ptrs_[i] : nullptr);
        }

        const DeviceBlock& blk = is_streamed ? streamed_blk_view : dev_blocks_[i];

        // Exact modulation order: (prescale, preshift, pregate, postscale, postshift, postgate)
        prof_begin("mod_add");
        vec_add_bf16(ws.d_tproj, blk.mod_lin, ws.d_mod, static_cast<size_t>(config_.mod_chunks) * H, stream);
        prof_end();
        const __nv_bfloat16* prescale  = ws.d_mod + 0 * H;
        const __nv_bfloat16* preshift  = ws.d_mod + 1 * H;
        const __nv_bfloat16* pregate   = ws.d_mod + 2 * H;
        const __nv_bfloat16* postscale = ws.d_mod + 3 * H;
        const __nv_bfloat16* postshift = ws.d_mod + 4 * H;
        const __nv_bfloat16* postgate  = ws.d_mod + 5 * H;

        if (loaded_format_ == QuantFormat::NVFP4) {
            // --- Blackwell NVFP4 Fast Path (100% Task 1 Fused Kernels) ---
            if (fp4_mode == Fp4Mode::AllFp4) {
                prof_begin("rmsnorm_adaln_q");
                fused_rmsnorm_adaln_quant_nvfp4(ws.d_x, blk.prenorm_scale, prescale, preshift,
                                                ws.d_act_fp4, ws.d_act_sf, L_pad, H, kActGlobalScale,
                                                true, eps, stream, /*add_one=*/true);
                prof_end();
            } else {
                prof_begin("rmsnorm_adaln");
                fused_rmsnorm_adaln_bf16(ws.d_x, blk.prenorm_scale, prescale, preshift, ws.d_h,
                                         L_pad, H, true, eps, stream, /*add_one=*/true);
                prof_end();
                prof_begin("quant_nvfp4_H");
                quantize_bf16_to_nvfp4_vec16(ws.d_h, ws.d_act_fp4, ws.d_act_sf, L_pad, H, kActGlobalScale, stream);
                prof_end();
            }

            prof_begin("gemm_qkv_gate");
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.attn_wq,   ws.d_q))     return false;
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.attn_wk,   ws.d_k))     return false;
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.attn_wv,   ws.d_v))     return false;
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.attn_gate, ws.d_agate)) return false;
            prof_end();

            prof_begin("qk_norm_rope");
            fused_qk_norm_rope3d_bf16(
                ws.d_q, ws.d_k, blk.qnorm_scale, blk.knorm_scale, ws.d_pos_ids,
                L_pad, Hq, Hkv, Hd,
                config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
                config_.rope_theta, eps, /*interleaved_pairs=*/true, stream, /*add_one=*/true,
                ws.d_rope_cos, ws.d_rope_sin);
            prof_end();

            prof_begin(use_fp8_attn ? "flash_attn_fp8" : "flash_attn");
            if (use_fp8_attn) {
                flash_attn_fp8_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            } else {
                flash_attn_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            }
            prof_end();

            if (fp4_mode == Fp4Mode::AllFp4) {
                prof_begin("sigmoid_gate_q");
                fused_sigmoid_gate_quant_nvfp4(ws.d_agate, ws.d_aout, ws.d_act_fp4, ws.d_act_sf,
                                               L_pad, H, kActGlobalScale, stream);
                prof_end();
            } else {
                prof_begin("sigmoid_gate");
                fused_sigmoid_gate_bf16(ws.d_agate, ws.d_aout, ws.d_aout, static_cast<size_t>(L_pad) * H, stream);
                prof_end();
            }
            prof_begin("gemm_wo");
            if (!run_proj_nvfp4(ws.d_aout, ws.d_act_fp4, ws.d_act_sf, blk.attn_wo, ws.d_wo)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, pregate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();

            prof_begin("rmsnorm_adaln_q");
            fused_rmsnorm_adaln_quant_nvfp4(ws.d_x, blk.postnorm_scale, postscale, postshift,
                                            ws.d_act_fp4, ws.d_act_sf, L_pad, H, kActGlobalScale,
                                            true, eps, stream, /*add_one=*/true);
            prof_end();

            prof_begin("gemm_mlp_gu");
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.mlp_gate, ws.d_mgate)) return false;
            if (!run_proj_nvfp4(ws.d_h, ws.d_act_fp4, ws.d_act_sf, blk.mlp_up,   ws.d_mup))   return false;
            prof_end();

            if (fp4_mode == Fp4Mode::AllFp4) {
                prof_begin("swiglu_q");
                fused_swiglu_quant_nvfp4(ws.d_mgate, ws.d_mup, ws.d_act_fp4, ws.d_act_sf,
                                         L_pad, I, kActGlobalScale, stream);
                prof_end();
            } else {
                prof_begin("swiglu");
                fused_swiglu_bf16(ws.d_mgate, ws.d_mup, ws.d_mgate, static_cast<size_t>(L_pad) * I, stream);
                prof_end();
            }
            prof_begin("gemm_mlp_down");
            if (!run_proj_nvfp4(ws.d_mgate, ws.d_act_fp4, ws.d_act_sf, blk.mlp_down, ws.d_wo)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, postgate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();
        } else if (loaded_format_ == QuantFormat::FP8_E4M3) {
            // --- Native FP8 E4M3 Tensor Core Path ---
            prof_begin("rmsnorm_adaln");
            fused_rmsnorm_adaln_bf16(ws.d_x, blk.prenorm_scale, prescale, preshift, ws.d_h,
                                     L_pad, H, true, eps, stream, /*add_one=*/true);
            prof_end();
            prof_begin("quant_fp8_H");
            quantize_bf16_to_fp8_e4m3_gpu(ws.d_h, ws.d_act_fp8, ws.d_act_amax, ws.d_act_scale,
                                          static_cast<size_t>(L_pad) * H, stream);
            prof_end();

            prof_begin("gemm_qkv_gate");
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.attn_wq,   ws.d_q))     return false;
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.attn_wk,   ws.d_k))     return false;
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.attn_wv,   ws.d_v))     return false;
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.attn_gate, ws.d_agate)) return false;
            prof_end();

            prof_begin("qk_norm_rope");
            fused_qk_norm_rope3d_bf16(
                ws.d_q, ws.d_k, blk.qnorm_scale, blk.knorm_scale, ws.d_pos_ids,
                L_pad, Hq, Hkv, Hd,
                config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
                config_.rope_theta, eps, /*interleaved_pairs=*/true, stream, /*add_one=*/true,
                ws.d_rope_cos, ws.d_rope_sin);
            prof_end();

            prof_begin(use_fp8_attn ? "flash_attn_fp8" : "flash_attn");
            if (use_fp8_attn) {
                flash_attn_fp8_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            } else {
                flash_attn_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            }
            prof_end();

            prof_begin("sigmoid_gate");
            fused_sigmoid_gate_bf16(ws.d_agate, ws.d_aout, ws.d_aout, static_cast<size_t>(L_pad) * H, stream);
            prof_end();
            if (!(fp4_mode == Fp4Mode::MixedRespectMetadata && blk.attn_wo.full_precision_matmul)) {
                prof_begin("quant_fp8_H");
                quantize_bf16_to_fp8_e4m3_gpu(ws.d_aout, ws.d_act_fp8, ws.d_act_amax, ws.d_act_scale,
                                              static_cast<size_t>(L_pad) * H, stream);
                prof_end();
            }
            prof_begin("gemm_wo");
            if (!run_proj_fp8(ws.d_aout, ws.d_act_fp8, blk.attn_wo, ws.d_wo)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, pregate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();

            prof_begin("rmsnorm_adaln");
            fused_rmsnorm_adaln_bf16(ws.d_x, blk.postnorm_scale, postscale, postshift, ws.d_h,
                                     L_pad, H, true, eps, stream, /*add_one=*/true);
            prof_end();
            prof_begin("quant_fp8_H");
            quantize_bf16_to_fp8_e4m3_gpu(ws.d_h, ws.d_act_fp8, ws.d_act_amax, ws.d_act_scale,
                                          static_cast<size_t>(L_pad) * H, stream);
            prof_end();

            prof_begin("gemm_mlp_gu");
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.mlp_gate, ws.d_mgate)) return false;
            if (!run_proj_fp8(ws.d_h, ws.d_act_fp8, blk.mlp_up,   ws.d_mup))   return false;
            prof_end();

            prof_begin("swiglu");
            fused_swiglu_bf16(ws.d_mgate, ws.d_mup, ws.d_mgate, static_cast<size_t>(L_pad) * I, stream);
            prof_end();
            if (!(fp4_mode == Fp4Mode::MixedRespectMetadata && blk.mlp_down.full_precision_matmul)) {
                prof_begin("quant_fp8_I");
                quantize_bf16_to_fp8_e4m3_gpu(ws.d_mgate, ws.d_act_fp8, ws.d_act_amax, ws.d_act_scale,
                                              static_cast<size_t>(L_pad) * I, stream);
                prof_end();
            }
            prof_begin("gemm_mlp_down");
            if (!run_proj_fp8(ws.d_mgate, ws.d_act_fp8, blk.mlp_down, ws.d_wo)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, postgate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();
        } else {
            // --- Direct BF16 Tensor Core Path (with 4-in-1 QKV+Gate and 2-in-1 MLP Gate+Up Fusion) ---
            const int KV = config_.kv_dim();
            const int qkvg_out = H + 2 * KV + H;
            const bool can_fuse_qkvg =
                (blk.attn_wq.format == QuantFormat::BF16 &&
                 blk.attn_wk.format == QuantFormat::BF16 &&
                 blk.attn_wv.format == QuantFormat::BF16 &&
                 blk.attn_gate.format == QuantFormat::BF16 &&
                 blk.attn_wk.weight == blk.attn_wq.weight + block_blob_layout_.attn_wq.weight_bytes &&
                 blk.attn_wv.weight == blk.attn_wk.weight + block_blob_layout_.attn_wk.weight_bytes &&
                 blk.attn_gate.weight == blk.attn_wv.weight + block_blob_layout_.attn_wv.weight_bytes &&
                 I >= qkvg_out && (H & 7) == 0 && (KV & 7) == 0);

            prof_begin("rmsnorm_adaln");
            fused_rmsnorm_adaln_bf16(ws.d_x, blk.prenorm_scale, prescale, preshift, ws.d_h,
                                     L_pad, H, true, eps, stream, /*add_one=*/true);
            prof_end();

            prof_begin("gemm_qkv_gate");
            if (can_fuse_qkvg) {
                if (!cublas_lt_.gemm_bf16(
                        L_pad, qkvg_out, H,
                        ws.d_h, reinterpret_cast<const __nv_bfloat16*>(blk.attn_wq.weight),
                        ws.d_mgate, 1.0f, 0.0f, nullptr, stream, err_out)) {
                    return false;
                }
                split_qkv_gate_bf16(ws.d_mgate, ws.d_q, ws.d_k, ws.d_v, ws.d_agate, L_pad, H, KV, stream);
                if (blk.attn_wq.lora && !blk.attn_wq.lora->empty()) {
                    if (!apply_lora_branches(*blk.attn_wq.lora, L_pad, ws.d_h, ws.d_q, stream, err_out)) return false;
                }
                if (blk.attn_wk.lora && !blk.attn_wk.lora->empty()) {
                    if (!apply_lora_branches(*blk.attn_wk.lora, L_pad, ws.d_h, ws.d_k, stream, err_out)) return false;
                }
                if (blk.attn_wv.lora && !blk.attn_wv.lora->empty()) {
                    if (!apply_lora_branches(*blk.attn_wv.lora, L_pad, ws.d_h, ws.d_v, stream, err_out)) return false;
                }
                if (blk.attn_gate.lora && !blk.attn_gate.lora->empty()) {
                    if (!apply_lora_branches(*blk.attn_gate.lora, L_pad, ws.d_h, ws.d_agate, stream, err_out)) return false;
                }
            } else {
                if (!linear_bf16_in(L_pad, ws.d_h, blk.attn_wq,   ws.d_dequant_w, ws.d_q,     stream, err_out)) return false;
                if (!linear_bf16_in(L_pad, ws.d_h, blk.attn_wk,   ws.d_dequant_w, ws.d_k,     stream, err_out)) return false;
                if (!linear_bf16_in(L_pad, ws.d_h, blk.attn_wv,   ws.d_dequant_w, ws.d_v,     stream, err_out)) return false;
                if (!linear_bf16_in(L_pad, ws.d_h, blk.attn_gate, ws.d_dequant_w, ws.d_agate, stream, err_out)) return false;
            }
            prof_end();

            prof_begin("qk_norm_rope");
            fused_qk_norm_rope3d_bf16(
                ws.d_q, ws.d_k, blk.qnorm_scale, blk.knorm_scale, ws.d_pos_ids,
                L_pad, Hq, Hkv, Hd,
                config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
                config_.rope_theta, eps, /*interleaved_pairs=*/true, stream, /*add_one=*/true,
                ws.d_rope_cos, ws.d_rope_sin);
            prof_end();

            prof_begin(use_fp8_attn ? "flash_attn_fp8" : "flash_attn");
            if (use_fp8_attn) {
                flash_attn_fp8_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            } else {
                flash_attn_bf16(ws.d_q, ws.d_k, ws.d_v, ws.d_aout, 1, L_pad, Hq, Hkv, Hd, L_total, false, 0.0f, stream);
            }
            prof_end();

            prof_begin("sigmoid_gate");
            fused_sigmoid_gate_bf16(ws.d_agate, ws.d_aout, ws.d_aout, static_cast<size_t>(L_pad) * H, stream);
            prof_end();
            prof_begin("gemm_wo");
            if (!linear_bf16_in(L_pad, ws.d_aout, blk.attn_wo, ws.d_dequant_w, ws.d_wo, stream, err_out)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, pregate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();

            prof_begin("rmsnorm_adaln");
            fused_rmsnorm_adaln_bf16(ws.d_x, blk.postnorm_scale, postscale, postshift, ws.d_h,
                                     L_pad, H, true, eps, stream, /*add_one=*/true);
            prof_end();

            const bool mlp_has_side_lora =
                (blk.mlp_gate.lora && !blk.mlp_gate.lora->empty()) ||
                (blk.mlp_up.lora && !blk.mlp_up.lora->empty());
            const bool can_fuse_mlp_gu =
                (!dbg_first && !mlp_has_side_lora &&
                 blk.mlp_gate.format == QuantFormat::BF16 &&
                 blk.mlp_up.format == QuantFormat::BF16 &&
                 blk.mlp_up.weight == blk.mlp_gate.weight + block_blob_layout_.mlp_gate.weight_bytes &&
                 ws.d_mup == ws.d_mgate + static_cast<size_t>(L_pad) * static_cast<size_t>(I) &&
                 ws.d_wo > ws.d_q &&
                 static_cast<size_t>(ws.d_wo - ws.d_q) >= static_cast<size_t>(L_pad) * static_cast<size_t>(I));

            __nv_bfloat16* d_mlp_act = ws.d_mgate;
            if (can_fuse_mlp_gu) {
                prof_begin("gemm_mlp_gu");
                if (!cublas_lt_.gemm_bf16(
                        L_pad, 2 * I, H,
                        ws.d_h, reinterpret_cast<const __nv_bfloat16*>(blk.mlp_gate.weight),
                        ws.d_mgate, 1.0f, 0.0f, nullptr, stream, err_out)) {
                    return false;
                }
                prof_end();
                prof_begin("swiglu");
                // Reuse dead [d_q .. d_aout] arena region (>= L_pad * I, before d_wo) as SwiGLU output.
                fused_swiglu_packed_bf16(ws.d_mgate, ws.d_q, L_pad, I, stream);
                d_mlp_act = ws.d_q;
                prof_end();
            } else {
                prof_begin("gemm_mlp_gu");
                if (!linear_bf16_in(L_pad, ws.d_h, blk.mlp_gate, ws.d_dequant_w, ws.d_mgate, stream, err_out)) return false;
                if (!linear_bf16_in(L_pad, ws.d_h, blk.mlp_up,   ws.d_dequant_w, ws.d_mup,   stream, err_out)) return false;
                prof_end();
                prof_begin("swiglu");
                fused_swiglu_bf16(ws.d_mgate, ws.d_mup, ws.d_mgate, static_cast<size_t>(L_pad) * I, stream);
                prof_end();
            }
            prof_begin("gemm_mlp_down");
            if (!linear_bf16_in(L_pad, d_mlp_act, blk.mlp_down, ws.d_dequant_w, ws.d_wo, stream, err_out)) return false;
            prof_end();
            prof_begin("gated_residual");
            fused_gated_residual_bf16(ws.d_x, postgate, ws.d_wo, ws.d_x, L_pad, H, true, stream);
            prof_end();
        }

        if (is_streamed) {
            streamer_.release_after_compute(slot, stream);
        }

        if (dbg_first && (i == 0 || i == total_blocks / 2 || i == total_blocks - 1)) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "blk%02d_q", i); dump_bf16(buf, ws.d_q, static_cast<size_t>(L_total) * H);
            std::snprintf(buf, sizeof(buf), "blk%02d_aout", i); dump_bf16(buf, ws.d_aout, static_cast<size_t>(L_total) * H);
            std::snprintf(buf, sizeof(buf), "blk%02d_wo", i); dump_bf16(buf, ws.d_wo, static_cast<size_t>(L_total) * H);
            std::snprintf(buf, sizeof(buf), "blk%02d_x_img", i); dump_bf16(buf, ws.d_x + static_cast<size_t>(L_txt) * H, static_cast<size_t>(L_img) * H);
        }
    }

    // 4. LastLayer (uses t_vec = ws.d_tvec2, NOT tproj!)
    prof_begin("epilogue");
    vec_add_bf16(ws.d_tvec2, dev_resident_.last_mod_lin,     ws.d_last_scale, H, stream);
    vec_add_bf16(ws.d_tvec2, dev_resident_.last_mod_lin + H, ws.d_last_shift, H, stream);

    const __nv_bfloat16* d_x_img = ws.d_x + static_cast<size_t>(L_txt) * H;
    fused_rmsnorm_adaln_bf16(d_x_img, dev_resident_.last_norm_scale, ws.d_last_scale, ws.d_last_shift, ws.d_h,
                             L_img, H, true, eps, stream, /*add_one=*/true);
    if (!cublas_lt_.gemm_bf16(L_img, config_.out_channels, H, ws.d_h, dev_resident_.last_linear.weight, ws.d_img_64,
                              1.0f, 0.0f, nullptr, stream, err_out)) return false;
    add_bias_bf16(ws.d_img_64, dev_resident_.last_linear.bias, ws.d_img_64, L_img, config_.out_channels, false, stream);
    if (dbg_first) {
        dump_bf16("last_h", ws.d_h, static_cast<size_t>(L_img) * H);
        dump_bf16("v_img64", ws.d_img_64, static_cast<size_t>(L_img) * config_.out_channels);
    }

    // 5. Unpatchify (+ optional in-place Euler step)
    if (apply_euler_inplace) {
        unpatchify_euler_step_f32(d_latent_f32, ws.d_img_64, H_lat, W_lat, ws.d_dt, stream);
    } else {
        unpatchify_bf16_to_f32(ws.d_img_64, d_vel_f32_out, H_lat, W_lat, stream);
    }
    prof_end();
    prof_finish_and_print();
    if (stream_state) {
        stream_state->pending_ring_slot = pending_ring_slot;
        stream_state->pending_ring_blk  = pending_ring_blk;
    }

    return true;
}

bool Krea2DitEngine::forward_step(
    const float* d_latent_f32,
    const __nv_bfloat16* d_cached_ctx,
    int L_txt,
    int H_lat,
    int W_lat,
    float t,
    float* d_vel_f32_out,
    Fp4Mode fp4_mode,
    cudaStream_t stream,
    std::string* err_out,
    bool use_fp8_attn) {
    if (!is_loaded()) {
        if (err_out) *err_out = "Krea2DitEngine weights not loaded";
        return false;
    }
    const int H_p = H_lat / config_.patch_size;
    const int W_p = W_lat / config_.patch_size;
    const int L_img = H_p * W_p;
    const int L_total = L_txt + L_img;
    const int L_pad = ((L_total + 127) / 128) * 128;

    const size_t arena_need = estimate_activation_arena_bytes(H_lat, W_lat, L_txt);
    if (!ensure_arena(arena_need, err_out)) return false;

    // LoraMode::Side: scratch big enough for this token count (allocated before any CUDA Graph
    // capture so pointers stay stable). The strength multiplier is set by sample().
    if (!lora_branches_.empty()) {
        int max_rank = 0;
        for (const auto& kv : lora_branches_) {
            for (const LoraBranch& br : kv.second) max_rank = std::max(max_rank, br.rank);
        }
        if (!ensure_lora_scratch(((L_total + 127) / 128) * 128, max_rank, err_out)) return false;
    }

    VramArena::Scope scope(arena_);
    StepWorkspace ws = alloc_step_workspace(L_img, L_pad, fp4_mode == Fp4Mode::MixedRespectMetadata);

    std::vector<int32_t> h_pos;
    build_rope_pos_ids_host(L_txt, H_p, W_p, L_pad, h_pos);
    cudaMemcpyAsync(ws.d_pos_ids, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    precompute_rope3d_tables_f32(
        ws.d_pos_ids, ws.d_rope_cos, ws.d_rope_sin, L_pad, config_.head_dim,
        config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
        config_.rope_theta, stream);
    cudaMemcpyAsync(ws.d_t, &t, sizeof(float), cudaMemcpyHostToDevice, stream);

    const bool ok = emit_step_kernels(
        const_cast<float*>(d_latent_f32), d_cached_ctx, d_vel_f32_out,
        L_txt, H_lat, W_lat, L_img, L_total, L_pad,
        fp4_mode, /*apply_euler_inplace=*/false, ws, stream, err_out, use_fp8_attn);
    if (use_pinned_ring_) {
        streamer_.sync_copy_stream();
        pinned_ring_.reset_sequence();
    }
    return ok;
}

bool Krea2DitEngine::sample(
    float* d_latent_f32,
    const __nv_bfloat16* d_cached_ctx,
    int L_txt,
    int H_lat,
    int W_lat,
    const SampleConfig& cfg,
    const __nv_bfloat16* d_cached_uncond_ctx,
    int L_uncond,
    SampleTimings* timings_out,
    cudaStream_t stream,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "Krea2DitEngine weights not loaded";
        return false;
    }
    if (cfg.num_steps <= 0) {
        if (err_out) *err_out = "num_steps must be > 0";
        return false;
    }

    const bool use_cfg = (cfg.guidance_scale > 0.0f);
    if (use_cfg && (d_cached_uncond_ctx == nullptr || L_uncond <= 0)) {
        if (err_out) *err_out = "CFG enabled (guidance_scale > 0) requires non-null d_cached_uncond_ctx and L_uncond > 0";
        return false;
    }

    const int H_p = H_lat / config_.patch_size;
    const int W_p = W_lat / config_.patch_size;
    const int L_img = H_p * W_p;

    const int L_total_cond = L_txt + L_img;
    const int L_pad_cond = ((L_total_cond + 127) / 128) * 128;

    const int L_total_uncond = use_cfg ? (L_uncond + L_img) : L_total_cond;
    const int L_pad_uncond = ((L_total_uncond + 127) / 128) * 128;

    const int max_txt = use_cfg ? std::max(L_txt, L_uncond) : L_txt;
    const int L_pad_max = std::max(L_pad_cond, L_pad_uncond);

    const size_t arena_need = estimate_activation_arena_bytes(H_lat, W_lat, max_txt);
    if (!ensure_arena(arena_need, err_out)) return false;

    // LoraMode::Side: per-request strength multiplier + scratch for the padded token count
    // (allocated before CUDA Graph capture so pointers stay stable).
    lora_runtime_scale_ = cfg.lora_scale;
    if (!lora_branches_.empty()) {
        int max_rank = 0;
        for (const auto& kv : lora_branches_) {
            for (const LoraBranch& br : kv.second) max_rank = std::max(max_rank, br.rank);
        }
        if (!ensure_lora_scratch(L_pad_max, max_rank, err_out)) return false;
    }

    bool own_stream = false;
    if (stream == nullptr) {
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        own_stream = true;
    }

    VramArena::Scope scope(arena_);
    StepWorkspace ws_cond = alloc_step_workspace(L_img, L_pad_max, cfg.fp4_mode == Fp4Mode::MixedRespectMetadata);
    StepWorkspace ws_uncond = ws_cond;

    std::vector<int32_t> h_pos_cond;
    build_rope_pos_ids_host(L_txt, H_p, W_p, L_pad_cond, h_pos_cond);
    cudaMemcpyAsync(ws_cond.d_pos_ids, h_pos_cond.data(), h_pos_cond.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    precompute_rope3d_tables_f32(
        ws_cond.d_pos_ids, ws_cond.d_rope_cos, ws_cond.d_rope_sin, L_pad_cond, config_.head_dim,
        config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
        config_.rope_theta, stream);

    const size_t latent_numel = static_cast<size_t>(config_.vae_latent_channels) *
                                static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
    float* d_vel_cond = nullptr;
    float* d_vel_uncond = nullptr;
    if (use_cfg) {
        d_vel_cond   = arena_.allocate_typed<float>(latent_numel);
        d_vel_uncond = arena_.allocate_typed<float>(latent_numel);
        if (L_uncond != L_txt) {
            const size_t half_hd = static_cast<size_t>(config_.head_dim / 2);
            ws_uncond.d_pos_ids  = arena_.allocate_typed<int32_t>(static_cast<size_t>(L_pad_uncond) * 3ULL);
            ws_uncond.d_rope_cos = arena_.allocate_typed<float>(static_cast<size_t>(L_pad_uncond) * half_hd);
            ws_uncond.d_rope_sin = arena_.allocate_typed<float>(static_cast<size_t>(L_pad_uncond) * half_hd);

            std::vector<int32_t> h_pos_uncond;
            build_rope_pos_ids_host(L_uncond, H_p, W_p, L_pad_uncond, h_pos_uncond);
            cudaMemcpyAsync(ws_uncond.d_pos_ids, h_pos_uncond.data(),
                            h_pos_uncond.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            precompute_rope3d_tables_f32(
                ws_uncond.d_pos_ids, ws_uncond.d_rope_cos, ws_uncond.d_rope_sin, L_pad_uncond, config_.head_dim,
                config_.axes_dims_rope[0], config_.axes_dims_rope[1], config_.axes_dims_rope[2],
                config_.rope_theta, stream);
        }
    }

    // Resolve effective FlowMatch shift mu
    float eff_mu = config_.turbo_mu;
    if (cfg.mu >= 0.0f) {
        eff_mu = cfg.mu;
    } else if (cfg.num_steps <= 12) {
        eff_mu = config_.turbo_mu;
    } else {
        eff_mu = compute_dynamic_mu(L_img);
    }

    FlowMatchEulerScheduler sched(eff_mu);
    const std::vector<float> sigmas = sched.build_sigmas(cfg.num_steps);
    std::vector<float> dts(static_cast<size_t>(cfg.num_steps));
    for (int s = 0; s < cfg.num_steps; ++s) {
        dts[s] = sigmas[s + 1] - sigmas[s];
    }

    int start_step = 0;
    if (cfg.denoise < 0.9999f) {
        const float d = std::clamp(cfg.denoise, 0.0f, 1.0f);
        const int eff_steps = std::clamp(static_cast<int>(std::lround(cfg.num_steps * d)), 1, cfg.num_steps);
        start_step = cfg.num_steps - eff_steps;
    }
    const int run_steps = cfg.num_steps - start_step;

    // Automatically disable CUDA Graph capture when streaming blocks across multi-stream events
    const bool effective_use_graph = cfg.use_cuda_graph && is_all_resident();

    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> dma_events;
    const bool record_dma = (timings_out != nullptr) && (num_streamed_blocks() > 0);
    if (record_dma) {
        const size_t passes = static_cast<size_t>(run_steps) * (use_cfg ? 2ULL : 1ULL);
        dma_events.reserve(passes * static_cast<size_t>(num_streamed_blocks()));
    }
    auto* dma_events_ptr = record_dma ? &dma_events : nullptr;

    StreamPassState stream_state{};
    auto emit_full_step = [&](int step_idx) -> bool {
        const bool more_steps = (step_idx + 1 < cfg.num_steps);
        if (!use_cfg) {
            return emit_step_kernels(
                d_latent_f32, d_cached_ctx, nullptr,
                L_txt, H_lat, W_lat, L_img, L_total_cond, L_pad_cond,
                cfg.fp4_mode, /*apply_euler_inplace=*/true,
                ws_cond, stream, err_out, cfg.use_fp8_attn, dma_events_ptr,
                more_steps, &stream_state);
        }
        if (!emit_step_kernels(
                d_latent_f32, d_cached_ctx, d_vel_cond,
                L_txt, H_lat, W_lat, L_img, L_total_cond, L_pad_cond,
                cfg.fp4_mode, /*apply_euler_inplace=*/false,
                ws_cond, stream, err_out, cfg.use_fp8_attn, dma_events_ptr,
                /*has_next_pass=*/true, &stream_state)) {
            return false;
        }
        if (!emit_step_kernels(
                d_latent_f32, d_cached_uncond_ctx, d_vel_uncond,
                L_uncond, H_lat, W_lat, L_img, L_total_uncond, L_pad_uncond,
                cfg.fp4_mode, /*apply_euler_inplace=*/false,
                ws_uncond, stream, err_out, cfg.use_fp8_attn, dma_events_ptr,
                more_steps, &stream_state)) {
            return false;
        }
        cfg_euler_step_f32(d_latent_f32, d_vel_cond, d_vel_uncond,
                           latent_numel, cfg.guidance_scale, ws_cond.d_dt, stream);
        return true;
    };

    cudaEvent_t ev_all0 = nullptr, ev_s0_end = nullptr, ev_graph0 = nullptr, ev_all1 = nullptr;
    cudaEventCreate(&ev_all0);
    cudaEventCreate(&ev_s0_end);
    cudaEventCreate(&ev_graph0);
    cudaEventCreate(&ev_all1);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool graph_ready = false;
    bool ok = true;

    cudaEventRecord(ev_all0, stream);

    for (int s = start_step; s < cfg.num_steps; ++s) {
        cudaMemcpyAsync(ws_cond.d_t,  &sigmas[s], sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(ws_cond.d_dt, &dts[s],    sizeof(float), cudaMemcpyHostToDevice, stream);

        if (s == start_step || !effective_use_graph) {
            if (!emit_full_step(s)) {
                ok = false;
                break;
            }
            if (s == start_step) cudaEventRecord(ev_s0_end, stream);
        } else {
            if (!graph_ready) {
                cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
                if (ce != cudaSuccess) {
                    if (err_out) *err_out = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
                    ok = false;
                    break;
                }
                const bool ok_cap = emit_full_step(s);
                cudaError_t ce_end = cudaStreamEndCapture(stream, &graph);
                if (!ok_cap || ce_end != cudaSuccess || !graph) {
                    if (err_out && err_out->empty()) {
                        *err_out = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce_end);
                    }
                    ok = false;
                    break;
                }
                cudaError_t ce_inst = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
                if (ce_inst != cudaSuccess) {
                    if (err_out) *err_out = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce_inst);
                    ok = false;
                    break;
                }
                graph_ready = true;
                cudaEventRecord(ev_graph0, stream);
            }
            cudaError_t ce_launch = cudaGraphLaunch(graph_exec, stream);
            if (ce_launch != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce_launch);
                ok = false;
                break;
            }
        }
        if (cfg.d_inpaint_z0 && cfg.d_inpaint_noise && cfg.d_inpaint_mask) {
            inpaint_blend_latent_f32(
                d_latent_f32, cfg.d_inpaint_z0, cfg.d_inpaint_noise, cfg.d_inpaint_mask,
                config_.vae_latent_channels, H_lat, W_lat, sigmas[s + 1], stream);
        }
        if (step_progress_fn_) {
            cudaStreamSynchronize(stream);
            step_progress_fn_(s - start_step + 1, run_steps, step_progress_user_);
        }
    }

    if (ok) {
        cudaEventRecord(ev_all1, stream);
        cudaEventSynchronize(ev_all1);
        if (num_streamed_blocks() > 0) {
            streamer_.sync_copy_stream();
            if (use_pinned_ring_) pinned_ring_.reset_sequence();
        }

        if (timings_out) {
            float total_ms = 0.0f, s0_ms = 0.0f, gr_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, ev_all0, ev_all1);
            cudaEventElapsedTime(&s0_ms, ev_all0, ev_s0_end);
            timings_out->num_steps = run_steps;
            timings_out->step0_ms = s0_ms;
            timings_out->total_steps_ms = total_ms;
            timings_out->avg_step_ms = total_ms / std::max(1, run_steps);
            if (graph_ready && run_steps > 1) {
                cudaEventElapsedTime(&gr_ms, ev_graph0, ev_all1);
                timings_out->graph_step_ms = gr_ms / static_cast<double>(run_steps - 1);
            } else if (run_steps > 1) {
                timings_out->graph_step_ms = std::max(0.0, static_cast<double>(total_ms - s0_ms)) /
                                             static_cast<double>(run_steps - 1);
            } else {
                timings_out->graph_step_ms = timings_out->avg_step_ms;
            }
            timings_out->weight_vram_bytes = loaded_vram_bytes();
            timings_out->peak_arena_bytes = arena_.peak_used();
            timings_out->num_resident_blocks = num_resident_blocks_;
            timings_out->num_streamed_blocks = num_streamed_blocks();
            timings_out->pinned_host_bytes = pinned_host_bytes();

            const size_t passes = static_cast<size_t>(run_steps) * (use_cfg ? 2ULL : 1ULL);
            timings_out->streamed_h2d_bytes =
                passes * static_cast<size_t>(num_streamed_blocks()) * block_blob_layout_.total_bytes;

            double dma_ms_sum = 0.0;
            for (const auto& ev_pair : dma_events) {
                float dms = 0.0f;
                if (cudaEventElapsedTime(&dms, ev_pair.first, ev_pair.second) == cudaSuccess) {
                    dma_ms_sum += static_cast<double>(dms);
                }
            }
            timings_out->streamed_h2d_ms = dma_ms_sum;
            timings_out->effective_mu = eff_mu;
            timings_out->guidance_scale = use_cfg ? cfg.guidance_scale : 0.0f;
        }
    } else if (num_streamed_blocks() > 0) {
        streamer_.sync_copy_stream();
        if (use_pinned_ring_) pinned_ring_.reset_sequence();
    }

    for (auto& ev_pair : dma_events) {
        if (ev_pair.first)  cudaEventDestroy(ev_pair.first);
        if (ev_pair.second) cudaEventDestroy(ev_pair.second);
    }
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cudaEventDestroy(ev_all0);
    cudaEventDestroy(ev_s0_end);
    cudaEventDestroy(ev_graph0);
    cudaEventDestroy(ev_all1);
    if (own_stream) cudaStreamDestroy(stream);
    return ok;
}

bool Krea2DitEngine::sample_turbo(
    float* d_latent_f32,
    const __nv_bfloat16* d_cached_ctx,
    int L_txt,
    int H_lat,
    int W_lat,
    int num_steps,
    Fp4Mode fp4_mode,
    bool use_cuda_graph,
    SampleTimings* timings_out,
    cudaStream_t stream,
    std::string* err_out,
    bool use_fp8_attn,
    const __nv_bfloat16* d_cached_uncond_ctx,
    int L_uncond,
    float guidance_scale,
    float mu) {
    SampleConfig cfg;
    cfg.num_steps = num_steps;
    cfg.fp4_mode = fp4_mode;
    cfg.use_cuda_graph = use_cuda_graph;
    cfg.use_fp8_attn = use_fp8_attn;
    cfg.guidance_scale = guidance_scale;
    cfg.mu = mu;
    return sample(d_latent_f32, d_cached_ctx, L_txt, H_lat, W_lat, cfg,
                  d_cached_uncond_ctx, L_uncond, timings_out, stream, err_out);
}

ResidencyPlan Krea2DitEngine::compute_residency_plan(
    const WddmVramBudget& budget,
    QuantFormat fmt,
    int image_height,
    int image_width,
    int txt_tokens) const noexcept {
    const int latent_h = image_height / 8;
    const int latent_w = image_width / 8;
    const size_t total_model = estimate_total_model_bytes(fmt);
    const size_t single_block = estimate_single_block_bytes(fmt);
    const auto txt_blk = make_block_desc("txt", 0, config_.text_hidden_dim, config_.text_hidden_dim,
                                         config_.txtfusion_ffn_hidden, false, fmt);
    const size_t txt_blocks = txt_blk.estimated_bytes() *
                              static_cast<size_t>(config_.txtfusion_layerwise_blocks + config_.txtfusion_refiner_blocks);
    const size_t fixed_resident = resident_.total_bytes() + txt_blocks;
    const size_t arena_bytes = estimate_activation_arena_bytes(latent_h, latent_w, txt_tokens);
    const size_t cublas_ws = CublasLtEngine::kDefaultWorkspaceBytes;
    return budget.plan_residency(total_model, single_block, fixed_resident, arena_bytes, cublas_ws, config_.num_layers);
}

std::string Krea2DitEngine::describe_plan(const ResidencyPlan& plan, QuantFormat fmt) const {
    auto to_gib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    auto to_mib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "Krea-2 DiT Plan [" << quant_format_name(fmt) << "]:\n"
        << "  Architecture : " << config_.num_layers << "L, H=" << config_.hidden_size
        << ", GQA=" << config_.num_attention_heads << "Q/" << config_.num_kv_heads << "KV (d=" << config_.head_dim
        << "), SwiGLU=" << config_.ffn_hidden_size
        << " + txtfusion(2L+2R, d=" << config_.text_hidden_dim << ")\n"
        << "  Block Weight : " << to_mib(estimate_single_block_bytes(fmt)) << " MiB/block, Total="
        << to_gib(estimate_total_model_bytes(fmt)) << " GiB\n"
        << "  Residency    : " << residency_mode_name(plan.mode)
        << " [" << plan.num_resident_blocks << "/" << config_.num_layers << " VRAM + "
        << plan.num_streamed_blocks << "/" << config_.num_layers << " Pinned]"
        << " (projected VRAM=" << to_gib(plan.projected_vram_bytes) << " GiB / usable="
        << to_gib(plan.usable_vram_bytes) << " GiB, pinned host="
        << to_gib(plan.pinned_host_bytes) << " GiB)\n";
    return oss.str();
}

} // namespace fk
