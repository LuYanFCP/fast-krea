#include "fk/cuda_ops.cuh"
#include "fk/krea2_dit.h"
#include "fk/memory.h"
#include "fk/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }

double compute_cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---------------------------------------------------------------------------
// Test 1: Zero-dependency mmap Safetensors Reader & Writer
// ---------------------------------------------------------------------------
bool test_safetensors() {
    std::cout << "\n=== [Test 1] Safetensors mmap Reader & JSON Parser ===\n";

    std::vector<uint16_t> bf16_buf(64);
    for (size_t i = 0; i < bf16_buf.size(); ++i) bf16_buf[i] = static_cast<uint16_t>(0x3F80 + i);
    std::vector<uint8_t> fp4_buf(128);
    for (size_t i = 0; i < fp4_buf.size(); ++i) fp4_buf[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    std::vector<uint8_t> scale_buf(16);
    for (size_t i = 0; i < scale_buf.size(); ++i) scale_buf[i] = static_cast<uint8_t>(0x38 + i);

    std::vector<fk::TensorWriteSpec> specs = {
        {"blocks.0.attn.q_norm.weight", fk::DType::BF16, {64}, bf16_buf.data(), bf16_buf.size() * 2},
        {"blocks.0.attn.q_proj.weight", fk::DType::U8, {16, 16}, fp4_buf.data(), fp4_buf.size()},
        {"blocks.0.attn.q_proj.weight_scale", fk::DType::F8_E4M3, {16, 1}, scale_buf.data(), scale_buf.size()},
    };
    std::unordered_map<std::string, std::string> meta = {
        {"format", "pt"},
        {"quantization", "nvfp4_vec16_ue4m3"},
    };

    const std::string path = "test_synth_krea2.safetensors";
    std::string err;
    CHECK_TRUE(fk::write_safetensors(path, specs, meta, &err), "write_safetensors failed: " + err);

    fk::SafetensorsFile sf;
    CHECK_TRUE(sf.open(path, &err), "SafetensorsFile::open failed: " + err);
    std::cout << sf.inspect_summary();

    CHECK_TRUE(sf.tensors().size() == 3, "Expected 3 tensors");
    CHECK_TRUE(sf.metadata().at("quantization") == "nvfp4_vec16_ue4m3", "Metadata mismatch");

    const auto* t_q = sf.find("blocks.0.attn.q_proj.weight");
    CHECK_TRUE(t_q != nullptr, "Missing q_proj.weight");
    CHECK_TRUE(t_q->dtype == fk::DType::U8 && t_q->shape.size() == 2 && t_q->shape[0] == 16 && t_q->shape[1] == 16,
               "q_proj.weight shape/dtype mismatch");
    const uint8_t* ptr = sf.data_ptr(*t_q);
    CHECK_TRUE(std::memcmp(ptr, fp4_buf.data(), fp4_buf.size()) == 0, "Raw payload mismatch for U8 tensor");

    const auto* t_s = sf.find("blocks.0.attn.q_proj.weight_scale");
    CHECK_TRUE(t_s != nullptr && t_s->dtype == fk::DType::F8_E4M3, "F8_E4M3 dtype mismatch");
    CHECK_TRUE(std::memcmp(sf.data_ptr(*t_s), scale_buf.data(), scale_buf.size()) == 0, "Raw payload mismatch for F8_E4M3");

    sf.close();
    std::remove(path.c_str());
    std::cout << "[PASS] Safetensors mmap reader verified.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 2: WDDM VRAM Budget + VramArena + Async Double-Buffer Weight Streamer
// ---------------------------------------------------------------------------
__global__ void block_checksum_kernel(const uint32_t* data, size_t count, uint64_t* out_sum) {
    uint64_t local = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        local += data[i];
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(out_sum), static_cast<unsigned long long>(local));
}

bool test_memory_and_streamer() {
    std::cout << "\n=== [Test 2] WDDM VRAM Budget, VramArena & Async Double-Buffer Streamer ===\n";

    fk::WddmVramBudget budget;
    std::cout << "  " << budget.summary() << "\n";
    CHECK_TRUE(budget.total_bytes() > 0 && budget.usable_bytes() > 0, "VRAM query failed");
    CHECK_TRUE(budget.usable_bytes() <= budget.total_bytes() - budget.safety_margin_bytes(),
               "WDDM safety margin not enforced");

    // VramArena test
    fk::VramArena arena;
    std::string err;
    CHECK_TRUE(arena.init(64ULL * 1024ULL * 1024ULL, &budget, &err), "VramArena init failed: " + err);
    {
        fk::VramArena::Scope scope(arena);
        void* p1 = arena.allocate(1000, 256);
        void* p2 = arena.allocate(4096, 256);
        CHECK_TRUE((reinterpret_cast<uintptr_t>(p1) % 256) == 0, "p1 not 256B aligned");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(p2) % 256) == 0, "p2 not 256B aligned");
        CHECK_TRUE(arena.used() >= 5120, "Arena offset mismatch");
    }
    CHECK_TRUE(arena.used() == 0, "Arena Scope did not restore offset");
    CHECK_TRUE(arena.peak_used() >= 5120, "Arena peak watermark not recorded");

    // AsyncWeightStreamer double-buffer overlap test: 8 blocks x 16 MiB
    constexpr int kNumBlocks = 8;
    constexpr size_t kBlockBytes = 16ULL * 1024ULL * 1024ULL;
    constexpr size_t kBlockU32 = kBlockBytes / sizeof(uint32_t);

    fk::PinnedHostBuffer host_blocks;
    CHECK_TRUE(host_blocks.allocate(kBlockBytes * kNumBlocks, &err), "PinnedHostBuffer failed: " + err);

    std::vector<uint64_t> expected_sums(kNumBlocks, 0);
    for (int b = 0; b < kNumBlocks; ++b) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(host_blocks.data() + b * kBlockBytes);
        uint64_t sum = 0;
        for (size_t i = 0; i < kBlockU32; ++i) {
            uint32_t v = static_cast<uint32_t>((b + 1) * 131 + (i & 0x3FF));
            dst[i] = v;
            sum += v;
        }
        expected_sums[b] = sum;
    }

    fk::AsyncWeightStreamer streamer;
    CHECK_TRUE(streamer.init(kBlockBytes, &budget, &err), "AsyncWeightStreamer init failed: " + err);

    cudaStream_t compute_stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));

    uint64_t* d_sums = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sums, kNumBlocks * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_sums, 0, kNumBlocks * sizeof(uint64_t)));

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0, compute_stream));

    // Prime slot 0 with block 0
    CHECK_TRUE(streamer.prefetch_async(0, host_blocks.data(), kBlockBytes, &err), err);

    for (int b = 0; b < kNumBlocks; ++b) {
        int cur_slot = b & 1;
        int nxt_slot = (b + 1) & 1;

        // Overlap: prefetch block b+1 into alternate slot while compute_stream consumes block b
        if (b + 1 < kNumBlocks) {
            CHECK_TRUE(streamer.prefetch_async(
                nxt_slot, host_blocks.data() + (b + 1) * kBlockBytes, kBlockBytes, &err), err);
        }

        void* d_blk = streamer.acquire_for_compute(cur_slot, compute_stream);
        block_checksum_kernel<<<256, 256, 0, compute_stream>>>(
            static_cast<const uint32_t*>(d_blk), kBlockU32, d_sums + b);
        streamer.release_after_compute(cur_slot, compute_stream);
    }

    CHECK_CUDA(cudaEventRecord(t1, compute_stream));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    double gb_s = (static_cast<double>(kNumBlocks * kBlockBytes) / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
    std::cout << "  Streamed " << (kNumBlocks * kBlockBytes / (1024 * 1024))
              << " MiB (double-buffered) in " << ms << " ms -> " << gb_s << " GiB/s\n";

    std::vector<uint64_t> gpu_sums(kNumBlocks);
    CHECK_CUDA(cudaMemcpy(gpu_sums.data(), d_sums, kNumBlocks * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    for (int b = 0; b < kNumBlocks; ++b) {
        CHECK_TRUE(gpu_sums[b] == expected_sums[b], "Streamed block checksum mismatch at block " + std::to_string(b));
    }

    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    CHECK_CUDA(cudaFree(d_sums));
    CHECK_CUDA(cudaStreamDestroy(compute_stream));
    streamer.destroy();
    arena.destroy();
    CHECK_TRUE(budget.tracked_allocated_bytes() == 0, "VRAM budget leak after destroy");

    std::cout << "[PASS] WDDM VRAM Budget, VramArena, and AsyncWeightStreamer verified.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 3: Fused Krea-2 CUDA Kernels Numerical Accuracy vs CPU FP64
// ---------------------------------------------------------------------------
bool test_fused_kernels() {
    std::cout << "\n=== [Test 3] Fused Krea-2 CUDA Kernels vs CPU FP64 ===\n";
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 3A: fused_rmsnorm_adaln_bf16 (Krea-2 hidden_size = 6144)
    {
        const int rows = 32;
        const int H = 6144;
        const float eps = 1e-6f;
        std::vector<__nv_bfloat16> h_x(rows * H), h_w(H), h_sc(H), h_sh(H), h_out(rows * H);
        for (auto& v : h_x) v = f32_to_bf16(dist(rng));
        for (auto& v : h_w) v = f32_to_bf16(0.5f + 0.25f * dist(rng));
        for (auto& v : h_sc) v = f32_to_bf16(0.1f * dist(rng));
        for (auto& v : h_sh) v = f32_to_bf16(0.1f * dist(rng));

        __nv_bfloat16 *d_x, *d_w, *d_sc, *d_sh, *d_out;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_sh, h_sh.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_out, h_out.size() * 2));

        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 2, cudaMemcpyHostToDevice));

        fk::fused_rmsnorm_adaln_bf16(d_x, d_w, d_sc, d_sh, d_out, rows, H, true, eps);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));

        double max_err = 0.0;
        std::vector<double> ref_v(rows * H), gpu_v(rows * H);
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int c = 0; c < H; ++c) {
                double x = bf16_to_f32(h_x[r * H + c]);
                sq += x * x;
            }
            double inv_rms = 1.0 / std::sqrt(sq / H + eps);
            for (int c = 0; c < H; ++c) {
                double ref = bf16_to_f32(h_x[r * H + c]) * inv_rms * bf16_to_f32(h_w[c]) *
                                 (1.0 + bf16_to_f32(h_sc[c])) +
                             bf16_to_f32(h_sh[c]);
                double got = bf16_to_f32(h_out[r * H + c]);
                ref_v[r * H + c] = ref;
                gpu_v[r * H + c] = got;
                max_err = std::max(max_err, std::abs(ref - got));
            }
        }
        double cos_sim = compute_cosine_sim(ref_v, gpu_v);
        std::cout << "  fused_rmsnorm_adaln_bf16 : max_err=" << max_err << ", cos_sim=" << cos_sim << "\n";
        CHECK_TRUE(max_err < 2e-2 && cos_sim > 0.9999, "RMSNorm+AdaLN accuracy failed");

        CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_sc)); CHECK_CUDA(cudaFree(d_sh)); CHECK_CUDA(cudaFree(d_out));
    }

    // 3B: fused_qk_norm_rope3d_bf16 (Krea-2: 48 Q heads, 12 KV heads, d=128, axes=(32,48,48))
    {
        const int T = 16;
        const int Hq = 48, Hkv = 12, D = 128;
        const int d0 = 32, d1 = 48, d2 = 48;
        const float theta = 1000.0f, eps = 1e-6f;

        std::vector<__nv_bfloat16> h_q(T * Hq * D), h_k(T * Hkv * D), h_qw(D), h_kw(D);
        for (auto& v : h_q) v = f32_to_bf16(dist(rng));
        for (auto& v : h_k) v = f32_to_bf16(dist(rng));
        for (auto& v : h_qw) v = f32_to_bf16(0.8f + 0.2f * dist(rng));
        for (auto& v : h_kw) v = f32_to_bf16(0.8f + 0.2f * dist(rng));

        std::vector<int32_t> h_pos(T * 3);
        for (int t = 0; t < T; ++t) {
            h_pos[t * 3 + 0] = (t < 4) ? t : 0;
            h_pos[t * 3 + 1] = t / 4;
            h_pos[t * 3 + 2] = t % 4;
        }

        // CPU FP64 reference
        auto ref_qk_rope = [&](const std::vector<__nv_bfloat16>& in, const std::vector<__nv_bfloat16>& w, int heads) {
            std::vector<double> out(in.size());
            for (int t = 0; t < T; ++t) {
                int p0 = h_pos[t * 3 + 0], p1 = h_pos[t * 3 + 1], p2 = h_pos[t * 3 + 2];
                for (int h = 0; h < heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * heads + h) * D;
                    double sq = 0.0;
                    for (int i = 0; i < D; ++i) {
                        double x = bf16_to_f32(in[base + i]);
                        sq += x * x;
                    }
                    double inv_rms = 1.0 / std::sqrt(sq / D + eps);
                    for (int pair = 0; pair < D / 2; ++pair) {
                        int axis_dim = d2, local_pair = pair - (d0 + d1) / 2, pos = p2;
                        if (pair < d0 / 2) { axis_dim = d0; local_pair = pair; pos = p0; }
                        else if (pair < (d0 + d1) / 2) { axis_dim = d1; local_pair = pair - d0 / 2; pos = p1; }
                        double x0 = bf16_to_f32(in[base + 2 * pair]) * inv_rms * bf16_to_f32(w[2 * pair]);
                        double x1 = bf16_to_f32(in[base + 2 * pair + 1]) * inv_rms * bf16_to_f32(w[2 * pair + 1]);
                        double freq = 1.0 / std::pow(static_cast<double>(theta), (2.0 * local_pair) / axis_dim);
                        double ang = pos * freq;
                        double c = std::cos(ang), s = std::sin(ang);
                        out[base + 2 * pair]     = x0 * c - x1 * s;
                        out[base + 2 * pair + 1] = x0 * s + x1 * c;
                    }
                }
            }
            return out;
        };
        std::vector<double> ref_q = ref_qk_rope(h_q, h_qw, Hq);
        std::vector<double> ref_k = ref_qk_rope(h_k, h_kw, Hkv);

        __nv_bfloat16 *d_q, *d_k, *d_qw, *d_kw;
        int32_t* d_pos;
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_qw, h_qw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_kw, h_kw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));

        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        fk::fused_qk_norm_rope3d_bf16(d_q, d_k, d_qw, d_kw, d_pos, T, Hq, Hkv, D, d0, d1, d2, theta, eps, true);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> out_q(h_q.size()), out_k(h_k.size());
        CHECK_CUDA(cudaMemcpy(out_q.data(), d_q, out_q.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_k.data(), d_k, out_k.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<double> gpu_q(out_q.size()), gpu_k(out_k.size());
        double max_q_err = 0.0, max_k_err = 0.0;
        for (size_t i = 0; i < out_q.size(); ++i) {
            gpu_q[i] = bf16_to_f32(out_q[i]);
            max_q_err = std::max(max_q_err, std::abs(gpu_q[i] - ref_q[i]));
        }
        for (size_t i = 0; i < out_k.size(); ++i) {
            gpu_k[i] = bf16_to_f32(out_k[i]);
            max_k_err = std::max(max_k_err, std::abs(gpu_k[i] - ref_k[i]));
        }
        double cos_q = compute_cosine_sim(ref_q, gpu_q);
        double cos_k = compute_cosine_sim(ref_k, gpu_k);
        std::cout << "  fused_qk_norm_rope3d_bf16: Q max_err=" << max_q_err << " (cos=" << cos_q
                  << "), K max_err=" << max_k_err << " (cos=" << cos_k << ")\n";
        CHECK_TRUE(max_q_err < 3e-2 && cos_q > 0.9999, "QK-Norm+RoPE3D Q failed");
        CHECK_TRUE(max_k_err < 3e-2 && cos_k > 0.9999, "QK-Norm+RoPE3D K failed");

        CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_qw)); CHECK_CUDA(cudaFree(d_kw)); CHECK_CUDA(cudaFree(d_pos));
    }

    // 3C: SwiGLU, Sigmoid Gate, and Gated Residual
    {
        const int rows = 16, H = 1024;
        const size_t N = static_cast<size_t>(rows) * H;
        std::vector<__nv_bfloat16> h_a(N), h_b(N), h_res(N), h_gate_bc(H), h_out(N);
        for (size_t i = 0; i < N; ++i) {
            h_a[i] = f32_to_bf16(dist(rng));
            h_b[i] = f32_to_bf16(dist(rng));
            h_res[i] = f32_to_bf16(dist(rng));
        }
        for (int c = 0; c < H; ++c) h_gate_bc[c] = f32_to_bf16(0.5f * dist(rng));

        __nv_bfloat16 *d_a, *d_b, *d_res, *d_g, *d_out;
        CHECK_CUDA(cudaMalloc(&d_a, N * 2));
        CHECK_CUDA(cudaMalloc(&d_b, N * 2));
        CHECK_CUDA(cudaMalloc(&d_res, N * 2));
        CHECK_CUDA(cudaMalloc(&d_g, H * 2));
        CHECK_CUDA(cudaMalloc(&d_out, N * 2));

        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), N * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), N * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), N * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_g, h_gate_bc.data(), H * 2, cudaMemcpyHostToDevice));

        // SwiGLU
        fk::fused_swiglu_bf16(d_a, d_b, d_out, N);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, N * 2, cudaMemcpyDeviceToHost));
        double max_swiglu = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double g = bf16_to_f32(h_a[i]), u = bf16_to_f32(h_b[i]);
            double ref = (g / (1.0 + std::exp(-g))) * u;
            max_swiglu = std::max(max_swiglu, std::abs(ref - bf16_to_f32(h_out[i])));
        }

        // Sigmoid Gate
        fk::fused_sigmoid_gate_bf16(d_a, d_b, d_out, N);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, N * 2, cudaMemcpyDeviceToHost));
        double max_sig = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double g = bf16_to_f32(h_a[i]), x = bf16_to_f32(h_b[i]);
            double ref = (1.0 / (1.0 + std::exp(-g))) * x;
            max_sig = std::max(max_sig, std::abs(ref - bf16_to_f32(h_out[i])));
        }

        // Gated Residual
        fk::fused_gated_residual_bf16(d_res, d_g, d_b, d_out, rows, H, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, N * 2, cudaMemcpyDeviceToHost));
        double max_gres = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double ref = bf16_to_f32(h_res[i]) + bf16_to_f32(h_gate_bc[i % H]) * bf16_to_f32(h_b[i]);
            max_gres = std::max(max_gres, std::abs(ref - bf16_to_f32(h_out[i])));
        }

        std::cout << "  fused_swiglu_bf16        : max_err=" << max_swiglu << "\n";
        std::cout << "  fused_sigmoid_gate_bf16  : max_err=" << max_sig << "\n";
        std::cout << "  fused_gated_residual_bf16: max_err=" << max_gres << "\n";
        CHECK_TRUE(max_swiglu < 5e-2 && max_sig < 2e-2 && max_gres < 5e-2, "Elementwise fused kernels failed");

        CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_b));
        CHECK_CUDA(cudaFree(d_res)); CHECK_CUDA(cudaFree(d_g)); CHECK_CUDA(cudaFree(d_out));
    }

    // 3D: Verify Precomputed 3D-RoPE + Fused NVFP4 Quantization Kernels vs Unfused Reference
    {
        // (1) Precomputed RoPE tables vs on-the-fly QK-Norm+RoPE
        const int T = 64, Hq = 48, Hkv = 12, D = 128;
        const int d0 = 32, d1 = 48, d2 = 48;
        const float theta = 1000.0f, eps = 1e-5f;
        std::vector<__nv_bfloat16> h_q(T * Hq * D), h_k(T * Hkv * D), h_qw(D), h_kw(D);
        for (auto& v : h_q) v = f32_to_bf16(dist(rng));
        for (auto& v : h_k) v = f32_to_bf16(dist(rng));
        for (auto& v : h_qw) v = f32_to_bf16(0.2f * dist(rng));
        for (auto& v : h_kw) v = f32_to_bf16(0.2f * dist(rng));
        std::vector<int32_t> h_pos(T * 3);
        for (int t = 0; t < T; ++t) {
            h_pos[t * 3 + 0] = (t < 8) ? 0 : 0;
            h_pos[t * 3 + 1] = t / 8;
            h_pos[t * 3 + 2] = t % 8;
        }
        __nv_bfloat16 *d_q1, *d_k1, *d_q2, *d_k2, *d_qw, *d_kw;
        int32_t* d_pos;
        float *d_cos, *d_sin;
        CHECK_CUDA(cudaMalloc(&d_q1, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_k1, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_q2, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_k2, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_qw, h_qw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_kw, h_kw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_cos, static_cast<size_t>(T) * (D / 2) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sin, static_cast<size_t>(T) * (D / 2) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_q1, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k1, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q2, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k2, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        fk::precompute_rope3d_tables_f32(d_pos, d_cos, d_sin, T, D, d0, d1, d2, theta);
        fk::fused_qk_norm_rope3d_bf16(d_q1, d_k1, d_qw, d_kw, d_pos, T, Hq, Hkv, D, d0, d1, d2, theta, eps, true, nullptr, true);
        fk::fused_qk_norm_rope3d_bf16(d_q2, d_k2, d_qw, d_kw, d_pos, T, Hq, Hkv, D, d0, d1, d2, theta, eps, true, nullptr, true, d_cos, d_sin);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> oq1(h_q.size()), oq2(h_q.size()), ok1(h_k.size()), ok2(h_k.size());
        CHECK_CUDA(cudaMemcpy(oq1.data(), d_q1, oq1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(oq2.data(), d_q2, oq2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ok1.data(), d_k1, ok1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ok2.data(), d_k2, ok2.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> vq1(oq1.size()), vq2(oq2.size()), vk1(ok1.size()), vk2(ok2.size());
        for (size_t i = 0; i < oq1.size(); ++i) { vq1[i] = bf16_to_f32(oq1[i]); vq2[i] = bf16_to_f32(oq2[i]); }
        for (size_t i = 0; i < ok1.size(); ++i) { vk1[i] = bf16_to_f32(ok1[i]); vk2[i] = bf16_to_f32(ok2[i]); }
        double cos_q = compute_cosine_sim(vq1, vq2), cos_k = compute_cosine_sim(vk1, vk2);
        std::cout << "  precomputed_rope3d_qk    : Q cos=" << cos_q << ", K cos=" << cos_k << "\n";
        CHECK_TRUE(cos_q > 0.99999 && cos_k > 0.99999, "Precomputed RoPE diverged from on-the-fly!");

        CHECK_CUDA(cudaFree(d_q1)); CHECK_CUDA(cudaFree(d_k1));
        CHECK_CUDA(cudaFree(d_q2)); CHECK_CUDA(cudaFree(d_k2));
        CHECK_CUDA(cudaFree(d_qw)); CHECK_CUDA(cudaFree(d_kw));
        CHECK_CUDA(cudaFree(d_pos)); CHECK_CUDA(cudaFree(d_cos)); CHECK_CUDA(cudaFree(d_sin));

        // Helper to compare two NVFP4 (fp4, swizzled_sf) buffers by dequantizing both to BF16
        auto compare_nvfp4_outputs = [&](const char* name, int rows, int k, float gs,
                                         const uint8_t* d_fp4_ref, const uint8_t* d_sf_ref,
                                         const uint8_t* d_fp4_got, const uint8_t* d_sf_got) -> bool {
            const size_t elems = static_cast<size_t>(rows) * k;
            __nv_bfloat16 *d_r, *d_g;
            CHECK_CUDA(cudaMalloc(&d_r, elems * 2));
            CHECK_CUDA(cudaMalloc(&d_g, elems * 2));
            fk::dequant_nvfp4_to_bf16_gpu(d_fp4_ref, d_sf_ref, gs, d_r, rows, k, nullptr, true);
            fk::dequant_nvfp4_to_bf16_gpu(d_fp4_got, d_sf_got, gs, d_g, rows, k, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hr(elems), hg(elems);
            CHECK_CUDA(cudaMemcpy(hr.data(), d_r, elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hg.data(), d_g, elems * 2, cudaMemcpyDeviceToHost));
            std::vector<double> vr(elems), vg(elems);
            for (size_t i = 0; i < elems; ++i) { vr[i] = bf16_to_f32(hr[i]); vg[i] = bf16_to_f32(hg[i]); }
            double cos_sim = compute_cosine_sim(vr, vg);
            std::cout << "  " << name << " : cos_sim=" << cos_sim << " (vs unfused NVFP4)\n";
            CHECK_CUDA(cudaFree(d_r)); CHECK_CUDA(cudaFree(d_g));
            // Fused kernel quantizes directly from FP32 (avoiding BF16 intermediate truncation),
            // so ~0.5-1% of values near E2M1 bin boundaries round to adjacent bin -> expected cos_sim > 0.999.
            CHECK_TRUE(cos_sim > 0.999, std::string(name) + " diverged from unfused NVFP4!");
            return true;
        };

        // (2) fused_rmsnorm_adaln_quant_nvfp4 (Krea-2 H=6144)
        {
            const int rows = 256, H = 6144;
            const float gs = 0.25f;
            std::vector<__nv_bfloat16> hx(rows * H), hw(H), hsc(H), hsh(H);
            for (auto& v : hx) v = f32_to_bf16(dist(rng));
            for (auto& v : hw) v = f32_to_bf16(0.2f * dist(rng));
            for (auto& v : hsc) v = f32_to_bf16(0.1f * dist(rng));
            for (auto& v : hsh) v = f32_to_bf16(0.1f * dist(rng));
            __nv_bfloat16 *dx, *dw, *dsc, *dsh, *dh;
            uint8_t *fp4_ref, *sf_ref, *fp4_got, *sf_got;
            CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
            CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
            CHECK_CUDA(cudaMalloc(&dsc, hsc.size() * 2));
            CHECK_CUDA(cudaMalloc(&dsh, hsh.size() * 2));
            CHECK_CUDA(cudaMalloc(&dh, hx.size() * 2));
            CHECK_CUDA(cudaMalloc(&fp4_ref, static_cast<size_t>(rows) * (H / 2)));
            CHECK_CUDA(cudaMalloc(&fp4_got, static_cast<size_t>(rows) * (H / 2)));
            CHECK_CUDA(cudaMalloc(&sf_ref, fk::nvfp4_swizzled_scale_size(rows, H)));
            CHECK_CUDA(cudaMalloc(&sf_got, fk::nvfp4_swizzled_scale_size(rows, H)));
            CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice));

            fk::fused_rmsnorm_adaln_bf16(dx, dw, dsc, dsh, dh, rows, H, true, 1e-5f, nullptr, true);
            fk::quantize_bf16_to_nvfp4_vec16(dh, fp4_ref, sf_ref, rows, H, gs);
            fk::fused_rmsnorm_adaln_quant_nvfp4(dx, dw, dsc, dsh, fp4_got, sf_got, rows, H, gs, true, 1e-5f, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            if (!compare_nvfp4_outputs("fused_rmsnorm_adaln_quant", rows, H, gs, fp4_ref, sf_ref, fp4_got, sf_got)) return false;

            CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dsc));
            CHECK_CUDA(cudaFree(dsh)); CHECK_CUDA(cudaFree(dh));
            CHECK_CUDA(cudaFree(fp4_ref)); CHECK_CUDA(cudaFree(fp4_got));
            CHECK_CUDA(cudaFree(sf_ref)); CHECK_CUDA(cudaFree(sf_got));
        }

        // (3) fused_sigmoid_gate_quant_nvfp4 (H=6144) & (4) fused_swiglu_quant_nvfp4 (I=16384)
        {
            const int rows = 128, I = 16384;
            const float gs = 0.25f;
            std::vector<__nv_bfloat16> ha(rows * I), hb(rows * I);
            for (auto& v : ha) v = f32_to_bf16(dist(rng));
            for (auto& v : hb) v = f32_to_bf16(dist(rng));
            __nv_bfloat16 *da, *db, *dtmp;
            uint8_t *fp4_ref, *sf_ref, *fp4_got, *sf_got;
            CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
            CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
            CHECK_CUDA(cudaMalloc(&dtmp, ha.size() * 2));
            CHECK_CUDA(cudaMalloc(&fp4_ref, static_cast<size_t>(rows) * (I / 2)));
            CHECK_CUDA(cudaMalloc(&fp4_got, static_cast<size_t>(rows) * (I / 2)));
            CHECK_CUDA(cudaMalloc(&sf_ref, fk::nvfp4_swizzled_scale_size(rows, I)));
            CHECK_CUDA(cudaMalloc(&sf_got, fk::nvfp4_swizzled_scale_size(rows, I)));
            CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));

            // Sigmoid gate -> NVFP4
            fk::fused_sigmoid_gate_bf16(da, db, dtmp, static_cast<size_t>(rows) * 6144);
            fk::quantize_bf16_to_nvfp4_vec16(dtmp, fp4_ref, sf_ref, rows, 6144, gs);
            fk::fused_sigmoid_gate_quant_nvfp4(da, db, fp4_got, sf_got, rows, 6144, gs);
            CHECK_CUDA(cudaDeviceSynchronize());
            if (!compare_nvfp4_outputs("fused_sigmoid_gate_quant ", rows, 6144, gs, fp4_ref, sf_ref, fp4_got, sf_got)) return false;

            // SwiGLU -> NVFP4
            fk::fused_swiglu_bf16(da, db, dtmp, static_cast<size_t>(rows) * I);
            fk::quantize_bf16_to_nvfp4_vec16(dtmp, fp4_ref, sf_ref, rows, I, gs);
            fk::fused_swiglu_quant_nvfp4(da, db, fp4_got, sf_got, rows, I, gs);
            CHECK_CUDA(cudaDeviceSynchronize());
            if (!compare_nvfp4_outputs("fused_swiglu_quant       ", rows, I, gs, fp4_ref, sf_ref, fp4_got, sf_got)) return false;

            CHECK_CUDA(cudaFree(da)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dtmp));
            CHECK_CUDA(cudaFree(fp4_ref)); CHECK_CUDA(cudaFree(fp4_got));
            CHECK_CUDA(cudaFree(sf_ref)); CHECK_CUDA(cudaFree(sf_got));
        }
    }

    std::cout << "[PASS] All fused Krea-2 CUDA kernels verified.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 4 & 5: cuBLASLt BF16 & Blackwell sm_120 NVFP4 GEMM Correctness + Bench
// ---------------------------------------------------------------------------
bool test_cublaslt_bf16_and_nvfp4() {
    std::cout << "\n=== [Test 4 & 5] cuBLASLt BF16 & Blackwell sm_120 NVFP4 GEMM ===\n";

    fk::CublasLtEngine lt;
    std::string err;
    CHECK_TRUE(lt.init(fk::CublasLtEngine::kDefaultWorkspaceBytes, &err), "CublasLtEngine init failed: " + err);

    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // --- 4A: BF16 Correctness ---
    {
        const int M = 128, N = 256, K = 256;
        std::vector<__nv_bfloat16> h_A(M * K), h_B(N * K), h_D(M * N);
        for (auto& v : h_A) v = f32_to_bf16(dist(rng));
        for (auto& v : h_B) v = f32_to_bf16(dist(rng));

        __nv_bfloat16 *d_A, *d_B, *d_D;
        CHECK_CUDA(cudaMalloc(&d_A, h_A.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_B, h_B.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_D, h_D.size() * 2));
        CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), h_B.size() * 2, cudaMemcpyHostToDevice));

        CHECK_TRUE(lt.gemm_bf16(M, N, K, d_A, d_B, d_D, 1.0f, 0.0f, nullptr, nullptr, &err), "gemm_bf16 failed: " + err);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_D.data(), d_D, h_D.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<double> ref(M * N), got(M * N);
        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_A[m * K + k])) *
                           static_cast<double>(bf16_to_f32(h_B[n * K + k]));
                }
                ref[m * N + n] = acc;
                got[m * N + n] = bf16_to_f32(h_D[m * N + n]);
                max_err = std::max(max_err, std::abs(acc - got[m * N + n]));
            }
        }
        double cos_sim = compute_cosine_sim(ref, got);
        std::cout << "  BF16 GEMM [128x256x256]     : max_err=" << max_err << ", cos_sim=" << cos_sim << "\n";
        CHECK_TRUE(cos_sim > 0.9999 && max_err < 0.25, "BF16 GEMM accuracy failed");

        CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_D));
    }

    // --- 5A: NVFP4 Exact Scale-Swizzle Verification ---
    // Uses exact representable E2M1 values and non-uniform exact UE4M3 block scales
    // across rows (>128) and K-blocks (>4) so ANY swizzle or nibble bug causes huge error!
    {
        const int M = 256, N = 256, K = 256;
        const int k_sf = K / 16;
        const float e2m1_vals[8] = {-2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f, 1.5f, 2.0f};
        const float scale_choices[6] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f};

        std::vector<uint8_t> h_A_fp4(M * (K / 2)), h_B_fp4(N * (K / 2));
        std::vector<uint8_t> h_A_sf_lin(M * k_sf), h_B_sf_lin(N * k_sf);
        std::vector<double> h_A_real(M * K), h_B_real(N * K);

        auto encode_e2m1_pair = [](float a, float b) -> uint8_t {
            __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
            return static_cast<uint8_t>(p);
        };
        auto encode_ue4m3 = [](float s) -> uint8_t {
            return static_cast<uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3) & 0x7Fu);
        };

        auto fill_exact = [&](int rows, std::vector<uint8_t>& fp4, std::vector<uint8_t>& sf_lin,
                              std::vector<double>& real_mat, uint32_t seed_off) {
            for (int r = 0; r < rows; ++r) {
                for (int kb = 0; kb < k_sf; ++kb) {
                    float sc = scale_choices[(r * 7 + kb * 13 + seed_off) % 6];
                    sf_lin[r * k_sf + kb] = encode_ue4m3(sc);
                    for (int j = 0; j < 8; ++j) {
                        int k0 = kb * 16 + 2 * j;
                        int k1 = k0 + 1;
                        float v0 = e2m1_vals[(r * 3 + k0 * 5 + seed_off) & 7];
                        float v1 = e2m1_vals[(r * 5 + k1 * 3 + seed_off) & 7];
                        fp4[r * (K / 2) + kb * 8 + j] = encode_e2m1_pair(v0, v1);
                        real_mat[r * K + k0] = static_cast<double>(v0) * sc;
                        real_mat[r * K + k1] = static_cast<double>(v1) * sc;
                    }
                }
            }
        };

        fill_exact(M, h_A_fp4, h_A_sf_lin, h_A_real, 1);
        fill_exact(N, h_B_fp4, h_B_sf_lin, h_B_real, 19);

        std::vector<uint8_t> h_A_sf_swiz(fk::nvfp4_swizzled_scale_size(M, K));
        std::vector<uint8_t> h_B_sf_swiz(fk::nvfp4_swizzled_scale_size(N, K));
        fk::swizzle_nvfp4_scales_host(h_A_sf_lin.data(), h_A_sf_swiz.data(), M, K);
        fk::swizzle_nvfp4_scales_host(h_B_sf_lin.data(), h_B_sf_swiz.data(), N, K);

        uint8_t *d_A_fp4, *d_B_fp4, *d_A_sf, *d_B_sf;
        __nv_bfloat16* d_D;
        CHECK_CUDA(cudaMalloc(&d_A_fp4, h_A_fp4.size()));
        CHECK_CUDA(cudaMalloc(&d_B_fp4, h_B_fp4.size()));
        CHECK_CUDA(cudaMalloc(&d_A_sf, h_A_sf_swiz.size()));
        CHECK_CUDA(cudaMalloc(&d_B_sf, h_B_sf_swiz.size()));
        CHECK_CUDA(cudaMalloc(&d_D, M * N * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemcpy(d_A_fp4, h_A_fp4.data(), h_A_fp4.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B_fp4, h_B_fp4.data(), h_B_fp4.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_A_sf, h_A_sf_swiz.data(), h_A_sf_swiz.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B_sf, h_B_sf_swiz.data(), h_B_sf_swiz.size(), cudaMemcpyHostToDevice));

        const float global_alpha = 0.25f;
        CHECK_TRUE(lt.gemm_nvfp4(M, N, K, d_A_fp4, d_A_sf, d_B_fp4, d_B_sf, d_D, global_alpha, 0.0f, nullptr, nullptr, &err),
                   "gemm_nvfp4 exact test failed: " + err);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_D(M * N);
        CHECK_CUDA(cudaMemcpy(h_D.data(), d_D, h_D.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<double> ref(M * N), got(M * N);
        double max_rel_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += h_A_real[m * K + k] * h_B_real[n * K + k];
                acc *= global_alpha;
                double g = bf16_to_f32(h_D[m * N + n]);
                ref[m * N + n] = acc;
                got[m * N + n] = g;
                double denom = std::max(1.0, std::abs(acc));
                max_rel_err = std::max(max_rel_err, std::abs(acc - g) / denom);
            }
        }
        double cos_sim = compute_cosine_sim(ref, got);
        std::cout << "  NVFP4 Exact Swizzle [256^3] : max_rel_err=" << max_rel_err << ", cos_sim=" << cos_sim << "\n";
        // BF16 output rounding is ~0.004 relative error; exact match proves swizzle + nibble + TN layout!
        CHECK_TRUE(max_rel_err < 1e-2 && cos_sim > 0.99999, "NVFP4 exact scale-swizzle verification FAILED");

        CHECK_CUDA(cudaFree(d_A_fp4)); CHECK_CUDA(cudaFree(d_B_fp4));
        CHECK_CUDA(cudaFree(d_A_sf));  CHECK_CUDA(cudaFree(d_B_sf));
        CHECK_CUDA(cudaFree(d_D));
    }

    // --- 5B: Dynamic GPU BF16 -> NVFP4 Activation Quantizer + NVFP4 GEMM ---
    {
        const int M = 256, N = 256, K = 512;
        std::vector<__nv_bfloat16> h_A(M * K), h_B(N * K), h_D(M * N);
        for (auto& v : h_A) v = f32_to_bf16(dist(rng));
        for (auto& v : h_B) v = f32_to_bf16(dist(rng));

        __nv_bfloat16 *d_A_bf16, *d_B_bf16, *d_D;
        uint8_t *d_A_fp4, *d_B_fp4, *d_A_sf, *d_B_sf;
        CHECK_CUDA(cudaMalloc(&d_A_bf16, h_A.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_B_bf16, h_B.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_D, h_D.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_A_fp4, M * (K / 2)));
        CHECK_CUDA(cudaMalloc(&d_B_fp4, N * (K / 2)));
        CHECK_CUDA(cudaMalloc(&d_A_sf, fk::nvfp4_swizzled_scale_size(M, K)));
        CHECK_CUDA(cudaMalloc(&d_B_sf, fk::nvfp4_swizzled_scale_size(N, K)));

        CHECK_CUDA(cudaMemcpy(d_A_bf16, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B_bf16, h_B.data(), h_B.size() * 2, cudaMemcpyHostToDevice));

        const float gs_a = 1.0f / 64.0f;
        const float gs_b = 1.0f / 64.0f;
        fk::quantize_bf16_to_nvfp4_vec16(d_A_bf16, d_A_fp4, d_A_sf, M, K, gs_a);
        fk::quantize_bf16_to_nvfp4_vec16(d_B_bf16, d_B_fp4, d_B_sf, N, K, gs_b);

        CHECK_TRUE(lt.gemm_nvfp4(M, N, K, d_A_fp4, d_A_sf, d_B_fp4, d_B_sf, d_D, gs_a * gs_b, 0.0f, nullptr, nullptr, &err),
                   "Dynamic NVFP4 GEMM failed: " + err);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_D.data(), d_D, h_D.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<double> ref(M * N), got(M * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_A[m * K + k])) *
                           static_cast<double>(bf16_to_f32(h_B[n * K + k]));
                }
                ref[m * N + n] = acc;
                got[m * N + n] = bf16_to_f32(h_D[m * N + n]);
            }
        }
        double cos_sim = compute_cosine_sim(ref, got);
        std::cout << "  Dynamic Quant NVFP4 [256x256x512]: cos_sim=" << cos_sim << " (vs FP64 BF16 ref)\n";
        CHECK_TRUE(cos_sim > 0.990, "Dynamic BF16->NVFP4 GEMM cosine similarity too low");

        CHECK_CUDA(cudaFree(d_A_bf16)); CHECK_CUDA(cudaFree(d_B_bf16)); CHECK_CUDA(cudaFree(d_D));
        CHECK_CUDA(cudaFree(d_A_fp4));  CHECK_CUDA(cudaFree(d_B_fp4));
        CHECK_CUDA(cudaFree(d_A_sf));   CHECK_CUDA(cudaFree(d_B_sf));
    }

    // --- 5C: RTX 5080 Throughput Benchmark at Krea-2 1024x1024 Shapes ---
    auto bench_shape = [&](int M, int N, int K, const char* label) -> bool {
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        constexpr int kWarmup = 5;
        constexpr int kIters = 25;

        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));

        // BF16 benchmark
        __nv_bfloat16 *d_A16, *d_B16, *d_D;
        CHECK_CUDA(cudaMalloc(&d_A16, static_cast<size_t>(M) * K * 2));
        CHECK_CUDA(cudaMalloc(&d_B16, static_cast<size_t>(N) * K * 2));
        CHECK_CUDA(cudaMalloc(&d_D,   static_cast<size_t>(M) * N * 2));
        CHECK_CUDA(cudaMemset(d_A16, 0x3F, static_cast<size_t>(M) * K * 2));
        CHECK_CUDA(cudaMemset(d_B16, 0x3F, static_cast<size_t>(N) * K * 2));

        for (int i = 0; i < kWarmup; ++i) {
            CHECK_TRUE(lt.gemm_bf16(M, N, K, d_A16, d_B16, d_D, 1.0f, 0.0f, nullptr, nullptr, &err), err);
        }
        CHECK_CUDA(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) {
            CHECK_TRUE(lt.gemm_bf16(M, N, K, d_A16, d_B16, d_D, 1.0f, 0.0f, nullptr, nullptr, &err), err);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float bf16_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&bf16_ms, e0, e1));
        bf16_ms /= kIters;
        double bf16_tflops = (flops / (bf16_ms * 1e-3)) / 1e12;

        CHECK_CUDA(cudaFree(d_A16));
        CHECK_CUDA(cudaFree(d_B16));

        // NVFP4 benchmark
        uint8_t *d_A4, *d_B4, *d_Asf, *d_Bsf;
        CHECK_CUDA(cudaMalloc(&d_A4, static_cast<size_t>(M) * (K / 2)));
        CHECK_CUDA(cudaMalloc(&d_B4, static_cast<size_t>(N) * (K / 2)));
        CHECK_CUDA(cudaMalloc(&d_Asf, fk::nvfp4_swizzled_scale_size(M, K)));
        CHECK_CUDA(cudaMalloc(&d_Bsf, fk::nvfp4_swizzled_scale_size(N, K)));
        CHECK_CUDA(cudaMemset(d_A4, 0x22, static_cast<size_t>(M) * (K / 2)));
        CHECK_CUDA(cudaMemset(d_B4, 0x22, static_cast<size_t>(N) * (K / 2)));
        CHECK_CUDA(cudaMemset(d_Asf, 0x38, fk::nvfp4_swizzled_scale_size(M, K)));
        CHECK_CUDA(cudaMemset(d_Bsf, 0x38, fk::nvfp4_swizzled_scale_size(N, K)));

        for (int i = 0; i < kWarmup; ++i) {
            CHECK_TRUE(lt.gemm_nvfp4(M, N, K, d_A4, d_Asf, d_B4, d_Bsf, d_D, 1.0f, 0.0f, nullptr, nullptr, &err), err);
        }
        CHECK_CUDA(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) {
            CHECK_TRUE(lt.gemm_nvfp4(M, N, K, d_A4, d_Asf, d_B4, d_Bsf, d_D, 1.0f, 0.0f, nullptr, nullptr, &err), err);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float fp4_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&fp4_ms, e0, e1));
        fp4_ms /= kIters;
        double fp4_tflops = (flops / (fp4_ms * 1e-3)) / 1e12;

        std::printf("  %-26s [%4dx%5dx%4d] | BF16: %6.3f ms (%6.1f TFLOPS) | NVFP4: %6.3f ms (%6.1f TFLOPS) | %.2fx speedup\n",
                    label, M, N, K, bf16_ms, bf16_tflops, fp4_ms, fp4_tflops, bf16_ms / fp4_ms);

        CHECK_CUDA(cudaFree(d_A4)); CHECK_CUDA(cudaFree(d_B4));
        CHECK_CUDA(cudaFree(d_Asf)); CHECK_CUDA(cudaFree(d_Bsf));
        CHECK_CUDA(cudaFree(d_D));
        CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        return true;
    };

    std::cout << "  --- RTX 5080 (sm_120) Krea-2 Projection Benchmarks ---\n";
    CHECK_TRUE(bench_shape(4096, 6144, 6144, "Krea2 Attn Q/O/Gate"), "Bench Attn failed");
    CHECK_TRUE(bench_shape(4096, 16384, 6144, "Krea2 FFN SwiGLU Up/Gate"), "Bench FFN Up failed");
    CHECK_TRUE(bench_shape(4096, 6144, 16384, "Krea2 FFN SwiGLU Down"), "Bench FFN Down failed");

    std::cout << "[PASS] cuBLASLt BF16 & Blackwell NVFP4 GEMM verified and benchmarked.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 6: Krea-2 DiT Skeleton Residency Planner & FlowMatch Scheduler
// ---------------------------------------------------------------------------
bool test_krea2_dit_skeleton() {
    std::cout << "\n=== [Test 6] Krea-2 DiT Skeleton & FlowMatch Scheduler ===\n";

    fk::WddmVramBudget budget;
    fk::Krea2DitEngine engine;

    auto plan_nvfp4 = engine.compute_residency_plan(budget, fk::QuantFormat::NVFP4, 1024, 1024, 256);
    auto plan_fp8   = engine.compute_residency_plan(budget, fk::QuantFormat::FP8_E4M3, 1024, 1024, 256);
    auto plan_bf16  = engine.compute_residency_plan(budget, fk::QuantFormat::BF16, 1024, 1024, 256);

    std::cout << engine.describe_plan(plan_nvfp4, fk::QuantFormat::NVFP4);
    std::cout << engine.describe_plan(plan_fp8, fk::QuantFormat::FP8_E4M3);
    std::cout << engine.describe_plan(plan_bf16, fk::QuantFormat::BF16);

    CHECK_TRUE(engine.blocks().size() == 28, "Expected 28 Krea-2 layers");
    CHECK_TRUE(plan_bf16.mode == fk::ResidencyMode::StreamDoubleBuffered,
               "BF16 12.9B must select StreamDoubleBuffered on 16GB GPU");

    fk::FlowMatchEulerScheduler sched(1.15f);
    auto sigmas = sched.build_sigmas(8);
    CHECK_TRUE(sigmas.size() == 9, "Expected 9 sigma boundaries for 8 Turbo steps");
    CHECK_TRUE(std::abs(sigmas.front() - 1.0f) < 1e-6f && sigmas.back() == 0.0f, "Sigma endpoints invalid");
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        CHECK_TRUE(sigmas[i] > sigmas[i + 1], "Sigmas not strictly decreasing");
    }

    std::cout << "  Turbo 8-step sigmas (mu=1.15): ";
    for (size_t i = 0; i < sigmas.size(); ++i) {
        if (i > 0) std::cout << " -> ";
        std::printf("%.4f", sigmas[i]);
    }
    std::cout << "\n[PASS] Krea-2 DiT skeleton & FlowMatch scheduler verified.\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 7: Real ModelScope Checkpoint (krea2_turbo_nvfp4.safetensors, 7.15 GiB)
//         mmap Parse + 942/942 Tensor Bind + Live NVFP4 GEMM on blocks.0.attn.wq
// ---------------------------------------------------------------------------
bool test_real_krea2_checkpoint() {
    std::cout << "\n=== [Test 7] Real Krea-2-Turbo NVFP4 Checkpoint (7.15 GiB) ===\n";
    const std::string ckpt_path = "c:/Users/PC/repos/fast-krea/models/diffusion_models/krea2_turbo_nvfp4.safetensors";

    fk::SafetensorsFile sf;
    std::string err;
    if (!sf.open(ckpt_path, &err)) {
        std::cout << "  [SKIP] Real checkpoint not found at " << ckpt_path << " (" << err << ")\n";
        return true;
    }

    std::cout << "  " << sf.inspect_summary(6);
    CHECK_TRUE(sf.tensors().size() == 942, "Expected 942 tensors in krea2_turbo_nvfp4.safetensors");

    fk::Krea2DitEngine engine;
    const size_t bound = engine.bind_from_safetensors(sf, fk::QuantFormat::NVFP4);
    std::cout << "  Bound tensors: " << bound << " / " << sf.tensors().size() << "\n";
    CHECK_TRUE(bound == sf.tensors().size(), "Not all 942 tensors bound by Krea2DitEngine");

    // Extract real blocks.0.attn.wq NVFP4 weight + linear FP8 scales + FP32 weight_scale_2
    const auto* t_w  = sf.find("blocks.0.attn.wq.weight");
    const auto* t_s  = sf.find("blocks.0.attn.wq.weight_scale");
    const auto* t_s2 = sf.find("blocks.0.attn.wq.weight_scale_2");
    CHECK_TRUE(t_w && t_s && t_s2, "Missing blocks.0.attn.wq tensors");
    CHECK_TRUE(t_w->dtype == fk::DType::U8 && t_w->shape[0] == 6144 && t_w->shape[1] == 3072, "Unexpected wq.weight shape");
    CHECK_TRUE(t_s->dtype == fk::DType::F8_E4M3 && t_s->shape[0] == 6144 && t_s->shape[1] == 384, "Unexpected wq.weight_scale shape");
    CHECK_TRUE(t_s2->dtype == fk::DType::F32 && t_s2->nbytes() == 4, "Unexpected wq.weight_scale_2");

    float weight_scale_2 = 1.0f;
    std::memcpy(&weight_scale_2, sf.data_ptr(*t_s2), sizeof(float));
    std::cout << "  blocks.0.attn.wq: [6144, 6144] NVFP4, weight_scale_2=" << weight_scale_2 << "\n";

    // Run real projection Y[M=256, N=6144] = X[256, 6144] @ W_wq^T
    // Compare Blackwell native W4A4 NVFP4 GEMM against exact W4->BF16 dequantized BF16 GEMM!
    const int M = 256, N = 6144, K = 6144;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_X(M * K);
    for (auto& v : h_X) v = f32_to_bf16(dist(rng));

    uint8_t *d_W_fp4 = nullptr, *d_W_sf_lin = nullptr, *d_W_sf_swiz = nullptr;
    uint8_t *d_X_fp4 = nullptr, *d_X_sf_swiz = nullptr;
    __nv_bfloat16 *d_X_bf16 = nullptr, *d_W_bf16 = nullptr, *d_Y_nvfp4 = nullptr, *d_Y_bf16 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_W_fp4, t_w->nbytes()));
    CHECK_CUDA(cudaMalloc(&d_W_sf_lin, t_s->nbytes()));
    CHECK_CUDA(cudaMalloc(&d_W_sf_swiz, fk::nvfp4_swizzled_scale_size(N, K)));
    CHECK_CUDA(cudaMalloc(&d_X_bf16, h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_fp4, static_cast<size_t>(M) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_X_sf_swiz, fk::nvfp4_swizzled_scale_size(M, K)));
    CHECK_CUDA(cudaMalloc(&d_W_bf16, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_nvfp4, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_bf16, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_W_fp4, sf.data_ptr(*t_w), t_w->nbytes(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_W_sf_lin, sf.data_ptr(*t_s), t_s->nbytes(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X_bf16, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // GPU-swizzle real checkpoint scales & quantize BF16 activations to NVFP4
    fk::swizzle_nvfp4_scales_gpu(d_W_sf_lin, d_W_sf_swiz, N, K);
    const float x_global_scale = 1.0f / 64.0f;
    fk::quantize_bf16_to_nvfp4_vec16(d_X_bf16, d_X_fp4, d_X_sf_swiz, M, K, x_global_scale);

    // Reference: dequantize real NVFP4 weights -> BF16
    fk::dequant_nvfp4_to_bf16_gpu(d_W_fp4, d_W_sf_lin, weight_scale_2, d_W_bf16, N, K);

    fk::CublasLtEngine lt;
    CHECK_TRUE(lt.init(fk::CublasLtEngine::kDefaultWorkspaceBytes, &err), err);

    CHECK_TRUE(lt.gemm_nvfp4(M, N, K, d_X_fp4, d_X_sf_swiz, d_W_fp4, d_W_sf_swiz,
                             d_Y_nvfp4, x_global_scale * weight_scale_2, 0.0f, nullptr, nullptr, &err),
               "Real checkpoint NVFP4 GEMM failed: " + err);
    CHECK_TRUE(lt.gemm_bf16(M, N, K, d_X_bf16, d_W_bf16, d_Y_bf16, 1.0f, 0.0f, nullptr, nullptr, &err),
               "Real checkpoint dequant BF16 GEMM failed: " + err);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_Y_nvfp4(M * N), h_Y_bf16(M * N);
    CHECK_CUDA(cudaMemcpy(h_Y_nvfp4.data(), d_Y_nvfp4, h_Y_nvfp4.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<double> v_fp4(M * N), v_bf16(M * N);
    for (size_t i = 0; i < h_Y_nvfp4.size(); ++i) {
        v_fp4[i] = bf16_to_f32(h_Y_nvfp4[i]);
        v_bf16[i] = bf16_to_f32(h_Y_bf16[i]);
    }
    double cos_sim = compute_cosine_sim(v_bf16, v_fp4);
    std::cout << "  Real blocks.0.attn.wq W4A4 NVFP4 vs W4A16 BF16 cos_sim = " << cos_sim << "\n";
    CHECK_TRUE(cos_sim > 0.990, "Real checkpoint NVFP4 GEMM cosine similarity too low");

    CHECK_CUDA(cudaFree(d_W_fp4)); CHECK_CUDA(cudaFree(d_W_sf_lin)); CHECK_CUDA(cudaFree(d_W_sf_swiz));
    CHECK_CUDA(cudaFree(d_X_bf16)); CHECK_CUDA(cudaFree(d_X_fp4)); CHECK_CUDA(cudaFree(d_X_sf_swiz));
    CHECK_CUDA(cudaFree(d_W_bf16)); CHECK_CUDA(cudaFree(d_Y_nvfp4)); CHECK_CUDA(cudaFree(d_Y_bf16));

    std::cout << "[PASS] Real 7.15 GiB Krea-2-Turbo NVFP4 checkpoint parsed, 942/942 bound, and verified on RTX 5080!\n";
    return true;
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::cout << "================================================================\n";
    std::cout << "fast-krea Core Verification Suite\n";
    std::cout << "GPU: " << prop.name << " (sm_" << prop.major << prop.minor
              << ", " << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB VRAM)\n";
    std::cout << "================================================================\n";

    bool ok = true;
    ok &= test_safetensors();
    ok &= test_memory_and_streamer();
    ok &= test_fused_kernels();
    ok &= test_cublaslt_bf16_and_nvfp4();
    ok &= test_krea2_dit_skeleton();
    ok &= test_real_krea2_checkpoint();

    std::cout << "\n================================================================\n";
    if (ok) {
        std::cout << "ALL TESTS PASSED!\n";
        std::cout << "================================================================\n";
        return 0;
    } else {
        std::cout << "SOME TESTS FAILED!\n";
        std::cout << "================================================================\n";
        return 1;
    }
}
