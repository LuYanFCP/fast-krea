#include "fk/moss_dit.h"

#include "fk/flash_attn.cuh"
#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace fk {

namespace {

inline bool check_cuda(cudaError_t err, const char* ctx, std::string* err_out) {
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        *err_out = oss.str();
    }
    return false;
}

inline bool check_cublas(cublasStatus_t st, const char* ctx, std::string* err_out) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": cublasStatus=" << static_cast<int>(st);
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// CUDA Kernels for MOSS-Image 5B DiT
// ============================================================================

__global__ void moss_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]));
    }
}

__global__ void moss_rmsnorm_adaln_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]);
        float sc = __bfloat162float(scale[i]);
        float sh = __bfloat162float(shift[i]);
        yr[i] = __float2bfloat16(v * (1.0f + sc) + sh);
    }
}

__global__ void moss_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ b, int rows, int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * dim;
    if (idx >= total) return;
    int col = static_cast<int>(idx % dim);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(b[col]));
}

__global__ void moss_add_gated_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gate,
    int rows, int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * dim;
    if (idx >= total) return;
    int col = static_cast<int>(idx % dim);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(delta[idx]) * __bfloat162float(gate[col]));
}

__global__ void moss_add_inplace_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(delta[idx]));
}

__global__ void moss_silu_inplace_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
}

// _situ(hidden, gate) = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
__global__ void moss_situ_packed_kernel(
    const __nv_bfloat16* __restrict__ up_gate, // [rows, 2*ffn_dim]
    __nv_bfloat16* __restrict__ out,           // [rows, ffn_dim]
    int rows, int ffn_dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * ffn_dim;
    if (idx >= total) return;
    int r = static_cast<int>(idx / ffn_dim);
    int c = static_cast<int>(idx % ffn_dim);
    const __nv_bfloat16* row = up_gate + static_cast<size_t>(r) * (2 * ffn_dim);
    float h = __bfloat162float(row[c]);
    float g = __bfloat162float(row[ffn_dim + c]);
    float sig = 1.0f / (1.0f + expf(-g));
    float val = (4.0f * tanhf(g * 0.25f) * sig) * (25.0f * tanhf(h * 0.04f));
    out[idx] = __float2bfloat16(val);
}

__global__ void moss_situ_separate_kernel(
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float h = __bfloat162float(up[idx]);
    float g = __bfloat162float(gate[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16((4.0f * tanhf(g * 0.25f) * sig) * (25.0f * tanhf(h * 0.04f)));
}

// Per-head RMSNorm + 4D Axial RoPE rotation (in-place on [S, num_heads, head_dim=128])
// rope: [S, head_dim] where [0..half) = sin, [half..hd) = cos
__global__ void moss_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ rope,
    int S, int num_heads, int head_dim, float eps) {
    const int idx = blockIdx.x; // [0 .. S * num_heads)
    const int s = idx / num_heads;
    const int half = head_dim / 2;
    const int i = threadIdx.x; // head_dim = 128

    __nv_bfloat16* row = qk + static_cast<size_t>(idx) * head_dim;
    float v = __bfloat162float(row[i]);

    __shared__ float s_sq[128];
    s_sq[i] = v * v;
    __syncthreads();
    for (int off = head_dim / 2; off > 0; off >>= 1) {
        if (i < off) s_sq[i] += s_sq[i + off];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(head_dim) + eps);
    float vn = v * inv_rms * __bfloat162float(norm_w[i]);

    __shared__ float s_vn[128];
    s_vn[i] = vn;
    __syncthreads();

    const float* rr = rope + static_cast<size_t>(s) * head_dim;
    int pair = (i < half) ? i : (i - half);
    float sv = rr[pair];
    float cv = rr[half + pair];
    float a = s_vn[pair];
    float b = s_vn[half + pair];
    float out_v = (i < half) ? (a * cv - b * sv) : (b * cv + a * sv);
    row[i] = __float2bfloat16(out_v);
}

// Split packed [S, 3*D] into separate Q, K, V [S, D]
__global__ void moss_split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    int S, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * D;
    if (idx >= total) return;
    int s = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    const __nv_bfloat16* src = qkv + static_cast<size_t>(s) * (3 * D);
    q[idx] = src[d];
    k[idx] = src[D + d];
    v[idx] = src[2 * D + d];
}

// Convert NCHW FP32 [C, H, W] -> row-major BF16 [H*W, C]
__global__ void moss_nchw_to_seq_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int C, int HW) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(C) * HW;
    if (idx >= total) return;
    int p = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    dst[idx] = __float2bfloat16(src[static_cast<size_t>(c) * HW + p]);
}

// Convert row-major BF16 [H*W, C] -> NCHW FP32 [C, H, W]
__global__ void moss_seq_bf16_to_nchw_f32_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int C, int HW) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(C) * HW;
    if (idx >= total) return;
    int p = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    dst[static_cast<size_t>(c) * HW + p] = __bfloat162float(src[idx]);
}

struct LinearW {
    __nv_bfloat16* w = nullptr;
    __nv_bfloat16* b = nullptr;
    int out_dim = 0;
    int in_dim = 0;
};

struct MossTextBlockW {
    __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr;
    __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
    LinearW qkv, proj, ffn_gate, ffn_up, ffn_down;
};

struct MossBlockW {
    __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr;
    __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
    LinearW q, k, v, o, ffn_up_gate, ffn_down;
};

} // namespace

struct MossDitEngine::Impl {
    MossConfig cfg;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    SafetensorsFile shards[3];
    std::unordered_map<std::string, int> key_to_shard;
    std::vector<void*> allocs;
    size_t weight_bytes = 0;

    LinearW video_embedder;
    LinearW text_proj;
    MossTextBlockW text_blocks[2];
    LinearW time_fc1, time_fc2;
    LinearW shared_mod;
    LinearW head_mod;
    MossBlockW blocks[42];
    __nv_bfloat16* final_norm = nullptr;
    LinearW final_linear;

    bool loaded = false;

    void free_all() noexcept {
        for (void* p : allocs) if (p) cudaFree(p);
        allocs.clear();
        weight_bytes = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        key_to_shard.clear();
        loaded = false;
    }

    const TensorInfo* find_tensor(const std::string& name, int* shard_out = nullptr) const {
        auto it = key_to_shard.find(name);
        if (it == key_to_shard.end()) return nullptr;
        if (shard_out) *shard_out = it->second;
        return shards[it->second].find(name);
    }

    bool upload_bf16(const std::string& name, __nv_bfloat16*& ptr_out, std::string* err_out) {
        int si = -1;
        const TensorInfo* ti = find_tensor(name, &si);
        if (!ti) {
            if (err_out) *err_out = "MossDit missing tensor: " + name;
            return false;
        }
        const size_t nbytes = ti->nbytes();
        void* d_ptr = nullptr;
        if (!check_cuda(cudaMalloc(&d_ptr, nbytes), name.c_str(), err_out)) return false;
        if (!check_cuda(cudaMemcpy(d_ptr, shards[si].data_ptr(*ti), nbytes, cudaMemcpyHostToDevice),
                        name.c_str(), err_out)) {
            cudaFree(d_ptr);
            return false;
        }
        allocs.push_back(d_ptr);
        weight_bytes += nbytes;
        ptr_out = reinterpret_cast<__nv_bfloat16*>(d_ptr);
        return true;
    }

    bool upload_linear(const std::string& pfx, LinearW& lw, bool require_bias, std::string* err_out) {
        int si = -1;
        const TensorInfo* ti = find_tensor(pfx + ".weight", &si);
        if (!ti) {
            if (err_out) *err_out = "MossDit missing linear: " + pfx;
            return false;
        }
        lw.out_dim = static_cast<int>(ti->shape[0]);
        lw.in_dim = static_cast<int>(ti->shape[1]);
        if (!upload_bf16(pfx + ".weight", lw.w, err_out)) return false;
        if (find_tensor(pfx + ".bias") != nullptr) {
            if (!upload_bf16(pfx + ".bias", lw.b, err_out)) return false;
        } else if (require_bias) {
            if (err_out) *err_out = "MossDit missing bias: " + pfx + ".bias";
            return false;
        } else {
            lw.b = nullptr;
        }
        return true;
    }

    bool linear(const __nv_bfloat16* x, const LinearW& w, int M, __nv_bfloat16* y, std::string* err_out) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.out_dim, M, w.in_dim,
            &alpha,
            w.w, CUDA_R_16BF, w.in_dim,
            x, CUDA_R_16BF, w.in_dim,
            &beta,
            y, CUDA_R_16BF, w.out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (!check_cublas(st, "moss linear", err_out)) return false;
        if (w.b) {
            size_t total = static_cast<size_t>(M) * w.out_dim;
            moss_add_bias_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                y, w.b, M, w.out_dim);
        }
        return true;
    }

    bool run_forward(
        const float* d_lat_in,
        int h_lat, int w_lat,
        const __nv_bfloat16* d_text_ctx, int text_len,
        const float* d_rope,
        const __nv_bfloat16* d_mod,      // [6 * dim]
        const __nv_bfloat16* d_head_mod, // [2 * dim]
        const std::vector<int>& skip_layers,
        float* d_vel_out,
        __nv_bfloat16* d_x,
        __nv_bfloat16* d_xn,
        __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v, __nv_bfloat16* d_attn_out,
        __nv_bfloat16* d_qkv_txt,
        __nv_bfloat16* d_ffn_ug, __nv_bfloat16* d_ffn_h, __nv_bfloat16* d_ffn_o,
        __nv_bfloat16* d_txt_tmp,
        __nv_bfloat16* d_vid_tmp,
        std::string* err_out)
    {
        const int D = cfg.dim;           // 3072
        const int F = cfg.ffn_dim;       // 8192
        const int H = cfg.num_heads;     // 24
        const int HD = cfg.head_dim();   // 128
        const int C = cfg.latent_channels; // 128
        const int num_img = h_lat * w_lat;
        const int S = num_img + text_len;

        auto is_skipped = [&](int li) {
            for (int sk : skip_layers) if (sk == li) return true;
            return false;
        };

        // 1. Video embedder -> x[0 .. num_img)
        moss_nchw_to_seq_bf16_kernel<<<static_cast<unsigned>((static_cast<size_t>(num_img) * C + 255) / 256), 256, 0, stream>>>(
            d_lat_in, d_vid_tmp, C, num_img);
        if (!linear(d_vid_tmp, video_embedder, num_img, d_x, err_out)) return false;

        // 2. Text embedder + 2 refinement _TextBlocks -> x[num_img .. S)
        __nv_bfloat16* d_txt = d_x + static_cast<size_t>(num_img) * D;
        if (!linear(d_text_ctx, text_proj, text_len, d_txt, err_out)) return false;
        const float* d_txt_rope = d_rope + static_cast<size_t>(num_img) * HD;

        for (int bi = 0; bi < 2; ++bi) {
            const MossTextBlockW& tb = text_blocks[bi];
            moss_rmsnorm_kernel<<<text_len, 256, 0, stream>>>(d_txt, tb.norm1, d_xn, text_len, D, cfg.eps);
            if (!linear(d_xn, tb.qkv, text_len, d_qkv_txt, err_out)) return false;
            moss_split_qkv_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_qkv_txt, d_q, d_k, d_v, text_len, D);
            moss_qk_norm_rope_kernel<<<text_len * H, HD, 0, stream>>>(d_q, tb.q_norm, d_txt_rope, text_len, H, HD, cfg.eps);
            moss_qk_norm_rope_kernel<<<text_len * H, HD, 0, stream>>>(d_k, tb.k_norm, d_txt_rope, text_len, H, HD, cfg.eps);
            flash_attn_bf16(d_q, d_k, d_v, d_attn_out, 1, text_len, H, H, HD, -1, false, 0.0f, stream);
            if (!linear(d_attn_out, tb.proj, text_len, d_txt_tmp, err_out)) return false;
            moss_add_inplace_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_txt, d_txt_tmp, static_cast<size_t>(text_len) * D);

            moss_rmsnorm_kernel<<<text_len, 256, 0, stream>>>(d_txt, tb.norm2, d_xn, text_len, D, cfg.eps);
            if (!linear(d_xn, tb.ffn_up, text_len, d_ffn_ug, err_out) ||
                !linear(d_xn, tb.ffn_gate, text_len, d_ffn_h, err_out)) return false;
            moss_situ_separate_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * F + 255) / 256), 256, 0, stream>>>(
                d_ffn_ug, d_ffn_h, d_ffn_h, static_cast<size_t>(text_len) * F);
            if (!linear(d_ffn_h, tb.ffn_down, text_len, d_txt_tmp, err_out)) return false;
            moss_add_inplace_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_txt, d_txt_tmp, static_cast<size_t>(text_len) * D);
        }

        // Modulation pointers
        const __nv_bfloat16* shift_a = d_mod + 0 * D;
        const __nv_bfloat16* scale_a = d_mod + 1 * D;
        const __nv_bfloat16* gate_a  = d_mod + 2 * D;
        const __nv_bfloat16* shift_f = d_mod + 3 * D;
        const __nv_bfloat16* scale_f = d_mod + 4 * D;
        const __nv_bfloat16* gate_f  = d_mod + 5 * D;

        // 3. Main 42 single-stream DiT blocks
        const size_t SD = static_cast<size_t>(S) * D;
        const size_t SF = static_cast<size_t>(S) * F;
        for (int li = 0; li < cfg.num_layers; ++li) {
            if (is_skipped(li)) continue;
            const MossBlockW& B = blocks[li];

            moss_rmsnorm_adaln_kernel<<<S, 256, 0, stream>>>(d_x, B.norm1, shift_a, scale_a, d_xn, S, D, cfg.eps);
            if (!linear(d_xn, B.q, S, d_q, err_out) ||
                !linear(d_xn, B.k, S, d_k, err_out) ||
                !linear(d_xn, B.v, S, d_v, err_out)) return false;

            moss_qk_norm_rope_kernel<<<S * H, HD, 0, stream>>>(d_q, B.q_norm, d_rope, S, H, HD, cfg.eps);
            moss_qk_norm_rope_kernel<<<S * H, HD, 0, stream>>>(d_k, B.k_norm, d_rope, S, H, HD, cfg.eps);

            flash_attn_bf16(d_q, d_k, d_v, d_attn_out, 1, S, H, H, HD, -1, false, 0.0f, stream);
            if (!linear(d_attn_out, B.o, S, d_ffn_o, err_out)) return false;
            moss_add_gated_inplace_kernel<<<static_cast<unsigned>((SD + 255) / 256), 256, 0, stream>>>(
                d_x, d_ffn_o, gate_a, S, D);

            moss_rmsnorm_adaln_kernel<<<S, 256, 0, stream>>>(d_x, B.norm2, shift_f, scale_f, d_xn, S, D, cfg.eps);
            if (!linear(d_xn, B.ffn_up_gate, S, d_ffn_ug, err_out)) return false;
            moss_situ_packed_kernel<<<static_cast<unsigned>((SF + 255) / 256), 256, 0, stream>>>(
                d_ffn_ug, d_ffn_h, S, F);
            if (!linear(d_ffn_h, B.ffn_down, S, d_ffn_o, err_out)) return false;
            moss_add_gated_inplace_kernel<<<static_cast<unsigned>((SD + 255) / 256), 256, 0, stream>>>(
                d_x, d_ffn_o, gate_f, S, D);
        }

        // 4. Final norm + head modulation + linear -> velocity [C, h_lat, w_lat]
        moss_rmsnorm_adaln_kernel<<<num_img, 256, 0, stream>>>(
            d_x, final_norm, d_head_mod, d_head_mod + D, d_xn, num_img, D, cfg.eps);
        if (!linear(d_xn, final_linear, num_img, d_vid_tmp, err_out)) return false;
        moss_seq_bf16_to_nchw_f32_kernel<<<static_cast<unsigned>((static_cast<size_t>(num_img) * C + 255) / 256), 256, 0, stream>>>(
            d_vid_tmp, d_vel_out, C, num_img);
        return true;
    }
};

MossDitEngine::MossDitEngine() : impl_(new Impl()) {}
MossDitEngine::~MossDitEngine() { unload(); delete impl_; }

bool MossDitEngine::load(const std::string& transformer_dir_or_file,
                         const MossConfig& cfg,
                         int /*max_resident_blocks*/,
                         std::string* err_out) {
    unload();
    impl_->cfg = cfg;
    std::string dir = transformer_dir_or_file;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += "/";

    for (int i = 0; i < 3; ++i) {
        std::string sp = dir + "diffusion_pytorch_model-0000" + std::to_string(i + 1) + "-of-00003.safetensors";
        if (!impl_->shards[i].open(sp, err_out)) return false;
        for (const auto& ti : impl_->shards[i].tensors()) {
            impl_->key_to_shard[ti.name] = i;
        }
    }

    if (!check_cuda(cudaStreamCreate(&impl_->stream), "moss stream", err_out)) return false;
    if (!check_cublas(cublasCreate(&impl_->cublas), "moss cublas", err_out)) return false;
    cublasSetStream(impl_->cublas, impl_->stream);

    if (!impl_->upload_linear("video_embedder", impl_->video_embedder, true, err_out) ||
        !impl_->upload_linear("text_embedder.proj", impl_->text_proj, true, err_out) ||
        !impl_->upload_linear("time_embedding.0", impl_->time_fc1, true, err_out) ||
        !impl_->upload_linear("time_embedding.2", impl_->time_fc2, true, err_out) ||
        !impl_->upload_linear("shared_block_modulation", impl_->shared_mod, true, err_out) ||
        !impl_->upload_linear("video_head_modulation", impl_->head_mod, true, err_out) ||
        !impl_->upload_bf16("final_norm_video.weight", impl_->final_norm, err_out) ||
        !impl_->upload_linear("final_linear_video", impl_->final_linear, false, err_out)) {
        return false;
    }

    for (int b = 0; b < 2; ++b) {
        std::string pfx = "text_embedder.blocks." + std::to_string(b);
        MossTextBlockW& tb = impl_->text_blocks[b];
        if (!impl_->upload_bf16(pfx + ".norm1.weight", tb.norm1, err_out) ||
            !impl_->upload_bf16(pfx + ".norm2.weight", tb.norm2, err_out) ||
            !impl_->upload_bf16(pfx + ".q_norm.weight", tb.q_norm, err_out) ||
            !impl_->upload_bf16(pfx + ".k_norm.weight", tb.k_norm, err_out) ||
            !impl_->upload_linear(pfx + ".qkv", tb.qkv, true, err_out) ||
            !impl_->upload_linear(pfx + ".proj", tb.proj, true, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_gate", tb.ffn_gate, true, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_up", tb.ffn_up, true, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_down", tb.ffn_down, true, err_out)) {
            return false;
        }
    }

    for (int i = 0; i < cfg.num_layers; ++i) {
        std::string pfx = "layers." + std::to_string(i);
        MossBlockW& B = impl_->blocks[i];
        if (!impl_->upload_bf16(pfx + ".norm1.weight", B.norm1, err_out) ||
            !impl_->upload_bf16(pfx + ".norm2.weight", B.norm2, err_out) ||
            !impl_->upload_bf16(pfx + ".q_norm.weight", B.q_norm, err_out) ||
            !impl_->upload_bf16(pfx + ".k_norm.weight", B.k_norm, err_out) ||
            !impl_->upload_linear(pfx + ".proj.q", B.q, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj.k", B.k, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj.v", B.v, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj.o", B.o, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj.ffn_up_gate", B.ffn_up_gate, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj.ffn_down", B.ffn_down, false, err_out)) {
            return false;
        }
    }

    impl_->loaded = true;
    return true;
}

void MossDitEngine::unload() noexcept {
    if (impl_) impl_->free_all();
}

bool MossDitEngine::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const MossConfig& MossDitEngine::config() const noexcept { return impl_->cfg; }
int MossDitEngine::resident_blocks() const noexcept { return impl_ && impl_->loaded ? impl_->cfg.num_layers : 0; }
int MossDitEngine::streamed_blocks() const noexcept { return 0; }

bool MossDitEngine::sample(
    const float* init_latents_nchw,
    int h_lat,
    int w_lat,
    const float* positive_embeds,
    int pos_len,
    const float* negative_embeds,
    int neg_len,
    const MossSampleConfig& scfg,
    std::vector<float>& latents_out,
    MossDitRunStats* stats_out,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "MossDitEngine not loaded";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const MossConfig& C = impl_->cfg;
    const int D = C.dim;
    const int F = C.ffn_dim;
    const int HD = C.head_dim();
    const int num_img = h_lat * w_lat;
    const bool do_cfg = (scfg.guidance_scale != 1.0f);
    const int max_txt = do_cfg ? std::max(pos_len, neg_len) : pos_len;
    const int max_S = num_img + max_txt;
    const size_t lat_elems = static_cast<size_t>(C.latent_channels) * num_img;

    // Build schedule
    MossSchedule sched = build_moss_schedule(scfg.steps, scfg.shift, scfg.training_shift, scfg.num_train_timesteps);
    const int num_steps = static_cast<int>(sched.timesteps.size());

    // Build RoPE tables for positive (and negative if CFG)
    std::vector<float> h_rope_pos, h_rope_neg;
    build_moss_rope_sin_cos(h_lat, w_lat, pos_len, HD, C.rope_base, h_rope_pos);
    if (do_cfg) build_moss_rope_sin_cos(h_lat, w_lat, neg_len, HD, C.rope_base, h_rope_neg);

    // Convert text embeds FP32 -> BF16
    auto to_bf16 = [](const float* src, size_t n) {
        std::vector<__nv_bfloat16> dst(n);
        for (size_t i = 0; i < n; ++i) dst[i] = __float2bfloat16(src[i]);
        return dst;
    };
    auto h_pos_bf16 = to_bf16(positive_embeds, static_cast<size_t>(pos_len) * C.text_dim);
    std::vector<__nv_bfloat16> h_neg_bf16;
    if (do_cfg) h_neg_bf16 = to_bf16(negative_embeds, static_cast<size_t>(neg_len) * C.text_dim);

    // Allocate device buffers
    float *d_lat = nullptr, *d_vel_pos = nullptr, *d_vel_neg = nullptr, *d_rope_pos = nullptr, *d_rope_neg = nullptr;
    __nv_bfloat16 *d_pos_ctx = nullptr, *d_neg_ctx = nullptr;
    __nv_bfloat16 *d_t_in = nullptr, *d_t_mid = nullptr, *d_t_out = nullptr, *d_mod = nullptr, *d_head_mod = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xn = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_out = nullptr;
    __nv_bfloat16 *d_qkv_txt = nullptr, *d_ffn_ug = nullptr, *d_ffn_h = nullptr, *d_ffn_o = nullptr;
    __nv_bfloat16 *d_txt_tmp = nullptr, *d_vid_tmp = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_lat); cudaFree(d_vel_pos); cudaFree(d_vel_neg);
        cudaFree(d_rope_pos); cudaFree(d_rope_neg);
        cudaFree(d_pos_ctx); cudaFree(d_neg_ctx);
        cudaFree(d_t_in); cudaFree(d_t_mid); cudaFree(d_t_out);
        cudaFree(d_mod); cudaFree(d_head_mod);
        cudaFree(d_x); cudaFree(d_xn); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn_out);
        cudaFree(d_qkv_txt); cudaFree(d_ffn_ug); cudaFree(d_ffn_h); cudaFree(d_ffn_o);
        cudaFree(d_txt_tmp); cudaFree(d_vid_tmp);
    };

    const size_t max_SD = static_cast<size_t>(max_S) * D;
    const size_t max_SF = static_cast<size_t>(max_S) * F;

    if (!check_cuda(cudaMalloc(&d_lat, lat_elems * 4), "moss d_lat", err_out) ||
        !check_cuda(cudaMalloc(&d_vel_pos, lat_elems * 4), "moss d_vel_pos", err_out) ||
        !check_cuda(cudaMalloc(&d_vel_neg, lat_elems * 4), "moss d_vel_neg", err_out) ||
        !check_cuda(cudaMalloc(&d_rope_pos, h_rope_pos.size() * 4), "moss d_rope_pos", err_out) ||
        (do_cfg && !check_cuda(cudaMalloc(&d_rope_neg, h_rope_neg.size() * 4), "moss d_rope_neg", err_out)) ||
        !check_cuda(cudaMalloc(&d_pos_ctx, h_pos_bf16.size() * 2), "moss d_pos_ctx", err_out) ||
        (do_cfg && !check_cuda(cudaMalloc(&d_neg_ctx, h_neg_bf16.size() * 2), "moss d_neg_ctx", err_out)) ||
        !check_cuda(cudaMalloc(&d_t_in, C.freq_dim * 2), "moss d_t_in", err_out) ||
        !check_cuda(cudaMalloc(&d_t_mid, D * 2), "moss d_t_mid", err_out) ||
        !check_cuda(cudaMalloc(&d_t_out, D * 2), "moss d_t_out", err_out) ||
        !check_cuda(cudaMalloc(&d_mod, 6ULL * D * 2), "moss d_mod", err_out) ||
        !check_cuda(cudaMalloc(&d_head_mod, 2ULL * D * 2), "moss d_head_mod", err_out) ||
        !check_cuda(cudaMalloc(&d_x, max_SD * 2), "moss d_x", err_out) ||
        !check_cuda(cudaMalloc(&d_xn, max_SD * 2), "moss d_xn", err_out) ||
        !check_cuda(cudaMalloc(&d_q, max_SD * 2), "moss d_q", err_out) ||
        !check_cuda(cudaMalloc(&d_k, max_SD * 2), "moss d_k", err_out) ||
        !check_cuda(cudaMalloc(&d_v, max_SD * 2), "moss d_v", err_out) ||
        !check_cuda(cudaMalloc(&d_attn_out, max_SD * 2), "moss d_attn_out", err_out) ||
        !check_cuda(cudaMalloc(&d_qkv_txt, static_cast<size_t>(max_txt) * 3 * D * 2), "moss d_qkv_txt", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_ug, max_SF * 2 * 2), "moss d_ffn_ug", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_h, max_SF * 2), "moss d_ffn_h", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_o, max_SD * 2), "moss d_ffn_o", err_out) ||
        !check_cuda(cudaMalloc(&d_txt_tmp, static_cast<size_t>(max_txt) * D * 2), "moss d_txt_tmp", err_out) ||
        !check_cuda(cudaMalloc(&d_vid_tmp, static_cast<size_t>(num_img) * C.latent_channels * 2), "moss d_vid_tmp", err_out)) {
        cleanup();
        return false;
    }

    cudaMemcpyAsync(d_lat, init_latents_nchw, lat_elems * 4, cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(d_rope_pos, h_rope_pos.data(), h_rope_pos.size() * 4, cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(d_pos_ctx, h_pos_bf16.data(), h_pos_bf16.size() * 2, cudaMemcpyHostToDevice, impl_->stream);
    if (do_cfg) {
        cudaMemcpyAsync(d_rope_neg, h_rope_neg.data(), h_rope_neg.size() * 4, cudaMemcpyHostToDevice, impl_->stream);
        cudaMemcpyAsync(d_neg_ctx, h_neg_bf16.data(), h_neg_bf16.size() * 2, cudaMemcpyHostToDevice, impl_->stream);
    }

    std::vector<float> h_vel_pos(lat_elems), h_vel_neg(lat_elems);
    latents_out.assign(init_latents_nchw, init_latents_nchw + lat_elems);
    std::vector<float> h_temb;
    std::vector<__nv_bfloat16> h_temb_bf16(C.freq_dim);
    std::vector<int> no_skip;

    for (int step = 0; step < num_steps; ++step) {
        const float sigma = sched.sigmas[step];
        const float sigma_next = sched.sigmas[step + 1];
        const float dt = sigma_next - sigma;
        const float frac = static_cast<float>(step) / static_cast<float>(num_steps);
        const bool skip_active = (scfg.slg_start <= frac && frac < scfg.slg_stop);

        // Compute timestep embedding & shared modulations
        build_moss_timestep_embedding(sched.timesteps[step], C.freq_dim, h_temb);
        for (int i = 0; i < C.freq_dim; ++i) h_temb_bf16[i] = __float2bfloat16(h_temb[i]);
        cudaMemcpyAsync(d_t_in, h_temb_bf16.data(), C.freq_dim * 2, cudaMemcpyHostToDevice, impl_->stream);
        if (!impl_->linear(d_t_in, impl_->time_fc1, 1, d_t_mid, err_out)) { cleanup(); return false; }
        moss_silu_inplace_kernel<<<(D + 255) / 256, 256, 0, impl_->stream>>>(d_t_mid, D);
        if (!impl_->linear(d_t_mid, impl_->time_fc2, 1, d_t_out, err_out) ||
            !impl_->linear(d_t_out, impl_->shared_mod, 1, d_mod, err_out) ||
            !impl_->linear(d_t_out, impl_->head_mod, 1, d_head_mod, err_out)) {
            cleanup(); return false;
        }

        // Upload current FP32 latent
        cudaMemcpyAsync(d_lat, latents_out.data(), lat_elems * 4, cudaMemcpyHostToDevice, impl_->stream);

        // Conditional branch
        if (!impl_->run_forward(d_lat, h_lat, w_lat, d_pos_ctx, pos_len, d_rope_pos,
                                d_mod, d_head_mod, no_skip, d_vel_pos,
                                d_x, d_xn, d_q, d_k, d_v, d_attn_out, d_qkv_txt,
                                d_ffn_ug, d_ffn_h, d_ffn_o, d_txt_tmp, d_vid_tmp, err_out)) {
            cleanup(); return false;
        }
        cudaMemcpyAsync(h_vel_pos.data(), d_vel_pos, lat_elems * 4, cudaMemcpyDeviceToHost, impl_->stream);

        if (do_cfg) {
            const auto& skip_list = (skip_active && !scfg.uncond_skip_layers.empty())
                                    ? scfg.uncond_skip_layers : no_skip;
            if (!impl_->run_forward(d_lat, h_lat, w_lat, d_neg_ctx, neg_len, d_rope_neg,
                                    d_mod, d_head_mod, skip_list, d_vel_neg,
                                    d_x, d_xn, d_q, d_k, d_v, d_attn_out, d_qkv_txt,
                                    d_ffn_ug, d_ffn_h, d_ffn_o, d_txt_tmp, d_vid_tmp, err_out)) {
                cleanup(); return false;
            }
            cudaMemcpyAsync(h_vel_neg.data(), d_vel_neg, lat_elems * 4, cudaMemcpyDeviceToHost, impl_->stream);
        }

        if (!check_cuda(cudaStreamSynchronize(impl_->stream), "moss step sync", err_out)) {
            cleanup(); return false;
        }

        // FP32 CFG combine + Euler update
        const float gs = scfg.guidance_scale;
        if (do_cfg) {
            for (size_t i = 0; i < lat_elems; ++i) {
                float v = h_vel_neg[i] + gs * (h_vel_pos[i] - h_vel_neg[i]);
                latents_out[i] += dt * v;
            }
        } else {
            for (size_t i = 0; i < lat_elems; ++i) {
                latents_out[i] += dt * h_vel_pos[i];
            }
        }
    }

    cleanup();
    if (stats_out) {
        stats_out->denoise_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->step_avg_ms = (num_steps > 0) ? (stats_out->denoise_ms / num_steps) : 0.0;
        stats_out->resident_blocks = C.num_layers;
        stats_out->streamed_blocks = 0;
        stats_out->peak_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

} // namespace fk
