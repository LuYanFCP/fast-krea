#include "fk/qwen3_vision.h"

#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace fk {

namespace {

constexpr int kVisDim = 1152;
constexpr int kVisMlp = 4304;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72; // 16 * 72 = 1152
constexpr int kVisDepth = 27;
constexpr int kVisOutDim = 4096;
constexpr int kVisMergeDim = 4608; // 1152 * 4
constexpr int kVisPosGrid = 48;    // 48 * 48 = 2304
constexpr int kDeepStackDepths[3] = {8, 16, 24};
constexpr size_t kAlign = 256;

inline size_t align_up(size_t n, size_t a = kAlign) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

bool check_cuda(cudaError_t err, const char* ctx, std::string* err_out) {
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        *err_out = oss.str();
    }
    return false;
}

bool check_cublas(cublasStatus_t st, const char* ctx, std::string* err_out) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": cublasStatus=" << static_cast<int>(st);
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// CUDA Kernels for Qwen3-VL Vision Encoder
// ============================================================================

// Standard affine LayerNorm: y = ((x - mean) / sqrt(var + eps)) * weight + bias
// Grid: (rows), Block: (256)
__global__ void q3v_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * dim;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        sum += v;
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_sum[8], s_sq[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_sum[warp] = sum; s_sq[warp] = sum_sq; }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? s_sum[lane] : 0.0f;
        float tq = (lane < 8) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ts += __shfl_xor_sync(0xffffffffu, ts, off);
            tq += __shfl_xor_sync(0xffffffffu, tq, off);
        }
        if (lane == 0) {
            const float mean = ts / static_cast<float>(dim);
            const float var = fmaxf(tq / static_cast<float>(dim) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = (__bfloat162float(xr[d]) - mean) * inv_std;
        yr[d] = __float2bfloat16(v * __bfloat162float(weight[d]) + __bfloat162float(bias[d]));
    }
}

// Add bias (and optional residual) in-place: y[row, c] += bias[c] (+ res[row, c])
__global__ void q3v_add_bias_res_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    int rows,
    int dim) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * dim;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % dim);
    float v = __bfloat162float(y[idx]) + __bfloat162float(bias[c]);
    if (res != nullptr) v += __bfloat162float(res[idx]);
    y[idx] = __float2bfloat16(v);
}

// GELU (approximate="tanh") in-place
__global__ void q3v_gelu_tanh_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(x[i]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

// Exact GELU (erf) in-place (used in Qwen3VLVisionPatchMerger: nn.GELU())
__global__ void q3v_gelu_erf_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Split fused QKV [N, 3, H, D] -> Q, K, V [N, H, D] and apply NeoX half-split 2D Vision RoPE to Q & K.
// Grid: (N, H), Block: (36) — each thread handles pair (d, d + 36) for D = 72.
__global__ void q3v_split_qkv_rope_72_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const float* __restrict__ cos_table, // [N, 36]
    const float* __restrict__ sin_table, // [N, 36]
    int H) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..35
    constexpr int D = 72;
    constexpr int Half = 36;

    const size_t qkv_base = static_cast<size_t>(n) * (3 * H * D);
    const size_t out_base = (static_cast<size_t>(n) * H + h) * D;

    const float c = cos_table[static_cast<size_t>(n) * Half + d];
    const float s = sin_table[static_cast<size_t>(n) * Half + d];

    // Q
    const float q0 = __bfloat162float(qkv[qkv_base + (0 * H + h) * D + d]);
    const float q1 = __bfloat162float(qkv[qkv_base + (0 * H + h) * D + d + Half]);
    q_out[out_base + d]        = __float2bfloat16(q0 * c - q1 * s);
    q_out[out_base + d + Half] = __float2bfloat16(q1 * c + q0 * s);

    // K
    const float k0 = __bfloat162float(qkv[qkv_base + (1 * H + h) * D + d]);
    const float k1 = __bfloat162float(qkv[qkv_base + (1 * H + h) * D + d + Half]);
    k_out[out_base + d]        = __float2bfloat16(k0 * c - k1 * s);
    k_out[out_base + d + Half] = __float2bfloat16(k1 * c + k0 * s);

    // V (no RoPE)
    v_out[out_base + d]        = qkv[qkv_base + (2 * H + h) * D + d];
    v_out[out_base + d + Half] = qkv[qkv_base + (2 * H + h) * D + d + Half];
}

// Bidirectional multi-head SDPA for head_dim=72 (16 heads, N <= 4096 typical).
// Layout: Q, K, V, Out: [N, H, 72] BF16.
// Grid: (N, H), Block: (128) — threads 0..71 hold the 72 head dims in registers!
__global__ void q3v_bidir_attn_72_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ Out,
    int N, int H, float scale) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 72;

    const size_t stride = static_cast<size_t>(H) * D;
    const __nv_bfloat16* q_vec = Q + static_cast<size_t>(qi) * stride + static_cast<size_t>(h) * D;

    float q_val = (tid < D) ? (__bfloat162float(q_vec[tid]) * scale) : 0.0f;
    float acc = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float warp_red[4];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int ki = 0; ki < N; ++ki) {
        const __nv_bfloat16* k_vec = K + static_cast<size_t>(ki) * stride + static_cast<size_t>(h) * D;
        const __nv_bfloat16* v_vec = V + static_cast<size_t>(ki) * stride + static_cast<size_t>(h) * D;

        float prod = (tid < D) ? (q_val * __bfloat162float(k_vec[tid])) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) warp_red[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? warp_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) warp_red[0] = tot;
        }
        __syncthreads();
        const float score = warp_red[0];

        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float w = expf(score - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
        if (tid < D) {
            acc = acc * alpha + w * __bfloat162float(v_vec[tid]);
        }
    }

    if (tid < D) {
        __nv_bfloat16* o_vec = Out + static_cast<size_t>(qi) * stride + static_cast<size_t>(h) * D;
        o_vec[tid] = __float2bfloat16((l_sum > 0.0f) ? (acc / l_sum) : 0.0f);
    }
}

struct LinearW {
    const __nv_bfloat16* d_w = nullptr;
    const __nv_bfloat16* d_b = nullptr;
    int out_f = 0;
    int in_f = 0;
};

struct LayerNormW {
    const __nv_bfloat16* d_w = nullptr;
    const __nv_bfloat16* d_b = nullptr;
};

struct VisionBlockW {
    LayerNormW norm1, norm2;
    LinearW qkv, proj, fc1, fc2;
};

struct MergerW {
    LayerNormW norm;
    LinearW fc1, fc2;
    bool postshuffle_norm = false;
};

} // namespace

struct Qwen3VLVisionEncoder::Impl {
    cublasHandle_t cublas = nullptr;
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;
    bool loaded = false;

    LinearW patch_embed;
    std::vector<uint16_t> h_pos_embed; // [2304, 1152] BF16 kept on host for exact bilinear interp
    VisionBlockW blocks[kVisDepth];
    MergerW merger;
    MergerW deepstack[3];

    ~Impl() { unload(); }

    void unload() noexcept {
        if (d_weights) { cudaFree(d_weights); d_weights = nullptr; weight_bytes = 0; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        h_pos_embed.clear();
        loaded = false;
    }

    bool run_linear(
        const LinearW& lin,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        const __nv_bfloat16* d_res,
        int M,
        cudaStream_t stream,
        std::string* err_out) {
        const float alpha = 1.0f, beta = 0.0f;
        if (!check_cublas(
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             lin.out_f, M, lin.in_f,
                             &alpha,
                             lin.d_w, CUDA_R_16BF, lin.in_f,
                             d_in,    CUDA_R_16BF, lin.in_f,
                             &beta,
                             d_out,   CUDA_R_16BF, lin.out_f,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "Qwen3VLVisionEncoder::run_linear", err_out)) {
            return false;
        }
        const size_t total = static_cast<size_t>(M) * lin.out_f;
        q3v_add_bias_res_bf16_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_out, lin.d_b, d_res, M, lin.out_f);
        return true;
    }

    bool run_merger(
        const MergerW& m,
        const __nv_bfloat16* d_in, // [N_patches, 1152]
        __nv_bfloat16* d_tmp_4608, // [N_merged, 4608]
        __nv_bfloat16* d_tmp2_4608,
        __nv_bfloat16* d_out_4096, // [N_merged, 4096]
        int n_patches,
        cudaStream_t stream,
        std::string* err_out) {
        const int n_merged = n_patches / 4;
        if (m.postshuffle_norm) {
            q3v_layernorm_bf16_kernel<<<n_merged, 256, 0, stream>>>(
                d_in, m.norm.d_w, m.norm.d_b, d_tmp_4608, kVisMergeDim, 1e-6f);
        } else {
            q3v_layernorm_bf16_kernel<<<n_patches, 256, 0, stream>>>(
                d_in, m.norm.d_w, m.norm.d_b, d_tmp_4608, kVisDim, 1e-6f);
        }
        if (!run_linear(m.fc1, d_tmp_4608, d_tmp2_4608, nullptr, n_merged, stream, err_out)) return false;
        const size_t elems = static_cast<size_t>(n_merged) * kVisMergeDim;
        q3v_gelu_erf_inplace_bf16_kernel<<<static_cast<int>((elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_tmp2_4608, elems);
        return run_linear(m.fc2, d_tmp2_4608, d_out_4096, nullptr, n_merged, stream, err_out);
    }
};

Qwen3VLVisionEncoder::Qwen3VLVisionEncoder() : impl_(new Impl()) {}
Qwen3VLVisionEncoder::~Qwen3VLVisionEncoder() { delete impl_; }

bool Qwen3VLVisionEncoder::is_loaded() const noexcept { return impl_->loaded; }
size_t Qwen3VLVisionEncoder::weight_vram_bytes() const noexcept { return impl_->weight_bytes; }
void Qwen3VLVisionEncoder::unload() noexcept { impl_->unload(); }

bool Qwen3VLVisionEncoder::load(const std::string& safetensors_path, std::string* err_out) {
    impl_->unload();

    SafetensorsFile sf;
    if (!sf.open(safetensors_path, err_out)) return false;

    // Copy pos_embed [2304, 1152] BF16 to host for fast bilinear interpolation
    const TensorInfo* ti_pos = sf.find("model.visual.pos_embed.weight");
    if (!ti_pos || ti_pos->dtype != DType::BF16 || ti_pos->numel() != kVisPosGrid * kVisPosGrid * kVisDim) {
        if (err_out) *err_out = "Missing/mismatched model.visual.pos_embed.weight";
        return false;
    }
    impl_->h_pos_embed.resize(static_cast<size_t>(ti_pos->numel()));
    std::memcpy(impl_->h_pos_embed.data(), sf.data_ptr(*ti_pos), static_cast<size_t>(ti_pos->nbytes()));

    struct CopyItem { const uint8_t* src; size_t off; size_t nbytes; };
    std::vector<CopyItem> plan;
    size_t total_gpu = 0;

    auto req = [&](const std::string& name, size_t expected_elems, size_t& out_off) -> bool {
        const TensorInfo* ti = sf.find(name);
        if (!ti || ti->dtype != DType::BF16 || static_cast<size_t>(ti->numel()) != expected_elems) {
            if (err_out) *err_out = "Missing/mismatched vision tensor: " + name;
            return false;
        }
        out_off = total_gpu;
        const size_t nb = static_cast<size_t>(ti->nbytes());
        plan.push_back(CopyItem{sf.data_ptr(*ti), out_off, nb});
        total_gpu = align_up(out_off + nb);
        return true;
    };

    struct LinOff { size_t w = 0, b = 0; int out_f = 0, in_f = 0; };
    struct LnOff { size_t w = 0, b = 0; };
    struct BlkOff { LnOff n1, n2; LinOff qkv, proj, fc1, fc2; };
    struct MrgOff { LnOff n; LinOff fc1, fc2; };

    auto req_lin = [&](const std::string& pfx, int out_f, int in_f, LinOff& lo) -> bool {
        lo.out_f = out_f;
        lo.in_f = in_f;
        return req(pfx + ".weight", static_cast<size_t>(out_f) * in_f, lo.w) &&
               req(pfx + ".bias", static_cast<size_t>(out_f), lo.b);
    };
    auto req_ln = [&](const std::string& pfx, int dim, LnOff& lo) -> bool {
        return req(pfx + ".weight", static_cast<size_t>(dim), lo.w) &&
               req(pfx + ".bias", static_cast<size_t>(dim), lo.b);
    };

    LinOff o_patch;
    BlkOff o_blk[kVisDepth];
    MrgOff o_merger, o_ds[3];

    if (!req_lin("model.visual.patch_embed.proj", kVisDim, 3 * 2 * 16 * 16, o_patch)) return false;
    for (int i = 0; i < kVisDepth; ++i) {
        const std::string p = "model.visual.blocks." + std::to_string(i);
        if (!req_ln(p + ".norm1", kVisDim, o_blk[i].n1) ||
            !req_ln(p + ".norm2", kVisDim, o_blk[i].n2) ||
            !req_lin(p + ".attn.qkv", 3 * kVisDim, kVisDim, o_blk[i].qkv) ||
            !req_lin(p + ".attn.proj", kVisDim, kVisDim, o_blk[i].proj) ||
            !req_lin(p + ".mlp.linear_fc1", kVisMlp, kVisDim, o_blk[i].fc1) ||
            !req_lin(p + ".mlp.linear_fc2", kVisDim, kVisMlp, o_blk[i].fc2)) {
            return false;
        }
    }
    if (!req_ln("model.visual.merger.norm", kVisDim, o_merger.n) ||
        !req_lin("model.visual.merger.linear_fc1", kVisMergeDim, kVisMergeDim, o_merger.fc1) ||
        !req_lin("model.visual.merger.linear_fc2", kVisOutDim, kVisMergeDim, o_merger.fc2)) {
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        const std::string p = "model.visual.deepstack_merger_list." + std::to_string(k);
        if (!req_ln(p + ".norm", kVisMergeDim, o_ds[k].n) ||
            !req_lin(p + ".linear_fc1", kVisMergeDim, kVisMergeDim, o_ds[k].fc1) ||
            !req_lin(p + ".linear_fc2", kVisOutDim, kVisMergeDim, o_ds[k].fc2)) {
            return false;
        }
    }

    if (!check_cuda(cudaMalloc(&impl_->d_weights, total_gpu), "Qwen3VLVisionEncoder cudaMalloc", err_out)) {
        impl_->unload();
        return false;
    }
    impl_->weight_bytes = total_gpu;
    for (const auto& it : plan) {
        if (!check_cuda(cudaMemcpy(impl_->d_weights + it.off, it.src, it.nbytes, cudaMemcpyHostToDevice),
                        "Qwen3VLVisionEncoder upload", err_out)) {
            impl_->unload();
            return false;
        }
    }

    auto bind_lin = [&](LinearW& lw, const LinOff& lo) {
        lw.d_w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + lo.w);
        lw.d_b = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + lo.b);
        lw.out_f = lo.out_f;
        lw.in_f = lo.in_f;
    };
    auto bind_ln = [&](LayerNormW& ln, const LnOff& lo) {
        ln.d_w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + lo.w);
        ln.d_b = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + lo.b);
    };

    bind_lin(impl_->patch_embed, o_patch);
    for (int i = 0; i < kVisDepth; ++i) {
        bind_ln(impl_->blocks[i].norm1, o_blk[i].n1);
        bind_ln(impl_->blocks[i].norm2, o_blk[i].n2);
        bind_lin(impl_->blocks[i].qkv, o_blk[i].qkv);
        bind_lin(impl_->blocks[i].proj, o_blk[i].proj);
        bind_lin(impl_->blocks[i].fc1, o_blk[i].fc1);
        bind_lin(impl_->blocks[i].fc2, o_blk[i].fc2);
    }
    bind_ln(impl_->merger.norm, o_merger.n);
    bind_lin(impl_->merger.fc1, o_merger.fc1);
    bind_lin(impl_->merger.fc2, o_merger.fc2);
    impl_->merger.postshuffle_norm = false;
    for (int k = 0; k < 3; ++k) {
        bind_ln(impl_->deepstack[k].norm, o_ds[k].n);
        bind_lin(impl_->deepstack[k].fc1, o_ds[k].fc1);
        bind_lin(impl_->deepstack[k].fc2, o_ds[k].fc2);
        impl_->deepstack[k].postshuffle_norm = true;
    }

    if (!check_cublas(cublasCreate(&impl_->cublas), "Qwen3VLVisionEncoder cublasCreate", err_out)) {
        impl_->unload();
        return false;
    }
    impl_->loaded = true;
    return true;
}

bool Qwen3VLVisionEncoder::encode_rgb_u8(
    const uint8_t* rgb_u8,
    int width,
    int height,
    Qwen3VisionOutput& out,
    std::string* err_out) {
    if (!impl_->loaded) {
        if (err_out) *err_out = "Qwen3VLVisionEncoder is not loaded";
        return false;
    }
    if ((width % 32) != 0 || (height % 32) != 0) {
        if (err_out) *err_out = "Qwen3VLVisionEncoder requires width and height divisible by 32";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    const int grid_h = height / 16;
    const int grid_w = width / 16;
    const int merged_h = grid_h / 2;
    const int merged_w = grid_w / 2;
    const int n_patches = grid_h * grid_w;
    const int n_merged = merged_h * merged_w;

    // 1. Build spatial-merge-ordered patches [n_patches, 3, 2, 16, 16] BF16,
    //    bilinearly interpolated pos_embed [n_patches, 1152] BF16,
    //    and 2D axial Vision RoPE cos/sin [n_patches, 36] FP32 on host.
    std::vector<__nv_bfloat16> h_patches(static_cast<size_t>(n_patches) * 1536ULL);
    std::vector<__nv_bfloat16> h_pos(static_cast<size_t>(n_patches) * kVisDim);
    std::vector<float> h_cos(static_cast<size_t>(n_patches) * 36ULL);
    std::vector<float> h_sin(static_cast<size_t>(n_patches) * 36ULL);

    // Precompute axial RoPE inv_freq for spatial_dim = 36 (18 freqs per axis)
    double inv_freq[18];
    for (int i = 0; i < 18; ++i) {
        inv_freq[i] = 1.0 / std::pow(10000.0, (2.0 * i) / 36.0);
    }

    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };

    int p_idx = 0;
    for (int bh = 0; bh < merged_h; ++bh) {
        for (int bw = 0; bw < merged_w; ++bw) {
            for (int mh = 0; mh < 2; ++mh) {
                for (int mw = 0; mw < 2; ++mw, ++p_idx) {
                    const int py = bh * 2 + mh;
                    const int px = bw * 2 + mw;

                    // Patch pixels: [3, 2, 16, 16] (t=0 and t=1 identical)
                    __nv_bfloat16* p_dst = h_patches.data() + static_cast<size_t>(p_idx) * 1536ULL;
                    for (int c = 0; c < 3; ++c) {
                        for (int dy = 0; dy < 16; ++dy) {
                            const int iy = py * 16 + dy;
                            for (int dx = 0; dx < 16; ++dx) {
                                const int ix = px * 16 + dx;
                                const float val = (static_cast<float>(rgb_u8[(static_cast<size_t>(iy) * width + ix) * 3ULL + c]) / 127.5f) - 1.0f;
                                const __nv_bfloat16 bv = __float2bfloat16(val);
                                p_dst[(c * 2 + 0) * 256 + dy * 16 + dx] = bv;
                                p_dst[(c * 2 + 1) * 256 + dy * 16 + dx] = bv;
                            }
                        }
                    }

                    // Bilinear pos_embed interpolation from 48x48 grid (align_corners=True)
                    const float fy = (grid_h > 1) ? (static_cast<float>(py) * (kVisPosGrid - 1) / static_cast<float>(grid_h - 1)) : 0.0f;
                    const float fx = (grid_w > 1) ? (static_cast<float>(px) * (kVisPosGrid - 1) / static_cast<float>(grid_w - 1)) : 0.0f;
                    const int y0 = std::min(static_cast<int>(fy), kVisPosGrid - 1);
                    const int x0 = std::min(static_cast<int>(fx), kVisPosGrid - 1);
                    const int y1 = std::min(y0 + 1, kVisPosGrid - 1);
                    const int x1 = std::min(x0 + 1, kVisPosGrid - 1);
                    const float wy1 = fy - y0, wy0 = 1.0f - wy1;
                    const float wx1 = fx - x0, wx0 = 1.0f - wx1;

                    const uint16_t* e00 = impl_->h_pos_embed.data() + static_cast<size_t>(y0 * kVisPosGrid + x0) * kVisDim;
                    const uint16_t* e01 = impl_->h_pos_embed.data() + static_cast<size_t>(y0 * kVisPosGrid + x1) * kVisDim;
                    const uint16_t* e10 = impl_->h_pos_embed.data() + static_cast<size_t>(y1 * kVisPosGrid + x0) * kVisDim;
                    const uint16_t* e11 = impl_->h_pos_embed.data() + static_cast<size_t>(y1 * kVisPosGrid + x1) * kVisDim;
                    __nv_bfloat16* pos_dst = h_pos.data() + static_cast<size_t>(p_idx) * kVisDim;
                    for (int d = 0; d < kVisDim; ++d) {
                        const float v = (wy0 * wx0) * bf16_to_f32(e00[d]) +
                                        (wy0 * wx1) * bf16_to_f32(e01[d]) +
                                        (wy1 * wx0) * bf16_to_f32(e10[d]) +
                                        (wy1 * wx1) * bf16_to_f32(e11[d]);
                        pos_dst[d] = __float2bfloat16(v);
                    }

                    // 2D axial RoPE: [h_18, w_18]
                    float* cr = h_cos.data() + static_cast<size_t>(p_idx) * 36ULL;
                    float* sr = h_sin.data() + static_cast<size_t>(p_idx) * 36ULL;
                    for (int i = 0; i < 18; ++i) {
                        const double ah = static_cast<double>(py) * inv_freq[i];
                        const double aw = static_cast<double>(px) * inv_freq[i];
                        cr[i]      = static_cast<float>(std::cos(ah));
                        sr[i]      = static_cast<float>(std::sin(ah));
                        cr[18 + i] = static_cast<float>(std::cos(aw));
                        sr[18 + i] = static_cast<float>(std::sin(aw));
                    }
                }
            }
        }
    }

    // 2. Allocate temporary GPU buffers for ViT forward
    __nv_bfloat16 *d_patches = nullptr, *d_h = nullptr, *d_pos = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    __nv_bfloat16 *d_mlp = nullptr, *d_m1 = nullptr, *d_m2 = nullptr, *d_mout = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr;

    auto cleanup = [&]() {
        if (d_patches) cudaFree(d_patches);
        if (d_h) cudaFree(d_h);
        if (d_pos) cudaFree(d_pos);
        if (d_norm) cudaFree(d_norm);
        if (d_qkv) cudaFree(d_qkv);
        if (d_q) cudaFree(d_q);
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        if (d_attn) cudaFree(d_attn);
        if (d_mlp) cudaFree(d_mlp);
        if (d_m1) cudaFree(d_m1);
        if (d_m2) cudaFree(d_m2);
        if (d_mout) cudaFree(d_mout);
        if (d_cos) cudaFree(d_cos);
        if (d_sin) cudaFree(d_sin);
    };

    if (!check_cuda(cudaMalloc(&d_patches, h_patches.size() * 2ULL), "vis patches", err_out) ||
        !check_cuda(cudaMalloc(&d_h,       static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis h", err_out) ||
        !check_cuda(cudaMalloc(&d_pos,     static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis pos", err_out) ||
        !check_cuda(cudaMalloc(&d_norm,    static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis norm", err_out) ||
        !check_cuda(cudaMalloc(&d_qkv,     static_cast<size_t>(n_patches) * 3 * kVisDim * 2ULL), "vis qkv", err_out) ||
        !check_cuda(cudaMalloc(&d_q,       static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis q", err_out) ||
        !check_cuda(cudaMalloc(&d_k,       static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis k", err_out) ||
        !check_cuda(cudaMalloc(&d_v,       static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis v", err_out) ||
        !check_cuda(cudaMalloc(&d_attn,    static_cast<size_t>(n_patches) * kVisDim * 2ULL), "vis attn", err_out) ||
        !check_cuda(cudaMalloc(&d_mlp,     static_cast<size_t>(n_patches) * kVisMlp * 2ULL), "vis mlp", err_out) ||
        !check_cuda(cudaMalloc(&d_m1,      static_cast<size_t>(n_merged) * kVisMergeDim * 2ULL), "vis m1", err_out) ||
        !check_cuda(cudaMalloc(&d_m2,      static_cast<size_t>(n_merged) * kVisMergeDim * 2ULL), "vis m2", err_out) ||
        !check_cuda(cudaMalloc(&d_mout,    static_cast<size_t>(n_merged) * kVisOutDim * 2ULL), "vis mout", err_out) ||
        !check_cuda(cudaMalloc(&d_cos,     h_cos.size() * sizeof(float)), "vis cos", err_out) ||
        !check_cuda(cudaMalloc(&d_sin,     h_sin.size() * sizeof(float)), "vis sin", err_out)) {
        cleanup();
        return false;
    }

    cudaStream_t stream = nullptr;
    cudaMemcpy(d_patches, h_patches.data(), h_patches.size() * 2ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos,     h_pos.data(),     h_pos.size() * 2ULL,     cudaMemcpyHostToDevice);
    cudaMemcpy(d_cos,     h_cos.data(),     h_cos.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin,     h_sin.data(),     h_sin.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Patch embed + pos_embed
    if (!impl_->run_linear(impl_->patch_embed, d_patches, d_h, d_pos, n_patches, stream, err_out)) {
        cleanup();
        return false;
    }

    out.num_merged_tokens = n_merged;
    out.merged_h = merged_h;
    out.merged_w = merged_w;
    out.out_dim = kVisOutDim;
    out.deepstack_bf16.resize(3);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kVisHeadDim));
    int ds_idx = 0;

    for (int i = 0; i < kVisDepth; ++i) {
        const auto& blk = impl_->blocks[i];

        // Attention
        q3v_layernorm_bf16_kernel<<<n_patches, 256, 0, stream>>>(d_h, blk.norm1.d_w, blk.norm1.d_b, d_norm, kVisDim, 1e-6f);
        if (!impl_->run_linear(blk.qkv, d_norm, d_qkv, nullptr, n_patches, stream, err_out)) { cleanup(); return false; }
        q3v_split_qkv_rope_72_kernel<<<dim3(n_patches, kVisHeads), 36, 0, stream>>>(
            d_qkv, d_q, d_k, d_v, d_cos, d_sin, kVisHeads);
        q3v_bidir_attn_72_kernel<<<dim3(n_patches, kVisHeads), 128, 0, stream>>>(
            d_q, d_k, d_v, d_attn, n_patches, kVisHeads, attn_scale);
        if (!impl_->run_linear(blk.proj, d_attn, d_norm, d_h, n_patches, stream, err_out)) { cleanup(); return false; }
        std::swap(d_h, d_norm);

        // MLP
        q3v_layernorm_bf16_kernel<<<n_patches, 256, 0, stream>>>(d_h, blk.norm2.d_w, blk.norm2.d_b, d_norm, kVisDim, 1e-6f);
        if (!impl_->run_linear(blk.fc1, d_norm, d_mlp, nullptr, n_patches, stream, err_out)) { cleanup(); return false; }
        const size_t mlp_n = static_cast<size_t>(n_patches) * kVisMlp;
        q3v_gelu_tanh_inplace_bf16_kernel<<<static_cast<int>((mlp_n + 255ULL) / 256ULL), 256, 0, stream>>>(d_mlp, mlp_n);
        if (!impl_->run_linear(blk.fc2, d_mlp, d_norm, d_h, n_patches, stream, err_out)) { cleanup(); return false; }
        std::swap(d_h, d_norm);

        // DeepStack capture at blocks 8, 16, 24
        if (ds_idx < 3 && i == kDeepStackDepths[ds_idx]) {
            if (!impl_->run_merger(impl_->deepstack[ds_idx], d_h, d_m1, d_m2, d_mout, n_patches, stream, err_out)) {
                cleanup();
                return false;
            }
            out.deepstack_bf16[ds_idx].resize(static_cast<size_t>(n_merged) * kVisOutDim);
            cudaMemcpy(out.deepstack_bf16[ds_idx].data(), d_mout,
                       out.deepstack_bf16[ds_idx].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            ++ds_idx;
        }
    }

    // Final patch merger
    if (!impl_->run_merger(impl_->merger, d_h, d_m1, d_m2, d_mout, n_patches, stream, err_out)) {
        cleanup();
        return false;
    }
    out.pooler_bf16.resize(static_cast<size_t>(n_merged) * kVisOutDim);
    if (!check_cuda(cudaMemcpy(out.pooler_bf16.data(), d_mout,
                               out.pooler_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                    "Qwen3VLVisionEncoder download pooler", err_out)) {
        cleanup();
        return false;
    }

    cleanup();
    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace fk
