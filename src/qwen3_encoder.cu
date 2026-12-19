#include "fk/qwen3_encoder.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace fk {

namespace {

inline size_t align_up(size_t n, size_t alignment) noexcept {
    return (n + alignment - 1) & ~(alignment - 1);
}

bool check_cuda(cudaError_t err, const char* context, std::string* err_out) {
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << context << ": CUDA error " << static_cast<int>(err)
            << " (" << cudaGetErrorString(err) << ")";
        *err_out = oss.str();
    }
    return false;
}

bool check_cublas(cublasStatus_t st, const char* context, std::string* err_out) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << context << ": cuBLAS error " << static_cast<int>(st);
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// CUDA Kernels for Qwen3-VL-4B FP8 Text Backbone
// ============================================================================

__device__ __forceinline__ __nv_bfloat162 fp8x2_e4m3_to_bf16x2(__nv_fp8x2_storage_t raw_pair) {
    const __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(raw_pair, __NV_E4M3);
    const __half2 h2(h2_raw);
    const float2 f2 = __half22float2(h2);
    return __float22bfloat162_rn(f2);
}

// High-bandwidth vectorized FP8 E4M3 -> BF16 conversion (16 elements per thread).
// Note: Every finite FP8 E4M3 value is represented bit-exactly in BF16 (zero precision loss).
// Fast online BF16 -> FP8 E4M3 quantization on GPU (used for 8B BF16 TE to eliminate WDDM PCIe spill).
__global__ void quant_bf16_to_fp8_e4m3_scalar_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float inv_scale,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const float v = fminf(fmaxf(__bfloat162float(src[idx]) * inv_scale, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q(v);
    dst[idx] = *reinterpret_cast<const uint8_t*>(&q);
}

__global__ void q3_reduce_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    size_t n_elems,
    unsigned int* __restrict__ amax_bits) {
    float local_max = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_elems; i += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) atomicMax(amax_bits, __float_as_uint(t));
    }
}

__global__ void dequant_fp8_e4m3_to_bf16_vec16_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_vec16) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec16) return;

    const uint4 in_u4 = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {in_u4.x, in_u4.y, in_u4.z, in_u4.w};

    __nv_bfloat162 out_pairs[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xFFFFu);
        const __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        out_pairs[2 * i + 0] = fp8x2_e4m3_to_bf16x2(lo);
        out_pairs[2 * i + 1] = fp8x2_e4m3_to_bf16x2(hi);
    }

    uint4 out0, out1;
    memcpy(&out0, &out_pairs[0], sizeof(uint4));
    memcpy(&out1, &out_pairs[4], sizeof(uint4));
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
    dst_u4[2 * idx + 0] = out0;
    dst_u4[2 * idx + 1] = out1;
}

__global__ void dequant_fp8_e4m3_to_bf16_scalar_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const __half_raw h_raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src[idx]), __NV_E4M3);
    dst[idx] = __float2bfloat16(__half2float(__half(h_raw)));
}

// Standard multiplicative RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight
// Grid: (L), Block: (256)
__global__ void rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int hidden_size,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* y_row = y + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += blockDim.x) {
        const float v = __bfloat162float(x_row[d]);
        sum_sq += v * v;
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }

    __shared__ float warp_sums[8];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp_id == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            total_sq += __shfl_xor_sync(0xffffffffu, total_sq, offset);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (int d = tid; d < hidden_size; d += blockDim.x) {
        const float v = __bfloat162float(x_row[d]);
        const float w = __bfloat162float(weight[d]);
        y_row[d] = __float2bfloat16(v * inv_rms * w);
    }
}

// Precompute NeoX RoPE cos/sin tables [L, head_dim/2] in FP64 -> FP32.
// For pure text in Qwen3-VL, all 3 MRoPE position coordinates equal `pos`.
__global__ void precompute_rope_tables_kernel(
    float* __restrict__ cos_table,
    float* __restrict__ sin_table,
    int seq_len,
    int half_dim,
    double rope_theta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_len * half_dim;
    if (idx >= total) return;

    const int pos = idx / half_dim;
    const int i = idx % half_dim;
    const double exponent = (2.0 * static_cast<double>(i)) / static_cast<double>(half_dim * 2);
    const double inv_freq = 1.0 / pow(rope_theta, exponent);
    const double angle = static_cast<double>(pos) * inv_freq;
    cos_table[idx] = static_cast<float>(cos(angle));
    sin_table[idx] = static_cast<float>(sin(angle));
}

// Fused Per-Head RMSNorm (before RoPE) + NeoX Half-Split RoPE for head_dim == 128.
// Grid: (seq_len, num_heads), Block: (32) (1 warp per token-head).
__global__ void qk_norm_and_neox_rope_128_kernel(
    __nv_bfloat16* __restrict__ x,          // [L, num_heads, 128]
    const __nv_bfloat16* __restrict__ norm_w, // [128]
    const float* __restrict__ cos_table,    // [L, 64]
    const float* __restrict__ sin_table,    // [L, 64]
    int num_heads,
    float eps) {
    const int pos = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x; // 0..31

    __nv_bfloat16* ptr = x + (static_cast<size_t>(pos) * num_heads + h) * 128;

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;

    float v0 = __bfloat162float(ptr[d0]);
    float v1 = __bfloat162float(ptr[d1]);
    float v2 = __bfloat162float(ptr[d2]);
    float v3 = __bfloat162float(ptr[d3]);

    float sum_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    // Per-head QK RMSNorm (applied BEFORE RoPE)
    v0 *= inv_rms * __bfloat162float(norm_w[d0]);
    v1 *= inv_rms * __bfloat162float(norm_w[d1]);
    v2 *= inv_rms * __bfloat162float(norm_w[d2]);
    v3 *= inv_rms * __bfloat162float(norm_w[d3]);

    // NeoX half-split RoPE: pairs (d0, d0+64) and (d1, d1+64)
    const float* cos_row = cos_table + static_cast<size_t>(pos) * 64;
    const float* sin_row = sin_table + static_cast<size_t>(pos) * 64;
    const float c0 = cos_row[d0];
    const float s0 = sin_row[d0];
    const float c1 = cos_row[d1];
    const float s1 = sin_row[d1];

    const float r0 = v0 * c0 - v2 * s0;
    const float r2 = v2 * c0 + v0 * s0;
    const float r1 = v1 * c1 - v3 * s1;
    const float r3 = v3 * c1 + v1 * s1;

    ptr[d0] = __float2bfloat16(r0);
    ptr[d1] = __float2bfloat16(r1);
    ptr[d2] = __float2bfloat16(r2);
    ptr[d3] = __float2bfloat16(r3);
}

// Tiled Online-Softmax Causal Grouped-Query Attention (4:1 GQA, head_dim = 128).
// Each block handles 1 query position `t` and 1 KV head `hkv` (all 4 sharing Q heads via 4 warps).
// Grid: (seq_len, num_kv_heads), Block: (128).
__global__ void causal_gqa_attention_128_kernel(
    const __nv_bfloat16* __restrict__ Q, // [L, 32, 128]
    const __nv_bfloat16* __restrict__ K, // [L, 8, 128]
    const __nv_bfloat16* __restrict__ V, // [L, 8, 128]
    __nv_bfloat16* __restrict__ O,       // [L, 32, 128]
    int num_q_heads,
    int num_kv_heads,
    float attn_scale) {
    constexpr int BK = 16;
    __shared__ __nv_bfloat16 sK[BK][128];
    __shared__ __nv_bfloat16 sV[BK][128];

    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;    // 0..127
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;      // 0..31

    const int group_size = num_q_heads / num_kv_heads; // 4
    const int hq = hkv * group_size + warp_id;

    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * num_q_heads + hq) * 128;
    const float q0 = __bfloat162float(q_ptr[lane]);
    const float q1 = __bfloat162float(q_ptr[lane + 32]);
    const float q2 = __bfloat162float(q_ptr[lane + 64]);
    const float q3 = __bfloat162float(q_ptr[lane + 96]);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_val = -FLT_MAX;
    float l_val = 0.0f;

    for (int k_start = 0; k_start <= t; k_start += BK) {
        const int tile_len = min(BK, t + 1 - k_start);

        for (int j = 0; j < tile_len; ++j) {
            const size_t kv_off = (static_cast<size_t>(k_start + j) * num_kv_heads + hkv) * 128 + tid;
            sK[j][tid] = K[kv_off];
            sV[j][tid] = V[kv_off];
        }
        __syncthreads();

        for (int j = 0; j < tile_len; ++j) {
            float dot = q0 * __bfloat162float(sK[j][lane]) +
                        q1 * __bfloat162float(sK[j][lane + 32]) +
                        q2 * __bfloat162float(sK[j][lane + 64]) +
                        q3 * __bfloat162float(sK[j][lane + 96]);

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }

            const float score = dot * attn_scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - m_new);
            const float p = expf(score - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            o0 = o0 * alpha + p * __bfloat162float(sV[j][lane]);
            o1 = o1 * alpha + p * __bfloat162float(sV[j][lane + 32]);
            o2 = o2 * alpha + p * __bfloat162float(sV[j][lane + 64]);
            o3 = o3 * alpha + p * __bfloat162float(sV[j][lane + 96]);
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l_val;
    __nv_bfloat16* o_ptr = O + (static_cast<size_t>(t) * num_q_heads + hq) * 128;
    o_ptr[lane]      = __float2bfloat16(o0 * inv_l);
    o_ptr[lane + 32] = __float2bfloat16(o1 * inv_l);
    o_ptr[lane + 64] = __float2bfloat16(o2 * inv_l);
    o_ptr[lane + 96] = __float2bfloat16(o3 * inv_l);
}

// In-place SwiGLU elementwise activation: gate[i] = silu(gate[i]) * up[i]
__global__ void swiglu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n_pairs) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;

    __nv_bfloat162* gate2 = reinterpret_cast<__nv_bfloat162*>(gate);
    const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(up);

    const float2 g = __bfloat1622float2(gate2[idx]);
    const float2 u = __bfloat1622float2(up2[idx]);

    const float s_x = g.x / (1.0f + expf(-g.x));
    const float s_y = g.y / (1.0f + expf(-g.y));
    gate2[idx] = __float22bfloat162_rn(make_float2(s_x * u.x, s_y * u.y));
}

// Copy tapped hidden state h[drop_prefix + t_out, :] -> out[(t_out * 12 + slot) * D + :]
// Vectorized uint4 (8 BF16 elements per thread). D = 2560 -> 320 uint4 per row.
__global__ void tap_hidden_state_bf16_kernel(
    const __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ out,
    int drop_prefix,
    int l_out,
    int slot,
    int num_slots,
    int hidden_size) {
    const int t_out = blockIdx.x;
    if (t_out >= l_out) return;

    const int vec_per_row = hidden_size / 8;
    const uint4* src_row = reinterpret_cast<const uint4*>(
        h + static_cast<size_t>(drop_prefix + t_out) * hidden_size);
    uint4* dst_row = reinterpret_cast<uint4*>(
        out + (static_cast<size_t>(t_out) * num_slots + slot) * hidden_size);

    for (int v = threadIdx.x; v < vec_per_row; v += blockDim.x) {
        dst_row[v] = src_row[v];
    }
}

} // namespace

// ============================================================================
// Qwen3TextEncoder Implementation
// ============================================================================

Qwen3TextEncoder::~Qwen3TextEncoder() {
    unload();
}

void Qwen3TextEncoder::unload() noexcept {
    if (d_weights_) {
        cudaFree(d_weights_);
        d_weights_ = nullptr;
    }
    if (d_workspace_) {
        cudaFree(d_workspace_);
        d_workspace_ = nullptr;
    }
    if (cublas_handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    safetensors_.close();

    embed_tokens_host_ = nullptr;
    cpu_embed_bytes_ = 0;
    weight_vram_bytes_ = 0;
    workspace_vram_bytes_ = 0;
    workspace_max_seq_len_ = 0;
    rope_cached_seq_len_ = 0;

    d_dequant_w_ = nullptr;
    d_h_ = nullptr;
    d_xnorm_ = nullptr;
    d_q_ = nullptr;
    d_k_ = nullptr;
    d_v_ = nullptr;
    d_attn_ctx_ = nullptr;
    d_gate_ = nullptr;
    d_up_ = nullptr;
    d_rope_cos_ = nullptr;
    d_rope_sin_ = nullptr;

    layers_.clear();
    host_embed_stage_.clear();
    loaded_ = false;
}

size_t Qwen3TextEncoder::output_bytes(int num_input_tokens, int drop_prefix) const noexcept {
    if (num_input_tokens <= drop_prefix) return 0;
    const size_t l_out = static_cast<size_t>(num_input_tokens - drop_prefix);
    const size_t layers_out = (cfg_.output_mode == Qwen3OutputMode::LastLayerPreNorm)
                                  ? 1ULL
                                  : static_cast<size_t>(Qwen3TextConfig::kNumTappedLayers);
    return l_out * layers_out * static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t);
}

bool Qwen3TextEncoder::allocate_workspace(int seq_len, std::string* err_out) {
    if (d_workspace_ && seq_len <= workspace_max_seq_len_) {
        return true;
    }
    if (d_workspace_) {
        cudaFree(d_workspace_);
        d_workspace_ = nullptr;
        workspace_vram_bytes_ = 0;
        workspace_max_seq_len_ = 0;
        rope_cached_seq_len_ = 0;
    }

    const int max_L = std::max(seq_len, 64);
    constexpr size_t kAlign = 256;

    const size_t max_w_elems = static_cast<size_t>(cfg_.intermediate_size) * cfg_.hidden_size;
    const size_t sz_dequant_w = cfg_.is_bf16 ? 0ULL : align_up(max_w_elems * sizeof(uint16_t), kAlign);
    const size_t sz_h         = align_up(static_cast<size_t>(max_L) * cfg_.hidden_size * sizeof(uint16_t), kAlign);
    const size_t sz_xnorm     = align_up(static_cast<size_t>(max_L) * cfg_.hidden_size * sizeof(uint16_t), kAlign);
    const size_t sz_q         = align_up(static_cast<size_t>(max_L) * cfg_.q_dim() * sizeof(uint16_t), kAlign);
    const size_t sz_k         = align_up(static_cast<size_t>(max_L) * cfg_.kv_dim() * sizeof(uint16_t), kAlign);
    const size_t sz_v         = align_up(static_cast<size_t>(max_L) * cfg_.kv_dim() * sizeof(uint16_t), kAlign);
    const size_t sz_attn_ctx  = align_up(static_cast<size_t>(max_L) * cfg_.q_dim() * sizeof(uint16_t), kAlign);
    const size_t sz_gate      = align_up(static_cast<size_t>(max_L) * cfg_.intermediate_size * sizeof(uint16_t), kAlign);
    const size_t sz_up        = align_up(static_cast<size_t>(max_L) * cfg_.intermediate_size * sizeof(uint16_t), kAlign);
    const size_t sz_rope_cos  = align_up(static_cast<size_t>(max_L) * (cfg_.head_dim / 2) * sizeof(float), kAlign);
    const size_t sz_rope_sin  = align_up(static_cast<size_t>(max_L) * (cfg_.head_dim / 2) * sizeof(float), kAlign);

    const size_t total = sz_dequant_w + sz_h + sz_xnorm + sz_q + sz_k + sz_v +
                         sz_attn_ctx + sz_gate + sz_up + sz_rope_cos + sz_rope_sin;

    if (!check_cuda(cudaMalloc(&d_workspace_, total), "Qwen3TextEncoder::allocate_workspace cudaMalloc", err_out)) {
        return false;
    }

    size_t off = 0;
    auto take = [&](size_t sz) -> uint8_t* {
        uint8_t* p = d_workspace_ + off;
        off += sz;
        return p;
    };

    d_dequant_w_ = (sz_dequant_w > 0) ? take(sz_dequant_w) : nullptr;
    d_h_         = take(sz_h);
    d_xnorm_     = take(sz_xnorm);
    d_q_         = take(sz_q);
    d_k_         = take(sz_k);
    d_v_         = take(sz_v);
    d_attn_ctx_  = take(sz_attn_ctx);
    d_gate_      = take(sz_gate);
    d_up_        = take(sz_up);
    d_rope_cos_  = reinterpret_cast<float*>(take(sz_rope_cos));
    d_rope_sin_  = reinterpret_cast<float*>(take(sz_rope_sin));

    workspace_vram_bytes_ = total;
    workspace_max_seq_len_ = max_L;
    rope_cached_seq_len_ = 0;
    return true;
}

bool Qwen3TextEncoder::load(
    const std::string& safetensors_path,
    int max_seq_len,
    std::string* err_out,
    Qwen3OutputMode output_mode) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();

    if (!safetensors_.open(safetensors_path, err_out)) {
        return false;
    }

    // 1. Auto-detect prefix (`model.language_model.` for HF/Diffusers Qwen3-VL vs `model.` for ComfyUI)
    std::string model_prefix = "model.";
    const TensorInfo* embed_info = safetensors_.find("model.embed_tokens.weight");
    if (!embed_info) {
        embed_info = safetensors_.find("model.language_model.embed_tokens.weight");
        model_prefix = "model.language_model.";
    }
    if (!embed_info) {
        if (err_out) *err_out = "Missing embed_tokens.weight (checked model.* and model.language_model.*)";
        unload();
        return false;
    }
    if (embed_info->dtype != DType::BF16 || embed_info->shape.size() != 2) {
        if (err_out) *err_out = "Unexpected dtype/rank for embed_tokens.weight";
        unload();
        return false;
    }

    // Auto-detect architecture dimensions & weight dtype (FP8 vs BF16) from layer 0
    cfg_ = Qwen3TextConfig{};
    cfg_.vocab_size = static_cast<int>(embed_info->shape[0]);
    cfg_.hidden_size = static_cast<int>(embed_info->shape[1]);
    cfg_.output_mode = output_mode;
    cfg_.num_layers_run = (output_mode == Qwen3OutputMode::LastLayerPreNorm) ? 36 : 35;

    const TensorInfo* probe_q = safetensors_.find(model_prefix + "layers.0.self_attn.q_proj.weight");
    const TensorInfo* probe_gate = safetensors_.find(model_prefix + "layers.0.mlp.gate_proj.weight");
    if (!probe_q || !probe_gate || probe_q->shape.size() != 2 || probe_gate->shape.size() != 2) {
        if (err_out) *err_out = "Missing layer 0 q_proj/gate_proj in text encoder checkpoint";
        unload();
        return false;
    }
    cfg_.intermediate_size = static_cast<int>(probe_gate->shape[0]);
    const bool file_is_bf16 = (probe_q->dtype == DType::BF16);
    const DType linear_dtype = file_is_bf16 ? DType::BF16 : DType::F8_E4M3;
    // Online BF16 -> FP8 E4M3 quantization for 8B BF16 TE so all 36 layers stay 100% resident in 16 GB VRAM
    // (eliminates WDDM PCIe spilling: ~15.1 GiB -> ~7.55 GiB).
    const bool online_fp8 = file_is_bf16 && (cfg_.hidden_size >= 4096);
    cfg_.is_bf16 = file_is_bf16 && !online_fp8;

    embed_tokens_host_ = reinterpret_cast<const uint16_t*>(safetensors_.data_ptr(*embed_info));
    cpu_embed_bytes_ = static_cast<size_t>(embed_info->nbytes());

    // 2. Plan contiguous GPU allocation for layers 0..(num_layers_run-1)
    //    (skips model.visual.*, lm_head.*, and model.norm.*)
    struct CopyItem {
        const uint8_t* host_ptr = nullptr;
        size_t gpu_offset = 0;
        size_t nbytes = 0;
        bool quant_fp8 = false;
        size_t numel = 0;
        float* scale_out = nullptr;
    };
    std::vector<CopyItem> copy_plan;
    copy_plan.reserve(static_cast<size_t>(cfg_.num_layers_run) * 11);

    constexpr size_t kAlign = 256;
    size_t total_gpu_bytes = 0;

    auto require_tensor = [&](const std::string& name, DType expected_dt,
                              std::initializer_list<int64_t> expected_shape) -> const TensorInfo* {
        const TensorInfo* ti = safetensors_.find(name);
        if (!ti) {
            if (err_out) *err_out = "Missing required tensor: " + name;
            return nullptr;
        }
        if (ti->dtype != expected_dt) {
            if (err_out) {
                *err_out = "DType mismatch for " + name + ": expected " +
                           dtype_name(expected_dt) + ", got " + dtype_name(ti->dtype);
            }
            return nullptr;
        }
        if (ti->shape.size() != expected_shape.size()) {
            if (err_out) *err_out = "Rank mismatch for " + name;
            return nullptr;
        }
        size_t idx = 0;
        for (int64_t dim : expected_shape) {
            if (ti->shape[idx++] != dim) {
                if (err_out) *err_out = "Shape mismatch for " + name;
                return nullptr;
            }
        }
        return ti;
    };

    auto schedule_gpu_copy = [&](const TensorInfo* ti, bool quant_fp8 = false, float* scale_out = nullptr) -> size_t {
        const size_t offset = total_gpu_bytes;
        const size_t nbytes = quant_fp8 ? static_cast<size_t>(ti->numel()) : static_cast<size_t>(ti->nbytes());
        copy_plan.push_back(CopyItem{safetensors_.data_ptr(*ti), offset, nbytes, quant_fp8, static_cast<size_t>(ti->numel()), scale_out});
        total_gpu_bytes = align_up(offset + nbytes, kAlign);
        return offset;
    };

    auto read_scalar_f32 = [&](const std::string& name, float& out_val) -> bool {
        const TensorInfo* ti = require_tensor(name, DType::F32, {});
        if (!ti) return false;
        const uint8_t* ptr = safetensors_.data_ptr(*ti);
        memcpy(&out_val, ptr, sizeof(float));
        return true;
    };

    struct LayerOffsets {
        size_t input_ln = 0;
        size_t post_ln = 0;
        size_t q_norm = 0;
        size_t k_norm = 0;
        size_t q_w = 0, k_w = 0, v_w = 0, o_w = 0;
        size_t gate_w = 0, up_w = 0, down_w = 0;
        float q_s = 1.f, k_s = 1.f, v_s = 1.f, o_s = 1.f;
        float gate_s = 1.f, up_s = 1.f, down_s = 1.f;
    };
    std::vector<LayerOffsets> offsets(cfg_.num_layers_run);

    for (int i = 0; i < cfg_.num_layers_run; ++i) {
        const std::string pfx = model_prefix + "layers." + std::to_string(i) + ".";
        LayerOffsets& lo = offsets[i];

        const TensorInfo* ti_in_ln = require_tensor(pfx + "input_layernorm.weight", DType::BF16, {cfg_.hidden_size});
        const TensorInfo* ti_po_ln = require_tensor(pfx + "post_attention_layernorm.weight", DType::BF16, {cfg_.hidden_size});
        const TensorInfo* ti_q_nm  = require_tensor(pfx + "self_attn.q_norm.weight", DType::BF16, {cfg_.head_dim});
        const TensorInfo* ti_k_nm  = require_tensor(pfx + "self_attn.k_norm.weight", DType::BF16, {cfg_.head_dim});

        const TensorInfo* ti_q_w    = require_tensor(pfx + "self_attn.q_proj.weight", linear_dtype, {cfg_.q_dim(), cfg_.hidden_size});
        const TensorInfo* ti_k_w    = require_tensor(pfx + "self_attn.k_proj.weight", linear_dtype, {cfg_.kv_dim(), cfg_.hidden_size});
        const TensorInfo* ti_v_w    = require_tensor(pfx + "self_attn.v_proj.weight", linear_dtype, {cfg_.kv_dim(), cfg_.hidden_size});
        const TensorInfo* ti_o_w    = require_tensor(pfx + "self_attn.o_proj.weight", linear_dtype, {cfg_.hidden_size, cfg_.q_dim()});
        const TensorInfo* ti_gate_w = require_tensor(pfx + "mlp.gate_proj.weight", linear_dtype, {cfg_.intermediate_size, cfg_.hidden_size});
        const TensorInfo* ti_up_w   = require_tensor(pfx + "mlp.up_proj.weight", linear_dtype, {cfg_.intermediate_size, cfg_.hidden_size});
        const TensorInfo* ti_down_w = require_tensor(pfx + "mlp.down_proj.weight", linear_dtype, {cfg_.hidden_size, cfg_.intermediate_size});

        if (!ti_in_ln || !ti_po_ln || !ti_q_nm || !ti_k_nm ||
            !ti_q_w || !ti_k_w || !ti_v_w || !ti_o_w || !ti_gate_w || !ti_up_w || !ti_down_w) {
            unload();
            return false;
        }

        if (!file_is_bf16) {
            if (!read_scalar_f32(pfx + "self_attn.q_proj.weight_scale", lo.q_s) ||
                !read_scalar_f32(pfx + "self_attn.k_proj.weight_scale", lo.k_s) ||
                !read_scalar_f32(pfx + "self_attn.v_proj.weight_scale", lo.v_s) ||
                !read_scalar_f32(pfx + "self_attn.o_proj.weight_scale", lo.o_s) ||
                !read_scalar_f32(pfx + "mlp.gate_proj.weight_scale", lo.gate_s) ||
                !read_scalar_f32(pfx + "mlp.up_proj.weight_scale", lo.up_s) ||
                !read_scalar_f32(pfx + "mlp.down_proj.weight_scale", lo.down_s)) {
                unload();
                return false;
            }
        }

        lo.input_ln = schedule_gpu_copy(ti_in_ln);
        lo.post_ln  = schedule_gpu_copy(ti_po_ln);
        lo.q_norm   = schedule_gpu_copy(ti_q_nm);
        lo.k_norm   = schedule_gpu_copy(ti_k_nm);
        lo.q_w      = schedule_gpu_copy(ti_q_w,    online_fp8, &lo.q_s);
        lo.k_w      = schedule_gpu_copy(ti_k_w,    online_fp8, &lo.k_s);
        lo.v_w      = schedule_gpu_copy(ti_v_w,    online_fp8, &lo.v_s);
        lo.o_w      = schedule_gpu_copy(ti_o_w,    online_fp8, &lo.o_s);
        lo.gate_w   = schedule_gpu_copy(ti_gate_w, online_fp8, &lo.gate_s);
        lo.up_w     = schedule_gpu_copy(ti_up_w,   online_fp8, &lo.up_s);
        lo.down_w   = schedule_gpu_copy(ti_down_w, online_fp8, &lo.down_s);
    }

    // 3. Allocate contiguous GPU weight buffer and upload all layers
    if (!check_cuda(cudaMalloc(&d_weights_, total_gpu_bytes), "Qwen3TextEncoder::load cudaMalloc weights", err_out)) {
        unload();
        return false;
    }
    weight_vram_bytes_ = total_gpu_bytes;

    __nv_bfloat16* d_quant_tmp = nullptr;
    unsigned int* d_amax_tmp = nullptr;
    size_t quant_tmp_elems = 0;
    if (online_fp8) {
        for (const auto& item : copy_plan) {
            if (item.quant_fp8) quant_tmp_elems = std::max(quant_tmp_elems, item.numel);
        }
        if (!check_cuda(cudaMalloc(&d_quant_tmp, quant_tmp_elems * sizeof(__nv_bfloat16)), "Qwen3TextEncoder online_fp8 tmp", err_out) ||
            !check_cuda(cudaMalloc(&d_amax_tmp, sizeof(unsigned int)), "Qwen3TextEncoder online_fp8 amax", err_out)) {
            if (d_quant_tmp) cudaFree(d_quant_tmp);
            if (d_amax_tmp) cudaFree(d_amax_tmp);
            unload();
            return false;
        }
    }

    for (const auto& item : copy_plan) {
        if (!item.quant_fp8) {
            if (!check_cuda(cudaMemcpy(d_weights_ + item.gpu_offset, item.host_ptr, item.nbytes, cudaMemcpyHostToDevice),
                            "Qwen3TextEncoder::load cudaMemcpy weight", err_out)) {
                if (d_quant_tmp) cudaFree(d_quant_tmp);
                if (d_amax_tmp) cudaFree(d_amax_tmp);
                unload();
                return false;
            }
        } else {
            const size_t src_bytes = item.numel * sizeof(__nv_bfloat16);
            if (!check_cuda(cudaMemcpy(d_quant_tmp, item.host_ptr, src_bytes, cudaMemcpyHostToDevice),
                            "Qwen3TextEncoder online_fp8 upload", err_out)) {
                cudaFree(d_quant_tmp);
                cudaFree(d_amax_tmp);
                unload();
                return false;
            }
            cudaMemset(d_amax_tmp, 0, sizeof(unsigned int));
            constexpr int kThreads = 256;
            const int red_blocks = static_cast<int>(std::min<size_t>((item.numel + kThreads - 1) / kThreads, 512ULL));
            q3_reduce_amax_bf16_kernel<<<red_blocks, kThreads>>>(d_quant_tmp, item.numel, d_amax_tmp);
            unsigned int amax_bits = 0;
            cudaMemcpy(&amax_bits, d_amax_tmp, sizeof(unsigned int), cudaMemcpyDeviceToHost);
            float amax = 0.0f;
            std::memcpy(&amax, &amax_bits, sizeof(float));
            const float scale = std::max(amax, 1e-8f) / 448.0f;
            const float inv_scale = 1.0f / scale;
            const int q_blocks = static_cast<int>((item.numel + kThreads - 1) / kThreads);
            quant_bf16_to_fp8_e4m3_scalar_kernel<<<q_blocks, kThreads>>>(
                d_quant_tmp, d_weights_ + item.gpu_offset, inv_scale, item.numel);
            if (item.scale_out) *item.scale_out = scale;
        }
    }
    if (d_quant_tmp) {
        cudaDeviceSynchronize();
        cudaFree(d_quant_tmp);
    }
    if (d_amax_tmp) cudaFree(d_amax_tmp);

    layers_.resize(cfg_.num_layers_run);
    for (int i = 0; i < cfg_.num_layers_run; ++i) {
        const LayerOffsets& lo = offsets[i];
        LayerWeights& lw = layers_[i];
        lw.d_input_layernorm          = d_weights_ + lo.input_ln;
        lw.d_post_attention_layernorm = d_weights_ + lo.post_ln;
        lw.d_q_norm                   = d_weights_ + lo.q_norm;
        lw.d_k_norm                   = d_weights_ + lo.k_norm;

        lw.q_proj    = Fp8Linear{d_weights_ + lo.q_w,    lo.q_s,    cfg_.q_dim(),             cfg_.hidden_size};
        lw.k_proj    = Fp8Linear{d_weights_ + lo.k_w,    lo.k_s,    cfg_.kv_dim(),            cfg_.hidden_size};
        lw.v_proj    = Fp8Linear{d_weights_ + lo.v_w,    lo.v_s,    cfg_.kv_dim(),            cfg_.hidden_size};
        lw.o_proj    = Fp8Linear{d_weights_ + lo.o_w,    lo.o_s,    cfg_.hidden_size,         cfg_.q_dim()};
        lw.gate_proj = Fp8Linear{d_weights_ + lo.gate_w, lo.gate_s, cfg_.intermediate_size,   cfg_.hidden_size};
        lw.up_proj   = Fp8Linear{d_weights_ + lo.up_w,   lo.up_s,   cfg_.intermediate_size,   cfg_.hidden_size};
        lw.down_proj = Fp8Linear{d_weights_ + lo.down_w, lo.down_s, cfg_.hidden_size,         cfg_.intermediate_size};
    }

    // 4. Create cuBLAS handle and preallocate workspace
    cublasHandle_t handle = nullptr;
    if (!check_cublas(cublasCreate(&handle), "Qwen3TextEncoder::load cublasCreate", err_out)) {
        unload();
        return false;
    }
    cublas_handle_ = handle;

    if (!allocate_workspace(max_seq_len, err_out)) {
        unload();
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    loaded_ = true;
    return true;
}

bool Qwen3TextEncoder::run_fp8_linear(
    const Fp8Linear& lin,
    const void* d_in_bf16,
    void* d_out_bf16,
    int M,
    float beta,
    cudaStream_t stream,
    std::string* err_out) {
    const int N = lin.out_features;
    const int K = lin.in_features;
    const void* w_bf16 = lin.d_weight;

    if (!cfg_.is_bf16) {
        const size_t n_elems = static_cast<size_t>(N) * K;
        // 1. Dequantize FP8 E4M3 weight -> BF16 scratch (bit-exact lossless conversion)
        constexpr int kThreads = 256;
        if ((n_elems & 15ULL) == 0) {
            const size_t n_vec16 = n_elems >> 4;
            const int blocks = static_cast<int>((n_vec16 + kThreads - 1) / kThreads);
            dequant_fp8_e4m3_to_bf16_vec16_kernel<<<blocks, kThreads, 0, stream>>>(
                lin.d_weight,
                static_cast<__nv_bfloat16*>(d_dequant_w_),
                n_vec16);
        } else {
            const int blocks = static_cast<int>((n_elems + kThreads - 1) / kThreads);
            dequant_fp8_e4m3_to_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(
                lin.d_weight,
                static_cast<__nv_bfloat16*>(d_dequant_w_),
                n_elems);
        }
        w_bf16 = d_dequant_w_;
    }

    // 2. BF16 Tensor Core GEMM with FP32 accumulation & alpha = weight_scale (1.0f for BF16):
    // Row-major: Y[M, N] = weight_scale * (X[M, K] @ W[N, K]^T) + beta * Y[M, N]
    // Col-major: Y_cm[N, M] = weight_scale * (W_cm[K, N]^T @ X_cm[K, M]) + beta * Y_cm[N, M]
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle_);
    const float alpha = cfg_.is_bf16 ? 1.0f : lin.weight_scale;
    const cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_bf16,    CUDA_R_16BF, K,
        d_in_bf16, CUDA_R_16BF, K,
        &beta,
        d_out_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    return check_cublas(st, "Qwen3TextEncoder::run_fp8_linear cublasGemmEx", err_out);
}

bool Qwen3TextEncoder::encode_tokens(
    const std::vector<int32_t>& token_ids,
    void* d_out_bf16,
    int drop_prefix,
    cudaStream_t stream,
    TextEncodeResult* result_out,
    std::string* err_out) {
    if (!loaded_) {
        if (err_out) *err_out = "Qwen3TextEncoder is not loaded";
        return false;
    }
    if (!d_out_bf16) {
        if (err_out) *err_out = "d_out_bf16 is null";
        return false;
    }
    const int L = static_cast<int>(token_ids.size());
    if (drop_prefix < 0 || L <= drop_prefix) {
        if (err_out) {
            *err_out = "Token sequence length (" + std::to_string(L) +
                       ") must be greater than drop_prefix (" + std::to_string(drop_prefix) + ")";
        }
        return false;
    }
    const int L_out = L - drop_prefix;

    if (!allocate_workspace(L, err_out)) {
        return false;
    }

    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle_);
    if (!check_cublas(cublasSetStream(handle, stream), "cublasSetStream", err_out)) {
        return false;
    }

    // Create CUDA events for accurate GPU timing if requested
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    if (result_out) {
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_end);
        cudaEventRecord(ev_start, stream);
    }

    // 1. Gather ONLY L token embedding rows on CPU from mmap and upload to GPU d_h_
    const size_t embed_elems = static_cast<size_t>(L) * cfg_.hidden_size;
    host_embed_stage_.resize(embed_elems);
    for (int t = 0; t < L; ++t) {
        const int32_t tok_id = token_ids[static_cast<size_t>(t)];
        if (tok_id < 0 || tok_id >= cfg_.vocab_size) {
            if (err_out) *err_out = "Token ID out of range: " + std::to_string(tok_id);
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }
        const uint16_t* src_row = embed_tokens_host_ + static_cast<size_t>(tok_id) * cfg_.hidden_size;
        uint16_t* dst_row = host_embed_stage_.data() + static_cast<size_t>(t) * cfg_.hidden_size;
        memcpy(dst_row, src_row, static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t));
    }

    if (!check_cuda(cudaMemcpyAsync(d_h_, host_embed_stage_.data(),
                                    embed_elems * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Qwen3TextEncoder::encode_tokens upload embeddings", err_out)) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_end) cudaEventDestroy(ev_end);
        return false;
    }

    // 2. Ensure RoPE cos/sin table covers [0, L)
    if (L > rope_cached_seq_len_) {
        const int half_dim = cfg_.head_dim / 2; // 64
        const int total = L * half_dim;
        constexpr int kThreads = 256;
        const int blocks = (total + kThreads - 1) / kThreads;
        precompute_rope_tables_kernel<<<blocks, kThreads, 0, stream>>>(
            d_rope_cos_, d_rope_sin_, L, half_dim, cfg_.rope_theta);
        rope_cached_seq_len_ = L;
    }

    // 3. Execute 35 transformer layers (layers.0 .. layers.34), tapping 12 exact layers
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const size_t swiglu_pairs = (static_cast<size_t>(L) * cfg_.intermediate_size) / 2;
    const int swiglu_blocks = static_cast<int>((swiglu_pairs + 255) / 256);

    int next_tap_slot = 0;

    for (int layer_idx = 0; layer_idx < cfg_.num_layers_run; ++layer_idx) {
        const LayerWeights& lw = layers_[layer_idx];

        // 3a. Pre-attention RMSNorm: d_xnorm_ = RMSNorm(d_h_)
        rms_norm_bf16_kernel<<<L, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_h_),
            static_cast<const __nv_bfloat16*>(lw.d_input_layernorm),
            static_cast<__nv_bfloat16*>(d_xnorm_),
            cfg_.hidden_size,
            cfg_.rms_norm_eps);

        // 3b. Q, K, V FP8 projections
        if (!run_fp8_linear(lw.q_proj, d_xnorm_, d_q_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.k_proj, d_xnorm_, d_k_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.v_proj, d_xnorm_, d_v_, L, 0.0f, stream, err_out)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }

        // 3c. Fused Per-Head QK-RMSNorm (before RoPE) + NeoX Half-Split RoPE
        qk_norm_and_neox_rope_128_kernel<<<dim3(L, cfg_.num_q_heads), 32, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_q_),
            static_cast<const __nv_bfloat16*>(lw.d_q_norm),
            d_rope_cos_, d_rope_sin_,
            cfg_.num_q_heads,
            cfg_.rms_norm_eps);

        qk_norm_and_neox_rope_128_kernel<<<dim3(L, cfg_.num_kv_heads), 32, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_k_),
            static_cast<const __nv_bfloat16*>(lw.d_k_norm),
            d_rope_cos_, d_rope_sin_,
            cfg_.num_kv_heads,
            cfg_.rms_norm_eps);

        // 3d. Causal 4:1 GQA Attention
        causal_gqa_attention_128_kernel<<<dim3(L, cfg_.num_kv_heads), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_q_),
            static_cast<const __nv_bfloat16*>(d_k_),
            static_cast<const __nv_bfloat16*>(d_v_),
            static_cast<__nv_bfloat16*>(d_attn_ctx_),
            cfg_.num_q_heads,
            cfg_.num_kv_heads,
            attn_scale);

        // 3e. Attention Output Projection + Residual Add directly into d_h_ (beta = 1.0f)
        if (!run_fp8_linear(lw.o_proj, d_attn_ctx_, d_h_, L, 1.0f, stream, err_out)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }

        // 3f. Post-attention RMSNorm: d_xnorm_ = RMSNorm(d_h_)
        rms_norm_bf16_kernel<<<L, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_h_),
            static_cast<const __nv_bfloat16*>(lw.d_post_attention_layernorm),
            static_cast<__nv_bfloat16*>(d_xnorm_),
            cfg_.hidden_size,
            cfg_.rms_norm_eps);

        // 3g. SwiGLU MLP: gate, up, silu(gate)*up, down + residual into d_h_
        if (!run_fp8_linear(lw.gate_proj, d_xnorm_, d_gate_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.up_proj,   d_xnorm_, d_up_,   L, 0.0f, stream, err_out)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }

        swiglu_inplace_bf16_kernel<<<swiglu_blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_gate_),
            static_cast<const __nv_bfloat16*>(d_up_),
            swiglu_pairs);

        if (!run_fp8_linear(lw.down_proj, d_gate_, d_h_, L, 1.0f, stream, err_out)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }

        // 3h. Tap hidden state for Tapped12 mode
        if (cfg_.output_mode == Qwen3OutputMode::Tapped12 &&
            next_tap_slot < Qwen3TextConfig::kNumTappedLayers &&
            layer_idx == Qwen3TextConfig::kTappedLayerIndices[next_tap_slot]) {
            tap_hidden_state_bf16_kernel<<<L_out, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(d_h_),
                static_cast<__nv_bfloat16*>(d_out_bf16),
                drop_prefix,
                L_out,
                next_tap_slot,
                Qwen3TextConfig::kNumTappedLayers,
                cfg_.hidden_size);
            ++next_tap_slot;
        }
    }

    // 3i. LastLayerPreNorm mode (Qwen-Image-2.1): copy layers.35 output [drop_prefix..L) directly
    if (cfg_.output_mode == Qwen3OutputMode::LastLayerPreNorm) {
        const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(d_h_) +
                                   static_cast<size_t>(drop_prefix) * cfg_.hidden_size;
        const size_t copy_bytes = static_cast<size_t>(L_out) * cfg_.hidden_size * sizeof(uint16_t);
        if (!check_cuda(cudaMemcpyAsync(d_out_bf16, src, copy_bytes, cudaMemcpyDeviceToDevice, stream),
                        "Qwen3TextEncoder::encode_tokens copy LastLayerPreNorm", err_out)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }
    }

    if (!check_cuda(cudaGetLastError(), "Qwen3TextEncoder::encode_tokens kernel launch", err_out)) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_end) cudaEventDestroy(ev_end);
        return false;
    }

    if (result_out) {
        cudaEventRecord(ev_end, stream);
        if (!check_cuda(cudaEventSynchronize(ev_end), "Qwen3TextEncoder::encode_tokens sync", err_out)) {
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_end);
            return false;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_end);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_end);

        result_out->num_input_tokens = L;
        result_out->num_output_tokens = L_out;
        result_out->num_tapped_layers = (cfg_.output_mode == Qwen3OutputMode::LastLayerPreNorm)
                                            ? 1
                                            : Qwen3TextConfig::kNumTappedLayers;
        result_out->hidden_size = cfg_.hidden_size;
        result_out->prefill_ms = ms;
    }

    return true;
}

namespace {

__global__ void qwen3_add_deepstack_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ ds_vis,
    const int32_t* __restrict__ vis_indices,
    int num_vis_tokens,
    int hidden_size) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_vis_tokens) * hidden_size;
    if (idx >= total) return;
    const int vi = static_cast<int>(idx / hidden_size);
    const int d = static_cast<int>(idx % hidden_size);
    const int tok_pos = vis_indices[vi];
    const size_t h_off = static_cast<size_t>(tok_pos) * hidden_size + d;
    h[h_off] = __float2bfloat16(__bfloat162float(h[h_off]) + __bfloat162float(ds_vis[idx]));
}

} // namespace

bool Qwen3TextEncoder::encode_tokens_multimodal(
    const std::vector<int32_t>& token_ids,
    const std::vector<Qwen3VisionOutput>& vision_outputs,
    void* d_out_bf16,
    int drop_prefix,
    cudaStream_t stream,
    TextEncodeResult* result_out,
    std::string* err_out) {
    if (vision_outputs.empty()) {
        return encode_tokens(token_ids, d_out_bf16, drop_prefix, stream, result_out, err_out);
    }
    if (!loaded_) {
        if (err_out) *err_out = "Qwen3TextEncoder is not loaded";
        return false;
    }
    const int L = static_cast<int>(token_ids.size());
    if (drop_prefix < 0 || L <= drop_prefix) {
        if (err_out) *err_out = "Invalid drop_prefix for encode_tokens_multimodal";
        return false;
    }
    const int L_out = L - drop_prefix;
    if (!allocate_workspace(L, err_out)) return false;

    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle_);
    if (!check_cublas(cublasSetStream(handle, stream), "cublasSetStream", err_out)) return false;

    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    if (result_out) {
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_end);
        cudaEventRecord(ev_start, stream);
    }

    // 1. Gather token embeddings + substitute vision pooler_bf16 at <|image_pad|> (151655) positions
    //    AND build 3D Interleaved MRoPE (t, h, w) coordinates + DeepStack index table!
    constexpr int32_t kImgPad = 151655;
    const size_t embed_elems = static_cast<size_t>(L) * cfg_.hidden_size;
    host_embed_stage_.resize(embed_elems);

    std::vector<int32_t> vis_indices;
    std::vector<uint16_t> ds_host[3];
    std::vector<int32_t> pos_t(L), pos_h(L), pos_w(L);

    size_t cur_img = 0;
    int cur_img_tok = 0;
    int cur_img_base_pos = 0;
    int mrope_cursor = 0;

    for (int t = 0; t < L; ++t) {
        const int32_t tok_id = token_ids[static_cast<size_t>(t)];
        uint16_t* dst_row = host_embed_stage_.data() + static_cast<size_t>(t) * cfg_.hidden_size;

        if (tok_id == kImgPad) {
            if (cur_img >= vision_outputs.size()) {
                if (err_out) *err_out = "More <|image_pad|> tokens than provided vision_outputs";
                return false;
            }
            const auto& vo = vision_outputs[cur_img];
            if (cur_img_tok == 0) {
                cur_img_base_pos = mrope_cursor;
            }
            const uint16_t* vis_row = vo.pooler_bf16.data() + static_cast<size_t>(cur_img_tok) * cfg_.hidden_size;
            memcpy(dst_row, vis_row, static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t));

            vis_indices.push_back(t);
            for (int k = 0; k < 3; ++k) {
                const uint16_t* ds_row = vo.deepstack_bf16[k].data() + static_cast<size_t>(cur_img_tok) * cfg_.hidden_size;
                ds_host[k].insert(ds_host[k].end(), ds_row, ds_row + cfg_.hidden_size);
            }

            const int r = cur_img_tok / vo.merged_w;
            const int c = cur_img_tok % vo.merged_w;
            pos_t[t] = cur_img_base_pos;
            pos_h[t] = cur_img_base_pos + r;
            pos_w[t] = cur_img_base_pos + c;

            ++cur_img_tok;
            if (cur_img_tok == vo.num_merged_tokens) {
                mrope_cursor = cur_img_base_pos + std::max(vo.merged_h, vo.merged_w);
                ++cur_img;
                cur_img_tok = 0;
            }
        } else {
            const uint16_t* src_row = embed_tokens_host_ + static_cast<size_t>(tok_id) * cfg_.hidden_size;
            memcpy(dst_row, src_row, static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t));
            pos_t[t] = mrope_cursor;
            pos_h[t] = mrope_cursor;
            pos_w[t] = mrope_cursor;
            ++mrope_cursor;
        }
    }

    if (!check_cuda(cudaMemcpyAsync(d_h_, host_embed_stage_.data(),
                                    embed_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream),
                    "encode_tokens_multimodal upload embeddings", err_out)) {
        return false;
    }

    // 2. Build 3D Interleaved MRoPE cos/sin table [L, 64] FP32 (mrope_section=[24, 20, 20])
    const int half_dim = cfg_.head_dim / 2; // 64
    std::vector<double> inv_freq(half_dim);
    for (int i = 0; i < half_dim; ++i) {
        inv_freq[i] = 1.0 / std::pow(cfg_.rope_theta, (2.0 * i) / cfg_.head_dim);
    }
    std::vector<float> h_cos(static_cast<size_t>(L) * half_dim);
    std::vector<float> h_sin(static_cast<size_t>(L) * half_dim);
    for (int t = 0; t < L; ++t) {
        float* cr = h_cos.data() + static_cast<size_t>(t) * half_dim;
        float* sr = h_sin.data() + static_cast<size_t>(t) * half_dim;
        for (int i = 0; i < half_dim; ++i) {
            int p = pos_t[t];
            if (i < 60 && (i % 3) == 1) p = pos_h[t];
            else if (i < 60 && (i % 3) == 2) p = pos_w[t];
            const double ang = static_cast<double>(p) * inv_freq[i];
            cr[i] = static_cast<float>(std::cos(ang));
            sr[i] = static_cast<float>(std::sin(ang));
        }
    }
    cudaMemcpyAsync(d_rope_cos_, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_rope_sin_, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    rope_cached_seq_len_ = 0; // Invalidate 1D RoPE cache since we overwrote with 3D MRoPE

    // Upload DeepStack visual features & indices
    const int num_vis = static_cast<int>(vis_indices.size());
    int32_t* d_vis_idx = nullptr;
    __nv_bfloat16* d_ds[3] = {nullptr, nullptr, nullptr};
    auto free_ds = [&]() {
        if (d_vis_idx) cudaFree(d_vis_idx);
        for (int k = 0; k < 3; ++k) if (d_ds[k]) cudaFree(d_ds[k]);
    };
    if (num_vis > 0) {
        cudaMalloc(&d_vis_idx, static_cast<size_t>(num_vis) * sizeof(int32_t));
        cudaMemcpyAsync(d_vis_idx, vis_indices.data(), static_cast<size_t>(num_vis) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        for (int k = 0; k < 3; ++k) {
            const size_t nb = ds_host[k].size() * sizeof(uint16_t);
            cudaMalloc(&d_ds[k], nb);
            cudaMemcpyAsync(d_ds[k], ds_host[k].data(), nb, cudaMemcpyHostToDevice, stream);
        }
    }

    // 3. Execute 36 transformer layers with DeepStack injection after layers 0, 1, 2
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const size_t swiglu_pairs = (static_cast<size_t>(L) * cfg_.intermediate_size) / 2;
    const int swiglu_blocks = static_cast<int>((swiglu_pairs + 255) / 256);

    for (int layer_idx = 0; layer_idx < cfg_.num_layers_run; ++layer_idx) {
        const LayerWeights& lw = layers_[layer_idx];

        rms_norm_bf16_kernel<<<L, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_h_),
            static_cast<const __nv_bfloat16*>(lw.d_input_layernorm),
            static_cast<__nv_bfloat16*>(d_xnorm_),
            cfg_.hidden_size, cfg_.rms_norm_eps);

        if (!run_fp8_linear(lw.q_proj, d_xnorm_, d_q_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.k_proj, d_xnorm_, d_k_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.v_proj, d_xnorm_, d_v_, L, 0.0f, stream, err_out)) {
            free_ds(); return false;
        }

        qk_norm_and_neox_rope_128_kernel<<<dim3(L, cfg_.num_q_heads), 32, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_q_), static_cast<const __nv_bfloat16*>(lw.d_q_norm),
            d_rope_cos_, d_rope_sin_, cfg_.num_q_heads, cfg_.rms_norm_eps);
        qk_norm_and_neox_rope_128_kernel<<<dim3(L, cfg_.num_kv_heads), 32, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_k_), static_cast<const __nv_bfloat16*>(lw.d_k_norm),
            d_rope_cos_, d_rope_sin_, cfg_.num_kv_heads, cfg_.rms_norm_eps);

        causal_gqa_attention_128_kernel<<<dim3(L, cfg_.num_kv_heads), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_q_),
            static_cast<const __nv_bfloat16*>(d_k_),
            static_cast<const __nv_bfloat16*>(d_v_),
            static_cast<__nv_bfloat16*>(d_attn_ctx_),
            cfg_.num_q_heads, cfg_.num_kv_heads, attn_scale);

        if (!run_fp8_linear(lw.o_proj, d_attn_ctx_, d_h_, L, 1.0f, stream, err_out)) {
            free_ds(); return false;
        }

        rms_norm_bf16_kernel<<<L, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_h_),
            static_cast<const __nv_bfloat16*>(lw.d_post_attention_layernorm),
            static_cast<__nv_bfloat16*>(d_xnorm_),
            cfg_.hidden_size, cfg_.rms_norm_eps);

        if (!run_fp8_linear(lw.gate_proj, d_xnorm_, d_gate_, L, 0.0f, stream, err_out) ||
            !run_fp8_linear(lw.up_proj,   d_xnorm_, d_up_,   L, 0.0f, stream, err_out)) {
            free_ds(); return false;
        }

        swiglu_inplace_bf16_kernel<<<swiglu_blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_gate_), static_cast<const __nv_bfloat16*>(d_up_), swiglu_pairs);

        if (!run_fp8_linear(lw.down_proj, d_gate_, d_h_, L, 1.0f, stream, err_out)) {
            free_ds(); return false;
        }

        if (num_vis > 0 && layer_idx < 3) {
            const size_t ds_total = static_cast<size_t>(num_vis) * cfg_.hidden_size;
            qwen3_add_deepstack_bf16_kernel<<<static_cast<int>((ds_total + 255ULL) / 256ULL), 256, 0, stream>>>(
                static_cast<__nv_bfloat16*>(d_h_), d_ds[layer_idx], d_vis_idx, num_vis, cfg_.hidden_size);
        }
    }

    const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(d_h_) + static_cast<size_t>(drop_prefix) * cfg_.hidden_size;
    const size_t copy_bytes = static_cast<size_t>(L_out) * cfg_.hidden_size * sizeof(uint16_t);
    cudaMemcpyAsync(d_out_bf16, src, copy_bytes, cudaMemcpyDeviceToDevice, stream);

    if (result_out) {
        cudaEventRecord(ev_end, stream);
        cudaEventSynchronize(ev_end);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_end);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_end);
        result_out->num_input_tokens = L;
        result_out->num_output_tokens = L_out;
        result_out->num_tapped_layers = 1;
        result_out->hidden_size = cfg_.hidden_size;
        result_out->prefill_ms = ms;
    } else {
        cudaStreamSynchronize(stream);
    }

    free_ds();
    return true;
}

} // namespace fk
