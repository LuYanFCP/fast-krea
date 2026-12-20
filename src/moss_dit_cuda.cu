#include "fk/moss_dit.h"

#include "fk/cuda_ops.cuh"
#include "fk/flash_attn.cuh"
#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8Alpha = 1.0f / 28672.0f;     // 1 / (448 * 64) — prevents BF16 overflow in cuBLASLt output
constexpr float kFp8InvAlpha = 28672.0f;

inline bool check_cuda(cudaError_t err, const char* ctx, std::string* err_out) {
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// Online Row-Wise BF16 -> FP8 E4M3 Weight Quantization Kernels (load time)
// ============================================================================

__global__ void moss_quant_weight_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    __nv_fp8_e4m3* __restrict__ dst,       // [N, K]
    float* __restrict__ w_scale_out,       // [N]
    int N, int K_div8) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const uint4* srow = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * K_div8;
    uint2* drow = reinterpret_cast<uint2*>(dst) + static_cast<size_t>(row) * K_div8;

    float amax = 0.0f;
    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(__bfloat162float(v[k])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) smem[0] = fmaxf(t, 1e-8f);
    }
    __syncthreads();
    const float row_amax = smem[0];
    const float inv_s = kFp8E4M3Max / row_amax;
    if (threadIdx.x == 0) w_scale_out[row] = row_amax / kFp8E4M3Max;

    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        uint8_t q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = fminf(fmaxf(__bfloat162float(v[k]) * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
            __nv_fp8_e4m3 eq(fv);
            q[k] = *reinterpret_cast<const uint8_t*>(&eq);
        }
        drow[c] = *reinterpret_cast<const uint2*>(q);
    }
}

// Per-token (row-wise) BF16 -> FP8 E4M3 activation quantization (vectorized uint4/uint2)
__global__ void moss_quant_act_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, K]
    __nv_fp8_e4m3* __restrict__ dst,       // [M, K]
    float* __restrict__ row_scale_out,     // [M]
    int K_div8) {
    const int row = blockIdx.x;
    const uint4* srow = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * K_div8;
    uint2* drow = reinterpret_cast<uint2*>(dst) + static_cast<size_t>(row) * K_div8;

    float amax = 0.0f;
    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(__bfloat162float(v[k])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) smem[0] = fmaxf(t, 1e-8f);
    }
    __syncthreads();
    const float row_amax = smem[0];
    const float inv_s = kFp8E4M3Max / row_amax;
    if (threadIdx.x == 0) {
        row_scale_out[row] = (row_amax / kFp8E4M3Max) * kFp8InvAlpha;
    }
    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        uint8_t q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = fminf(fmaxf(__bfloat162float(v[k]) * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
            __nv_fp8_e4m3 eq(fv);
            q[k] = *reinterpret_cast<const uint8_t*>(&eq);
        }
        drow[c] = *reinterpret_cast<const uint2*>(q);
    }
}

// ============================================================================
// Core & Fused CUDA Kernels for MOSS-Image 5B DiT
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

// Vectorized uint4 RMSNorm + AdaLN modulation (shift, scale) for dim % 8 == 0
__global__ void moss_rmsnorm_adaln_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    int rows, int dim_div8, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint4* xr = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(r) * dim_div8;
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    const uint4* shr = reinterpret_cast<const uint4*>(shift);
    const uint4* scr = reinterpret_cast<const uint4*>(scale);
    uint4* yr = reinterpret_cast<uint4*>(y) + static_cast<size_t>(r) * dim_div8;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim_div8; c += blockDim.x) {
        uint4 raw = xr[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = __bfloat162float(v[k]);
            sum_sq += fv * fv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) smem[0] = rsqrtf(t / static_cast<float>(dim_div8 * 8) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int c = threadIdx.x; c < dim_div8; c += blockDim.x) {
        uint4 rx = xr[c], rw = wr[c], rsh = shr[c], rsc = scr[c];
        __nv_bfloat16 vx[8], vw[8], vsh[8], vsc[8], vo[8];
        *reinterpret_cast<uint4*>(vx) = rx;
        *reinterpret_cast<uint4*>(vw) = rw;
        *reinterpret_cast<uint4*>(vsh) = rsh;
        *reinterpret_cast<uint4*>(vsc) = rsc;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float norm_v = __bfloat162float(vx[k]) * inv_rms * __bfloat162float(vw[k]);
            vo[k] = __float2bfloat16(norm_v * (1.0f + __bfloat162float(vsc[k])) + __bfloat162float(vsh[k]));
        }
        yr[c] = *reinterpret_cast<const uint4*>(vo);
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

// Fused FP8 scale epilogue + AdaLN gate + residual add (vectorized uint4):
//   x[r, c] += delta[r, c] * (row_scale[r] * rel_scale[c]) * gate[c]
__global__ void moss_add_gated_scale_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gate,
    const float* __restrict__ row_scale, // may be nullptr (BF16 mode)
    const float* __restrict__ rel_scale, // may be nullptr (BF16 mode)
    int rows, int dim_div8) {
    const size_t total = static_cast<size_t>(rows) * dim_div8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / dim_div8);
    const int cv = static_cast<int>(idx - static_cast<size_t>(r) * dim_div8);
    const int col_base = cv << 3;
    const float rs = row_scale ? row_scale[r] : 1.0f;

    uint4 rx = reinterpret_cast<const uint4*>(x)[idx];
    uint4 rd = reinterpret_cast<const uint4*>(delta)[idx];
    uint4 rg = reinterpret_cast<const uint4*>(gate)[cv];
    __nv_bfloat16 vx[8], vd[8], vg[8];
    *reinterpret_cast<uint4*>(vx) = rx;
    *reinterpret_cast<uint4*>(vd) = rd;
    *reinterpret_cast<uint4*>(vg) = rg;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sc = rel_scale ? (rs * rel_scale[col_base + k]) : 1.0f;
        float out = __bfloat162float(vx[k]) + (__bfloat162float(vd[k]) * sc) * __bfloat162float(vg[k]);
        vx[k] = __float2bfloat16(out);
    }
    reinterpret_cast<uint4*>(x)[idx] = *reinterpret_cast<const uint4*>(vx);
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

// Fused FP8 scale epilogue + SiTU on packed [rows, 2*ffn_dim] -> [rows, ffn_dim] (vectorized uint4)
__global__ void moss_situ_packed_scale_kernel(
    const __nv_bfloat16* __restrict__ up_gate,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ row_scale, // may be nullptr (BF16 mode)
    const float* __restrict__ rel_scale, // may be nullptr (BF16 mode), length 2*ffn_dim
    int rows, int ffn_div8) {
    const size_t total = static_cast<size_t>(rows) * ffn_div8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / ffn_div8);
    const int cv = static_cast<int>(idx - static_cast<size_t>(r) * ffn_div8);
    const int f_elems = ffn_div8 << 3;
    const int col_base = cv << 3;
    const float rs = row_scale ? row_scale[r] : 1.0f;

    const uint4* row_ptr = reinterpret_cast<const uint4*>(up_gate) + static_cast<size_t>(r) * (2 * ffn_div8);
    uint4 rh = row_ptr[cv];
    uint4 rg = row_ptr[ffn_div8 + cv];
    __nv_bfloat16 vh[8], vg[8], vo[8];
    *reinterpret_cast<uint4*>(vh) = rh;
    *reinterpret_cast<uint4*>(vg) = rg;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float h = __bfloat162float(vh[k]);
        float g = __bfloat162float(vg[k]);
        if (rel_scale) {
            h *= rs * rel_scale[col_base + k];
            g *= rs * rel_scale[f_elems + col_base + k];
        }
        float sig = 1.0f / (1.0f + expf(-g));
        vo[k] = __float2bfloat16((4.0f * tanhf(g * 0.25f) * sig) * (25.0f * tanhf(h * 0.04f)));
    }
    reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(vo);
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
__global__ void moss_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ rope,
    int S, int num_heads, int head_dim, float eps) {
    const int idx = blockIdx.x;
    const int s = idx / num_heads;
    const int half = head_dim / 2;
    const int i = threadIdx.x;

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
    float b = s_vn[pair + half];
    float out_v = (i < half) ? (a * cv - b * sv) : (b * cv + a * sv);
    row[i] = __float2bfloat16(out_v);
}

// Fused QKV split + FP8 row_scale*rel_scale epilogue + per-head Q/K RMSNorm + 4D Axial RoPE!
// Grid: S * num_heads, Block: 128 (head_dim)
// qkv: [S, 3*D], writes normalized+RoPE Q, K and scaled V directly to [S, num_heads, 128]
__global__ void moss_split_qkv_scale_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope,
    const float* __restrict__ row_scale, // may be nullptr (BF16 mode)
    const float* __restrict__ rel_scale, // may be nullptr (BF16 mode), length 3*D
    int S, int num_heads, int head_dim, float eps) {
    const int idx = blockIdx.x; // [0 .. S * num_heads)
    const int s = idx / num_heads;
    const int h = idx % num_heads;
    const int i = threadIdx.x;  // [0 .. 128)
    const int D = num_heads * head_dim;
    const int col = h * head_dim + i;
    const int half = head_dim / 2;

    const __nv_bfloat16* src_row = qkv + static_cast<size_t>(s) * (3 * D);
    const float rs = row_scale ? row_scale[s] : 1.0f;

    float qv = __bfloat162float(src_row[col]);
    float kv = __bfloat162float(src_row[D + col]);
    float vv = __bfloat162float(src_row[2 * D + col]);
    if (rel_scale) {
        qv *= rs * rel_scale[col];
        kv *= rs * rel_scale[D + col];
        vv *= rs * rel_scale[2 * D + col];
    }

    // Write scaled V immediately
    v_out[static_cast<size_t>(idx) * head_dim + i] = __float2bfloat16(vv);

    // RMSNorm Q & K in parallel in shared memory
    __shared__ float s_qsq[128], s_ksq[128], s_qn[128], s_kn[128];
    s_qsq[i] = qv * qv;
    s_ksq[i] = kv * kv;
    __syncthreads();
    for (int off = head_dim / 2; off > 0; off >>= 1) {
        if (i < off) {
            s_qsq[i] += s_qsq[i + off];
            s_ksq[i] += s_ksq[i + off];
        }
        __syncthreads();
    }
    const float q_inv = rsqrtf(s_qsq[0] / static_cast<float>(head_dim) + eps);
    const float k_inv = rsqrtf(s_ksq[0] / static_cast<float>(head_dim) + eps);
    s_qn[i] = qv * q_inv * __bfloat162float(q_norm_w[i]);
    s_kn[i] = kv * k_inv * __bfloat162float(k_norm_w[i]);
    __syncthreads();

    // 4D Axial RoPE
    const float* rr = rope + static_cast<size_t>(s) * head_dim;
    int pair = (i < half) ? i : (i - half);
    float sv = rr[pair];
    float cv = rr[half + pair];
    float qa = s_qn[pair], qb = s_qn[pair + half];
    float ka = s_kn[pair], kb = s_kn[pair + half];
    float qo = (i < half) ? (qa * cv - qb * sv) : (qb * cv + qa * sv);
    float ko = (i < half) ? (ka * cv - kb * sv) : (kb * cv + ka * sv);

    q_out[static_cast<size_t>(idx) * head_dim + i] = __float2bfloat16(qo);
    k_out[static_cast<size_t>(idx) * head_dim + i] = __float2bfloat16(ko);
}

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

__global__ void moss_nchw_to_seq_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int C, int HW) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(C) * HW;
    if (idx >= total) return;
    int p = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    dst[idx] = __float2bfloat16(src[static_cast<size_t>(c) * HW + p]);
}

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
    void* w = nullptr;         // __nv_bfloat16* or __nv_fp8_e4m3*
    __nv_bfloat16* b = nullptr;
    float* rel_scale = nullptr; // [out_dim] (only in FP8 mode)
    float* d_smax = nullptr;    // [1] device scalar (only in FP8 mode)
    int out_dim = 0;
    int in_dim = 0;
    bool is_fp8 = false;
};

struct MossTextBlockW {
    __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr;
    __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
    LinearW qkv, proj, ffn_gate, ffn_up, ffn_down;
};

struct MossBlockW {
    __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr;
    __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
    LinearW qkv;         // Fused 3-in-1 [3*D, D]
    LinearW o;           // [D, D]
    LinearW ffn_up_gate; // [2*F, D]
    LinearW ffn_down;    // [D, F]
};

} // namespace

struct MossDitEngine::Impl {
    MossConfig cfg;
    CublasLtEngine cublas_lt;
    cudaStream_t stream = nullptr;

    SafetensorsFile shards[3];
    std::unordered_map<std::string, int> key_to_shard;
    std::vector<void*> allocs;
    size_t weight_bytes = 0;
    bool use_fp8 = false;

    LinearW video_embedder;
    LinearW text_proj;
    MossTextBlockW text_blocks[2];
    LinearW time_fc1, time_fc2;
    LinearW shared_mod;
    LinearW head_mod;
    MossBlockW blocks[42];
    __nv_bfloat16* final_norm = nullptr;
    LinearW final_linear;

    // Reusable quantization staging buffer during load
    __nv_bfloat16* d_stage = nullptr;
    size_t stage_elems = 0;

    bool loaded = false;

    void free_all() noexcept {
        for (void* p : allocs) if (p) cudaFree(p);
        allocs.clear();
        if (d_stage) { cudaFree(d_stage); d_stage = nullptr; stage_elems = 0; }
        weight_bytes = 0;
        cublas_lt.destroy();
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

    bool ensure_stage(size_t elems, std::string* err_out) {
        if (elems <= stage_elems) return true;
        if (d_stage) cudaFree(d_stage);
        if (!check_cuda(cudaMalloc(&d_stage, elems * sizeof(__nv_bfloat16)), "moss stage", err_out)) return false;
        stage_elems = elems;
        return true;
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

    // Quantize BF16 weight currently in d_stage[N, K] into row-wise FP8 E4M3 + rel_scale[N] + d_smax
    bool quantize_stage_to_fp8(int N, int K, LinearW& lw, const char* tag, std::string* err_out) {
        const size_t elems = static_cast<size_t>(N) * K;
        __nv_fp8_e4m3* d_q = nullptr;
        float* d_ws = nullptr;
        float* d_smax = nullptr;
        if (!check_cuda(cudaMalloc(&d_q, elems), tag, err_out) ||
            !check_cuda(cudaMalloc(&d_ws, N * sizeof(float)), tag, err_out) ||
            !check_cuda(cudaMalloc(&d_smax, sizeof(float)), tag, err_out)) {
            cudaFree(d_q); cudaFree(d_ws); cudaFree(d_smax);
            return false;
        }
        moss_quant_weight_rowwise_kernel<<<N, 256, 0, stream>>>(d_stage, d_q, d_ws, N, K >> 3);

        // Compute s_max & rel_scale on host (tiny N=3072..16384 floats, once at load)
        std::vector<float> h_ws(N);
        cudaMemcpyAsync(h_ws.data(), d_ws, N * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        float smax = 1e-8f;
        for (float s : h_ws) if (s > smax) smax = s;
        const float inv_smax = 1.0f / smax;
        for (float& s : h_ws) s *= inv_smax;
        cudaMemcpyAsync(d_ws, h_ws.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_smax, &smax, sizeof(float), cudaMemcpyHostToDevice, stream);

        allocs.push_back(d_q);
        allocs.push_back(d_ws);
        allocs.push_back(d_smax);
        weight_bytes += elems + (N + 1) * sizeof(float);

        lw.w = d_q;
        lw.rel_scale = d_ws;
        lw.d_smax = d_smax;
        lw.out_dim = N;
        lw.in_dim = K;
        lw.is_fp8 = true;
        return true;
    }

    bool upload_linear(const std::string& pfx, LinearW& lw, bool require_bias, bool allow_fp8, std::string* err_out) {
        int si = -1;
        const TensorInfo* ti = find_tensor(pfx + ".weight", &si);
        if (!ti) {
            if (err_out) *err_out = "MossDit missing linear: " + pfx;
            return false;
        }
        lw.out_dim = static_cast<int>(ti->shape[0]);
        lw.in_dim = static_cast<int>(ti->shape[1]);

        if (allow_fp8 && (lw.in_dim % 16 == 0) && (lw.out_dim % 16 == 0)) {
            const size_t elems = static_cast<size_t>(lw.out_dim) * lw.in_dim;
            if (!ensure_stage(elems, err_out)) return false;
            if (!check_cuda(cudaMemcpyAsync(d_stage, shards[si].data_ptr(*ti), elems * 2,
                                            cudaMemcpyHostToDevice, stream), pfx.c_str(), err_out)) return false;
            if (!quantize_stage_to_fp8(lw.out_dim, lw.in_dim, lw, pfx.c_str(), err_out)) return false;
        } else {
            __nv_bfloat16* w_bf16 = nullptr;
            if (!upload_bf16(pfx + ".weight", w_bf16, err_out)) return false;
            lw.w = w_bf16;
            lw.is_fp8 = false;
        }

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

    // Pack q, k, v ([D, D] each) into a single contiguous [3*D, D] weight (BF16 or FP8)
    bool upload_qkv_packed(const std::string& pfx, LinearW& lw, bool allow_fp8, std::string* err_out) {
        const char* names[3] = {".proj.q.weight", ".proj.k.weight", ".proj.v.weight"};
        int D = cfg.dim;
        const size_t mat_elems = static_cast<size_t>(D) * D;
        const size_t mat_bytes = mat_elems * 2;
        if (!ensure_stage(3 * mat_elems, err_out)) return false;

        for (int i = 0; i < 3; ++i) {
            int si = -1;
            const std::string full = pfx + names[i];
            const TensorInfo* ti = find_tensor(full, &si);
            if (!ti) {
                if (err_out) *err_out = "MossDit missing QKV weight: " + full;
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(d_stage + i * mat_elems, shards[si].data_ptr(*ti),
                                            mat_bytes, cudaMemcpyHostToDevice, stream), full.c_str(), err_out)) {
                return false;
            }
        }
        lw.b = nullptr;
        if (allow_fp8) {
            return quantize_stage_to_fp8(3 * D, D, lw, pfx.c_str(), err_out);
        }
        void* d_bf16 = nullptr;
        if (!check_cuda(cudaMalloc(&d_bf16, 3 * mat_bytes), pfx.c_str(), err_out)) return false;
        if (!check_cuda(cudaMemcpyAsync(d_bf16, d_stage, 3 * mat_bytes, cudaMemcpyDeviceToDevice, stream),
                        pfx.c_str(), err_out)) {
            cudaFree(d_bf16);
            return false;
        }
        allocs.push_back(d_bf16);
        weight_bytes += 3 * mat_bytes;
        lw.w = d_bf16;
        lw.out_dim = 3 * D;
        lw.in_dim = D;
        lw.is_fp8 = false;
        return true;
    }

    bool linear_bf16_or_fp8(
        const __nv_bfloat16* x,
        const LinearW& w,
        int M,
        __nv_bfloat16* y,
        __nv_fp8_e4m3* d_fp8_x,
        float* d_row_scale,
        std::string* err_out) {
        if (!w.is_fp8) {
            if (!cublas_lt.gemm_bf16(M, w.out_dim, w.in_dim, x,
                                     reinterpret_cast<const __nv_bfloat16*>(w.w),
                                     y, 1.0f, 0.0f, nullptr, stream, err_out)) return false;
            if (w.b) {
                size_t total = static_cast<size_t>(M) * w.out_dim;
                moss_add_bias_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    y, w.b, M, w.out_dim);
            }
            return true;
        }
        moss_quant_act_rowwise_kernel<<<M, 256, 0, stream>>>(x, d_fp8_x, d_row_scale, w.in_dim >> 3);
        return cublas_lt.gemm_fp8_e4m3(M, w.out_dim, w.in_dim,
                                       d_fp8_x,
                                       reinterpret_cast<const __nv_fp8_e4m3*>(w.w),
                                       nullptr, w.d_smax,
                                       y, kFp8Alpha, stream, err_out);
    }

    bool run_forward(
        const float* d_lat_in,
        int h_lat, int w_lat,
        const __nv_bfloat16* d_text_ctx, int text_len,
        const float* d_rope,
        const __nv_bfloat16* d_mod,
        const __nv_bfloat16* d_head_mod,
        const std::vector<int>& skip_layers,
        bool fp8_attn,
        float* d_vel_out,
        __nv_bfloat16* d_x,
        __nv_bfloat16* d_xn,
        __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v, __nv_bfloat16* d_attn_out,
        __nv_bfloat16* d_qkv_buf,
        __nv_bfloat16* d_ffn_ug, __nv_bfloat16* d_ffn_h, __nv_bfloat16* d_ffn_o,
        __nv_bfloat16* d_txt_tmp,
        __nv_bfloat16* d_vid_tmp,
        __nv_fp8_e4m3* d_fp8_x,
        float* d_row_scale,
        std::string* err_out)
    {
        const int D = cfg.dim;             // 3072
        const int F = cfg.ffn_dim;         // 8192
        const int H = cfg.num_heads;       // 24
        const int HD = cfg.head_dim();     // 128
        const int C = cfg.latent_channels; // 128
        const int num_img = h_lat * w_lat;
        const int S = num_img + text_len;
        const int D_div8 = D >> 3;
        const int F_div8 = F >> 3;

        auto is_skipped = [&](int li) {
            for (int sk : skip_layers) if (sk == li) return true;
            return false;
        };

        // 1. Video embedder -> x[0 .. num_img)
        moss_nchw_to_seq_bf16_kernel<<<static_cast<unsigned>((static_cast<size_t>(num_img) * C + 255) / 256), 256, 0, stream>>>(
            d_lat_in, d_vid_tmp, C, num_img);
        if (!linear_bf16_or_fp8(d_vid_tmp, video_embedder, num_img, d_x, d_fp8_x, d_row_scale, err_out)) return false;

        // 2. Text embedder + 2 refinement _TextBlocks -> x[num_img .. S)
        __nv_bfloat16* d_txt = d_x + static_cast<size_t>(num_img) * D;
        if (!linear_bf16_or_fp8(d_text_ctx, text_proj, text_len, d_txt, d_fp8_x, d_row_scale, err_out)) return false;
        const float* d_txt_rope = d_rope + static_cast<size_t>(num_img) * HD;

        for (int bi = 0; bi < 2; ++bi) {
            const MossTextBlockW& tb = text_blocks[bi];
            moss_rmsnorm_kernel<<<text_len, 256, 0, stream>>>(d_txt, tb.norm1, d_xn, text_len, D, cfg.eps);
            if (!linear_bf16_or_fp8(d_xn, tb.qkv, text_len, d_qkv_buf, d_fp8_x, d_row_scale, err_out)) return false;
            moss_split_qkv_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_qkv_buf, d_q, d_k, d_v, text_len, D);
            moss_qk_norm_rope_kernel<<<text_len * H, HD, 0, stream>>>(d_q, tb.q_norm, d_txt_rope, text_len, H, HD, cfg.eps);
            moss_qk_norm_rope_kernel<<<text_len * H, HD, 0, stream>>>(d_k, tb.k_norm, d_txt_rope, text_len, H, HD, cfg.eps);
            flash_attn_bf16(d_q, d_k, d_v, d_attn_out, 1, text_len, H, H, HD, -1, false, 0.0f, stream);
            if (!linear_bf16_or_fp8(d_attn_out, tb.proj, text_len, d_txt_tmp, d_fp8_x, d_row_scale, err_out)) return false;
            moss_add_inplace_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_txt, d_txt_tmp, static_cast<size_t>(text_len) * D);

            moss_rmsnorm_kernel<<<text_len, 256, 0, stream>>>(d_txt, tb.norm2, d_xn, text_len, D, cfg.eps);
            if (!linear_bf16_or_fp8(d_xn, tb.ffn_up, text_len, d_ffn_ug, d_fp8_x, d_row_scale, err_out) ||
                !linear_bf16_or_fp8(d_xn, tb.ffn_gate, text_len, d_ffn_h, d_fp8_x, d_row_scale, err_out)) return false;
            moss_situ_separate_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * F + 255) / 256), 256, 0, stream>>>(
                d_ffn_ug, d_ffn_h, d_ffn_h, static_cast<size_t>(text_len) * F);
            if (!linear_bf16_or_fp8(d_ffn_h, tb.ffn_down, text_len, d_txt_tmp, d_fp8_x, d_row_scale, err_out)) return false;
            moss_add_inplace_kernel<<<static_cast<unsigned>((static_cast<size_t>(text_len) * D + 255) / 256), 256, 0, stream>>>(
                d_txt, d_txt_tmp, static_cast<size_t>(text_len) * D);
        }

        const __nv_bfloat16* shift_a = d_mod + 0 * D;
        const __nv_bfloat16* scale_a = d_mod + 1 * D;
        const __nv_bfloat16* gate_a  = d_mod + 2 * D;
        const __nv_bfloat16* shift_f = d_mod + 3 * D;
        const __nv_bfloat16* scale_f = d_mod + 4 * D;
        const __nv_bfloat16* gate_f  = d_mod + 5 * D;

        // 3. Main 42 single-stream DiT blocks (fused QKV + fused epilogues + optional SM120 FP8 W8A8 & FP8 FA!)
        const size_t SD_vec = static_cast<size_t>(S) * D_div8;
        const size_t SF_vec = static_cast<size_t>(S) * F_div8;
        const unsigned grid_sd = static_cast<unsigned>((SD_vec + 255) / 256);
        const unsigned grid_sf = static_cast<unsigned>((SF_vec + 255) / 256);

        for (int li = 0; li < cfg.num_layers; ++li) {
            if (is_skipped(li)) continue;
            const MossBlockW& B = blocks[li];

            // Attn sub-block
            moss_rmsnorm_adaln_vec_kernel<<<S, 256, 0, stream>>>(d_x, B.norm1, shift_a, scale_a, d_xn, S, D_div8, cfg.eps);
            if (!linear_bf16_or_fp8(d_xn, B.qkv, S, d_qkv_buf, d_fp8_x, d_row_scale, err_out)) return false;
            moss_split_qkv_scale_norm_rope_kernel<<<S * H, HD, 0, stream>>>(
                d_qkv_buf, d_q, d_k, d_v, B.q_norm, B.k_norm, d_rope,
                B.qkv.is_fp8 ? d_row_scale : nullptr,
                B.qkv.is_fp8 ? B.qkv.rel_scale : nullptr,
                S, H, HD, cfg.eps);

            if (fp8_attn) {
                flash_attn_fp8_bf16(d_q, d_k, d_v, d_attn_out, 1, S, H, H, HD, -1, false, 0.0f, stream);
            } else {
                flash_attn_bf16(d_q, d_k, d_v, d_attn_out, 1, S, H, H, HD, -1, false, 0.0f, stream);
            }
            if (!linear_bf16_or_fp8(d_attn_out, B.o, S, d_ffn_o, d_fp8_x, d_row_scale, err_out)) return false;
            moss_add_gated_scale_inplace_kernel<<<grid_sd, 256, 0, stream>>>(
                d_x, d_ffn_o, gate_a,
                B.o.is_fp8 ? d_row_scale : nullptr,
                B.o.is_fp8 ? B.o.rel_scale : nullptr,
                S, D_div8);

            // FFN sub-block
            moss_rmsnorm_adaln_vec_kernel<<<S, 256, 0, stream>>>(d_x, B.norm2, shift_f, scale_f, d_xn, S, D_div8, cfg.eps);
            if (!linear_bf16_or_fp8(d_xn, B.ffn_up_gate, S, d_ffn_ug, d_fp8_x, d_row_scale, err_out)) return false;
            moss_situ_packed_scale_kernel<<<grid_sf, 256, 0, stream>>>(
                d_ffn_ug, d_ffn_h,
                B.ffn_up_gate.is_fp8 ? d_row_scale : nullptr,
                B.ffn_up_gate.is_fp8 ? B.ffn_up_gate.rel_scale : nullptr,
                S, F_div8);
            if (!linear_bf16_or_fp8(d_ffn_h, B.ffn_down, S, d_ffn_o, d_fp8_x, d_row_scale, err_out)) return false;
            moss_add_gated_scale_inplace_kernel<<<grid_sd, 256, 0, stream>>>(
                d_x, d_ffn_o, gate_f,
                B.ffn_down.is_fp8 ? d_row_scale : nullptr,
                B.ffn_down.is_fp8 ? B.ffn_down.rel_scale : nullptr,
                S, D_div8);
        }

        // 4. Final norm + head modulation + linear -> velocity [C, h_lat, w_lat]
        moss_rmsnorm_adaln_vec_kernel<<<num_img, 256, 0, stream>>>(
            d_x, final_norm, d_head_mod, d_head_mod + D, d_xn, num_img, D_div8, cfg.eps);
        if (!linear_bf16_or_fp8(d_xn, final_linear, num_img, d_vid_tmp, d_fp8_x, d_row_scale, err_out)) return false;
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
                         std::string* err_out,
                         bool online_fp8) {
    unload();
    impl_->cfg = cfg;
    impl_->use_fp8 = online_fp8;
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
    if (!impl_->cublas_lt.init(CublasLtEngine::kDefaultWorkspaceBytes, err_out)) return false;

    // Keep small / boundary layers in BF16 for maximum numerical accuracy
    if (!impl_->upload_linear("video_embedder", impl_->video_embedder, true, false, err_out) ||
        !impl_->upload_linear("text_embedder.proj", impl_->text_proj, true, false, err_out) ||
        !impl_->upload_linear("time_embedding.0", impl_->time_fc1, true, false, err_out) ||
        !impl_->upload_linear("time_embedding.2", impl_->time_fc2, true, false, err_out) ||
        !impl_->upload_linear("shared_block_modulation", impl_->shared_mod, true, false, err_out) ||
        !impl_->upload_linear("video_head_modulation", impl_->head_mod, true, false, err_out) ||
        !impl_->upload_bf16("final_norm_video.weight", impl_->final_norm, err_out) ||
        !impl_->upload_linear("final_linear_video", impl_->final_linear, false, false, err_out)) {
        return false;
    }

    for (int b = 0; b < 2; ++b) {
        std::string pfx = "text_embedder.blocks." + std::to_string(b);
        MossTextBlockW& tb = impl_->text_blocks[b];
        if (!impl_->upload_bf16(pfx + ".norm1.weight", tb.norm1, err_out) ||
            !impl_->upload_bf16(pfx + ".norm2.weight", tb.norm2, err_out) ||
            !impl_->upload_bf16(pfx + ".q_norm.weight", tb.q_norm, err_out) ||
            !impl_->upload_bf16(pfx + ".k_norm.weight", tb.k_norm, err_out) ||
            !impl_->upload_linear(pfx + ".qkv", tb.qkv, true, false, err_out) ||
            !impl_->upload_linear(pfx + ".proj", tb.proj, true, false, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_gate", tb.ffn_gate, true, false, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_up", tb.ffn_up, true, false, err_out) ||
            !impl_->upload_linear(pfx + ".ffn_down", tb.ffn_down, true, false, err_out)) {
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
            !impl_->upload_qkv_packed(pfx, B.qkv, online_fp8, err_out) ||
            !impl_->upload_linear(pfx + ".proj.o", B.o, false, online_fp8, err_out) ||
            !impl_->upload_linear(pfx + ".proj.ffn_up_gate", B.ffn_up_gate, false, online_fp8, err_out) ||
            !impl_->upload_linear(pfx + ".proj.ffn_down", B.ffn_down, false, online_fp8, err_out)) {
            return false;
        }
    }

    if (impl_->d_stage) {
        cudaFree(impl_->d_stage);
        impl_->d_stage = nullptr;
        impl_->stage_elems = 0;
    }
    impl_->loaded = true;
    return true;
}

void MossDitEngine::unload() noexcept {
    if (impl_) impl_->free_all();
}

bool MossDitEngine::is_loaded() const noexcept { return impl_ && impl_->loaded; }
bool MossDitEngine::is_fp8() const noexcept { return impl_ && impl_->use_fp8; }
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

    MossSchedule sched = build_moss_schedule(scfg.steps, scfg.shift, scfg.training_shift, scfg.num_train_timesteps);
    const int num_steps = static_cast<int>(sched.timesteps.size());

    std::vector<float> h_rope_pos, h_rope_neg;
    build_moss_rope_sin_cos(h_lat, w_lat, pos_len, HD, C.rope_base, h_rope_pos);
    if (do_cfg) build_moss_rope_sin_cos(h_lat, w_lat, neg_len, HD, C.rope_base, h_rope_neg);

    auto to_bf16 = [](const float* src, size_t n) {
        std::vector<__nv_bfloat16> dst(n);
        for (size_t i = 0; i < n; ++i) dst[i] = __float2bfloat16(src[i]);
        return dst;
    };
    auto h_pos_bf16 = to_bf16(positive_embeds, static_cast<size_t>(pos_len) * C.text_dim);
    std::vector<__nv_bfloat16> h_neg_bf16;
    if (do_cfg) h_neg_bf16 = to_bf16(negative_embeds, static_cast<size_t>(neg_len) * C.text_dim);

    float *d_lat = nullptr, *d_vel_pos = nullptr, *d_vel_neg = nullptr, *d_rope_pos = nullptr, *d_rope_neg = nullptr;
    __nv_bfloat16 *d_pos_ctx = nullptr, *d_neg_ctx = nullptr;
    __nv_bfloat16 *d_t_in = nullptr, *d_t_mid = nullptr, *d_t_out = nullptr, *d_mod = nullptr, *d_head_mod = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xn = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_out = nullptr;
    __nv_bfloat16 *d_qkv_buf = nullptr, *d_ffn_ug = nullptr, *d_ffn_h = nullptr, *d_ffn_o = nullptr;
    __nv_bfloat16 *d_txt_tmp = nullptr, *d_vid_tmp = nullptr;
    __nv_fp8_e4m3 *d_fp8_x = nullptr;
    float *d_row_scale = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_lat); cudaFree(d_vel_pos); cudaFree(d_vel_neg);
        cudaFree(d_rope_pos); cudaFree(d_rope_neg);
        cudaFree(d_pos_ctx); cudaFree(d_neg_ctx);
        cudaFree(d_t_in); cudaFree(d_t_mid); cudaFree(d_t_out);
        cudaFree(d_mod); cudaFree(d_head_mod);
        cudaFree(d_x); cudaFree(d_xn); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn_out);
        cudaFree(d_qkv_buf); cudaFree(d_ffn_ug); cudaFree(d_ffn_h); cudaFree(d_ffn_o);
        cudaFree(d_txt_tmp); cudaFree(d_vid_tmp);
        cudaFree(d_fp8_x); cudaFree(d_row_scale);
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
        !check_cuda(cudaMalloc(&d_qkv_buf, max_SD * 3 * 2), "moss d_qkv_buf", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_ug, max_SF * 2 * 2), "moss d_ffn_ug", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_h, max_SF * 2), "moss d_ffn_h", err_out) ||
        !check_cuda(cudaMalloc(&d_ffn_o, max_SD * 2), "moss d_ffn_o", err_out) ||
        !check_cuda(cudaMalloc(&d_txt_tmp, static_cast<size_t>(max_txt) * D * 2), "moss d_txt_tmp", err_out) ||
        !check_cuda(cudaMalloc(&d_vid_tmp, static_cast<size_t>(num_img) * C.latent_channels * 2), "moss d_vid_tmp", err_out) ||
        (impl_->use_fp8 && !check_cuda(cudaMalloc(&d_fp8_x, max_SF), "moss d_fp8_x", err_out)) ||
        (impl_->use_fp8 && !check_cuda(cudaMalloc(&d_row_scale, static_cast<size_t>(max_S) * 4), "moss d_row_scale", err_out))) {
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

        build_moss_timestep_embedding(sched.timesteps[step], C.freq_dim, h_temb);
        for (int i = 0; i < C.freq_dim; ++i) h_temb_bf16[i] = __float2bfloat16(h_temb[i]);
        cudaMemcpyAsync(d_t_in, h_temb_bf16.data(), C.freq_dim * 2, cudaMemcpyHostToDevice, impl_->stream);
        if (!impl_->linear_bf16_or_fp8(d_t_in, impl_->time_fc1, 1, d_t_mid, d_fp8_x, d_row_scale, err_out)) { cleanup(); return false; }
        moss_silu_inplace_kernel<<<(D + 255) / 256, 256, 0, impl_->stream>>>(d_t_mid, D);
        if (!impl_->linear_bf16_or_fp8(d_t_mid, impl_->time_fc2, 1, d_t_out, d_fp8_x, d_row_scale, err_out) ||
            !impl_->linear_bf16_or_fp8(d_t_out, impl_->shared_mod, 1, d_mod, d_fp8_x, d_row_scale, err_out) ||
            !impl_->linear_bf16_or_fp8(d_t_out, impl_->head_mod, 1, d_head_mod, d_fp8_x, d_row_scale, err_out)) {
            cleanup(); return false;
        }

        cudaMemcpyAsync(d_lat, latents_out.data(), lat_elems * 4, cudaMemcpyHostToDevice, impl_->stream);

        if (!impl_->run_forward(d_lat, h_lat, w_lat, d_pos_ctx, pos_len, d_rope_pos,
                                d_mod, d_head_mod, no_skip, scfg.fp8_attn, d_vel_pos,
                                d_x, d_xn, d_q, d_k, d_v, d_attn_out, d_qkv_buf,
                                d_ffn_ug, d_ffn_h, d_ffn_o, d_txt_tmp, d_vid_tmp,
                                d_fp8_x, d_row_scale, err_out)) {
            cleanup(); return false;
        }
        cudaMemcpyAsync(h_vel_pos.data(), d_vel_pos, lat_elems * 4, cudaMemcpyDeviceToHost, impl_->stream);

        if (do_cfg) {
            const auto& skip_list = (skip_active && !scfg.uncond_skip_layers.empty())
                                    ? scfg.uncond_skip_layers : no_skip;
            if (!impl_->run_forward(d_lat, h_lat, w_lat, d_neg_ctx, neg_len, d_rope_neg,
                                    d_mod, d_head_mod, skip_list, scfg.fp8_attn, d_vel_neg,
                                    d_x, d_xn, d_q, d_k, d_v, d_attn_out, d_qkv_buf,
                                    d_ffn_ug, d_ffn_h, d_ffn_o, d_txt_tmp, d_vid_tmp,
                                    d_fp8_x, d_row_scale, err_out)) {
                cleanup(); return false;
            }
            cudaMemcpyAsync(h_vel_neg.data(), d_vel_neg, lat_elems * 4, cudaMemcpyDeviceToHost, impl_->stream);
        }

        const bool do_slg = (!scfg.slg_layers.empty() && scfg.slg_scale > 0.0f && skip_active);
        std::vector<float> h_vel_skip;
        if (do_slg) {
            h_vel_skip.resize(lat_elems);
            if (!check_cuda(cudaStreamSynchronize(impl_->stream), "moss pre-slg sync", err_out)) {
                cleanup(); return false;
            }
            if (!impl_->run_forward(d_lat, h_lat, w_lat, d_pos_ctx, pos_len, d_rope_pos,
                                    d_mod, d_head_mod, scfg.slg_layers, scfg.fp8_attn, d_vel_neg,
                                    d_x, d_xn, d_q, d_k, d_v, d_attn_out, d_qkv_buf,
                                    d_ffn_ug, d_ffn_h, d_ffn_o, d_txt_tmp, d_vid_tmp,
                                    d_fp8_x, d_row_scale, err_out)) {
                cleanup(); return false;
            }
            cudaMemcpyAsync(h_vel_skip.data(), d_vel_neg, lat_elems * 4, cudaMemcpyDeviceToHost, impl_->stream);
        }

        if (!check_cuda(cudaStreamSynchronize(impl_->stream), "moss step sync", err_out)) {
            cleanup(); return false;
        }

        const float gs = scfg.guidance_scale;
        const float ss = scfg.slg_scale;
        for (size_t i = 0; i < lat_elems; ++i) {
            float v = do_cfg ? (h_vel_neg[i] + gs * (h_vel_pos[i] - h_vel_neg[i])) : h_vel_pos[i];
            if (do_slg) {
                if (!do_cfg) v = h_vel_skip[i];
                v += ss * (h_vel_pos[i] - h_vel_skip[i]);
            }
            latents_out[i] += dt * v;
        }
        if (scfg.on_step) {
            scfg.on_step(step + 1, num_steps, scfg.on_step_user);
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
