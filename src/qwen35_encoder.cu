#include "fk/qwen35_encoder.h"

#include "fk/cuda_ops.cuh"
#include "fk/json_mini.h"
#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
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

// ============================================================================
// CUDA Kernels for Qwen3.5-9B (Gated DeltaNet + Gated Full GQA)
// ============================================================================

__global__ void q35_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, size_t n, unsigned int* __restrict__ amax_bits) {
    float lm = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        lm = fmaxf(lm, fabsf(__bfloat162float(src[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        lm = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
        if (lane == 0 && lm > 0.0f) atomicMax(amax_bits, __float_as_uint(lm));
    }
}

__global__ void q35_quant_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, float inv_scale, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(__bfloat162float(src[i]) * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(v);
    dst[i] = *reinterpret_cast<const uint8_t*>(&q);
}

// Zero-Centered RMSNorm: y = rmsnorm(x) * (1.0f + w) (for Qwen3.5 input/post/q/k/final norms)
__global__ void q35_rmsnorm_zero_centered_kernel(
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
        float v = __bfloat162float(xr[i]) * inv_rms * (1.0f + __bfloat162float(w[i]));
        yr[i] = __float2bfloat16(v);
    }
}

__global__ void q35_add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void q35_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float s = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(s * u);
}

// Causal depthwise conv1d (k=4, left zero pad 3) + SiLU
// x: [T, C], w: [C, 4], y: [T, C]
__global__ void q35_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int T, int C, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int ti = t - (K - 1) + k;
        if (ti >= 0) {
            acc += __bfloat162float(x[static_cast<size_t>(ti) * C + c]) * __bfloat162float(w[c * K + k]);
        }
    }
    acc = acc / (1.0f + expf(-acc));
    y[idx] = __float2bfloat16(acc);
}

__global__ void q35_quant_act_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
    float* __restrict__ row_scale_out, int K_div8) {
    const int row = blockIdx.x;
    const uint4* srow = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * K_div8;
    uint2* drow = reinterpret_cast<uint2*>(dst) + static_cast<size_t>(row) * K_div8;
    float amax = 0.0f;
    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        #pragma unroll
        for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(__bfloat162float(v[k])));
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
    const float inv_s = 448.0f / row_amax;
    if (threadIdx.x == 0) row_scale_out[row] = (row_amax / 448.0f) * 28672.0f;
    for (int c = threadIdx.x; c < K_div8; c += blockDim.x) {
        uint4 raw = srow[c];
        __nv_bfloat16 v[8];
        *reinterpret_cast<uint4*>(v) = raw;
        uint8_t q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = fminf(fmaxf(__bfloat162float(v[k]) * inv_s, -448.0f), 448.0f);
            __nv_fp8_e4m3 eq(fv);
            q[k] = *reinterpret_cast<const uint8_t*>(&eq);
        }
        drow[c] = *reinterpret_cast<const uint2*>(q);
    }
}

__global__ void q35_mul_row_scale_bf16_kernel(
    __nv_bfloat16* __restrict__ y, const float* __restrict__ row_scale, int rows, int cols_div8) {
    const size_t total = static_cast<size_t>(rows) * cols_div8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols_div8);
    const float rs = row_scale[r];
    uint4 raw = reinterpret_cast<const uint4*>(y)[idx];
    __nv_bfloat16 v[8];
    *reinterpret_cast<uint4*>(v) = raw;
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __float2bfloat16(__bfloat162float(v[k]) * rs);
    reinterpret_cast<uint4*>(y)[idx] = *reinterpret_cast<const uint4*>(v);
}

// Gated DeltaNet recurrent core (1 block per value head hv in [0..31], 128 threads, each thread owns dv = threadIdx.x)
// State S[dk=128, dv=128] kept in 64 KiB dynamic Shared Memory (zero global traffic!).
__global__ void q35_gated_deltanet_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_proj,
    const __nv_bfloat16* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ out,
    int T, int num_k_heads, int num_v_heads, int dk, int dv, float eps) {
    const int hv = blockIdx.x;
    const int i_dv = threadIdx.x;
    if (hv >= num_v_heads || i_dv >= dv) return;

    const int rep = num_v_heads / num_k_heads;
    const int hk = hv / rep;
    const int qk_dim = num_k_heads * dk;
    const int v_dim = num_v_heads * dv;
    const int conv_dim = 2 * qk_dim + v_dim;

    const float a_val = expf(__bfloat162float(A_log[hv]));
    const float db_val = __bfloat162float(dt_bias[hv]);
    const float q_scale = rsqrtf(static_cast<float>(dk));

    extern __shared__ float S[]; // [dk=128, dv=128] = 64 KiB in SMEM
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_qnorm[128];
    __shared__ float s_knorm[128];
    __shared__ float s_decay;
    __shared__ float s_beta;

    for (int k = 0; k < dk; ++k) {
        S[k * dv + i_dv] = 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * conv_dim;
        const float q_raw = __bfloat162float(row[hk * dk + i_dv]);
        const float k_raw = __bfloat162float(row[qk_dim + hk * dk + i_dv]);
        const float v_t = __bfloat162float(row[2 * qk_dim + hv * dv + i_dv]);

        s_q[i_dv] = q_raw;
        s_k[i_dv] = k_raw;
        s_qnorm[i_dv] = q_raw * q_raw;
        s_knorm[i_dv] = k_raw * k_raw;
        __syncthreads();

        for (int s = dv / 2; s > 0; s >>= 1) {
            if (i_dv < s) {
                s_qnorm[i_dv] += s_qnorm[i_dv + s];
                s_knorm[i_dv] += s_knorm[i_dv + s];
            }
            __syncthreads();
        }
        if (i_dv == 0) {
            const float at = __bfloat162float(a_proj[static_cast<size_t>(t) * num_v_heads + hv]);
            const float bt = __bfloat162float(b_proj[static_cast<size_t>(t) * num_v_heads + hv]);
            const float xsp = at + db_val;
            const float sp = (xsp > 20.0f) ? xsp : log1pf(expf(xsp));
            const float g = -a_val * sp;
            s_decay = expf(g);
            s_beta = 1.0f / (1.0f + expf(-bt));
        }
        __syncthreads();

        const float inv_qn = rsqrtf(s_qnorm[0] + eps) * q_scale;
        const float inv_kn = rsqrtf(s_knorm[0] + eps);
        const float decay = s_decay;
        const float beta = s_beta;

        float kv_mem = 0.0f;
        for (int k = 0; k < dk; ++k) {
            const float sk = S[k * dv + i_dv] * decay;
            S[k * dv + i_dv] = sk;
            kv_mem += sk * (s_k[k] * inv_kn);
        }
        const float delta = (v_t - kv_mem) * beta;
        float out_v = 0.0f;
        for (int k = 0; k < dk; ++k) {
            const float sk = S[k * dv + i_dv] + (s_k[k] * inv_kn) * delta;
            S[k * dv + i_dv] = sk;
            out_v += sk * (s_q[k] * inv_qn);
        }
        out[(static_cast<size_t>(t) * num_v_heads + hv) * dv + i_dv] = __float2bfloat16(out_v);
        __syncthreads();
    }
}

// Multiplicative RMSNormGated: y = rmsnorm(x) * w * silu(z)
// x, z: [T, num_v_heads, dv=128], w: [128]
__global__ void q35_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int total_heads, int dv, float eps) {
    const int h_idx = blockIdx.x;
    if (h_idx >= total_heads) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(h_idx) * dv;
    const __nv_bfloat16* zr = z + static_cast<size_t>(h_idx) * dv;
    __nv_bfloat16* yr = y + static_cast<size_t>(h_idx) * dv;

    const int i = threadIdx.x;
    float v = __bfloat162float(xr[i]);
    __shared__ float s_sq[128];
    s_sq[i] = v * v;
    __syncthreads();
    for (int s = dv / 2; s > 0; s >>= 1) {
        if (i < s) s_sq[i] += s_sq[i + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(dv) + eps);
    float zv = __bfloat162float(zr[i]);
    float silu_z = zv / (1.0f + expf(-zv));
    yr[i] = __float2bfloat16(v * inv_rms * __bfloat162float(w[i]) * silu_z);
}

// Full attention: split q_gate [T, nq*2*hd] into q [T, nq, hd] + gate [T, nq, hd],
// apply Zero-Centered RMSNorm on q & k, and partial NeoX RoPE on first rotary_dim dims.
__global__ void q35_qgate_split_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qgate,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int T, int nq, int hd, int rotary_dim, float rope_theta, float eps) {
    const int idx = blockIdx.x; // [0 .. T * nq)
    const int t = idx / nq;
    const int h = idx % nq;
    const __nv_bfloat16* src_q = qgate + (static_cast<size_t>(t) * nq + h) * (2 * hd);
    const __nv_bfloat16* src_g = src_q + hd;
    __nv_bfloat16* dst_q = q_out + static_cast<size_t>(idx) * hd;
    __nv_bfloat16* dst_g = gate_out + static_cast<size_t>(idx) * hd;

    const int i = threadIdx.x; // hd=256
    float qv = __bfloat162float(src_q[i]);
    dst_g[i] = src_g[i];

    __shared__ float s_sq[256];
    s_sq[i] = qv * qv;
    __syncthreads();
    for (int s = hd / 2; s > 0; s >>= 1) {
        if (i < s) s_sq[i] += s_sq[i + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(hd) + eps);
    float qn = qv * inv_rms * (1.0f + __bfloat162float(q_norm_w[i]));
    __shared__ float s_qn[256];
    s_qn[i] = qn;
    __syncthreads();

    if (i < rotary_dim) {
        int half_r = rotary_dim / 2;
        int pair = i % half_r;
        float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / static_cast<float>(rotary_dim));
        float ang = static_cast<float>(t) * inv_freq;
        float c = cosf(ang), s = sinf(ang);
        float a = s_qn[pair];
        float b = s_qn[pair + half_r];
        qn = (i < half_r) ? (a * c - b * s) : (b * c + a * s);
    }
    dst_q[i] = __float2bfloat16(qn);
}

__global__ void q35_k_norm_rope_kernel(
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int T, int nkv, int hd, int rotary_dim, float rope_theta, float eps) {
    const int idx = blockIdx.x; // [0 .. T * nkv)
    const int t = idx / nkv;
    __nv_bfloat16* kr = k + static_cast<size_t>(idx) * hd;

    const int i = threadIdx.x; // hd=256
    float kv = __bfloat162float(kr[i]);
    __shared__ float s_sq[256];
    s_sq[i] = kv * kv;
    __syncthreads();
    for (int s = hd / 2; s > 0; s >>= 1) {
        if (i < s) s_sq[i] += s_sq[i + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(hd) + eps);
    float kn = kv * inv_rms * (1.0f + __bfloat162float(k_norm_w[i]));
    __shared__ float s_kn[256];
    s_kn[i] = kn;
    __syncthreads();

    if (i < rotary_dim) {
        int half_r = rotary_dim / 2;
        int pair = i % half_r;
        float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / static_cast<float>(rotary_dim));
        float ang = static_cast<float>(t) * inv_freq;
        float c = cosf(ang), s = sinf(ang);
        float a = s_kn[pair];
        float b = s_kn[pair + half_r];
        kn = (i < half_r) ? (a * c - b * s) : (b * c + a * s);
    }
    kr[i] = __float2bfloat16(kn);
}

// Causal GQA attention with sigmoid output gate:
//   q, gate: [T, nq, hd], k, v: [T, nkv, hd], out: [T, nq, hd]
// 1 block per (t, hq), 256 threads (hd=256). Clean, exact, zero temp score matrix!
__global__ void q35_causal_gqa_gated_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int T, int nq, int nkv, int hd) {
    const int idx = blockIdx.x; // [0 .. T * nq)
    const int t = idx / nq;
    const int hq = idx % nq;
    const int hkv = hq / (nq / nkv);
    const int i = threadIdx.x; // hd=256
    const float scale = rsqrtf(static_cast<float>(hd));

    const float qv = __bfloat162float(q[static_cast<size_t>(idx) * hd + i]);
    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc = 0.0f;

    __shared__ float s_dot[256];
    for (int s = 0; s <= t; ++s) {
        const __nv_bfloat16* ks = k + (static_cast<size_t>(s) * nkv + hkv) * hd;
        const __nv_bfloat16* vs = v + (static_cast<size_t>(s) * nkv + hkv) * hd;
        s_dot[i] = qv * __bfloat162float(ks[i]);
        __syncthreads();
        for (int off = hd / 2; off > 0; off >>= 1) {
            if (i < off) s_dot[i] += s_dot[i + off];
            __syncthreads();
        }
        float score = s_dot[0] * scale;
        float m_new = fmaxf(m_prev, score);
        float alpha = expf(m_prev - m_new);
        float p = expf(score - m_new);
        acc = acc * alpha + p * __bfloat162float(vs[i]);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        __syncthreads();
    }
    float gv = __bfloat162float(gate[static_cast<size_t>(idx) * hd + i]);
    float sig_g = 1.0f / (1.0f + expf(-gv));
    out[static_cast<size_t>(idx) * hd + i] = __float2bfloat16((acc / l_prev) * sig_g);
}

// ============================================================================
// Weight Storage
// ============================================================================

struct LinWeight {
    void* ptr = nullptr;      // __nv_bfloat16* or uint8_t* (FP8 E4M3)
    float* d_scale = nullptr; // device scalar FP32 weight scale (FP8 mode)
    float scale = 1.0f;
    int out_dim = 0;
    int in_dim = 0;
    bool is_fp8 = false;
};

struct Qwen35Layer {
    bool is_full = false;
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln = nullptr;

    // Linear attn
    LinWeight in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
    __nv_bfloat16* conv1d_w = nullptr;
    __nv_bfloat16* A_log = nullptr;
    __nv_bfloat16* dt_bias = nullptr;
    __nv_bfloat16* norm_w = nullptr;

    // Full attn
    LinWeight q_proj, k_proj, v_proj, o_proj;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;

    // MLP
    LinWeight gate_proj, up_proj, down_proj;
};

} // namespace

struct Qwen35TextEncoder::Impl {
    Qwen35Config cfg;
    CublasLtEngine cublas_lt;
    cudaStream_t stream = nullptr;

    // Keep embed_tokens on CPU mmap to save ~1.9 GiB VRAM!
    SafetensorsFile shards[4];
    int num_shards = 0;
    std::unordered_map<std::string, int> key_to_shard;

    std::vector<void*> allocs;
    size_t weight_bytes = 0;
    bool use_fp8 = true;

    Qwen35Layer layers[32];
    __nv_bfloat16* final_norm = nullptr;
    __nv_bfloat16* d_deq_scratch = nullptr;
    size_t deq_scratch_elems = 0;
    __nv_fp8_e4m3* d_fp8_act = nullptr;
    float* d_row_scale = nullptr;
    size_t act_cap_elems = 0;
    size_t act_cap_rows = 0;

    bool loaded = false;

    void free_all() noexcept {
        for (void* p : allocs) if (p) cudaFree(p);
        allocs.clear();
        if (d_deq_scratch) { cudaFree(d_deq_scratch); d_deq_scratch = nullptr; }
        if (d_fp8_act) { cudaFree(d_fp8_act); d_fp8_act = nullptr; }
        if (d_row_scale) { cudaFree(d_row_scale); d_row_scale = nullptr; }
        deq_scratch_elems = 0;
        act_cap_elems = 0;
        act_cap_rows = 0;
        weight_bytes = 0;
        cublas_lt.destroy();
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        key_to_shard.clear();
        loaded = false;
    }

    const TensorInfo* find_tensor(const std::string& name, int* shard_idx_out = nullptr) const {
        auto it = key_to_shard.find(name);
        if (it == key_to_shard.end()) return nullptr;
        if (shard_idx_out) *shard_idx_out = it->second;
        return shards[it->second].find(name);
    }

    bool upload_bf16(const std::string& name, __nv_bfloat16*& out_ptr, std::string* err_out) {
        int si = -1;
        const TensorInfo* ti = find_tensor(name, &si);
        if (!ti) {
            if (err_out) *err_out = "Qwen35 missing tensor: " + name;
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
        out_ptr = reinterpret_cast<__nv_bfloat16*>(d_ptr);
        return true;
    }

    bool upload_linear(const std::string& name, LinWeight& out, bool quant_fp8, std::string* err_out) {
        int si = -1;
        const TensorInfo* ti = find_tensor(name, &si);
        if (!ti) {
            if (err_out) *err_out = "Qwen35 missing linear: " + name;
            return false;
        }
        out.out_dim = static_cast<int>(ti->shape[0]);
        out.in_dim = static_cast<int>(ti->shape[1]);
        const size_t elems = static_cast<size_t>(out.out_dim) * out.in_dim;
        const size_t bf16_bytes = elems * sizeof(__nv_bfloat16);

        if (!quant_fp8 || elems < 4096 * 64) {
            void* d_ptr = nullptr;
            if (!check_cuda(cudaMalloc(&d_ptr, bf16_bytes), name.c_str(), err_out)) return false;
            if (!check_cuda(cudaMemcpy(d_ptr, shards[si].data_ptr(*ti), bf16_bytes, cudaMemcpyHostToDevice),
                            name.c_str(), err_out)) {
                cudaFree(d_ptr);
                return false;
            }
            allocs.push_back(d_ptr);
            weight_bytes += bf16_bytes;
            out.ptr = d_ptr;
            out.is_fp8 = false;
            out.scale = 1.0f;
            return true;
        }

        // Reuse d_deq_scratch as BF16 upload staging
        if (elems > deq_scratch_elems) {
            if (d_deq_scratch) cudaFree(d_deq_scratch);
            if (!check_cuda(cudaMalloc(&d_deq_scratch, bf16_bytes), "q35 stage", err_out)) return false;
            deq_scratch_elems = elems;
        }
        if (!check_cuda(cudaMemcpyAsync(d_deq_scratch, shards[si].data_ptr(*ti), bf16_bytes,
                                        cudaMemcpyHostToDevice, stream), name.c_str(), err_out)) return false;

        unsigned int* d_amax = nullptr;
        if (!check_cuda(cudaMalloc(&d_amax, sizeof(unsigned int)), "q35 amax", err_out)) return false;
        cudaMemsetAsync(d_amax, 0, sizeof(unsigned int), stream);
        q35_amax_bf16_kernel<<<256, 256, 0, stream>>>(d_deq_scratch, elems, d_amax);
        unsigned int h_bits = 0;
        cudaMemcpyAsync(&h_bits, d_amax, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        cudaFree(d_amax);

        float amax = 0.0f;
        std::memcpy(&amax, &h_bits, sizeof(float));
        if (amax < 1e-12f) amax = 1e-12f;
        const float scale = amax / 448.0f;
        const float inv_scale = 1.0f / scale;

        uint8_t* d_fp8 = nullptr;
        float* d_scale = nullptr;
        if (!check_cuda(cudaMalloc(&d_fp8, elems), name.c_str(), err_out) ||
            !check_cuda(cudaMalloc(&d_scale, sizeof(float)), name.c_str(), err_out)) {
            cudaFree(d_fp8); cudaFree(d_scale);
            return false;
        }
        q35_quant_bf16_to_fp8_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(
            d_deq_scratch, d_fp8, inv_scale, elems);
        cudaMemcpyAsync(d_scale, &scale, sizeof(float), cudaMemcpyHostToDevice, stream);

        allocs.push_back(d_fp8);
        allocs.push_back(d_scale);
        weight_bytes += elems + sizeof(float);
        out.ptr = d_fp8;
        out.d_scale = d_scale;
        out.is_fp8 = true;
        out.scale = scale;
        return true;
    }

    // Native SM120 FP8 W8A8 TC linear projection (zero full-weight dequantization!)
    bool linear(const __nv_bfloat16* x, const LinWeight& w, int T, __nv_bfloat16* y, std::string* err_out) {
        if (!w.is_fp8) {
            return cublas_lt.gemm_bf16(T, w.out_dim, w.in_dim, x,
                                       reinterpret_cast<const __nv_bfloat16*>(w.ptr),
                                       y, 1.0f, 0.0f, nullptr, stream, err_out);
        }
        const size_t act_elems = static_cast<size_t>(T) * w.in_dim;
        if (act_elems > act_cap_elems) {
            if (d_fp8_act) cudaFree(d_fp8_act);
            if (!check_cuda(cudaMalloc(&d_fp8_act, act_elems), "q35 fp8 act", err_out)) return false;
            act_cap_elems = act_elems;
        }
        if (static_cast<size_t>(T) > act_cap_rows) {
            if (d_row_scale) cudaFree(d_row_scale);
            if (!check_cuda(cudaMalloc(&d_row_scale, static_cast<size_t>(T) * sizeof(float)), "q35 row scale", err_out)) return false;
            act_cap_rows = static_cast<size_t>(T);
        }
        q35_quant_act_rowwise_kernel<<<T, 256, 0, stream>>>(x, d_fp8_act, d_row_scale, w.in_dim >> 3);
        if (!cublas_lt.gemm_fp8_e4m3(T, w.out_dim, w.in_dim,
                                     d_fp8_act,
                                     reinterpret_cast<const __nv_fp8_e4m3*>(w.ptr),
                                     nullptr, w.d_scale,
                                     y, 1.0f / 28672.0f, stream, err_out)) {
            return false;
        }
        const int cols_div8 = w.out_dim >> 3;
        const size_t total_vec = static_cast<size_t>(T) * cols_div8;
        q35_mul_row_scale_bf16_kernel<<<static_cast<unsigned>((total_vec + 255) / 256), 256, 0, stream>>>(
            y, d_row_scale, T, cols_div8);
        return true;
    }
};

Qwen35TextEncoder::Qwen35TextEncoder() : impl_(new Impl()) {}
Qwen35TextEncoder::~Qwen35TextEncoder() { unload(); delete impl_; }

bool Qwen35TextEncoder::load(const std::string& text_encoder_dir, bool online_fp8, std::string* err_out) {
    unload();
    impl_->use_fp8 = online_fp8;

    std::string dir = text_encoder_dir;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += "/";

    // Open all 4 shards
    impl_->num_shards = 4;
    for (int i = 0; i < 4; ++i) {
        std::string sp = dir + "model-0000" + std::to_string(i + 1) + "-of-00004.safetensors";
        if (!impl_->shards[i].open(sp, err_out)) return false;
        for (const auto& ti : impl_->shards[i].tensors()) {
            impl_->key_to_shard[ti.name] = i;
        }
    }

    // WDDM VRAM safety check before loading 9B TE
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const double free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
        const double need_gib = online_fp8 ? 6.8 : 13.5;
        if (free_gib < need_gib) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Qwen35TextEncoder: insufficient free VRAM (" << free_gib << " GiB < " << need_gib << " GiB needed)";
                *err_out = oss.str();
            }
            return false;
        }
    }

    if (!check_cuda(cudaStreamCreate(&impl_->stream), "q35 stream", err_out)) return false;
    if (!impl_->cublas_lt.init(CublasLtEngine::kDefaultWorkspaceBytes, err_out)) return false;
    cudaFuncSetAttribute(q35_gated_deltanet_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);

    for (int i = 0; i < impl_->cfg.num_hidden_layers; ++i) {
        std::string pfx = "language_model.layers." + std::to_string(i) + ".";
        Qwen35Layer& L = impl_->layers[i];
        L.is_full = impl_->cfg.is_full_attention_layer(i);

        if (!impl_->upload_bf16(pfx + "input_layernorm.weight", L.input_ln, err_out) ||
            !impl_->upload_bf16(pfx + "post_attention_layernorm.weight", L.post_ln, err_out)) return false;

        if (!L.is_full) {
            if (!impl_->upload_linear(pfx + "linear_attn.in_proj_qkv.weight", L.in_proj_qkv, online_fp8, err_out) ||
                !impl_->upload_linear(pfx + "linear_attn.in_proj_z.weight", L.in_proj_z, online_fp8, err_out) ||
                !impl_->upload_linear(pfx + "linear_attn.in_proj_a.weight", L.in_proj_a, false, err_out) ||
                !impl_->upload_linear(pfx + "linear_attn.in_proj_b.weight", L.in_proj_b, false, err_out) ||
                !impl_->upload_linear(pfx + "linear_attn.out_proj.weight", L.out_proj, online_fp8, err_out) ||
                !impl_->upload_bf16(pfx + "linear_attn.conv1d.weight", L.conv1d_w, err_out) ||
                !impl_->upload_bf16(pfx + "linear_attn.A_log", L.A_log, err_out) ||
                !impl_->upload_bf16(pfx + "linear_attn.dt_bias", L.dt_bias, err_out) ||
                !impl_->upload_bf16(pfx + "linear_attn.norm.weight", L.norm_w, err_out)) return false;
        } else {
            if (!impl_->upload_linear(pfx + "self_attn.q_proj.weight", L.q_proj, online_fp8, err_out) ||
                !impl_->upload_linear(pfx + "self_attn.k_proj.weight", L.k_proj, online_fp8, err_out) ||
                !impl_->upload_linear(pfx + "self_attn.v_proj.weight", L.v_proj, online_fp8, err_out) ||
                !impl_->upload_linear(pfx + "self_attn.o_proj.weight", L.o_proj, online_fp8, err_out) ||
                !impl_->upload_bf16(pfx + "self_attn.q_norm.weight", L.q_norm, err_out) ||
                !impl_->upload_bf16(pfx + "self_attn.k_norm.weight", L.k_norm, err_out)) return false;
        }

        if (!impl_->upload_linear(pfx + "mlp.gate_proj.weight", L.gate_proj, online_fp8, err_out) ||
            !impl_->upload_linear(pfx + "mlp.up_proj.weight", L.up_proj, online_fp8, err_out) ||
            !impl_->upload_linear(pfx + "mlp.down_proj.weight", L.down_proj, online_fp8, err_out)) return false;
    }

    if (!impl_->upload_bf16("language_model.norm.weight", impl_->final_norm, err_out)) return false;
    if (impl_->d_deq_scratch) {
        cudaFree(impl_->d_deq_scratch);
        impl_->d_deq_scratch = nullptr;
        impl_->deq_scratch_elems = 0;
    }
    cudaStreamSynchronize(impl_->stream);
    impl_->loaded = true;
    return true;
}

void Qwen35TextEncoder::unload() noexcept {
    if (impl_) impl_->free_all();
}

bool Qwen35TextEncoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const Qwen35Config& Qwen35TextEncoder::config() const noexcept { return impl_->cfg; }

bool Qwen35TextEncoder::encode(
    const std::vector<int32_t>& token_ids,
    std::vector<float>& hidden_states_out,
    Qwen35EncodeStats* stats_out,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "Qwen35TextEncoder not loaded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int T = static_cast<int>(token_ids.size());
    const int D = impl_->cfg.hidden_size;         // 4096
    const int I = impl_->cfg.intermediate_size;   // 12288
    const int conv_dim = 2 * impl_->cfg.qk_dim() + impl_->cfg.v_dim(); // 8192

    // Gather token embeddings on CPU from mmap shard
    int emb_si = -1;
    const TensorInfo* emb_ti = impl_->find_tensor("language_model.embed_tokens.weight", &emb_si);
    if (!emb_ti) {
        if (err_out) *err_out = "Qwen35 missing language_model.embed_tokens.weight";
        return false;
    }
    const uint16_t* emb_base = reinterpret_cast<const uint16_t*>(impl_->shards[emb_si].data_ptr(*emb_ti));
    std::vector<uint16_t> h_x(static_cast<size_t>(T) * D);
    for (int t = 0; t < T; ++t) {
        int id = token_ids[t];
        if (id < 0 || id >= impl_->cfg.vocab_size) id = 0;
        std::memcpy(h_x.data() + static_cast<size_t>(t) * D,
                    emb_base + static_cast<size_t>(id) * D,
                    static_cast<size_t>(D) * sizeof(uint16_t));
    }

    __nv_bfloat16 *d_x = nullptr, *d_xn = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_qkv_c = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
    __nv_bfloat16 *d_gdn_out = nullptr, *d_attn_out = nullptr;
    __nv_bfloat16 *d_qg = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_mlp_g = nullptr, *d_mlp_u = nullptr, *d_mlp_o = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_x); cudaFree(d_xn);
        cudaFree(d_qkv); cudaFree(d_qkv_c); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_gdn_out); cudaFree(d_attn_out);
        cudaFree(d_qg); cudaFree(d_q); cudaFree(d_gate); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_mlp_g); cudaFree(d_mlp_u); cudaFree(d_mlp_o);
    };

    const size_t TD = static_cast<size_t>(T) * D;
    const size_t TI = static_cast<size_t>(T) * I;
    const size_t TC = static_cast<size_t>(T) * conv_dim;

    if (!check_cuda(cudaMalloc(&d_x, TD * 2), "q35 d_x", err_out) ||
        !check_cuda(cudaMalloc(&d_xn, TD * 2), "q35 d_xn", err_out) ||
        !check_cuda(cudaMalloc(&d_qkv, TC * 2), "q35 d_qkv", err_out) ||
        !check_cuda(cudaMalloc(&d_qkv_c, TC * 2), "q35 d_qkv_c", err_out) ||
        !check_cuda(cudaMalloc(&d_z, TD * 2), "q35 d_z", err_out) ||
        !check_cuda(cudaMalloc(&d_a, static_cast<size_t>(T) * 32 * 2), "q35 d_a", err_out) ||
        !check_cuda(cudaMalloc(&d_b, static_cast<size_t>(T) * 32 * 2), "q35 d_b", err_out) ||
        !check_cuda(cudaMalloc(&d_gdn_out, TD * 2), "q35 d_gdn_out", err_out) ||
        !check_cuda(cudaMalloc(&d_attn_out, TD * 2), "q35 d_attn_out", err_out) ||
        !check_cuda(cudaMalloc(&d_qg, TC * 2), "q35 d_qg", err_out) ||
        !check_cuda(cudaMalloc(&d_q, TD * 2), "q35 d_q", err_out) ||
        !check_cuda(cudaMalloc(&d_gate, TD * 2), "q35 d_gate", err_out) ||
        !check_cuda(cudaMalloc(&d_k, static_cast<size_t>(T) * 1024 * 2), "q35 d_k", err_out) ||
        !check_cuda(cudaMalloc(&d_v, static_cast<size_t>(T) * 1024 * 2), "q35 d_v", err_out) ||
        !check_cuda(cudaMalloc(&d_mlp_g, TI * 2), "q35 d_mlp_g", err_out) ||
        !check_cuda(cudaMalloc(&d_mlp_u, TI * 2), "q35 d_mlp_u", err_out) ||
        !check_cuda(cudaMalloc(&d_mlp_o, TD * 2), "q35 d_mlp_o", err_out)) {
        cleanup();
        return false;
    }

    cudaMemcpyAsync(d_x, h_x.data(), TD * 2, cudaMemcpyHostToDevice, impl_->stream);

    for (int li = 0; li < impl_->cfg.num_hidden_layers; ++li) {
        const Qwen35Layer& L = impl_->layers[li];
        q35_rmsnorm_zero_centered_kernel<<<T, 256, 0, impl_->stream>>>(
            d_x, L.input_ln, d_xn, T, D, impl_->cfg.rms_norm_eps);

        if (!L.is_full) {
            if (!impl_->linear(d_xn, L.in_proj_qkv, T, d_qkv, err_out) ||
                !impl_->linear(d_xn, L.in_proj_z, T, d_z, err_out) ||
                !impl_->linear(d_xn, L.in_proj_a, T, d_a, err_out) ||
                !impl_->linear(d_xn, L.in_proj_b, T, d_b, err_out)) {
                cleanup(); return false;
            }
            q35_conv1d_silu_kernel<<<static_cast<unsigned>((TC + 255) / 256), 256, 0, impl_->stream>>>(
                d_qkv, L.conv1d_w, d_qkv_c, T, conv_dim, impl_->cfg.linear_conv_kernel_dim);
            q35_gated_deltanet_kernel<<<impl_->cfg.linear_num_value_heads, impl_->cfg.linear_value_head_dim, 65536, impl_->stream>>>(
                d_qkv_c, d_a, d_b, L.A_log, L.dt_bias, d_gdn_out,
                T, impl_->cfg.linear_num_key_heads, impl_->cfg.linear_num_value_heads,
                impl_->cfg.linear_key_head_dim, impl_->cfg.linear_value_head_dim, impl_->cfg.rms_norm_eps);
            q35_rmsnorm_gated_kernel<<<T * impl_->cfg.linear_num_value_heads, impl_->cfg.linear_value_head_dim, 0, impl_->stream>>>(
                d_gdn_out, d_z, L.norm_w, d_gdn_out,
                T * impl_->cfg.linear_num_value_heads, impl_->cfg.linear_value_head_dim, impl_->cfg.rms_norm_eps);
            if (!impl_->linear(d_gdn_out, L.out_proj, T, d_attn_out, err_out)) {
                cleanup(); return false;
            }
        } else {
            if (!impl_->linear(d_xn, L.q_proj, T, d_qg, err_out) ||
                !impl_->linear(d_xn, L.k_proj, T, d_k, err_out) ||
                !impl_->linear(d_xn, L.v_proj, T, d_v, err_out)) {
                cleanup(); return false;
            }
            q35_qgate_split_norm_rope_kernel<<<T * impl_->cfg.num_attention_heads, impl_->cfg.head_dim, 0, impl_->stream>>>(
                d_qg, L.q_norm, d_q, d_gate, T, impl_->cfg.num_attention_heads, impl_->cfg.head_dim,
                impl_->cfg.rotary_dim(), impl_->cfg.rope_theta, impl_->cfg.rms_norm_eps);
            q35_k_norm_rope_kernel<<<T * impl_->cfg.num_key_value_heads, impl_->cfg.head_dim, 0, impl_->stream>>>(
                d_k, L.k_norm, T, impl_->cfg.num_key_value_heads, impl_->cfg.head_dim,
                impl_->cfg.rotary_dim(), impl_->cfg.rope_theta, impl_->cfg.rms_norm_eps);
            q35_causal_gqa_gated_kernel<<<T * impl_->cfg.num_attention_heads, impl_->cfg.head_dim, 0, impl_->stream>>>(
                d_q, d_k, d_v, d_gate, d_gdn_out, T,
                impl_->cfg.num_attention_heads, impl_->cfg.num_key_value_heads, impl_->cfg.head_dim);
            if (!impl_->linear(d_gdn_out, L.o_proj, T, d_attn_out, err_out)) {
                cleanup(); return false;
            }
        }

        q35_add_inplace_bf16_kernel<<<static_cast<unsigned>((TD + 255) / 256), 256, 0, impl_->stream>>>(
            d_x, d_attn_out, TD);

        // MLP
        q35_rmsnorm_zero_centered_kernel<<<T, 256, 0, impl_->stream>>>(
            d_x, L.post_ln, d_xn, T, D, impl_->cfg.rms_norm_eps);
        if (!impl_->linear(d_xn, L.gate_proj, T, d_mlp_g, err_out) ||
            !impl_->linear(d_xn, L.up_proj, T, d_mlp_u, err_out)) {
            cleanup(); return false;
        }
        q35_swiglu_bf16_kernel<<<static_cast<unsigned>((TI + 255) / 256), 256, 0, impl_->stream>>>(
            d_mlp_g, d_mlp_u, d_mlp_g, TI);
        if (!impl_->linear(d_mlp_g, L.down_proj, T, d_mlp_o, err_out)) {
            cleanup(); return false;
        }
        q35_add_inplace_bf16_kernel<<<static_cast<unsigned>((TD + 255) / 256), 256, 0, impl_->stream>>>(
            d_x, d_mlp_o, TD);
    }

    // Final Zero-Centered RMSNorm
    q35_rmsnorm_zero_centered_kernel<<<T, 256, 0, impl_->stream>>>(
        d_x, impl_->final_norm, d_xn, T, D, impl_->cfg.rms_norm_eps);

    cudaMemcpyAsync(h_x.data(), d_xn, TD * 2, cudaMemcpyDeviceToHost, impl_->stream);
    if (!check_cuda(cudaStreamSynchronize(impl_->stream), "q35 encode sync", err_out)) {
        cleanup();
        return false;
    }

    cleanup();
    hidden_states_out.resize(TD);
    for (size_t i = 0; i < TD; ++i) {
        uint32_t u = static_cast<uint32_t>(h_x[i]) << 16;
        std::memcpy(&hidden_states_out[i], &u, sizeof(float));
    }

    if (stats_out) {
        stats_out->encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->seq_len = T;
        stats_out->peak_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

} // namespace fk
