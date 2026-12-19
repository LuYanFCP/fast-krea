#include "fk/flash_attn.cuh"
#include "fk/qwen21_dit.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace fk {

namespace {

inline size_t align_up(size_t n, size_t alignment) noexcept {
    return (n + alignment - 1) & ~(alignment - 1);
}

bool check_cuda(cudaError_t err, const char* ctx, std::string* err_out) {
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << ctx << ": CUDA error " << static_cast<int>(err)
            << " (" << cudaGetErrorString(err) << ")";
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// Qwen-Image-2.1-Turbo CUDA Kernels
// ============================================================================

// ZeroCenterRMSNorm: y = (x / sqrt(mean(x^2) + eps)) * (weight + 1.0)
// Grid: (rows), Block: (256)
__global__ void q21_zero_center_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    __shared__ float smem[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        const float w = __bfloat162float(weight[d]) + 1.0f;
        yr[d] = __float2bfloat16(v * inv_rms * w);
    }
}

// Non-affine LayerNorm + scale-only modulation with optional causal_condition split:
//   y[row, d] = ((x[row, d] - mean) / sqrt(var + eps)) * (1.0 + scale[d])
// If prefix_len > 0 and row < prefix_len, reads scale from mod_zero; else from mod_real.
// Grid: (rows), Block: (256)
__global__ void q21_layernorm_modulate_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale_real,
    const __nv_bfloat16* __restrict__ scale_zero,
    __nv_bfloat16* __restrict__ y,
    int dim,
    int prefix_len,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * dim;
    const __nv_bfloat16* sc = (prefix_len > 0 && row < prefix_len && scale_zero != nullptr)
                                  ? scale_zero
                                  : scale_real;

    float sum = 0.0f;
    float sum_sq = 0.0f;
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
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float t_sum = (lane < 8) ? s_sum[lane] : 0.0f;
        float t_sq  = (lane < 8) ? s_sq[lane]  : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t_sum += __shfl_xor_sync(0xffffffffu, t_sum, off);
            t_sq  += __shfl_xor_sync(0xffffffffu, t_sq, off);
        }
        if (lane == 0) {
            const float mean = t_sum / static_cast<float>(dim);
            const float var = fmaxf(t_sq / static_cast<float>(dim) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        const float norm_v = (__bfloat162float(xr[d]) - mean) * inv_std;
        const float s = 1.0f + __bfloat162float(sc[d]);
        yr[d] = __float2bfloat16(norm_v * s);
    }
}

// Residual add with tanh gate: h[row, d] += tanhf(gate[d]) * delta[row, d]
// Grid: ((rows * dim + 255) / 256), Block: (256)
__global__ void q21_residual_tanh_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gate_real,
    const __nv_bfloat16* __restrict__ gate_zero,
    int rows,
    int dim,
    int prefix_len) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * dim;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / dim);
    const int d = static_cast<int>(idx % dim);
    const __nv_bfloat16* g = (prefix_len > 0 && row < prefix_len && gate_zero != nullptr)
                                 ? gate_zero
                                 : gate_real;
    const float hv = __bfloat162float(h[idx]);
    const float dv = __bfloat162float(delta[idx]);
    const float gv = tanhf(__bfloat162float(g[d]));
    h[idx] = __float2bfloat16(hv + gv * dv);
}

// Fused per-head QK-RMSNorm (multiplicative weight, head_dim=128) + interleaved complex RoPE.
// Grid: (seq_len, num_heads), Block: (64) — each thread handles one complex pair (2*p, 2*p+1).
__global__ void q21_qk_norm_rope_interleaved_128_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int num_heads,
    float eps) {
    const int pos = blockIdx.x;
    const int head = blockIdx.y;
    const int p = threadIdx.x; // 0..63

    __nv_bfloat16* vec = x + (static_cast<size_t>(pos) * num_heads + head) * 128;
    const float v0 = __bfloat162float(vec[2 * p]);
    const float v1 = __bfloat162float(vec[2 * p + 1]);

    // Reduce sum_sq over 64 threads (2 warps)
    float sq = v0 * v0 + v1 * v1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float warp_sq[2];
    const int warp = p >> 5;
    const int lane = p & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((warp_sq[0] + warp_sq[1]) * (1.0f / 128.0f) + eps);

    const float n0 = v0 * inv_rms * __bfloat162float(weight[2 * p]);
    const float n1 = v1 * inv_rms * __bfloat162float(weight[2 * p + 1]);

    const float c = cos_table[static_cast<size_t>(pos) * 64 + p];
    const float s = sin_table[static_cast<size_t>(pos) * 64 + p];
    vec[2 * p]     = __float2bfloat16(n0 * c - n1 * s);
    vec[2 * p + 1] = __float2bfloat16(n0 * s + n1 * c);
}

// Elementwise SiLU: out[i] = silu(in[i])
__global__ void q21_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(in[i]);
    out[i] = __float2bfloat16(v / (1.0f + expf(-v)));
}

// Elementwise GELU(approximate="tanh") in-place
__global__ void q21_gelu_tanh_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(x[i]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

// SwiGLU in-place: gate[i] = silu(gate[i]) * up[i]
__global__ void q21_swiglu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    gate[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

// Vectorized split of packed QKV [seq_m, 3*D] -> q[seq_m, D], k[seq_m, D], v[seq_m, D]
// Uses uint4 (8 BF16 elements per transaction). Requires D % 8 == 0 (4096 % 8 == 0).
__global__ void q21_split_qkv_bf16_kernel(
    const uint4* __restrict__ qkv,
    uint4* __restrict__ q,
    uint4* __restrict__ k,
    uint4* __restrict__ v,
    int seq_m,
    int d_vec,
    const float* __restrict__ row_scale,
    const float* __restrict__ rel_scale) {
    const size_t total = static_cast<size_t>(seq_m) * static_cast<size_t>(d_vec);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(d_vec));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * static_cast<size_t>(d_vec));
    const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(3 * d_vec) + static_cast<size_t>(col);
    uint4 qv = qkv[src_base];
    uint4 kv = qkv[src_base + static_cast<size_t>(d_vec)];
    uint4 vv = qkv[src_base + static_cast<size_t>(2 * d_vec)];
    if (row_scale && rel_scale) {
        const float rs = row_scale[row];
        const int col_base = col << 3;
        const int d_elems = d_vec << 3;
        __nv_bfloat16 qb[8], kb[8], vb[8];
        *reinterpret_cast<uint4*>(qb) = qv;
        *reinterpret_cast<uint4*>(kb) = kv;
        *reinterpret_cast<uint4*>(vb) = vv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qb[i] = __float2bfloat16(__bfloat162float(qb[i]) * rs * rel_scale[col_base + i]);
            kb[i] = __float2bfloat16(__bfloat162float(kb[i]) * rs * rel_scale[d_elems + col_base + i]);
            vb[i] = __float2bfloat16(__bfloat162float(vb[i]) * rs * rel_scale[2 * d_elems + col_base + i]);
        }
        qv = *reinterpret_cast<const uint4*>(qb);
        kv = *reinterpret_cast<const uint4*>(kb);
        vv = *reinterpret_cast<const uint4*>(vb);
    }
    q[idx] = qv;
    k[idx] = kv;
    v[idx] = vv;
}

// Vectorized fused SwiGLU on packed Gate+Proj [seq_m, 2*F] -> out[seq_m, F]
// Uses uint4 (8 BF16 elements per transaction). Requires F % 8 == 0 (12288 % 8 == 0).
// Supports optional fused FP8 row_scale[m] * rel_scale[n] epilogue.
__global__ void q21_swiglu_packed_bf16_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    int seq_m,
    int f_vec,
    const float* __restrict__ row_scale,
    const float* __restrict__ rel_scale) {
    const size_t total = static_cast<size_t>(seq_m) * static_cast<size_t>(f_vec);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(f_vec));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * static_cast<size_t>(f_vec));
    const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(2 * f_vec) + static_cast<size_t>(col);

    const uint4 gv = gate_up[src_base];
    const uint4 uv = gate_up[src_base + static_cast<size_t>(f_vec)];
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    if (row_scale && rel_scale) {
        const float rs = row_scale[row];
        const int col_base = col << 3;
        const int f_elems = f_vec << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __bfloat162float(gb[i]) * rs * rel_scale[col_base + i];
            const float u = __bfloat162float(ub[i]) * rs * rel_scale[f_elems + col_base + i];
            ob[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __bfloat162float(gb[i]);
            const float u = __bfloat162float(ub[i]);
            ob[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        }
    }
    out[idx] = ov;
}

// Cast FP32 -> BF16
__global__ void q21_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(src[i]);
}

// Euler step on GPU in FP32: lat_f32[i] += dt * bf16_to_f32(vpred_bf16[i])
__global__ void q21_euler_step_f32_kernel(
    float* __restrict__ lat_f32,
    const __nv_bfloat16* __restrict__ vpred_bf16,
    float dt,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    lat_f32[i] += dt * __bfloat162float(vpred_bf16[i]);
}

// Flow-matching latent inpainting blend:
//   lat[p, c] = m * lat[p, c] + (1 - m) * ((1 - sigma_next) * z0[p, c] + sigma_next * noise[p, c])
// where m = mask[p] in [0, 1] (1 = regenerate, 0 = preserve original image latent).
__global__ void q21_inpaint_blend_f32_kernel(
    float* __restrict__ lat_f32,
    const float* __restrict__ z0_f32,
    const float* __restrict__ noise_f32,
    const float* __restrict__ mask_hw,
    int L_img,
    int C,
    float sigma_next) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(L_img) * static_cast<size_t>(C);
    if (idx >= total) return;
    const int p = static_cast<int>(idx / static_cast<size_t>(C));
    const float m = mask_hw[p];
    const float z_known = (1.0f - sigma_next) * z0_f32[idx] + sigma_next * noise_f32[idx];
    lat_f32[idx] = m * lat_f32[idx] + (1.0f - m) * z_known;
}

// Build host 3-axis RoPE cos/sin tables [L_total, 64] FP32 (axes_dims = {16, 56, 56}, theta = 10000).
void build_q21_rope_tables_host(
    const QwenImage21RopeIds& ids,
    const std::array<int, 3>& axes_dims,
    double theta,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out) {
    const size_t L = ids.frame.size();
    const int half0 = axes_dims[0] / 2; // 8
    const int half1 = axes_dims[1] / 2; // 28
    const int half2 = axes_dims[2] / 2; // 28
    const int total_half = half0 + half1 + half2; // 64

    std::vector<double> inv0(half0), inv1(half1), inv2(half2);
    for (int i = 0; i < half0; ++i) inv0[i] = 1.0 / std::pow(theta, (2.0 * i) / axes_dims[0]);
    for (int i = 0; i < half1; ++i) inv1[i] = 1.0 / std::pow(theta, (2.0 * i) / axes_dims[1]);
    for (int i = 0; i < half2; ++i) inv2[i] = 1.0 / std::pow(theta, (2.0 * i) / axes_dims[2]);

    cos_out.resize(L * total_half);
    sin_out.resize(L * total_half);

    for (size_t s = 0; s < L; ++s) {
        float* c_row = cos_out.data() + s * total_half;
        float* s_row = sin_out.data() + s * total_half;
        const double pf = static_cast<double>(ids.frame[s]);
        const double ph = static_cast<double>(ids.height[s]);
        const double pw = static_cast<double>(ids.width[s]);

        int col = 0;
        for (int i = 0; i < half0; ++i, ++col) {
            const double a = pf * inv0[i];
            c_row[col] = static_cast<float>(std::cos(a));
            s_row[col] = static_cast<float>(std::sin(a));
        }
        for (int i = 0; i < half1; ++i, ++col) {
            const double a = ph * inv1[i];
            c_row[col] = static_cast<float>(std::cos(a));
            s_row[col] = static_cast<float>(std::sin(a));
        }
        for (int i = 0; i < half2; ++i, ++col) {
            const double a = pw * inv2[i];
            c_row[col] = static_cast<float>(std::cos(a));
            s_row[col] = static_cast<float>(std::sin(a));
        }
    }
}

void fill_sinusoidal_timestep_bf16(float t_unit, __nv_bfloat16* out_256) {
    // Matches QwenImage21TemporalTimesteps(timestep_dim=256, max_period=10000, time_factor=1000.0)
    // cos in [0..127], sin in [128..255]
    const double t_scaled = 1000.0 * static_cast<double>(t_unit);
    constexpr int kHalf = 128;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < kHalf; ++i) {
        const double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(kHalf));
        const double arg = t_scaled * freq;
        out_256[i]         = __float2bfloat16(static_cast<float>(std::cos(arg)));
        out_256[kHalf + i] = __float2bfloat16(static_cast<float>(std::sin(arg)));
    }
}

bool convert_lora_2d_to_bf16_host(
    const SafetensorsFile& sf,
    const TensorInfo& ti,
    int rows,
    int cols,
    bool transpose,
    std::vector<__nv_bfloat16>& out,
    std::string* err_out) {
    const uint8_t* src = sf.data_ptr(ti);
    if (!src) {
        if (err_out) *err_out = "Missing LoRA tensor data for " + ti.name;
        return false;
    }
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    out.resize(n);

    auto read_bf16 = [&](size_t idx) -> __nv_bfloat16 {
        if (ti.dtype == DType::BF16) {
            __nv_bfloat16 b{};
            std::memcpy(&b, src + idx * sizeof(__nv_bfloat16), sizeof(__nv_bfloat16));
            return b;
        }
        if (ti.dtype == DType::F32) {
            float v = 0.0f;
            std::memcpy(&v, src + idx * sizeof(float), sizeof(float));
            return __float2bfloat16(v);
        }
        if (ti.dtype == DType::F16) {
            __half h{};
            std::memcpy(&h, src + idx * sizeof(__half), sizeof(__half));
            return __float2bfloat16(__half2float(h));
        }
        return __float2bfloat16(0.0f);
    };

    if (ti.dtype != DType::BF16 && ti.dtype != DType::F32 && ti.dtype != DType::F16) {
        if (err_out) *err_out = "Unsupported LoRA dtype for " + ti.name + ": " + dtype_name(ti.dtype);
        return false;
    }

    if (!transpose) {
        if (ti.dtype == DType::BF16) {
            std::memcpy(out.data(), src, n * sizeof(__nv_bfloat16));
        } else {
            for (size_t i = 0; i < n; ++i) {
                out[i] = read_bf16(i);
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                out[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                    read_bf16(static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c));
            }
        }
    }
    return true;
}

// Fast vectorized row-wise FP8 E4M3 -> BF16 dequantization:
//   dst[row, col] = bf16(fp8_e4m3_to_f32(src[row, col]) * row_scale[row])
// Requires cols % 8 == 0 (true for all Qwen-Image-2.1 4096/12288 linears).
__global__ void q21_dequant_fp8_rowwise_bf16_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int cols_div8) {
    const size_t total_vec = static_cast<size_t>(rows) * static_cast<size_t>(cols_div8);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(cols_div8));
    const float s = row_scale[row];
    const uint2 packed = reinterpret_cast<const uint2*>(src)[idx];
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&packed);
    __nv_bfloat16 out_vals[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(&b[k]);
        out_vals[k] = __float2bfloat16(static_cast<float>(q) * s);
    }
    reinterpret_cast<uint4*>(dst)[idx] = *reinterpret_cast<const uint4*>(out_vals);
}

void launch_q21_dequant_fp8_rowwise_bf16(
    const uint8_t* d_src,
    const float* d_row_scale,
    __nv_bfloat16* d_dst,
    int rows,
    int cols,
    cudaStream_t stream) {
    const int cols_div8 = cols >> 3;
    const size_t total_vec = static_cast<size_t>(rows) * static_cast<size_t>(cols_div8);
    if (total_vec == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total_vec + threads - 1) / threads);
    q21_dequant_fp8_rowwise_bf16_kernel<<<grid, threads, 0, stream>>>(
        d_src, d_row_scale, d_dst, rows, cols_div8);
}

// Fast per-token (row-wise) BF16 -> FP8 E4M3 quantization:
//   row_scale[m] = (max_k |x[m, k]| / 448.0f) * post_scale_mul
//   dst[m, k]    = fp8_e4m3(x[m, k] / (max_k |x[m, k]| / 448.0f))
// Eliminates cross-token outlier squashing AND replaces cudaMemset+atomicMax with 1 block/row.
constexpr float kFp8E4M3MaxVal = 448.0f;
constexpr float kFp8RowScaleAlpha = 1.0f / 28672.0f; // 1 / (448 * 64)
constexpr float kFp8RowScaleInvAlpha = 28672.0f;

__global__ void q21_quant_rowwise_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    float* __restrict__ row_scale_out,
    int cols_div8) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* srow = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * static_cast<size_t>(cols_div8);
    uint2* drow = reinterpret_cast<uint2*>(dst) + static_cast<size_t>(row) * static_cast<size_t>(cols_div8);

    float amax = 0.0f;
    for (int c = tid; c < cols_div8; c += blockDim.x) {
        const uint4 raw = srow[c];
        __nv_bfloat16 vals[8];
        *reinterpret_cast<uint4*>(vals) = raw;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(__bfloat162float(vals[k])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smem[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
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
    const float inv_s = kFp8E4M3MaxVal / row_amax;
    if (tid == 0) {
        row_scale_out[row] = (row_amax / kFp8E4M3MaxVal) * kFp8RowScaleInvAlpha;
    }

    for (int c = tid; c < cols_div8; c += blockDim.x) {
        const uint4 raw = srow[c];
        __nv_bfloat16 vals[8];
        *reinterpret_cast<uint4*>(vals) = raw;
        uint8_t qbytes[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = fminf(fmaxf(__bfloat162float(vals[k]) * inv_s, -kFp8E4M3MaxVal), kFp8E4M3MaxVal);
            const __nv_fp8_e4m3 q(v);
            qbytes[k] = *reinterpret_cast<const uint8_t*>(&q);
        }
        drow[c] = *reinterpret_cast<const uint2*>(qbytes);
    }
}

void launch_q21_quant_rowwise_bf16_to_fp8(
    const __nv_bfloat16* d_src,
    __nv_fp8_e4m3* d_dst,
    float* d_row_scale,
    int rows,
    int cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    q21_quant_rowwise_bf16_to_fp8_kernel<<<rows, 256, 0, stream>>>(
        d_src, d_dst, d_row_scale, cols >> 3);
}

// Fast vectorized in-place per-token AND per-output-channel scale epilogue for FP8 W8A8 GEMM:
//   y[m, n] *= row_scale[m] * rel_scale[n]
// Requires cols % 8 == 0.
__global__ void q21_mul_row_col_scale_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ row_scale,
    const float* __restrict__ rel_scale,
    int rows,
    int cols_div8) {
    const size_t total_vec = static_cast<size_t>(rows) * static_cast<size_t>(cols_div8);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(cols_div8));
    const int col_v = static_cast<int>(idx - static_cast<size_t>(row) * static_cast<size_t>(cols_div8));
    const int col_base = col_v << 3;
    const float rs = row_scale[row];
    const uint4 raw = reinterpret_cast<const uint4*>(y)[idx];
    __nv_bfloat16 vals[8];
    *reinterpret_cast<uint4*>(vals) = raw;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        vals[k] = __float2bfloat16(__bfloat162float(vals[k]) * rs * rel_scale[col_base + k]);
    }
    reinterpret_cast<uint4*>(y)[idx] = *reinterpret_cast<const uint4*>(vals);
}

void launch_q21_mul_row_col_scale_bf16(
    __nv_bfloat16* d_y,
    const float* d_row_scale,
    const float* d_rel_scale,
    int rows,
    int cols,
    cudaStream_t stream) {
    const int cols_div8 = cols >> 3;
    const size_t total_vec = static_cast<size_t>(rows) * static_cast<size_t>(cols_div8);
    if (total_vec == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total_vec + threads - 1) / threads);
    q21_mul_row_col_scale_bf16_kernel<<<grid, threads, 0, stream>>>(
        d_y, d_row_scale, d_rel_scale, rows, cols_div8);
}

} // namespace

QwenImage21DitEngine::~QwenImage21DitEngine() {
    unload();
}

void QwenImage21DitEngine::destroy_decode_graph() noexcept {
    if (decode_graph_exec_) {
        cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    decode_graph_w_ = 0;
    decode_graph_h_ = 0;
    decode_graph_prefix_ = -1;
}

void QwenImage21DitEngine::unload() noexcept {
    destroy_decode_graph();
    host_ring_.destroy();
    gpu_streamer_.destroy();
    for (auto& blk_lora : block_loras_) {
        auto free_vec = [](std::vector<Q21LoraBranch>& v) {
            for (auto& b : v) {
                if (b.d_a) { cudaFree(b.d_a); b.d_a = nullptr; }
                if (b.d_b) { cudaFree(b.d_b); b.d_b = nullptr; }
            }
            v.clear();
        };
        free_vec(blk_lora.to_q);
        free_vec(blk_lora.to_k);
        free_vec(blk_lora.to_v);
        free_vec(blk_lora.to_out);
        free_vec(blk_lora.mlp_gate);
        free_vec(blk_lora.mlp_proj);
        free_vec(blk_lora.mlp_out);
    }
    block_loras_.clear();
    if (d_lora_scratch_) {
        cudaFree(d_lora_scratch_);
        d_lora_scratch_ = nullptr;
    }
    lora_scratch_elems_ = 0;
    lora_max_rank_ = 0;
    lora_matched_pairs_ = 0;
    lora_unmatched_pairs_ = 0;
    lora_merged_layers_ = 0;
    lora_side_layers_ = 0;
    lora_vram_bytes_ = 0;
    if (d_workspace_) {
        cudaFree(d_workspace_);
        d_workspace_ = nullptr;
    }
    if (d_resident_blocks_) {
        cudaFree(d_resident_blocks_);
        d_resident_blocks_ = nullptr;
    }
    if (d_fp8_x_) {
        cudaFree(d_fp8_x_);
        d_fp8_x_ = nullptr;
        fp8_x_elems_ = 0;
    }
    if (d_fp8_amax_) {
        cudaFree(d_fp8_amax_);
        d_fp8_amax_ = nullptr;
    }
    if (d_fp8_scale_x_) {
        cudaFree(d_fp8_scale_x_);
        d_fp8_scale_x_ = nullptr;
    }
    if (d_resident_misc_) {
        cudaFree(d_resident_misc_);
        d_resident_misc_ = nullptr;
    }
    if (compute_stream_) {
        cudaStreamDestroy(compute_stream_);
        compute_stream_ = nullptr;
    }
    cublas_.destroy();
    st_.close();

    num_resident_blocks_ = 0;
    resident_vram_bytes_ = 0;
    workspace_bytes_ = 0;
    ws_max_text_ = 0;
    ws_max_img_ = 0;
    loaded_ = false;
}

void QwenImage21DitEngine::pack_block_to_host(int blk_idx, uint8_t* dst) const {
    const auto& blk = model_.blocks()[static_cast<size_t>(blk_idx)];
    auto copy_t = [&](const std::string& name, size_t off) {
        const TensorInfo* ti = st_.find(name);
        const uint8_t* src = st_.data_ptr(name);
        if (ti && src) {
            std::memcpy(dst + off, src, static_cast<size_t>(ti->nbytes()));
        }
    };
    copy_t(blk.norm_q, blk_layout_.norm_q);
    copy_t(blk.norm_k, blk_layout_.norm_k);
    copy_t(blk.attn_to_q.weight_name, blk_layout_.to_q);
    copy_t(blk.attn_to_k.weight_name, blk_layout_.to_k);
    copy_t(blk.attn_to_v.weight_name, blk_layout_.to_v);
    copy_t(blk.attn_to_out.weight_name, blk_layout_.to_out);
    copy_t(blk.mlp_gate.weight_name, blk_layout_.mlp_gate);
    copy_t(blk.mlp_proj.weight_name, blk_layout_.mlp_proj);
    copy_t(blk.mlp_out.weight_name, blk_layout_.mlp_out);
    if (model_.is_fp8()) {
        auto copy_rel_scale = [&](const std::string& name, size_t off, float smax) {
            const TensorInfo* ti = st_.find(name);
            const float* src = reinterpret_cast<const float*>(st_.data_ptr(name));
            float* dst_f = reinterpret_cast<float*>(dst + off);
            if (!ti || !src) return;
            const size_t n = ti->numel();
            const float inv = (smax > 1e-12f) ? (1.0f / smax) : 0.0f;
            for (size_t i = 0; i < n; ++i) dst_f[i] = src[i] * inv;
        };
        auto max_scale = [&](const std::string& name) -> float {
            const TensorInfo* ti = st_.find(name);
            const float* src = reinterpret_cast<const float*>(st_.data_ptr(name));
            if (!ti || !src) return 1.0f;
            float m = 0.0f;
            const size_t n = ti->numel();
            for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(src[i]));
            return std::max(m, 1e-12f);
        };
        const float sq = max_scale(blk.attn_to_q.scale_name);
        const float sk = max_scale(blk.attn_to_k.scale_name);
        const float sv = max_scale(blk.attn_to_v.scale_name);
        const float sqkv = std::max({sq, sk, sv});
        const float sout = max_scale(blk.attn_to_out.scale_name);
        const float sgate = max_scale(blk.mlp_gate.scale_name);
        const float sproj = max_scale(blk.mlp_proj.scale_name);
        const float sgp = std::max(sgate, sproj);
        const float smout = max_scale(blk.mlp_out.scale_name);

        copy_rel_scale(blk.attn_to_q.scale_name, blk_layout_.scale_q, sqkv);
        copy_rel_scale(blk.attn_to_k.scale_name, blk_layout_.scale_k, sqkv);
        copy_rel_scale(blk.attn_to_v.scale_name, blk_layout_.scale_v, sqkv);
        copy_rel_scale(blk.attn_to_out.scale_name, blk_layout_.scale_out, sout);
        copy_rel_scale(blk.mlp_gate.scale_name, blk_layout_.scale_gate, sgp);
        copy_rel_scale(blk.mlp_proj.scale_name, blk_layout_.scale_proj, sgp);
        copy_rel_scale(blk.mlp_out.scale_name, blk_layout_.scale_mlpout, smout);

        auto write_f32 = [&](size_t off, float v) { std::memcpy(dst + off, &v, sizeof(float)); };
        write_f32(blk_layout_.smax_qkv, sqkv);
        write_f32(blk_layout_.smax_out, sout);
        write_f32(blk_layout_.smax_gp, sgp);
        write_f32(blk_layout_.smax_mlpout, smout);
        write_f32(blk_layout_.smax_q, sqkv);
        write_f32(blk_layout_.smax_k, sqkv);
        write_f32(blk_layout_.smax_v, sqkv);
        write_f32(blk_layout_.smax_gate, sgp);
        write_f32(blk_layout_.smax_proj, sgp);
    }
}

bool QwenImage21DitEngine::ensure_workspace(int text_len, int h_lat, int w_lat, std::string* err_out) {
    const int img_len = h_lat * w_lat;
    if (d_workspace_ && text_len <= ws_max_text_ && img_len <= ws_max_img_) {
        return true;
    }
    if (d_workspace_) {
        destroy_decode_graph();
        cudaFree(d_workspace_);
        d_workspace_ = nullptr;
        workspace_bytes_ = 0;
    }

    const int max_txt = std::max(text_len, 64);
    const int max_img = std::max(img_len, 256);
    const size_t L_tot = static_cast<size_t>(max_txt) + static_cast<size_t>(max_img);
    const auto& cfg = model_.config();
    const size_t D = static_cast<size_t>(cfg.hidden_size);
    const size_t F = static_cast<size_t>(cfg.ffn_hidden_size());
    constexpr size_t kAlign = 256;

    const size_t sz_h          = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_xmod       = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_q          = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_k          = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_v          = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_attn_out   = align_up(L_tot * D * 2ULL, kAlign);
    const size_t sz_mlp_gate   = align_up(L_tot * F * 2ULL, kAlign);
    const size_t sz_mlp_up     = align_up(L_tot * F * 2ULL, kAlign);
    const size_t sz_kv_cache   = align_up(static_cast<size_t>(cfg.num_layers) * static_cast<size_t>(max_txt) * D * 2ULL, kAlign);
    const size_t sz_txt_proj   = align_up(static_cast<size_t>(max_txt) * D * 2ULL, kAlign);
    const size_t sz_lat_bf16   = align_up(static_cast<size_t>(max_img) * cfg.in_channels * 2ULL, kAlign);
    const size_t sz_vpred_bf16 = align_up(static_cast<size_t>(max_img) * cfg.out_channels * 2ULL, kAlign);
    const size_t sz_lat_f32    = align_up(static_cast<size_t>(max_img) * cfg.in_channels * 4ULL, kAlign);
    const size_t sz_t_sin      = align_up(2ULL * cfg.time_freq_dim * 2ULL, kAlign);
    const size_t sz_temb       = align_up(2ULL * D * 2ULL, kAlign);
    const size_t sz_temb_silu  = align_up(2ULL * D * 2ULL, kAlign);
    const size_t sz_mod        = align_up(2ULL * cfg.mod_chunks * D * 2ULL, kAlign);
    const size_t sz_scale_out  = align_up(D * 2ULL, kAlign);
    const size_t sz_rope       = align_up(L_tot * 64ULL * 4ULL, kAlign);

    const size_t total = sz_h + sz_xmod + sz_q + sz_k + sz_v + sz_attn_out +
                         sz_mlp_gate + sz_mlp_up + sz_kv_cache * 2ULL + sz_txt_proj +
                         sz_lat_bf16 + sz_vpred_bf16 + sz_lat_f32 + sz_t_sin +
                         sz_temb + sz_temb_silu + sz_mod + sz_scale_out + sz_rope * 2ULL;

    if (!check_cuda(cudaMalloc(&d_workspace_, total), "QwenImage21DitEngine::ensure_workspace cudaMalloc", err_out)) {
        return false;
    }

    size_t off = 0;
    auto take = [&](size_t sz) -> uint8_t* {
        uint8_t* p = d_workspace_ + off;
        off += sz;
        return p;
    };

    d_h_          = reinterpret_cast<__nv_bfloat16*>(take(sz_h));
    d_xmod_       = reinterpret_cast<__nv_bfloat16*>(take(sz_xmod));
    d_q_          = reinterpret_cast<__nv_bfloat16*>(take(sz_q));
    d_k_          = reinterpret_cast<__nv_bfloat16*>(take(sz_k));
    d_v_          = reinterpret_cast<__nv_bfloat16*>(take(sz_v));
    d_attn_out_   = reinterpret_cast<__nv_bfloat16*>(take(sz_attn_out));
    d_mlp_gate_   = reinterpret_cast<__nv_bfloat16*>(take(sz_mlp_gate));
    d_mlp_up_     = reinterpret_cast<__nv_bfloat16*>(take(sz_mlp_up));
    d_kv_cache_k_ = reinterpret_cast<__nv_bfloat16*>(take(sz_kv_cache));
    d_kv_cache_v_ = reinterpret_cast<__nv_bfloat16*>(take(sz_kv_cache));
    d_txt_proj_   = reinterpret_cast<__nv_bfloat16*>(take(sz_txt_proj));
    d_lat_bf16_   = reinterpret_cast<__nv_bfloat16*>(take(sz_lat_bf16));
    d_vpred_bf16_ = reinterpret_cast<__nv_bfloat16*>(take(sz_vpred_bf16));
    d_lat_f32_    = reinterpret_cast<float*>(take(sz_lat_f32));
    d_t_sin_      = reinterpret_cast<__nv_bfloat16*>(take(sz_t_sin));
    d_temb_       = reinterpret_cast<__nv_bfloat16*>(take(sz_temb));
    d_temb_silu_  = reinterpret_cast<__nv_bfloat16*>(take(sz_temb_silu));
    d_mod_        = reinterpret_cast<__nv_bfloat16*>(take(sz_mod));
    d_scale_out_  = reinterpret_cast<__nv_bfloat16*>(take(sz_scale_out));
    d_rope_cos_   = reinterpret_cast<float*>(take(sz_rope));
    d_rope_sin_   = reinterpret_cast<float*>(take(sz_rope));

    workspace_bytes_ = total;
    ws_max_text_ = max_txt;
    ws_max_img_ = max_img;
    return true;
}

bool QwenImage21DitEngine::ensure_lora_scratch(int seq_m, std::string* err_out) {
    if (lora_max_rank_ <= 0) return true;
    const size_t need = static_cast<size_t>(seq_m) * static_cast<size_t>(lora_max_rank_);
    if (d_lora_scratch_ && need <= lora_scratch_elems_) return true;
    if (d_lora_scratch_) {
        cudaFree(d_lora_scratch_);
        d_lora_scratch_ = nullptr;
        lora_scratch_elems_ = 0;
    }
    if (!check_cuda(cudaMalloc(&d_lora_scratch_, need * sizeof(__nv_bfloat16)),
                    "QwenImage21DitEngine malloc lora_scratch", err_out)) {
        return false;
    }
    lora_scratch_elems_ = need;
    return true;
}

bool QwenImage21DitEngine::merge_lora_to_bf16_weight(
    const std::string& canonical_key,
    const LoraBundle& bundle,
    __nv_bfloat16* d_w,
    int out_features,
    int in_features,
    std::string* err_out) {
    const auto* deltas = bundle.find_deltas(canonical_key);
    if (!deltas || deltas->empty()) return true;

    std::vector<__nv_bfloat16> h_b;
    std::vector<__nv_bfloat16> h_a_t;
    for (const LoraLayerDelta& d : *deltas) {
        if (d.out_features != out_features || d.in_features != in_features) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Qwen-Image-2.1 LoRA shape mismatch on '" << canonical_key
                    << "': expected [" << out_features << ", " << in_features
                    << "], got [" << d.out_features << ", " << d.in_features << "]";
                *err_out = oss.str();
            }
            return false;
        }
        if (!convert_lora_2d_to_bf16_host(*d.sf, *d.lora_b, out_features, d.rank, false, h_b, err_out) ||
            !convert_lora_2d_to_bf16_host(*d.sf, *d.lora_a, d.rank, in_features, true, h_a_t, err_out)) {
            return false;
        }

        __nv_bfloat16* d_b = nullptr;
        __nv_bfloat16* d_a_t = nullptr;
        const size_t b_bytes = h_b.size() * sizeof(__nv_bfloat16);
        const size_t a_bytes = h_a_t.size() * sizeof(__nv_bfloat16);
        if (!check_cuda(cudaMalloc(&d_b, b_bytes), "Qwen21 LoRA merge malloc B", err_out) ||
            !check_cuda(cudaMalloc(&d_a_t, a_bytes), "Qwen21 LoRA merge malloc A^T", err_out)) {
            if (d_b) cudaFree(d_b);
            if (d_a_t) cudaFree(d_a_t);
            return false;
        }
        bool ok =
            check_cuda(cudaMemcpyAsync(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice, compute_stream_),
                       "Qwen21 LoRA merge copy B", err_out) &&
            check_cuda(cudaMemcpyAsync(d_a_t, h_a_t.data(), a_bytes, cudaMemcpyHostToDevice, compute_stream_),
                       "Qwen21 LoRA merge copy A^T", err_out) &&
            cublas_.gemm_bf16(out_features, in_features, d.rank, d_b, d_a_t, d_w,
                              d.scale, 1.0f, nullptr, compute_stream_, err_out) &&
            check_cuda(cudaStreamSynchronize(compute_stream_), "Qwen21 LoRA merge sync", err_out);
        cudaFree(d_b);
        cudaFree(d_a_t);
        if (!ok) return false;
    }
    ++lora_merged_layers_;
    return true;
}

bool QwenImage21DitEngine::upload_lora_side_branches(
    const std::string& canonical_key,
    const LoraBundle& bundle,
    int out_features,
    int in_features,
    std::vector<Q21LoraBranch>& dst,
    std::string* err_out) {
    const auto* deltas = bundle.find_deltas(canonical_key);
    if (!deltas || deltas->empty()) return true;

    std::vector<__nv_bfloat16> h_a;
    std::vector<__nv_bfloat16> h_b;
    for (const LoraLayerDelta& d : *deltas) {
        if (d.out_features != out_features || d.in_features != in_features) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Qwen-Image-2.1 LoRA shape mismatch on '" << canonical_key
                    << "': expected [" << out_features << ", " << in_features
                    << "], got [" << d.out_features << ", " << d.in_features << "]";
                *err_out = oss.str();
            }
            return false;
        }
        if (!convert_lora_2d_to_bf16_host(*d.sf, *d.lora_a, d.rank, in_features, false, h_a, err_out) ||
            !convert_lora_2d_to_bf16_host(*d.sf, *d.lora_b, out_features, d.rank, false, h_b, err_out)) {
            return false;
        }
        Q21LoraBranch br{};
        br.rank = d.rank;
        br.out_features = out_features;
        br.in_features = in_features;
        br.scale = d.scale;
        const size_t a_bytes = h_a.size() * sizeof(__nv_bfloat16);
        const size_t b_bytes = h_b.size() * sizeof(__nv_bfloat16);
        if (!check_cuda(cudaMalloc(&br.d_a, a_bytes), "Qwen21 LoRA side malloc A", err_out) ||
            !check_cuda(cudaMalloc(&br.d_b, b_bytes), "Qwen21 LoRA side malloc B", err_out) ||
            !check_cuda(cudaMemcpy(br.d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice),
                        "Qwen21 LoRA side copy A", err_out) ||
            !check_cuda(cudaMemcpy(br.d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice),
                        "Qwen21 LoRA side copy B", err_out)) {
            if (br.d_a) cudaFree(br.d_a);
            if (br.d_b) cudaFree(br.d_b);
            return false;
        }
        lora_vram_bytes_ += a_bytes + b_bytes;
        lora_max_rank_ = std::max(lora_max_rank_, d.rank);
        dst.push_back(br);
    }
    ++lora_side_layers_;
    return true;
}

bool QwenImage21DitEngine::apply_lora_branches(
    const std::vector<Q21LoraBranch>& branches,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_y,
    int seq_m,
    cudaStream_t stream,
    std::string* err_out) {
    if (branches.empty()) return true;
    const float eff_mult = lora_scale_;
    if (eff_mult == 0.0f) return true;
    for (const Q21LoraBranch& br : branches) {
        if (!cublas_.gemm_bf16(seq_m, br.rank, br.in_features, d_x, br.d_a, d_lora_scratch_,
                               1.0f, 0.0f, nullptr, stream, err_out)) {
            return false;
        }
        if (!cublas_.gemm_bf16(seq_m, br.out_features, br.rank, d_lora_scratch_, br.d_b, d_y,
                               br.scale * eff_mult, 1.0f, nullptr, stream, err_out)) {
            return false;
        }
    }
    return true;
}

bool QwenImage21DitEngine::load(
    const std::string& dit_file_or_dir,
    int width,
    int height,
    int max_text_len,
    int max_resident_blocks,
    std::string* err_out,
    const std::vector<LoraSpec>& loras,
    LoraMode lora_mode) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();

    if (!st_.open(dit_file_or_dir, err_out)) return false;
    if (!model_.bind(st_, err_out)) {
        unload();
        return false;
    }

    if (!cublas_.init(CublasLtEngine::kDefaultWorkspaceBytes, err_out)) {
        unload();
        return false;
    }
    if (!check_cuda(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking),
                    "QwenImage21DitEngine cudaStreamCreate", err_out)) {
        unload();
        return false;
    }

    // Compute aligned single-block packed layout
    constexpr size_t kAlign = 256;
    const auto& blk0 = model_.blocks()[0];
    size_t off = 0;
    auto slot = [&](size_t sz) -> size_t {
        size_t o = off;
        off = align_up(off + sz, kAlign);
        return o;
    };
    blk_layout_.norm_q   = slot(static_cast<size_t>(st_.find(blk0.norm_q)->nbytes()));
    blk_layout_.norm_k   = slot(static_cast<size_t>(st_.find(blk0.norm_k)->nbytes()));
    blk_layout_.to_q     = slot(blk0.attn_to_q.weight_bytes);
    blk_layout_.to_k     = slot(blk0.attn_to_k.weight_bytes);
    blk_layout_.to_v     = slot(blk0.attn_to_v.weight_bytes);
    blk_layout_.to_out   = slot(blk0.attn_to_out.weight_bytes);
    blk_layout_.mlp_gate = slot(blk0.mlp_gate.weight_bytes);
    blk_layout_.mlp_proj = slot(blk0.mlp_proj.weight_bytes);
    blk_layout_.mlp_out  = slot(blk0.mlp_out.weight_bytes);
    if (model_.is_fp8()) {
        // Pack scales tightly without inter-matrix padding so QKV and MLP Gate+Proj stay contiguous
        blk_layout_.scale_q      = off; off += blk0.attn_to_q.scale_bytes;
        blk_layout_.scale_k      = off; off += blk0.attn_to_k.scale_bytes;
        blk_layout_.scale_v      = off; off += blk0.attn_to_v.scale_bytes;
        off = align_up(off, kAlign);
        blk_layout_.scale_out    = slot(blk0.attn_to_out.scale_bytes);
        blk_layout_.scale_gate   = off; off += blk0.mlp_gate.scale_bytes;
        blk_layout_.scale_proj   = off; off += blk0.mlp_proj.scale_bytes;
        off = align_up(off, kAlign);
        blk_layout_.scale_mlpout = slot(blk0.mlp_out.scale_bytes);
        blk_layout_.smax_qkv    = off; off += sizeof(float);
        blk_layout_.smax_out    = off; off += sizeof(float);
        blk_layout_.smax_gp     = off; off += sizeof(float);
        blk_layout_.smax_mlpout = off; off += sizeof(float);
        blk_layout_.smax_q      = off; off += sizeof(float);
        blk_layout_.smax_k      = off; off += sizeof(float);
        blk_layout_.smax_v      = off; off += sizeof(float);
        blk_layout_.smax_gate   = off; off += sizeof(float);
        blk_layout_.smax_proj   = off; off += sizeof(float);
        off = align_up(off, kAlign);
    }
    blk_layout_.total_bytes = off;

    // Upload resident misc weights (img_in, txt_in, time_embed, modulation, norm_out, proj_out)
    // Any FP8 resident misc linear is dequantized once at load time into BF16.
    const auto& rdesc = model_.resident();
    size_t roff = 0;
    auto rslot_desc = [&](const LinearWeightDesc& desc) -> size_t {
        const size_t o = roff;
        const size_t bf16_bytes = static_cast<size_t>(desc.out_features) * static_cast<size_t>(desc.in_features) * sizeof(__nv_bfloat16);
        roff = align_up(roff + bf16_bytes, kAlign);
        return o;
    };
    auto rslot_name = [&](const std::string& name) -> size_t {
        const size_t o = roff;
        roff = align_up(roff + static_cast<size_t>(st_.find(name)->nbytes()), kAlign);
        return o;
    };
    const size_t o_img_in     = rslot_desc(rdesc.img_in);
    const size_t o_txt_norm   = rslot_name(rdesc.txt_in_norm);
    const size_t o_txt_in     = rslot_desc(rdesc.txt_in_layer);
    const size_t o_txt_out    = rslot_desc(rdesc.txt_out_layer);
    const size_t o_t1         = rslot_desc(rdesc.time_linear_1);
    const size_t o_t2         = rslot_desc(rdesc.time_linear_2);
    const size_t o_mod        = rslot_desc(rdesc.modulation_1);
    const size_t o_norm_out   = rslot_desc(rdesc.norm_out_linear);
    const size_t o_proj_out   = rslot_desc(rdesc.proj_out);

    if (!check_cuda(cudaMalloc(&d_resident_misc_, roff), "QwenImage21DitEngine malloc resident_misc", err_out)) {
        unload();
        return false;
    }
    auto upload_r_name = [&](const std::string& name, size_t dst_off) -> __nv_bfloat16* {
        const TensorInfo* ti = st_.find(name);
        cudaMemcpy(d_resident_misc_ + dst_off, st_.data_ptr(name), static_cast<size_t>(ti->nbytes()), cudaMemcpyHostToDevice);
        return reinterpret_cast<__nv_bfloat16*>(d_resident_misc_ + dst_off);
    };
    auto upload_r_desc = [&](const LinearWeightDesc& desc, size_t dst_off) -> __nv_bfloat16* {
        auto* dst = reinterpret_cast<__nv_bfloat16*>(d_resident_misc_ + dst_off);
        if (desc.format == QuantFormat::BF16) {
            const TensorInfo* ti = st_.find(desc.weight_name);
            cudaMemcpy(dst, st_.data_ptr(desc.weight_name), static_cast<size_t>(ti->nbytes()), cudaMemcpyHostToDevice);
        } else {
            uint8_t* d_q = nullptr;
            float* d_s = nullptr;
            cudaMalloc(&d_q, desc.weight_bytes);
            cudaMalloc(&d_s, desc.scale_bytes);
            cudaMemcpy(d_q, st_.data_ptr(desc.weight_name), desc.weight_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_s, st_.data_ptr(desc.scale_name), desc.scale_bytes, cudaMemcpyHostToDevice);
            launch_q21_dequant_fp8_rowwise_bf16(d_q, d_s, dst, desc.out_features, desc.in_features, compute_stream_);
            cudaStreamSynchronize(compute_stream_);
            cudaFree(d_q);
            cudaFree(d_s);
        }
        return dst;
    };
    res_.img_in          = upload_r_desc(rdesc.img_in, o_img_in);
    res_.txt_in_norm     = upload_r_name(rdesc.txt_in_norm, o_txt_norm);
    res_.txt_in_layer    = upload_r_desc(rdesc.txt_in_layer, o_txt_in);
    res_.txt_out_layer   = upload_r_desc(rdesc.txt_out_layer, o_txt_out);
    res_.time_linear_1   = upload_r_desc(rdesc.time_linear_1, o_t1);
    res_.time_linear_2   = upload_r_desc(rdesc.time_linear_2, o_t2);
    res_.modulation_1    = upload_r_desc(rdesc.modulation_1, o_mod);
    res_.norm_out_linear = upload_r_desc(rdesc.norm_out_linear, o_norm_out);
    res_.proj_out        = upload_r_desc(rdesc.proj_out, o_proj_out);

    if (model_.is_fp8()) {
        const auto& cfg = model_.config();
        const int h_lat = height / cfg.vae_spatial_scale;
        const int w_lat = width / cfg.vae_spatial_scale;
        const size_t max_seq = static_cast<size_t>(std::max(1, max_text_len) + h_lat * w_lat);
        const size_t max_k = static_cast<size_t>(std::max(cfg.hidden_size, cfg.ffn_hidden_size()));
        fp8_x_elems_ = max_seq * max_k;
        if (!check_cuda(cudaMalloc(&d_fp8_x_, fp8_x_elems_ * sizeof(__nv_fp8_e4m3)),
                        "QwenImage21DitEngine malloc fp8_x", err_out) ||
            !check_cuda(cudaMalloc(&d_fp8_amax_, sizeof(float)),
                        "QwenImage21DitEngine malloc fp8_amax", err_out) ||
            !check_cuda(cudaMalloc(&d_fp8_scale_x_, max_seq * sizeof(float)),
                        "QwenImage21DitEngine malloc fp8_scale_x", err_out)) {
            unload();
            return false;
        }
    }

    // Preallocate activation workspace for target resolution
    const int h_lat = height / model_.config().vae_spatial_scale;
    const int w_lat = width / model_.config().vae_spatial_scale;
    if (!ensure_workspace(max_text_len, h_lat, w_lat, err_out)) {
        unload();
        return false;
    }

    // Plan WDDM-safe resident block count (account for already-allocated workspace & resident misc)
    budget_.refresh(nullptr);
    const size_t overhead_bytes = 384ULL * 1024ULL * 1024ULL;
    const size_t avail_for_blocks = (budget_.usable_bytes() > overhead_bytes)
                                        ? (budget_.usable_bytes() - overhead_bytes)
                                        : 0ULL;
    const int total_layers = model_.config().num_layers;
    int res_blocks = 0;
    if (static_cast<size_t>(total_layers) * blk_layout_.total_bytes <= avail_for_blocks) {
        res_blocks = total_layers;
    } else {
        // Reserve 2 streaming slots in VRAM
        const size_t two_slots = 2ULL * blk_layout_.total_bytes;
        if (avail_for_blocks > two_slots) {
            res_blocks = static_cast<int>((avail_for_blocks - two_slots) / blk_layout_.total_bytes);
        }
        res_blocks = std::clamp(res_blocks, 0, total_layers - 1);
    }
    if (max_resident_blocks >= 0) {
        res_blocks = std::min(res_blocks, std::min(max_resident_blocks, total_layers));
    }
    num_resident_blocks_ = res_blocks;

    if (num_resident_blocks_ > 0) {
        const size_t res_blk_bytes = static_cast<size_t>(num_resident_blocks_) * blk_layout_.total_bytes;
        if (!check_cuda(cudaMalloc(&d_resident_blocks_, res_blk_bytes),
                        "QwenImage21DitEngine malloc resident_blocks", err_out)) {
            unload();
            return false;
        }
        std::vector<uint8_t> stage(blk_layout_.total_bytes);
        for (int i = 0; i < num_resident_blocks_; ++i) {
            pack_block_to_host(i, stage.data());
            if (!check_cuda(cudaMemcpy(d_resident_blocks_ + static_cast<size_t>(i) * blk_layout_.total_bytes,
                                       stage.data(), blk_layout_.total_bytes, cudaMemcpyHostToDevice),
                            "QwenImage21DitEngine upload resident block", err_out)) {
                unload();
                return false;
            }
        }
        resident_vram_bytes_ = roff + res_blk_bytes;
    } else {
        resident_vram_bytes_ = roff;
    }

    // Apply LoRA adapters (if provided):
    //   - Resident misc linears: lossless BF16 weight-space merge on GPU
    //   - Resident blocks (0..R-1): BF16 weight-space merge in Merge mode, or side-branch in Side mode
    //   - Streamed blocks (R..31): BF16 GPU side-branch (0 extra host RAM, mmap stays read-only)
    if (!loras.empty()) {
        LoraBundle bundle;
        if (!bundle.load(loras, err_out, LoraArch::Qwen21)) {
            unload();
            return false;
        }
        lora_matched_pairs_ = bundle.total_pairs_matched();
        lora_unmatched_pairs_ = bundle.total_pairs_unmatched();
        if (lora_matched_pairs_ == 0) {
            if (err_out) {
                *err_out = "LoRA matched 0 Qwen-Image-2.1 layers (unmatched=" +
                           std::to_string(lora_unmatched_pairs_) +
                           "); verify this LoRA was trained for Qwen-Image-2.1";
            }
            unload();
            return false;
        }

        const auto& cfg = model_.config();
        const int D = cfg.hidden_size;
        const int F = cfg.ffn_hidden_size();

        // 1. Merge into resident misc linears
        if (!merge_lora_to_bf16_weight("img_in", bundle, res_.img_in, D, cfg.in_channels, err_out) ||
            !merge_lora_to_bf16_weight("txt_in.in_layer", bundle, res_.txt_in_layer, D, cfg.context_in_dim, err_out) ||
            !merge_lora_to_bf16_weight("txt_in.out_layer", bundle, res_.txt_out_layer, D, D, err_out) ||
            !merge_lora_to_bf16_weight("time_text_embed.timestep_embedder.linear_1", bundle, res_.time_linear_1, D, cfg.time_freq_dim, err_out) ||
            !merge_lora_to_bf16_weight("time_text_embed.timestep_embedder.linear_2", bundle, res_.time_linear_2, D, D, err_out) ||
            !merge_lora_to_bf16_weight("modulation.1", bundle, res_.modulation_1, cfg.mod_chunks * D, D, err_out) ||
            !merge_lora_to_bf16_weight("norm_out.linear", bundle, res_.norm_out_linear, D, D, err_out) ||
            !merge_lora_to_bf16_weight("proj_out", bundle, res_.proj_out, cfg.out_channels, D, err_out)) {
            unload();
            return false;
        }

        // 2. Transformer blocks: merge resident (Merge mode) and/or attach side-branch
        block_loras_.resize(static_cast<size_t>(total_layers));
        for (int i = 0; i < total_layers; ++i) {
            const std::string pfx = "transformer_blocks." + std::to_string(i);
            const bool is_resident = (i < num_resident_blocks_);
            if (!model_.is_fp8() && is_resident && lora_mode == LoraMode::Merge) {
                uint8_t* blk_base = d_resident_blocks_ + static_cast<size_t>(i) * blk_layout_.total_bytes;
                if (!merge_lora_to_bf16_weight(pfx + ".attn.to_q", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.to_q), D, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".attn.to_k", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.to_k), D, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".attn.to_v", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.to_v), D, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".attn.to_out.0", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.to_out), D, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".img_mlp.gate_layer", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.mlp_gate), F, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".img_mlp.proj", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.mlp_proj), F, D, err_out) ||
                    !merge_lora_to_bf16_weight(pfx + ".img_mlp.out", bundle, reinterpret_cast<__nv_bfloat16*>(blk_base + blk_layout_.mlp_out), D, F, err_out)) {
                    unload();
                    return false;
                }
            } else {
                auto& bl = block_loras_[static_cast<size_t>(i)];
                if (!upload_lora_side_branches(pfx + ".attn.to_q", bundle, D, D, bl.to_q, err_out) ||
                    !upload_lora_side_branches(pfx + ".attn.to_k", bundle, D, D, bl.to_k, err_out) ||
                    !upload_lora_side_branches(pfx + ".attn.to_v", bundle, D, D, bl.to_v, err_out) ||
                    !upload_lora_side_branches(pfx + ".attn.to_out.0", bundle, D, D, bl.to_out, err_out) ||
                    !upload_lora_side_branches(pfx + ".img_mlp.gate_layer", bundle, F, D, bl.mlp_gate, err_out) ||
                    !upload_lora_side_branches(pfx + ".img_mlp.proj", bundle, F, D, bl.mlp_proj, err_out) ||
                    !upload_lora_side_branches(pfx + ".img_mlp.out", bundle, D, F, bl.mlp_out, err_out)) {
                    unload();
                    return false;
                }
            }
        }
    }

    // Initialize double-buffered streamer + pinned ring if any blocks are streamed
    if (num_resident_blocks_ < total_layers) {
        if (!gpu_streamer_.init(blk_layout_.total_bytes, nullptr, err_out)) {
            unload();
            return false;
        }
        if (!host_ring_.init(blk_layout_.total_bytes,
                             [this](int blk_idx, uint8_t* dst) { pack_block_to_host(blk_idx, dst); },
                             err_out)) {
            unload();
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    loaded_ = true;
    return true;
}

bool QwenImage21DitEngine::run_block(
    const uint8_t* d_blk_base,
    int layer_idx,
    __nv_bfloat16* d_h,
    int seq_m,
    int prefix_len,
    bool is_prefill,
    const std::vector<QwenImage21PrefixSegment>& prefix_segments,
    const __nv_bfloat16* d_mod_real,
    const __nv_bfloat16* d_mod_zero,
    const float* d_rope_cos,
    const float* d_rope_sin,
    cudaStream_t stream,
    std::string* err_out) {
    const auto& cfg = model_.config();
    const int D = cfg.hidden_size;      // 4096
    const int F = cfg.ffn_hidden_size(); // 12288
    const int H = cfg.num_attention_heads; // 32

    const auto* w_norm_q = reinterpret_cast<const __nv_bfloat16*>(d_blk_base + blk_layout_.norm_q);
    const auto* w_norm_k = reinterpret_cast<const __nv_bfloat16*>(d_blk_base + blk_layout_.norm_k);
    const bool fp8 = model_.is_fp8();
    const size_t elem_bytes = fp8 ? 1ULL : 2ULL;

    auto quant_act = [&](const __nv_bfloat16* d_x, int M, int K) {
        launch_q21_quant_rowwise_bf16_to_fp8(d_x, d_fp8_x_, d_fp8_scale_x_, M, K, stream);
    };
    auto linear_op = [&](const __nv_bfloat16* d_x, bool reuse_q_act, size_t w_off, size_t s_off, size_t smax_off,
                         __nv_bfloat16* d_y, int M, int N, int K, bool apply_scale = true) -> bool {
        if (!fp8) {
            return cublas_.gemm_bf16(M, N, K, d_x,
                                     reinterpret_cast<const __nv_bfloat16*>(d_blk_base + w_off),
                                     d_y, 1.0f, 0.0f, nullptr, stream, err_out);
        }
        if (!reuse_q_act) quant_act(d_x, M, K);
        if (!cublas_.gemm_fp8_e4m3(M, N, K, d_fp8_x_,
                                    reinterpret_cast<const __nv_fp8_e4m3*>(d_blk_base + w_off),
                                    nullptr,
                                    reinterpret_cast<const float*>(d_blk_base + smax_off),
                                    d_y, kFp8RowScaleAlpha, stream, err_out)) {
            return false;
        }
        if (apply_scale) {
            launch_q21_mul_row_col_scale_bf16(
                d_y, d_fp8_scale_x_, reinterpret_cast<const float*>(d_blk_base + s_off), M, N, stream);
        }
        return true;
    };

    const __nv_bfloat16* scale1_real = d_mod_real + 0 * D;
    const __nv_bfloat16* gate1_real  = d_mod_real + 1 * D;
    const __nv_bfloat16* scale2_real = d_mod_real + 2 * D;
    const __nv_bfloat16* gate2_real  = d_mod_real + 3 * D;

    const __nv_bfloat16* scale1_zero = d_mod_zero ? (d_mod_zero + 0 * D) : nullptr;
    const __nv_bfloat16* gate1_zero  = d_mod_zero ? (d_mod_zero + 1 * D) : nullptr;
    const __nv_bfloat16* scale2_zero = d_mod_zero ? (d_mod_zero + 2 * D) : nullptr;
    const __nv_bfloat16* gate2_zero  = d_mod_zero ? (d_mod_zero + 3 * D) : nullptr;

    // 1. Pre-attn non-affine LayerNorm + scale1 modulation
    q21_layernorm_modulate_bf16_kernel<<<seq_m, 256, 0, stream>>>(
        d_h, scale1_real, scale1_zero, d_xmod_, D, is_prefill ? prefix_len : 0, cfg.eps);

    // 2. Q, K, V projections (fused 3-in-1 QKV GEMM using dead d_mlp_gate_ [L_tot, 3*D] buffer, 0 extra VRAM)
    // In cached decode mode, write K and V directly at offset `prefix_len * D` so [cached_prefix, target] is contiguous!
    __nv_bfloat16* k_dst = is_prefill ? d_k_ : (d_k_ + static_cast<size_t>(prefix_len) * D);
    __nv_bfloat16* v_dst = is_prefill ? d_v_ : (d_v_ + static_cast<size_t>(prefix_len) * D);

    const bool qkv_contiguous = (blk_layout_.to_k == blk_layout_.to_q + static_cast<size_t>(D) * D * elem_bytes) &&
                                (blk_layout_.to_v == blk_layout_.to_k + static_cast<size_t>(D) * D * elem_bytes) &&
                                (!fp8 || (blk_layout_.scale_k == blk_layout_.scale_q + static_cast<size_t>(D) * 4ULL &&
                                          blk_layout_.scale_v == blk_layout_.scale_k + static_cast<size_t>(D) * 4ULL)) &&
                                ((D % 8) == 0);
    if (qkv_contiguous) {
        if (!linear_op(d_xmod_, false, blk_layout_.to_q, blk_layout_.scale_q, blk_layout_.smax_qkv,
                       d_mlp_gate_, seq_m, 3 * D, D, /*apply_scale=*/false)) {
            return false;
        }
        const int d_vec = D / 8;
        const size_t qkv_vec_n = static_cast<size_t>(seq_m) * static_cast<size_t>(d_vec);
        q21_split_qkv_bf16_kernel<<<static_cast<int>((qkv_vec_n + 255ULL) / 256ULL), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_mlp_gate_),
            reinterpret_cast<uint4*>(d_q_),
            reinterpret_cast<uint4*>(k_dst),
            reinterpret_cast<uint4*>(v_dst),
            seq_m, d_vec,
            fp8 ? d_fp8_scale_x_ : nullptr,
            fp8 ? reinterpret_cast<const float*>(d_blk_base + blk_layout_.scale_q) : nullptr);
    } else {
        if (!linear_op(d_xmod_, false, blk_layout_.to_q, blk_layout_.scale_q, blk_layout_.smax_q, d_q_, seq_m, D, D) ||
            !linear_op(d_xmod_, true,  blk_layout_.to_k, blk_layout_.scale_k, blk_layout_.smax_k, k_dst, seq_m, D, D) ||
            !linear_op(d_xmod_, true,  blk_layout_.to_v, blk_layout_.scale_v, blk_layout_.smax_v, v_dst, seq_m, D, D)) {
            return false;
        }
    }
    const Q21BlockLora* blk_lora =
        (!block_loras_.empty() && layer_idx < static_cast<int>(block_loras_.size()))
            ? &block_loras_[static_cast<size_t>(layer_idx)]
            : nullptr;
    if (blk_lora) {
        if (!apply_lora_branches(blk_lora->to_q, d_xmod_, d_q_, seq_m, stream, err_out) ||
            !apply_lora_branches(blk_lora->to_k, d_xmod_, k_dst, seq_m, stream, err_out) ||
            !apply_lora_branches(blk_lora->to_v, d_xmod_, v_dst, seq_m, stream, err_out)) {
            return false;
        }
    }

    // 3. Fused QK-RMSNorm + Interleaved 3-axis RoPE
    q21_qk_norm_rope_interleaved_128_kernel<<<dim3(seq_m, H), 64, 0, stream>>>(
        d_q_, w_norm_q, d_rope_cos, d_rope_sin, H, cfg.eps);
    q21_qk_norm_rope_interleaved_128_kernel<<<dim3(seq_m, H), 64, 0, stream>>>(
        k_dst, w_norm_k, d_rope_cos, d_rope_sin, H, cfg.eps);

    // 4. Block-Causal Attention + Prefix KV Cache
    const size_t kv_prefix_bytes = static_cast<size_t>(prefix_len) * D * sizeof(__nv_bfloat16);
    __nv_bfloat16* layer_cache_k = d_kv_cache_k_ + static_cast<size_t>(layer_idx) * static_cast<size_t>(ws_max_text_) * D;
    __nv_bfloat16* layer_cache_v = d_kv_cache_v_ + static_cast<size_t>(layer_idx) * static_cast<size_t>(ws_max_text_) * D;

    if (is_prefill) {
        // Store prefix K/V for Steps 1..7
        if (prefix_len > 0) {
            cudaMemcpyAsync(layer_cache_k, d_k_, kv_prefix_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(layer_cache_v, d_v_, kv_prefix_bytes, cudaMemcpyDeviceToDevice, stream);

            // Multi-segment Block-Causal attention:
            //   - Text segments: causal over [0, end) with causal_q_offset = start
            //   - Condition image segments: bidirectional over [0, end)
            for (const auto& seg : prefix_segments) {
                const int seg_len = seg.end - seg.start;
                if (seg_len <= 0) continue;
                flash_attn_rect_bf16(
                    d_q_ + static_cast<size_t>(seg.start) * D,
                    d_k_, d_v_,
                    d_attn_out_ + static_cast<size_t>(seg.start) * D,
                    1, seg_len, seg.end, H, H, 128,
                    seg.is_text, 0.0f, stream, seg.is_text ? seg.start : 0);
            }
        }
        // Target image: bidirectional over image + attends to all prefix tokens (SM120 FP8 FlashAttention)
        const int img_len = seq_m - prefix_len;
        flash_attn_rect_fp8_bf16(
            d_q_ + static_cast<size_t>(prefix_len) * D,
            d_k_, d_v_,
            d_attn_out_ + static_cast<size_t>(prefix_len) * D,
            1, img_len, seq_m, H, H, 128, false, 0.0f, stream, 0);
    } else {
        // Prepend cached prefix K/V into d_k_[0..prefix_len) and d_v_[0..prefix_len)
        if (prefix_len > 0) {
            cudaMemcpyAsync(d_k_, layer_cache_k, kv_prefix_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_v_, layer_cache_v, kv_prefix_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        // Target image attends to full [cached_prefix, target] (SM120 FP8 FlashAttention)
        flash_attn_rect_fp8_bf16(d_q_, d_k_, d_v_, d_attn_out_, 1, seq_m, prefix_len + seq_m, H, H, 128, false, 0.0f, stream, 0);
    }

    // 5. Attention output projection + tanh-gated residual
    if (!linear_op(d_attn_out_, false, blk_layout_.to_out, blk_layout_.scale_out, blk_layout_.smax_out,
                   d_xmod_, seq_m, D, D)) {
        return false;
    }
    if (blk_lora && !apply_lora_branches(blk_lora->to_out, d_attn_out_, d_xmod_, seq_m, stream, err_out)) {
        return false;
    }
    const int res_blocks_grid = static_cast<int>((static_cast<size_t>(seq_m) * D + 255ULL) / 256ULL);
    q21_residual_tanh_gate_bf16_kernel<<<res_blocks_grid, 256, 0, stream>>>(
        d_h, d_xmod_, gate1_real, gate1_zero, seq_m, D, is_prefill ? prefix_len : 0);

    // 6. Pre-MLP non-affine LayerNorm + scale2 modulation
    q21_layernorm_modulate_bf16_kernel<<<seq_m, 256, 0, stream>>>(
        d_h, scale2_real, scale2_zero, d_xmod_, D, is_prefill ? prefix_len : 0, cfg.eps);

    // 7. SwiGLU MLP: out(silu(gate_layer(x)) * proj(x)) + tanh-gated residual
    // Fused 2-in-1 Gate+Proj GEMM into contiguous [d_mlp_gate_, d_mlp_up_] -> packed SwiGLU into dead [d_q_, d_k_, d_v_] (0 extra VRAM)
    const bool mlp_has_side = blk_lora && (!blk_lora->mlp_gate.empty() || !blk_lora->mlp_proj.empty());
    const bool mlp_contiguous = !mlp_has_side &&
                                (blk_layout_.mlp_proj == blk_layout_.mlp_gate + static_cast<size_t>(F) * D * elem_bytes) &&
                                (!fp8 || (blk_layout_.scale_proj == blk_layout_.scale_gate + static_cast<size_t>(F) * 4ULL)) &&
                                ((F % 8) == 0) &&
                                (F == 3 * D);
    __nv_bfloat16* mlp_act = d_mlp_gate_;
    if (mlp_contiguous) {
        if (!linear_op(d_xmod_, false, blk_layout_.mlp_gate, blk_layout_.scale_gate, blk_layout_.smax_gp,
                       d_mlp_gate_, seq_m, 2 * F, D, /*apply_scale=*/false)) {
            return false;
        }
        const int f_vec = F / 8;
        const size_t mlp_vec_n = static_cast<size_t>(seq_m) * static_cast<size_t>(f_vec);
        q21_swiglu_packed_bf16_kernel<<<static_cast<int>((mlp_vec_n + 255ULL) / 256ULL), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_mlp_gate_),
            reinterpret_cast<uint4*>(d_q_),
            seq_m, f_vec,
            fp8 ? d_fp8_scale_x_ : nullptr,
            fp8 ? reinterpret_cast<const float*>(d_blk_base + blk_layout_.scale_gate) : nullptr);
        mlp_act = d_q_;
    } else {
        if (!linear_op(d_xmod_, false, blk_layout_.mlp_gate, blk_layout_.scale_gate, blk_layout_.smax_gate, d_mlp_gate_, seq_m, F, D) ||
            !linear_op(d_xmod_, true,  blk_layout_.mlp_proj, blk_layout_.scale_proj, blk_layout_.smax_proj, d_mlp_up_, seq_m, F, D)) {
            return false;
        }
        if (blk_lora) {
            if (!apply_lora_branches(blk_lora->mlp_gate, d_xmod_, d_mlp_gate_, seq_m, stream, err_out) ||
                !apply_lora_branches(blk_lora->mlp_proj, d_xmod_, d_mlp_up_, seq_m, stream, err_out)) {
                return false;
            }
        }
        const size_t mlp_n = static_cast<size_t>(seq_m) * F;
        q21_swiglu_inplace_bf16_kernel<<<static_cast<int>((mlp_n + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_mlp_gate_, d_mlp_up_, mlp_n);
    }

    if (!linear_op(mlp_act, false, blk_layout_.mlp_out, blk_layout_.scale_mlpout, blk_layout_.smax_mlpout,
                   d_xmod_, seq_m, D, F)) {
        return false;
    }
    if (blk_lora && !apply_lora_branches(blk_lora->mlp_out, mlp_act, d_xmod_, seq_m, stream, err_out)) {
        return false;
    }
    q21_residual_tanh_gate_bf16_kernel<<<res_blocks_grid, 256, 0, stream>>>(
        d_h, d_xmod_, gate2_real, gate2_zero, seq_m, D, is_prefill ? prefix_len : 0);

    return true;
}

bool QwenImage21DitEngine::denoise_t2i(
    const void* d_prompt_embeds_bf16,
    int text_len,
    int width,
    int height,
    float* h_latents_nchw_f32,
    const std::vector<float>& custom_sigmas,
    QwenImage21DenoiseStats* stats_out,
    std::string* err_out) {
    std::vector<uint8_t> empty_mask(static_cast<size_t>(text_len), 0);
    return denoise_i2i(d_prompt_embeds_bf16, text_len, empty_mask, {}, width, height,
                       h_latents_nchw_f32, custom_sigmas, stats_out, err_out);
}

bool QwenImage21DitEngine::denoise_i2i(
    const void* d_vlm_embeds_bf16,
    int vlm_seq_len,
    const std::vector<uint8_t>& vlm_img_mask,
    const std::vector<QwenImage21RefLatent>& ref_latents,
    int width,
    int height,
    float* h_latents_nchw_f32,
    const std::vector<float>& custom_sigmas,
    QwenImage21DenoiseStats* stats_out,
    std::string* err_out,
    const float* inpaint_init_nchw_f32,
    const float* inpaint_mask_hw_f32) {
    if (!loaded_) {
        if (err_out) *err_out = "QwenImage21DitEngine is not loaded";
        return false;
    }

    const auto& cfg = model_.config();
    const int h_lat = height / cfg.vae_spatial_scale;
    const int w_lat = width / cfg.vae_spatial_scale;
    const int L_img = h_lat * w_lat;
    const int D = cfg.hidden_size;
    const int C = cfg.in_channels;

    // 1. Parse prefix segments from vlm_img_mask + ref_latents
    //    Each contiguous run of 0s is a text segment; each ref_latents[r] consumes (h_r*w_r)/4 mask=1 slots
    //    and expands to h_r*w_r image tokens in the joint sequence.
    std::vector<QwenImage21PrefixSegment> prefix_segments;
    struct TextCopyOp { int vlm_start; int prefix_start; int len; };
    struct RefCopyOp { size_t ref_idx; int prefix_start; int len; };
    std::vector<TextCopyOp> text_ops;
    std::vector<RefCopyOp> ref_ops;

    int prefix_len = 0;
    size_t ref_cursor = 0;
    int vlm_i = 0;
    while (vlm_i < vlm_seq_len) {
        if (vlm_i < static_cast<int>(vlm_img_mask.size()) && vlm_img_mask[static_cast<size_t>(vlm_i)] != 0) {
            if (ref_cursor >= ref_latents.size()) {
                if (err_out) *err_out = "vlm_img_mask has more image slots than ref_latents";
                return false;
            }
            const auto& rl = ref_latents[ref_cursor];
            const int img_toks = rl.h_lat * rl.w_lat;
            const int expected_slots = img_toks / 4;
            for (int s = 0; s < expected_slots; ++s) {
                if (vlm_i + s >= vlm_seq_len || vlm_img_mask[static_cast<size_t>(vlm_i + s)] == 0) {
                    if (err_out) *err_out = "vlm_img_mask slot count mismatch for ref image";
                    return false;
                }
            }
            prefix_segments.push_back(QwenImage21PrefixSegment{prefix_len, prefix_len + img_toks, false, rl.h_lat, rl.w_lat});
            ref_ops.push_back(RefCopyOp{ref_cursor, prefix_len, img_toks});
            prefix_len += img_toks;
            vlm_i += expected_slots;
            ++ref_cursor;
        } else {
            const int t_start = vlm_i;
            while (vlm_i < vlm_seq_len &&
                   (vlm_i >= static_cast<int>(vlm_img_mask.size()) || vlm_img_mask[static_cast<size_t>(vlm_i)] == 0)) {
                ++vlm_i;
            }
            const int t_len = vlm_i - t_start;
            prefix_segments.push_back(QwenImage21PrefixSegment{prefix_len, prefix_len + t_len, true, 0, 0});
            text_ops.push_back(TextCopyOp{t_start, prefix_len, t_len});
            prefix_len += t_len;
        }
    }

    const int L_tot = prefix_len + L_img;
    if (!ensure_workspace(prefix_len, h_lat, w_lat, err_out)) return false;
    if (!ensure_lora_scratch(L_tot, err_out)) return false;

    const auto t_total_0 = std::chrono::steady_clock::now();

    // 2. Pack host target NCHW [64, h_lat, w_lat] -> [L_img, 64] and upload to d_lat_f32_
    std::vector<float> h_lat_packed(static_cast<size_t>(L_img) * C);
    for (int p = 0; p < L_img; ++p) {
        for (int c = 0; c < C; ++c) {
            h_lat_packed[static_cast<size_t>(p) * C + c] = h_latents_nchw_f32[static_cast<size_t>(c) * L_img + p];
        }
    }
    if (!check_cuda(cudaMemcpyAsync(d_lat_f32_, h_lat_packed.data(),
                                    h_lat_packed.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_),
                    "upload initial latents", err_out)) {
        return false;
    }

    // Optional latent inpainting buffers (z0, initial noise, [h_lat * w_lat] mask in [0, 1])
    const bool use_inpaint = (inpaint_init_nchw_f32 != nullptr && inpaint_mask_hw_f32 != nullptr);
    float* d_inpaint_z0 = nullptr;
    float* d_inpaint_noise = nullptr;
    float* d_inpaint_mask = nullptr;
    auto free_inpaint = [&]() {
        if (d_inpaint_z0) { cudaFree(d_inpaint_z0); d_inpaint_z0 = nullptr; }
        if (d_inpaint_noise) { cudaFree(d_inpaint_noise); d_inpaint_noise = nullptr; }
        if (d_inpaint_mask) { cudaFree(d_inpaint_mask); d_inpaint_mask = nullptr; }
    };
    if (use_inpaint) {
        std::vector<float> h_z0_packed(static_cast<size_t>(L_img) * C);
        for (int p = 0; p < L_img; ++p) {
            for (int c = 0; c < C; ++c) {
                h_z0_packed[static_cast<size_t>(p) * C + c] =
                    inpaint_init_nchw_f32[static_cast<size_t>(c) * L_img + p];
            }
        }
        const size_t lat_bytes = h_z0_packed.size() * sizeof(float);
        const size_t mask_bytes = static_cast<size_t>(L_img) * sizeof(float);
        if (!check_cuda(cudaMalloc(&d_inpaint_z0, lat_bytes), "inpaint malloc z0", err_out) ||
            !check_cuda(cudaMalloc(&d_inpaint_noise, lat_bytes), "inpaint malloc noise", err_out) ||
            !check_cuda(cudaMalloc(&d_inpaint_mask, mask_bytes), "inpaint malloc mask", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_inpaint_z0, h_z0_packed.data(), lat_bytes,
                                        cudaMemcpyHostToDevice, compute_stream_),
                        "inpaint upload z0", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_inpaint_noise, h_lat_packed.data(), lat_bytes,
                                        cudaMemcpyHostToDevice, compute_stream_),
                        "inpaint upload noise", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_inpaint_mask, inpaint_mask_hw_f32, mask_bytes,
                                        cudaMemcpyHostToDevice, compute_stream_),
                        "inpaint upload mask", err_out)) {
            free_inpaint();
            return false;
        }
    }

    // 3. Precompute 3-axis RoPE cos/sin [L_tot, 64] once
    const auto rope_ids = build_qwen21_i2i_rope_ids(prefix_segments, h_lat, w_lat);
    std::vector<float> h_cos, h_sin;
    build_q21_rope_tables_host(rope_ids, cfg.axes_dims_rope, cfg.rope_theta, h_cos, h_sin);
    cudaMemcpyAsync(d_rope_cos_, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, compute_stream_);
    cudaMemcpyAsync(d_rope_sin_, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, compute_stream_);

    // 4. Build projected prefix [prefix_len, 4096] in d_txt_proj_ once (for Step 0):
    //    - Text segments via txt_in
    //    - Reference image segments via img_in
    for (const auto& op : text_ops) {
        const auto* src_vlm = static_cast<const __nv_bfloat16*>(d_vlm_embeds_bf16) + static_cast<size_t>(op.vlm_start) * D;
        __nv_bfloat16* dst_pfx = d_txt_proj_ + static_cast<size_t>(op.prefix_start) * D;
        q21_zero_center_rmsnorm_bf16_kernel<<<op.len, 256, 0, compute_stream_>>>(
            src_vlm, res_.txt_in_norm, d_xmod_, D, cfg.eps);
        if (!cublas_.gemm_bf16(op.len, D, D, d_xmod_, res_.txt_in_layer, d_q_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }
        const size_t elems = static_cast<size_t>(op.len) * D;
        q21_gelu_tanh_inplace_bf16_kernel<<<static_cast<int>((elems + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
            d_q_, elems);
        if (!cublas_.gemm_bf16(op.len, D, D, d_q_, res_.txt_out_layer, dst_pfx, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }
    }
    for (const auto& op : ref_ops) {
        const auto& rl = ref_latents[op.ref_idx];
        std::vector<__nv_bfloat16> h_ref_bf16(static_cast<size_t>(op.len) * C);
        for (int p = 0; p < op.len; ++p) {
            for (int c = 0; c < C; ++c) {
                h_ref_bf16[static_cast<size_t>(p) * C + c] = __float2bfloat16(rl.nchw_f32[static_cast<size_t>(c) * op.len + p]);
            }
        }
        __nv_bfloat16* d_ref_tmp = nullptr;
        cudaMalloc(&d_ref_tmp, h_ref_bf16.size() * sizeof(__nv_bfloat16));
        cudaMemcpyAsync(d_ref_tmp, h_ref_bf16.data(), h_ref_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, compute_stream_);
        __nv_bfloat16* dst_pfx = d_txt_proj_ + static_cast<size_t>(op.prefix_start) * D;
        const bool ok = cublas_.gemm_bf16(op.len, D, C, d_ref_tmp, res_.img_in, dst_pfx, 1.0f, 0.0f, nullptr, compute_stream_, err_out);
        cudaStreamSynchronize(compute_stream_);
        cudaFree(d_ref_tmp);
        if (!ok) return false;
    }

    // 5. Build sigma schedule (8 Turbo steps + terminal 0.0)
    QwenImage21Scheduler sched;
    const auto sigmas = sched.build_sigmas(custom_sigmas);
    const int num_steps = static_cast<int>(sigmas.size()) - 1;

    double step0_ms = 0.0;
    double decode_ms_sum = 0.0;
    const int total_layers = cfg.num_layers;
    const int first_stream = num_resident_blocks_;
    const bool has_stream = (first_stream < total_layers);
    int pending_ring_slot = -1;
    int pending_ring_blk = -1;
    int cur_gpu_slot = 0;

    if (has_stream) {
        host_ring_.reset_sequence();
        // Pre-fill first streamed block immediately so it overlaps with Step 0's timestep/img_in + resident blocks.
        pending_ring_slot = host_ring_.enqueue_fill(first_stream);
        pending_ring_blk = first_stream;
    }

    for (int step = 0; step < num_steps; ++step) {
        const auto ts0 = std::chrono::steady_clock::now();
        const bool is_prefill = (step == 0);
        const float sigma_curr = sigmas[static_cast<size_t>(step)];
        const float sigma_next = sigmas[static_cast<size_t>(step + 1)];

        const int t_rows = is_prefill ? 2 : 1;
        __nv_bfloat16 h_tsin[512];
        fill_sinusoidal_timestep_bf16(sigma_curr, h_tsin);
        if (is_prefill) fill_sinusoidal_timestep_bf16(0.0f, h_tsin + 256);
        cudaMemcpyAsync(d_t_sin_, h_tsin, static_cast<size_t>(t_rows) * 256ULL * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, compute_stream_);

        if (!cublas_.gemm_bf16(t_rows, D, 256, d_t_sin_, res_.time_linear_1, d_temb_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }
        q21_silu_bf16_kernel<<<static_cast<int>((static_cast<size_t>(t_rows) * D + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
            d_temb_, d_temb_silu_, static_cast<size_t>(t_rows) * D);
        if (!cublas_.gemm_bf16(t_rows, D, D, d_temb_silu_, res_.time_linear_2, d_temb_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }
        q21_silu_bf16_kernel<<<static_cast<int>((static_cast<size_t>(t_rows) * D + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
            d_temb_, d_temb_silu_, static_cast<size_t>(t_rows) * D);
        if (!cublas_.gemm_bf16(t_rows, 4 * D, D, d_temb_silu_, res_.modulation_1, d_mod_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }

        const __nv_bfloat16* d_mod_real = d_mod_;
        const __nv_bfloat16* d_mod_zero = is_prefill ? (d_mod_ + 4 * D) : nullptr;

        const size_t lat_elems = static_cast<size_t>(L_img) * C;
        q21_f32_to_bf16_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
            d_lat_f32_, d_lat_bf16_, lat_elems);

        const int seq_m = is_prefill ? L_tot : L_img;
        __nv_bfloat16* img_h_dst = is_prefill ? (d_h_ + static_cast<size_t>(prefix_len) * D) : d_h_;
        if (is_prefill && prefix_len > 0) {
            cudaMemcpyAsync(d_h_, d_txt_proj_, static_cast<size_t>(prefix_len) * D * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, compute_stream_);
        }
        if (!cublas_.gemm_bf16(L_img, D, C, d_lat_bf16_, res_.img_in, img_h_dst, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }

        const float* step_cos = is_prefill ? d_rope_cos_ : (d_rope_cos_ + static_cast<size_t>(prefix_len) * 64ULL);
        const float* step_sin = is_prefill ? d_rope_sin_ : (d_rope_sin_ + static_cast<size_t>(prefix_len) * 64ULL);

        // Launch first streamed block H2D DMA *before* running resident blocks 0..first_stream-1
        // so the entire DMA transfer hides behind ~400 ms of resident-block compute.
        if (has_stream) {
            const uint8_t* h_ptr = host_ring_.wait_ready(pending_ring_slot, first_stream);
            if (!gpu_streamer_.prefetch_async(cur_gpu_slot, h_ptr, blk_layout_.total_bytes, err_out)) return false;
            host_ring_.mark_dma_submitted(pending_ring_slot, gpu_streamer_.copy_stream());
            if (first_stream + 1 < total_layers) {
                pending_ring_slot = host_ring_.enqueue_fill(first_stream + 1);
                pending_ring_blk = first_stream + 1;
            } else {
                pending_ring_slot = -1;
                pending_ring_blk = -1;
            }
        }

        // Resident blocks (0..first_stream-1):
        //   - Step 0 (prefill) & Step 1 (warmup) run eagerly so cuBLASLt algo cache & attn scratch are hot.
        //   - Step 2 captures all resident blocks into a single CUDA Graph (static decode shape & addresses).
        //   - Steps 2..7 (and subsequent --serve requests with matching shape) replay via cudaGraphLaunch.
        bool ran_resident = false;
        if (!is_prefill && first_stream > 0) {
            const bool graph_matches = (decode_graph_exec_ != nullptr) &&
                                       (decode_graph_w_ == width) &&
                                       (decode_graph_h_ == height) &&
                                       (decode_graph_prefix_ == prefix_len);
            if (graph_matches) {
                if (!check_cuda(cudaGraphLaunch(decode_graph_exec_, compute_stream_),
                                "QwenImage21DitEngine cudaGraphLaunch", err_out)) {
                    return false;
                }
                ran_resident = true;
            } else if (step >= 2) {
                destroy_decode_graph();
                cudaError_t cap_err = cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeRelaxed);
                if (cap_err == cudaSuccess) {
                    bool cap_ok = true;
                    for (int i = 0; i < first_stream; ++i) {
                        const uint8_t* blk_ptr = d_resident_blocks_ + static_cast<size_t>(i) * blk_layout_.total_bytes;
                        if (!run_block(blk_ptr, i, d_h_, seq_m, prefix_len, false, prefix_segments,
                                       d_mod_real, nullptr, step_cos, step_sin, compute_stream_, err_out)) {
                            cap_ok = false;
                            break;
                        }
                    }
                    cudaGraph_t graph = nullptr;
                    cudaError_t end_err = cudaStreamEndCapture(compute_stream_, &graph);
                    if (cap_ok && end_err == cudaSuccess && graph != nullptr) {
                        cudaGraphExec_t exec = nullptr;
                        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                            decode_graph_exec_ = exec;
                            decode_graph_w_ = width;
                            decode_graph_h_ = height;
                            decode_graph_prefix_ = prefix_len;
                            if (!check_cuda(cudaGraphLaunch(decode_graph_exec_, compute_stream_),
                                            "QwenImage21DitEngine cudaGraphLaunch (initial)", err_out)) {
                                cudaGraphDestroy(graph);
                                return false;
                            }
                            ran_resident = true;
                        }
                    } else {
                        cudaGetLastError();
                    }
                    if (graph) cudaGraphDestroy(graph);
                } else {
                    cudaGetLastError();
                }
            }
        }
        if (!ran_resident) {
            for (int i = 0; i < first_stream; ++i) {
                const uint8_t* blk_ptr = d_resident_blocks_ + static_cast<size_t>(i) * blk_layout_.total_bytes;
                if (!run_block(blk_ptr, i, d_h_, seq_m, prefix_len, is_prefill, prefix_segments,
                               d_mod_real, d_mod_zero, step_cos, step_sin, compute_stream_, err_out)) {
                    return false;
                }
            }
        }

        if (has_stream) {
            for (int i = first_stream; i < total_layers; ++i) {
                const int next_gpu_slot = 1 - cur_gpu_slot;
                // Wait for the already-enqueued (i + 1) CPU fill, kick its H2D DMA,
                // and immediately enqueue (i + 2) — or Cross-Step Lookahead for step+1's first_stream!
                if (i + 1 < total_layers) {
                    const uint8_t* next_h = host_ring_.wait_ready(pending_ring_slot, i + 1);
                    if (!gpu_streamer_.prefetch_async(next_gpu_slot, next_h, blk_layout_.total_bytes, err_out)) return false;
                    host_ring_.mark_dma_submitted(pending_ring_slot, gpu_streamer_.copy_stream());
                    if (i + 2 < total_layers) {
                        pending_ring_slot = host_ring_.enqueue_fill(i + 2);
                        pending_ring_blk = i + 2;
                    } else if (step + 1 < num_steps) {
                        pending_ring_slot = host_ring_.enqueue_fill(first_stream);
                        pending_ring_blk = first_stream;
                    } else {
                        pending_ring_slot = -1;
                        pending_ring_blk = -1;
                    }
                } else if (step + 1 < num_steps && pending_ring_blk != first_stream) {
                    pending_ring_slot = host_ring_.enqueue_fill(first_stream);
                    pending_ring_blk = first_stream;
                }

                const auto* d_blk = static_cast<const uint8_t*>(gpu_streamer_.acquire_for_compute(cur_gpu_slot, compute_stream_));
                if (!run_block(d_blk, i, d_h_, seq_m, prefix_len, is_prefill, prefix_segments,
                               d_mod_real, d_mod_zero, step_cos, step_sin, compute_stream_, err_out)) {
                    return false;
                }
                gpu_streamer_.release_after_compute(cur_gpu_slot, compute_stream_);
                cur_gpu_slot = next_gpu_slot;
            }
        }

        if (!cublas_.gemm_bf16(1, D, D, d_temb_silu_, res_.norm_out_linear, d_scale_out_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }
        q21_layernorm_modulate_bf16_kernel<<<L_img, 256, 0, compute_stream_>>>(
            img_h_dst, d_scale_out_, nullptr, d_xmod_, D, 0, cfg.eps);
        if (!cublas_.gemm_bf16(L_img, C, D, d_xmod_, res_.proj_out, d_vpred_bf16_, 1.0f, 0.0f, nullptr, compute_stream_, err_out)) {
            return false;
        }

        const float dt = sigma_next - sigma_curr;
        q21_euler_step_f32_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
            d_lat_f32_, d_vpred_bf16_, dt, lat_elems);
        if (use_inpaint) {
            q21_inpaint_blend_f32_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, compute_stream_>>>(
                d_lat_f32_, d_inpaint_z0, d_inpaint_noise, d_inpaint_mask, L_img, C, sigma_next);
        }

        if (!check_cuda(cudaStreamSynchronize(compute_stream_), "QwenImage21DitEngine step sync", err_out)) {
            return false;
        }
        if (step_progress_fn_) {
            step_progress_fn_(step + 1, num_steps, step_progress_user_);
        }
        const auto ts1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        if (step == 0) step0_ms = ms;
        else decode_ms_sum += ms;
    }

    if (!check_cuda(cudaMemcpy(h_lat_packed.data(), d_lat_f32_,
                               h_lat_packed.size() * sizeof(float), cudaMemcpyDeviceToHost),
                    "download denoised latents", err_out)) {
        free_inpaint();
        return false;
    }
    free_inpaint();
    for (int p = 0; p < L_img; ++p) {
        for (int c = 0; c < C; ++c) {
            h_latents_nchw_f32[static_cast<size_t>(c) * L_img + p] = h_lat_packed[static_cast<size_t>(p) * C + c];
        }
    }

    const auto t_total_1 = std::chrono::steady_clock::now();
    if (stats_out) {
        stats_out->load_ms = last_load_ms_;
        stats_out->step0_prefill_ms = step0_ms;
        stats_out->decode_steps_avg_ms = (num_steps > 1) ? (decode_ms_sum / (num_steps - 1)) : 0.0;
        stats_out->total_denoise_ms = std::chrono::duration<double, std::milli>(t_total_1 - t_total_0).count();
        stats_out->num_steps = num_steps;
        stats_out->num_resident_blocks = num_resident_blocks_;
        stats_out->num_streamed_blocks = cfg.num_layers - num_resident_blocks_;
        stats_out->peak_vram_bytes = resident_vram_bytes_ + workspace_bytes_ + lora_vram_bytes_ +
                                     lora_scratch_elems_ * sizeof(__nv_bfloat16) +
                                     ((num_resident_blocks_ < cfg.num_layers) ? 2ULL * blk_layout_.total_bytes : 0ULL);
    }
    return true;
}

} // namespace fk
