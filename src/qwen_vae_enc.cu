#include "fk/qwen_vae.h"

#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace fk {
namespace {

constexpr size_t kAlignBytes = 256;
constexpr size_t kIm2ColBudgetBytes = 64ULL * 1024ULL * 1024ULL;
constexpr int kAttnBq = 1024;
constexpr int kAttnBk = 1024;

// Exact Qwen-Image / WanVAE per-channel latent normalization constants (must match qwen_vae.cu)
constexpr float kLatentMean[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f,
    -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f,
    -0.1922f, -0.9497f,  0.2503f, -0.2921f
};
constexpr float kLatentStd[16] = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,
     1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,
     1.6382f,  1.1253f,  2.8251f,  1.9160f
};

inline size_t align_up(size_t v, size_t alignment = kAlignBytes) noexcept {
    return (v + alignment - 1U) & ~(alignment - 1U);
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline std::string cuda_err_str(cudaError_t err, const char* ctx) {
    std::ostringstream oss;
    oss << ctx << ": " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
    return oss.str();
}

inline std::string cublas_err_str(cublasStatus_t st, const char* ctx) {
    std::ostringstream oss;
    oss << ctx << ": cublasStatus=" << static_cast<int>(st);
    return oss.str();
}

// RGB uint8 NHWC [H, W, 3] -> padded BF16 NHWC [H, W, 8] in [-1, 1] (zero padded channels 3..7)
__global__ void rgb_u8_to_nhwc_pad8_bf16_kernel(
    const uint8_t* __restrict__ src_u8,
    __nv_bfloat16* __restrict__ dst,
    int num_pixels) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;
    const size_t si = static_cast<size_t>(pix) * 3ULL;
    const size_t di = static_cast<size_t>(pix) * 8ULL;
    dst[di + 0] = __float2bfloat16((static_cast<float>(src_u8[si + 0]) / 255.0f) * 2.0f - 1.0f);
    dst[di + 1] = __float2bfloat16((static_cast<float>(src_u8[si + 1]) / 255.0f) * 2.0f - 1.0f);
    dst[di + 2] = __float2bfloat16((static_cast<float>(src_u8[si + 2]) / 255.0f) * 2.0f - 1.0f);
    dst[di + 3] = __float2bfloat16(0.0f);
    dst[di + 4] = __float2bfloat16(0.0f);
    dst[di + 5] = __float2bfloat16(0.0f);
    dst[di + 6] = __float2bfloat16(0.0f);
    dst[di + 7] = __float2bfloat16(0.0f);
}

template <bool ApplySiLU>
__global__ void enc_rmsnorm_nhwc_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ gamma,
    int num_pixels,
    int C) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pix = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (pix >= num_pixels) return;

    const __nv_bfloat16* x_row = src + static_cast<size_t>(pix) * static_cast<size_t>(C);
    __nv_bfloat16* y_row = dst + static_cast<size_t>(pix) * static_cast<size_t>(C);

    float vals[12];
    float sum_sq = 0.0f;
    int count = 0;
    for (int c = lane; c < C; c += 32) {
        const float v = __bfloat162float(x_row[c]);
        vals[count++] = v;
        sum_sq += v * v;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, mask);
    }
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(C) + 1e-12f);

    count = 0;
    for (int c = lane; c < C; c += 32) {
        float v = vals[count++] * inv_rms * gamma[c];
        if constexpr (ApplySiLU) {
            v = v / (1.0f + expf(-v));
        }
        y_row[c] = __float2bfloat16(v);
    }
}

__global__ void enc_add_bias_nhwc_kernel(
    __nv_bfloat16* __restrict__ data,
    const float* __restrict__ bias,
    size_t num_pixels,
    int C) {
    const size_t total = num_pixels * static_cast<size_t>(C);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % static_cast<size_t>(C));
    data[idx] = __float2bfloat16(__bfloat162float(data[idx]) + bias[c]);
}

__global__ void enc_add_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ addend,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(addend[i]));
}

// Vectorized 128-bit NHWC im2col for 3x3 conv:
//   - stride=1, pad=1 (when downsample2x=false)
//   - stride=2, WanVAE asymmetric pad=(0, 1, 0, 1) (when downsample2x=true: yh=2*oh+kh, xw=2*ow+kw)
__global__ void enc_im2col_nhwc_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int h_in,
    int w_in,
    int C,
    int h_out,
    int w_out,
    int h_start,
    int out_rows,
    bool downsample2x) {
    const int c_vec_dim = C >> 3;
    const size_t total_vecs =
        static_cast<size_t>(out_rows) * static_cast<size_t>(w_out) * 9ULL * static_cast<size_t>(c_vec_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const int c_vec = static_cast<int>(idx % static_cast<size_t>(c_vec_dim));
    const size_t rem1 = idx / static_cast<size_t>(c_vec_dim);
    const int tap = static_cast<int>(rem1 % 9ULL);
    const size_t pix = rem1 / 9ULL;
    const int ow = static_cast<int>(pix % static_cast<size_t>(w_out));
    const int local_oh = static_cast<int>(pix / static_cast<size_t>(w_out));
    const int oh = h_start + local_oh;

    const int kh = tap / 3;
    const int kw = tap - kh * 3;
    const int ih = downsample2x ? (oh * 2 + kh) : (oh + kh - 1);
    const int iw = downsample2x ? (ow * 2 + kw) : (ow + kw - 1);

    uint4* col_v = reinterpret_cast<uint4*>(col);
    if (ih < 0 || ih >= h_in || iw < 0 || iw >= w_in) {
        col_v[idx] = make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    col_v[idx] = src_v[(static_cast<size_t>(ih) * static_cast<size_t>(w_in) + static_cast<size_t>(iw)) *
                           static_cast<size_t>(c_vec_dim) +
                       static_cast<size_t>(c_vec)];
}

// Convert NHWC [H, W, 32] BF16 -> first 16 channels (mu) NCHW [16, H, W] FP32 with optional latent norm.
__global__ void enc_extract_mu_nhwc_to_nchw_kernel(
    const __nv_bfloat16* __restrict__ src_nhwc,
    float* __restrict__ dst_nchw,
    int h,
    int w,
    bool apply_norm) {
    const int hw = h * w;
    const int total = hw * 16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = idx / hw;
    const int pix = idx - c * hw;
    float v = __bfloat162float(src_nhwc[static_cast<size_t>(pix) * 32ULL + static_cast<size_t>(c)]);
    if (apply_norm) {
        const float mean[16] = {
            -0.7571f, -0.7089f, -0.9113f,  0.1075f,
            -0.1745f,  0.9653f, -0.1517f,  1.5508f,
             0.4134f, -0.0715f,  0.5517f, -0.3632f,
            -0.1922f, -0.9497f,  0.2503f, -0.2921f
        };
        const float stdev[16] = {
             2.8184f,  1.4541f,  2.3275f,  2.6558f,
             1.2196f,  1.7708f,  2.6052f,  2.0743f,
             3.2687f,  2.1526f,  2.8652f,  1.5579f,
             1.6382f,  1.1253f,  2.8251f,  1.9160f
        };
        v = (v - mean[c]) / stdev[c];
    }
    dst_nchw[idx] = v;
}

__global__ void enc_online_softmax_update_kernel(
    const float* __restrict__ S_blk,
    __nv_bfloat16* __restrict__ P_blk,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    float* __restrict__ rescale,
    int bq,
    int bk,
    bool is_first_block) {
    const int row = blockIdx.x;
    if (row >= bq) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    __shared__ float s_reduce[32];
    __shared__ float s_new_max;
    __shared__ float s_alpha;

    const float* s_row = S_blk + static_cast<size_t>(row) * static_cast<size_t>(bk);
    __nv_bfloat16* p_row = P_blk + static_cast<size_t>(row) * static_cast<size_t>(bk);

    float local_max = -1e30f;
    for (int j = tid; j < bk; j += blockDim.x) local_max = fmaxf(local_max, s_row[j]);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, m));
    if (lane == 0) s_reduce[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_reduce[lane] : -1e30f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, m));
        if (lane == 0) {
            const float old_max = row_max[row];
            const float new_max = is_first_block ? val : fmaxf(old_max, val);
            const float alpha = is_first_block ? 0.0f : expf(old_max - new_max);
            s_new_max = new_max;
            s_alpha = alpha;
            row_max[row] = new_max;
            rescale[row] = alpha;
        }
    }
    __syncthreads();

    const float new_max = s_new_max;
    float local_sum = 0.0f;
    for (int j = tid; j < bk; j += blockDim.x) {
        const float e = expf(s_row[j] - new_max);
        p_row[j] = __float2bfloat16(e);
        local_sum += e;
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFU, local_sum, m);
    if (lane == 0) s_reduce[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_reduce[lane] : 0.0f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) val += __shfl_xor_sync(0xFFFFFFFFU, val, m);
        if (lane == 0) row_sum[row] = (is_first_block ? 0.0f : (row_sum[row] * s_alpha)) + val;
    }
}

__global__ void enc_rescale_accum_kernel(
    float* __restrict__ O_acc,
    const float* __restrict__ rescale,
    int bq,
    int C) {
    const size_t total = static_cast<size_t>(bq) * static_cast<size_t>(C);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(C));
    O_acc[idx] *= rescale[row];
}

__global__ void enc_normalize_out_kernel(
    const float* __restrict__ O_acc,
    const float* __restrict__ row_sum,
    __nv_bfloat16* __restrict__ out,
    int bq,
    int C) {
    const size_t total = static_cast<size_t>(bq) * static_cast<size_t>(C);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(C));
    out[idx] = __float2bfloat16(O_acc[idx] / fmaxf(row_sum[row], 1e-12f));
}

struct ConvRef {
    const __nv_bfloat16* w = nullptr; // [C_out, k_dim]
    const float* b = nullptr;         // [C_out]
    int c_in = 0;
    int c_out = 0;
    int k_dim = 0;
};

struct ResBlockRef {
    const float* norm1 = nullptr;
    ConvRef conv1;
    const float* norm2 = nullptr;
    ConvRef conv2;
    ConvRef shortcut;
    bool has_shortcut = false;
};

struct AttnRef {
    const float* norm = nullptr;
    ConvRef qkv;  // [1152, 384]
    ConvRef proj; // [384, 384]
};

} // namespace

struct QwenImageVaeEncoder::Impl {
    cublasHandle_t cublas = nullptr;
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;
    bool loaded = false;

    ConvRef conv1; // 8 -> 96 (padded from 3)
    std::vector<ResBlockRef> res_blocks; // 0..10 (down) + 11..12 (middle)
    ConvRef down_conv[3];                // downsamples.{2,5,8}.resample.1
    AttnRef mid_attn;
    const float* head_norm = nullptr;
    ConvRef head_conv;                   // 384 -> 32
    ConvRef quant_conv;                  // 32 -> 32 (conv1)

    void destroy() noexcept {
        if (d_weights) { cudaFree(d_weights); d_weights = nullptr; }
        weight_bytes = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        res_blocks.clear();
        loaded = false;
    }

    bool gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B,
                   __nv_bfloat16* C, float beta, cudaStream_t stream, std::string* err_out) const {
        const float alpha = 1.0f;
        cublasSetStream(cublas, stream);
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta, C, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (err_out) *err_out = cublas_err_str(st, "QwenImageVaeEncoder cublasGemmEx BF16");
            return false;
        }
        return true;
    }

    bool run_conv3x3(
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        __nv_bfloat16* d_col,
        int h_in, int w_in,
        int h_out, int w_out,
        const ConvRef& conv,
        bool downsample2x,
        cudaStream_t stream,
        std::string* err_out) const {
        const int k_dim = conv.c_in * 9;
        const size_t bytes_per_row = static_cast<size_t>(w_out) * static_cast<size_t>(k_dim) * sizeof(__nv_bfloat16);
        const int chunk_rows = std::max(1, std::min(h_out, static_cast<int>(kIm2ColBudgetBytes / std::max<size_t>(1, bytes_per_row))));

        for (int hs = 0; hs < h_out; hs += chunk_rows) {
            const int rows = std::min(chunk_rows, h_out - hs);
            const int c_vec_dim = conv.c_in >> 3;
            const size_t total_vecs = static_cast<size_t>(rows) * static_cast<size_t>(w_out) * 9ULL * static_cast<size_t>(c_vec_dim);
            enc_im2col_nhwc_rows_kernel<<<static_cast<int>((total_vecs + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_in, d_col, h_in, w_in, conv.c_in, h_out, w_out, hs, rows, downsample2x);
            const int M = rows * w_out;
            __nv_bfloat16* dst_ptr = d_out + static_cast<size_t>(hs) * static_cast<size_t>(w_out) * static_cast<size_t>(conv.c_out);
            if (!gemm_bf16(M, conv.c_out, k_dim, d_col, conv.w, dst_ptr, 0.0f, stream, err_out)) {
                return false;
            }
            const size_t bias_elems = static_cast<size_t>(M) * static_cast<size_t>(conv.c_out);
            enc_add_bias_nhwc_kernel<<<static_cast<int>((bias_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                dst_ptr, conv.b, static_cast<size_t>(M), conv.c_out);
        }
        return true;
    }

    bool run_conv1x1(
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        int num_pixels,
        const ConvRef& conv,
        cudaStream_t stream,
        std::string* err_out) const {
        if (!gemm_bf16(num_pixels, conv.c_out, conv.c_in, d_in, conv.w, d_out, 0.0f, stream, err_out)) {
            return false;
        }
        const size_t total = static_cast<size_t>(num_pixels) * static_cast<size_t>(conv.c_out);
        enc_add_bias_nhwc_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_out, conv.b, static_cast<size_t>(num_pixels), conv.c_out);
        return true;
    }

    bool run_resblock(
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        __nv_bfloat16* d_tmp,
        __nv_bfloat16* d_col,
        int h, int w,
        const ResBlockRef& rb,
        cudaStream_t stream,
        std::string* err_out) const {
        const int np = h * w;
        const int norm_blk = 256;
        const int warps_per_blk = norm_blk / 32;
        enc_rmsnorm_nhwc_kernel<true><<<(np + warps_per_blk - 1) / warps_per_blk, norm_blk, 0, stream>>>(
            d_in, d_tmp, rb.norm1, np, rb.conv1.c_in);
        if (!run_conv3x3(d_tmp, d_out, d_col, h, w, h, w, rb.conv1, false, stream, err_out)) return false;
        enc_rmsnorm_nhwc_kernel<true><<<(np + warps_per_blk - 1) / warps_per_blk, norm_blk, 0, stream>>>(
            d_out, d_tmp, rb.norm2, np, rb.conv2.c_in);
        if (!run_conv3x3(d_tmp, d_out, d_col, h, w, h, w, rb.conv2, false, stream, err_out)) return false;
        if (rb.has_shortcut) {
            if (!run_conv1x1(d_in, d_tmp, np, rb.shortcut, stream, err_out)) return false;
            const size_t n = static_cast<size_t>(np) * static_cast<size_t>(rb.conv2.c_out);
            enc_add_residual_bf16_kernel<<<static_cast<int>((n + 255ULL) / 256ULL), 256, 0, stream>>>(d_out, d_tmp, n);
        } else {
            const size_t n = static_cast<size_t>(np) * static_cast<size_t>(rb.conv2.c_out);
            enc_add_residual_bf16_kernel<<<static_cast<int>((n + 255ULL) / 256ULL), 256, 0, stream>>>(d_out, d_in, n);
        }
        return true;
    }

    bool run_mid_attn(
        __nv_bfloat16* d_x,
        __nv_bfloat16* d_norm,
        __nv_bfloat16* d_qkv,
        __nv_bfloat16* d_out,
        int np,
        cudaStream_t stream,
        std::string* err_out) const {
        constexpr int C = 384;
        const int warps_per_blk = 256 / 32;
        enc_rmsnorm_nhwc_kernel<false><<<(np + warps_per_blk - 1) / warps_per_blk, 256, 0, stream>>>(
            d_x, d_norm, mid_attn.norm, np, C);
        if (!run_conv1x1(d_norm, d_qkv, np, mid_attn.qkv, stream, err_out)) return false;

        // Chunked online-softmax spatial self-attention (exact same math as QwenImageVaeDecoder)
        const float scale = 1.0f / std::sqrt(static_cast<float>(C));
        const size_t s_bytes = static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(float);
        const size_t p_bytes = static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(__nv_bfloat16);
        const size_t o_bytes = static_cast<size_t>(kAttnBq) * C * sizeof(float);
        const size_t v_bytes = static_cast<size_t>(kAttnBq) * sizeof(float);

        float* d_S = nullptr;
        __nv_bfloat16* d_P = nullptr;
        float* d_Oacc = nullptr;
        float* d_rmax = nullptr;
        float* d_rsum = nullptr;
        float* d_resc = nullptr;
        if (cudaMalloc(&d_S, s_bytes) != cudaSuccess ||
            cudaMalloc(&d_P, p_bytes) != cudaSuccess ||
            cudaMalloc(&d_Oacc, o_bytes) != cudaSuccess ||
            cudaMalloc(&d_rmax, v_bytes) != cudaSuccess ||
            cudaMalloc(&d_rsum, v_bytes) != cudaSuccess ||
            cudaMalloc(&d_resc, v_bytes) != cudaSuccess) {
            if (d_S) cudaFree(d_S);
            if (d_P) cudaFree(d_P);
            if (d_Oacc) cudaFree(d_Oacc);
            if (d_rmax) cudaFree(d_rmax);
            if (d_rsum) cudaFree(d_rsum);
            if (d_resc) cudaFree(d_resc);
            if (err_out) *err_out = "QwenImageVaeEncoder attn workspace cudaMalloc failed";
            return false;
        }

        cublasSetStream(cublas, stream);
        const float zero = 0.0f;
        const float one = 1.0f;
        const __nv_bfloat16* Q_base = d_qkv;
        const __nv_bfloat16* K_base = d_qkv + C;
        const __nv_bfloat16* V_base = d_qkv + 2 * C;
        constexpr int ldqkv = 3 * C;

        bool ok = true;
        for (int qs = 0; qs < np && ok; qs += kAttnBq) {
            const int bq = std::min(kAttnBq, np - qs);
            for (int ks = 0; ks < np && ok; ks += kAttnBk) {
                const int bk = std::min(kAttnBk, np - ks);
                // S[bq, bk] = scale * Q[bq, C] @ K[bk, C]^T (col-major: [bk, bq] = K^T @ Q)
                cublasStatus_t st = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    bk, bq, C, &scale,
                    K_base + static_cast<size_t>(ks) * ldqkv, CUDA_R_16BF, ldqkv,
                    Q_base + static_cast<size_t>(qs) * ldqkv, CUDA_R_16BF, ldqkv,
                    &zero, d_S, CUDA_R_32F, bk,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }

                enc_online_softmax_update_kernel<<<bq, 256, 0, stream>>>(
                    d_S, d_P, d_rmax, d_rsum, d_resc, bq, bk, ks == 0);

                if (ks > 0) {
                    const size_t o_elems = static_cast<size_t>(bq) * C;
                    enc_rescale_accum_kernel<<<static_cast<int>((o_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                        d_Oacc, d_resc, bq, C);
                }
                const float beta_o = (ks == 0) ? 0.0f : 1.0f;
                st = cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, bq, bk, &one,
                    V_base + static_cast<size_t>(ks) * ldqkv, CUDA_R_16BF, ldqkv,
                    d_P, CUDA_R_16BF, bk,
                    &beta_o, d_Oacc, CUDA_R_32F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
            }
            if (ok) {
                const size_t o_elems = static_cast<size_t>(bq) * C;
                enc_normalize_out_kernel<<<static_cast<int>((o_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_Oacc, d_rsum, d_out + static_cast<size_t>(qs) * C, bq, C);
            }
        }
        cudaStreamSynchronize(stream);
        cudaFree(d_S); cudaFree(d_P); cudaFree(d_Oacc);
        cudaFree(d_rmax); cudaFree(d_rsum); cudaFree(d_resc);
        if (!ok) {
            if (err_out) *err_out = "QwenImageVaeEncoder mid attention GEMM failed";
            return false;
        }
        if (!run_conv1x1(d_out, d_norm, np, mid_attn.proj, stream, err_out)) return false;
        const size_t total = static_cast<size_t>(np) * C;
        enc_add_residual_bf16_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(d_x, d_norm, total);
        return true;
    }
};

QwenImageVaeEncoder::QwenImageVaeEncoder() : impl_(new Impl()) {}
QwenImageVaeEncoder::~QwenImageVaeEncoder() {
    unload();
    delete impl_;
}

void QwenImageVaeEncoder::unload() noexcept {
    if (impl_) impl_->destroy();
}

bool QwenImageVaeEncoder::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

size_t QwenImageVaeEncoder::weight_vram_bytes() const noexcept {
    return impl_ ? impl_->weight_bytes : 0;
}

bool QwenImageVaeEncoder::load(const std::string& safetensors_path, std::string* err_out) {
    unload();
    SafetensorsFile sf;
    if (!sf.open(safetensors_path, err_out)) return false;

    if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
        if (err_out) *err_out = "QwenImageVaeEncoder cublasCreate failed";
        return false;
    }

    // Host staging buffers packed into a single GPU allocation
    struct UploadItem {
        size_t off = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<UploadItem> items;
    size_t total_bytes = 0;

    auto read_as_f32 = [&](const TensorInfo& ti, std::vector<float>& out) {
        const size_t n = static_cast<size_t>(ti.numel());
        out.resize(n);
        const uint8_t* p = sf.data_ptr(ti);
        if (ti.dtype == DType::F32) {
            std::memcpy(out.data(), p, n * sizeof(float));
        } else if (ti.dtype == DType::BF16) {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(bp[i]);
        }
    };

    auto stage_f32_vec = [&](const std::string& name, size_t& off_out) -> bool {
        const TensorInfo* ti = sf.find(name);
        if (!ti) {
            if (err_out) *err_out = "Missing tensor in Qwen-Image VAE encoder: " + name;
            return false;
        }
        std::vector<float> vals;
        read_as_f32(*ti, vals);
        off_out = total_bytes;
        UploadItem it;
        it.off = off_out;
        it.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(it.bytes.data(), vals.data(), it.bytes.size());
        total_bytes = align_up(total_bytes + it.bytes.size());
        items.push_back(std::move(it));
        return true;
    };

    // Pack OIHW/OIDHW weight (extracting temporal slice kT = D_t - 1 for T=1 causal conv)
    // into BF16 [C_out, K_h * K_w * C_in] (optionally padded C_in -> pad_c_in).
    auto stage_conv = [&](const std::string& w_name, const std::string& b_name, int pad_c_in,
                          size_t& w_off, size_t& b_off, ConvRef& ref) -> bool {
        const TensorInfo* tw = sf.find(w_name);
        const TensorInfo* tb = sf.find(b_name);
        if (!tw || !tb) {
            if (err_out) *err_out = "Missing conv tensor in Qwen-Image VAE encoder: " + w_name;
            return false;
        }
        const int c_out = static_cast<int>(tw->shape[0]);
        const int c_in_raw = static_cast<int>(tw->shape[1]);
        const int c_in = (pad_c_in > 0) ? pad_c_in : c_in_raw;
        int kt_dim = 1, kh_dim = 1, kw_dim = 1, kt_pick = 0;
        if (tw->shape.size() == 5) {
            kt_dim = static_cast<int>(tw->shape[2]);
            kh_dim = static_cast<int>(tw->shape[3]);
            kw_dim = static_cast<int>(tw->shape[4]);
            kt_pick = kt_dim - 1;
        } else if (tw->shape.size() == 4) {
            kh_dim = static_cast<int>(tw->shape[2]);
            kw_dim = static_cast<int>(tw->shape[3]);
        }
        std::vector<float> wf;
        read_as_f32(*tw, wf);
        const int k_dim = kh_dim * kw_dim * c_in;
        std::vector<__nv_bfloat16> packed(static_cast<size_t>(c_out) * static_cast<size_t>(k_dim), __float2bfloat16(0.0f));
        for (int oc = 0; oc < c_out; ++oc) {
            for (int kh = 0; kh < kh_dim; ++kh) {
                for (int kw = 0; kw < kw_dim; ++kw) {
                    const int dst_tap = (kh * kw_dim + kw) * c_in;
                    for (int ic = 0; ic < c_in_raw; ++ic) {
                        const size_t src_i = (((static_cast<size_t>(oc) * c_in_raw + ic) * kt_dim + kt_pick) * kh_dim + kh) * kw_dim + kw;
                        packed[static_cast<size_t>(oc) * k_dim + dst_tap + ic] = __float2bfloat16(wf[src_i]);
                    }
                }
            }
        }
        w_off = total_bytes;
        UploadItem it;
        it.off = w_off;
        it.bytes.resize(packed.size() * sizeof(__nv_bfloat16));
        std::memcpy(it.bytes.data(), packed.data(), it.bytes.size());
        total_bytes = align_up(total_bytes + it.bytes.size());
        items.push_back(std::move(it));

        if (!stage_f32_vec(b_name, b_off)) return false;
        ref.c_in = c_in;
        ref.c_out = c_out;
        ref.k_dim = k_dim;
        return true;
    };

    struct PendingRes {
        size_t n1 = 0, c1w = 0, c1b = 0, n2 = 0, c2w = 0, c2b = 0, scw = 0, scb = 0;
        bool has_sc = false;
        ResBlockRef ref;
    };
    struct PendingConv {
        size_t w = 0, b = 0;
        ConvRef ref;
    };

    PendingConv p_conv1, p_down[3], p_mid_qkv, p_mid_proj, p_head_conv, p_quant;
    size_t p_mid_norm = 0, p_head_norm = 0;
    std::vector<PendingRes> p_res;

    auto add_res = [&](const std::string& pfx, bool has_sc) -> bool {
        PendingRes pr;
        pr.has_sc = has_sc;
        pr.ref.has_shortcut = has_sc;
        if (!stage_f32_vec(pfx + ".residual.0.gamma", pr.n1) ||
            !stage_conv(pfx + ".residual.2.weight", pfx + ".residual.2.bias", 0, pr.c1w, pr.c1b, pr.ref.conv1) ||
            !stage_f32_vec(pfx + ".residual.3.gamma", pr.n2) ||
            !stage_conv(pfx + ".residual.6.weight", pfx + ".residual.6.bias", 0, pr.c2w, pr.c2b, pr.ref.conv2)) {
            return false;
        }
        if (has_sc && !stage_conv(pfx + ".shortcut.weight", pfx + ".shortcut.bias", 0, pr.scw, pr.scb, pr.ref.shortcut)) {
            return false;
        }
        p_res.push_back(std::move(pr));
        return true;
    };

    if (!stage_conv("encoder.conv1.weight", "encoder.conv1.bias", 8, p_conv1.w, p_conv1.b, p_conv1.ref) ||
        !add_res("encoder.downsamples.0", false) ||
        !add_res("encoder.downsamples.1", false) ||
        !stage_conv("encoder.downsamples.2.resample.1.weight", "encoder.downsamples.2.resample.1.bias", 0, p_down[0].w, p_down[0].b, p_down[0].ref) ||
        !add_res("encoder.downsamples.3", true) ||
        !add_res("encoder.downsamples.4", false) ||
        !stage_conv("encoder.downsamples.5.resample.1.weight", "encoder.downsamples.5.resample.1.bias", 0, p_down[1].w, p_down[1].b, p_down[1].ref) ||
        !add_res("encoder.downsamples.6", true) ||
        !add_res("encoder.downsamples.7", false) ||
        !stage_conv("encoder.downsamples.8.resample.1.weight", "encoder.downsamples.8.resample.1.bias", 0, p_down[2].w, p_down[2].b, p_down[2].ref) ||
        !add_res("encoder.downsamples.9", false) ||
        !add_res("encoder.downsamples.10", false) ||
        !add_res("encoder.middle.0", false) ||
        !stage_f32_vec("encoder.middle.1.norm.gamma", p_mid_norm) ||
        !stage_conv("encoder.middle.1.to_qkv.weight", "encoder.middle.1.to_qkv.bias", 0, p_mid_qkv.w, p_mid_qkv.b, p_mid_qkv.ref) ||
        !stage_conv("encoder.middle.1.proj.weight", "encoder.middle.1.proj.bias", 0, p_mid_proj.w, p_mid_proj.b, p_mid_proj.ref) ||
        !add_res("encoder.middle.2", false) ||
        !stage_f32_vec("encoder.head.0.gamma", p_head_norm) ||
        !stage_conv("encoder.head.2.weight", "encoder.head.2.bias", 0, p_head_conv.w, p_head_conv.b, p_head_conv.ref) ||
        !stage_conv("conv1.weight", "conv1.bias", 0, p_quant.w, p_quant.b, p_quant.ref)) {
        unload();
        return false;
    }

    cudaError_t ce = cudaMalloc(&impl_->d_weights, total_bytes);
    if (ce != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(ce, "QwenImageVaeEncoder cudaMalloc weights");
        unload();
        return false;
    }
    impl_->weight_bytes = total_bytes;
    for (const auto& it : items) {
        cudaMemcpy(impl_->d_weights + it.off, it.bytes.data(), it.bytes.size(), cudaMemcpyHostToDevice);
    }

    auto bind_conv = [&](const PendingConv& pc, ConvRef& dst) {
        dst = pc.ref;
        dst.w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + pc.w);
        dst.b = reinterpret_cast<const float*>(impl_->d_weights + pc.b);
    };
    bind_conv(p_conv1, impl_->conv1);
    for (int i = 0; i < 3; ++i) bind_conv(p_down[i], impl_->down_conv[i]);
    impl_->mid_attn.norm = reinterpret_cast<const float*>(impl_->d_weights + p_mid_norm);
    bind_conv(p_mid_qkv, impl_->mid_attn.qkv);
    bind_conv(p_mid_proj, impl_->mid_attn.proj);
    impl_->head_norm = reinterpret_cast<const float*>(impl_->d_weights + p_head_norm);
    bind_conv(p_head_conv, impl_->head_conv);
    bind_conv(p_quant, impl_->quant_conv);

    impl_->res_blocks.resize(p_res.size());
    for (size_t i = 0; i < p_res.size(); ++i) {
        const auto& pr = p_res[i];
        auto& dst = impl_->res_blocks[i];
        dst.has_shortcut = pr.has_sc;
        dst.norm1 = reinterpret_cast<const float*>(impl_->d_weights + pr.n1);
        dst.conv1 = pr.ref.conv1;
        dst.conv1.w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + pr.c1w);
        dst.conv1.b = reinterpret_cast<const float*>(impl_->d_weights + pr.c1b);
        dst.norm2 = reinterpret_cast<const float*>(impl_->d_weights + pr.n2);
        dst.conv2 = pr.ref.conv2;
        dst.conv2.w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + pr.c2w);
        dst.conv2.b = reinterpret_cast<const float*>(impl_->d_weights + pr.c2b);
        if (pr.has_sc) {
            dst.shortcut = pr.ref.shortcut;
            dst.shortcut.w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + pr.scw);
            dst.shortcut.b = reinterpret_cast<const float*>(impl_->d_weights + pr.scb);
        }
    }

    impl_->loaded = true;
    return true;
}

bool QwenImageVaeEncoder::encode_rgb_u8(
    const uint8_t* rgb_nhwc,
    int width,
    int height,
    std::vector<float>& latent_nchw_out,
    bool apply_norm,
    QwenVaeEncodeStats* stats_out,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "QwenImageVaeEncoder is not loaded";
        return false;
    }
    if ((width % 8) != 0 || (height % 8) != 0 || width < 8 || height < 8) {
        if (err_out) *err_out = "QwenImageVaeEncoder requires dimensions divisible by 8";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    cudaStream_t stream = nullptr;

    const int h0 = height, w0 = width;
    const int h1 = h0 / 2, w1 = w0 / 2;
    const int h2 = h1 / 2, w2 = w1 / 2;
    const int h3 = h2 / 2, w3 = w2 / 2;

    const size_t max_act_elems = static_cast<size_t>(h0) * static_cast<size_t>(w0) * 96ULL;
    const size_t buf_bytes = max_act_elems * sizeof(__nv_bfloat16);
    const size_t img_u8_bytes = static_cast<size_t>(h0) * static_cast<size_t>(w0) * 3ULL;
    const size_t lat_elems = static_cast<size_t>(h3) * static_cast<size_t>(w3) * 16ULL;

    uint8_t* d_u8 = nullptr;
    __nv_bfloat16* d_a = nullptr;
    __nv_bfloat16* d_b = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    __nv_bfloat16* d_col = nullptr;
    float* d_lat = nullptr;
    auto cleanup = [&]() {
        if (d_u8) cudaFree(d_u8);
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (d_tmp) cudaFree(d_tmp);
        if (d_col) cudaFree(d_col);
        if (d_lat) cudaFree(d_lat);
    };
    if (cudaMalloc(&d_u8, img_u8_bytes) != cudaSuccess ||
        cudaMalloc(&d_a, buf_bytes) != cudaSuccess ||
        cudaMalloc(&d_b, buf_bytes) != cudaSuccess ||
        cudaMalloc(&d_tmp, buf_bytes) != cudaSuccess ||
        cudaMalloc(&d_col, kIm2ColBudgetBytes) != cudaSuccess ||
        cudaMalloc(&d_lat, lat_elems * sizeof(float)) != cudaSuccess) {
        cleanup();
        if (err_out) *err_out = "QwenImageVaeEncoder workspace cudaMalloc failed";
        return false;
    }

    cudaMemcpy(d_u8, rgb_nhwc, img_u8_bytes, cudaMemcpyHostToDevice);
    const int np0 = h0 * w0;
    rgb_u8_to_nhwc_pad8_bf16_kernel<<<(np0 + 255) / 256, 256, 0, stream>>>(d_u8, d_a, np0);

    bool ok = true;
    // conv1: [h0, w0, 8] -> [h0, w0, 96]
    ok = ok && impl_->run_conv3x3(d_a, d_b, d_col, h0, w0, h0, w0, impl_->conv1, false, stream, err_out);
    // downsamples.0, 1 (96 -> 96)
    ok = ok && impl_->run_resblock(d_b, d_a, d_tmp, d_col, h0, w0, impl_->res_blocks[0], stream, err_out);
    ok = ok && impl_->run_resblock(d_a, d_b, d_tmp, d_col, h0, w0, impl_->res_blocks[1], stream, err_out);
    // downsamples.2 (stride-2, 96 -> 96, h0 -> h1)
    ok = ok && impl_->run_conv3x3(d_b, d_a, d_col, h0, w0, h1, w1, impl_->down_conv[0], true, stream, err_out);
    // downsamples.3 (96 -> 192), 4 (192 -> 192)
    ok = ok && impl_->run_resblock(d_a, d_b, d_tmp, d_col, h1, w1, impl_->res_blocks[2], stream, err_out);
    ok = ok && impl_->run_resblock(d_b, d_a, d_tmp, d_col, h1, w1, impl_->res_blocks[3], stream, err_out);
    // downsamples.5 (stride-2, 192 -> 192, h1 -> h2)
    ok = ok && impl_->run_conv3x3(d_a, d_b, d_col, h1, w1, h2, w2, impl_->down_conv[1], true, stream, err_out);
    // downsamples.6 (192 -> 384), 7 (384 -> 384)
    ok = ok && impl_->run_resblock(d_b, d_a, d_tmp, d_col, h2, w2, impl_->res_blocks[4], stream, err_out);
    ok = ok && impl_->run_resblock(d_a, d_b, d_tmp, d_col, h2, w2, impl_->res_blocks[5], stream, err_out);
    // downsamples.8 (stride-2, 384 -> 384, h2 -> h3)
    ok = ok && impl_->run_conv3x3(d_b, d_a, d_col, h2, w2, h3, w3, impl_->down_conv[2], true, stream, err_out);
    // downsamples.9, 10 (384 -> 384)
    ok = ok && impl_->run_resblock(d_a, d_b, d_tmp, d_col, h3, w3, impl_->res_blocks[6], stream, err_out);
    ok = ok && impl_->run_resblock(d_b, d_a, d_tmp, d_col, h3, w3, impl_->res_blocks[7], stream, err_out);
    // middle.0 (res), middle.1 (attn), middle.2 (res)
    const int np3 = h3 * w3;
    ok = ok && impl_->run_resblock(d_a, d_b, d_tmp, d_col, h3, w3, impl_->res_blocks[8], stream, err_out);
    ok = ok && impl_->run_mid_attn(d_b, d_a, d_col, d_tmp, np3, stream, err_out);
    ok = ok && impl_->run_resblock(d_b, d_a, d_tmp, d_col, h3, w3, impl_->res_blocks[9], stream, err_out);
    // head: RMSNorm+SiLU -> Conv3d(384 -> 32) -> quant_conv(32 -> 32) -> extract mu[16, h3, w3]
    if (ok) {
        const int warps_per_blk = 256 / 32;
        enc_rmsnorm_nhwc_kernel<true><<<(np3 + warps_per_blk - 1) / warps_per_blk, 256, 0, stream>>>(
            d_a, d_tmp, impl_->head_norm, np3, 384);
        ok = impl_->run_conv3x3(d_tmp, d_b, d_col, h3, w3, h3, w3, impl_->head_conv, false, stream, err_out);
        ok = ok && impl_->run_conv1x1(d_b, d_a, np3, impl_->quant_conv, stream, err_out);
    }
    if (ok) {
        enc_extract_mu_nhwc_to_nchw_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_a, d_lat, h3, w3, apply_norm);
        latent_nchw_out.resize(lat_elems);
        cudaMemcpy(latent_nchw_out.data(), d_lat, lat_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaStreamSynchronize(stream);
    cleanup();
    if (!ok) return false;
    if (stats_out) {
        stats_out->total_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->weight_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

} // namespace fk
