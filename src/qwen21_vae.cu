#include "fk/qwen21_vae.h"

#include "fk/png_writer.h"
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

constexpr size_t kAlign = 256;
constexpr size_t kIm2ColBudgetBytes = 64ULL * 1024ULL * 1024ULL;
constexpr int kConvOutPadded = 8; // Pad conv_out C_out=4 -> 8 for Tensor Core alignment

inline size_t align_up(size_t n, size_t a = kAlign) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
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

// Official AutoencoderKLQwenImage21 latents_mean / latents_std (from vae/config.json)
__constant__ float kQ21LatentsMean[64] = {
     0.5126f,  0.7721f, -0.0631f,  1.3506f, -0.7855f, -2.1025f, -0.3458f,  1.3722f,
     1.8873f, -1.7177f, -0.6510f,  0.2732f,  0.7562f, -0.6163f, -1.0277f,  3.8363f,
     2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f, -0.1391f, -1.4249f,  1.8464f,
    -0.5236f,  1.2826f,  3.7046f, -1.3035f,  2.7286f, -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f,  3.0555f,  0.0746f, -3.0751f, -0.1076f,  1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f,  0.4809f, -0.4433f,  0.3764f,  0.5729f,
    -2.0595f,  1.0960f, -1.3260f, -2.0211f, -5.0179f,  0.5275f,  4.0162f,  1.8505f,
     0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f, -1.7121f, -0.1562f,  0.0304f
};

__constant__ float kQ21LatentsStd[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f
};

// ============================================================================
// CUDA Kernels
// ============================================================================

// NCHW FP32 [64, H, W] -> NHWC BF16 [H, W, 64] with optional denormalization
__global__ void q21_vae_denorm_nchw_to_nhwc_kernel(
    const float* __restrict__ src_nchw,
    __nv_bfloat16* __restrict__ dst_nhwc,
    int h, int w, bool apply_denorm) {
    const size_t hw = static_cast<size_t>(h) * w;
    const size_t total = hw * 64ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx & 63ULL);
    const size_t pix = idx >> 6;
    float v = src_nchw[static_cast<size_t>(c) * hw + pix];
    if (apply_denorm) {
        v = v * kQ21LatentsStd[c] + kQ21LatentsMean[c];
    }
    dst_nhwc[idx] = __float2bfloat16(v);
}

// Block-per-pixel NHWC RMSNorm (+ optional SiLU), matching QwenImage21RMS_norm:
//   F.normalize(x.float(), dim=C) * sqrt(C) * gamma
// Grid: (num_pixels), Block: (256)
template <bool ApplySiLU>
__global__ void q21_vae_rmsnorm_nhwc_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ gamma,
    int C) {
    const int pix = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = src + static_cast<size_t>(pix) * C;
    __nv_bfloat16* yr = dst + static_cast<size_t>(pix) * C;

    float sum_sq = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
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
        if (lane == 0) {
            // F.normalize uses clamp(norm, min=1e-12), then * sqrt(C)
            const float norm = fmaxf(sqrtf(tot), 1e-12f);
            smem[0] = sqrtf(static_cast<float>(C)) / norm;
        }
    }
    __syncthreads();
    const float scale = smem[0];
    for (int c = tid; c < C; c += blockDim.x) {
        float v = __bfloat162float(xr[c]) * scale * gamma[c];
        if constexpr (ApplySiLU) {
            v = v / (1.0f + expf(-v));
        }
        yr[c] = __float2bfloat16(v);
    }
}

// Add bias (and optional residual) to NHWC BF16: dst[pix, c] = dst[pix, c] + bias[c] (+ res[pix, c])
__global__ void q21_vae_add_bias_res_kernel(
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    int num_pixels,
    int C) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_pixels) * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    float v = __bfloat162float(dst[idx]) + bias[c];
    if (res != nullptr) v += __bfloat162float(res[idx]);
    dst[idx] = __float2bfloat16(v);
}

// Im2Col for 3x3 stride-1 pad-1 Conv2d on a row chunk [row_start, row_start + chunk_rows)
// Input: NHWC [H, W, Cin] BF16; Output: [chunk_rows * W, 9 * Cin] BF16
__global__ void q21_vae_im2col_3x3_chunk_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int H, int W, int Cin,
    int row_start, int chunk_rows) {
    const size_t K = 9ULL * Cin;
    const size_t total = static_cast<size_t>(chunk_rows) * W * K;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t pix = idx / K;
    const int k = static_cast<int>(idx % K);
    const int local_y = static_cast<int>(pix / W);
    const int x = static_cast<int>(pix % W);
    const int y = row_start + local_y;

    const int tap = k / Cin;
    const int c = k % Cin;
    const int ky = tap / 3;
    const int kx = tap % 3;
    const int iy = y + ky - 1;
    const int ix = x + kx - 1;

    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = src[(static_cast<size_t>(iy) * W + ix) * Cin + c];
    } else {
        col[idx] = __float2bfloat16(0.0f);
    }
}

// Nearest-neighbor 2x spatial upsample: [H, W, C] -> [2H, 2W, C]
__global__ void q21_vae_upsample2x_nearest_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H, int W, int C) {
    const int H2 = H * 2;
    const int W2 = W * 2;
    const size_t total = static_cast<size_t>(H2) * W2 * C;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % C);
    const size_t pix = idx / C;
    const int y2 = static_cast<int>(pix / W2);
    const int x2 = static_cast<int>(pix % W2);
    const int y = y2 >> 1;
    const int x = x2 >> 1;
    dst[idx] = src[(static_cast<size_t>(y) * W + x) * C + c];
}

// Exact QwenImage21DupUp3D residual shortcut addition (T=1, first_chunk=True, factor_s=2):
//   dst[y_out, x_out, c_out] += src[y_out>>1, x_out>>1, c_in]
//   where flat_k = ((c_out * factor_t + (factor_t - 1)) * 2 + (y_out & 1)) * 2 + (x_out & 1),
//         c_in = flat_k / repeats, repeats = (out_c * factor_t * 4) / in_c.
__global__ void q21_vae_dup_up_add_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H, int W,
    int in_c, int out_c, int factor_t) {
    const int H2 = H * 2;
    const int W2 = W * 2;
    const size_t total = static_cast<size_t>(H2) * W2 * out_c;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c_out = static_cast<int>(idx % out_c);
    const size_t pix = idx / out_c;
    const int y_out = static_cast<int>(pix / W2);
    const int x_out = static_cast<int>(pix % W2);
    const int y = y_out >> 1;
    const int x = x_out >> 1;
    const int dy = y_out & 1;
    const int dx = x_out & 1;

    const int repeats = (out_c * factor_t * 4) / in_c;
    const int t_sub = factor_t - 1;
    const int flat_k = ((c_out * factor_t + t_sub) * 2 + dy) * 2 + dx;
    const int c_in = flat_k / repeats;

    const float v = __bfloat162float(dst[idx]) +
                    __bfloat162float(src[(static_cast<size_t>(y) * W + x) * in_c + c_in]);
    dst[idx] = __float2bfloat16(v);
}

// Single-head mid-block self-attention (online softmax over K/V, C=1152)
// qkv layout: [N, 3 * C] BF16 (Q=[0..C), K=[C..2C), V=[2C..3C))
// out layout: [N, C] BF16
// Grid: (N), Block: (256)
__global__ void q21_vae_mid_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int N, int C, float scale) {
    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* q_row = qkv + static_cast<size_t>(qi) * (3 * C);

    // Cache Q in shared memory (1152 * 4 = 4.5 KiB)
    extern __shared__ float s_buf[];
    float* s_q = s_buf;          // [C]
    float* s_reduce = s_buf + C; // [8]
    for (int d = tid; d < C; d += blockDim.x) {
        s_q[d] = __bfloat162float(q_row[d]) * scale;
    }
    __syncthreads();

    // Each thread accumulates output channels d = tid, tid+256, ... (at most 5 values for C=1152)
    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int ki = 0; ki < N; ++ki) {
        const __nv_bfloat16* k_row = qkv + static_cast<size_t>(ki) * (3 * C) + C;
        const __nv_bfloat16* v_row = k_row + C;

        float dot = 0.0f;
        for (int d = tid; d < C; d += blockDim.x) {
            dot += s_q[d] * __bfloat162float(k_row[d]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) s_reduce[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_reduce[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) s_reduce[0] = tot;
        }
        __syncthreads();
        const float score = s_reduce[0];

        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float w = expf(score - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        int slot = 0;
        for (int d = tid; d < C; d += blockDim.x, ++slot) {
            acc[slot] = acc[slot] * alpha + w * __bfloat162float(v_row[d]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + static_cast<size_t>(qi) * C;
    int slot = 0;
    for (int d = tid; d < C; d += blockDim.x, ++slot) {
        o_row[d] = __float2bfloat16(acc[slot] * inv_l);
    }
}

// Extract 4-channel RGBA FP32 from padded 8-channel NHWC BF16 conv_out + bias
__global__ void q21_vae_extract_rgba_f32_kernel(
    const __nv_bfloat16* __restrict__ src_pad8,
    const float* __restrict__ bias4,
    float* __restrict__ dst_rgba,
    int num_pixels) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_pixels) * 4ULL;
    if (idx >= total) return;
    const size_t pix = idx >> 2;
    const int c = static_cast<int>(idx & 3ULL);
    dst_rgba[idx] = __bfloat162float(src_pad8[pix * kConvOutPadded + c]) + bias4[c];
}

// ============================================================================
// Weight Structures
// ============================================================================

struct Conv2dWeights {
    const __nv_bfloat16* d_w = nullptr; // [Cout_pad, k*k*Cin] row-major BF16
    const float* d_b = nullptr;         // [Cout] FP32
    int cin = 0;
    int cout = 0;
    int cout_pad = 0;
    int ksize = 3;
};

struct ResBlockWeights {
    const float* d_norm1 = nullptr;
    Conv2dWeights conv1;
    const float* d_norm2 = nullptr;
    Conv2dWeights conv2;
    bool has_shortcut = false;
    Conv2dWeights shortcut;
};

struct MidAttnWeights {
    const float* d_norm = nullptr;
    Conv2dWeights to_qkv;
    Conv2dWeights proj;
};

struct UpBlockWeights {
    int in_c = 0;
    int out_c = 0;
    bool up_flag = false;
    int factor_t = 1;
    ResBlockWeights resnets[3];
    Conv2dWeights upsample_conv;
};

} // namespace

struct Qwen21VaeDecoder::Impl {
    cublasHandle_t cublas = nullptr;
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;
    bool loaded = false;

    Conv2dWeights post_quant_conv;
    Conv2dWeights conv_in;
    ResBlockWeights mid_res0;
    MidAttnWeights mid_attn;
    ResBlockWeights mid_res1;
    UpBlockWeights up_blocks[5];
    const float* d_norm_out = nullptr;
    Conv2dWeights conv_out;

    // Reusable tile scratch buffers
    __nv_bfloat16* d_im2col = nullptr;
    size_t im2col_bytes = 0;

    ~Impl() { unload(); }

    void unload() noexcept {
        if (d_im2col) { cudaFree(d_im2col); d_im2col = nullptr; im2col_bytes = 0; }
        if (d_weights) { cudaFree(d_weights); d_weights = nullptr; weight_bytes = 0; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        loaded = false;
    }

    bool run_conv1x1(
        const Conv2dWeights& conv,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        const __nv_bfloat16* d_res,
        int num_pixels,
        cudaStream_t stream,
        std::string* err_out) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        // Row-major: Out[M, N] = In[M, K] @ W[N, K]^T
        // Col-major: Out_cm[N, M] = W_cm[K, N]^T @ In_cm[K, M]
        if (!check_cublas(
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             conv.cout_pad, num_pixels, conv.cin,
                             &alpha,
                             conv.d_w, CUDA_R_16BF, conv.cin,
                             d_in,     CUDA_R_16BF, conv.cin,
                             &beta,
                             d_out,    CUDA_R_16BF, conv.cout_pad,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "Qwen21VaeDecoder::run_conv1x1", err_out)) {
            return false;
        }
        if (conv.d_b) {
            const size_t total = static_cast<size_t>(num_pixels) * conv.cout;
            q21_vae_add_bias_res_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out, conv.d_b, d_res, num_pixels, conv.cout);
        }
        return true;
    }

    bool run_conv3x3(
        const Conv2dWeights& conv,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        const __nv_bfloat16* d_res,
        int H, int W,
        cudaStream_t stream,
        std::string* err_out,
        bool add_bias = true) {
        const int K = 9 * conv.cin;
        const size_t row_bytes = static_cast<size_t>(W) * K * sizeof(__nv_bfloat16);
        int max_rows = std::max(1, static_cast<int>(kIm2ColBudgetBytes / std::max<size_t>(row_bytes, 1ULL)));
        max_rows = std::min(max_rows, H);

        const size_t need = static_cast<size_t>(max_rows) * row_bytes;
        if (need > im2col_bytes) {
            if (d_im2col) cudaFree(d_im2col);
            if (!check_cuda(cudaMalloc(&d_im2col, need), "Qwen21VaeDecoder malloc im2col", err_out)) {
                im2col_bytes = 0;
                return false;
            }
            im2col_bytes = need;
        }

        const float alpha = 1.0f;
        const float beta = 0.0f;

        for (int y0 = 0; y0 < H; y0 += max_rows) {
            const int chunk_rows = std::min(max_rows, H - y0);
            const int M = chunk_rows * W;
            const size_t im2col_elems = static_cast<size_t>(M) * K;
            q21_vae_im2col_3x3_chunk_kernel<<<static_cast<int>((im2col_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_in, d_im2col, H, W, conv.cin, y0, chunk_rows);

            __nv_bfloat16* out_ptr = d_out + static_cast<size_t>(y0) * W * conv.cout_pad;
            if (!check_cublas(
                    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 conv.cout_pad, M, K,
                                 &alpha,
                                 conv.d_w,  CUDA_R_16BF, K,
                                 d_im2col,  CUDA_R_16BF, K,
                                 &beta,
                                 out_ptr,   CUDA_R_16BF, conv.cout_pad,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "Qwen21VaeDecoder::run_conv3x3", err_out)) {
                return false;
            }
        }

        if (add_bias && conv.d_b) {
            const int num_pixels = H * W;
            const size_t total = static_cast<size_t>(num_pixels) * conv.cout;
            q21_vae_add_bias_res_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out, conv.d_b, d_res, num_pixels, conv.cout);
        }
        return true;
    }

    bool run_resblock(
        const ResBlockWeights& rb,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        __nv_bfloat16* d_tmp1,
        __nv_bfloat16* d_tmp2,
        int H, int W,
        cudaStream_t stream,
        std::string* err_out) {
        const int N = H * W;
        const __nv_bfloat16* d_skip = d_in;
        if (rb.has_shortcut) {
            if (!run_conv1x1(rb.shortcut, d_in, d_tmp2, nullptr, N, stream, err_out)) return false;
            d_skip = d_tmp2;
        }
        // norm1 + SiLU -> conv1 (cin -> cout)
        q21_vae_rmsnorm_nhwc_kernel<true><<<N, 256, 0, stream>>>(d_in, d_tmp1, rb.d_norm1, rb.conv1.cin);
        if (!run_conv3x3(rb.conv1, d_tmp1, d_out, nullptr, H, W, stream, err_out)) return false;

        // norm2 + SiLU -> conv2 (cout -> cout) + skip
        q21_vae_rmsnorm_nhwc_kernel<true><<<N, 256, 0, stream>>>(d_out, d_tmp1, rb.d_norm2, rb.conv2.cin);
        if (!run_conv3x3(rb.conv2, d_tmp1, d_out, d_skip, H, W, stream, err_out)) return false;
        return true;
    }
};

Qwen21VaeDecoder::Qwen21VaeDecoder() : impl_(new Impl()) {}
Qwen21VaeDecoder::~Qwen21VaeDecoder() { delete impl_; }

bool Qwen21VaeDecoder::is_loaded() const noexcept { return impl_->loaded; }
size_t Qwen21VaeDecoder::weight_vram_bytes() const noexcept { return impl_->weight_bytes; }
void Qwen21VaeDecoder::unload() noexcept { impl_->unload(); }

bool Qwen21VaeDecoder::load(const std::string& safetensors_path, std::string* err_out) {
    impl_->unload();

    SafetensorsFile sf;
    if (!sf.open(safetensors_path, err_out)) return false;

    struct UploadItem {
        std::vector<uint8_t> data;
        size_t gpu_off = 0;
    };
    std::vector<UploadItem> uploads;
    size_t total_gpu = 0;

    auto add_blob = [&](std::vector<uint8_t>&& bytes) -> size_t {
        const size_t off = total_gpu;
        total_gpu = align_up(off + bytes.size());
        uploads.push_back(UploadItem{std::move(bytes), off});
        return off;
    };

    auto load_f32_vec = [&](const std::string& name, int expected_n, size_t& out_off) -> bool {
        const TensorInfo* ti = sf.find(name);
        if (!ti) {
            if (err_out) *err_out = "Missing VAE tensor: " + name;
            return false;
        }
        if (ti->numel() != expected_n) {
            if (err_out) *err_out = "Size mismatch for VAE tensor: " + name;
            return false;
        }
        const uint8_t* ptr = sf.data_ptr(*ti);
        std::vector<uint8_t> buf(static_cast<size_t>(expected_n) * sizeof(float));
        float* dst = reinterpret_cast<float*>(buf.data());
        if (ti->dtype == DType::BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int i = 0; i < expected_n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
        } else if (ti->dtype == DType::F32) {
            std::memcpy(dst, ptr, buf.size());
        } else {
            if (err_out) *err_out = "Unsupported dtype for VAE vector: " + name;
            return false;
        }
        out_off = add_blob(std::move(buf));
        return true;
    };

    // Transpose PyTorch Conv2d weight [Cout, Cin, kH, kW] -> [Cout_pad, kH, kW, Cin] BF16 for NHWC im2col GEMM
    auto load_conv2d = [&](const std::string& prefix, int cout, int cin, int ksize, int cout_pad,
                           size_t& w_off, size_t& b_off, Conv2dWeights& cw) -> bool {
        const std::string wname = prefix + ".weight";
        const std::string bname = prefix + ".bias";
        const TensorInfo* ti_w = sf.find(wname);
        if (!ti_w) {
            if (err_out) *err_out = "Missing VAE conv weight: " + wname;
            return false;
        }
        if (ti_w->shape.size() != 4 || ti_w->shape[0] != cout || ti_w->shape[1] != cin ||
            ti_w->shape[2] != ksize || ti_w->shape[3] != ksize) {
            if (err_out) *err_out = "Shape mismatch for VAE conv weight: " + wname;
            return false;
        }
        if (ti_w->dtype != DType::BF16) {
            if (err_out) *err_out = "Expected BF16 for VAE conv weight: " + wname;
            return false;
        }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(sf.data_ptr(*ti_w));
        const int kk = ksize * ksize;
        const size_t K = static_cast<size_t>(kk) * cin;
        std::vector<uint8_t> buf(static_cast<size_t>(cout_pad) * K * sizeof(uint16_t), 0);
        uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data());
        for (int co = 0; co < cout; ++co) {
            for (int ci = 0; ci < cin; ++ci) {
                for (int t = 0; t < kk; ++t) {
                    const uint16_t val = src[(static_cast<size_t>(co) * cin + ci) * kk + t];
                    dst[static_cast<size_t>(co) * K + static_cast<size_t>(t) * cin + ci] = val;
                }
            }
        }
        w_off = add_blob(std::move(buf));
        if (!load_f32_vec(bname, cout, b_off)) return false;
        cw.cin = cin;
        cw.cout = cout;
        cw.cout_pad = cout_pad;
        cw.ksize = ksize;
        return true;
    };

    struct ConvOff { size_t w = 0, b = 0; };
    struct ResOff { size_t n1 = 0, n2 = 0; ConvOff c1, c2, sc; };
    struct UpOff { ResOff res[3]; ConvOff up; };

    ConvOff o_pqc, o_cin, o_cout;
    ResOff o_mid0, o_mid1;
    size_t o_attn_n = 0, o_norm_out = 0;
    ConvOff o_attn_qkv, o_attn_proj;
    UpOff o_up[5];

    if (!load_conv2d("post_quant_conv", 64, 64, 1, 64, o_pqc.w, o_pqc.b, impl_->post_quant_conv)) return false;
    if (!load_conv2d("decoder.conv_in", 1152, 64, 3, 1152, o_cin.w, o_cin.b, impl_->conv_in)) return false;

    auto load_res = [&](const std::string& pfx, int in_c, int out_c, ResOff& ro, ResBlockWeights& rb) -> bool {
        if (!load_f32_vec(pfx + ".norm1.gamma", in_c, ro.n1)) return false;
        if (!load_conv2d(pfx + ".conv1", out_c, in_c, 3, out_c, ro.c1.w, ro.c1.b, rb.conv1)) return false;
        if (!load_f32_vec(pfx + ".norm2.gamma", out_c, ro.n2)) return false;
        if (!load_conv2d(pfx + ".conv2", out_c, out_c, 3, out_c, ro.c2.w, ro.c2.b, rb.conv2)) return false;
        rb.has_shortcut = (in_c != out_c);
        if (rb.has_shortcut) {
            if (!load_conv2d(pfx + ".conv_shortcut", out_c, in_c, 1, out_c, ro.sc.w, ro.sc.b, rb.shortcut)) return false;
        }
        return true;
    };

    if (!load_res("decoder.mid_block.resnets.0", 1152, 1152, o_mid0, impl_->mid_res0)) return false;
    if (!load_f32_vec("decoder.mid_block.attentions.0.norm.gamma", 1152, o_attn_n)) return false;
    if (!load_conv2d("decoder.mid_block.attentions.0.to_qkv", 3456, 1152, 1, 3456, o_attn_qkv.w, o_attn_qkv.b, impl_->mid_attn.to_qkv)) return false;
    if (!load_conv2d("decoder.mid_block.attentions.0.proj", 1152, 1152, 1, 1152, o_attn_proj.w, o_attn_proj.b, impl_->mid_attn.proj)) return false;
    if (!load_res("decoder.mid_block.resnets.1", 1152, 1152, o_mid1, impl_->mid_res1)) return false;

    constexpr int kUpIn[5]   = {1152, 1152, 1152, 576, 288};
    constexpr int kUpOut[5]  = {1152, 1152,  576, 288, 144};
    constexpr bool kUpFlag[5] = {true, true, true, true, false};
    constexpr int kUpFt[5]   = {2, 2, 2, 1, 1};

    for (int u = 0; u < 5; ++u) {
        auto& ub = impl_->up_blocks[u];
        ub.in_c = kUpIn[u];
        ub.out_c = kUpOut[u];
        ub.up_flag = kUpFlag[u];
        ub.factor_t = kUpFt[u];
        const std::string upfx = "decoder.up_blocks." + std::to_string(u);
        for (int r = 0; r < 3; ++r) {
            const int rc_in = (r == 0) ? ub.in_c : ub.out_c;
            if (!load_res(upfx + ".resnets." + std::to_string(r), rc_in, ub.out_c, o_up[u].res[r], ub.resnets[r])) {
                return false;
            }
        }
        if (ub.up_flag) {
            if (!load_conv2d(upfx + ".upsampler.resample.1", ub.out_c, ub.out_c, 3, ub.out_c,
                             o_up[u].up.w, o_up[u].up.b, ub.upsample_conv)) {
                return false;
            }
        }
    }

    if (!load_f32_vec("decoder.norm_out.gamma", 144, o_norm_out)) return false;
    if (!load_conv2d("decoder.conv_out", 4, 144, 3, kConvOutPadded, o_cout.w, o_cout.b, impl_->conv_out)) return false;

    // Allocate single contiguous GPU weight buffer & upload
    if (!check_cuda(cudaMalloc(&impl_->d_weights, total_gpu), "Qwen21VaeDecoder cudaMalloc weights", err_out)) {
        impl_->unload();
        return false;
    }
    impl_->weight_bytes = total_gpu;
    for (const auto& item : uploads) {
        if (!check_cuda(cudaMemcpy(impl_->d_weights + item.gpu_off, item.data.data(), item.data.size(), cudaMemcpyHostToDevice),
                        "Qwen21VaeDecoder upload weight", err_out)) {
            impl_->unload();
            return false;
        }
    }

    auto bind_conv = [&](Conv2dWeights& cw, const ConvOff& co) {
        cw.d_w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + co.w);
        cw.d_b = reinterpret_cast<const float*>(impl_->d_weights + co.b);
    };
    auto bind_res = [&](ResBlockWeights& rb, const ResOff& ro) {
        rb.d_norm1 = reinterpret_cast<const float*>(impl_->d_weights + ro.n1);
        rb.d_norm2 = reinterpret_cast<const float*>(impl_->d_weights + ro.n2);
        bind_conv(rb.conv1, ro.c1);
        bind_conv(rb.conv2, ro.c2);
        if (rb.has_shortcut) bind_conv(rb.shortcut, ro.sc);
    };

    bind_conv(impl_->post_quant_conv, o_pqc);
    bind_conv(impl_->conv_in, o_cin);
    bind_res(impl_->mid_res0, o_mid0);
    impl_->mid_attn.d_norm = reinterpret_cast<const float*>(impl_->d_weights + o_attn_n);
    bind_conv(impl_->mid_attn.to_qkv, o_attn_qkv);
    bind_conv(impl_->mid_attn.proj, o_attn_proj);
    bind_res(impl_->mid_res1, o_mid1);
    for (int u = 0; u < 5; ++u) {
        for (int r = 0; r < 3; ++r) bind_res(impl_->up_blocks[u].resnets[r], o_up[u].res[r]);
        if (impl_->up_blocks[u].up_flag) bind_conv(impl_->up_blocks[u].upsample_conv, o_up[u].up);
    }
    impl_->d_norm_out = reinterpret_cast<const float*>(impl_->d_weights + o_norm_out);
    bind_conv(impl_->conv_out, o_cout);

    if (!check_cublas(cublasCreate(&impl_->cublas), "Qwen21VaeDecoder cublasCreate", err_out)) {
        impl_->unload();
        return false;
    }

    impl_->loaded = true;
    return true;
}

bool Qwen21VaeDecoder::decode_to_rgba_u8(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    std::vector<uint8_t>& rgba_u8_out,
    const Qwen21VaeDecodeConfig& cfg,
    Qwen21VaeDecodeStats* stats_out,
    std::string* err_out) {
    if (!impl_->loaded) {
        if (err_out) *err_out = "Qwen21VaeDecoder is not loaded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    const int h_img = h_lat * kSpatialScale;
    const int w_img = w_lat * kSpatialScale;
    const bool use_tiling = cfg.enable_tiling && (h_lat > cfg.tile_size || w_lat > cfg.tile_size);
    const int tile_h = use_tiling ? std::min(cfg.tile_size, h_lat) : h_lat;
    const int tile_w = use_tiling ? std::min(cfg.tile_size, w_lat) : w_lat;
    const int overlap = use_tiling ? std::min(cfg.tile_overlap, std::min(tile_h, tile_w) / 2) : 0;
    const int stride_h = std::max(1, tile_h - overlap);
    const int stride_w = std::max(1, tile_w - overlap);

    std::vector<int> ys, xs;
    for (int y = 0; y < h_lat; y += stride_h) {
        ys.push_back(std::min(y, std::max(0, h_lat - tile_h)));
        if (ys.back() + tile_h >= h_lat) break;
    }
    for (int x = 0; x < w_lat; x += stride_w) {
        xs.push_back(std::min(x, std::max(0, w_lat - tile_w)));
        if (xs.back() + tile_w >= w_lat) break;
    }

    // Output accumulation buffer on host for feathered tile blending
    std::vector<float> accum_rgba(static_cast<size_t>(h_img) * w_img * 4ULL, 0.0f);
    std::vector<float> accum_w(static_cast<size_t>(h_img) * w_img, 0.0f);

    // Allocate per-tile GPU buffers sized for max tile (tile_h x tile_w)
    // Peak tensor size across all stages:
    //   Stage 0..1: (2*th)*(2*tw)*1152
    //   Stage 2: (4*th)*(4*tw)*1152 (x_copy)
    //   Stage 3: (8*th)*(8*tw)*576  (x_copy / res)
    //   Stage 4: (16*th)*(16*tw)*288 (x / tmp)
    const size_t max_elems = std::max({
        static_cast<size_t>(tile_h) * tile_w * 3456ULL,          // mid attn qkv
        static_cast<size_t>(tile_h * 4) * (tile_w * 4) * 1152ULL,
        static_cast<size_t>(tile_h * 8) * (tile_w * 8) * 576ULL,
        static_cast<size_t>(tile_h * 16) * (tile_w * 16) * 288ULL
    });

    float* d_lat_tile = nullptr;
    __nv_bfloat16* d_buf_a = nullptr;
    __nv_bfloat16* d_buf_b = nullptr;
    __nv_bfloat16* d_tmp1 = nullptr;
    __nv_bfloat16* d_tmp2 = nullptr;
    __nv_bfloat16* d_xcopy = nullptr;
    float* d_rgba_tile = nullptr;

    auto cleanup = [&]() {
        if (d_lat_tile) cudaFree(d_lat_tile);
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        if (d_tmp1) cudaFree(d_tmp1);
        if (d_tmp2) cudaFree(d_tmp2);
        if (d_xcopy) cudaFree(d_xcopy);
        if (d_rgba_tile) cudaFree(d_rgba_tile);
    };

    if (!check_cuda(cudaMalloc(&d_lat_tile, static_cast<size_t>(tile_h) * tile_w * 64ULL * sizeof(float)), "vae tile lat", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_a, max_elems * sizeof(__nv_bfloat16)), "vae buf_a", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_b, max_elems * sizeof(__nv_bfloat16)), "vae buf_b", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp1,  max_elems * sizeof(__nv_bfloat16)), "vae tmp1", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp2,  max_elems * sizeof(__nv_bfloat16)), "vae tmp2", err_out) ||
        !check_cuda(cudaMalloc(&d_xcopy, max_elems * sizeof(__nv_bfloat16)), "vae xcopy", err_out) ||
        !check_cuda(cudaMalloc(&d_rgba_tile, static_cast<size_t>(tile_h * 16) * (tile_w * 16) * 4ULL * sizeof(float)), "vae rgba", err_out)) {
        cleanup();
        return false;
    }

    std::vector<float> h_tile_lat(static_cast<size_t>(tile_h) * tile_w * 64ULL);
    std::vector<float> h_tile_rgba(static_cast<size_t>(tile_h * 16) * (tile_w * 16) * 4ULL);
    cudaStream_t stream = nullptr;

    for (size_t ty_i = 0; ty_i < ys.size(); ++ty_i) {
        for (size_t tx_i = 0; tx_i < xs.size(); ++tx_i) {
            const int y0 = ys[ty_i];
            const int x0 = xs[tx_i];
            const int th = std::min(tile_h, h_lat - y0);
            const int tw = std::min(tile_w, w_lat - x0);

            // Slice NCHW [64, h_lat, w_lat] -> [64, th, tw]
            for (int c = 0; c < 64; ++c) {
                const float* src_c = h_latent_nchw + static_cast<size_t>(c) * h_lat * w_lat;
                float* dst_c = h_tile_lat.data() + static_cast<size_t>(c) * th * tw;
                for (int r = 0; r < th; ++r) {
                    std::memcpy(dst_c + static_cast<size_t>(r) * tw,
                                src_c + static_cast<size_t>(y0 + r) * w_lat + x0,
                                static_cast<size_t>(tw) * sizeof(float));
                }
            }
            cudaMemcpy(d_lat_tile, h_tile_lat.data(), static_cast<size_t>(th) * tw * 64ULL * sizeof(float), cudaMemcpyHostToDevice);

            // 1. Denorm + NCHW->NHWC -> post_quant_conv -> conv_in
            const size_t lat_elems = static_cast<size_t>(th) * tw * 64ULL;
            q21_vae_denorm_nchw_to_nhwc_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_lat_tile, d_buf_a, th, tw, cfg.apply_denorm);

            if (!impl_->run_conv1x1(impl_->post_quant_conv, d_buf_a, d_buf_b, nullptr, th * tw, stream, err_out) ||
                !impl_->run_conv3x3(impl_->conv_in, d_buf_b, d_buf_a, nullptr, th, tw, stream, err_out)) {
                cleanup();
                return false;
            }

            // 2. Mid block: res0 -> attn -> res1
            if (!impl_->run_resblock(impl_->mid_res0, d_buf_a, d_buf_b, d_tmp1, d_tmp2, th, tw, stream, err_out)) {
                cleanup();
                return false;
            }
            {
                const int N = th * tw;
                q21_vae_rmsnorm_nhwc_kernel<false><<<N, 256, 0, stream>>>(d_buf_b, d_tmp1, impl_->mid_attn.d_norm, 1152);
                if (!impl_->run_conv1x1(impl_->mid_attn.to_qkv, d_tmp1, d_tmp2, nullptr, N, stream, err_out)) {
                    cleanup();
                    return false;
                }
                const size_t smem_bytes = (1152ULL + 8ULL) * sizeof(float);
                q21_vae_mid_attn_kernel<<<N, 256, smem_bytes, stream>>>(
                    d_tmp2, d_tmp1, N, 1152, 1.0f / std::sqrt(1152.0f));
                if (!impl_->run_conv1x1(impl_->mid_attn.proj, d_tmp1, d_buf_a, d_buf_b, N, stream, err_out)) {
                    cleanup();
                    return false;
                }
            }
            if (!impl_->run_resblock(impl_->mid_res1, d_buf_a, d_buf_b, d_tmp1, d_tmp2, th, tw, stream, err_out)) {
                cleanup();
                return false;
            }
            std::swap(d_buf_a, d_buf_b);

            // 3. Five UpBlocks (0..3 with 2x upsample + DupUp3D residual shortcut, 4 without upsample)
            int cur_h = th, cur_w = tw;
            for (int u = 0; u < 5; ++u) {
                const auto& ub = impl_->up_blocks[u];
                if (ub.up_flag) {
                    cudaMemcpyAsync(d_xcopy, d_buf_a,
                                    static_cast<size_t>(cur_h) * cur_w * ub.in_c * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream);
                }
                for (int r = 0; r < 3; ++r) {
                    if (!impl_->run_resblock(ub.resnets[r], d_buf_a, d_buf_b, d_tmp1, d_tmp2, cur_h, cur_w, stream, err_out)) {
                        cleanup();
                        return false;
                    }
                    std::swap(d_buf_a, d_buf_b);
                }
                if (ub.up_flag) {
                    const size_t up_elems = static_cast<size_t>(cur_h * 2) * (cur_w * 2) * ub.out_c;
                    q21_vae_upsample2x_nearest_kernel<<<static_cast<int>((up_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                        d_buf_a, d_buf_b, cur_h, cur_w, ub.out_c);
                    if (!impl_->run_conv3x3(ub.upsample_conv, d_buf_b, d_buf_a, nullptr, cur_h * 2, cur_w * 2, stream, err_out)) {
                        cleanup();
                        return false;
                    }
                    q21_vae_dup_up_add_kernel<<<static_cast<int>((up_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                        d_xcopy, d_buf_a, cur_h, cur_w, ub.in_c, ub.out_c, ub.factor_t);
                    cur_h *= 2;
                    cur_w *= 2;
                }
            }

            // 4. Head: norm_out + SiLU -> conv_out (padded to 8) -> extract RGBA FP32
            const int out_pix = cur_h * cur_w;
            q21_vae_rmsnorm_nhwc_kernel<true><<<out_pix, 256, 0, stream>>>(d_buf_a, d_buf_b, impl_->d_norm_out, 144);
            if (!impl_->run_conv3x3(impl_->conv_out, d_buf_b, d_buf_a, nullptr, cur_h, cur_w, stream, err_out, false)) {
                cleanup();
                return false;
            }
            const size_t rgba_elems = static_cast<size_t>(out_pix) * 4ULL;
            q21_vae_extract_rgba_f32_kernel<<<static_cast<int>((rgba_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_buf_a, impl_->conv_out.d_b, d_rgba_tile, out_pix);

            if (!check_cuda(cudaMemcpy(h_tile_rgba.data(), d_rgba_tile, rgba_elems * sizeof(float), cudaMemcpyDeviceToHost),
                            "download vae rgba tile", err_out)) {
                cleanup();
                return false;
            }

            // Feathered blend using exact neighbor overlap widths (handles clamped final tiles cleanly)
            const int py0 = y0 * kSpatialScale;
            const int px0 = x0 * kSpatialScale;
            const int ov_top   = (ty_i > 0) ? ((ys[ty_i - 1] + tile_h) - y0) * kSpatialScale : 0;
            const int ov_bot   = (ty_i + 1 < ys.size()) ? ((y0 + tile_h) - ys[ty_i + 1]) * kSpatialScale : 0;
            const int ov_left  = (tx_i > 0) ? ((xs[tx_i - 1] + tile_w) - x0) * kSpatialScale : 0;
            const int ov_right = (tx_i + 1 < xs.size()) ? ((x0 + tile_w) - xs[tx_i + 1]) * kSpatialScale : 0;
            // Margin to suppress 3x3 conv zero-padding artifacts on interior tile borders
            const int pad_margin = kSpatialScale;
            auto ramp = [&](int dist, int ov) -> float {
                if (ov <= 0 || dist >= ov) return 1.0f;
                const int eff_dist = dist - pad_margin;
                const int eff_ov = std::max(1, ov - 2 * pad_margin);
                if (eff_dist <= 0) return 1e-4f;
                if (eff_dist >= eff_ov) return 1.0f;
                return static_cast<float>(eff_dist) / static_cast<float>(eff_ov);
            };

            for (int r = 0; r < cur_h; ++r) {
                float wy = 1.0f;
                if (ov_top > 0) wy = std::min(wy, ramp(r, ov_top));
                if (ov_bot > 0) wy = std::min(wy, ramp(cur_h - 1 - r, ov_bot));
                for (int c = 0; c < cur_w; ++c) {
                    float wx = 1.0f;
                    if (ov_left > 0) wx = std::min(wx, ramp(c, ov_left));
                    if (ov_right > 0) wx = std::min(wx, ramp(cur_w - 1 - c, ov_right));
                    const float w = wy * wx;
                    const size_t dst_pix = static_cast<size_t>(py0 + r) * w_img + (px0 + c);
                    const size_t src_pix = static_cast<size_t>(r) * cur_w + c;
                    accum_w[dst_pix] += w;
                    for (int ch = 0; ch < 4; ++ch) {
                        accum_rgba[dst_pix * 4ULL + ch] += w * h_tile_rgba[src_pix * 4ULL + ch];
                    }
                }
            }
        }
    }

    cleanup();

    rgba_u8_out.resize(static_cast<size_t>(h_img) * w_img * 4ULL);
    for (size_t p = 0; p < static_cast<size_t>(h_img) * w_img; ++p) {
        const float inv_w = (accum_w[p] > 0.0f) ? (1.0f / accum_w[p]) : 1.0f;
        for (int ch = 0; ch < 4; ++ch) {
            float v = accum_rgba[p * 4ULL + ch] * inv_w;
            v = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f);
            rgba_u8_out[p * 4ULL + ch] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (stats_out) {
        stats_out->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_out->num_tiles_y = static_cast<int>(ys.size());
        stats_out->num_tiles_x = static_cast<int>(xs.size());
        stats_out->weight_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

bool Qwen21VaeDecoder::decode_to_png(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    const std::string& png_path,
    const Qwen21VaeDecodeConfig& cfg,
    Qwen21VaeDecodeStats* stats_out,
    std::string* err_out) {
    std::vector<uint8_t> rgba;
    if (!decode_to_rgba_u8(h_latent_nchw, h_lat, w_lat, rgba, cfg, stats_out, err_out)) {
        return false;
    }
    return write_png(png_path, w_lat * kSpatialScale, h_lat * kSpatialScale, 4, rgba.data(), err_out);
}

// ============================================================================
// AutoencoderKLQwenImage21 2D Encoder (RGBA [H, W, 4] -> Latent [64, H/16, W/16])
// ============================================================================

namespace {

__global__ void q21_vae_rgba_u8_to_nhwc_bf16_kernel(
    const uint8_t* __restrict__ src_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = (static_cast<float>(src_u8[idx]) / 255.0f) * 2.0f - 1.0f;
    dst_bf16[idx] = __float2bfloat16(v);
}

// Im2Col for ZeroPad2d((0, 1, 0, 1)) + Conv2d(k=3, stride=2, pad=0) on output row chunk [row_start, row_start + chunk_rows)
__global__ void q21_vae_im2col_3x3_stride2_chunk_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int H_in, int W_in, int Cin,
    int W_out, int row_start, int chunk_rows) {
    const size_t K = 9ULL * Cin;
    const size_t total = static_cast<size_t>(chunk_rows) * W_out * K;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t pix = idx / K;
    const int k = static_cast<int>(idx % K);
    const int local_yo = static_cast<int>(pix / W_out);
    const int xo = static_cast<int>(pix % W_out);
    const int yo = row_start + local_yo;

    const int tap = k / Cin;
    const int c = k % Cin;
    const int ky = tap / 3;
    const int kx = tap % 3;
    const int iy = yo * 2 + ky;
    const int ix = xo * 2 + kx;

    if (iy < H_in && ix < W_in) {
        col[idx] = src[(static_cast<size_t>(iy) * W_in + ix) * Cin + c];
    } else {
        col[idx] = __float2bfloat16(0.0f);
    }
}

// Exact QwenImage21AvgDown3D residual shortcut addition (T=1, factor_t in {1,2}, factor_s in {1,2})
__global__ void q21_vae_avg_down_add_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H_in, int W_in,
    int in_c, int out_c,
    int factor_t, int factor_s) {
    const int H_out = H_in / factor_s;
    const int W_out = W_in / factor_s;
    const size_t total = static_cast<size_t>(H_out) * W_out * out_c;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c_out = static_cast<int>(idx % out_c);
    const size_t pix = idx / out_c;
    const int yo = static_cast<int>(pix / W_out);
    const int xo = static_cast<int>(pix % W_out);

    const int factor = factor_t * factor_s * factor_s;
    const int group_size = (in_c * factor) / out_c;
    const int real_t = factor_t - 1;

    float sum = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        int fk = c_out * group_size + g;
        const int dx = fk % factor_s; fk /= factor_s;
        const int dy = fk % factor_s; fk /= factor_s;
        const int t_sub = fk % factor_t; fk /= factor_t;
        const int c_in = fk;
        if (t_sub == real_t) {
            const int iy = yo * factor_s + dy;
            const int ix = xo * factor_s + dx;
            sum += __bfloat162float(src[(static_cast<size_t>(iy) * W_in + ix) * in_c + c_in]);
        }
    }
    const float avg = sum / static_cast<float>(group_size);
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + avg);
}

// Extract mean (channels 0..63) from NHWC BF16 [H_lat, W_lat, 128] -> NCHW FP32 [64, H_lat, W_lat] with normalization
__global__ void q21_vae_norm_nhwc128_to_nchw64_kernel(
    const __nv_bfloat16* __restrict__ src_nhwc128,
    float* __restrict__ dst_nchw64,
    int h_lat, int w_lat, bool apply_norm) {
    const size_t hw = static_cast<size_t>(h_lat) * w_lat;
    const size_t total = hw * 64ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / hw);
    const size_t pix = idx % hw;
    float v = __bfloat162float(src_nhwc128[pix * 128ULL + c]);
    if (apply_norm) {
        v = (v - kQ21LatentsMean[c]) / kQ21LatentsStd[c];
    }
    dst_nchw64[idx] = v;
}

struct DownBlockWeights {
    int in_c = 0;
    int out_c = 0;
    bool down_flag = false;
    int factor_t = 1;
    ResBlockWeights resnets[2];
    Conv2dWeights downsample_conv;
};

} // namespace

struct Qwen21VaeEncoder::Impl {
    cublasHandle_t cublas = nullptr;
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;
    bool loaded = false;

    Conv2dWeights conv_in;
    DownBlockWeights down_blocks[5];
    ResBlockWeights mid_res0;
    MidAttnWeights mid_attn;
    ResBlockWeights mid_res1;
    const float* d_norm_out = nullptr;
    Conv2dWeights conv_out;
    Conv2dWeights quant_conv;

    __nv_bfloat16* d_im2col = nullptr;
    size_t im2col_bytes = 0;

    ~Impl() { unload(); }

    void unload() noexcept {
        if (d_im2col) { cudaFree(d_im2col); d_im2col = nullptr; im2col_bytes = 0; }
        if (d_weights) { cudaFree(d_weights); d_weights = nullptr; weight_bytes = 0; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        loaded = false;
    }

    bool ensure_im2col(size_t need, std::string* err_out) {
        if (need <= im2col_bytes && d_im2col) return true;
        if (d_im2col) cudaFree(d_im2col);
        if (!check_cuda(cudaMalloc(&d_im2col, need), "Qwen21VaeEncoder malloc im2col", err_out)) {
            d_im2col = nullptr;
            im2col_bytes = 0;
            return false;
        }
        im2col_bytes = need;
        return true;
    }

    bool run_conv1x1(
        const Conv2dWeights& conv,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        const __nv_bfloat16* d_res,
        int num_pixels,
        cudaStream_t stream,
        std::string* err_out) {
        const float alpha = 1.0f, beta = 0.0f;
        if (!check_cublas(
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             conv.cout_pad, num_pixels, conv.cin,
                             &alpha,
                             conv.d_w, CUDA_R_16BF, conv.cin,
                             d_in,     CUDA_R_16BF, conv.cin,
                             &beta,
                             d_out,    CUDA_R_16BF, conv.cout_pad,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "Qwen21VaeEncoder::run_conv1x1", err_out)) {
            return false;
        }
        if (conv.d_b) {
            const size_t total = static_cast<size_t>(num_pixels) * conv.cout;
            q21_vae_add_bias_res_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out, conv.d_b, d_res, num_pixels, conv.cout);
        }
        return true;
    }

    bool run_conv3x3(
        const Conv2dWeights& conv,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        const __nv_bfloat16* d_res,
        int H, int W,
        cudaStream_t stream,
        std::string* err_out) {
        const int K = 9 * conv.cin;
        const size_t row_bytes = static_cast<size_t>(W) * K * sizeof(__nv_bfloat16);
        int max_rows = std::max(1, static_cast<int>(kIm2ColBudgetBytes / std::max<size_t>(row_bytes, 1ULL)));
        max_rows = std::min(max_rows, H);
        if (!ensure_im2col(static_cast<size_t>(max_rows) * row_bytes, err_out)) return false;

        const float alpha = 1.0f, beta = 0.0f;
        for (int y0 = 0; y0 < H; y0 += max_rows) {
            const int chunk_rows = std::min(max_rows, H - y0);
            const int M = chunk_rows * W;
            const size_t im2col_elems = static_cast<size_t>(M) * K;
            q21_vae_im2col_3x3_chunk_kernel<<<static_cast<int>((im2col_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_in, d_im2col, H, W, conv.cin, y0, chunk_rows);

            __nv_bfloat16* out_ptr = d_out + static_cast<size_t>(y0) * W * conv.cout_pad;
            if (!check_cublas(
                    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 conv.cout_pad, M, K,
                                 &alpha,
                                 conv.d_w, CUDA_R_16BF, K,
                                 d_im2col, CUDA_R_16BF, K,
                                 &beta,
                                 out_ptr,  CUDA_R_16BF, conv.cout_pad,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "Qwen21VaeEncoder::run_conv3x3", err_out)) {
                return false;
            }
        }
        if (conv.d_b) {
            const int num_pixels = H * W;
            const size_t total = static_cast<size_t>(num_pixels) * conv.cout;
            q21_vae_add_bias_res_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out, conv.d_b, d_res, num_pixels, conv.cout);
        }
        return true;
    }

    bool run_conv3x3_stride2(
        const Conv2dWeights& conv,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        int H_in, int W_in,
        cudaStream_t stream,
        std::string* err_out) {
        const int H_out = H_in / 2;
        const int W_out = W_in / 2;
        const int K = 9 * conv.cin;
        const size_t row_bytes = static_cast<size_t>(W_out) * K * sizeof(__nv_bfloat16);
        int max_rows = std::max(1, static_cast<int>(kIm2ColBudgetBytes / std::max<size_t>(row_bytes, 1ULL)));
        max_rows = std::min(max_rows, H_out);
        if (!ensure_im2col(static_cast<size_t>(max_rows) * row_bytes, err_out)) return false;

        const float alpha = 1.0f, beta = 0.0f;
        for (int y0 = 0; y0 < H_out; y0 += max_rows) {
            const int chunk_rows = std::min(max_rows, H_out - y0);
            const int M = chunk_rows * W_out;
            const size_t im2col_elems = static_cast<size_t>(M) * K;
            q21_vae_im2col_3x3_stride2_chunk_kernel<<<static_cast<int>((im2col_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_in, d_im2col, H_in, W_in, conv.cin, W_out, y0, chunk_rows);

            __nv_bfloat16* out_ptr = d_out + static_cast<size_t>(y0) * W_out * conv.cout_pad;
            if (!check_cublas(
                    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 conv.cout_pad, M, K,
                                 &alpha,
                                 conv.d_w, CUDA_R_16BF, K,
                                 d_im2col, CUDA_R_16BF, K,
                                 &beta,
                                 out_ptr,  CUDA_R_16BF, conv.cout_pad,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "Qwen21VaeEncoder::run_conv3x3_stride2", err_out)) {
                return false;
            }
        }
        if (conv.d_b) {
            const int num_pixels = H_out * W_out;
            const size_t total = static_cast<size_t>(num_pixels) * conv.cout;
            q21_vae_add_bias_res_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out, conv.d_b, nullptr, num_pixels, conv.cout);
        }
        return true;
    }

    bool run_resblock(
        const ResBlockWeights& rb,
        const __nv_bfloat16* d_in,
        __nv_bfloat16* d_out,
        __nv_bfloat16* d_tmp1,
        __nv_bfloat16* d_tmp2,
        int H, int W,
        cudaStream_t stream,
        std::string* err_out) {
        const int N = H * W;
        const __nv_bfloat16* d_skip = d_in;
        if (rb.has_shortcut) {
            if (!run_conv1x1(rb.shortcut, d_in, d_tmp2, nullptr, N, stream, err_out)) return false;
            d_skip = d_tmp2;
        }
        q21_vae_rmsnorm_nhwc_kernel<true><<<N, 256, 0, stream>>>(d_in, d_tmp1, rb.d_norm1, rb.conv1.cin);
        if (!run_conv3x3(rb.conv1, d_tmp1, d_out, nullptr, H, W, stream, err_out)) return false;
        q21_vae_rmsnorm_nhwc_kernel<true><<<N, 256, 0, stream>>>(d_out, d_tmp1, rb.d_norm2, rb.conv2.cin);
        if (!run_conv3x3(rb.conv2, d_tmp1, d_out, d_skip, H, W, stream, err_out)) return false;
        return true;
    }
};

Qwen21VaeEncoder::Qwen21VaeEncoder() : impl_(new Impl()) {}
Qwen21VaeEncoder::~Qwen21VaeEncoder() { delete impl_; }

bool Qwen21VaeEncoder::is_loaded() const noexcept { return impl_->loaded; }
size_t Qwen21VaeEncoder::weight_vram_bytes() const noexcept { return impl_->weight_bytes; }
void Qwen21VaeEncoder::unload() noexcept { impl_->unload(); }

bool Qwen21VaeEncoder::load(const std::string& safetensors_path, std::string* err_out) {
    impl_->unload();

    SafetensorsFile sf;
    if (!sf.open(safetensors_path, err_out)) return false;

    struct UploadItem {
        std::vector<uint8_t> data;
        size_t gpu_off = 0;
    };
    std::vector<UploadItem> uploads;
    size_t total_gpu = 0;

    auto add_blob = [&](std::vector<uint8_t>&& bytes) -> size_t {
        const size_t off = total_gpu;
        total_gpu = align_up(off + bytes.size());
        uploads.push_back(UploadItem{std::move(bytes), off});
        return off;
    };

    auto load_f32_vec = [&](const std::string& name, int expected_n, size_t& out_off) -> bool {
        const TensorInfo* ti = sf.find(name);
        if (!ti || ti->numel() != expected_n) {
            if (err_out) *err_out = "Missing/mismatched VAE encoder vector: " + name;
            return false;
        }
        const uint8_t* ptr = sf.data_ptr(*ti);
        std::vector<uint8_t> buf(static_cast<size_t>(expected_n) * sizeof(float));
        float* dst = reinterpret_cast<float*>(buf.data());
        if (ti->dtype == DType::BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int i = 0; i < expected_n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
        } else if (ti->dtype == DType::F32) {
            std::memcpy(dst, ptr, buf.size());
        } else {
            if (err_out) *err_out = "Unsupported dtype for VAE encoder vector: " + name;
            return false;
        }
        out_off = add_blob(std::move(buf));
        return true;
    };

    auto load_conv2d = [&](const std::string& prefix, int cout, int cin, int ksize, int cout_pad,
                           size_t& w_off, size_t& b_off, Conv2dWeights& cw) -> bool {
        const std::string wname = prefix + ".weight";
        const std::string bname = prefix + ".bias";
        const TensorInfo* ti_w = sf.find(wname);
        if (!ti_w || ti_w->dtype != DType::BF16 || ti_w->shape.size() != 4 ||
            ti_w->shape[0] != cout || ti_w->shape[1] != cin ||
            ti_w->shape[2] != ksize || ti_w->shape[3] != ksize) {
            if (err_out) *err_out = "Missing/mismatched VAE encoder conv: " + wname;
            return false;
        }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(sf.data_ptr(*ti_w));
        const int kk = ksize * ksize;
        const size_t K = static_cast<size_t>(kk) * cin;
        std::vector<uint8_t> buf(static_cast<size_t>(cout_pad) * K * sizeof(uint16_t), 0);
        uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data());
        for (int co = 0; co < cout; ++co) {
            for (int ci = 0; ci < cin; ++ci) {
                for (int t = 0; t < kk; ++t) {
                    dst[static_cast<size_t>(co) * K + static_cast<size_t>(t) * cin + ci] =
                        src[(static_cast<size_t>(co) * cin + ci) * kk + t];
                }
            }
        }
        w_off = add_blob(std::move(buf));
        if (!load_f32_vec(bname, cout, b_off)) return false;
        cw.cin = cin;
        cw.cout = cout;
        cw.cout_pad = cout_pad;
        cw.ksize = ksize;
        return true;
    };

    struct ConvOff { size_t w = 0, b = 0; };
    struct ResOff { size_t n1 = 0, n2 = 0; ConvOff c1, c2, sc; };
    struct DownOff { ResOff res[2]; ConvOff down; };

    ConvOff o_cin, o_cout, o_qconv, o_attn_qkv, o_attn_proj;
    ResOff o_mid0, o_mid1;
    size_t o_attn_n = 0, o_norm_out = 0;
    DownOff o_down[5];

    if (!load_conv2d("encoder.conv_in", 96, 4, 3, 96, o_cin.w, o_cin.b, impl_->conv_in)) return false;

    auto load_res = [&](const std::string& pfx, int in_c, int out_c, ResOff& ro, ResBlockWeights& rb) -> bool {
        if (!load_f32_vec(pfx + ".norm1.gamma", in_c, ro.n1)) return false;
        if (!load_conv2d(pfx + ".conv1", out_c, in_c, 3, out_c, ro.c1.w, ro.c1.b, rb.conv1)) return false;
        if (!load_f32_vec(pfx + ".norm2.gamma", out_c, ro.n2)) return false;
        if (!load_conv2d(pfx + ".conv2", out_c, out_c, 3, out_c, ro.c2.w, ro.c2.b, rb.conv2)) return false;
        rb.has_shortcut = (in_c != out_c);
        if (rb.has_shortcut) {
            if (!load_conv2d(pfx + ".conv_shortcut", out_c, in_c, 1, out_c, ro.sc.w, ro.sc.b, rb.shortcut)) return false;
        }
        return true;
    };

    constexpr int kDnIn[5]    = {96,  96, 192, 384, 768};
    constexpr int kDnOut[5]   = {96, 192, 384, 768, 768};
    constexpr bool kDnFlag[5] = {true, true, true, true, false};
    constexpr int kDnFt[5]    = {1, 2, 2, 2, 1};

    for (int d = 0; d < 5; ++d) {
        auto& db = impl_->down_blocks[d];
        db.in_c = kDnIn[d];
        db.out_c = kDnOut[d];
        db.down_flag = kDnFlag[d];
        db.factor_t = kDnFt[d];
        const std::string dpfx = "encoder.down_blocks." + std::to_string(d);
        for (int r = 0; r < 2; ++r) {
            const int rc_in = (r == 0) ? db.in_c : db.out_c;
            if (!load_res(dpfx + ".resnets." + std::to_string(r), rc_in, db.out_c, o_down[d].res[r], db.resnets[r])) {
                return false;
            }
        }
        if (db.down_flag) {
            if (!load_conv2d(dpfx + ".downsampler.resample.1", db.out_c, db.out_c, 3, db.out_c,
                             o_down[d].down.w, o_down[d].down.b, db.downsample_conv)) {
                return false;
            }
        }
    }

    if (!load_res("encoder.mid_block.resnets.0", 768, 768, o_mid0, impl_->mid_res0)) return false;
    if (!load_f32_vec("encoder.mid_block.attentions.0.norm.gamma", 768, o_attn_n)) return false;
    if (!load_conv2d("encoder.mid_block.attentions.0.to_qkv", 2304, 768, 1, 2304, o_attn_qkv.w, o_attn_qkv.b, impl_->mid_attn.to_qkv)) return false;
    if (!load_conv2d("encoder.mid_block.attentions.0.proj", 768, 768, 1, 768, o_attn_proj.w, o_attn_proj.b, impl_->mid_attn.proj)) return false;
    if (!load_res("encoder.mid_block.resnets.1", 768, 768, o_mid1, impl_->mid_res1)) return false;

    if (!load_f32_vec("encoder.norm_out.gamma", 768, o_norm_out)) return false;
    if (!load_conv2d("encoder.conv_out", 128, 768, 3, 128, o_cout.w, o_cout.b, impl_->conv_out)) return false;
    if (!load_conv2d("quant_conv", 128, 128, 1, 128, o_qconv.w, o_qconv.b, impl_->quant_conv)) return false;

    if (!check_cuda(cudaMalloc(&impl_->d_weights, total_gpu), "Qwen21VaeEncoder cudaMalloc weights", err_out)) {
        impl_->unload();
        return false;
    }
    impl_->weight_bytes = total_gpu;
    for (const auto& item : uploads) {
        if (!check_cuda(cudaMemcpy(impl_->d_weights + item.gpu_off, item.data.data(), item.data.size(), cudaMemcpyHostToDevice),
                        "Qwen21VaeEncoder upload weight", err_out)) {
            impl_->unload();
            return false;
        }
    }

    auto bind_conv = [&](Conv2dWeights& cw, const ConvOff& co) {
        cw.d_w = reinterpret_cast<const __nv_bfloat16*>(impl_->d_weights + co.w);
        cw.d_b = reinterpret_cast<const float*>(impl_->d_weights + co.b);
    };
    auto bind_res = [&](ResBlockWeights& rb, const ResOff& ro) {
        rb.d_norm1 = reinterpret_cast<const float*>(impl_->d_weights + ro.n1);
        rb.d_norm2 = reinterpret_cast<const float*>(impl_->d_weights + ro.n2);
        bind_conv(rb.conv1, ro.c1);
        bind_conv(rb.conv2, ro.c2);
        if (rb.has_shortcut) bind_conv(rb.shortcut, ro.sc);
    };

    bind_conv(impl_->conv_in, o_cin);
    for (int d = 0; d < 5; ++d) {
        for (int r = 0; r < 2; ++r) bind_res(impl_->down_blocks[d].resnets[r], o_down[d].res[r]);
        if (impl_->down_blocks[d].down_flag) bind_conv(impl_->down_blocks[d].downsample_conv, o_down[d].down);
    }
    bind_res(impl_->mid_res0, o_mid0);
    impl_->mid_attn.d_norm = reinterpret_cast<const float*>(impl_->d_weights + o_attn_n);
    bind_conv(impl_->mid_attn.to_qkv, o_attn_qkv);
    bind_conv(impl_->mid_attn.proj, o_attn_proj);
    bind_res(impl_->mid_res1, o_mid1);
    impl_->d_norm_out = reinterpret_cast<const float*>(impl_->d_weights + o_norm_out);
    bind_conv(impl_->conv_out, o_cout);
    bind_conv(impl_->quant_conv, o_qconv);

    if (!check_cublas(cublasCreate(&impl_->cublas), "Qwen21VaeEncoder cublasCreate", err_out)) {
        impl_->unload();
        return false;
    }

    impl_->loaded = true;
    return true;
}

bool Qwen21VaeEncoder::encode_rgba_u8(
    const uint8_t* h_rgba_u8,
    int width,
    int height,
    std::vector<float>& latent_nchw_out,
    bool apply_norm,
    Qwen21VaeEncodeStats* stats_out,
    std::string* err_out) {
    if (!impl_->loaded) {
        if (err_out) *err_out = "Qwen21VaeEncoder is not loaded";
        return false;
    }
    if ((width % kSpatialScale) != 0 || (height % kSpatialScale) != 0) {
        if (err_out) *err_out = "Qwen21VaeEncoder requires width and height divisible by 16";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int h_lat = height / kSpatialScale;
    const int w_lat = width / kSpatialScale;

    // Peak activation size across stages:
    //   Stage 0: H*W*96
    //   Stage 1: (H/2)*(W/2)*192 = H*W*48
    //   Stage 2: (H/4)*(W/4)*384 = H*W*24
    //   Stage 3: (H/8)*(W/8)*768 = H*W*12
    //   Mid attn qkv: (H/16)*(W/16)*2304 = H*W*9
    const size_t max_elems = std::max(
        static_cast<size_t>(height) * width * 96ULL,
        static_cast<size_t>(h_lat) * w_lat * 2304ULL);

    uint8_t* d_rgba_u8 = nullptr;
    __nv_bfloat16* d_buf_a = nullptr;
    __nv_bfloat16* d_buf_b = nullptr;
    __nv_bfloat16* d_tmp1 = nullptr;
    __nv_bfloat16* d_tmp2 = nullptr;
    __nv_bfloat16* d_xcopy = nullptr;
    float* d_lat_out = nullptr;

    auto cleanup = [&]() {
        if (d_rgba_u8) cudaFree(d_rgba_u8);
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        if (d_tmp1) cudaFree(d_tmp1);
        if (d_tmp2) cudaFree(d_tmp2);
        if (d_xcopy) cudaFree(d_xcopy);
        if (d_lat_out) cudaFree(d_lat_out);
    };

    const size_t rgba_bytes = static_cast<size_t>(height) * width * 4ULL;
    const size_t lat_elems = static_cast<size_t>(h_lat) * w_lat * 64ULL;

    if (!check_cuda(cudaMalloc(&d_rgba_u8, rgba_bytes), "vae_enc rgba", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_a, max_elems * sizeof(__nv_bfloat16)), "vae_enc buf_a", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_b, max_elems * sizeof(__nv_bfloat16)), "vae_enc buf_b", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp1,  max_elems * sizeof(__nv_bfloat16)), "vae_enc tmp1", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp2,  max_elems * sizeof(__nv_bfloat16)), "vae_enc tmp2", err_out) ||
        !check_cuda(cudaMalloc(&d_xcopy, max_elems * sizeof(__nv_bfloat16)), "vae_enc xcopy", err_out) ||
        !check_cuda(cudaMalloc(&d_lat_out, lat_elems * sizeof(float)), "vae_enc lat_out", err_out)) {
        cleanup();
        return false;
    }

    cudaStream_t stream = nullptr;
    cudaMemcpy(d_rgba_u8, h_rgba_u8, rgba_bytes, cudaMemcpyHostToDevice);
    q21_vae_rgba_u8_to_nhwc_bf16_kernel<<<static_cast<int>((rgba_bytes + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_rgba_u8, d_buf_b, rgba_bytes);

    // 1. conv_in: [H, W, 4] -> [H, W, 96]
    if (!impl_->run_conv3x3(impl_->conv_in, d_buf_b, d_buf_a, nullptr, height, width, stream, err_out)) {
        cleanup();
        return false;
    }

    // 2. Five DownBlocks (0..3 with 2x downsample + AvgDown3D shortcut, 4 with identity shortcut)
    int cur_h = height, cur_w = width;
    for (int d = 0; d < 5; ++d) {
        const auto& db = impl_->down_blocks[d];
        cudaMemcpyAsync(d_xcopy, d_buf_a,
                        static_cast<size_t>(cur_h) * cur_w * db.in_c * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);

        for (int r = 0; r < 2; ++r) {
            if (!impl_->run_resblock(db.resnets[r], d_buf_a, d_buf_b, d_tmp1, d_tmp2, cur_h, cur_w, stream, err_out)) {
                cleanup();
                return false;
            }
            std::swap(d_buf_a, d_buf_b);
        }

        const int next_h = db.down_flag ? (cur_h / 2) : cur_h;
        const int next_w = db.down_flag ? (cur_w / 2) : cur_w;
        if (db.down_flag) {
            if (!impl_->run_conv3x3_stride2(db.downsample_conv, d_buf_a, d_buf_b, cur_h, cur_w, stream, err_out)) {
                cleanup();
                return false;
            }
            std::swap(d_buf_a, d_buf_b);
        }

        const size_t out_elems = static_cast<size_t>(next_h) * next_w * db.out_c;
        q21_vae_avg_down_add_kernel<<<static_cast<int>((out_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_xcopy, d_buf_a, cur_h, cur_w, db.in_c, db.out_c, db.factor_t, db.down_flag ? 2 : 1);
        cur_h = next_h;
        cur_w = next_w;
    }

    // 3. Mid block: res0 -> attn (768) -> res1
    if (!impl_->run_resblock(impl_->mid_res0, d_buf_a, d_buf_b, d_tmp1, d_tmp2, cur_h, cur_w, stream, err_out)) {
        cleanup();
        return false;
    }
    {
        const int N = cur_h * cur_w;
        q21_vae_rmsnorm_nhwc_kernel<false><<<N, 256, 0, stream>>>(d_buf_b, d_tmp1, impl_->mid_attn.d_norm, 768);
        if (!impl_->run_conv1x1(impl_->mid_attn.to_qkv, d_tmp1, d_tmp2, nullptr, N, stream, err_out)) {
            cleanup();
            return false;
        }
        const size_t smem_bytes = (768ULL + 8ULL) * sizeof(float);
        q21_vae_mid_attn_kernel<<<N, 256, smem_bytes, stream>>>(
            d_tmp2, d_tmp1, N, 768, 1.0f / std::sqrt(768.0f));
        if (!impl_->run_conv1x1(impl_->mid_attn.proj, d_tmp1, d_buf_a, d_buf_b, N, stream, err_out)) {
            cleanup();
            return false;
        }
    }
    if (!impl_->run_resblock(impl_->mid_res1, d_buf_a, d_buf_b, d_tmp1, d_tmp2, cur_h, cur_w, stream, err_out)) {
        cleanup();
        return false;
    }

    // 4. Head: norm_out + SiLU -> conv_out (768 -> 128) -> quant_conv (128 -> 128) -> extract mean [64] + norm
    const int N_lat = cur_h * cur_w;
    q21_vae_rmsnorm_nhwc_kernel<true><<<N_lat, 256, 0, stream>>>(d_buf_b, d_tmp1, impl_->d_norm_out, 768);
    if (!impl_->run_conv3x3(impl_->conv_out, d_tmp1, d_buf_a, nullptr, cur_h, cur_w, stream, err_out) ||
        !impl_->run_conv1x1(impl_->quant_conv, d_buf_a, d_buf_b, nullptr, N_lat, stream, err_out)) {
        cleanup();
        return false;
    }

    q21_vae_norm_nhwc128_to_nchw64_kernel<<<static_cast<int>((lat_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_buf_b, d_lat_out, cur_h, cur_w, apply_norm);

    latent_nchw_out.resize(lat_elems);
    if (!check_cuda(cudaMemcpy(latent_nchw_out.data(), d_lat_out, lat_elems * sizeof(float), cudaMemcpyDeviceToHost),
                    "download encoded latent", err_out)) {
        cleanup();
        return false;
    }

    cleanup();
    const auto t1 = std::chrono::steady_clock::now();
    if (stats_out) {
        stats_out->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_out->weight_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

} // namespace fk
