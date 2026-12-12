#include "fk/qwen_vae.h"

#include "fk/png_writer.h"
#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fk {
namespace {

constexpr size_t kAlignBytes = 256;
constexpr size_t kIm2ColBudgetBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB cap for row-chunked im2col
constexpr int kHeadOutPadded = 8;                                // Pad head.2 C_out=3 -> 8 for 16B Tensor Core alignment
constexpr int kAttnBq = 1024;
constexpr int kAttnBk = 1024;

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

// -----------------------------------------------------------------------------
// CUDA Kernels
// -----------------------------------------------------------------------------

template <typename SrcT>
__device__ __forceinline__ float load_as_f32(const SrcT* ptr, size_t idx);

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* ptr, size_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, size_t idx) {
    return __bfloat162float(ptr[idx]);
}

// Convert NCHW [16, H, W] -> NHWC [H, W, 16] BF16 with per-channel latent denormalization.
template <typename SrcT>
__global__ void latent_denorm_nchw_to_nhwc_kernel(
    const SrcT* __restrict__ src_nchw,
    __nv_bfloat16* __restrict__ dst_nhwc,
    int h,
    int w,
    bool apply_denorm) {
    constexpr float kMean[16] = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f,
        -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f,
        -0.1922f, -0.9497f,  0.2503f, -0.2921f
    };
    constexpr float kStd[16] = {
         2.8184f,  1.4541f,  2.3275f,  2.6558f,
         1.2196f,  1.7708f,  2.6052f,  2.0743f,
         3.2687f,  2.1526f,  2.8652f,  1.5579f,
         1.6382f,  1.1253f,  2.8251f,  1.9160f
    };

    const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t total = hw * 16ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx & 15ULL);
    const size_t pix = idx >> 4;
    float v = load_as_f32<SrcT>(src_nchw, static_cast<size_t>(c) * hw + pix);
    if (apply_denorm) {
        v = v * kStd[c] + kMean[c];
    }
    dst_nhwc[idx] = __float2bfloat16(v);
}

// Warp-per-pixel NHWC RMSNorm (+ optional SiLU). Supports C in {96, 192, 384} (any multiple of 32 <= 384).
// Safe for in-place (dst == src) because all input values are cached in registers before writing.
template <bool ApplySiLU>
__global__ void rmsnorm_nhwc_kernel(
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

// Vectorized 128-bit NHWC im2col for 3x3 conv (pad=1), with optional fused 2x nearest-neighbor upsample.
// C must be a multiple of 8 (guaranteed: 16, 96, 192, 384).
__global__ void im2col_nhwc_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int h_in,
    int w_in,
    int C,
    int h_out,
    int w_out,
    int h_start,
    int out_rows,
    bool upsample2x) {
    const int c_vec_dim = C >> 3; // 8 BF16 elements per uint4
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
    const int yh = oh + kh - 1;
    const int xw = ow + kw - 1;

    uint4* col_v = reinterpret_cast<uint4*>(col);
    if (yh < 0 || yh >= h_out || xw < 0 || xw >= w_out) {
        col_v[idx] = make_uint4(0U, 0U, 0U, 0U);
        return;
    }

    const int ih = upsample2x ? (yh >> 1) : yh;
    const int iw = upsample2x ? (xw >> 1) : xw;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    const size_t src_idx =
        (static_cast<size_t>(ih) * static_cast<size_t>(w_in) + static_cast<size_t>(iw)) *
            static_cast<size_t>(c_vec_dim) +
        static_cast<size_t>(c_vec);
    col_v[idx] = src_v[src_idx];
}

// Add FP32 bias vector [C] to BF16 tensor [S, C] in-place.
__global__ void add_bias_nhwc_kernel(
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

// Online softmax update for a [bq, bk] score tile in FP32 -> [bq, bk] probabilities in BF16.
__global__ void online_softmax_update_kernel(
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

    // 1. Find block row max
    float local_max = -1e30f;
    for (int j = tid; j < bk; j += blockDim.x) {
        local_max = fmaxf(local_max, s_row[j]);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, mask));
    }
    if (lane == 0) s_reduce[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < num_warps) ? s_reduce[lane] : -1e30f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, mask));
        }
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

    // 2. Compute exp(S - new_max), store P_blk in BF16, and reduce row sum
    const float new_max = s_new_max;
    float local_sum = 0.0f;
    for (int j = tid; j < bk; j += blockDim.x) {
        const float p = expf(s_row[j] - new_max);
        p_row[j] = __float2bfloat16(p);
        local_sum += p;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFU, local_sum, mask);
    }
    if (lane == 0) s_reduce[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < num_warps) ? s_reduce[lane] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFU, val, mask);
        }
        if (lane == 0) {
            row_sum[row] = is_first_block ? val : (row_sum[row] * s_alpha + val);
        }
    }
}

__global__ void rescale_rows_f32_kernel(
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

__global__ void finalize_attn_out_kernel(
    const float* __restrict__ O_acc,
    const float* __restrict__ row_sum,
    __nv_bfloat16* __restrict__ out,
    int bq,
    int C) {
    const size_t total = static_cast<size_t>(bq) * static_cast<size_t>(C);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<size_t>(C));
    const float inv_sum = 1.0f / fmaxf(row_sum[row], 1e-12f);
    out[idx] = __float2bfloat16(O_acc[idx] * inv_sum);
}

// Extract a 2D latent tile [th, tw, C] from [H, W, C] (C multiple of 8).
__global__ void extract_tile_nhwc_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H,
    int W,
    int C,
    int y0,
    int x0,
    int th,
    int tw) {
    const int c_vec_dim = C >> 3;
    const size_t total_vecs =
        static_cast<size_t>(th) * static_cast<size_t>(tw) * static_cast<size_t>(c_vec_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const int c_vec = static_cast<int>(idx % static_cast<size_t>(c_vec_dim));
    const size_t pix = idx / static_cast<size_t>(c_vec_dim);
    const int lx = static_cast<int>(pix % static_cast<size_t>(tw));
    const int ly = static_cast<int>(pix / static_cast<size_t>(tw));

    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    const size_t src_idx =
        (static_cast<size_t>(y0 + ly) * static_cast<size_t>(W) + static_cast<size_t>(x0 + lx)) *
            static_cast<size_t>(c_vec_dim) +
        static_cast<size_t>(c_vec);
    dst_v[idx] = src_v[src_idx];
}

// Copy single-tile head output [H_img, W_img, 8] BF16 -> [H_img, W_img, 3] FP32.
__global__ void copy_head_rgb_kernel(
    const __nv_bfloat16* __restrict__ tile_rgb_pad8,
    float* __restrict__ rgb_out,
    size_t num_pixels) {
    const size_t pix = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;
    const __nv_bfloat16* s = tile_rgb_pad8 + pix * static_cast<size_t>(kHeadOutPadded);
    float* d = rgb_out + pix * 3ULL;
    d[0] = __bfloat162float(s[0]);
    d[1] = __bfloat162float(s[1]);
    d[2] = __bfloat162float(s[2]);
}

// Accumulate feathered tile RGB [th_img, tw_img, 8] BF16 into full [H_img, W_img, 3] FP32 + weight map.
__global__ void accumulate_tile_rgb_kernel(
    const __nv_bfloat16* __restrict__ tile_rgb_pad8,
    float* __restrict__ rgb_accum,
    float* __restrict__ weight_accum,
    int H_img,
    int W_img,
    int y0_img,
    int x0_img,
    int th_img,
    int tw_img,
    int ov_top,
    int ov_bottom,
    int ov_left,
    int ov_right) {
    const size_t total = static_cast<size_t>(th_img) * static_cast<size_t>(tw_img);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int lx = static_cast<int>(idx % static_cast<size_t>(tw_img));
    const int ly = static_cast<int>(idx / static_cast<size_t>(tw_img));

    float wy = 1.0f;
    if (ov_top > 0 && ly < ov_top) {
        wy *= (static_cast<float>(ly) + 0.5f) / static_cast<float>(ov_top);
    }
    if (ov_bottom > 0 && ly >= th_img - ov_bottom) {
        wy *= (static_cast<float>(th_img - 1 - ly) + 0.5f) / static_cast<float>(ov_bottom);
    }

    float wx = 1.0f;
    if (ov_left > 0 && lx < ov_left) {
        wx *= (static_cast<float>(lx) + 0.5f) / static_cast<float>(ov_left);
    }
    if (ov_right > 0 && lx >= tw_img - ov_right) {
        wx *= (static_cast<float>(tw_img - 1 - lx) + 0.5f) / static_cast<float>(ov_right);
    }

    const float w = wy * wx;
    const __nv_bfloat16* s = tile_rgb_pad8 + idx * static_cast<size_t>(kHeadOutPadded);
    const size_t dst_pix =
        static_cast<size_t>(y0_img + ly) * static_cast<size_t>(W_img) + static_cast<size_t>(x0_img + lx);

    rgb_accum[dst_pix * 3ULL + 0ULL] += __bfloat162float(s[0]) * w;
    rgb_accum[dst_pix * 3ULL + 1ULL] += __bfloat162float(s[1]) * w;
    rgb_accum[dst_pix * 3ULL + 2ULL] += __bfloat162float(s[2]) * w;
    weight_accum[dst_pix] += w;
}

__global__ void normalize_rgb_accum_kernel(
    float* __restrict__ rgb_accum,
    const float* __restrict__ weight_accum,
    size_t num_pixels) {
    const size_t pix = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pix >= num_pixels) return;
    const float inv_w = 1.0f / fmaxf(weight_accum[pix], 1e-12f);
    rgb_accum[pix * 3ULL + 0ULL] *= inv_w;
    rgb_accum[pix * 3ULL + 1ULL] *= inv_w;
    rgb_accum[pix * 3ULL + 2ULL] *= inv_w;
}

__global__ void rgb_f32_to_u8_kernel(
    const float* __restrict__ rgb_f32,
    uint8_t* __restrict__ rgb_u8,
    size_t num_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;
    float v = fminf(fmaxf(rgb_f32[idx], -1.0f), 1.0f) * 0.5f + 0.5f;
    int q = __float2int_rn(v * 255.0f);
    q = q < 0 ? 0 : (q > 255 ? 255 : q);
    rgb_u8[idx] = static_cast<uint8_t>(q);
}

// -----------------------------------------------------------------------------
// Weight Structures & Helpers
// -----------------------------------------------------------------------------

struct ConvWeights {
    __nv_bfloat16* weight = nullptr; // [C_out_padded, K] row-major BF16 (K = C_in or 9*C_in)
    float* bias = nullptr;           // [C_out_padded] FP32
    int c_in = 0;
    int c_out = 0;
    int c_out_padded = 0;
    bool is_3x3 = false;
};

struct ResBlockWeights {
    float* gamma0 = nullptr; // [C_in] FP32
    ConvWeights conv1;       // 3x3: C_in -> C_out
    float* gamma1 = nullptr; // [C_out] FP32
    ConvWeights conv2;       // 3x3: C_out -> C_out
    bool has_shortcut = false;
    ConvWeights shortcut;    // 1x1: C_in -> C_out (only upsamples.4)
};

struct AttnBlockWeights {
    float* norm_gamma = nullptr; // [384] FP32
    ConvWeights to_qkv;          // 1x1: 384 -> 1152
    ConvWeights proj;            // 1x1: 384 -> 384
};

struct UpsampleWeights {
    ConvWeights conv;            // 3x3: C_in -> C_out (resample.1)
};

struct HostWeightPoolBuilder {
    std::vector<uint8_t> blob;

    size_t append_bytes(const void* data, size_t nbytes) {
        const size_t off = align_up(blob.size());
        blob.resize(off + nbytes, 0);
        if (nbytes > 0 && data != nullptr) {
            std::memcpy(blob.data() + off, data, nbytes);
        }
        return off;
    }
};

struct TileInterval {
    int start = 0;
    int len = 0;
    int ov_prev = 0;
    int ov_next = 0;
};

std::vector<TileInterval> compute_tile_intervals(int total_len, int tile_size, int overlap) {
    std::vector<TileInterval> tiles;
    if (total_len <= tile_size || tile_size <= 0) {
        tiles.push_back({0, total_len, 0, 0});
        return tiles;
    }

    const int eff_overlap = std::clamp(overlap, 0, tile_size / 2);
    const int step = std::max(1, tile_size - eff_overlap);

    int s = 0;
    while (true) {
        const int len = std::min(tile_size, total_len - s);
        tiles.push_back({s, len, 0, 0});
        if (s + len >= total_len) break;
        s += step;
    }

    for (size_t i = 0; i < tiles.size(); ++i) {
        if (i > 0) {
            const int prev_end = tiles[i - 1].start + tiles[i - 1].len;
            tiles[i].ov_prev = std::max(0, prev_end - tiles[i].start);
        }
        if (i + 1 < tiles.size()) {
            const int curr_end = tiles[i].start + tiles[i].len;
            tiles[i].ov_next = std::max(0, curr_end - tiles[i + 1].start);
        }
    }
    return tiles;
}

} // namespace

// -----------------------------------------------------------------------------
// QwenImageVaeDecoder::Impl
// -----------------------------------------------------------------------------

struct QwenImageVaeDecoder::Impl {
    cublasHandle_t cublas = nullptr;
    uint8_t* d_weight_pool = nullptr;
    size_t weight_pool_bytes = 0;
    bool loaded = false;

    // Persistent reusable workspace to avoid repeated cudaMalloc/cudaFree across decodes
    uint8_t* d_workspace = nullptr;
    size_t workspace_capacity = 0;

    // Decoder layers
    ConvWeights conv2;
    ConvWeights dec_conv1;
    ResBlockWeights middle0;
    AttnBlockWeights middle1;
    ResBlockWeights middle2;

    // upsamples.0..2 (384 -> 384)
    ResBlockWeights up_res0[3];
    // upsamples.3 (2x up + 384 -> 192)
    UpsampleWeights up3;
    // upsamples.4 (192 -> 384 + shortcut), upsamples.5..6 (384 -> 384)
    ResBlockWeights up_res1[3];
    // upsamples.7 (2x up + 384 -> 192)
    UpsampleWeights up7;
    // upsamples.8..10 (192 -> 192)
    ResBlockWeights up_res2[3];
    // upsamples.11 (2x up + 192 -> 96)
    UpsampleWeights up11;
    // upsamples.12..14 (96 -> 96)
    ResBlockWeights up_res3[3];

    // head
    float* head_gamma = nullptr;
    ConvWeights head_conv; // 96 -> 3 (padded to 8)

    std::vector<QwenVaeGammaStats> gamma_stats;

    ~Impl() {
        unload();
        if (d_workspace) {
            cudaFree(d_workspace);
            d_workspace = nullptr;
            workspace_capacity = 0;
        }
        if (cublas) {
            cublasDestroy(cublas);
            cublas = nullptr;
        }
    }

    void unload() noexcept {
        if (d_weight_pool) {
            cudaFree(d_weight_pool);
            d_weight_pool = nullptr;
        }
        weight_pool_bytes = 0;
        loaded = false;
        gamma_stats.clear();
    }

    bool ensure_cublas(std::string* err_out) {
        if (cublas != nullptr) return true;
        cublasStatus_t st = cublasCreate(&cublas);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (err_out) *err_out = cublas_err_str(st, "cublasCreate");
            return false;
        }
        // Enable Tensor Core math mode
        cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
        return true;
    }

    bool ensure_workspace(size_t needed_bytes, std::string* err_out) {
        if (needed_bytes <= workspace_capacity && d_workspace != nullptr) {
            return true;
        }
        if (d_workspace != nullptr) {
            cudaFree(d_workspace);
            d_workspace = nullptr;
            workspace_capacity = 0;
        }
        cudaError_t err = cudaMalloc(&d_workspace, needed_bytes);
        if (err != cudaSuccess) {
            if (err_out) *err_out = cuda_err_str(err, "cudaMalloc(vae_workspace)");
            return false;
        }
        workspace_capacity = needed_bytes;
        return true;
    }

    // Weight loading helpers (records offset into HostWeightPoolBuilder, patched after single H2D copy)
    struct OffsetPatch {
        void** target_ptr;
        size_t offset;
    };

    bool load_gamma(
        const SafetensorsFile& sf,
        const std::string& name,
        int expected_c,
        HostWeightPoolBuilder& pool,
        std::vector<OffsetPatch>& patches,
        float** dst_ptr,
        std::string* err_out) {
        const TensorInfo* info = sf.find(name);
        if (!info) {
            if (err_out) *err_out = "Missing VAE tensor: " + name;
            return false;
        }
        if (info->dtype != DType::BF16 || info->numel() != expected_c) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Unexpected shape/dtype for " << name << " (expected BF16 numel=" << expected_c
                    << ", got " << dtype_name(info->dtype) << " numel=" << info->numel() << ")";
                *err_out = oss.str();
            }
            return false;
        }
        const auto* src = reinterpret_cast<const uint16_t*>(sf.data_ptr(*info));
        std::vector<float> gamma_f32(static_cast<size_t>(expected_c));
        float vmin = std::numeric_limits<float>::infinity();
        float vmax = -std::numeric_limits<float>::infinity();
        double vsum = 0.0;
        for (int i = 0; i < expected_c; ++i) {
            const float v = bf16_bits_to_f32(src[i]);
            gamma_f32[static_cast<size_t>(i)] = v;
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
            vsum += static_cast<double>(v);
        }
        gamma_stats.push_back({
            name,
            expected_c,
            vmin,
            vmax,
            static_cast<float>(vsum / static_cast<double>(expected_c))
        });

        const size_t off = pool.append_bytes(gamma_f32.data(), gamma_f32.size() * sizeof(float));
        patches.push_back({reinterpret_cast<void**>(dst_ptr), off});
        return true;
    }

    bool load_bias(
        const SafetensorsFile& sf,
        const std::string& name,
        int expected_c,
        int padded_c,
        HostWeightPoolBuilder& pool,
        std::vector<OffsetPatch>& patches,
        float** dst_ptr,
        std::string* err_out) {
        const TensorInfo* info = sf.find(name);
        if (!info) {
            if (err_out) *err_out = "Missing VAE tensor: " + name;
            return false;
        }
        if (info->dtype != DType::BF16 || info->numel() != expected_c) {
            if (err_out) *err_out = "Unexpected shape/dtype for bias: " + name;
            return false;
        }
        const auto* src = reinterpret_cast<const uint16_t*>(sf.data_ptr(*info));
        std::vector<float> bias_f32(static_cast<size_t>(padded_c), 0.0f);
        for (int i = 0; i < expected_c; ++i) {
            bias_f32[static_cast<size_t>(i)] = bf16_bits_to_f32(src[i]);
        }
        const size_t off = pool.append_bytes(bias_f32.data(), bias_f32.size() * sizeof(float));
        patches.push_back({reinterpret_cast<void**>(dst_ptr), off});
        return true;
    }

    bool load_conv1x1(
        const SafetensorsFile& sf,
        const std::string& prefix,
        int c_in,
        int c_out,
        HostWeightPoolBuilder& pool,
        std::vector<OffsetPatch>& patches,
        ConvWeights& out,
        std::string* err_out) {
        const std::string w_name = prefix + ".weight";
        const std::string b_name = prefix + ".bias";
        const TensorInfo* w_info = sf.find(w_name);
        if (!w_info) {
            if (err_out) *err_out = "Missing VAE tensor: " + w_name;
            return false;
        }
        const int64_t expected_numel = static_cast<int64_t>(c_out) * static_cast<int64_t>(c_in);
        if (w_info->dtype != DType::BF16 || w_info->numel() != expected_numel ||
            w_info->shape.size() < 4 || w_info->shape[0] != c_out || w_info->shape[1] != c_in) {
            if (err_out) *err_out = "Unexpected shape/dtype for 1x1 weight: " + w_name;
            return false;
        }

        // [C_out, C_in, 1, 1(, 1)] is already contiguous [C_out, C_in] row-major!
        const size_t off = pool.append_bytes(sf.data_ptr(*w_info), static_cast<size_t>(expected_numel) * 2U);
        patches.push_back({reinterpret_cast<void**>(&out.weight), off});
        out.c_in = c_in;
        out.c_out = c_out;
        out.c_out_padded = c_out;
        out.is_3x3 = false;

        return load_bias(sf, b_name, c_out, c_out, pool, patches, &out.bias, err_out);
    }

    // Load 3x3 conv: supports both 5D CausalConv3d [C_out, C_in, 3, 3, 3] (extracting kT=2)
    // and 4D Conv2d [C_out, C_in, 3, 3].
    // Repacks into [C_out_padded, 9 * C_in] where inner dim K = (kh * 3 + kw) * C_in + c_in.
    bool load_conv3x3(
        const SafetensorsFile& sf,
        const std::string& prefix,
        int c_in,
        int c_out,
        int c_out_padded,
        bool is_5d_causal,
        HostWeightPoolBuilder& pool,
        std::vector<OffsetPatch>& patches,
        ConvWeights& out,
        std::string* err_out) {
        const std::string w_name = prefix + ".weight";
        const std::string b_name = prefix + ".bias";
        const TensorInfo* w_info = sf.find(w_name);
        if (!w_info) {
            if (err_out) *err_out = "Missing VAE tensor: " + w_name;
            return false;
        }
        if (w_info->dtype != DType::BF16) {
            if (err_out) *err_out = "Expected BF16 weight: " + w_name;
            return false;
        }
        if (is_5d_causal) {
            if (w_info->shape.size() != 5 || w_info->shape[0] != c_out || w_info->shape[1] != c_in ||
                w_info->shape[2] != 3 || w_info->shape[3] != 3 || w_info->shape[4] != 3) {
                if (err_out) *err_out = "Unexpected 5D conv shape for: " + w_name;
                return false;
            }
        } else {
            if (w_info->shape.size() != 4 || w_info->shape[0] != c_out || w_info->shape[1] != c_in ||
                w_info->shape[2] != 3 || w_info->shape[3] != 3) {
                if (err_out) *err_out = "Unexpected 4D conv shape for: " + w_name;
                return false;
            }
        }

        const auto* src = reinterpret_cast<const uint16_t*>(sf.data_ptr(*w_info));
        const size_t K = static_cast<size_t>(c_in) * 9ULL;
        std::vector<uint16_t> packed(static_cast<size_t>(c_out_padded) * K, 0U);

        for (int co = 0; co < c_out; ++co) {
            uint16_t* dst_row = packed.data() + static_cast<size_t>(co) * K;
            for (int ci = 0; ci < c_in; ++ci) {
                for (int kh = 0; kh < 3; ++kh) {
                    for (int kw = 0; kw < 3; ++kw) {
                        size_t src_idx = 0;
                        if (is_5d_causal) {
                            // CausalConv3d for T=1: temporal window is [0, 0, x_0], so ONLY kT=2 contributes!
                            constexpr int kt = 2;
                            src_idx = ((((static_cast<size_t>(co) * static_cast<size_t>(c_in) +
                                          static_cast<size_t>(ci)) *
                                             3ULL +
                                         static_cast<size_t>(kt)) *
                                            3ULL +
                                        static_cast<size_t>(kh)) *
                                           3ULL +
                                       static_cast<size_t>(kw));
                        } else {
                            src_idx = (((static_cast<size_t>(co) * static_cast<size_t>(c_in) +
                                         static_cast<size_t>(ci)) *
                                            3ULL +
                                        static_cast<size_t>(kh)) *
                                           3ULL +
                                       static_cast<size_t>(kw));
                        }
                        const size_t dst_k = static_cast<size_t>(kh * 3 + kw) * static_cast<size_t>(c_in) +
                                             static_cast<size_t>(ci);
                        dst_row[dst_k] = src[src_idx];
                    }
                }
            }
        }

        const size_t off = pool.append_bytes(packed.data(), packed.size() * sizeof(uint16_t));
        patches.push_back({reinterpret_cast<void**>(&out.weight), off});
        out.c_in = c_in;
        out.c_out = c_out;
        out.c_out_padded = c_out_padded;
        out.is_3x3 = true;

        return load_bias(sf, b_name, c_out, c_out_padded, pool, patches, &out.bias, err_out);
    }

    bool load_resblock(
        const SafetensorsFile& sf,
        const std::string& prefix,
        int c_in,
        int c_out,
        bool has_shortcut,
        HostWeightPoolBuilder& pool,
        std::vector<OffsetPatch>& patches,
        ResBlockWeights& out,
        std::string* err_out) {
        out.has_shortcut = has_shortcut;
        if (!load_gamma(sf, prefix + ".residual.0.gamma", c_in, pool, patches, &out.gamma0, err_out)) return false;
        if (!load_conv3x3(sf, prefix + ".residual.2", c_in, c_out, c_out, true, pool, patches, out.conv1, err_out)) return false;
        if (!load_gamma(sf, prefix + ".residual.3.gamma", c_out, pool, patches, &out.gamma1, err_out)) return false;
        if (!load_conv3x3(sf, prefix + ".residual.6", c_out, c_out, c_out, true, pool, patches, out.conv2, err_out)) return false;
        if (has_shortcut) {
            if (!load_conv1x1(sf, prefix + ".shortcut", c_in, c_out, pool, patches, out.shortcut, err_out)) return false;
        }
        return true;
    }

    bool load(const std::string& path, std::string* err_out) {
        unload();
        if (!ensure_cublas(err_out)) return false;

        SafetensorsFile sf;
        if (!sf.open(path, err_out)) {
            return false;
        }

        HostWeightPoolBuilder pool;
        pool.blob.reserve(68ULL * 1024ULL * 1024ULL);
        std::vector<OffsetPatch> patches;
        patches.reserve(128);

        // conv2 & decoder.conv1
        if (!load_conv1x1(sf, "conv2", 16, 16, pool, patches, conv2, err_out)) return false;
        if (!load_conv3x3(sf, "decoder.conv1", 16, 384, 384, true, pool, patches, dec_conv1, err_out)) return false;

        // middle.0, middle.1, middle.2
        if (!load_resblock(sf, "decoder.middle.0", 384, 384, false, pool, patches, middle0, err_out)) return false;
        if (!load_gamma(sf, "decoder.middle.1.norm.gamma", 384, pool, patches, &middle1.norm_gamma, err_out)) return false;
        if (!load_conv1x1(sf, "decoder.middle.1.to_qkv", 384, 1152, pool, patches, middle1.to_qkv, err_out)) return false;
        if (!load_conv1x1(sf, "decoder.middle.1.proj", 384, 384, pool, patches, middle1.proj, err_out)) return false;
        if (!load_resblock(sf, "decoder.middle.2", 384, 384, false, pool, patches, middle2, err_out)) return false;

        // upsamples.0, 1, 2 (384 -> 384)
        for (int i = 0; i < 3; ++i) {
            if (!load_resblock(
                    sf, "decoder.upsamples." + std::to_string(i), 384, 384, false, pool, patches, up_res0[i], err_out))
                return false;
        }
        // upsamples.3 (2x nearest + 3x3 conv 384 -> 192, time_conv skipped for T=1)
        if (!load_conv3x3(sf, "decoder.upsamples.3.resample.1", 384, 192, 192, false, pool, patches, up3.conv, err_out))
            return false;

        // upsamples.4 (192 -> 384 + shortcut), upsamples.5, 6 (384 -> 384)
        if (!load_resblock(sf, "decoder.upsamples.4", 192, 384, true, pool, patches, up_res1[0], err_out)) return false;
        if (!load_resblock(sf, "decoder.upsamples.5", 384, 384, false, pool, patches, up_res1[1], err_out)) return false;
        if (!load_resblock(sf, "decoder.upsamples.6", 384, 384, false, pool, patches, up_res1[2], err_out)) return false;

        // upsamples.7 (2x nearest + 3x3 conv 384 -> 192, time_conv skipped for T=1)
        if (!load_conv3x3(sf, "decoder.upsamples.7.resample.1", 384, 192, 192, false, pool, patches, up7.conv, err_out))
            return false;

        // upsamples.8, 9, 10 (192 -> 192)
        for (int i = 0; i < 3; ++i) {
            if (!load_resblock(
                    sf,
                    "decoder.upsamples." + std::to_string(8 + i),
                    192,
                    192,
                    false,
                    pool,
                    patches,
                    up_res2[i],
                    err_out))
                return false;
        }

        // upsamples.11 (2x nearest + 3x3 conv 192 -> 96)
        if (!load_conv3x3(sf, "decoder.upsamples.11.resample.1", 192, 96, 96, false, pool, patches, up11.conv, err_out))
            return false;

        // upsamples.12, 13, 14 (96 -> 96)
        for (int i = 0; i < 3; ++i) {
            if (!load_resblock(
                    sf,
                    "decoder.upsamples." + std::to_string(12 + i),
                    96,
                    96,
                    false,
                    pool,
                    patches,
                    up_res3[i],
                    err_out))
                return false;
        }

        // head: RMSNorm(96) -> SiLU -> Conv3x3(96 -> 3, padded to 8)
        if (!load_gamma(sf, "decoder.head.0.gamma", 96, pool, patches, &head_gamma, err_out)) return false;
        if (!load_conv3x3(
                sf, "decoder.head.2", 96, 3, kHeadOutPadded, true, pool, patches, head_conv, err_out))
            return false;

        // Single contiguous device allocation + upload
        weight_pool_bytes = align_up(pool.blob.size());
        cudaError_t err = cudaMalloc(&d_weight_pool, weight_pool_bytes);
        if (err != cudaSuccess) {
            if (err_out) *err_out = cuda_err_str(err, "cudaMalloc(vae_weights)");
            weight_pool_bytes = 0;
            return false;
        }
        err = cudaMemcpy(d_weight_pool, pool.blob.data(), pool.blob.size(), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            if (err_out) *err_out = cuda_err_str(err, "cudaMemcpy(vae_weights)");
            unload();
            return false;
        }

        for (const auto& p : patches) {
            *p.target_ptr = d_weight_pool + p.offset;
        }
        loaded = true;
        return true;
    }

    // -------------------------------------------------------------------------
    // Core Operations (NHWC BF16)
    // -------------------------------------------------------------------------

    bool run_conv1x1(
        const __nv_bfloat16* src,
        __nv_bfloat16* dst,
        int num_pixels,
        const ConvWeights& conv,
        float beta,
        cudaStream_t stream,
        std::string* err_out) {
        const float alpha = 1.0f;
        // Row-major: dst[M, N] = src[M, K] @ W^T[K, N] + beta * dst[M, N]
        // Col-major: dst_cm[N, M] = W_cm^T[N, K] @ src_cm[K, M] + beta * dst_cm[N, M]
        const int M = num_pixels;
        const int N = conv.c_out_padded;
        const int K = conv.c_in;

        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            conv.weight,
            CUDA_R_16BF,
            K,
            src,
            CUDA_R_16BF,
            K,
            &beta,
            dst,
            CUDA_R_16BF,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (err_out) *err_out = cublas_err_str(st, "cublasGemmEx(conv1x1)");
            return false;
        }

        const size_t total = static_cast<size_t>(num_pixels) * static_cast<size_t>(N);
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1U) / threads);
        add_bias_nhwc_kernel<<<blocks, threads, 0, stream>>>(dst, conv.bias, static_cast<size_t>(num_pixels), N);
        return true;
    }

    // Row-chunked im2col + BF16 Tensor Core GEMM (supports optional fused 2x nearest upsample).
    // Requires src != dst.
    bool run_conv3x3(
        const __nv_bfloat16* src,
        __nv_bfloat16* dst,
        __nv_bfloat16* d_col,
        size_t col_capacity_bytes,
        int h_in,
        int w_in,
        const ConvWeights& conv,
        bool upsample2x,
        float beta,
        cudaStream_t stream,
        std::string* err_out) {
        const int h_out = upsample2x ? (h_in * 2) : h_in;
        const int w_out = upsample2x ? (w_in * 2) : w_in;
        const int K = conv.c_in * 9;
        const int N = conv.c_out_padded;
        const size_t bytes_per_row = static_cast<size_t>(w_out) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
        int chunk_rows = static_cast<int>(col_capacity_bytes / std::max<size_t>(1U, bytes_per_row));
        chunk_rows = std::clamp(chunk_rows, 1, h_out);

        const float alpha = 1.0f;
        const int c_vec_dim = conv.c_in >> 3;

        for (int h0 = 0; h0 < h_out; h0 += chunk_rows) {
            const int rows = std::min(chunk_rows, h_out - h0);
            const size_t total_vecs =
                static_cast<size_t>(rows) * static_cast<size_t>(w_out) * 9ULL * static_cast<size_t>(c_vec_dim);
            const int threads = 256;
            const int blocks = static_cast<int>((total_vecs + threads - 1U) / threads);

            im2col_nhwc_rows_kernel<<<blocks, threads, 0, stream>>>(
                src, d_col, h_in, w_in, conv.c_in, h_out, w_out, h0, rows, upsample2x);

            const int M = rows * w_out;
            __nv_bfloat16* dst_chunk = dst + static_cast<size_t>(h0) * static_cast<size_t>(w_out) * static_cast<size_t>(N);

            cublasStatus_t st = cublasGemmEx(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                N,
                M,
                K,
                &alpha,
                conv.weight,
                CUDA_R_16BF,
                K,
                d_col,
                CUDA_R_16BF,
                K,
                &beta,
                dst_chunk,
                CUDA_R_16BF,
                N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                if (err_out) *err_out = cublas_err_str(st, "cublasGemmEx(conv3x3)");
                return false;
            }
        }

        const size_t num_pixels = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);
        const size_t total = num_pixels * static_cast<size_t>(N);
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1U) / threads);
        add_bias_nhwc_kernel<<<blocks, threads, 0, stream>>>(dst, conv.bias, num_pixels, N);
        return true;
    }

    template <bool ApplySiLU>
    void run_rmsnorm(
        const __nv_bfloat16* src,
        __nv_bfloat16* dst,
        const float* gamma,
        int num_pixels,
        int C,
        cudaStream_t stream) {
        constexpr int kWarpsPerBlock = 4;
        const int threads = kWarpsPerBlock * 32;
        const int blocks = (num_pixels + kWarpsPerBlock - 1) / kWarpsPerBlock;
        rmsnorm_nhwc_kernel<ApplySiLU><<<blocks, threads, 0, stream>>>(src, dst, gamma, num_pixels, C);
    }

    // Executes ResBlock with input in buf_x; leaves output in buf_x (may swap buf_x and buf_h1 if shortcut).
    bool run_resblock(
        __nv_bfloat16*& buf_x,
        __nv_bfloat16*& buf_h1,
        __nv_bfloat16* buf_h2,
        __nv_bfloat16* d_col,
        size_t col_cap_bytes,
        int H,
        int W,
        const ResBlockWeights& blk,
        cudaStream_t stream,
        std::string* err_out) {
        const int S = H * W;
        const int c_in = blk.conv1.c_in;
        const int c_out = blk.conv1.c_out;

        // 1. RMSNorm + SiLU -> buf_h1
        run_rmsnorm<true>(buf_x, buf_h1, blk.gamma0, S, c_in, stream);

        // 2. Conv3x3(buf_h1 -> buf_h2)
        if (!run_conv3x3(buf_h1, buf_h2, d_col, col_cap_bytes, H, W, blk.conv1, false, 0.0f, stream, err_out)) {
            return false;
        }

        // 3. RMSNorm + SiLU in-place on buf_h2
        run_rmsnorm<true>(buf_h2, buf_h2, blk.gamma1, S, c_out, stream);

        // 4. Conv3x3 + Residual (+ Shortcut if C_in != C_out)
        if (!blk.has_shortcut) {
            // Fused residual accumulation via cuBLAS beta=1.0 directly into buf_x
            if (!run_conv3x3(buf_h2, buf_x, d_col, col_cap_bytes, H, W, blk.conv2, false, 1.0f, stream, err_out)) {
                return false;
            }
        } else {
            // buf_h1 = conv2(buf_h2) + b2
            if (!run_conv3x3(buf_h2, buf_h1, d_col, col_cap_bytes, H, W, blk.conv2, false, 0.0f, stream, err_out)) {
                return false;
            }
            // buf_h1 += shortcut(buf_x) + b_short
            if (!run_conv1x1(buf_x, buf_h1, S, blk.shortcut, 1.0f, stream, err_out)) {
                return false;
            }
            std::swap(buf_x, buf_h1);
        }
        return true;
    }

    // Tiled FlashAttention-style single-head spatial self-attention (C = 384) via cuBLAS + FP32 online softmax.
    // Peak scratch inside d_col: ~7.5 MiB regardless of spatial size S!
    bool run_attention_block(
        __nv_bfloat16* buf_x,
        __nv_bfloat16* buf_h1,
        __nv_bfloat16* buf_qkv,
        uint8_t* scratch_mem,
        int H,
        int W,
        const AttnBlockWeights& attn,
        cudaStream_t stream,
        std::string* err_out) {
        const int S = H * W;
        const int C = 384;
        const int ld_qkv = 3 * C; // 1152

        // 1. RMSNorm (NO SiLU) -> buf_h1
        run_rmsnorm<false>(buf_x, buf_h1, attn.norm_gamma, S, C, stream);

        // 2. to_qkv: [S, 384] -> [S, 1152] in buf_qkv
        if (!run_conv1x1(buf_h1, buf_qkv, S, attn.to_qkv, 0.0f, stream, err_out)) {
            return false;
        }

        // Carve tiled attention scratch from scratch_mem (d_col >= 16 MiB)
        size_t off = 0;
        float* d_S = reinterpret_cast<float*>(scratch_mem + off);
        off = align_up(off + static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(float));

        __nv_bfloat16* d_P = reinterpret_cast<__nv_bfloat16*>(scratch_mem + off);
        off = align_up(off + static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(__nv_bfloat16));

        float* d_O = reinterpret_cast<float*>(scratch_mem + off);
        off = align_up(off + static_cast<size_t>(kAttnBq) * static_cast<size_t>(C) * sizeof(float));

        float* d_row_max = reinterpret_cast<float*>(scratch_mem + off);
        off = align_up(off + static_cast<size_t>(kAttnBq) * sizeof(float));

        float* d_row_sum = reinterpret_cast<float*>(scratch_mem + off);
        off = align_up(off + static_cast<size_t>(kAttnBq) * sizeof(float));

        float* d_rescale = reinterpret_cast<float*>(scratch_mem + off);

        const __nv_bfloat16* d_Q = buf_qkv;
        const __nv_bfloat16* d_K = buf_qkv + C;
        const __nv_bfloat16* d_V = buf_qkv + 2 * C;

        const float scale = 1.0f / std::sqrt(static_cast<float>(C));
        const float one = 1.0f;
        const float zero = 0.0f;

        // 3. Tiled online-softmax attention -> writes [S, C] BF16 into buf_h1
        for (int q0 = 0; q0 < S; q0 += kAttnBq) {
            const int bq = std::min(kAttnBq, S - q0);

            for (int k0 = 0; k0 < S; k0 += kAttnBk) {
                const int bk = std::min(kAttnBk, S - k0);
                const bool is_first = (k0 == 0);

                // S_blk[bq, bk] = scale * Q_blk[bq, C] @ K_blk[bk, C]^T (FP32 output)
                cublasStatus_t st = cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    bk,
                    bq,
                    C,
                    &scale,
                    d_K + static_cast<size_t>(k0) * static_cast<size_t>(ld_qkv),
                    CUDA_R_16BF,
                    ld_qkv,
                    d_Q + static_cast<size_t>(q0) * static_cast<size_t>(ld_qkv),
                    CUDA_R_16BF,
                    ld_qkv,
                    &zero,
                    d_S,
                    CUDA_R_32F,
                    bk,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    if (err_out) *err_out = cublas_err_str(st, "cublasGemmEx(attn_qk)");
                    return false;
                }

                // Online softmax update: updates row_max, row_sum, rescale, and produces P_blk (BF16)
                online_softmax_update_kernel<<<bq, 256, 0, stream>>>(
                    d_S, d_P, d_row_max, d_row_sum, d_rescale, bq, bk, is_first);

                // Rescale running O_acc when k0 > 0
                if (!is_first) {
                    const size_t o_elems = static_cast<size_t>(bq) * static_cast<size_t>(C);
                    const int blocks = static_cast<int>((o_elems + 255ULL) / 256ULL);
                    rescale_rows_f32_kernel<<<blocks, 256, 0, stream>>>(d_O, d_rescale, bq, C);
                }

                // O_acc[bq, C] = P_blk[bq, bk] @ V_blk[bk, C] + (is_first ? 0 : 1) * O_acc
                const float beta_o = is_first ? 0.0f : 1.0f;
                st = cublasGemmEx(
                    cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    C,
                    bq,
                    bk,
                    &one,
                    d_V + static_cast<size_t>(k0) * static_cast<size_t>(ld_qkv),
                    CUDA_R_16BF,
                    ld_qkv,
                    d_P,
                    CUDA_R_16BF,
                    bk,
                    &beta_o,
                    d_O,
                    CUDA_R_32F,
                    C,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    if (err_out) *err_out = cublas_err_str(st, "cublasGemmEx(attn_pv)");
                    return false;
                }
            }

            // Finalize O_acc / row_sum -> BF16 in buf_h1[q0..q0+bq, :]
            const size_t o_elems = static_cast<size_t>(bq) * static_cast<size_t>(C);
            const int blocks = static_cast<int>((o_elems + 255ULL) / 256ULL);
            finalize_attn_out_kernel<<<blocks, 256, 0, stream>>>(
                d_O, d_row_sum, buf_h1 + static_cast<size_t>(q0) * static_cast<size_t>(C), bq, C);
        }

        // 4. proj(buf_h1) + residual buf_x -> buf_x (via beta=1.0)
        return run_conv1x1(buf_h1, buf_x, S, attn.proj, 1.0f, stream, err_out);
    }

    template <typename LatentT>
    bool decode_impl(
        const LatentT* d_latent_nchw,
        int h_lat,
        int w_lat,
        float* d_rgb_nhwc_out,
        const QwenVaeDecodeConfig& cfg,
        QwenVaeDecodeStats* stats_out,
        cudaStream_t stream,
        std::string* err_out) {
        if (!loaded) {
            if (err_out) *err_out = "QwenImageVaeDecoder::decode: weights not loaded";
            return false;
        }
        if (d_latent_nchw == nullptr || d_rgb_nhwc_out == nullptr || h_lat <= 0 || w_lat <= 0) {
            if (err_out) *err_out = "QwenImageVaeDecoder::decode: invalid arguments";
            return false;
        }

        cublasStatus_t st = cublasSetStream(cublas, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (err_out) *err_out = cublas_err_str(st, "cublasSetStream");
            return false;
        }

        const int h_img = h_lat * kSpatialScale;
        const int w_img = w_lat * kSpatialScale;
        const size_t s_lat = static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
        const size_t s_img = static_cast<size_t>(h_img) * static_cast<size_t>(w_img);

        // Compute tiling plan for upsamples.0..14 + head
        std::vector<TileInterval> tiles_y;
        std::vector<TileInterval> tiles_x;
        if (cfg.enable_tiling && (h_lat > cfg.tile_size || w_lat > cfg.tile_size)) {
            tiles_y = compute_tile_intervals(h_lat, cfg.tile_size, cfg.tile_overlap);
            tiles_x = compute_tile_intervals(w_lat, cfg.tile_size, cfg.tile_overlap);
        } else {
            tiles_y.push_back({0, h_lat, 0, 0});
            tiles_x.push_back({0, w_lat, 0, 0});
        }
        const bool is_tiled = (tiles_y.size() > 1 || tiles_x.size() > 1);

        int max_th = 0;
        for (const auto& t : tiles_y) max_th = std::max(max_th, t.len);
        int max_tw = 0;
        for (const auto& t : tiles_x) max_tw = std::max(max_tw, t.len);
        const size_t max_tile_lat_pix = static_cast<size_t>(max_th) * static_cast<size_t>(max_tw);

        // Compute exact workspace layout
        // Max tile activation size occurs at 8x scale with 96 channels (64 * th * tw * 96 = 6144 * th * tw)
        // and at 4x scale with 192 channels (16 * th * tw * 192 = 3072 * th * tw)
        // and at 2x scale with 384 channels (4 * th * tw * 384 = 1536 * th * tw).
        const size_t tile_act_elems = max_tile_lat_pix * 6144ULL;
        const size_t mid_act_elems = s_lat * 384ULL;
        const size_t mid_qkv_elems = s_lat * 1152ULL;

        const size_t buf_x_bytes = align_up(std::max(tile_act_elems, mid_act_elems) * sizeof(__nv_bfloat16));
        const size_t buf_h1_bytes = align_up(std::max(tile_act_elems, mid_act_elems) * sizeof(__nv_bfloat16));
        const size_t buf_h2_bytes = align_up(std::max(tile_act_elems, mid_qkv_elems) * sizeof(__nv_bfloat16));

        // im2col / attention scratch buffer (at least 16 MiB for attention scratch, capped at 64 MiB)
        const size_t min_attn_scratch =
            align_up(static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(float)) +
            align_up(static_cast<size_t>(kAttnBq) * static_cast<size_t>(kAttnBk) * sizeof(__nv_bfloat16)) +
            align_up(static_cast<size_t>(kAttnBq) * 384ULL * sizeof(float)) +
            align_up(static_cast<size_t>(kAttnBq) * sizeof(float)) * 3ULL;
        const size_t col_bytes = align_up(std::max(kIm2ColBudgetBytes, min_attn_scratch));

        const size_t mid_out_bytes = is_tiled ? align_up(mid_act_elems * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t weight_accum_bytes = is_tiled ? align_up(s_img * sizeof(float)) : 0ULL;

        const size_t total_ws_bytes =
            buf_x_bytes + buf_h1_bytes + buf_h2_bytes + col_bytes + mid_out_bytes + weight_accum_bytes;
        if (!ensure_workspace(total_ws_bytes, err_out)) {
            return false;
        }

        // Carve workspace pointers
        size_t off = 0;
        auto* buf_x = reinterpret_cast<__nv_bfloat16*>(d_workspace + off);
        off += buf_x_bytes;
        auto* buf_h1 = reinterpret_cast<__nv_bfloat16*>(d_workspace + off);
        off += buf_h1_bytes;
        auto* buf_h2 = reinterpret_cast<__nv_bfloat16*>(d_workspace + off);
        off += buf_h2_bytes;
        auto* d_col = reinterpret_cast<__nv_bfloat16*>(d_workspace + off);
        off += col_bytes;
        auto* d_mid_out = is_tiled ? reinterpret_cast<__nv_bfloat16*>(d_workspace + off) : nullptr;
        off += mid_out_bytes;
        auto* d_weight_accum = is_tiled ? reinterpret_cast<float*>(d_workspace + off) : nullptr;

        cudaEvent_t ev_start = nullptr, ev_mid = nullptr, ev_end = nullptr;
        if (stats_out) {
            cudaEventCreate(&ev_start);
            cudaEventCreate(&ev_mid);
            cudaEventCreate(&ev_end);
            cudaEventRecord(ev_start, stream);
        }

        // ---------------------------------------------------------------------
        // Stage 1: Denorm + conv2 + decoder.conv1 + decoder.middle.0..2 (full latent)
        // ---------------------------------------------------------------------
        {
            const size_t total_lat_elems = s_lat * 16ULL;
            const int threads = 256;
            const int blocks = static_cast<int>((total_lat_elems + threads - 1ULL) / threads);
            latent_denorm_nchw_to_nhwc_kernel<LatentT><<<blocks, threads, 0, stream>>>(
                d_latent_nchw, buf_h1, h_lat, w_lat, cfg.apply_denorm);

            // conv2: 1x1 (16 -> 16), buf_h1 -> buf_h2
            if (!run_conv1x1(buf_h1, buf_h2, static_cast<int>(s_lat), conv2, 0.0f, stream, err_out)) {
                return false;
            }
            // decoder.conv1: 3x3 (16 -> 384), buf_h2 -> buf_x
            if (!run_conv3x3(buf_h2, buf_x, d_col, col_bytes, h_lat, w_lat, dec_conv1, false, 0.0f, stream, err_out)) {
                return false;
            }
            // middle.0: ResBlock(384 -> 384)
            if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, h_lat, w_lat, middle0, stream, err_out)) {
                return false;
            }
            // middle.1: AttentionBlock(384)
            if (!run_attention_block(
                    buf_x, buf_h1, buf_h2, reinterpret_cast<uint8_t*>(d_col), h_lat, w_lat, middle1, stream, err_out)) {
                return false;
            }
            // middle.2: ResBlock(384 -> 384)
            if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, h_lat, w_lat, middle2, stream, err_out)) {
                return false;
            }

            if (is_tiled) {
                // Save middle output for tile extraction, and zero output + weight accumulators.
                cudaError_t err = cudaMemcpyAsync(
                    d_mid_out, buf_x, mid_act_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
                if (err != cudaSuccess) {
                    if (err_out) *err_out = cuda_err_str(err, "cudaMemcpyAsync(mid_out)");
                    return false;
                }
                cudaMemsetAsync(d_rgb_nhwc_out, 0, s_img * 3ULL * sizeof(float), stream);
                cudaMemsetAsync(d_weight_accum, 0, s_img * sizeof(float), stream);
            }
        }

        if (stats_out) {
            cudaEventRecord(ev_mid, stream);
        }

        // ---------------------------------------------------------------------
        // Stage 2: Tiled (or single-pass) upsamples.0..14 + head
        // ---------------------------------------------------------------------
        for (const auto& ty : tiles_y) {
            for (const auto& tx : tiles_x) {
                int cur_h = ty.len;
                int cur_w = tx.len;

                if (is_tiled) {
                    const size_t vecs = static_cast<size_t>(cur_h) * static_cast<size_t>(cur_w) * (384ULL >> 3);
                    const int blocks = static_cast<int>((vecs + 255ULL) / 256ULL);
                    extract_tile_nhwc_kernel<<<blocks, 256, 0, stream>>>(
                        d_mid_out, buf_x, h_lat, w_lat, 384, ty.start, tx.start, cur_h, cur_w);
                }

                // upsamples.0, 1, 2: ResBlock(384 -> 384) at 1x scale
                for (int i = 0; i < 3; ++i) {
                    if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, cur_h, cur_w, up_res0[i], stream, err_out))
                        return false;
                }

                // upsamples.3: Fused 2x nearest upsample + Conv3x3(384 -> 192) -> 2x scale
                if (!run_conv3x3(buf_x, buf_h1, d_col, col_bytes, cur_h, cur_w, up3.conv, true, 0.0f, stream, err_out))
                    return false;
                std::swap(buf_x, buf_h1);
                cur_h *= 2;
                cur_w *= 2;

                // upsamples.4 (192->384 + shortcut), 5, 6 (384->384) at 2x scale
                for (int i = 0; i < 3; ++i) {
                    if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, cur_h, cur_w, up_res1[i], stream, err_out))
                        return false;
                }

                // upsamples.7: Fused 2x nearest upsample + Conv3x3(384 -> 192) -> 4x scale
                if (!run_conv3x3(buf_x, buf_h1, d_col, col_bytes, cur_h, cur_w, up7.conv, true, 0.0f, stream, err_out))
                    return false;
                std::swap(buf_x, buf_h1);
                cur_h *= 2;
                cur_w *= 2;

                // upsamples.8, 9, 10: ResBlock(192 -> 192) at 4x scale
                for (int i = 0; i < 3; ++i) {
                    if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, cur_h, cur_w, up_res2[i], stream, err_out))
                        return false;
                }

                // upsamples.11: Fused 2x nearest upsample + Conv3x3(192 -> 96) -> 8x scale
                if (!run_conv3x3(buf_x, buf_h1, d_col, col_bytes, cur_h, cur_w, up11.conv, true, 0.0f, stream, err_out))
                    return false;
                std::swap(buf_x, buf_h1);
                cur_h *= 2;
                cur_w *= 2;

                // upsamples.12, 13, 14: ResBlock(96 -> 96) at 8x scale
                for (int i = 0; i < 3; ++i) {
                    if (!run_resblock(buf_x, buf_h1, buf_h2, d_col, col_bytes, cur_h, cur_w, up_res3[i], stream, err_out))
                        return false;
                }

                // decoder.head: RMSNorm(96) -> SiLU -> Conv3x3(96 -> 3, padded to 8)
                const int tile_img_pix = cur_h * cur_w;
                run_rmsnorm<true>(buf_x, buf_h1, head_gamma, tile_img_pix, 96, stream);
                if (!run_conv3x3(buf_h1, buf_h2, d_col, col_bytes, cur_h, cur_w, head_conv, false, 0.0f, stream, err_out))
                    return false;

                // Write or feathered-accumulate into full output RGB buffer
                const int blocks = static_cast<int>((static_cast<size_t>(tile_img_pix) + 255ULL) / 256ULL);
                if (!is_tiled) {
                    copy_head_rgb_kernel<<<blocks, 256, 0, stream>>>(buf_h2, d_rgb_nhwc_out, static_cast<size_t>(tile_img_pix));
                } else {
                    accumulate_tile_rgb_kernel<<<blocks, 256, 0, stream>>>(
                        buf_h2,
                        d_rgb_nhwc_out,
                        d_weight_accum,
                        h_img,
                        w_img,
                        ty.start * kSpatialScale,
                        tx.start * kSpatialScale,
                        cur_h,
                        cur_w,
                        ty.ov_prev * kSpatialScale,
                        ty.ov_next * kSpatialScale,
                        tx.ov_prev * kSpatialScale,
                        tx.ov_next * kSpatialScale);
                }
            }
        }

        if (is_tiled) {
            const int blocks = static_cast<int>((s_img + 255ULL) / 256ULL);
            normalize_rgb_accum_kernel<<<blocks, 256, 0, stream>>>(d_rgb_nhwc_out, d_weight_accum, s_img);
        }

        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) {
            if (err_out) *err_out = cuda_err_str(launch_err, "VAE decode kernel launch");
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_mid) cudaEventDestroy(ev_mid);
            if (ev_end) cudaEventDestroy(ev_end);
            return false;
        }

        if (stats_out) {
            cudaEventRecord(ev_end, stream);
            cudaEventSynchronize(ev_end);
            cudaEventElapsedTime(&stats_out->middle_ms, ev_start, ev_mid);
            cudaEventElapsedTime(&stats_out->upsample_ms, ev_mid, ev_end);
            cudaEventElapsedTime(&stats_out->total_ms, ev_start, ev_end);
            stats_out->num_tiles_y = static_cast<int>(tiles_y.size());
            stats_out->num_tiles_x = static_cast<int>(tiles_x.size());
            stats_out->weight_vram_bytes = weight_pool_bytes;
            stats_out->workspace_vram_bytes = total_ws_bytes;
            stats_out->peak_vram_bytes =
                weight_pool_bytes + total_ws_bytes + s_img * 3ULL * sizeof(float) + s_lat * 16ULL * sizeof(LatentT);
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_mid);
            cudaEventDestroy(ev_end);
        }

        return true;
    }
};

// -----------------------------------------------------------------------------
// QwenImageVaeDecoder Public Wrapper
// -----------------------------------------------------------------------------

QwenImageVaeDecoder::QwenImageVaeDecoder() : impl_(new Impl()) {}

QwenImageVaeDecoder::~QwenImageVaeDecoder() {
    delete impl_;
    impl_ = nullptr;
}

bool QwenImageVaeDecoder::load(const std::string& safetensors_path, std::string* err_out) {
    return impl_->load(safetensors_path, err_out);
}

void QwenImageVaeDecoder::unload() noexcept {
    impl_->unload();
}

bool QwenImageVaeDecoder::is_loaded() const noexcept {
    return impl_->loaded;
}

size_t QwenImageVaeDecoder::weight_vram_bytes() const noexcept {
    return impl_->weight_pool_bytes;
}

const std::vector<QwenVaeGammaStats>& QwenImageVaeDecoder::gamma_stats() const noexcept {
    return impl_->gamma_stats;
}

bool QwenImageVaeDecoder::decode_to_device_rgb_f32(
    const float* d_latent_nchw,
    int h_lat,
    int w_lat,
    float* d_rgb_nhwc_out,
    const QwenVaeDecodeConfig& cfg,
    QwenVaeDecodeStats* stats_out,
    cudaStream_t stream,
    std::string* err_out) {
    return impl_->decode_impl<float>(d_latent_nchw, h_lat, w_lat, d_rgb_nhwc_out, cfg, stats_out, stream, err_out);
}

bool QwenImageVaeDecoder::decode_bf16_to_device_rgb_f32(
    const __nv_bfloat16* d_latent_nchw,
    int h_lat,
    int w_lat,
    float* d_rgb_nhwc_out,
    const QwenVaeDecodeConfig& cfg,
    QwenVaeDecodeStats* stats_out,
    cudaStream_t stream,
    std::string* err_out) {
    return impl_->decode_impl<__nv_bfloat16>(
        d_latent_nchw, h_lat, w_lat, d_rgb_nhwc_out, cfg, stats_out, stream, err_out);
}

bool QwenImageVaeDecoder::decode_to_rgb_u8(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    std::vector<uint8_t>& rgb_u8_out,
    const QwenVaeDecodeConfig& cfg,
    QwenVaeDecodeStats* stats_out,
    std::string* err_out) {
    if (!h_latent_nchw || h_lat <= 0 || w_lat <= 0) {
        if (err_out) *err_out = "decode_to_rgb_u8: invalid arguments";
        return false;
    }

    const size_t lat_elems = static_cast<size_t>(kLatentChannels) * static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
    const size_t img_elems = static_cast<size_t>(h_lat * kSpatialScale) * static_cast<size_t>(w_lat * kSpatialScale) * 3ULL;

    float* d_lat = nullptr;
    float* d_rgb_f32 = nullptr;
    uint8_t* d_rgb_u8 = nullptr;

    auto cleanup = [&]() {
        if (d_lat) cudaFree(d_lat);
        if (d_rgb_f32) cudaFree(d_rgb_f32);
        if (d_rgb_u8) cudaFree(d_rgb_u8);
    };

    cudaError_t err = cudaMalloc(&d_lat, lat_elems * sizeof(float));
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "cudaMalloc(d_lat)");
        cleanup();
        return false;
    }
    err = cudaMalloc(&d_rgb_f32, img_elems * sizeof(float));
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "cudaMalloc(d_rgb_f32)");
        cleanup();
        return false;
    }
    err = cudaMalloc(&d_rgb_u8, img_elems * sizeof(uint8_t));
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "cudaMalloc(d_rgb_u8)");
        cleanup();
        return false;
    }

    err = cudaMemcpy(d_lat, h_latent_nchw, lat_elems * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "cudaMemcpy(d_lat)");
        cleanup();
        return false;
    }

    if (!decode_to_device_rgb_f32(d_lat, h_lat, w_lat, d_rgb_f32, cfg, stats_out, nullptr, err_out)) {
        cleanup();
        return false;
    }

    const int blocks = static_cast<int>((img_elems + 255ULL) / 256ULL);
    rgb_f32_to_u8_kernel<<<blocks, 256>>>(d_rgb_f32, d_rgb_u8, img_elems);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "rgb_f32_to_u8_kernel");
        cleanup();
        return false;
    }

    rgb_u8_out.resize(img_elems);
    err = cudaMemcpy(rgb_u8_out.data(), d_rgb_u8, img_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        if (err_out) *err_out = cuda_err_str(err, "cudaMemcpy(rgb_u8)");
        cleanup();
        return false;
    }

    cleanup();
    return true;
}

bool QwenImageVaeDecoder::decode_to_png(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    const std::string& png_path,
    const QwenVaeDecodeConfig& cfg,
    QwenVaeDecodeStats* stats_out,
    std::string* err_out) {
    std::vector<uint8_t> rgb_u8;
    if (!decode_to_rgb_u8(h_latent_nchw, h_lat, w_lat, rgb_u8, cfg, stats_out, err_out)) {
        return false;
    }
    return write_png_rgb(png_path, w_lat * kSpatialScale, h_lat * kSpatialScale, rgb_u8.data(), err_out);
}

} // namespace fk
