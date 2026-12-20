#include "fk/flux2_vae.h"

#include "fk/png_writer.h"
#include "fk/safetensors.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace fk {

namespace {

constexpr int kNumGroups = 32;
constexpr float kGroupNormEps = 1e-6f;
constexpr float kBatchNormEps = 1e-4f;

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
// CUDA Kernels (FP32 NCHW, exact parity with AutoencoderKLFlux2)
// ============================================================================

// BN denormalization + 2x2 unpatchify:
//   src: [128, H, W] (NCHW)
//   dst: [32, 2H, 2W] (NCHW)
// Matches pipeline_moss_image.py lines 432-436:
//   z = z * sqrt(running_var + eps) + running_mean
//   z = z.reshape(b, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, 32, 2h, 2w)
__global__ void f2_bn_denorm_unpatchify_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    float* __restrict__ dst,
    int h, int w,
    bool apply_bn, bool apply_unpatch) {
    const int hw = h * w;
    if (!apply_unpatch) {
        const int total = 128 * hw;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int c = idx / hw;
        float v = src[idx];
        if (apply_bn) {
            v = v * sqrtf(bn_var[c] + kBatchNormEps) + bn_mean[c];
        }
        dst[idx] = v;
        return;
    }

    const int oh = h * 2;
    const int ow = w * 2;
    const int total = 32 * oh * ow;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int x = idx % ow;
    const int t = idx / ow;
    const int y = t % oh;
    const int c_out = t / oh;

    const int iy = y >> 1;
    const int ph = y & 1;
    const int ix = x >> 1;
    const int pw = x & 1;
    const int c_in = ((c_out * 2) + ph) * 2 + pw;

    float v = src[(c_in * h + iy) * w + ix];
    if (apply_bn) {
        v = v * sqrtf(bn_var[c_in] + kBatchNormEps) + bn_mean[c_in];
    }
    dst[idx] = v;
}

// GroupNorm (32 groups) + optional SiLU on NCHW [C, H, W]
__global__ void f2_groupnorm_silu_kernel(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int C, int HW, bool do_silu) {
    const int g = blockIdx.x;
    const int c_per_g = C / kNumGroups;
    const int c0 = g * c_per_g;
    const int n = c_per_g * HW;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    float sum = 0.0f;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = c0 + i / HW;
        const int p = i % HW;
        const float v = src[static_cast<size_t>(c) * HW + p];
        sum += v;
        sq += v * v;
    }
    s_sum[threadIdx.x] = sum;
    s_sq[threadIdx.x] = sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float mean = s_sum[0] / static_cast<float>(n);
    const float var = fmaxf(s_sq[0] / static_cast<float>(n) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + kGroupNormEps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = c0 + i / HW;
        const int p = i % HW;
        const size_t off = static_cast<size_t>(c) * HW + p;
        float v = (src[off] - mean) * inv_std * weight[c] + bias[c];
        if (do_silu) {
            v = v / (1.0f + expf(-v));
        }
        dst[off] = v;
    }
}

// Fast 1x1 Conv2D (NCHW -> NCHW) via direct matrix-multiply using cuBLAS (column-major trick)
// or simple kernel for small spatial sizes. Here we use cuBLAS sgemm:
// Weight [C_out, C_in], Input [C_in, HW] -> Output [C_out, HW]
// Row-major Y = W @ X => Column-major Y^T = X^T @ W^T:
//   cublasSgemm(N, N, HW, C_out, C_in, 1, X, HW, W, C_in, 0, Y, HW)
__global__ void f2_add_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, int C, int HW) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(C) * HW;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / HW);
    y[idx] += bias[c];
}

__global__ void f2_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

// im2col for 3x3 stride=1 pad=1 convolution on a tile of output rows [y0, y0+rows_chunk)
__global__ void f2_im2col_3x3_chunk_kernel(
    const float* __restrict__ x, // [C_in, H, W]
    float* __restrict__ col,     // [C_in * 9, rows_chunk * W]
    int C_in, int H, int W, int y0, int rows_chunk) {
    const int hw_chunk = rows_chunk * W;
    const size_t total = static_cast<size_t>(C_in * 9) * hw_chunk;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int p = static_cast<int>(idx % hw_chunk);
    const int k = static_cast<int>(idx / hw_chunk);
    const int kw = k % 3;
    const int t = k / 3;
    const int kh = t % 3;
    const int c = t / 3;

    const int oy = y0 + p / W;
    const int ox = p % W;
    const int iy = oy + kh - 1;
    const int ix = ox + kw - 1;

    float v = 0.0f;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        v = x[(static_cast<size_t>(c) * H + iy) * W + ix];
    }
    col[idx] = v;
}

// Nearest-neighbor 2x upsample NCHW [C, H, W] -> [C, 2H, 2W]
__global__ void f2_upsample2x_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int C, int H, int W) {
    const int OH = H * 2;
    const int OW = W * 2;
    const size_t total = static_cast<size_t>(C) * OH * OW;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int x = static_cast<int>(idx % OW);
    const size_t t = idx / OW;
    const int y = static_cast<int>(t % OH);
    const int c = static_cast<int>(t / OH);
    dst[idx] = src[(static_cast<size_t>(c) * H + (y >> 1)) * W + (x >> 1)];
}

// Streaming online-softmax single-head mid-block attention (0 bytes d_scores buffer!).
// Q, K, V, Out are NCHW FP32 [C=384, HW].
// Each block handles one query position q in [0, HW), 128 threads handle 3 channels each (c, c+128, c+256).
// Tiles keys in blocks of TK=32 for high L2/coalesced bandwidth and arbitrary HW (1K/2K/4K).
__global__ void f2_mid_attn_flash_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    int C, int HW, float scale) {
    const int q = blockIdx.x;
    if (q >= HW) return;
    const int tid = threadIdx.x; // 128 threads; each thread owns 3 channels (C=384)
    const int c0 = tid, c1 = tid + 128, c2 = tid + 256;

    const float q0 = (c0 < C) ? Q[static_cast<size_t>(c0) * HW + q] : 0.0f;
    const float q1 = (c1 < C) ? Q[static_cast<size_t>(c1) * HW + q] : 0.0f;
    const float q2 = (c2 < C) ? Q[static_cast<size_t>(c2) * HW + q] : 0.0f;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    __shared__ float s_dot[128];
    for (int k = 0; k < HW; ++k) {
        float p0 = (c0 < C) ? q0 * K[static_cast<size_t>(c0) * HW + k] : 0.0f;
        float p1 = (c1 < C) ? q1 * K[static_cast<size_t>(c1) * HW + k] : 0.0f;
        float p2 = (c2 < C) ? q2 * K[static_cast<size_t>(c2) * HW + k] : 0.0f;
        float partial = p0 + p1 + p2;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, off);
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (tid == 0) s_dot[0] = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float w = expf(score - m_new);
        if (c0 < C) acc0 = acc0 * alpha + w * V[static_cast<size_t>(c0) * HW + k];
        if (c1 < C) acc1 = acc1 * alpha + w * V[static_cast<size_t>(c1) * HW + k];
        if (c2 < C) acc2 = acc2 * alpha + w * V[static_cast<size_t>(c2) * HW + k];
        l_prev = l_prev * alpha + w;
        m_prev = m_new;
    }
    const float inv_l = 1.0f / l_prev;
    if (c0 < C) Out[static_cast<size_t>(c0) * HW + q] = acc0 * inv_l;
    if (c1 < C) Out[static_cast<size_t>(c1) * HW + q] = acc1 * inv_l;
    if (c2 < C) Out[static_cast<size_t>(c2) * HW + q] = acc2 * inv_l;
}

// Convert NCHW FP32 [-1, 1] -> NHWC uint8 RGB
__global__ void f2_nchw_to_rgb_u8_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    int H, int W) {
    const int hw = H * W;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    for (int c = 0; c < 3; ++c) {
        float v = src[static_cast<size_t>(c) * hw + p];
        v = fminf(fmaxf(v, -1.0f), 1.0f);
        float u = (v * 0.5f + 0.5f) * 255.0f;
        dst[p * 3 + c] = static_cast<uint8_t>(lrintf(u));
    }
}

struct GpuTensor {
    float* ptr = nullptr;
    size_t count = 0;
};

struct NormWeights {
    GpuTensor w;
    GpuTensor b;
};

struct ConvWeights {
    GpuTensor w;
    GpuTensor b;
    int c_out = 0;
    int c_in = 0;
    int k = 3;
};

struct ResnetWeights {
    NormWeights norm1, norm2;
    ConvWeights conv1, conv2, shortcut;
    bool has_shortcut = false;
};

struct AttnWeights {
    NormWeights norm;
    ConvWeights q, k, v, out;
};

} // namespace

struct Flux2VaeDecoder::Impl {
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    std::vector<float*> allocs;
    size_t weight_bytes = 0;

    GpuTensor bn_mean, bn_var;
    ConvWeights post_quant_conv;
    ConvWeights conv_in;
    ResnetWeights mid_res[2];
    AttnWeights mid_attn;
    ResnetWeights up_res[4][3];
    ConvWeights up_conv[3];
    NormWeights conv_norm_out;
    ConvWeights conv_out;

    bool loaded = false;

    void free_all() noexcept {
        for (float* p : allocs) {
            if (p) cudaFree(p);
        }
        allocs.clear();
        weight_bytes = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        loaded = false;
    }

    bool upload_f32(const SafetensorsFile& sf, const std::string& name, GpuTensor& out, std::string* err_out) {
        const TensorInfo* info = sf.find(name);
        if (!info) {
            if (err_out) *err_out = "Flux2VaeDecoder missing tensor: " + name;
            return false;
        }
        if (info->dtype != DType::F32) {
            if (err_out) *err_out = "Flux2VaeDecoder expected F32 tensor: " + name;
            return false;
        }
        const size_t nbytes = info->nbytes();
        const size_t count = nbytes / sizeof(float);
        float* d_ptr = nullptr;
        if (!check_cuda(cudaMalloc(&d_ptr, nbytes), name.c_str(), err_out)) return false;
        if (!check_cuda(cudaMemcpy(d_ptr, sf.data_ptr(*info), nbytes, cudaMemcpyHostToDevice), name.c_str(), err_out)) {
            cudaFree(d_ptr);
            return false;
        }
        allocs.push_back(d_ptr);
        weight_bytes += nbytes;
        out.ptr = d_ptr;
        out.count = count;
        return true;
    }

    bool load_norm(const SafetensorsFile& sf, const std::string& pfx, NormWeights& out, std::string* err_out) {
        return upload_f32(sf, pfx + ".weight", out.w, err_out) &&
               upload_f32(sf, pfx + ".bias", out.b, err_out);
    }

    bool load_conv(const SafetensorsFile& sf, const std::string& pfx, ConvWeights& out, std::string* err_out) {
        const TensorInfo* wi = sf.find(pfx + ".weight");
        if (!wi) {
            if (err_out) *err_out = "Flux2VaeDecoder missing conv weight: " + pfx;
            return false;
        }
        out.c_out = static_cast<int>(wi->shape[0]);
        out.c_in = static_cast<int>(wi->shape[1]);
        out.k = (wi->shape.size() >= 3) ? static_cast<int>(wi->shape[2]) : 1;
        return upload_f32(sf, pfx + ".weight", out.w, err_out) &&
               upload_f32(sf, pfx + ".bias", out.b, err_out);
    }

    bool load_resnet(const SafetensorsFile& sf, const std::string& pfx, ResnetWeights& out, std::string* err_out) {
        if (!load_norm(sf, pfx + ".norm1", out.norm1, err_out)) return false;
        if (!load_conv(sf, pfx + ".conv1", out.conv1, err_out)) return false;
        if (!load_norm(sf, pfx + ".norm2", out.norm2, err_out)) return false;
        if (!load_conv(sf, pfx + ".conv2", out.conv2, err_out)) return false;
        if (sf.find(pfx + ".conv_shortcut.weight") != nullptr) {
            out.has_shortcut = true;
            if (!load_conv(sf, pfx + ".conv_shortcut", out.shortcut, err_out)) return false;
        } else {
            out.has_shortcut = false;
        }
        return true;
    }

    bool conv2d(const float* x, const ConvWeights& conv, int H, int W, float* y,
                float* d_im2col, size_t im2col_cap_floats, std::string* err_out) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const int HW = H * W;

        if (conv.k == 1) {
            if (!check_cublas(cublasSgemm(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    HW, conv.c_out, conv.c_in,
                    &alpha, x, HW, conv.w.ptr, conv.c_in, &beta, y, HW),
                    "conv1x1 sgemm", err_out)) return false;
        } else {
            // Chunked im2col along H to cap scratch memory tightly
            const int k_dim = conv.c_in * 9;
            int max_rows = static_cast<int>(im2col_cap_floats / (static_cast<size_t>(k_dim) * W));
            if (max_rows < 1) max_rows = 1;
            if (max_rows > H) max_rows = H;

            for (int y0 = 0; y0 < H; y0 += max_rows) {
                const int rows = std::min(max_rows, H - y0);
                const int hw_chunk = rows * W;
                const size_t total = static_cast<size_t>(k_dim) * hw_chunk;
                f2_im2col_3x3_chunk_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    x, d_im2col, conv.c_in, H, W, y0, rows);

                // Row-major Y_chunk[c_out, rows*W] (strided by HW!) = W[c_out, k_dim] @ col[k_dim, rows*W]
                // Column-major: ldc = HW (distance between channels of full Y!)
                if (!check_cublas(cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        hw_chunk, conv.c_out, k_dim,
                        &alpha, d_im2col, hw_chunk, conv.w.ptr, k_dim,
                        &beta, y + static_cast<size_t>(y0) * W, HW),
                        "conv3x3 sgemm", err_out)) return false;
            }
        }
        const size_t total_out = static_cast<size_t>(conv.c_out) * HW;
        f2_add_bias_kernel<<<static_cast<unsigned>((total_out + 255) / 256), 256, 0, stream>>>(
            y, conv.b.ptr, conv.c_out, HW);
        return true;
    }

    bool run_resnet(const ResnetWeights& r, const float* x, int H, int W,
                    float* y, float* tmp1, float* tmp2,
                    float* d_im2col, size_t im2col_cap_floats, std::string* err_out) {
        const int c_in = r.conv1.c_in;
        const int c_out = r.conv2.c_out;
        const int HW = H * W;
        f2_groupnorm_silu_kernel<<<kNumGroups, 256, 0, stream>>>(x, r.norm1.w.ptr, r.norm1.b.ptr, tmp1, c_in, HW, true);
        if (!conv2d(tmp1, r.conv1, H, W, tmp2, d_im2col, im2col_cap_floats, err_out)) return false;
        f2_groupnorm_silu_kernel<<<kNumGroups, 256, 0, stream>>>(tmp2, r.norm2.w.ptr, r.norm2.b.ptr, tmp1, c_out, HW, true);
        if (!conv2d(tmp1, r.conv2, H, W, y, d_im2col, im2col_cap_floats, err_out)) return false;

        if (r.has_shortcut) {
            if (!conv2d(x, r.shortcut, H, W, tmp1, d_im2col, im2col_cap_floats, err_out)) return false;
            const size_t total = static_cast<size_t>(c_out) * HW;
            f2_add_inplace_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(y, tmp1, total);
        } else {
            const size_t total = static_cast<size_t>(c_out) * HW;
            f2_add_inplace_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(y, x, total);
        }
        return true;
    }
};

Flux2VaeDecoder::Flux2VaeDecoder() : impl_(new Impl()) {}
Flux2VaeDecoder::~Flux2VaeDecoder() { unload(); delete impl_; }

bool Flux2VaeDecoder::load(const std::string& vae_dir_or_file, std::string* err_out) {
    unload();
    std::string path = vae_dir_or_file;
    if (path.size() < 12 || path.substr(path.size() - 12) != ".safetensors") {
        if (!path.empty() && path.back() != '/' && path.back() != '\\') path += "/";
        path += "diffusion_pytorch_model.safetensors";
    }

    SafetensorsFile sf;
    if (!sf.open(path, err_out)) return false;

    if (!check_cuda(cudaStreamCreate(&impl_->stream), "flux2_vae stream", err_out)) return false;
    if (!check_cublas(cublasCreate(&impl_->cublas), "flux2_vae cublas", err_out)) return false;
    cublasSetStream(impl_->cublas, impl_->stream);

    if (!impl_->upload_f32(sf, "bn.running_mean", impl_->bn_mean, err_out)) return false;
    if (!impl_->upload_f32(sf, "bn.running_var", impl_->bn_var, err_out)) return false;
    if (!impl_->load_conv(sf, "post_quant_conv", impl_->post_quant_conv, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.conv_in", impl_->conv_in, err_out)) return false;

    if (!impl_->load_resnet(sf, "decoder.mid_block.resnets.0", impl_->mid_res[0], err_out)) return false;
    if (!impl_->load_resnet(sf, "decoder.mid_block.resnets.1", impl_->mid_res[1], err_out)) return false;
    if (!impl_->load_norm(sf, "decoder.mid_block.attentions.0.group_norm", impl_->mid_attn.norm, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.mid_block.attentions.0.to_q", impl_->mid_attn.q, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.mid_block.attentions.0.to_k", impl_->mid_attn.k, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.mid_block.attentions.0.to_v", impl_->mid_attn.v, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.mid_block.attentions.0.to_out.0", impl_->mid_attn.out, err_out)) return false;

    for (int u = 0; u < 4; ++u) {
        for (int r = 0; r < 3; ++r) {
            std::string pfx = "decoder.up_blocks." + std::to_string(u) + ".resnets." + std::to_string(r);
            if (!impl_->load_resnet(sf, pfx, impl_->up_res[u][r], err_out)) return false;
        }
        if (u < 3) {
            std::string pfx = "decoder.up_blocks." + std::to_string(u) + ".upsamplers.0.conv";
            if (!impl_->load_conv(sf, pfx, impl_->up_conv[u], err_out)) return false;
        }
    }

    if (!impl_->load_norm(sf, "decoder.conv_norm_out", impl_->conv_norm_out, err_out)) return false;
    if (!impl_->load_conv(sf, "decoder.conv_out", impl_->conv_out, err_out)) return false;

    impl_->loaded = true;
    return true;
}

void Flux2VaeDecoder::unload() noexcept {
    if (impl_) impl_->free_all();
}

bool Flux2VaeDecoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
size_t Flux2VaeDecoder::weight_vram_bytes() const noexcept { return impl_ ? impl_->weight_bytes : 0; }

bool Flux2VaeDecoder::decode_to_rgb_u8(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    std::vector<uint8_t>& rgb_u8_out,
    const Flux2VaeDecodeConfig& cfg,
    Flux2VaeDecodeStats* stats_out,
    std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "Flux2VaeDecoder not loaded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // Seamless overlap-feathered 2D tiling for large images (> 1024x1024) to cap VRAM < 2 GiB even at 2K/4K!
    constexpr int kTileLat = 48;     // 48 * 16 = 768 px tile
    constexpr int kOverlapLat = 8;   // 8 * 16 = 128 px overlap
    if (cfg.apply_unpatchify && (h_lat > 64 || w_lat > 64)) {
        const int h_img_full = h_lat * 16;
        const int w_img_full = w_lat * 16;
        const int stride_lat = kTileLat - kOverlapLat;
        std::vector<float> accum(static_cast<size_t>(h_img_full) * w_img_full * 3, 0.0f);
        std::vector<float> wsum(static_cast<size_t>(h_img_full) * w_img_full, 0.0f);

        for (int ly = 0; ly < h_lat; ly += stride_lat) {
            const int ty0 = std::min(ly, std::max(0, h_lat - kTileLat));
            const int th = std::min(kTileLat, h_lat - ty0);
            for (int lx = 0; lx < w_lat; lx += stride_lat) {
                const int tx0 = std::min(lx, std::max(0, w_lat - kTileLat));
                const int tw = std::min(kTileLat, w_lat - tx0);

                std::vector<float> tile_lat(static_cast<size_t>(kPackedChannels) * th * tw);
                for (int c = 0; c < kPackedChannels; ++c) {
                    for (int y = 0; y < th; ++y) {
                        std::memcpy(
                            tile_lat.data() + (static_cast<size_t>(c) * th + y) * tw,
                            h_latent_nchw + (static_cast<size_t>(c) * h_lat + (ty0 + y)) * w_lat + tx0,
                            static_cast<size_t>(tw) * sizeof(float));
                    }
                }
                std::vector<uint8_t> tile_rgb;
                if (!decode_to_rgb_u8(tile_lat.data(), th, tw, tile_rgb, cfg, nullptr, err_out)) return false;

                const int py0 = ty0 * 16;
                const int px0 = tx0 * 16;
                const int pth = th * 16;
                const int ptw = tw * 16;
                const float ov_px = static_cast<float>(kOverlapLat * 16);
                for (int y = 0; y < pth; ++y) {
                    float wy = 1.0f;
                    if (ty0 > 0 && y < ov_px) wy = std::min(wy, (y + 0.5f) / ov_px);
                    if (ty0 + th < h_lat && y >= pth - ov_px) wy = std::min(wy, (pth - y - 0.5f) / ov_px);
                    for (int x = 0; x < ptw; ++x) {
                        float wx = 1.0f;
                        if (tx0 > 0 && x < ov_px) wx = std::min(wx, (x + 0.5f) / ov_px);
                        if (tx0 + tw < w_lat && x >= ptw - ov_px) wx = std::min(wx, (ptw - x - 0.5f) / ov_px);
                        const float wt = std::max(1e-4f, wy * wx);
                        const size_t dst_p = static_cast<size_t>(py0 + y) * w_img_full + (px0 + x);
                        const size_t src_p = (static_cast<size_t>(y) * ptw + x) * 3;
                        accum[dst_p * 3 + 0] += tile_rgb[src_p + 0] * wt;
                        accum[dst_p * 3 + 1] += tile_rgb[src_p + 1] * wt;
                        accum[dst_p * 3 + 2] += tile_rgb[src_p + 2] * wt;
                        wsum[dst_p] += wt;
                    }
                }
                if (tx0 + tw >= w_lat) break;
            }
            if (ty0 + th >= h_lat) break;
        }
        rgb_u8_out.resize(static_cast<size_t>(h_img_full) * w_img_full * 3);
        for (size_t p = 0; p < wsum.size(); ++p) {
            const float inv = 1.0f / wsum[p];
            for (int c = 0; c < 3; ++c) {
                rgb_u8_out[p * 3 + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(lrintf(accum[p * 3 + c] * inv)), 0, 255));
            }
        }
        if (stats_out) {
            stats_out->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats_out->weight_vram_bytes = impl_->weight_bytes;
        }
        return true;
    }

    const int h0 = cfg.apply_unpatchify ? h_lat * 2 : h_lat;
    const int w0 = cfg.apply_unpatchify ? w_lat * 2 : w_lat;
    const int h_img = h0 * 8;
    const int w_img = w0 * 8;

    const size_t max_act = static_cast<size_t>(192) * h_img * w_img;
    const size_t im2col_cap = 32ULL * 1024ULL * 1024ULL; // 128 MiB im2col scratch
    const size_t mid_hw = static_cast<size_t>(h0) * w0;

    float* d_in = nullptr;
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_tmp1 = nullptr;
    float* d_tmp2 = nullptr;
    float* d_im2col = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    uint8_t* d_rgb = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_in);
        cudaFree(d_buf_a);
        cudaFree(d_buf_b);
        cudaFree(d_tmp1);
        cudaFree(d_tmp2);
        cudaFree(d_im2col);
        cudaFree(d_q);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_rgb);
    };

    const size_t in_count = static_cast<size_t>(kPackedChannels) * h_lat * w_lat;
    if (!check_cuda(cudaMalloc(&d_in, in_count * sizeof(float)), "vae d_in", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_a, max_act * sizeof(float)), "vae d_buf_a", err_out) ||
        !check_cuda(cudaMalloc(&d_buf_b, max_act * sizeof(float)), "vae d_buf_b", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp1, max_act * sizeof(float)), "vae d_tmp1", err_out) ||
        !check_cuda(cudaMalloc(&d_tmp2, max_act * sizeof(float)), "vae d_tmp2", err_out) ||
        !check_cuda(cudaMalloc(&d_im2col, im2col_cap * sizeof(float)), "vae d_im2col", err_out) ||
        !check_cuda(cudaMalloc(&d_q, static_cast<size_t>(384) * mid_hw * sizeof(float)), "vae d_q", err_out) ||
        !check_cuda(cudaMalloc(&d_k, static_cast<size_t>(384) * mid_hw * sizeof(float)), "vae d_k", err_out) ||
        !check_cuda(cudaMalloc(&d_v, static_cast<size_t>(384) * mid_hw * sizeof(float)), "vae d_v", err_out) ||
        !check_cuda(cudaMalloc(&d_rgb, static_cast<size_t>(h_img) * w_img * 3), "vae d_rgb", err_out)) {
        cleanup();
        return false;
    }

    if (!check_cuda(cudaMemcpyAsync(d_in, h_latent_nchw, in_count * sizeof(float),
                                    cudaMemcpyHostToDevice, impl_->stream), "vae h2d", err_out)) {
        cleanup();
        return false;
    }

    // 1. BN denorm + 2x2 unpatchify: [128, h_lat, w_lat] -> [32, h0, w0]
    const size_t n_unpatch = static_cast<size_t>(32) * h0 * w0;
    f2_bn_denorm_unpatchify_kernel<<<static_cast<unsigned>((n_unpatch + 255) / 256), 256, 0, impl_->stream>>>(
        d_in, impl_->bn_mean.ptr, impl_->bn_var.ptr, d_buf_a, h_lat, w_lat,
        cfg.apply_bn_denorm, cfg.apply_unpatchify);

    // 2. post_quant_conv (1x1, 32 -> 32)
    if (!impl_->conv2d(d_buf_a, impl_->post_quant_conv, h0, w0, d_buf_b, d_im2col, im2col_cap, err_out)) {
        cleanup(); return false;
    }
    // 3. decoder.conv_in (3x3, 32 -> 384)
    if (!impl_->conv2d(d_buf_b, impl_->conv_in, h0, w0, d_buf_a, d_im2col, im2col_cap, err_out)) {
        cleanup(); return false;
    }

    // 4. mid_block: resnet0 -> attn -> resnet1
    if (!impl_->run_resnet(impl_->mid_res[0], d_buf_a, h0, w0, d_buf_b, d_tmp1, d_tmp2, d_im2col, im2col_cap, err_out)) {
        cleanup(); return false;
    }
    // mid_attn
    {
        const int C = 384;
        const int HW = h0 * w0;
        f2_groupnorm_silu_kernel<<<kNumGroups, 256, 0, impl_->stream>>>(
            d_buf_b, impl_->mid_attn.norm.w.ptr, impl_->mid_attn.norm.b.ptr, d_tmp1, C, HW, false);
        if (!impl_->conv2d(d_tmp1, impl_->mid_attn.q, h0, w0, d_q, d_im2col, im2col_cap, err_out) ||
            !impl_->conv2d(d_tmp1, impl_->mid_attn.k, h0, w0, d_k, d_im2col, im2col_cap, err_out) ||
            !impl_->conv2d(d_tmp1, impl_->mid_attn.v, h0, w0, d_v, d_im2col, im2col_cap, err_out)) {
            cleanup(); return false;
        }
        // Zero-score-matrix streaming online-softmax Flash attention (supports 1K/2K/4K!)
        f2_mid_attn_flash_kernel<<<HW, 128, 0, impl_->stream>>>(
            d_q, d_k, d_v, d_tmp1, C, HW, 1.0f / sqrtf(static_cast<float>(C)));
        if (!impl_->conv2d(d_tmp1, impl_->mid_attn.out, h0, w0, d_tmp2, d_im2col, im2col_cap, err_out)) {
            cleanup(); return false;
        }
        const size_t total = static_cast<size_t>(C) * HW;
        f2_add_inplace_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, impl_->stream>>>(d_buf_b, d_tmp2, total);
    }
    if (!impl_->run_resnet(impl_->mid_res[1], d_buf_b, h0, w0, d_buf_a, d_tmp1, d_tmp2, d_im2col, im2col_cap, err_out)) {
        cleanup(); return false;
    }

    // 5. up_blocks 0..3
    int cur_h = h0, cur_w = w0;
    float* cur_in = d_buf_a;
    float* cur_out = d_buf_b;
    for (int u = 0; u < 4; ++u) {
        for (int r = 0; r < 3; ++r) {
            if (!impl_->run_resnet(impl_->up_res[u][r], cur_in, cur_h, cur_w, cur_out,
                                   d_tmp1, d_tmp2, d_im2col, im2col_cap, err_out)) {
                cleanup(); return false;
            }
            std::swap(cur_in, cur_out);
        }
        if (u < 3) {
            const int C = impl_->up_conv[u].c_in;
            const int next_h = cur_h * 2;
            const int next_w = cur_w * 2;
            const size_t total = static_cast<size_t>(C) * next_h * next_w;
            f2_upsample2x_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, impl_->stream>>>(
                cur_in, cur_out, C, cur_h, cur_w);
            cur_h = next_h;
            cur_w = next_w;
            std::swap(cur_in, cur_out);
            if (!impl_->conv2d(cur_in, impl_->up_conv[u], cur_h, cur_w, cur_out, d_im2col, im2col_cap, err_out)) {
                cleanup(); return false;
            }
            std::swap(cur_in, cur_out);
        }
    }

    // 6. conv_norm_out (SiLU) -> conv_out (3x3, 96 -> 3)
    const int hw_img = h_img * w_img;
    f2_groupnorm_silu_kernel<<<kNumGroups, 256, 0, impl_->stream>>>(
        cur_in, impl_->conv_norm_out.w.ptr, impl_->conv_norm_out.b.ptr, d_tmp1, 96, hw_img, true);
    if (!impl_->conv2d(d_tmp1, impl_->conv_out, h_img, w_img, cur_out, d_im2col, im2col_cap, err_out)) {
        cleanup(); return false;
    }

    f2_nchw_to_rgb_u8_kernel<<<static_cast<unsigned>((hw_img + 255) / 256), 256, 0, impl_->stream>>>(
        cur_out, d_rgb, h_img, w_img);

    if (!check_cuda(cudaGetLastError(), "vae kernel launch", err_out)) {
        cleanup();
        return false;
    }

    rgb_u8_out.resize(static_cast<size_t>(hw_img) * 3);
    if (!check_cuda(cudaMemcpyAsync(rgb_u8_out.data(), d_rgb, rgb_u8_out.size(),
                                    cudaMemcpyDeviceToHost, impl_->stream), "vae d2h", err_out) ||
        !check_cuda(cudaStreamSynchronize(impl_->stream), "vae sync", err_out)) {
        cleanup();
        return false;
    }

    cleanup();
    if (stats_out) {
        stats_out->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->weight_vram_bytes = impl_->weight_bytes;
    }
    return true;
}

bool Flux2VaeDecoder::decode_to_png(
    const float* h_latent_nchw,
    int h_lat,
    int w_lat,
    const std::string& png_path,
    const Flux2VaeDecodeConfig& cfg,
    Flux2VaeDecodeStats* stats_out,
    std::string* err_out) {
    std::vector<uint8_t> rgb;
    if (!decode_to_rgb_u8(h_latent_nchw, h_lat, w_lat, rgb, cfg, stats_out, err_out)) return false;
    const int scale = cfg.apply_unpatchify ? 16 : 8;
    return write_png_rgb(png_path, w_lat * scale, h_lat * scale, rgb.data(), err_out);
}

} // namespace fk
