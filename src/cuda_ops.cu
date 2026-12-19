#include "fk/cuda_ops.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <sstream>

namespace fk {

namespace {

const char* cublas_status_str(cublasStatus_t st) {
    switch (st) {
        case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
        default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

#define FK_CHECK_CUBLAS(expr, err_out, cleanup_label)                                       \
    do {                                                                                    \
        cublasStatus_t _st = (expr);                                                        \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                 \
            if (err_out) {                                                                  \
                std::ostringstream _oss;                                                    \
                _oss << #expr << " failed: " << cublas_status_str(_st) << " (" << _st << ")"; \
                *(err_out) = _oss.str();                                                    \
            }                                                                               \
            ok = false;                                                                     \
            goto cleanup_label;                                                             \
        }                                                                                   \
    } while (0)

} // namespace

// ---------------------------------------------------------------------------
// Host NVFP4 Scale Swizzle
// ---------------------------------------------------------------------------

void swizzle_nvfp4_scales_host(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k) {
    const size_t total_bytes = nvfp4_swizzled_scale_size(rows, k);
    std::memset(dst_swizzled, 0, total_bytes);

    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* src_row = src_linear + static_cast<size_t>(r) * static_cast<size_t>(k_sf);
        for (int kb = 0; kb < k_sf; ++kb) {
            const size_t dst_idx = nvfp4_swizzle_offset(r, kb, k_tiles);
            dst_swizzled[dst_idx] = src_row[kb] & 0x7Fu;
        }
    }
}

namespace {

__global__ void swizzle_nvfp4_scales_gpu_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swizzled,
    int rows,
    int k_sf,
    int k_tiles) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(k_sf);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r  = static_cast<int>(idx / static_cast<size_t>(k_sf));
    const int kb = static_cast<int>(idx % static_cast<size_t>(k_sf));
    const size_t dst_idx = nvfp4_swizzle_offset(r, kb, k_tiles);
    dst_swizzled[dst_idx] = src_linear[idx] & 0x7Fu;
}

__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
    // E2M1 lookup table: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ fp4,
    const uint8_t* __restrict__ scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows,
    int k,
    int k_sf,
    int k_tiles,
    bool swizzled_scales) {
    // One thread per packed byte (2 elements)
    const int half_k = k >> 1;
    const size_t total_bytes = static_cast<size_t>(rows) * static_cast<size_t>(half_k);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;

    const int r = static_cast<int>(idx / static_cast<size_t>(half_k));
    const int byte_col = static_cast<int>(idx % static_cast<size_t>(half_k));
    const int kb = byte_col >> 3; // 8 packed bytes = 16 elements = 1 scale block

    const size_t sf_idx = swizzled_scales
                              ? nvfp4_swizzle_offset(r, kb, k_tiles)
                              : (static_cast<size_t>(r) * k_sf + kb);
    __nv_fp8_e4m3 sc_fp8;
    sc_fp8.__x = scales[sf_idx];
    const float full_scale = static_cast<float>(sc_fp8) * weight_scale_2;

    const uint8_t packed = fp4[idx];
    // Comfy-Org / comfy-kitchen NVFP4 uses HiFirst=true: high nibble = even col, low nibble = odd col.
    const float v0 = decode_e2m1_nibble((packed >> 4) & 0x0Fu) * full_scale;
    const float v1 = decode_e2m1_nibble(packed & 0x0Fu) * full_scale;

    const size_t out_idx = static_cast<size_t>(r) * k + static_cast<size_t>(byte_col) * 2ULL;
    out_bf16[out_idx + 0] = __float2bfloat16(v0);
    out_bf16[out_idx + 1] = __float2bfloat16(v1);
}

} // namespace

void swizzle_nvfp4_scales_gpu(
    const uint8_t* d_src_linear,
    uint8_t* d_dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream) {
    const size_t sf_bytes = nvfp4_swizzled_scale_size(rows, k);
    if ((rows % 128) != 0 || ((k / 16) % 4) != 0) {
        cudaMemsetAsync(d_dst_swizzled, 0, sf_bytes, stream);
    }
    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(k_sf);
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    swizzle_nvfp4_scales_gpu_kernel<<<grid, threads, 0, stream>>>(
        d_src_linear, d_dst_swizzled, rows, k_sf, k_tiles);
}

void dequant_nvfp4_to_bf16_gpu(
    const uint8_t* d_fp4,
    const uint8_t* d_scales,
    float weight_scale_2,
    __nv_bfloat16* d_out_bf16,
    int rows,
    int k,
    cudaStream_t stream,
    bool swizzled_scales) {
    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const size_t total_bytes = static_cast<size_t>(rows) * static_cast<size_t>(k / 2);
    constexpr int threads = 256;
    const int grid = static_cast<int>((total_bytes + threads - 1) / threads);
    dequant_nvfp4_to_bf16_kernel<<<grid, threads, 0, stream>>>(
        d_fp4, d_scales, weight_scale_2, d_out_bf16, rows, k, k_sf, k_tiles, swizzled_scales);
}

namespace {

__device__ __forceinline__ __nv_bfloat162 fp8x2_e4m3_to_bf16x2_scaled(__nv_fp8x2_storage_t raw_pair, float scale) {
    const __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(raw_pair, __NV_E4M3);
    const __half2 h2(h2_raw);
    float2 f2 = __half22float2(h2);
    f2.x *= scale;
    f2.y *= scale;
    return __float22bfloat162_rn(f2);
}

// High-bandwidth vectorized FP8 E4M3 -> BF16 dequantization (16 elems/thread)
__global__ void dequant_fp8_e4m3_to_bf16_vec16_kernel(
    const uint8_t* __restrict__ src,
    float weight_scale,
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
        out_pairs[2 * i + 0] = fp8x2_e4m3_to_bf16x2_scaled(lo, weight_scale);
        out_pairs[2 * i + 1] = fp8x2_e4m3_to_bf16x2_scaled(hi, weight_scale);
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
    float weight_scale,
    __nv_bfloat16* __restrict__ dst,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const __half_raw h_raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src[idx]), __NV_E4M3);
    dst[idx] = __float2bfloat16(__half2float(__half(h_raw)) * weight_scale);
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__global__ void reduce_amax_bf16_vec8_kernel(
    const uint4* __restrict__ src,
    size_t n_vec8,
    unsigned int* __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_vec8;
         idx += stride) {
        const uint4 v = src[idx];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            local_max = fmaxf(local_max, fabsf(f.x));
            local_max = fmaxf(local_max, fabsf(f.y));
        }
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float warp_max[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? warp_max[lane] : 0.0f;
        bm = warp_reduce_max(bm);
        if (lane == 0 && bm > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(bm));
        }
    }
}

__global__ void reduce_amax_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ src,
    size_t numel,
    unsigned int* __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < numel;
         idx += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[idx])));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float warp_max[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? warp_max[lane] : 0.0f;
        bm = warp_reduce_max(bm);
        if (lane == 0 && bm > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(bm));
        }
    }
}

__global__ void quantize_bf16_to_fp8_e4m3_vec8_kernel(
    const uint4* __restrict__ src,
    uint2* __restrict__ dst_fp8,
    const float* __restrict__ d_amax,
    float* __restrict__ d_scale_out,
    size_t n_vec8) {
    const float amax = *d_amax;
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;

    const float inv_scale = 1.0f / scale;
    const uint4 v = src[idx];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);

    __nv_fp8x2_storage_t out_pairs[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        f.x *= inv_scale;
        f.y *= inv_scale;
        out_pairs[i] = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
    }
    uint2 packed;
    memcpy(&packed, out_pairs, sizeof(uint2));
    dst_fp8[idx] = packed;
}

__global__ void quantize_bf16_to_fp8_e4m3_scalar_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    const float* __restrict__ d_amax,
    float* __restrict__ d_scale_out,
    size_t numel) {
    const float amax = *d_amax;
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float v = __bfloat162float(src[idx]) / scale;
    __nv_fp8_e4m3 q;
    q.__x = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    dst_fp8[idx] = q;
}

} // namespace

void dequant_fp8_e4m3_to_bf16_gpu(
    const uint8_t* d_fp8,
    float weight_scale,
    __nv_bfloat16* d_out_bf16,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(d_fp8) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(d_out_bf16) & 15ULL) == 0ULL) &&
                         ((numel & 15ULL) == 0ULL);
    constexpr int threads = 256;
    if (aligned) {
        const size_t n_vec16 = numel >> 4;
        const int grid = static_cast<int>((n_vec16 + threads - 1) / threads);
        dequant_fp8_e4m3_to_bf16_vec16_kernel<<<grid, threads, 0, stream>>>(
            d_fp8, weight_scale, d_out_bf16, n_vec16);
    } else {
        const int grid = static_cast<int>((numel + threads - 1) / threads);
        dequant_fp8_e4m3_to_bf16_scalar_kernel<<<grid, threads, 0, stream>>>(
            d_fp8, weight_scale, d_out_bf16, numel);
    }
}

void quantize_bf16_to_fp8_e4m3_gpu(
    const __nv_bfloat16* src,
    __nv_fp8_e4m3* dst_fp8,
    float* d_amax_scratch,
    float* d_scale_out,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    cudaMemsetAsync(d_amax_scratch, 0, sizeof(float), stream);
    constexpr int threads = 256;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(dst_fp8) & 7ULL) == 0ULL) &&
                         ((numel & 7ULL) == 0ULL);
    if (aligned) {
        const size_t n_vec8 = numel >> 3;
        const int red_grid = static_cast<int>((n_vec8 + threads - 1) / threads < 512ULL
                                                  ? (n_vec8 + threads - 1) / threads
                                                  : 512ULL);
        reduce_amax_bf16_vec8_kernel<<<red_grid > 0 ? red_grid : 1, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), n_vec8, reinterpret_cast<unsigned int*>(d_amax_scratch));
        const int q_grid = static_cast<int>((n_vec8 + threads - 1) / threads);
        quantize_bf16_to_fp8_e4m3_vec8_kernel<<<q_grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint2*>(dst_fp8),
            d_amax_scratch, d_scale_out, n_vec8);
    } else {
        const int red_grid = static_cast<int>((numel + threads - 1) / threads < 512ULL
                                                  ? (numel + threads - 1) / threads
                                                  : 512ULL);
        reduce_amax_bf16_scalar_kernel<<<red_grid > 0 ? red_grid : 1, threads, 0, stream>>>(
            src, numel, reinterpret_cast<unsigned int*>(d_amax_scratch));
        const int q_grid = static_cast<int>((numel + threads - 1) / threads);
        quantize_bf16_to_fp8_e4m3_scalar_kernel<<<q_grid, threads, 0, stream>>>(
            src, dst_fp8, d_amax_scratch, d_scale_out, numel);
    }
}

// ---------------------------------------------------------------------------
// CublasLtEngine
// ---------------------------------------------------------------------------

CublasLtEngine::~CublasLtEngine() {
    destroy();
}

bool CublasLtEngine::init(size_t workspace_bytes, std::string* err_out) {
    destroy();
    cublasStatus_t st = cublasLtCreate(&handle_);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (err_out) *err_out = std::string("cublasLtCreate failed: ") + cublas_status_str(st);
        return false;
    }
    if (workspace_bytes > 0) {
        cudaError_t cerr = cudaMalloc(&workspace_, workspace_bytes);
        if (cerr != cudaSuccess) {
            if (err_out) *err_out = std::string("CublasLt workspace cudaMalloc failed: ") + cudaGetErrorString(cerr);
            cublasLtDestroy(handle_);
            handle_ = nullptr;
            return false;
        }
        workspace_bytes_ = workspace_bytes;
    }
    return true;
}

void CublasLtEngine::destroy() noexcept {
    algo_cache_.clear();
    if (workspace_) {
        cudaFree(workspace_);
        workspace_ = nullptr;
        workspace_bytes_ = 0;
    }
    if (handle_) {
        cublasLtDestroy(handle_);
        handle_ = nullptr;
    }
}

bool CublasLtEngine::gemm_bf16(
    int M, int N, int K,
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    float alpha,
    float beta,
    const __nv_bfloat16* C,
    cudaStream_t stream,
    std::string* err_out) {
    if (!handle_) {
        if (err_out) *err_out = "CublasLtEngine not initialized";
        return false;
    }
    bool ok = true;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t matA = nullptr;
    cublasLtMatrixLayout_t matB = nullptr;
    cublasLtMatrixLayout_t matC = nullptr;
    cublasLtMatrixLayout_t matD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};

    const cublasOperation_t transA = CUBLAS_OP_T;
    const cublasOperation_t transB = CUBLAS_OP_N;
    const __nv_bfloat16* c_ptr = C ? C : D;
    const AlgoKey key{0, M, N, K};
    auto it = algo_cache_.find(key);

    FK_CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)), err_out, cleanup);

    // Col-major view: D_col[N, M] = alpha * B_col[K, N]^T @ A_col[K, M] + beta * C_col[N, M]
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matA, CUDA_R_16BF, K, N, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matB, CUDA_R_16BF, K, M, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matC, CUDA_R_16BF, N, M, N), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matD, CUDA_R_16BF, N, M, N), err_out, cleanup);

    if (it != algo_cache_.end()) {
        algo = it->second;
    } else {
        cublasLtMatmulHeuristicResult_t heur{};
        int returned_results = 0;
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_)), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
            handle_, desc, matA, matB, matC, matD, pref, 1, &heur, &returned_results), err_out, cleanup);
        if (returned_results == 0) {
            if (err_out) *err_out = "cublasLtMatmulAlgoGetHeuristic returned 0 BF16 algorithms";
            ok = false;
            goto cleanup;
        }
        algo = heur.algo;
        algo_cache_.emplace(key, algo);
    }

    FK_CHECK_CUBLAS(cublasLtMatmul(
        handle_, desc,
        &alpha,
        B, matA,
        A, matB,
        &beta,
        c_ptr, matC,
        D, matD,
        &algo,
        workspace_, workspace_bytes_,
        stream), err_out, cleanup);

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (matD) cublasLtMatrixLayoutDestroy(matD);
    if (matC) cublasLtMatrixLayoutDestroy(matC);
    if (matB) cublasLtMatrixLayoutDestroy(matB);
    if (matA) cublasLtMatrixLayoutDestroy(matA);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return ok;
}

bool CublasLtEngine::gemm_fp8_e4m3(
    int M, int N, int K,
    const __nv_fp8_e4m3* A,
    const __nv_fp8_e4m3* B,
    const float* d_scale_a,
    const float* d_scale_b,
    __nv_bfloat16* D,
    float alpha,
    cudaStream_t stream,
    std::string* err_out) {
    if (!handle_) {
        if (err_out) *err_out = "CublasLtEngine not initialized";
        return false;
    }
    bool ok = true;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t matA = nullptr;
    cublasLtMatrixLayout_t matB = nullptr;
    cublasLtMatrixLayout_t matC = nullptr;
    cublasLtMatrixLayout_t matD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};

    const cublasOperation_t transA = CUBLAS_OP_T;
    const cublasOperation_t transB = CUBLAS_OP_N;
    const float beta = 0.0f;
    const uint8_t fp8_kind = static_cast<uint8_t>(10u + (d_scale_a ? 1u : 0u) + (d_scale_b ? 2u : 0u));
    const AlgoKey key{fp8_kind, M, N, K};
    auto it = algo_cache_.find(key);

    FK_CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)), err_out, cleanup);

    // Note swap: cuBLASLt matA = B, matB = A
    if (d_scale_b) {
        FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)), err_out, cleanup);
    }
    if (d_scale_a) {
        FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)), err_out, cleanup);
    }

    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matA, CUDA_R_8F_E4M3, K, N, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matB, CUDA_R_8F_E4M3, K, M, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matC, CUDA_R_16BF, N, M, N), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matD, CUDA_R_16BF, N, M, N), err_out, cleanup);

    if (it != algo_cache_.end()) {
        algo = it->second;
    } else {
        cublasLtMatmulHeuristicResult_t heur{};
        int returned_results = 0;
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_)), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
            handle_, desc, matA, matB, matC, matD, pref, 1, &heur, &returned_results), err_out, cleanup);
        if (returned_results == 0) {
            if (err_out) *err_out = "cublasLtMatmulAlgoGetHeuristic returned 0 FP8 algorithms";
            ok = false;
            goto cleanup;
        }
        algo = heur.algo;
        algo_cache_.emplace(key, algo);
    }

    FK_CHECK_CUBLAS(cublasLtMatmul(
        handle_, desc,
        &alpha,
        B, matA,
        A, matB,
        &beta,
        D, matC,
        D, matD,
        &algo,
        workspace_, workspace_bytes_,
        stream), err_out, cleanup);

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (matD) cublasLtMatrixLayoutDestroy(matD);
    if (matC) cublasLtMatrixLayoutDestroy(matC);
    if (matB) cublasLtMatrixLayoutDestroy(matB);
    if (matA) cublasLtMatrixLayoutDestroy(matA);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return ok;
}

bool CublasLtEngine::gemm_nvfp4(
    int M, int N, int K,
    const uint8_t* A_fp4,
    const uint8_t* A_scale_swizzled,
    const uint8_t* B_fp4,
    const uint8_t* B_scale_swizzled,
    __nv_bfloat16* D,
    float alpha,
    float beta,
    const __nv_bfloat16* C,
    cudaStream_t stream,
    std::string* err_out) {
    if (!handle_) {
        if (err_out) *err_out = "CublasLtEngine not initialized";
        return false;
    }
    if ((K % 32) != 0) {
        if (err_out) *err_out = "NVFP4 GEMM requires K to be a multiple of 32";
        return false;
    }

    bool ok = true;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t matA = nullptr;
    cublasLtMatrixLayout_t matB = nullptr;
    cublasLtMatrixLayout_t matC = nullptr;
    cublasLtMatrixLayout_t matD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};

    const cublasOperation_t transA = CUBLAS_OP_T;
    const cublasOperation_t transB = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const __nv_bfloat16* c_ptr = C ? C : D;
    const AlgoKey key{2, M, N, K};
    auto it = algo_cache_.find(key);

    FK_CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)), err_out, cleanup);

    // Enable Blackwell 16-element UE4M3 block scaling on both A and B.
    // Remember TN col-major mapping: ltA = B_fp4 [N, K], ltB = A_fp4 [M, K].
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_scale_swizzled, sizeof(B_scale_swizzled)), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_scale_swizzled, sizeof(A_scale_swizzled)), err_out, cleanup);

    // Dimensions & ld are in elements (cuBLASLt accounts for 4-bit packing of CUDA_R_4F_E2M1).
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matA, CUDA_R_4F_E2M1, K, N, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matB, CUDA_R_4F_E2M1, K, M, K), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matC, CUDA_R_16BF, N, M, N), err_out, cleanup);
    FK_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matD, CUDA_R_16BF, N, M, N), err_out, cleanup);

    if (it != algo_cache_.end()) {
        algo = it->second;
    } else {
        cublasLtMatmulHeuristicResult_t heur{};
        int returned_results = 0;
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_)), err_out, cleanup);
        FK_CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
            handle_, desc, matA, matB, matC, matD, pref, 1, &heur, &returned_results), err_out, cleanup);
        if (returned_results == 0) {
            if (err_out) *err_out = "cublasLtMatmulAlgoGetHeuristic returned 0 NVFP4 algorithms";
            ok = false;
            goto cleanup;
        }
        algo = heur.algo;
        algo_cache_.emplace(key, algo);
    }

    FK_CHECK_CUBLAS(cublasLtMatmul(
        handle_, desc,
        &alpha,
        B_fp4, matA,
        A_fp4, matB,
        &beta,
        c_ptr, matC,
        D, matD,
        &algo,
        workspace_, workspace_bytes_,
        stream), err_out, cleanup);

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (matD) cublasLtMatrixLayoutDestroy(matD);
    if (matC) cublasLtMatrixLayoutDestroy(matC);
    if (matB) cublasLtMatrixLayoutDestroy(matB);
    if (matA) cublasLtMatrixLayoutDestroy(matA);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return ok;
}

// ---------------------------------------------------------------------------
// Dynamic Activation Quantization & Fused -> NVFP4 Kernels (E2M1 + Swizzled UE4M3)
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    p[0] = __floats2bfloat162_rn(in[0], in[1]);
    p[1] = __floats2bfloat162_rn(in[2], in[3]);
    p[2] = __floats2bfloat162_rn(in[4], in[5]);
    p[3] = __floats2bfloat162_rn(in[6], in[7]);
    return v;
}

__device__ __forceinline__ void quantize_and_store_nvfp4_16(
    const float vals[16],
    float global_scale,
    float inv_global,
    uint8_t* __restrict__ out_fp4_8bytes,
    uint8_t* __restrict__ dst_scales_swizzled,
    int row,
    int kb,
    int k_tiles,
    bool coalesced_sf4) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    // Desired UE4M3 micro-scale s so that amax / (global_scale * s) <= 6.0 (E2M1 MAXNORM)
    float s_raw = (amax / 6.0f) * inv_global;
    if (s_raw > 448.0f) s_raw = 448.0f;

    __nv_fp8_storage_t s_fp8_bits = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
    s_fp8_bits &= 0x7Fu; // unsigned UE4M3 (non-negative)

    // Reconstruct exact quantized scale to avoid rounding drift when scaling elements.
    __nv_fp8_e4m3 s_fp8_obj;
    s_fp8_obj.__x = s_fp8_bits;
    float s_quant = static_cast<float>(s_fp8_obj) * global_scale;
    float inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;

    if (coalesced_sf4) {
        // 4 consecutive threads (kb = 4*g + 0..3) map to 4 contiguous bytes in Blackwell 128x4 swizzle!
        // Combine via warp shuffle into ONE 32-bit coalesced store (4x fewer L1/L2 scale write transactions).
        uint32_t s0 = static_cast<uint32_t>(s_fp8_bits);
        uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
        uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
        uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
        if ((kb & 3) == 0) {
            uint32_t packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<uint32_t*>(dst_scales_swizzled + nvfp4_swizzle_offset(row, kb, k_tiles)) = packed_sf;
        }
    } else {
        dst_scales_swizzled[nvfp4_swizzle_offset(row, kb, k_tiles)] = static_cast<uint8_t>(s_fp8_bits);
    }

    // Pack 16 elements into 8 bytes (uint2 vectorized store) matching comfy-kitchen HiFirst=true
    // (high nibble = even index 2*j, low nibble = odd index 2*j+1).
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 pair = make_float2(vals[2 * j + 1] * inv_s, vals[2 * j] * inv_s);
        uint32_t packed = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
        w0 |= (packed << (j * 8));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int jj = j + 4;
        float2 pair = make_float2(vals[2 * jj + 1] * inv_s, vals[2 * jj] * inv_s);
        uint32_t packed = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
        w1 |= (packed << (j * 8));
    }
    *reinterpret_cast<uint2*>(out_fp4_8bytes) = make_uint2(w0, w1);
}

__global__ void quantize_bf16_to_nvfp4_vec16_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int rows,
    int k,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global) {
    // 2D grid: blockIdx.y = row, blockIdx.x * blockDim.x + threadIdx.x = kb
    const int row = static_cast<int>(blockIdx.y);
    const int kb  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || kb >= k_sf) return;

    const __nv_bfloat16* in_ptr = src + static_cast<size_t>(row) * k + kb * 16;
    float vals[16];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(in_ptr),     vals);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(in_ptr + 8), vals + 8);

    uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (k >> 1) + kb * 8;
    const bool coalesced_sf4 = ((k_sf & 31) == 0);
    quantize_and_store_nvfp4_16(vals, global_scale, inv_global, out_fp4, dst_scales_swizzled, row, kb, k_tiles, coalesced_sf4);
}

// Fast single-pass register-resident RMSNorm + AdaLN -> NVFP4 kernel for k_sf <= 512 (e.g., H=6144 -> k_sf=384)
__global__ void fused_rmsnorm_adaln_quant_nvfp4_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int hidden_dim,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global,
    bool broadcast_mod,
    float eps,
    bool add_one) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int kb  = tid;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_dim;
    uint4 x_raw0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x_raw1 = make_uint4(0u, 0u, 0u, 0u);
    float local_sq = 0.0f;

    if (kb < k_sf) {
        const __nv_bfloat16* x_ptr = x_row + kb * 16;
        x_raw0 = *reinterpret_cast<const uint4*>(x_ptr);
        x_raw1 = *reinterpret_cast<const uint4*>(x_ptr + 8);
        float tmp[8];
        unpack_bf16x8(x_raw0, tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += tmp[i] * tmp[i];
        unpack_bf16x8(x_raw1, tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += tmp[i] * tmp[i];
    }

    local_sq = warp_reduce_sum(local_sq);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = local_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            inv_rms_shared = rsqrtf(sum / static_cast<float>(hidden_dim) + eps);
        }
    }
    __syncthreads();

    if (kb >= k_sf) return;

    const float inv_rms = inv_rms_shared;
    const size_t mod_offset = broadcast_mod ? 0ULL : static_cast<size_t>(row) * hidden_dim;
    const int col = kb * 16;
    const float w_bias = add_one ? 1.0f : 0.0f;

    float vals[16];
    unpack_bf16x8(x_raw0, vals);
    unpack_bf16x8(x_raw1, vals + 8);

    #pragma unroll
    for (int i = 0; i < 16; ++i) vals[i] *= inv_rms;

    if (weight) {
        float tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + col), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= (tmp[i] + w_bias);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + col + 8), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] *= (tmp[i] + w_bias);
    }
    if (scale) {
        const __nv_bfloat16* sc_ptr = scale + mod_offset + col;
        float tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sc_ptr), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= (1.0f + tmp[i]);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sc_ptr + 8), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] *= (1.0f + tmp[i]);
    }
    if (shift) {
        const __nv_bfloat16* sh_ptr = shift + mod_offset + col;
        float tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_ptr), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] += tmp[i];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_ptr + 8), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] += tmp[i];
    }

    uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (hidden_dim >> 1) + kb * 8;
    quantize_and_store_nvfp4_16(vals, global_scale, inv_global, out_fp4, dst_scales_swizzled, row, kb, k_tiles, (k_sf & 31) == 0);
}

// General fallback for hidden_dim > 8192 (k_sf > 512)
__global__ void fused_rmsnorm_adaln_quant_nvfp4_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int hidden_dim,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global,
    bool broadcast_mod,
    float eps,
    bool add_one) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_dim;

    float local_sq = 0.0f;
    for (int kb = tid; kb < k_sf; kb += stride) {
        const __nv_bfloat16* x_ptr = x_row + kb * 16;
        float tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x_ptr), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += tmp[i] * tmp[i];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x_ptr + 8), tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += tmp[i] * tmp[i];
    }

    local_sq = warp_reduce_sum(local_sq);
    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = local_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) inv_rms_shared = rsqrtf(sum / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const size_t mod_offset = broadcast_mod ? 0ULL : static_cast<size_t>(row) * hidden_dim;
    const float w_bias = add_one ? 1.0f : 0.0f;

    for (int kb = tid; kb < k_sf; kb += stride) {
        const int col = kb * 16;
        float vals[16], w_vals[16], sc_vals[16], sh_vals[16];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x_row + col),     vals);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x_row + col + 8), vals + 8);
        if (weight) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + col),     w_vals);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + col + 8), w_vals + 8);
        }
        if (scale) {
            const __nv_bfloat16* sc_ptr = scale + mod_offset + col;
            unpack_bf16x8(*reinterpret_cast<const uint4*>(sc_ptr),     sc_vals);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(sc_ptr + 8), sc_vals + 8);
        }
        if (shift) {
            const __nv_bfloat16* sh_ptr = shift + mod_offset + col;
            unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_ptr),     sh_vals);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_ptr + 8), sh_vals + 8);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = vals[i] * inv_rms;
            if (weight) v *= (w_vals[i] + w_bias);
            if (scale)  v *= (1.0f + sc_vals[i]);
            if (shift)  v += sh_vals[i];
            vals[i] = v;
        }
        uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (hidden_dim >> 1) + kb * 8;
        quantize_and_store_nvfp4_16(vals, global_scale, inv_global, out_fp4, dst_scales_swizzled, row, kb, k_tiles, false);
    }
}

__global__ void fused_sigmoid_gate_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ attn_out,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int rows,
    int k,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global) {
    const int row = static_cast<int>(blockIdx.y);
    const int kb  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || kb >= k_sf) return;

    const size_t base = static_cast<size_t>(row) * k + kb * 16;
    float vals[16];
    {
        float g_tmp[8], a_tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(gate + base),     g_tmp);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(attn_out + base), a_tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = (1.0f / (1.0f + __expf(-g_tmp[i]))) * a_tmp[i];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(gate + base + 8),     g_tmp);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(attn_out + base + 8), a_tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] = (1.0f / (1.0f + __expf(-g_tmp[i]))) * a_tmp[i];
    }

    uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (k >> 1) + kb * 8;
    quantize_and_store_nvfp4_16(vals, global_scale, inv_global, out_fp4, dst_scales_swizzled, row, kb, k_tiles, (k_sf & 31) == 0);
}

__global__ void fused_swiglu_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int rows,
    int k,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global) {
    const int row = static_cast<int>(blockIdx.y);
    const int kb  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || kb >= k_sf) return;

    const size_t base = static_cast<size_t>(row) * k + kb * 16;
    float vals[16];
    {
        float g_tmp[8], u_tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(gate + base), g_tmp);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(up + base),   u_tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = (g_tmp[i] / (1.0f + __expf(-g_tmp[i]))) * u_tmp[i];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(gate + base + 8), g_tmp);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(up + base + 8),   u_tmp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] = (g_tmp[i] / (1.0f + __expf(-g_tmp[i]))) * u_tmp[i];
    }

    uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (k >> 1) + kb * 8;
    quantize_and_store_nvfp4_16(vals, global_scale, inv_global, out_fp4, dst_scales_swizzled, row, kb, k_tiles, (k_sf & 31) == 0);
}

__global__ void precompute_rope3d_tables_f32_kernel(
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ out_cos,
    float* __restrict__ out_sin,
    int num_tokens,
    int half_dim,
    int d0, int d1, int d2,
    float rope_theta) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_tokens) * half_dim;
    if (idx >= total) return;

    const int tok  = static_cast<int>(idx / half_dim);
    const int pair = static_cast<int>(idx % half_dim);
    const int half_d0 = d0 >> 1;
    const int half_d1 = d1 >> 1;

    int axis_dim = d2;
    int local_pair = pair - (half_d0 + half_d1);
    int pos = pos_ids[tok * 3 + 2];
    if (pair < half_d0) {
        axis_dim = d0;
        local_pair = pair;
        pos = pos_ids[tok * 3 + 0];
    } else if (pair < half_d0 + half_d1) {
        axis_dim = d1;
        local_pair = pair - half_d0;
        pos = pos_ids[tok * 3 + 1];
    }

    if (pos == 0) {
        out_cos[idx] = 1.0f;
        out_sin[idx] = 0.0f;
        return;
    }

    const double exponent = (2.0 * static_cast<double>(local_pair)) / static_cast<double>(axis_dim);
    const double freq = 1.0 / pow(static_cast<double>(rope_theta), exponent);
    const double angle = static_cast<double>(pos) * freq;
    double s, c;
    sincos(angle, &s, &c);
    out_cos[idx] = static_cast<float>(c);
    out_sin[idx] = static_cast<float>(s);
}

// Delta-aware NVFP4 re-quantization used by the LoRA weight-space merge.
//
// Unlike quantize_bf16_to_nvfp4_vec16 (which derives every 16-element micro-scale from the
// block amax), this kernel *keeps the checkpoint's existing UE4M3 block scale* and only
// re-encodes the values on the original E2M1 grid. That makes a dequant -> requant round trip
// bit-exact when no delta was added, and keeps the merge noise at the level of the original
// quantization instead of re-normalizing (and thereby degrading) every block.
//
// A block scale is only grown when the merged values no longer fit the original grid
// (amax > 6 * block_scale * global_scale), and then just enough to avoid E2M1 saturation.
__global__ void requantize_nvfp4_preserving_scales_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales_swizzled,
    int rows,
    int k,
    int k_sf,
    int k_tiles,
    float global_scale,
    float inv_global) {
    const int row = static_cast<int>(blockIdx.y);
    const int kb  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || kb >= k_sf) return;

    const __nv_bfloat16* in_ptr = src + static_cast<size_t>(row) * k + kb * 16;
    float vals[16];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(in_ptr),     vals);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(in_ptr + 8), vals + 8);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    uint8_t* sf_ptr = dst_scales_swizzled + nvfp4_swizzle_offset(row, kb, k_tiles);
    __nv_fp8_e4m3 s_obj;
    s_obj.__x = *sf_ptr;
    float s_quant = static_cast<float>(s_obj) * global_scale;

    // Grow the micro-scale only when the merged block genuinely overflows the original E2M1
    // grid. The 2% margin absorbs the BF16 rounding of the dequantized values (a block whose
    // largest code is 6 dequantizes to 6*s*G +/- 0.2%), so untouched blocks stay bit-exact
    // instead of being re-normalized by one UE4M3 step (~6%).
    if (amax > 6.0f * s_quant * 1.02f) {
        float s_raw = (amax / 6.0f) * inv_global;
        if (s_raw > 448.0f) s_raw = 448.0f;
        __nv_fp8_storage_t nb = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
        __nv_fp8_e4m3 nb_obj;
        nb_obj.__x = nb;
        // Round up until the block fits, so no value saturates at the E2M1 maximum.
        while (nb < 0x7Eu && static_cast<float>(nb_obj) * global_scale * 6.0f < amax) {
            ++nb;
            nb_obj.__x = nb;
        }
        *sf_ptr = static_cast<uint8_t>(nb);
        s_quant = static_cast<float>(nb_obj) * global_scale;
    }

    const float inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;

    uint8_t* out_fp4 = dst_fp4 + static_cast<size_t>(row) * (k >> 1) + kb * 8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 pair = make_float2(vals[2 * j + 1] * inv_s, vals[2 * j] * inv_s);
        uint32_t packed = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
        w0 |= (packed << (j * 8));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int jj = j + 4;
        float2 pair = make_float2(vals[2 * jj + 1] * inv_s, vals[2 * jj] * inv_s);
        uint32_t packed = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
        w1 |= (packed << (j * 8));
    }
    *reinterpret_cast<uint2*>(out_fp4) = make_uint2(w0, w1);
}

} // namespace

void requantize_nvfp4_preserving_scales(
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale,
    cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const float inv_global = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    const int threads = (k_sf >= 256) ? 256 : 128;
    dim3 block(threads);
    dim3 grid((k_sf + threads - 1) / threads, rows);
    requantize_nvfp4_preserving_scales_kernel<<<grid, block, 0, stream>>>(
        src, dst_fp4, dst_scales_swizzled, rows, k, k_sf, k_tiles, global_scale, inv_global);
}

void quantize_bf16_to_nvfp4_vec16(
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale,
    cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const size_t sf_bytes = nvfp4_swizzled_scale_size(rows, k);
    if ((rows % 128) != 0 || ((k / 16) % 4) != 0) {
        cudaMemsetAsync(dst_scales_swizzled, 0, sf_bytes, stream);
    }

    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const float inv_global = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    const int threads = (k_sf >= 256) ? 256 : 128;
    dim3 block(threads);
    dim3 grid((k_sf + threads - 1) / threads, rows);
    quantize_bf16_to_nvfp4_vec16_kernel<<<grid, block, 0, stream>>>(
        src, dst_fp4, dst_scales_swizzled, rows, k, k_sf, k_tiles, global_scale, inv_global);
}

void fused_rmsnorm_adaln_quant_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int hidden_dim,
    float global_scale,
    bool broadcast_mod,
    float eps,
    cudaStream_t stream,
    bool add_one) {
    if (rows <= 0 || hidden_dim <= 0) return;
    const int k_sf = hidden_dim / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const size_t sf_bytes = nvfp4_swizzled_scale_size(rows, hidden_dim);
    if ((rows % 128) != 0 || (k_sf % 4) != 0) {
        cudaMemsetAsync(dst_scales_swizzled, 0, sf_bytes, stream);
    }
    const float inv_global = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    if (k_sf <= 512) {
        const int threads = ((k_sf + 31) / 32) * 32;
        fused_rmsnorm_adaln_quant_nvfp4_fast_kernel<<<rows, threads, 0, stream>>>(
            x, weight, scale, shift, dst_fp4, dst_scales_swizzled,
            hidden_dim, k_sf, k_tiles, global_scale, inv_global, broadcast_mod, eps, add_one);
    } else {
        constexpr int threads = 512;
        fused_rmsnorm_adaln_quant_nvfp4_general_kernel<<<rows, threads, 0, stream>>>(
            x, weight, scale, shift, dst_fp4, dst_scales_swizzled,
            hidden_dim, k_sf, k_tiles, global_scale, inv_global, broadcast_mod, eps, add_one);
    }
}

void fused_sigmoid_gate_quant_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* attn_out,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale,
    cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const size_t sf_bytes = nvfp4_swizzled_scale_size(rows, k);
    if ((rows % 128) != 0 || (k_sf % 4) != 0) {
        cudaMemsetAsync(dst_scales_swizzled, 0, sf_bytes, stream);
    }
    const float inv_global = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    const int threads = (k_sf % 128 == 0 && k_sf <= 512) ? 128 : 256;
    dim3 block(threads);
    dim3 grid((k_sf + threads - 1) / threads, rows);
    fused_sigmoid_gate_quant_nvfp4_kernel<<<grid, block, 0, stream>>>(
        gate, attn_out, dst_fp4, dst_scales_swizzled, rows, k, k_sf, k_tiles, global_scale, inv_global);
}

void fused_swiglu_quant_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale,
    cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int k_sf = k / 16;
    const int k_tiles = (k_sf + 3) / 4;
    const size_t sf_bytes = nvfp4_swizzled_scale_size(rows, k);
    if ((rows % 128) != 0 || (k_sf % 4) != 0) {
        cudaMemsetAsync(dst_scales_swizzled, 0, sf_bytes, stream);
    }
    const float inv_global = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    constexpr int threads = 256;
    dim3 block(threads);
    dim3 grid((k_sf + threads - 1) / threads, rows);
    fused_swiglu_quant_nvfp4_kernel<<<grid, block, 0, stream>>>(
        gate, up, dst_fp4, dst_scales_swizzled, rows, k, k_sf, k_tiles, global_scale, inv_global);
}

void precompute_rope3d_tables_f32(
    const int32_t* pos_ids,
    float* out_cos,
    float* out_sin,
    int num_tokens,
    int head_dim,
    int axis0_dim,
    int axis1_dim,
    int axis2_dim,
    float rope_theta,
    cudaStream_t stream) {
    if (num_tokens <= 0 || head_dim <= 0) return;
    const int half_dim = head_dim >> 1;
    const size_t total = static_cast<size_t>(num_tokens) * half_dim;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    precompute_rope3d_tables_f32_kernel<<<grid, threads, 0, stream>>>(
        pos_ids, out_cos, out_sin, num_tokens, half_dim, axis0_dim, axis1_dim, axis2_dim, rope_theta);
}

// ---------------------------------------------------------------------------
// Fused Krea-2 Kernels
// ---------------------------------------------------------------------------

namespace {

__global__ void fused_rmsnorm_adaln_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out,
    int hidden_dim,
    bool broadcast_mod,
    float eps,
    bool add_one) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int n_vec = hidden_dim >> 3;

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * hidden_dim);
    uint4* out_row = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * hidden_dim);

    float local_sq = 0.0f;
    for (int v = tid; v < n_vec; v += stride) {
        float vals[8];
        unpack_bf16x8(x_row[v], vals);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += vals[i] * vals[i];
    }

    local_sq = warp_reduce_sum(local_sq);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = local_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) inv_rms_shared = rsqrtf(sum / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const size_t mod_offset = broadcast_mod ? 0ULL : static_cast<size_t>(row) * hidden_dim;
    const uint4* w_vec  = weight ? reinterpret_cast<const uint4*>(weight) : nullptr;
    const uint4* sc_vec = scale  ? reinterpret_cast<const uint4*>(scale + mod_offset) : nullptr;
    const uint4* sh_vec = shift  ? reinterpret_cast<const uint4*>(shift + mod_offset) : nullptr;
    const float w_bias = add_one ? 1.0f : 0.0f;

    for (int v = tid; v < n_vec; v += stride) {
        float xv[8], wv[8], scv[8], shv[8];
        unpack_bf16x8(x_row[v], xv);
        if (w_vec)  unpack_bf16x8(w_vec[v], wv);
        if (sc_vec) unpack_bf16x8(sc_vec[v], scv);
        if (sh_vec) unpack_bf16x8(sh_vec[v], shv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = xv[i] * inv_rms;
            if (w_vec)  val *= (wv[i] + w_bias);
            if (sc_vec) val *= (1.0f + scv[i]);
            if (sh_vec) val += shv[i];
            xv[i] = val;
        }
        out_row[v] = pack_bf16x8(xv);
    }
}

__global__ void fused_rmsnorm_adaln_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out,
    int hidden_dim,
    bool broadcast_mod,
    float eps,
    bool add_one) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_dim;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_dim;

    float local_sq = 0.0f;
    for (int c = tid; c < hidden_dim; c += stride) {
        float v = __bfloat162float(x_row[c]);
        local_sq += v * v;
    }

    local_sq = warp_reduce_sum(local_sq);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = local_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            inv_rms_shared = rsqrtf(sum / static_cast<float>(hidden_dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const size_t mod_offset = broadcast_mod ? 0ULL : static_cast<size_t>(row) * hidden_dim;
    const __nv_bfloat16* sc_row = scale ? (scale + mod_offset) : nullptr;
    const __nv_bfloat16* sh_row = shift ? (shift + mod_offset) : nullptr;
    const float w_bias = add_one ? 1.0f : 0.0f;

    for (int c = tid; c < hidden_dim; c += stride) {
        float v = __bfloat162float(x_row[c]) * inv_rms;
        if (weight) v *= (__bfloat162float(weight[c]) + w_bias);
        if (sc_row) v *= (1.0f + __bfloat162float(sc_row[c]));
        if (sh_row) v += __bfloat162float(sh_row[c]);
        out_row[c] = __float2bfloat16(v);
    }
}

// Fast vectorized 1-load, 1-store per-head RMSNorm + 3D-RoPE for head_dim=128, interleaved_pairs=true
__device__ __forceinline__ void apply_rmsnorm_rope3d_head128_vec(
    __nv_bfloat16* __restrict__ vec,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_tok,
    const float* __restrict__ sin_tok,
    bool apply_rope,
    int p0, int p1, int p2,
    int d0, int d1, int d2,
    float rope_theta,
    float eps,
    bool add_one) {
    const int lane = threadIdx.x & 31; // 32 lanes x 4 bf16 = 128 elements (2 adjacent RoPE pairs per lane)
    const float w_bias = add_one ? 1.0f : 0.0f;

    uint2 v_raw = *reinterpret_cast<const uint2*>(vec + lane * 4);
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
    float2 f01 = __bfloat1622float2(vp[0]);
    float2 f23 = __bfloat1622float2(vp[1]);

    float sq = f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float x0 = f01.x * inv_rms;
    float x1 = f01.y * inv_rms;
    float x2 = f23.x * inv_rms;
    float x3 = f23.y * inv_rms;

    if (norm_w) {
        uint2 w_raw = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float2 w01 = __bfloat1622float2(wp[0]);
        float2 w23 = __bfloat1622float2(wp[1]);
        x0 *= (w01.x + w_bias);
        x1 *= (w01.y + w_bias);
        x2 *= (w23.x + w_bias);
        x3 *= (w23.y + w_bias);
    }

    float y0 = x0, y1 = x1, y2 = x2, y3 = x3;
    if (cos_tok && sin_tok) {
        const float2 c01 = *reinterpret_cast<const float2*>(cos_tok + lane * 2);
        const float2 s01 = *reinterpret_cast<const float2*>(sin_tok + lane * 2);
        y0 = x0 * c01.x - x1 * s01.x;
        y1 = x0 * s01.x + x1 * c01.x;
        y2 = x2 * c01.y - x3 * s01.y;
        y3 = x2 * s01.y + x3 * c01.y;
    } else if (apply_rope) {
        const int half_d0 = d0 >> 1;
        const int half_d1 = d1 >> 1;
        auto compute_cs = [&](int pair, float& c, float& s) {
            int axis_dim = d2, local_pair = pair - (half_d0 + half_d1), pos = p2;
            if (pair < half_d0) { axis_dim = d0; local_pair = pair; pos = p0; }
            else if (pair < half_d0 + half_d1) { axis_dim = d1; local_pair = pair - half_d0; pos = p1; }
            if (pos == 0) { c = 1.0f; s = 0.0f; return; }
            const float exponent = (2.0f * static_cast<float>(local_pair)) / static_cast<float>(axis_dim);
            const float angle = static_cast<float>(pos) / powf(rope_theta, exponent);
            sincosf(angle, &s, &c);
        };
        float c0, s0, c1, s1;
        compute_cs(lane * 2 + 0, c0, s0);
        compute_cs(lane * 2 + 1, c1, s1);
        y0 = x0 * c0 - x1 * s0;
        y1 = x0 * s0 + x1 * c0;
        y2 = x2 * c1 - x3 * s1;
        y3 = x2 * s1 + x3 * c1;
    }

    uint2 out_raw;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    op[0] = __floats2bfloat162_rn(y0, y1);
    op[1] = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(vec + lane * 4) = out_raw;
}

__device__ __forceinline__ void apply_rmsnorm_rope3d_head(
    __nv_bfloat16* __restrict__ vec,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_tok,
    const float* __restrict__ sin_tok,
    bool apply_rope,
    int p0, int p1, int p2,
    int head_dim,
    int d0, int d1, int d2,
    float rope_theta,
    float eps,
    bool interleaved_pairs,
    bool add_one) {
    if (head_dim == 128 && interleaved_pairs) {
        apply_rmsnorm_rope3d_head128_vec(
            vec, norm_w, cos_tok, sin_tok, apply_rope, p0, p1, p2, d0, d1, d2, rope_theta, eps, add_one);
        return;
    }
    // General fallback for non-128 head_dim or split-half RoPE
    const int lane = threadIdx.x & 31;
    const float w_bias = add_one ? 1.0f : 0.0f;

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = __bfloat162float(vec[i]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);

    if (!apply_rope && !(cos_tok && sin_tok)) {
        for (int i = lane; i < head_dim; i += 32) {
            float v = __bfloat162float(vec[i]) * inv_rms;
            if (norm_w) v *= (__bfloat162float(norm_w[i]) + w_bias);
            vec[i] = __float2bfloat16(v);
        }
        return;
    }

    const int half_dim = head_dim >> 1;
    const int half_d0 = d0 >> 1;
    const int half_d1 = d1 >> 1;
    for (int pair = lane; pair < half_dim; pair += 32) {
        int axis_dim = 0, local_pair = 0, pos = 0, idx0 = 0, idx1 = 0;

        if (pair < half_d0) {
            axis_dim = d0; local_pair = pair; pos = p0;
            idx0 = interleaved_pairs ? (2 * pair) : local_pair;
            idx1 = interleaved_pairs ? (2 * pair + 1) : (local_pair + half_d0);
        } else if (pair < half_d0 + half_d1) {
            axis_dim = d1; local_pair = pair - half_d0; pos = p1;
            idx0 = interleaved_pairs ? (2 * pair) : (d0 + local_pair);
            idx1 = interleaved_pairs ? (2 * pair + 1) : (d0 + local_pair + half_d1);
        } else {
            axis_dim = d2; local_pair = pair - (half_d0 + half_d1); pos = p2;
            const int half_d2 = d2 >> 1;
            idx0 = interleaved_pairs ? (2 * pair) : (d0 + d1 + local_pair);
            idx1 = interleaved_pairs ? (2 * pair + 1) : (d0 + d1 + local_pair + half_d2);
        }

        float x0 = __bfloat162float(vec[idx0]) * inv_rms;
        float x1 = __bfloat162float(vec[idx1]) * inv_rms;
        if (norm_w) {
            x0 *= (__bfloat162float(norm_w[idx0]) + w_bias);
            x1 *= (__bfloat162float(norm_w[idx1]) + w_bias);
        }

        if (cos_tok && sin_tok) {
            const float c = cos_tok[pair];
            const float s = sin_tok[pair];
            vec[idx0] = __float2bfloat16(x0 * c - x1 * s);
            vec[idx1] = __float2bfloat16(x0 * s + x1 * c);
        } else if (pos == 0) {
            vec[idx0] = __float2bfloat16(x0);
            vec[idx1] = __float2bfloat16(x1);
        } else {
            const float exponent = (2.0f * static_cast<float>(local_pair)) / static_cast<float>(axis_dim);
            const float angle = static_cast<float>(pos) / powf(rope_theta, exponent);
            float s, c;
            sincosf(angle, &s, &c);
            vec[idx0] = __float2bfloat16(x0 * c - x1 * s);
            vec[idx1] = __float2bfloat16(x0 * s + x1 * c);
        }
    }
}

__global__ void fused_qk_norm_rope3d_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int d0, int d1, int d2,
    float rope_theta,
    float eps,
    bool interleaved_pairs,
    bool add_one) {
    // 4 warps per block (128 threads), each warp handles one head of one token.
    const int warp_in_block = threadIdx.x >> 5;
    const int total_heads_per_tok = num_q_heads + num_kv_heads;
    const size_t global_warp = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
    const size_t total_warps = static_cast<size_t>(num_tokens) * total_heads_per_tok;
    if (global_warp >= total_warps) return;

    const int tok = static_cast<int>(global_warp / total_heads_per_tok);
    const int h   = static_cast<int>(global_warp % total_heads_per_tok);

    const bool has_table = (rope_cos != nullptr && rope_sin != nullptr);
    const float* cos_tok = has_table ? (rope_cos + static_cast<size_t>(tok) * (head_dim >> 1)) : nullptr;
    const float* sin_tok = has_table ? (rope_sin + static_cast<size_t>(tok) * (head_dim >> 1)) : nullptr;
    const bool apply_rope = has_table || (pos_ids != nullptr);
    const int p0 = (!has_table && pos_ids) ? pos_ids[tok * 3 + 0] : 0;
    const int p1 = (!has_table && pos_ids) ? pos_ids[tok * 3 + 1] : 0;
    const int p2 = (!has_table && pos_ids) ? pos_ids[tok * 3 + 2] : 0;

    if (h < num_q_heads) {
        __nv_bfloat16* q_vec = q + (static_cast<size_t>(tok) * num_q_heads + h) * head_dim;
        apply_rmsnorm_rope3d_head(
            q_vec, q_norm_w, cos_tok, sin_tok, apply_rope, p0, p1, p2,
            head_dim, d0, d1, d2, rope_theta, eps, interleaved_pairs, add_one);
    } else {
        const int kv_h = h - num_q_heads;
        __nv_bfloat16* k_vec = k + (static_cast<size_t>(tok) * num_kv_heads + kv_h) * head_dim;
        apply_rmsnorm_rope3d_head(
            k_vec, k_norm_w, cos_tok, sin_tok, apply_rope, p0, p1, p2,
            head_dim, d0, d1, d2, rope_theta, eps, interleaved_pairs, add_one);
    }
}

__global__ void fused_swiglu_bf16_vec8_kernel(
    const uint4* __restrict__ gate,
    const uint4* __restrict__ up,
    uint4* __restrict__ out,
    size_t n_vec) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;
    float gv[8], uv[8];
    unpack_bf16x8(gate[idx], gv);
    unpack_bf16x8(up[idx], uv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gv[i] = (gv[i] / (1.0f + __expf(-gv[i]))) * uv[i];
    }
    out[idx] = pack_bf16x8(gv);
}

__global__ void fused_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu_g * u);
}

__global__ void fused_swiglu_packed_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int inter_dim) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * inter_dim;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / inter_dim);
    const int c = static_cast<int>(idx % inter_dim);
    const size_t base = static_cast<size_t>(r) * (2 * inter_dim);
    const float g = __bfloat162float(gate_up[base + c]);
    const float u = __bfloat162float(gate_up[base + inter_dim + c]);
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu_g * u);
}

__global__ void fused_sigmoid_gate_bf16_vec8_kernel(
    const uint4* __restrict__ gate,
    const uint4* __restrict__ attn_out,
    uint4* __restrict__ out,
    size_t n_vec) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;
    float gv[8], av[8];
    unpack_bf16x8(gate[idx], gv);
    unpack_bf16x8(attn_out[idx], av);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gv[i] = (1.0f / (1.0f + __expf(-gv[i]))) * av[i];
    }
    out[idx] = pack_bf16x8(gv);
}

__global__ void fused_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ attn_out,
    __nv_bfloat16* __restrict__ out,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float g = __bfloat162float(gate[idx]);
    const float a = __bfloat162float(attn_out[idx]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(sig * a);
}

__global__ void fused_gated_residual_bf16_vec8_kernel(
    const uint4* __restrict__ residual,
    const uint4* __restrict__ gate,
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    int rows,
    int n_vec_cols,
    bool broadcast_gate) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= n_vec_cols) return;
    const size_t idx = static_cast<size_t>(row) * n_vec_cols + col;
    float rv[8], gv[8], xv[8];
    unpack_bf16x8(residual[idx], rv);
    unpack_bf16x8(broadcast_gate ? gate[col] : gate[idx], gv);
    unpack_bf16x8(x[idx], xv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        rv[i] = rv[i] + gv[i] * xv[i];
    }
    out[idx] = pack_bf16x8(rv);
}

__global__ void fused_gated_residual_bf16_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int hidden_dim,
    bool broadcast_gate) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * hidden_dim;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % hidden_dim);
    const float r = __bfloat162float(residual[idx]);
    const float g = __bfloat162float(broadcast_gate ? gate[c] : gate[idx]);
    const float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16(r + g * v);
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

} // namespace

void fused_rmsnorm_adaln_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    __nv_bfloat16* out,
    int rows,
    int hidden_dim,
    bool broadcast_mod,
    float eps,
    cudaStream_t stream,
    bool add_one) {
    if (rows <= 0 || hidden_dim <= 0) return;
    if ((hidden_dim & 7) == 0 && is_aligned16(x) && is_aligned16(out) &&
        (!weight || is_aligned16(weight)) && (!scale || is_aligned16(scale)) && (!shift || is_aligned16(shift))) {
        const int n_vec = hidden_dim >> 3;
        const int threads = (n_vec >= 512) ? 512 : ((n_vec >= 256) ? 256 : 128);
        fused_rmsnorm_adaln_bf16_vec8_kernel<<<rows, threads, 0, stream>>>(
            x, weight, scale, shift, out, hidden_dim, broadcast_mod, eps, add_one);
        return;
    }
    const int threads = (hidden_dim >= 1024) ? 512 : 256;
    fused_rmsnorm_adaln_bf16_kernel<<<rows, threads, 0, stream>>>(
        x, weight, scale, shift, out, hidden_dim, broadcast_mod, eps, add_one);
}

void fused_qk_norm_rope3d_bf16(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* q_norm_weight,
    const __nv_bfloat16* k_norm_weight,
    const int32_t* pos_ids,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int axis0_dim,
    int axis1_dim,
    int axis2_dim,
    float rope_theta,
    float eps,
    bool interleaved_pairs,
    cudaStream_t stream,
    bool add_one,
    const float* rope_cos,
    const float* rope_sin) {
    if (num_tokens <= 0) return;
    const size_t total_warps = static_cast<size_t>(num_tokens) * (num_q_heads + num_kv_heads);
    constexpr int warps_per_block = 4;
    constexpr int threads = warps_per_block * 32;
    const int grid = static_cast<int>((total_warps + warps_per_block - 1) / warps_per_block);
    fused_qk_norm_rope3d_bf16_kernel<<<grid, threads, 0, stream>>>(
        q, k, q_norm_weight, k_norm_weight, pos_ids, rope_cos, rope_sin,
        num_tokens, num_q_heads, num_kv_heads, head_dim,
        axis0_dim, axis1_dim, axis2_dim, rope_theta, eps, interleaved_pairs, add_one);
}

void fused_swiglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    if ((numel & 7ULL) == 0ULL && is_aligned16(gate) && is_aligned16(up) && is_aligned16(out)) {
        const size_t n_vec = numel >> 3;
        constexpr int threads = 256;
        const int grid = static_cast<int>((n_vec + threads - 1) / threads);
        fused_swiglu_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate), reinterpret_cast<const uint4*>(up),
            reinterpret_cast<uint4*>(out), n_vec);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    fused_swiglu_bf16_kernel<<<grid, threads, 0, stream>>>(gate, up, out, numel);
}

__global__ void fused_swiglu_packed_bf16_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    int rows,
    int inter_vec) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter_vec);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / static_cast<size_t>(inter_vec);
    const size_t c = idx - r * static_cast<size_t>(inter_vec);
    const size_t row_base = r * (static_cast<size_t>(inter_vec) * 2ULL);
    float gv[8], uv[8];
    unpack_bf16x8(gate_up[row_base + c], gv);
    unpack_bf16x8(gate_up[row_base + static_cast<size_t>(inter_vec) + c], uv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gv[i] = (gv[i] / (1.0f + __expf(-gv[i]))) * uv[i];
    }
    out[idx] = pack_bf16x8(gv);
}

__global__ void split_qkv_gate_bf16_vec8_kernel(
    const uint4* __restrict__ qkvg,
    uint4* __restrict__ q,
    uint4* __restrict__ k,
    uint4* __restrict__ v,
    uint4* __restrict__ gate,
    int rows,
    int h_vec,
    int kv_vec) {
    const int tot_vec = h_vec + kv_vec + kv_vec + h_vec;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(tot_vec);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / static_cast<size_t>(tot_vec);
    const int c = static_cast<int>(idx - r * static_cast<size_t>(tot_vec));
    const uint4 val = qkvg[idx];
    if (c < h_vec) {
        q[r * static_cast<size_t>(h_vec) + static_cast<size_t>(c)] = val;
    } else if (c < h_vec + kv_vec) {
        k[r * static_cast<size_t>(kv_vec) + static_cast<size_t>(c - h_vec)] = val;
    } else if (c < h_vec + 2 * kv_vec) {
        v[r * static_cast<size_t>(kv_vec) + static_cast<size_t>(c - h_vec - kv_vec)] = val;
    } else {
        gate[r * static_cast<size_t>(h_vec) + static_cast<size_t>(c - h_vec - 2 * kv_vec)] = val;
    }
}

void fused_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int rows,
    int inter_dim,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * inter_dim;
    if (total == 0) return;
    if ((inter_dim & 7) == 0 && is_aligned16(gate_up) && is_aligned16(out)) {
        const int inter_vec = inter_dim >> 3;
        const size_t n_vec = static_cast<size_t>(rows) * static_cast<size_t>(inter_vec);
        constexpr int threads = 256;
        const int grid = static_cast<int>((n_vec + threads - 1) / threads);
        fused_swiglu_packed_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_up), reinterpret_cast<uint4*>(out), rows, inter_vec);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    fused_swiglu_packed_bf16_kernel<<<grid, threads, 0, stream>>>(gate_up, out, rows, inter_dim);
}

void split_qkv_gate_bf16(
    const __nv_bfloat16* qkvg,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    __nv_bfloat16* gate,
    int rows,
    int H,
    int KV,
    cudaStream_t stream) {
    if (rows <= 0 || H <= 0 || KV <= 0) return;
    const int h_vec = H >> 3;
    const int kv_vec = KV >> 3;
    const size_t n_vec = static_cast<size_t>(rows) * static_cast<size_t>(h_vec + kv_vec + kv_vec + h_vec);
    constexpr int threads = 256;
    const int grid = static_cast<int>((n_vec + threads - 1) / threads);
    split_qkv_gate_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(qkvg),
        reinterpret_cast<uint4*>(q),
        reinterpret_cast<uint4*>(k),
        reinterpret_cast<uint4*>(v),
        reinterpret_cast<uint4*>(gate),
        rows, h_vec, kv_vec);
}

void fused_sigmoid_gate_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* attn_out,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    if ((numel & 7ULL) == 0ULL && is_aligned16(gate) && is_aligned16(attn_out) && is_aligned16(out)) {
        const size_t n_vec = numel >> 3;
        constexpr int threads = 256;
        const int grid = static_cast<int>((n_vec + threads - 1) / threads);
        fused_sigmoid_gate_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate), reinterpret_cast<const uint4*>(attn_out),
            reinterpret_cast<uint4*>(out), n_vec);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    fused_sigmoid_gate_bf16_kernel<<<grid, threads, 0, stream>>>(gate, attn_out, out, numel);
}

void fused_gated_residual_bf16(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int rows,
    int hidden_dim,
    bool broadcast_gate,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * hidden_dim;
    if (total == 0) return;
    if ((hidden_dim & 7) == 0 && rows <= 65535 &&
        is_aligned16(residual) && is_aligned16(gate) && is_aligned16(x) && is_aligned16(out)) {
        const int n_vec_cols = hidden_dim >> 3;
        constexpr int threads = 256;
        dim3 block(threads);
        dim3 grid((n_vec_cols + threads - 1) / threads, rows);
        fused_gated_residual_bf16_vec8_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(residual), reinterpret_cast<const uint4*>(gate),
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(out),
            rows, n_vec_cols, broadcast_gate);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    fused_gated_residual_bf16_kernel<<<grid, threads, 0, stream>>>(
        residual, gate, x, out, rows, hidden_dim, broadcast_gate);
}

// ---------------------------------------------------------------------------
// Krea-2 DiT Helper Kernels
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void add_bias_bf16_vec8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ bias,
    uint4* __restrict__ out,
    int rows,
    int n_vec_cols,
    bool apply_gelu_tanh) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= n_vec_cols) return;
    const size_t idx = static_cast<size_t>(row) * n_vec_cols + col;
    float xv[8], bv[8];
    unpack_bf16x8(x[idx], xv);
    if (bias) unpack_bf16x8(bias[col], bv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = xv[i];
        if (bias) v += bv[i];
        if (apply_gelu_tanh) v = gelu_tanh_f32(v);
        xv[i] = v;
    }
    out[idx] = pack_bf16x8(xv);
}

__global__ void add_bias_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols,
    bool apply_gelu_tanh) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    float v = __bfloat162float(x[idx]);
    if (bias) v += __bfloat162float(bias[c]);
    if (apply_gelu_tanh) v = gelu_tanh_f32(v);
    out[idx] = __float2bfloat16(v);
}

__global__ void gelu_tanh_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    out[idx] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[idx])));
}

__global__ void vec_add_bf16_vec8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    uint4* __restrict__ out,
    size_t n_vec) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;
    float av[8], bv[8];
    unpack_bf16x8(a[idx], av);
    unpack_bf16x8(b[idx], bv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) av[i] += bv[i];
    out[idx] = pack_bf16x8(av);
}

__global__ void vec_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

__global__ void timestep_embedding_bf16_kernel(
    const float* __restrict__ d_t,
    __nv_bfloat16* __restrict__ out_256) {
    const int i = threadIdx.x;
    if (i >= 128) return;
    // freqs[i] = exp(-log(10000.0) * i / 128), args = (t * 1000.0) * freqs[i]
    // Krea-2 mmdit.py: cat(cos(args), sin(args)) -> cos in [0..127], sin in [128..255]
    const float t_scaled = (*d_t) * 1000.0f;
    const float freq = expf(-logf(10000.0f) * static_cast<float>(i) / 128.0f);
    const float arg = t_scaled * freq;
    float s, c;
    sincosf(arg, &s, &c);
    out_256[i]       = __float2bfloat16(c);
    out_256[i + 128] = __float2bfloat16(s);
}

__global__ void txtfusion_project_layers_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_L_12_D,
    const __nv_bfloat16* __restrict__ proj_w_12,
    __nv_bfloat16* __restrict__ out_L_D,
    int L_txt,
    int D) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(L_txt) * D;
    if (idx >= total) return;
    const int tok = static_cast<int>(idx / D);
    const int d   = static_cast<int>(idx % D);
    const __nv_bfloat16* base = in_L_12_D + static_cast<size_t>(tok) * 12ULL * D + d;
    float acc = 0.0f;
    #pragma unroll
    for (int l = 0; l < 12; ++l) {
        acc += __bfloat162float(proj_w_12[l]) * __bfloat162float(base[static_cast<size_t>(l) * D]);
    }
    out_L_D[idx] = __float2bfloat16(acc);
}

__global__ void concat_ctx_img_pad_bf16_vec8_kernel(
    const uint4* __restrict__ ctx,
    int L_txt,
    const uint4* __restrict__ img,
    int L_img,
    uint4* __restrict__ out,
    int L_pad,
    int n_vec_h) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= L_pad || col >= n_vec_h) return;
    const size_t out_idx = static_cast<size_t>(tok) * n_vec_h + col;
    if (tok < L_txt) {
        out[out_idx] = ctx[static_cast<size_t>(tok) * n_vec_h + col];
    } else if (tok < L_txt + L_img) {
        out[out_idx] = img[static_cast<size_t>(tok - L_txt) * n_vec_h + col];
    } else {
        out[out_idx] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void concat_ctx_img_pad_bf16_kernel(
    const __nv_bfloat16* __restrict__ ctx,
    int L_txt,
    const __nv_bfloat16* __restrict__ img,
    int L_img,
    __nv_bfloat16* __restrict__ out,
    int L_pad,
    int H) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(L_pad) * H;
    if (idx >= total) return;
    const int tok = static_cast<int>(idx / H);
    const int c   = static_cast<int>(idx % H);
    if (tok < L_txt) {
        out[idx] = ctx[static_cast<size_t>(tok) * H + c];
    } else if (tok < L_txt + L_img) {
        out[idx] = img[static_cast<size_t>(tok - L_txt) * H + c];
    } else {
        out[idx] = __float2bfloat16(0.0f);
    }
}

__global__ void patchify_f32_to_bf16_kernel(
    const float* __restrict__ latent_f32,
    __nv_bfloat16* __restrict__ tokens_bf16,
    int H_lat,
    int W_lat) {
    const int H_p = H_lat >> 1;
    const int W_p = W_lat >> 1;
    const size_t total = static_cast<size_t>(H_p) * W_p * 64ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int tok  = static_cast<int>(idx >> 6);
    const int feat = static_cast<int>(idx & 63);
    const int py = tok / W_p;
    const int px = tok % W_p;
    const int c  = feat >> 2;
    const int dy = (feat >> 1) & 1;
    const int dx = feat & 1;

    const size_t lat_idx = (static_cast<size_t>(c) * H_lat + (py * 2 + dy)) * W_lat + (px * 2 + dx);
    tokens_bf16[idx] = __float2bfloat16(latent_f32[lat_idx]);
}

__global__ void unpatchify_euler_step_f32_kernel(
    float* __restrict__ latent_f32,
    const __nv_bfloat16* __restrict__ v_tokens_bf16,
    int H_lat,
    int W_lat,
    const float* __restrict__ d_dt) {
    const int H_p = H_lat >> 1;
    const int W_p = W_lat >> 1;
    const size_t total = static_cast<size_t>(H_p) * W_p * 64ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int tok  = static_cast<int>(idx >> 6);
    const int feat = static_cast<int>(idx & 63);
    const int py = tok / W_p;
    const int px = tok % W_p;
    const int c  = feat >> 2;
    const int dy = (feat >> 1) & 1;
    const int dx = feat & 1;

    const size_t lat_idx = (static_cast<size_t>(c) * H_lat + (py * 2 + dy)) * W_lat + (px * 2 + dx);
    const float v = __bfloat162float(v_tokens_bf16[idx]);
    latent_f32[lat_idx] += (*d_dt) * v;
}

__global__ void unpatchify_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ tokens_bf16,
    float* __restrict__ latent_f32,
    int H_lat,
    int W_lat) {
    const int H_p = H_lat >> 1;
    const int W_p = W_lat >> 1;
    const size_t total = static_cast<size_t>(H_p) * W_p * 64ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int tok  = static_cast<int>(idx >> 6);
    const int feat = static_cast<int>(idx & 63);
    const int py = tok / W_p;
    const int px = tok % W_p;
    const int c  = feat >> 2;
    const int dy = (feat >> 1) & 1;
    const int dx = feat & 1;

    const size_t lat_idx = (static_cast<size_t>(c) * H_lat + (py * 2 + dy)) * W_lat + (px * 2 + dx);
    latent_f32[lat_idx] = __bfloat162float(tokens_bf16[idx]);
}

__global__ void cfg_euler_step_f32_kernel(
    float* __restrict__ latent_f32,
    const float* __restrict__ v_cond_f32,
    const float* __restrict__ v_uncond_f32,
    size_t numel,
    float guidance_scale,
    const float* __restrict__ d_dt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float vc = v_cond_f32[idx];
    const float vu = v_uncond_f32[idx];
    const float vg = vc + guidance_scale * (vc - vu);
    latent_f32[idx] += (*d_dt) * vg;
}

} // namespace

void add_bias_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int rows,
    int cols,
    bool apply_gelu_tanh,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * cols;
    if (total == 0) return;
    if ((cols & 7) == 0 && rows <= 65535 &&
        is_aligned16(x) && is_aligned16(out) && (!bias || is_aligned16(bias))) {
        const int n_vec_cols = cols >> 3;
        constexpr int threads = 256;
        dim3 block(threads);
        dim3 grid((n_vec_cols + threads - 1) / threads, rows);
        add_bias_bf16_vec8_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(bias),
            reinterpret_cast<uint4*>(out),
            rows, n_vec_cols, apply_gelu_tanh);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    add_bias_bf16_kernel<<<grid, threads, 0, stream>>>(x, bias, out, rows, cols, apply_gelu_tanh);
}

void gelu_tanh_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    gelu_tanh_bf16_kernel<<<grid, threads, 0, stream>>>(x, out, numel);
}

void vec_add_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0) return;
    if ((numel & 7ULL) == 0ULL && is_aligned16(a) && is_aligned16(b) && is_aligned16(out)) {
        const size_t n_vec = numel >> 3;
        constexpr int threads = 256;
        const int grid = static_cast<int>((n_vec + threads - 1) / threads);
        vec_add_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(out), n_vec);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    vec_add_bf16_kernel<<<grid, threads, 0, stream>>>(a, b, out, numel);
}

void timestep_embedding_bf16(
    const float* d_t,
    __nv_bfloat16* out_256,
    cudaStream_t stream) {
    timestep_embedding_bf16_kernel<<<1, 128, 0, stream>>>(d_t, out_256);
}

void txtfusion_project_layers_bf16(
    const __nv_bfloat16* in_L_12_D,
    const __nv_bfloat16* proj_w_12,
    __nv_bfloat16* out_L_D,
    int L_txt,
    int D,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(L_txt) * D;
    if (total == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    txtfusion_project_layers_bf16_kernel<<<grid, threads, 0, stream>>>(in_L_12_D, proj_w_12, out_L_D, L_txt, D);
}

void concat_ctx_img_pad_bf16(
    const __nv_bfloat16* ctx,
    int L_txt,
    const __nv_bfloat16* img,
    int L_img,
    __nv_bfloat16* out,
    int L_pad,
    int H,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(L_pad) * H;
    if (total == 0) return;
    if ((H & 7) == 0 && L_pad <= 65535 &&
        is_aligned16(ctx) && is_aligned16(img) && is_aligned16(out)) {
        const int n_vec_h = H >> 3;
        constexpr int threads = 256;
        dim3 block(threads);
        dim3 grid((n_vec_h + threads - 1) / threads, L_pad);
        concat_ctx_img_pad_bf16_vec8_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(ctx), L_txt,
            reinterpret_cast<const uint4*>(img), L_img,
            reinterpret_cast<uint4*>(out), L_pad, n_vec_h);
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    concat_ctx_img_pad_bf16_kernel<<<grid, threads, 0, stream>>>(ctx, L_txt, img, L_img, out, L_pad, H);
}

void patchify_f32_to_bf16(
    const float* latent_f32,
    __nv_bfloat16* tokens_bf16,
    int H_lat,
    int W_lat,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(H_lat >> 1) * (W_lat >> 1) * 64ULL;
    if (total == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    patchify_f32_to_bf16_kernel<<<grid, threads, 0, stream>>>(latent_f32, tokens_bf16, H_lat, W_lat);
}

void unpatchify_euler_step_f32(
    float* latent_f32,
    const __nv_bfloat16* v_tokens_bf16,
    int H_lat,
    int W_lat,
    const float* d_dt,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(H_lat >> 1) * (W_lat >> 1) * 64ULL;
    if (total == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    unpatchify_euler_step_f32_kernel<<<grid, threads, 0, stream>>>(latent_f32, v_tokens_bf16, H_lat, W_lat, d_dt);
}

void unpatchify_bf16_to_f32(
    const __nv_bfloat16* tokens_bf16,
    float* latent_f32,
    int H_lat,
    int W_lat,
    cudaStream_t stream) {
    const size_t total = static_cast<size_t>(H_lat >> 1) * (W_lat >> 1) * 64ULL;
    if (total == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    unpatchify_bf16_to_f32_kernel<<<grid, threads, 0, stream>>>(tokens_bf16, latent_f32, H_lat, W_lat);
}

void cfg_euler_step_f32(
    float* latent_f32,
    const float* v_cond_f32,
    const float* v_uncond_f32,
    size_t numel,
    float guidance_scale,
    const float* d_dt,
    cudaStream_t stream) {
    if (numel == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    cfg_euler_step_f32_kernel<<<grid, threads, 0, stream>>>(
        latent_f32, v_cond_f32, v_uncond_f32, numel, guidance_scale, d_dt);
}

__global__ void inpaint_blend_latent_f32_kernel(
    float* __restrict__ latent_f32,
    const float* __restrict__ z0_f32,
    const float* __restrict__ noise_f32,
    const float* __restrict__ mask_hw_f32,
    size_t hw,
    size_t total,
    float sigma_next) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float m = mask_hw_f32[idx % hw];
    const float keep = (1.0f - sigma_next) * z0_f32[idx] + sigma_next * noise_f32[idx];
    latent_f32[idx] = m * latent_f32[idx] + (1.0f - m) * keep;
}

void inpaint_blend_latent_f32(
    float* latent_f32,
    const float* z0_f32,
    const float* noise_f32,
    const float* mask_hw_f32,
    int C,
    int H,
    int W,
    float sigma_next,
    cudaStream_t stream) {
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t total = static_cast<size_t>(C) * hw;
    if (total == 0 || hw == 0) return;
    constexpr int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    inpaint_blend_latent_f32_kernel<<<grid, threads, 0, stream>>>(
        latent_f32, z0_f32, noise_f32, mask_hw_f32, hw, total, sigma_next);
}

// ---------------------------------------------------------------------------
// LoRA Weight-Space Merge Helpers (DType Conversion, Transpose, Global Amax)
// ---------------------------------------------------------------------------

namespace {

__global__ void convert_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void convert_f16_to_bf16_kernel(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(__half2float(src[idx]));
}

__global__ void transpose_bf16_tiled_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int R,
    int K) {
    __shared__ __nv_bfloat16 tile[32][33];

    const int x = static_cast<int>(blockIdx.x) * 32 + threadIdx.x; // col in [0..K-1]
    const int y = static_cast<int>(blockIdx.y) * 32 + threadIdx.y; // row in [0..R-1]
    if (y < R && x < K) {
        tile[threadIdx.y][threadIdx.x] = src[static_cast<size_t>(y) * K + x];
    }
    __syncthreads();

    const int tx = static_cast<int>(blockIdx.y) * 32 + threadIdx.x; // col in dst [0..R-1]
    const int ty = static_cast<int>(blockIdx.x) * 32 + threadIdx.y; // row in dst [0..K-1]
    if (ty < K && tx < R) {
        dst[static_cast<size_t>(ty) * R + tx] = tile[threadIdx.x][threadIdx.y];
    }
}

} // namespace

void convert_to_bf16_gpu(
    const void* src,
    DType src_dtype,
    __nv_bfloat16* dst,
    size_t numel,
    cudaStream_t stream) {
    if (numel == 0 || !src || !dst) return;
    if (src_dtype == DType::BF16) {
        if (src != static_cast<const void*>(dst)) {
            cudaMemcpyAsync(dst, src, numel * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        return;
    }
    constexpr int threads = 256;
    const int grid = static_cast<int>((numel + threads - 1) / threads);
    if (src_dtype == DType::F32) {
        convert_f32_to_bf16_kernel<<<grid, threads, 0, stream>>>(
            static_cast<const float*>(src), dst, numel);
    } else if (src_dtype == DType::F16) {
        convert_f16_to_bf16_kernel<<<grid, threads, 0, stream>>>(
            static_cast<const __half*>(src), dst, numel);
    }
}

void transpose_bf16_gpu(
    const __nv_bfloat16* src_R_K,
    __nv_bfloat16* dst_K_R,
    int R,
    int K,
    cudaStream_t stream) {
    if (R <= 0 || K <= 0 || !src_R_K || !dst_K_R) return;
    dim3 block(32, 32);
    dim3 grid((K + 31) / 32, (R + 31) / 32);
    transpose_bf16_tiled_kernel<<<grid, block, 0, stream>>>(src_R_K, dst_K_R, R, K);
}

void compute_amax_bf16_gpu(
    const __nv_bfloat16* src,
    float* d_amax_out,
    size_t numel,
    cudaStream_t stream) {
    if (!d_amax_out) return;
    cudaMemsetAsync(d_amax_out, 0, sizeof(float), stream);
    if (numel == 0 || !src) return;
    constexpr int threads = 256;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                         ((numel & 7ULL) == 0ULL);
    if (aligned) {
        const size_t n_vec8 = numel >> 3;
        const size_t raw_grid = (n_vec8 + threads - 1) / threads;
        const int red_grid = static_cast<int>(raw_grid < 512ULL ? raw_grid : 512ULL);
        reduce_amax_bf16_vec8_kernel<<<red_grid > 0 ? red_grid : 1, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), n_vec8, reinterpret_cast<unsigned int*>(d_amax_out));
    } else {
        const size_t raw_grid = (numel + threads - 1) / threads;
        const int red_grid = static_cast<int>(raw_grid < 512ULL ? raw_grid : 512ULL);
        reduce_amax_bf16_scalar_kernel<<<red_grid > 0 ? red_grid : 1, threads, 0, stream>>>(
            src, numel, reinterpret_cast<unsigned int*>(d_amax_out));
    }
}

} // namespace fk
