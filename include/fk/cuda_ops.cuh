#pragma once

#include "fk/safetensors.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace fk {

// ---------------------------------------------------------------------------
// Blackwell NVFP4 (CUDA_R_4F_E2M1 + CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
// 128x4 Hardware Tiled Scale Factor Swizzle Helpers
// ---------------------------------------------------------------------------

// Compute required byte size of swizzled UE4M3 scale factor buffer for matrix [rows, k].
// Requires k % 16 == 0. Pads rows up to 128 and (k/16) up to 4.
__host__ __device__ inline size_t nvfp4_swizzled_scale_size(int rows, int k) {
    const size_t m_tiles = (static_cast<size_t>(rows) + 127ULL) / 128ULL;
    const size_t k_sf    = static_cast<size_t>(k) / 16ULL;
    const size_t k_tiles = (k_sf + 3ULL) / 4ULL;
    return m_tiles * k_tiles * 512ULL; // 128 * 4 = 512 bytes per tile
}

// Map logical scale index (row, kb) where 0 <= row < rows and 0 <= kb < k/16
// to physical byte offset in cuBLASLt's 128x4 tiled swizzle layout.
__host__ __device__ inline size_t nvfp4_swizzle_offset(int row, int kb, int k_tiles) {
    const size_t m_tile  = static_cast<size_t>(row) / 128ULL;
    const size_t r_rem   = static_cast<size_t>(row) % 128ULL;
    const size_t m_sub4  = r_rem / 32ULL;
    const size_t m_sub32 = r_rem % 32ULL;
    const size_t k_tile  = static_cast<size_t>(kb) / 4ULL;
    const size_t k_sub4  = static_cast<size_t>(kb) % 4ULL;
    return (((m_tile * static_cast<size_t>(k_tiles) + k_tile) * 32ULL + m_sub32) * 4ULL + m_sub4) * 4ULL + k_sub4;
}

// Host helper to swizzle linear [rows, k/16] UE4M3 scales into cuBLASLt's 128x4 tiled buffer.
// `dst_swizzled` must be at least `nvfp4_swizzled_scale_size(rows, k)` bytes; padding bytes are zeroed.
void swizzle_nvfp4_scales_host(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k);

// GPU kernel to swizzle linear [rows, k/16] F8_E4M3/UE4M3 scales into cuBLASLt's 128x4 tiled layout.
void swizzle_nvfp4_scales_gpu(
    const uint8_t* d_src_linear,
    uint8_t* d_dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream = nullptr);

// GPU kernel to dequantize packed NVFP4 weights (U8 [rows, k/2]) + F8_E4M3 scales
// + FP32 weight_scale_2 into row-major BF16 [rows, k]:
//   w_bf16 = e2m1(nibble) * fp8_e4m3(scale) * weight_scale_2
// Set swizzled_scales = true if d_scales is already in Blackwell 128x4 swizzled layout.
void dequant_nvfp4_to_bf16_gpu(
    const uint8_t* d_fp4,
    const uint8_t* d_scales,
    float weight_scale_2,
    __nv_bfloat16* d_out_bf16,
    int rows,
    int k,
    cudaStream_t stream = nullptr,
    bool swizzled_scales = false);

// Vectorized GPU kernel to dequantize FP8 E4M3 weights (16 elems/thread) into BF16:
//   out_bf16[i] = fp8_e4m3(d_fp8[i]) * weight_scale
void dequant_fp8_e4m3_to_bf16_gpu(
    const uint8_t* d_fp8,
    float weight_scale,
    __nv_bfloat16* d_out_bf16,
    size_t numel,
    cudaStream_t stream = nullptr);

// Dynamic per-tensor BF16 -> FP8 E4M3 activation quantization (zero host sync, CUDA-Graph safe):
//   Computes global amax into *d_amax_scratch, writes *d_scale_out = max(amax / 448.0f, 1e-12f),
//   and quantizes src[numel] -> dst_fp8[numel] using inv_scale = 1.0f / (*d_scale_out).
void quantize_bf16_to_fp8_e4m3_gpu(
    const __nv_bfloat16* src,
    __nv_fp8_e4m3* dst_fp8,
    float* d_amax_scratch,
    float* d_scale_out,
    size_t numel,
    cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// cuBLASLt GEMM Engine (BF16, FP8 E4M3, Blackwell sm_120 NVFP4)
// ---------------------------------------------------------------------------

class CublasLtEngine {
public:
    static constexpr size_t kDefaultWorkspaceBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB

    CublasLtEngine() = default;
    ~CublasLtEngine();

    CublasLtEngine(const CublasLtEngine&) = delete;
    CublasLtEngine& operator=(const CublasLtEngine&) = delete;

    bool init(size_t workspace_bytes = kDefaultWorkspaceBytes, std::string* err_out = nullptr);
    void destroy() noexcept;

    bool is_initialized() const noexcept { return handle_ != nullptr; }
    size_t workspace_bytes() const noexcept { return workspace_bytes_; }

    // Row-major linear projection: D[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
    // All matrices are row-major BF16; accumulation is FP32. C may be nullptr when beta == 0.
    bool gemm_bf16(
        int M, int N, int K,
        const __nv_bfloat16* A,
        const __nv_bfloat16* B,
        __nv_bfloat16* D,
        float alpha = 1.0f,
        float beta = 0.0f,
        const __nv_bfloat16* C = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Row-major FP8 E4M3 linear projection: D_bf16[M, N] = (scale_a * A_fp8[M, K]) @ (scale_b * B_fp8[N, K])^T
    // d_scale_a / d_scale_b are device pointers to FP32 scalar scales (optional; may be nullptr for 1.0).
    bool gemm_fp8_e4m3(
        int M, int N, int K,
        const __nv_fp8_e4m3* A,
        const __nv_fp8_e4m3* B,
        const float* d_scale_a,
        const float* d_scale_b,
        __nv_bfloat16* D,
        float alpha = 1.0f,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

    // Blackwell sm_120 Block-Scaled NVFP4 GEMM:
    //   D_bf16[M, N] = alpha * (dequant(A_fp4, A_scale_swiz) @ dequant(B_fp4, B_scale_swiz)^T) + beta * C_bf16
    // - A_fp4: packed row-major [M, K/2] bytes (CUDA_R_4F_E2M1, low nibble = even col, high nibble = odd col)
    // - A_scale_swizzled: UE4M3 16-elem block scales in cuBLASLt 128x4 swizzled layout for [M, K/16]
    // - B_fp4: packed row-major [N, K/2] bytes (CUDA_R_4F_E2M1)
    // - B_scale_swizzled: UE4M3 16-elem block scales in cuBLASLt 128x4 swizzled layout for [N, K/16]
    // - alpha: product of per-tensor global scales (global_scale_A * global_scale_B)
    // Requirements: K % 32 == 0 (prefer K % 64 == 0), M and N multiples of 16 (cuBLASLt FP4 alignment).
    bool gemm_nvfp4(
        int M, int N, int K,
        const uint8_t* A_fp4,
        const uint8_t* A_scale_swizzled,
        const uint8_t* B_fp4,
        const uint8_t* B_scale_swizzled,
        __nv_bfloat16* D,
        float alpha = 1.0f,
        float beta = 0.0f,
        const __nv_bfloat16* C = nullptr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr);

private:
    struct AlgoKey {
        uint8_t kind = 0; // 0=bf16, 1=fp8, 2=nvfp4
        int M = 0;
        int N = 0;
        int K = 0;
        bool operator==(const AlgoKey& o) const noexcept {
            return kind == o.kind && M == o.M && N == o.N && K == o.K;
        }
    };
    struct AlgoKeyHash {
        size_t operator()(const AlgoKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.kind);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.M);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.N);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.K);
            return h;
        }
    };

    cublasLtHandle_t handle_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache_;
};

// ---------------------------------------------------------------------------
// Dynamic Activation Quantization: BF16 -> NVFP4 (E2M1 + Swizzled UE4M3)
// ---------------------------------------------------------------------------

// Quantizes row-major BF16 `src[rows, k]` into:
//   - `dst_fp4[rows, k/2]` (packed E2M1, 2 values per byte)
//   - `dst_scales_swizzled` (UE4M3 16-element block scales written directly in 128x4 swizzled layout)
// `global_scale` is the tensor-level FP32 scale factor (default 1.0f; encoded values satisfy
//   x_approx = global_scale * ue4m3_block_scale * e2m1_val).
// Requires k % 16 == 0. Zeroes any padded scale lanes automatically.
void quantize_bf16_to_nvfp4_vec16(
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale = 1.0f,
    cudaStream_t stream = nullptr);

// Delta-aware re-quantization for the LoRA weight-space merge: re-encodes `src[rows, k]` (BF16,
// already containing the merged delta) on the *existing* UE4M3 block scales in
// `dst_scales_swizzled`, which are only grown for blocks that no longer fit the E2M1 grid.
// A dequant -> requant round trip without a delta is therefore bit-exact, whereas
// quantize_bf16_to_nvfp4_vec16 re-normalizes every block and loses precision.
void requantize_nvfp4_preserving_scales(
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale,
    cudaStream_t stream = nullptr);

// Fused RMSNorm + AdaLN Modulation -> NVFP4 (E2M1 HiFirst=true + 128x4 Swizzled UE4M3):
// Eliminates writing/re-reading intermediate BF16 tensor [rows, hidden_dim].
// Requires hidden_dim % 16 == 0.
void fused_rmsnorm_adaln_quant_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int hidden_dim,
    float global_scale = 1.0f,
    bool broadcast_mod = true,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool add_one = false);

// Fused Sigmoid Gate -> NVFP4 (E2M1 HiFirst=true + 128x4 Swizzled UE4M3):
//   y = sigmoid(gate) * attn_out -> NVFP4 [rows, k/2] + swizzled scales.
// Requires k % 16 == 0.
void fused_sigmoid_gate_quant_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* attn_out,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale = 1.0f,
    cudaStream_t stream = nullptr);

// Fused SwiGLU -> NVFP4 (E2M1 HiFirst=true + 128x4 Swizzled UE4M3):
//   y = silu(gate) * up -> NVFP4 [rows, k/2] + swizzled scales.
// Requires k % 16 == 0.
void fused_swiglu_quant_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* dst_fp4,
    uint8_t* dst_scales_swizzled,
    int rows,
    int k,
    float global_scale = 1.0f,
    cudaStream_t stream = nullptr);

// Precompute 3-axis RoPE (cos, sin) tables [num_tokens, head_dim/2] FP32 once per sampling run.
void precompute_rope3d_tables_f32(
    const int32_t* pos_ids,
    float* out_cos,
    float* out_sin,
    int num_tokens,
    int head_dim,
    int axis0_dim = 32,
    int axis1_dim = 48,
    int axis2_dim = 48,
    float rope_theta = 1000.0f,
    cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused Krea-2 CUDA Kernels (BF16 I/O, FP32 internal accumulation)
// ---------------------------------------------------------------------------

// Fused RMSNorm + AdaLN Modulation:
//   w_eff = add_one ? (weight + 1.0f) : weight
//   y[r, c] = rmsnorm(x[r, :], w_eff, eps)[c] * (1.0f + scale[mod_r, c]) + shift[mod_r, c]
// - `weight` may be nullptr (parameter-free RMSNorm)
// - `scale` and `shift` may be nullptr (pure RMSNorm, e.g. txtfusion & txtmlp.0)
// - If `broadcast_mod == true`, `scale` and `shift` have shape [1, hidden_dim]; else [rows, hidden_dim].
// - Krea-2 DiT uses add_one = true, eps = 1e-5f.
void fused_rmsnorm_adaln_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    __nv_bfloat16* out,
    int rows,
    int hidden_dim,
    bool broadcast_mod = true,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool add_one = false);

// Fused Per-Head QK-RMSNorm + Optional 3-Axis RoPE (in-place on Q and K):
// - Q: [num_tokens, num_q_heads, head_dim]
// - K: [num_tokens, num_kv_heads, head_dim]
// - q_norm_weight, k_norm_weight: [head_dim] (effective weight is (w + 1) when add_one == true)
// - pos_ids: [num_tokens, 3] int32 coordinates (axis0, axis1, axis2); if nullptr, skips RoPE (txtfusion)
// - axes_dims: {d0, d1, d2} summing to head_dim (Krea-2: {32, 48, 48}, head_dim = 128)
// - interleaved_pairs: true -> rotate adjacent pairs (2i, 2i+1) [Krea-2 complex RoPE];
//                      false -> rotate split halves (i, i + axis_dim/2) within each axis.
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
    int axis0_dim = 32,
    int axis1_dim = 48,
    int axis2_dim = 48,
    float rope_theta = 1000.0f,
    float eps = 1e-6f,
    bool interleaved_pairs = true,
    cudaStream_t stream = nullptr,
    bool add_one = false,
    const float* rope_cos = nullptr,
    const float* rope_sin = nullptr);

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
void fused_swiglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream = nullptr);

// Fused SwiGLU from concatenated [rows, 2 * inter_dim] buffer (first half gate, second half up).
void fused_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int rows,
    int inter_dim,
    cudaStream_t stream = nullptr);

// Split concatenated [rows, H + KV + KV + H] BF16 QKV+Gate projection into separate Q, K, V, Gate tensors.
void split_qkv_gate_bf16(
    const __nv_bfloat16* qkvg,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    __nv_bfloat16* gate,
    int rows,
    int H,
    int KV,
    cudaStream_t stream = nullptr);

// Fused Gated Sigmoid Attention output scaling: out[i] = sigmoid(gate[i]) * attn_out[i]
void fused_sigmoid_gate_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* attn_out,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream = nullptr);

// Fused Gated Residual Add: out[r, c] = residual[r, c] + gate[broadcast ? c : r*H + c] * x[r, c]
void fused_gated_residual_bf16(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int rows,
    int hidden_dim,
    bool broadcast_gate = true,
    cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Krea-2 DiT Helper Kernels (Timestep Emb, Bias+GELU, Add, TextFusion, Patchify)
// ---------------------------------------------------------------------------

// Add row-broadcast bias and optionally apply GELU_tanh in-place or out-of-place:
//   out[r, c] = gelu_tanh(x[r, c] + bias[c])  (or x[r, c] + bias[c])
void add_bias_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int rows,
    int cols,
    bool apply_gelu_tanh = false,
    cudaStream_t stream = nullptr);

// Elementwise GELU_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
void gelu_tanh_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream = nullptr);

// Elementwise BF16 add: out[i] = a[i] + b[i]
void vec_add_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    size_t numel,
    cudaStream_t stream = nullptr);

// Exact Krea-2 sinusoidal timestep embedding from device scalar `d_t`:
//   freqs[i] = exp(-log(10000.0) * i / 128), args = (*d_t * 1000.0) * freqs
//   out[0..127] = cos(args[i]), out[128..255] = sin(args[i])  (COS first, then SIN!)
void timestep_embedding_bf16(
    const float* d_t,
    __nv_bfloat16* out_256,
    cudaStream_t stream = nullptr);

// Collapse 12-layer text fusion tensor [L_txt, 12, D] -> [L_txt, D] using projector weights [1, 12].
void txtfusion_project_layers_bf16(
    const __nv_bfloat16* in_L_12_D,
    const __nv_bfloat16* proj_w_12,
    __nv_bfloat16* out_L_D,
    int L_txt,
    int D,
    cudaStream_t stream = nullptr);

// Concatenate [ctx (L_txt, H), img (L_img, H), zero-pad (L_pad - L_txt - L_img, H)] -> out [L_pad, H].
void concat_ctx_img_pad_bf16(
    const __nv_bfloat16* ctx,
    int L_txt,
    const __nv_bfloat16* img,
    int L_img,
    __nv_bfloat16* out,
    int L_pad,
    int H,
    cudaStream_t stream = nullptr);

// Patchify FP32 latent [16, H_lat, W_lat] -> BF16 tokens [(H_lat/2)*(W_lat/2), 64]
// Exact order: b c (h ph) (w pw) -> b (h w) (c ph pw) with ph=2, pw=2, c=16.
void patchify_f32_to_bf16(
    const float* latent_f32,
    __nv_bfloat16* tokens_bf16,
    int H_lat,
    int W_lat,
    cudaStream_t stream = nullptr);

// Unpatchify BF16 velocity tokens [(H_lat/2)*(W_lat/2), 64] and apply FlowMatch Euler step in-place:
//   latent_f32 += (*d_dt) * unpatchify(v_tokens_bf16)
void unpatchify_euler_step_f32(
    float* latent_f32,
    const __nv_bfloat16* v_tokens_bf16,
    int H_lat,
    int W_lat,
    const float* d_dt,
    cudaStream_t stream = nullptr);

// Unpatchify BF16 tokens [(H_lat/2)*(W_lat/2), 64] -> FP32 latent [16, H_lat, W_lat].
void unpatchify_bf16_to_f32(
    const __nv_bfloat16* tokens_bf16,
    float* latent_f32,
    int H_lat,
    int W_lat,
    cudaStream_t stream = nullptr);

// Fused CFG FlowMatch Euler step in-place on FP32 latent:
//   latent_f32[i] += (*d_dt) * (v_cond[i] + guidance_scale * (v_cond[i] - v_uncond[i]))
void cfg_euler_step_f32(
    float* latent_f32,
    const float* v_cond_f32,
    const float* v_uncond_f32,
    size_t numel,
    float guidance_scale,
    const float* d_dt,
    cudaStream_t stream = nullptr);

// Latent mask inpainting blend (NCHW [C, H, W] FP32, spatial mask [H, W] in [0, 1], 1=regenerate, 0=keep):
// latent[c, y, x] = m * latent[c, y, x] + (1 - m) * ((1 - sigma_next) * z0[c, y, x] + sigma_next * noise[c, y, x])
void inpaint_blend_latent_f32(
    float* latent_f32,
    const float* z0_f32,
    const float* noise_f32,
    const float* mask_hw_f32,
    int C,
    int H,
    int W,
    float sigma_next,
    cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// LoRA Weight-Space Merge Helpers (DType Conversion, Transpose, Global Amax)
// ---------------------------------------------------------------------------

// Convert GPU tensor from F32, F16, or BF16 into BF16.
void convert_to_bf16_gpu(
    const void* src,
    DType src_dtype,
    __nv_bfloat16* dst,
    size_t numel,
    cudaStream_t stream = nullptr);

// Transpose row-major BF16 [R, K] -> [K, R].
void transpose_bf16_gpu(
    const __nv_bfloat16* src_R_K,
    __nv_bfloat16* dst_K_R,
    int R,
    int K,
    cudaStream_t stream = nullptr);

// Compute global max(|src[i]|) of a BF16 tensor into device scalar `*d_amax_out`.
void compute_amax_bf16_gpu(
    const __nv_bfloat16* src,
    float* d_amax_out,
    size_t numel,
    cudaStream_t stream = nullptr);

} // namespace fk
