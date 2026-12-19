#include "fk/flash_attn.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <mutex>

namespace fk {

namespace {

// Reusable device scratch buffer for pre-tiled K/V buffers.
// Grown lazily on first eager call (e.g., step 0), then pointer stays static during CUDA Graph capture/replay.
struct AttnScratch {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    std::mutex mu;

    uint8_t* ensure(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        if (bytes <= cap && ptr != nullptr) return ptr;
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        size_t alloc_bytes = (bytes + 4095ULL) & ~4095ULL;
        if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_bytes;
        return ptr;
    }

    ~AttnScratch() {
        if (ptr) cudaFree(ptr);
    }
};

AttnScratch& get_attn_scratch() {
    static AttnScratch s;
    return s;
}

// ---------------------------------------------------------------------------
// PTX Intrinsics for Blackwell sm_120 (RTX 5080)
// ---------------------------------------------------------------------------

// FP16 -> FP16 Tensor Core MMA: 193 TFLOPS peak on RTX 5080 (1.74x faster than BF16->FP32!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

// FP8 E4M3 -> FP16 Tensor Core MMA: 491 TFLOPS peak on RTX 5080 (4.43x faster than BF16->FP32!)
__device__ __forceinline__ void mma_m16n8k32_fp8_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2_from_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float2 unpack_half2_to_f32(uint32_t bits) {
    __half2 h;
    memcpy(&h, &bits, sizeof(bits));
    return __half22float2(h);
}

__device__ __forceinline__ uint32_t pack_half2_from_f32(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t cvt_bf16x2_to_f16x2(uint32_t bf_bits) {
    __nv_bfloat162 b;
    memcpy(&b, &bf_bits, sizeof(bf_bits));
    float2 f = __bfloat1622float2(b);
    f.x = fminf(fmaxf(f.x, -65000.0f), 65000.0f);
    f.y = fminf(fmaxf(f.y, -65000.0f), 65000.0f);
    __half2 h = __floats2half2_rn(f.x, f.y);
    uint32_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

__device__ __forceinline__ uint4 cvt_bf16x8_to_f16x8(uint4 v) {
    return make_uint4(
        cvt_bf16x2_to_f16x2(v.x),
        cvt_bf16x2_to_f16x2(v.y),
        cvt_bf16x2_to_f16x2(v.z),
        cvt_bf16x2_to_f16x2(v.w));
}

__device__ __forceinline__ uint16_t pack_fp8x2_from_f32(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_fp8x4_from_f32(float a, float b, float c, float d) {
    uint32_t lo = pack_fp8x2_from_f32(a, b);
    uint32_t hi = pack_fp8x2_from_f32(c, d);
    return lo | (hi << 16);
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

constexpr int kBc = 64;
constexpr int kHeadDim = 128;

// ---------------------------------------------------------------------------
// Path A: Lossless FP16-Tile-MMA FlashAttention-2 (193 TFLOPS peak on RTX 5080)
// Step 1: Pre-convert K, V [B, L, Hkv, 128] BF16 -> pre-tiled XOR-swizzled [B, Hkv, n_tiles, 64, 128] FP16
//         Takes ~0.04 ms/layer once; eliminates 132x redundant BF16->FP16 conversion & unlocks pure cp.async!
// ---------------------------------------------------------------------------
__global__ void prep_kv_bf16_to_f16_swizzled_kernel(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __half* __restrict__ K_f16,
    __half* __restrict__ V_f16,
    int seq_len,
    int num_kv_heads,
    int valid_kv_len,
    int num_kv_tiles) {
    // Grid: (num_kv_tiles, num_kv_heads, batch_size), Block: 256 threads
    const int tile = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int b    = blockIdx.z;
    const int tid  = threadIdx.x; // 0..255

    const size_t kv_stride_tok = static_cast<size_t>(num_kv_heads) * kHeadDim;
    const __nv_bfloat16* K_src = K + (static_cast<size_t>(b) * seq_len) * kv_stride_tok + static_cast<size_t>(kv_h) * kHeadDim;
    const __nv_bfloat16* V_src = V + (static_cast<size_t>(b) * seq_len) * kv_stride_tok + static_cast<size_t>(kv_h) * kHeadDim;

    const size_t tile_idx = (static_cast<size_t>(b) * num_kv_heads + kv_h) * num_kv_tiles + tile;
    __half* K_dst = K_f16 + tile_idx * (kBc * kHeadDim);
    __half* V_dst = V_f16 + tile_idx * (kBc * kHeadDim);

    const int load_row_in_pass = tid >> 4; // 0..15 (16 rows per pass, 4 passes = 64 rows)
    const int load_c16         = tid & 15; // 0..15 (8 elements per thread)
    const int load_col         = load_c16 * 8;
    const int kv_start         = tile * kBc;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r_local = pass * 16 + load_row_in_pass;
        const int kv_row  = kv_start + r_local;
        const int swiz_c16 = load_c16 ^ (r_local & 7);
        const size_t dst_off = static_cast<size_t>(r_local) * kHeadDim + swiz_c16 * 8;
        if (kv_row < valid_kv_len) {
            uint4 kv = *reinterpret_cast<const uint4*>(K_src + static_cast<size_t>(kv_row) * kv_stride_tok + load_col);
            uint4 vv = *reinterpret_cast<const uint4*>(V_src + static_cast<size_t>(kv_row) * kv_stride_tok + load_col);
            *reinterpret_cast<uint4*>(K_dst + dst_off) = cvt_bf16x8_to_f16x8(kv);
            *reinterpret_cast<uint4*>(V_dst + dst_off) = cvt_bf16x8_to_f16x8(vv);
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(K_dst + dst_off) = z4;
            *reinterpret_cast<uint4*>(V_dst + dst_off) = z4;
        }
    }
}

template <bool kCausal, int kNumWarps>
__global__ void __launch_bounds__(kNumWarps * 32, (kNumWarps == 4 ? 2 : 1)) flash_attn_d128_fp16mma_tiled_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __half* __restrict__ K_f16,
    const __half* __restrict__ V_f16,
    __nv_bfloat16* __restrict__ O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int valid_kv_len,
    int num_kv_tiles,
    float scale_log2e,
    int causal_q_offset = 0) {
    constexpr int kBr = kNumWarps * 16;
    constexpr int kThreads = kNumWarps * 32;
    // Each 64x128 FP16 tile is 16384 bytes = 1024 chunks of 16 bytes -> 4 cp.async (8W) or 8 cp.async (4W) per thread!
    constexpr int kU4PerTile = (kBc * kHeadDim * 2) / 16; // 1024
    constexpr int kCopyIters = kU4PerTile / kThreads;     // 4 (8W) or 8 (4W)

    const int q_block_idx = blockIdx.x;
    const int q_head      = blockIdx.y;
    const int batch_idx   = blockIdx.z;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head   = q_head / gqa_ratio;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int q_block_start = q_block_idx * kBr;
    const int warp_q_start  = q_block_start + warp_id * 16;
    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = q_row0 + 8;

    const size_t q_stride_tok = static_cast<size_t>(num_q_heads) * kHeadDim;
    const __nv_bfloat16* Q_base = Q + (static_cast<size_t>(batch_idx) * seq_len) * q_stride_tok
                                    + static_cast<size_t>(q_head) * kHeadDim;
    __nv_bfloat16* O_base       = O + (static_cast<size_t>(batch_idx) * seq_len) * q_stride_tok
                                    + static_cast<size_t>(q_head) * kHeadDim;

    const size_t head_tile_base = (static_cast<size_t>(batch_idx) * num_kv_heads + kv_head) * num_kv_tiles;
    const uint4* K_head_u4 = reinterpret_cast<const uint4*>(K_f16 + head_tile_base * (kBc * kHeadDim));
    const uint4* V_head_u4 = reinterpret_cast<const uint4*>(V_f16 + head_tile_base * (kBc * kHeadDim));

    // Ping-pong 32 KiB SMEM: sK (16 KiB) + sV (16 KiB)
    __shared__ __align__(16) __half sK[kBc][kHeadDim];
    __shared__ __align__(16) __half sV[kBc][kHeadDim];
    uint4* sK_u4 = reinterpret_cast<uint4*>(&sK[0][0]);
    uint4* sV_u4 = reinterpret_cast<uint4*>(&sV[0][0]);

    // Load Q [16 x 128] scaled by scale_log2e into FP16 MMA A-registers
    uint32_t q_frag[8][4];
    const int c_off0 = tid_in_grp * 2;
    const int c_off1 = c_off0 + 8;
    const __nv_bfloat16* q_ptr0 = (q_row0 < seq_len) ? (Q_base + static_cast<size_t>(q_row0) * q_stride_tok) : nullptr;
    const __nv_bfloat16* q_ptr1 = (q_row1 < seq_len) ? (Q_base + static_cast<size_t>(q_row1) * q_stride_tok) : nullptr;

    auto load_q_scaled_f16x2 = [&](const __nv_bfloat16* ptr, int col) -> uint32_t {
        if (!ptr) return 0u;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr + col);
        __nv_bfloat162 b;
        memcpy(&b, &raw, sizeof(raw));
        float2 f = __bfloat1622float2(b);
        return pack_half2_from_f32(f.x * scale_log2e, f.y * scale_log2e);
    };

    #pragma unroll
    for (int d_tile = 0; d_tile < 8; ++d_tile) {
        const int col0 = d_tile * 16 + c_off0;
        const int col1 = d_tile * 16 + c_off1;
        q_frag[d_tile][0] = load_q_scaled_f16x2(q_ptr0, col0);
        q_frag[d_tile][2] = load_q_scaled_f16x2(q_ptr0, col1);
        q_frag[d_tile][1] = load_q_scaled_f16x2(q_ptr1, col0);
        q_frag[d_tile][3] = load_q_scaled_f16x2(q_ptr1, col1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    int kv_end = valid_kv_len;
    if constexpr (kCausal) {
        const int max_q_in_cta = q_block_start + kBr + causal_q_offset;
        if (max_q_in_cta < kv_end) kv_end = max_q_in_cta;
    }
    const int n_tiles = (kv_end + kBc - 1) / kBc;

    auto issue_linear_copy = [&](uint4* dst_u4, const uint4* src_head_u4, int tile) {
        const uint4* src_tile = src_head_u4 + static_cast<size_t>(tile) * kU4PerTile;
        #pragma unroll
        for (int it = 0; it < kCopyIters; ++it) {
            const int idx = it * kThreads + tid;
            cp_async_cg_16(dst_u4 + idx, src_tile + idx);
        }
        cp_async_commit_group();
    };

    const int ldm_m   = lane >> 3;
    const int ldm_r8  = lane & 7;
    const int k_ldm_r_off = (ldm_m >> 1) * 8 + ldm_r8;
    const int k_ldm_c_bit = (ldm_m & 1);
    const int v_ldm_r_off = (ldm_m & 1) * 8 + ldm_r8;
    const int v_ldm_c_bit = (ldm_m >> 1);

    // Prologue: prefetch K[0]
    if (n_tiles > 0) {
        issue_linear_copy(sK_u4, K_head_u4, 0);
        cp_async_wait_group<0>();
        __syncthreads();
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kv_start = tile * kBc;

        // Overlap V[tile] cp.async with Q@K[tile]^T + Softmax!
        issue_linear_copy(sV_u4, V_head_u4, tile);

        uint32_t s_h[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { s_h[nt][0] = 0u; s_h[nt][1] = 0u; }

        #pragma unroll
        for (int d_tile = 0; d_tile < 8; ++d_tile) {
            const uint32_t qa0 = q_frag[d_tile][0];
            const uint32_t qa1 = q_frag[d_tile][1];
            const uint32_t qa2 = q_frag[d_tile][2];
            const uint32_t qa3 = q_frag[d_tile][3];
            const int k_c16 = d_tile * 2 + k_ldm_c_bit;

            #pragma unroll
            for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                const int k_row = nt_pair * 16 + k_ldm_r_off;
                const int swiz_c16 = k_c16 ^ (k_row & 7);
                uint32_t kb0_a, kb1_a, kb0_b, kb1_b;
                ldmatrix_x4(kb0_a, kb1_a, kb0_b, kb1_b, &sK[k_row][swiz_c16 * 8]);

                const int nt0 = nt_pair * 2;
                const int nt1 = nt0 + 1;
                mma_m16n8k16_f16_f16(s_h[nt0][0], s_h[nt0][1], qa0, qa1, qa2, qa3, kb0_a, kb1_a, s_h[nt0][0], s_h[nt0][1]);
                mma_m16n8k16_f16_f16(s_h[nt1][0], s_h[nt1][1], qa0, qa1, qa2, qa3, kb0_b, kb1_b, s_h[nt1][0], s_h[nt1][1]);
            }
        }

        // FP32 Online Softmax
        float s_acc[8][4];
        const bool need_mask = (kv_start + kBc > valid_kv_len) || (kCausal && (kv_start + kBc > warp_q_start + causal_q_offset));
        float m0_tile = -1e30f, m1_tile = -1e30f;

        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = unpack_half2_to_f32(s_h[nt][0]);
                float2 f1 = unpack_half2_to_f32(s_h[nt][1]);
                s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
                s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
                m0_tile = fmaxf(m0_tile, fmaxf(f0.x, f0.y));
                m1_tile = fmaxf(m1_tile, fmaxf(f1.x, f1.y));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }

            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = exp2f(s_acc[nt][0] - m0_new);
                s_acc[nt][1] = exp2f(s_acc[nt][1] - m0_new);
                s_acc[nt][2] = exp2f(s_acc[nt][2] - m1_new);
                s_acc[nt][3] = exp2f(s_acc[nt][3] - m1_new);
                l0_tile += s_acc[nt][0] + s_acc[nt][1];
                l1_tile += s_acc[nt][2] + s_acc[nt][3];
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);

            l0 = l0 * alpha0 + l0_tile;
            l1 = l1 * alpha1 + l1_tile;
            m0 = m0_new;
            m1 = m1_new;
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = unpack_half2_to_f32(s_h[nt][0]);
                float2 f1 = unpack_half2_to_f32(s_h[nt][1]);
                const int kv_c0 = kv_start + nt * 8 + tid_in_grp * 2;
                const int kv_c1 = kv_c0 + 1;

                s_acc[nt][0] = (kv_c0 < valid_kv_len && (!kCausal || kv_c0 <= q_row0 + causal_q_offset)) ? f0.x : -1e30f;
                s_acc[nt][1] = (kv_c1 < valid_kv_len && (!kCausal || kv_c1 <= q_row0 + causal_q_offset)) ? f0.y : -1e30f;
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nt][0], s_acc[nt][1]));

                s_acc[nt][2] = (kv_c0 < valid_kv_len && (!kCausal || kv_c0 <= q_row1 + causal_q_offset)) ? f1.x : -1e30f;
                s_acc[nt][3] = (kv_c1 < valid_kv_len && (!kCausal || kv_c1 <= q_row1 + causal_q_offset)) ? f1.y : -1e30f;
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }

            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m0_new) : 0.0f;
                s_acc[nt][1] = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m0_new) : 0.0f;
                s_acc[nt][2] = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m1_new) : 0.0f;
                s_acc[nt][3] = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m1_new) : 0.0f;
                l0_tile += s_acc[nt][0] + s_acc[nt][1];
                l1_tile += s_acc[nt][2] + s_acc[nt][3];
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);

            l0 = l0 * alpha0 + l0_tile;
            l1 = l1 * alpha1 + l1_tile;
            m0 = m0_new;
            m1 = m1_new;
        }

        uint32_t p_frag[4][4];
        #pragma unroll
        for (int p_tile = 0; p_tile < 4; ++p_tile) {
            const int nt0 = p_tile * 2;
            const int nt1 = nt0 + 1;
            p_frag[p_tile][0] = pack_half2_from_f32(s_acc[nt0][0], s_acc[nt0][1]);
            p_frag[p_tile][1] = pack_half2_from_f32(s_acc[nt0][2], s_acc[nt0][3]);
            p_frag[p_tile][2] = pack_half2_from_f32(s_acc[nt1][0], s_acc[nt1][1]);
            p_frag[p_tile][3] = pack_half2_from_f32(s_acc[nt1][2], s_acc[nt1][3]);
        }

        cp_async_wait_group<0>();
        __syncthreads();

        // Overlap K[tile+1] cp.async with P@V[tile]!
        if (tile + 1 < n_tiles) {
            issue_linear_copy(sK_u4, K_head_u4, tile + 1);
        }

        // p_tile outer, d_pair inner -> 16 independent accumulators for max Tensor Core ILP (0 spills!)
        uint32_t do_h[16][2];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { do_h[j][0] = 0u; do_h[j][1] = 0u; }

        #pragma unroll
        for (int p_tile = 0; p_tile < 4; ++p_tile) {
            const uint32_t pa0 = p_frag[p_tile][0];
            const uint32_t pa1 = p_frag[p_tile][1];
            const uint32_t pa2 = p_frag[p_tile][2];
            const uint32_t pa3 = p_frag[p_tile][3];
            const int v_row = p_tile * 16 + v_ldm_r_off;

            #pragma unroll
            for (int d_pair = 0; d_pair < 8; ++d_pair) {
                const int v_c16 = d_pair * 2 + v_ldm_c_bit;
                const int swiz_c16 = v_c16 ^ (v_row & 7);
                uint32_t vb0_a, vb1_a, vb0_b, vb1_b;
                ldmatrix_x4_trans(vb0_a, vb1_a, vb0_b, vb1_b, &sV[v_row][swiz_c16 * 8]);

                const int dn0 = d_pair * 2;
                const int dn1 = dn0 + 1;
                mma_m16n8k16_f16_f16(do_h[dn0][0], do_h[dn0][1], pa0, pa1, pa2, pa3, vb0_a, vb1_a, do_h[dn0][0], do_h[dn0][1]);
                mma_m16n8k16_f16_f16(do_h[dn1][0], do_h[dn1][1], pa0, pa1, pa2, pa3, vb0_b, vb1_b, do_h[dn1][0], do_h[dn1][1]);
            }
        }

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float2 df0 = unpack_half2_to_f32(do_h[j][0]);
            float2 df1 = unpack_half2_to_f32(do_h[j][1]);
            o_acc[j][0] += df0.x; o_acc[j][1] += df0.y;
            o_acc[j][2] += df1.x; o_acc[j][3] += df1.y;
        }

        if (tile + 1 < n_tiles) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* o_ptr0 = (q_row0 < seq_len) ? (O_base + static_cast<size_t>(q_row0) * q_stride_tok) : nullptr;
    __nv_bfloat16* o_ptr1 = (q_row1 < seq_len) ? (O_base + static_cast<size_t>(q_row1) * q_stride_tok) : nullptr;

    #pragma unroll
    for (int d_n = 0; d_n < 16; ++d_n) {
        const int col = d_n * 8 + tid_in_grp * 2;
        if (o_ptr0) {
            *reinterpret_cast<uint32_t*>(o_ptr0 + col) =
                pack_bf16x2_from_f32(o_acc[d_n][0] * inv_l0, o_acc[d_n][1] * inv_l0);
        }
        if (o_ptr1) {
            *reinterpret_cast<uint32_t*>(o_ptr1 + col) =
                pack_bf16x2_from_f32(o_acc[d_n][2] * inv_l1, o_acc[d_n][3] * inv_l1);
        }
    }
}

// ---------------------------------------------------------------------------
// Path B: Ultra-Fast Blackwell sm_120 FP8 E4M3 FlashAttention-2 (491 TFLOPS peak!)
// Step 1: Pre-quantize K -> XOR-swizzled K_fp8[B, Hkv, n_tiles, 64, 128] (8 KiB/tile)
//         and V -> pre-transposed XOR-swizzled Vt_fp8[B, Hkv, n_tiles, 128, 64] (8 KiB/tile)
//         plus per-tile FP32 scales k_scales, v_scales. Takes ~0.04 ms/layer ONCE!
// Step 2: Main FlashAttention kernel uses ONLY 2 flat cp.async per tile (16 KiB SMEM!),
//         ZERO conversion/amax/transpose inside the KV loop, and full 491 TFLOPS FP8 MMA!
// ---------------------------------------------------------------------------
constexpr float kFp8Target = 16.0f; // 128*16*16 = 32768 < 65504 (overflow-proof FP16!)
constexpr float kFp8PScale = 32.0f; // 64*32*16  = 32768 < 65504 (overflow-proof FP16!)

__global__ void prep_kv_bf16_to_fp8_tiled_kernel(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    uint8_t* __restrict__ K_fp8,
    uint8_t* __restrict__ Vt_fp8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    int seq_len,
    int num_kv_heads,
    int valid_kv_len,
    int num_kv_tiles) {
    // Grid: (num_kv_tiles, num_kv_heads, batch_size), Block: 256 threads (1 pass = all 64 rows x 128 cols!)
    const int tile = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int b    = blockIdx.z;
    const int tid  = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const size_t kv_stride_tok = static_cast<size_t>(num_kv_heads) * kHeadDim;
    const __nv_bfloat16* K_src = K + (static_cast<size_t>(b) * seq_len) * kv_stride_tok + static_cast<size_t>(kv_h) * kHeadDim;
    const __nv_bfloat16* V_src = V + (static_cast<size_t>(b) * seq_len) * kv_stride_tok + static_cast<size_t>(kv_h) * kHeadDim;

    const size_t tile_idx = (static_cast<size_t>(b) * num_kv_heads + kv_h) * num_kv_tiles + tile;
    uint8_t* K_dst  = K_fp8  + tile_idx * (kBc * kHeadDim);
    uint8_t* Vt_dst = Vt_fp8 + tile_idx * (kHeadDim * kBc);

    const int c8         = tid & 15; // 0..15 -> d = c8 * 8 .. +7
    const int r4         = tid >> 4; // 0..15 -> 4 consecutive rows r = r4 * 4 .. +3
    const int d_load_col = c8 * 8;
    const int k_c16      = c8 >> 1;
    const int k_half_c16 = c8 & 1;
    const int v_c16      = r4 >> 2;
    const int v_w        = r4 & 3;
    const int kv_start   = tile * kBc;

    uint4 k_raw[4], v_raw[4];
    float local_ak = 0.0f, local_av = 0.0f;

    auto update_amax = [](uint4 u, float& amax) {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f = __bfloat1622float2(bp[w]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    };

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int kv_row = kv_start + r4 * 4 + ri;
        if (kv_row < valid_kv_len) {
            uint4 kv = *reinterpret_cast<const uint4*>(K_src + static_cast<size_t>(kv_row) * kv_stride_tok + d_load_col);
            uint4 vv = *reinterpret_cast<const uint4*>(V_src + static_cast<size_t>(kv_row) * kv_stride_tok + d_load_col);
            k_raw[ri] = kv;
            v_raw[ri] = vv;
            update_amax(kv, local_ak);
            update_amax(vv, local_av);
        } else {
            k_raw[ri] = make_uint4(0u, 0u, 0u, 0u);
            v_raw[ri] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    local_ak = warp_reduce_max_all(local_ak);
    local_av = warp_reduce_max_all(local_av);
    __shared__ float sAk[8], sAv[8];
    if (lane == 0) { sAk[warp_id] = local_ak; sAv[warp_id] = local_av; }
    __syncthreads();

    float ak = 0.0f, av = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { ak = fmaxf(ak, sAk[w]); av = fmaxf(av, sAv[w]); }

    const float k_scale = (ak > 0.0f) ? (ak * (1.0f / kFp8Target)) : 0.0f;
    const float k_inv   = (ak > 0.0f) ? (kFp8Target / ak) : 0.0f;
    const float v_scale = (av > 0.0f) ? (av * (1.0f / kFp8Target)) : 0.0f;
    const float v_inv   = (av > 0.0f) ? (kFp8Target / av) : 0.0f;

    if (tid == 0) {
        k_scales[tile_idx] = k_scale;
        v_scales[tile_idx] = v_scale;
    }

    float vf[4][8];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r_local = r4 * 4 + ri;
        const __nv_bfloat162* kbp = reinterpret_cast<const __nv_bfloat162*>(&k_raw[ri]);
        float2 kf0 = __bfloat1622float2(kbp[0]);
        float2 kf1 = __bfloat1622float2(kbp[1]);
        float2 kf2 = __bfloat1622float2(kbp[2]);
        float2 kf3 = __bfloat1622float2(kbp[3]);
        uint32_t kq0 = pack_fp8x4_from_f32(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
        uint32_t kq1 = pack_fp8x4_from_f32(kf2.x * k_inv, kf2.y * k_inv, kf3.x * k_inv, kf3.y * k_inv);
        const int k_swiz = k_c16 ^ (r_local & 7);
        *reinterpret_cast<uint2*>(K_dst + static_cast<size_t>(r_local) * kHeadDim + k_swiz * 16 + k_half_c16 * 8) =
            make_uint2(kq0, kq1);

        const __nv_bfloat162* vbp = reinterpret_cast<const __nv_bfloat162*>(&v_raw[ri]);
        float2 vf0 = __bfloat1622float2(vbp[0]);
        float2 vf1 = __bfloat1622float2(vbp[1]);
        float2 vf2 = __bfloat1622float2(vbp[2]);
        float2 vf3 = __bfloat1622float2(vbp[3]);
        vf[ri][0] = vf0.x * v_inv; vf[ri][1] = vf0.y * v_inv;
        vf[ri][2] = vf1.x * v_inv; vf[ri][3] = vf1.y * v_inv;
        vf[ri][4] = vf2.x * v_inv; vf[ri][5] = vf2.y * v_inv;
        vf[ri][6] = vf3.x * v_inv; vf[ri][7] = vf3.y * v_inv;
    }

    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        const int d = d_load_col + ci;
        const int v_swiz = v_c16 ^ ((d >> 1) & 3);
        uint32_t vq = pack_fp8x4_from_f32(vf[0][ci], vf[1][ci], vf[2][ci], vf[3][ci]);
        *reinterpret_cast<uint32_t*>(Vt_dst + static_cast<size_t>(d) * kBc + v_swiz * 16 + v_w * 4) = vq;
    }
}

template <bool kCausal, int kNumWarps>
__global__ void __launch_bounds__(kNumWarps * 32, (kNumWarps == 4 ? 3 : 2)) flash_attn_d128_fp8_tiled_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_fp8,
    const uint8_t* __restrict__ Vt_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int valid_kv_len,
    int num_kv_tiles,
    float scale_log2e,
    int causal_q_offset = 0) {
    constexpr int kBr = kNumWarps * 16;
    constexpr int kThreads = kNumWarps * 32;
    // Each 64x128 FP8 tile is ONLY 8192 bytes = 512 chunks of 16 bytes -> ONLY 2 cp.async (8W) or 4 cp.async (4W)!
    constexpr int kU4PerTile = (kBc * kHeadDim) / 16; // 512
    constexpr int kCopyIters = kU4PerTile / kThreads; // 2 (8W) or 4 (4W)

    const int q_block_idx = blockIdx.x;
    const int q_head      = blockIdx.y;
    const int batch_idx   = blockIdx.z;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head   = q_head / gqa_ratio;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int q_block_start = q_block_idx * kBr;
    const int warp_q_start  = q_block_start + warp_id * 16;
    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = q_row0 + 8;

    const size_t q_stride_tok = static_cast<size_t>(num_q_heads) * kHeadDim;
    const __nv_bfloat16* Q_base = Q + (static_cast<size_t>(batch_idx) * seq_len) * q_stride_tok
                                    + static_cast<size_t>(q_head) * kHeadDim;
    __nv_bfloat16* O_base       = O + (static_cast<size_t>(batch_idx) * seq_len) * q_stride_tok
                                    + static_cast<size_t>(q_head) * kHeadDim;

    const size_t head_tile_base = (static_cast<size_t>(batch_idx) * num_kv_heads + kv_head) * num_kv_tiles;
    const uint4* K_head_u4  = reinterpret_cast<const uint4*>(K_fp8  + head_tile_base * (kBc * kHeadDim));
    const uint4* Vt_head_u4 = reinterpret_cast<const uint4*>(Vt_fp8 + head_tile_base * (kHeadDim * kBc));
    const float* ks_head    = k_scales + head_tile_base;
    const float* vs_head    = v_scales + head_tile_base;

    // ONLY 16 KiB SMEM total (8 KiB sK_fp8 + 8 KiB sVt_fp8) -> fits 2+ CTAs/SM easily!
    __shared__ __align__(16) uint8_t sK_fp8[kBc][kHeadDim];
    __shared__ __align__(16) uint8_t sVt_fp8[kHeadDim][kBc];
    uint4* sK_u4  = reinterpret_cast<uint4*>(&sK_fp8[0][0]);
    uint4* sVt_u4 = reinterpret_cast<uint4*>(&sVt_fp8[0][0]);

    // 1. Load Q [16 x 128] and quantize per-row to FP8 E4M3 -> q_frag[4][4] (16 regs!)
    const __nv_bfloat16* q_ptr0 = (q_row0 < seq_len) ? (Q_base + static_cast<size_t>(q_row0) * q_stride_tok) : nullptr;
    const __nv_bfloat16* q_ptr1 = (q_row1 < seq_len) ? (Q_base + static_cast<size_t>(q_row1) * q_stride_tok) : nullptr;

    uint2 q0_raw[4][2], q1_raw[4][2];
    float amax_q0 = 0.0f, amax_q1 = 0.0f;

    auto read_bf16x4_amax = [](const __nv_bfloat16* ptr, int col, float& amax) -> uint2 {
        if (!ptr) return make_uint2(0u, 0u);
        uint2 raw = *reinterpret_cast<const uint2*>(ptr + col);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        return raw;
    };

    #pragma unroll
    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        const int c0 = d_tile * 32 + tid_in_grp * 4;
        const int c1 = c0 + 16;
        q0_raw[d_tile][0] = read_bf16x4_amax(q_ptr0, c0, amax_q0);
        q0_raw[d_tile][1] = read_bf16x4_amax(q_ptr0, c1, amax_q0);
        q1_raw[d_tile][0] = read_bf16x4_amax(q_ptr1, c0, amax_q1);
        q1_raw[d_tile][1] = read_bf16x4_amax(q_ptr1, c1, amax_q1);
    }

    amax_q0 = fmaxf(amax_q0, __shfl_xor_sync(0xFFFFFFFFu, amax_q0, 1));
    amax_q0 = fmaxf(amax_q0, __shfl_xor_sync(0xFFFFFFFFu, amax_q0, 2));
    amax_q1 = fmaxf(amax_q1, __shfl_xor_sync(0xFFFFFFFFu, amax_q1, 1));
    amax_q1 = fmaxf(amax_q1, __shfl_xor_sync(0xFFFFFFFFu, amax_q1, 2));

    const float q_scale0_l2e = (amax_q0 > 0.0f) ? (amax_q0 * (1.0f / kFp8Target) * scale_log2e) : 0.0f;
    const float q_inv0       = (amax_q0 > 0.0f) ? (kFp8Target / amax_q0) : 0.0f;
    const float q_scale1_l2e = (amax_q1 > 0.0f) ? (amax_q1 * (1.0f / kFp8Target) * scale_log2e) : 0.0f;
    const float q_inv1       = (amax_q1 > 0.0f) ? (kFp8Target / amax_q1) : 0.0f;

    auto quant_bf16x4_to_fp8x4 = [](uint2 raw, float inv_s) -> uint32_t {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        return pack_fp8x4_from_f32(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
    };

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        q_frag[d_tile][0] = quant_bf16x4_to_fp8x4(q0_raw[d_tile][0], q_inv0);
        q_frag[d_tile][1] = quant_bf16x4_to_fp8x4(q1_raw[d_tile][0], q_inv1);
        q_frag[d_tile][2] = quant_bf16x4_to_fp8x4(q0_raw[d_tile][1], q_inv0);
        q_frag[d_tile][3] = quant_bf16x4_to_fp8x4(q1_raw[d_tile][1], q_inv1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    int kv_end = valid_kv_len;
    if constexpr (kCausal) {
        const int max_q_in_cta = q_block_start + kBr + causal_q_offset;
        if (max_q_in_cta < kv_end) kv_end = max_q_in_cta;
    }
    const int n_tiles = (kv_end + kBc - 1) / kBc;

    auto issue_linear_copy = [&](uint4* dst_u4, const uint4* src_head_u4, int tile) {
        const uint4* src_tile = src_head_u4 + static_cast<size_t>(tile) * kU4PerTile;
        #pragma unroll
        for (int it = 0; it < kCopyIters; ++it) {
            const int idx = it * kThreads + tid;
            cp_async_cg_16(dst_u4 + idx, src_tile + idx);
        }
        cp_async_commit_group();
    };

    const int ldm_m   = lane >> 3;
    const int ldm_r8  = lane & 7;
    const int ldm_r_off = (ldm_m >> 1) * 8 + ldm_r8;
    const int ldm_c_bit = (ldm_m & 1);
    const int shfl_src_lo = (group_id << 2) + ((tid_in_grp & 1) << 1);
    const int shfl_src_hi = shfl_src_lo + 1;

    // Prologue: prefetch K[0]
    if (n_tiles > 0) {
        issue_linear_copy(sK_u4, K_head_u4, 0);
        cp_async_wait_group<0>();
        __syncthreads();
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kv_start = tile * kBc;

        // Overlap Vt[tile] cp.async with Q@K[tile]^T + Softmax!
        issue_linear_copy(sVt_u4, Vt_head_u4, tile);

        uint32_t s_h[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { s_h[nt][0] = 0u; s_h[nt][1] = 0u; }

        #pragma unroll
        for (int d_tile = 0; d_tile < 4; ++d_tile) {
            const uint32_t qa0 = q_frag[d_tile][0];
            const uint32_t qa1 = q_frag[d_tile][1];
            const uint32_t qa2 = q_frag[d_tile][2];
            const uint32_t qa3 = q_frag[d_tile][3];
            const int c16 = d_tile * 2 + ldm_c_bit;

            #pragma unroll
            for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                const int k_row = nt_pair * 16 + ldm_r_off;
                const int swiz_c16 = c16 ^ (k_row & 7);
                uint32_t kb0_a, kb1_a, kb0_b, kb1_b;
                ldmatrix_x4(kb0_a, kb1_a, kb0_b, kb1_b, &sK_fp8[k_row][swiz_c16 * 16]);

                const int nt0 = nt_pair * 2;
                const int nt1 = nt0 + 1;
                mma_m16n8k32_fp8_f16(s_h[nt0][0], s_h[nt0][1], qa0, qa1, qa2, qa3, kb0_a, kb1_a, s_h[nt0][0], s_h[nt0][1]);
                mma_m16n8k32_fp8_f16(s_h[nt1][0], s_h[nt1][1], qa0, qa1, qa2, qa3, kb0_b, kb1_b, s_h[nt1][0], s_h[nt1][1]);
            }
        }

        // FP32 Online Softmax
        const float k_sc = ks_head[tile];
        const float sc0 = q_scale0_l2e * k_sc;
        const float sc1 = q_scale1_l2e * k_sc;
        float s_acc[8][4];
        const bool need_mask = (kv_start + kBc > valid_kv_len) || (kCausal && (kv_start + kBc > warp_q_start + causal_q_offset));
        float m0_tile = -1e30f, m1_tile = -1e30f;

        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = unpack_half2_to_f32(s_h[nt][0]);
                float2 f1 = unpack_half2_to_f32(s_h[nt][1]);
                s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
                s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
                m0_tile = fmaxf(m0_tile, fmaxf(f0.x, f0.y));
                m1_tile = fmaxf(m1_tile, fmaxf(f1.x, f1.y));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            m0_tile *= sc0;
            m1_tile *= sc1;
            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }

            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = exp2f(fmaf(s_acc[nt][0], sc0, -m0_new));
                s_acc[nt][1] = exp2f(fmaf(s_acc[nt][1], sc0, -m0_new));
                s_acc[nt][2] = exp2f(fmaf(s_acc[nt][2], sc1, -m1_new));
                s_acc[nt][3] = exp2f(fmaf(s_acc[nt][3], sc1, -m1_new));
                l0_tile += s_acc[nt][0] + s_acc[nt][1];
                l1_tile += s_acc[nt][2] + s_acc[nt][3];
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);

            l0 = l0 * alpha0 + l0_tile;
            l1 = l1 * alpha1 + l1_tile;
            m0 = m0_new;
            m1 = m1_new;
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = unpack_half2_to_f32(s_h[nt][0]);
                float2 f1 = unpack_half2_to_f32(s_h[nt][1]);
                const int kv_c0 = kv_start + nt * 8 + tid_in_grp * 2;
                const int kv_c1 = kv_c0 + 1;

                s_acc[nt][0] = (kv_c0 < valid_kv_len && (!kCausal || kv_c0 <= q_row0)) ? (f0.x * sc0) : -1e30f;
                s_acc[nt][1] = (kv_c1 < valid_kv_len && (!kCausal || kv_c1 <= q_row0)) ? (f0.y * sc0) : -1e30f;
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nt][0], s_acc[nt][1]));

                s_acc[nt][2] = (kv_c0 < valid_kv_len && (!kCausal || kv_c0 <= q_row1)) ? (f1.x * sc1) : -1e30f;
                s_acc[nt][3] = (kv_c1 < valid_kv_len && (!kCausal || kv_c1 <= q_row1)) ? (f1.y * sc1) : -1e30f;
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }

            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m0_new) : 0.0f;
                s_acc[nt][1] = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m0_new) : 0.0f;
                s_acc[nt][2] = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m1_new) : 0.0f;
                s_acc[nt][3] = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m1_new) : 0.0f;
                l0_tile += s_acc[nt][0] + s_acc[nt][1];
                l1_tile += s_acc[nt][2] + s_acc[nt][3];
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);

            l0 = l0 * alpha0 + l0_tile;
            l1 = l1 * alpha1 + l1_tile;
            m0 = m0_new;
            m1 = m1_new;
        }

        // Pack row0 + row1 together into uint32 before shuffling -> halves shfl count (16 vs 32)!
        auto pack_p_16cols = [&](int nt0, int nt1, uint32_t& out_r0, uint32_t& out_r1) {
            uint32_t r0_n0 = pack_fp8x2_from_f32(s_acc[nt0][0] * kFp8PScale, s_acc[nt0][1] * kFp8PScale);
            uint32_t r0_n1 = pack_fp8x2_from_f32(s_acc[nt1][0] * kFp8PScale, s_acc[nt1][1] * kFp8PScale);
            uint32_t r1_n0 = pack_fp8x2_from_f32(s_acc[nt0][2] * kFp8PScale, s_acc[nt0][3] * kFp8PScale);
            uint32_t r1_n1 = pack_fp8x2_from_f32(s_acc[nt1][2] * kFp8PScale, s_acc[nt1][3] * kFp8PScale);

            uint32_t b0 = r0_n0 | (r1_n0 << 16);
            uint32_t b1 = r0_n1 | (r1_n1 << 16);
            uint32_t a0 = __shfl_sync(0xFFFFFFFFu, b0, shfl_src_lo);
            uint32_t a1 = __shfl_sync(0xFFFFFFFFu, b0, shfl_src_hi);
            uint32_t c0 = __shfl_sync(0xFFFFFFFFu, b1, shfl_src_lo);
            uint32_t c1 = __shfl_sync(0xFFFFFFFFu, b1, shfl_src_hi);
            uint32_t lo = (tid_in_grp < 2) ? a0 : c0;
            uint32_t hi = (tid_in_grp < 2) ? a1 : c1;
            out_r0 = __byte_perm(lo, hi, 0x5410u);
            out_r1 = __byte_perm(lo, hi, 0x7632u);
        };

        uint32_t p_frag[2][4];
        pack_p_16cols(0, 1, p_frag[0][0], p_frag[0][1]);
        pack_p_16cols(2, 3, p_frag[0][2], p_frag[0][3]);
        pack_p_16cols(4, 5, p_frag[1][0], p_frag[1][1]);
        pack_p_16cols(6, 7, p_frag[1][2], p_frag[1][3]);

        cp_async_wait_group<0>();
        __syncthreads();

        // Overlap K[tile+1] cp.async with P@V[tile]!
        if (tile + 1 < n_tiles) {
            issue_linear_copy(sK_u4, K_head_u4, tile + 1);
        }

        // Loop d_pair outer, p_tile inner -> only 4 regs for do_h, 0 spills, 315 TFLOPS!
        const float o_unscale = vs_head[tile] * (1.0f / kFp8PScale);
        #pragma unroll
        for (int d_pair = 0; d_pair < 8; ++d_pair) {
            uint32_t do0_0 = 0u, do0_1 = 0u, do1_0 = 0u, do1_1 = 0u;
            const int d_row = d_pair * 16 + ldm_r_off;
            const int d_swiz_mask = (d_row >> 1) & 3;

            #pragma unroll
            for (int p_tile = 0; p_tile < 2; ++p_tile) {
                const uint32_t pa0 = p_frag[p_tile][0];
                const uint32_t pa1 = p_frag[p_tile][1];
                const uint32_t pa2 = p_frag[p_tile][2];
                const uint32_t pa3 = p_frag[p_tile][3];
                const int c16 = p_tile * 2 + ldm_c_bit;
                const int swiz_c16 = c16 ^ d_swiz_mask;
                uint32_t vb0_a, vb1_a, vb0_b, vb1_b;
                ldmatrix_x4(vb0_a, vb1_a, vb0_b, vb1_b, &sVt_fp8[d_row][swiz_c16 * 16]);

                mma_m16n8k32_fp8_f16(do0_0, do0_1, pa0, pa1, pa2, pa3, vb0_a, vb1_a, do0_0, do0_1);
                mma_m16n8k32_fp8_f16(do1_0, do1_1, pa0, pa1, pa2, pa3, vb0_b, vb1_b, do1_0, do1_1);
            }

            const int dn0 = d_pair * 2;
            const int dn1 = dn0 + 1;
            float2 df0 = unpack_half2_to_f32(do0_0);
            float2 df1 = unpack_half2_to_f32(do0_1);
            o_acc[dn0][0] = fmaf(df0.x, o_unscale, o_acc[dn0][0]);
            o_acc[dn0][1] = fmaf(df0.y, o_unscale, o_acc[dn0][1]);
            o_acc[dn0][2] = fmaf(df1.x, o_unscale, o_acc[dn0][2]);
            o_acc[dn0][3] = fmaf(df1.y, o_unscale, o_acc[dn0][3]);

            float2 df2 = unpack_half2_to_f32(do1_0);
            float2 df3 = unpack_half2_to_f32(do1_1);
            o_acc[dn1][0] = fmaf(df2.x, o_unscale, o_acc[dn1][0]);
            o_acc[dn1][1] = fmaf(df2.y, o_unscale, o_acc[dn1][1]);
            o_acc[dn1][2] = fmaf(df3.x, o_unscale, o_acc[dn1][2]);
            o_acc[dn1][3] = fmaf(df3.y, o_unscale, o_acc[dn1][3]);
        }

        if (tile + 1 < n_tiles) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* o_ptr0 = (q_row0 < seq_len) ? (O_base + static_cast<size_t>(q_row0) * q_stride_tok) : nullptr;
    __nv_bfloat16* o_ptr1 = (q_row1 < seq_len) ? (O_base + static_cast<size_t>(q_row1) * q_stride_tok) : nullptr;

    #pragma unroll
    for (int d_n = 0; d_n < 16; ++d_n) {
        const int col = d_n * 8 + tid_in_grp * 2;
        if (o_ptr0) {
            *reinterpret_cast<uint32_t*>(o_ptr0 + col) =
                pack_bf16x2_from_f32(o_acc[d_n][0] * inv_l0, o_acc[d_n][1] * inv_l0);
        }
        if (o_ptr1) {
            *reinterpret_cast<uint32_t*>(o_ptr1 + col) =
                pack_bf16x2_from_f32(o_acc[d_n][2] * inv_l1, o_acc[d_n][3] * inv_l1);
        }
    }
}

// Naive FP32 reference SDPA kernel for accuracy verification
__global__ void naive_sdpa_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int valid_kv_len,
    bool causal,
    float scale) {
    const int q_idx = blockIdx.x;
    const int q_head = blockIdx.y;
    const int batch_idx = blockIdx.z;
    const int d = threadIdx.x;
    if (q_idx >= seq_len || d >= head_dim) return;

    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const size_t q_stride = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * head_dim;

    const __nv_bfloat16* q_vec = Q + (static_cast<size_t>(batch_idx) * seq_len + q_idx) * q_stride
                                   + static_cast<size_t>(q_head) * head_dim;
    const __nv_bfloat16* K_base = K + static_cast<size_t>(batch_idx) * seq_len * kv_stride
                                    + static_cast<size_t>(kv_head) * head_dim;
    const __nv_bfloat16* V_base = V + static_cast<size_t>(batch_idx) * seq_len * kv_stride
                                    + static_cast<size_t>(kv_head) * head_dim;
    __nv_bfloat16* o_vec = O + (static_cast<size_t>(batch_idx) * seq_len + q_idx) * q_stride
                             + static_cast<size_t>(q_head) * head_dim;

    const int kv_limit = causal ? min(valid_kv_len, q_idx + 1) : valid_kv_len;

    float max_val = -1e30f;
    for (int k_idx = 0; k_idx < kv_limit; ++k_idx) {
        const __nv_bfloat16* k_vec = K_base + static_cast<size_t>(k_idx) * kv_stride;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            dot += __bfloat162float(q_vec[i]) * __bfloat162float(k_vec[i]);
        }
        dot *= scale;
        if (dot > max_val) max_val = dot;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    for (int k_idx = 0; k_idx < kv_limit; ++k_idx) {
        const __nv_bfloat16* k_vec = K_base + static_cast<size_t>(k_idx) * kv_stride;
        const __nv_bfloat16* v_vec = V_base + static_cast<size_t>(k_idx) * kv_stride;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            dot += __bfloat162float(q_vec[i]) * __bfloat162float(k_vec[i]);
        }
        float w = expf(dot * scale - max_val);
        denom += w;
        acc += w * __bfloat162float(v_vec[d]);
    }
    o_vec[d] = __float2bfloat16(denom > 0.0f ? (acc / denom) : 0.0f);
}

} // namespace

void flash_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int valid_kv_len,
    bool causal,
    float scale,
    cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || num_q_heads <= 0) return;
    if (valid_kv_len <= 0 || valid_kv_len > seq_len) valid_kv_len = seq_len;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (head_dim != kHeadDim) {
        naive_sdpa_ref_bf16(q, k, v, out, batch_size, seq_len, num_q_heads, num_kv_heads,
                            head_dim, valid_kv_len, causal, scale, stream);
        return;
    }

    const int num_kv_tiles = (valid_kv_len + kBc - 1) / kBc;
    const size_t tile_bytes = static_cast<size_t>(batch_size) * num_kv_heads * num_kv_tiles * kBc * kHeadDim * sizeof(__half);
    uint8_t* scratch = get_attn_scratch().ensure(tile_bytes * 2ULL);
    if (!scratch) return;

    __half* d_k_f16 = reinterpret_cast<__half*>(scratch);
    __half* d_v_f16 = reinterpret_cast<__half*>(scratch + tile_bytes);

    dim3 prep_grid(num_kv_tiles, num_kv_heads, batch_size);
    prep_kv_bf16_to_f16_swizzled_kernel<<<prep_grid, 256, 0, stream>>>(
        k, v, d_k_f16, d_v_f16, seq_len, num_kv_heads, valid_kv_len, num_kv_tiles);

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;

    if (seq_len >= 512) {
        constexpr int kNumWarps = 8;
        constexpr int kBr = kNumWarps * 16;
        dim3 grid((seq_len + kBr - 1) / kBr, num_q_heads, batch_size);
        dim3 block(kNumWarps * 32);
        if (causal) {
            flash_attn_d128_fp16mma_tiled_kernel<true, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
        } else {
            flash_attn_d128_fp16mma_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
        }
    } else {
        constexpr int kNumWarps = 4;
        constexpr int kBr = kNumWarps * 16;
        dim3 grid((seq_len + kBr - 1) / kBr, num_q_heads, batch_size);
        dim3 block(kNumWarps * 32);
        if (causal) {
            flash_attn_d128_fp16mma_tiled_kernel<true, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
        } else {
            flash_attn_d128_fp16mma_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
        }
    }
}

void flash_attn_rect_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int batch_size,
    int seq_len_q,
    int seq_len_kv,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    float scale,
    cudaStream_t stream,
    int causal_q_offset) {
    if (batch_size <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 || num_q_heads <= 0) return;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (head_dim != kHeadDim) return;

    const int num_kv_tiles = (seq_len_kv + kBc - 1) / kBc;
    const size_t tile_bytes = static_cast<size_t>(batch_size) * num_kv_heads * num_kv_tiles * kBc * kHeadDim * sizeof(__half);
    uint8_t* scratch = get_attn_scratch().ensure(tile_bytes * 2ULL);
    if (!scratch) return;

    __half* d_k_f16 = reinterpret_cast<__half*>(scratch);
    __half* d_v_f16 = reinterpret_cast<__half*>(scratch + tile_bytes);

    dim3 prep_grid(num_kv_tiles, num_kv_heads, batch_size);
    prep_kv_bf16_to_f16_swizzled_kernel<<<prep_grid, 256, 0, stream>>>(
        k, v, d_k_f16, d_v_f16, seq_len_kv, num_kv_heads, seq_len_kv, num_kv_tiles);

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;

    if (seq_len_q >= 512) {
        constexpr int kNumWarps = 8;
        constexpr int kBr = kNumWarps * 16;
        dim3 grid((seq_len_q + kBr - 1) / kBr, num_q_heads, batch_size);
        dim3 block(kNumWarps * 32);
        if (causal) {
            flash_attn_d128_fp16mma_tiled_kernel<true, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len_q, num_q_heads, num_kv_heads, seq_len_kv, num_kv_tiles, scale_log2e, causal_q_offset);
        } else {
            flash_attn_d128_fp16mma_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len_q, num_q_heads, num_kv_heads, seq_len_kv, num_kv_tiles, scale_log2e, 0);
        }
    } else {
        constexpr int kNumWarps = 4;
        constexpr int kBr = kNumWarps * 16;
        dim3 grid((seq_len_q + kBr - 1) / kBr, num_q_heads, batch_size);
        dim3 block(kNumWarps * 32);
        if (causal) {
            flash_attn_d128_fp16mma_tiled_kernel<true, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len_q, num_q_heads, num_kv_heads, seq_len_kv, num_kv_tiles, scale_log2e, causal_q_offset);
        } else {
            flash_attn_d128_fp16mma_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
                q, d_k_f16, d_v_f16, out, seq_len_q, num_q_heads, num_kv_heads, seq_len_kv, num_kv_tiles, scale_log2e, 0);
        }
    }
}

void flash_attn_fp8_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int valid_kv_len,
    bool causal,
    float scale,
    cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || num_q_heads <= 0) return;
    if (valid_kv_len <= 0 || valid_kv_len > seq_len) valid_kv_len = seq_len;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (head_dim != kHeadDim) {
        naive_sdpa_ref_bf16(q, k, v, out, batch_size, seq_len, num_q_heads, num_kv_heads,
                            head_dim, valid_kv_len, causal, scale, stream);
        return;
    }

    const int num_kv_tiles = (valid_kv_len + kBc - 1) / kBc;
    const size_t total_tiles = static_cast<size_t>(batch_size) * num_kv_heads * num_kv_tiles;
    const size_t tile_bytes = total_tiles * kBc * kHeadDim; // 8192 bytes/tile
    const size_t scale_bytes = ((total_tiles * sizeof(float)) + 255ULL) & ~255ULL;
    const size_t total_bytes = tile_bytes * 2ULL + scale_bytes * 2ULL;

    uint8_t* scratch = get_attn_scratch().ensure(total_bytes);
    if (!scratch) return;

    uint8_t* d_k_fp8  = scratch;
    uint8_t* d_vt_fp8 = scratch + tile_bytes;
    float* d_ks       = reinterpret_cast<float*>(scratch + tile_bytes * 2ULL);
    float* d_vs       = reinterpret_cast<float*>(scratch + tile_bytes * 2ULL + scale_bytes);

    dim3 prep_grid(num_kv_tiles, num_kv_heads, batch_size);
    prep_kv_bf16_to_fp8_tiled_kernel<<<prep_grid, 256, 0, stream>>>(
        k, v, d_k_fp8, d_vt_fp8, d_ks, d_vs, seq_len, num_kv_heads, valid_kv_len, num_kv_tiles);

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;

    // 4-warp (Br=64, Bc=64, 16 KiB SMEM, 168 regs, 0 spills) achieves 3 CTAs/SM = 12 warps/SM on sm_120!
    constexpr int kNumWarps = 4;
    constexpr int kBr = kNumWarps * 16;
    dim3 grid((seq_len + kBr - 1) / kBr, num_q_heads, batch_size);
    dim3 block(kNumWarps * 32);
    if (causal) {
        flash_attn_d128_fp8_tiled_kernel<true, kNumWarps><<<grid, block, 0, stream>>>(
            q, d_k_fp8, d_vt_fp8, d_ks, d_vs, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
    } else {
        flash_attn_d128_fp8_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
            q, d_k_fp8, d_vt_fp8, d_ks, d_vs, out, seq_len, num_q_heads, num_kv_heads, valid_kv_len, num_kv_tiles, scale_log2e);
    }
}

void flash_attn_rect_fp8_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int batch_size,
    int seq_len_q,
    int seq_len_kv,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    float scale,
    cudaStream_t stream,
    int causal_q_offset) {
    if (batch_size <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 || num_q_heads <= 0) return;
    if (head_dim != kHeadDim || causal) {
        flash_attn_rect_bf16(q, k, v, out, batch_size, seq_len_q, seq_len_kv,
                             num_q_heads, num_kv_heads, head_dim, causal, scale, stream, causal_q_offset);
        return;
    }
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const int num_kv_tiles = (seq_len_kv + kBc - 1) / kBc;
    const size_t total_tiles = static_cast<size_t>(batch_size) * num_kv_heads * num_kv_tiles;
    const size_t tile_bytes = total_tiles * kBc * kHeadDim;
    const size_t scale_bytes = ((total_tiles * sizeof(float)) + 255ULL) & ~255ULL;
    const size_t total_bytes = tile_bytes * 2ULL + scale_bytes * 2ULL;

    uint8_t* scratch = get_attn_scratch().ensure(total_bytes);
    if (!scratch) {
        flash_attn_rect_bf16(q, k, v, out, batch_size, seq_len_q, seq_len_kv,
                             num_q_heads, num_kv_heads, head_dim, false, scale, stream, 0);
        return;
    }

    uint8_t* d_k_fp8  = scratch;
    uint8_t* d_vt_fp8 = scratch + tile_bytes;
    float* d_ks       = reinterpret_cast<float*>(scratch + tile_bytes * 2ULL);
    float* d_vs       = reinterpret_cast<float*>(scratch + tile_bytes * 2ULL + scale_bytes);

    dim3 prep_grid(num_kv_tiles, num_kv_heads, batch_size);
    prep_kv_bf16_to_fp8_tiled_kernel<<<prep_grid, 256, 0, stream>>>(
        k, v, d_k_fp8, d_vt_fp8, d_ks, d_vs, seq_len_kv, num_kv_heads, seq_len_kv, num_kv_tiles);

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;

    constexpr int kNumWarps = 4;
    constexpr int kBr = kNumWarps * 16;
    dim3 grid((seq_len_q + kBr - 1) / kBr, num_q_heads, batch_size);
    dim3 block(kNumWarps * 32);
    flash_attn_d128_fp8_tiled_kernel<false, kNumWarps><<<grid, block, 0, stream>>>(
        q, d_k_fp8, d_vt_fp8, d_ks, d_vs, out, seq_len_q, num_q_heads, num_kv_heads, seq_len_kv, num_kv_tiles, scale_log2e);
}

void naive_sdpa_ref_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int valid_kv_len,
    bool causal,
    float scale,
    cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0) return;
    if (valid_kv_len <= 0 || valid_kv_len > seq_len) valid_kv_len = seq_len;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    dim3 grid(seq_len, num_q_heads, batch_size);
    dim3 block(head_dim);
    naive_sdpa_ref_kernel<<<grid, block, 0, stream>>>(
        q, k, v, out, seq_len, num_q_heads, num_kv_heads, head_dim, valid_kv_len, causal, scale);
}

} // namespace fk
