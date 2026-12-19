#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fk {

// High-performance Tensor Core FlashAttention-2 (PTX mma.sync.aligned.m16n8k16 BF16->FP32)
// Layout: Q [B, L, num_q_heads, head_dim], K/V [B, L, num_kv_heads, head_dim], Out [B, L, num_q_heads, head_dim]
// - Supports Grouped-Query Attention (num_q_heads % num_kv_heads == 0)
// - Supports head_dim == 128
// - Supports optional causal masking (for Qwen3-VL)
// - Supports valid_kv_len masking (kv indices >= valid_kv_len masked to -inf; pass valid_kv_len <= 0 for L)
// - scale <= 0 defaults to 1.0f / sqrtf(head_dim)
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
    int valid_kv_len = -1,
    bool causal = false,
    float scale = 0.0f,
    cudaStream_t stream = nullptr);

// Rectangular FlashAttention-2 where Q has length `seq_len_q` and K/V have length `seq_len_kv`
// (used by Qwen-Image-2.1 block-causal prefill and KV-cached decode).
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
    bool causal = false,
    float scale = 0.0f,
    cudaStream_t stream = nullptr,
    int causal_q_offset = 0);

// Ultra-fast Blackwell sm_120 FP8 E4M3 FlashAttention-2 (PTX mma.sync.aligned.m16n8k32.f16.e4m3.e4m3.f16)
// Same BF16 I/O layout as flash_attn_bf16; performs dynamic per-row Q and per-tile K/V FP8 quantization
// inside shared memory with FP32 online softmax and FP32 running output accumulation.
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
    int valid_kv_len = -1,
    bool causal = false,
    float scale = 0.0f,
    cudaStream_t stream = nullptr);

// Rectangular Blackwell sm_120 FP8 E4M3 FlashAttention-2 where Q has length `seq_len_q`
// and K/V have length `seq_len_kv` (used by Qwen-Image-2.1 non-causal prefill & KV-cached decode).
// Falls back to flash_attn_rect_bf16 when causal=true with non-zero offset.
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
    bool causal = false,
    float scale = 0.0f,
    cudaStream_t stream = nullptr,
    int causal_q_offset = 0);

// Naive FP32 reference SDPA (for unit-testing FlashAttention accuracy).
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
    int valid_kv_len = -1,
    bool causal = false,
    float scale = 0.0f,
    cudaStream_t stream = nullptr);

} // namespace fk
