# BF16 Weight Fusion: 4-in-1 QKV+Gate & 2-in-1 MLP Gate+Up (Zero Extra VRAM)

In the standard unfused Krea-2 DiT block ([krea2_dit.cpp](../src/krea2_dit.cpp)), each of the 28 transformer blocks executes **8 separate BF16 GEMMs**:

- **Attention input projections (4 GEMMs)**: `attn.wq`, `attn.wk`, `attn.wv`, `attn.gate` — reading the same normalized input tensor `ws.d_h [L_pad, 6144]` **4 times**.
- **MLP input projections (2 GEMMs)**: `mlp.gate`, `mlp.up` — reading `ws.d_h [L_pad, 6144]` **2 more times**.
- **Output projections (2 GEMMs)**: `attn.wo`, `mlp.down`.

At `2560×1088` (`L_pad = 11,136`), a single read of `ws.d_h` is **130.5 MiB**. Across 28 layers, unfused projections read `ws.d_h` `6 × 28 = 168` times (**21.9 GiB/step** of redundant GDDR7 traffic).

---

## Zero-Copy Weight Fusion Design

`fast-krea` exploits two structural properties of its existing memory layout to fuse both projection groups with **0 bytes of extra weight memory, 0 bytes of extra activation VRAM, and 0 ms of load-time repacking**:

### 1. Contiguous `BlockBlobLayout` Weight Packing
In BF16 mode (`scale_bytes == 0`), every linear weight size in `BlockBlobLayout` is an exact multiple of the 256-byte alignment granularity:
- `attn_wq [6144, 6144]` (`75.5 MB`) + `attn_wk [1536, 6144]` (`18.9 MB`) + `attn_wv [1536, 6144]` (`18.9 MB`) + `attn_gate [6144, 6144]` (`75.5 MB`) form a **single contiguous `[15360, 6144]` BF16 matrix** starting at `blk.attn_wq.weight`.
- `mlp_gate [16384, 6144]` (`201.3 MB`) + `mlp_up [16384, 6144]` (`201.3 MB`) form a **single contiguous `[32768, 6144]` BF16 matrix** starting at `blk.mlp_gate.weight`.

This holds identically for both VRAM-resident blocks and blocks streamed on-the-fly through `PinnedRingStreamer`.

### 2. Dead-Region `VramArena` Reuse & 128-Bit Vectorized Kernels
- **Attention 4-in-1 (`[L_pad, 6144] @ [15360, 6144]^T`)**:
  - Writes the fused `[L_pad, 15360]` output into `ws.d_mgate` (size `L_pad × 16384`, completely unused during Attention).
  - `split_qkv_gate_bf16` ([cuda_ops.cu](../src/cuda_ops.cu)) scatters into `ws.d_q`, `ws.d_k`, `ws.d_v`, `ws.d_agate` using 128-bit `uint4` (8× BF16/thread) coalesced loads and stores.
  - Fully compatible with `LoraMode::Side`: side branches add directly onto the split `d_q / d_k / d_v / d_agate` buffers.
- **MLP 2-in-1 (`[L_pad, 6144] @ [32768, 6144]^T`)**:
  - Writes the fused `[L_pad, 32768]` output directly across the contiguous `[ws.d_mgate | ws.d_mup]` region (`2 × L_pad × 16384`).
  - `fused_swiglu_packed_bf16` (`uint4` 8× BF16 vectorized fast path) computes `silu(gate) * up` directly into the dead Attention arena region `[ws.d_q .. ws.d_aout]` (`21,504 × L_pad >= 16,384 × L_pad`, strictly before `ws.d_wo`).
  - `mlp_down` reads directly from `ws.d_q` and writes `ws.d_wo`. When MLP has active runtime `LoraMode::Side` branches, the engine cleanly falls back to the 2-GEMM path.

---

## Verification (RTX 5080 16 GB, 1024×1024, 8 Steps, BF16)

| Check | Unfused BF16 | Fused BF16 (`3a4701e`) |
| :--- | :---: | :---: |
| **Activation / Weight VRAM** | `12/28 VRAM + 16/28 Ring (1.62 GiB)` | **`12/28 VRAM + 16/28 Ring (1.62 GiB)`** (0 extra bytes) |
| **Latent Parity (seed 42)** | `mean=-0.032 std=0.510 nan=0` | **`mean=-0.032 std=0.510 nan=0`** (Bit-exact) |
| **Input `d_h` Reads per Block** | `6×` (`4 + 2`) | **`2×` (`1 + 1`, -67% input traffic)** |
| **End-to-End Time (1024², 8 steps)** | `69.00 s` | **`62.73 s`** |
