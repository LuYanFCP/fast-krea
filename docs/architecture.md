# `fast-krea` Architecture Specification

`fast-krea` is a standalone, zero-Python C++20/CUDA inference engine for **Krea-2-Turbo** (~12.9B parameter single-stream MMDiT), architected specifically for consumer NVIDIA Blackwell GPUs (target hardware: **RTX 5080, `sm_120`, 16 GB VRAM, Windows WDDM, CUDA 13.1**).

Inspired by `nihui/h3-ncnn-vulkan`, `fast-krea` eliminates Python/PyTorch/Diffusers runtime overhead in favor of a single native binary with memory-mapped safetensors loading, strict staged component residency, WDDM-aware VRAM budgeting, and CUDA async double-buffered weight streaming.

---

## 1. Local Toolchain & Target Hardware

| Component | Detected Local Environment |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (`sm_120`, 16,303 MiB VRAM, Driver `621.24`) |
| CUDA Toolkit | CUDA 13.1 (`nvcc` V13.1.80, `cublasLt` with Blackwell `VEC16_UE4M3` NVFP4) |
| Host Compiler | MSVC 19.52.37032 (Visual Studio 18 / 2026 Community) — requires `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` for CUDA 13.1 + `/Z7` (`CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded`) |
| Build System | CMake 4.3.1 + Ninja 1.13.2 |
| cuDNN | Not installed locally (`FK_HAS_CUDNN=0`; native CUDA attention/ops used) |

### Verified RTX 5080 (`sm_120`) Core Benchmarks (`test_core.exe`)

| Krea-2 Projection (1024×1024 latent, `M=4096`) | BF16 Latency / TFLOPS | NVFP4 Latency / TFLOPS | Speedup |
|---|---:|---:|---:|
| Attn `Q/O/Gate` `[4096 × 6144 × 6144]` | `8.051 ms` (cold) / `~2.7 ms` (warm) | **`0.393 ms` (`786.3 TFLOPS`)** | **~7.1×** |
| FFN SwiGLU `Up/Gate` `[4096 × 16384 × 6144]` | `7.370 ms` (`111.9 TFLOPS`) | **`1.037 ms` (`795.4 TFLOPS`)** | **7.11×** |
| FFN SwiGLU `Down` `[4096 × 6144 × 16384]` | `7.429 ms` (`111.0 TFLOPS`) | **`1.027 ms` (`803.3 TFLOPS`)** | **7.24×** |

- Real checkpoint verification (`models/diffusion_models/krea2_turbo_nvfp4.safetensors`, 7.15 GiB): **942/942 tensors bound**; live W4A4 NVFP4 vs W4A16 dequant BF16 on `blocks.0.attn.wq`: **`cos_sim = 0.995476`**.

---

## 2. Krea-2 / Krea-2-Turbo Model Architecture

### 2.1 Verified Architectural Parameters

Verified from Hugging Face `diffusers` (`Krea2Transformer2DModel`, `Krea2Pipeline`) and official Krea-2 specifications:

| Parameter | Value | Status |
|---|---|---|
| Architecture Family | Single-Stream MMDiT (Flow Matching) | Verified |
| Total DiT Parameters | ~12.9B | Verified |
| `num_layers` | `28` | Verified |
| `hidden_size` | `6144` (`48 * 128`) | Verified |
| `num_attention_heads` | `48` | Verified |
| `num_kv_heads` (`num_key_value_heads`) | `12` (4:1 Grouped-Query Attention) | Verified |
| `head_dim` (`attention_head_dim`) | `128` | Verified |
| `ffn_hidden_size` (`intermediate_size`) | `16384` (SwiGLU: gate, up, down) | Verified |
| `in_channels` (patchified latent) | `64` (`16` VAE channels × `2×2` patch) | Verified |
| `out_channels` | `64` | Verified |
| `axes_dims_rope` | `(32, 48, 48)` (sum = `128` = `head_dim`) | Verified |
| `rope_theta` | `1000.0` | Verified |
| Attention Mechanism | GQA (48 Q / 12 KV) + QK-Norm + 3-axis RoPE + **Gated Sigmoid Attention** (`sigmoid(gate) * attn_out`) | Verified |
| Text Encoder | **Qwen3-VL-4B-Instruct** (`hidden_size = 2560`, 36 layers) | Verified |
| Multi-Layer Text Tapping | `12` tapped decoder layers (`12 × 2560 = 30720` stacked features) | Verified |
| Text Fusion Submodule (`txtfusion`) | `txtfusion.layerwise_blocks` -> `txtfusion.projector` (`Linear(12 -> 1)`) -> `txtfusion.refiner_blocks` + `txtmlp` | Verified (structure) |
| VAE | 16-channel `AutoencoderKL` (`scaling_factor = 0.3611`, `shift_factor = 0.1159`) | Verified |
| Scheduler | `FlowMatchEulerDiscreteScheduler` (Turbo: 8 steps, `guidance_scale = 0.0`, no CFG) | Verified |

### 2.2 Exact Checkpoint Tensor Schema (Confirmed from `krea2_turbo_nvfp4_schema.json`)

Verified directly against `models/diffusion_models/krea2_turbo_nvfp4.safetensors` (**7,673,668,448 bytes / 7.15 GiB, 942 tensors**):

- **DType Distribution**:
  - `256` × `U8` packed NVFP4 weights (`6,249,250,816 B` = 5.82 GiB), shape `[out, in/2]` (2× `E2M1` per byte).
  - `256` × `F8_E4M3` unswizzled row-major local scales (`781,156,352 B` = 745 MiB), shape `[out, in/16]` -> swizzled to Blackwell 128×4 layout on GPU (`swizzle_nvfp4_scales_gpu`) at load time.
  - `256` × `F32` scalar `weight_scale_2` (`1,024 B`, `shape: []`), `w_dequant = fp4 * fp8_scale * weight_scale_2`.
  - `174` × `BF16` tensors (`643,142,808 B` = 613 MiB) for norms, biases, patchify/final heads, timestep MLP, and text MLP.
- **Patchify & Final Head (BF16)**:
  - `first.{weight [6144, 64], bias [6144]}`
  - `last.norm.scale [6144]`, `last.modulation.lin [2, 6144]`, `last.linear.{weight [64, 6144], bias [64]}`
- **Timestep Embedding & Shared Modulation Projection (BF16)**:
  - `tmlp.0.{weight [6144, 256], bias [6144]}` -> SiLU -> `tmlp.2.{weight [6144, 6144], bias [6144]}`
  - Shared `tproj.1.{weight [36864, 6144], bias [36864]}` (`6 * 6144`), plus lightweight per-block additive offset `blocks.{i}.mod.lin [36864]` (72 KiB/block).
- **Main 28 DiT Blocks (`blocks.0` .. `blocks.27`)**:
  - BF16 norms & mod: `prenorm.scale [6144]`, `postnorm.scale [6144]`, `attn.qknorm.{qnorm,knorm}.scale [128]`, `mod.lin [36864]`
  - NVFP4 linears: `attn.{wq, wk, wv, gate, wo}`, `mlp.{gate, up, down}`
  - `__metadata__["_quantization_metadata"]["layers"]` flags `full_precision_matrix_mult = true` on `attn.gate`, `attn.wo`, `mlp.down` (supporting either W4A16 dequant-to-BF16 via `dequant_nvfp4_to_bf16_gpu` or W4A4 NVFP4 Tensor Core GEMM) and `false` on `wq`, `wk`, `wv`, `mlp.gate`, `mlp.up`.
- **Text Fusion (`txtfusion`) & Text MLP (`txtmlp`)**:
  - `txtfusion.layerwise_blocks.{0,1}` + `txtfusion.projector.weight [1, 12]` + `txtfusion.refiner_blocks.{0,1}` (`dim=2560`, 20-head MHA, `head_dim=128`, `mlp_hidden=6912`, same NVFP4 linear names, no `mod.lin`).
  - `txtmlp.0.scale [2560]`, `txtmlp.1.{weight [6144, 2560], bias [6144]}`, `txtmlp.3.{weight [6144, 6144], bias [6144]}`.

### 2.3 Remaining Runtime Constants to Confirm in Milestone 2 (Pipeline & E2E Wiring)

1. Exact 12 tapped layer indices of `qwen3vl_4b_fp8_scaled.safetensors` (`models/text_encoders/`) and prompt template tokens.
2. Exact 8-step Turbo sigma schedule / `shift` (`mu`) and 3-axis RoPE position ID assignment (`axis0, y, x`) against upstream `diffusers` `Krea2Pipeline`.
3. Exact `qwen_image_vae.safetensors` (242 MiB, 194 BF16 tensors) decoder block wiring and scaling/shift constants.

---

## 3. Staged Pipeline Residency & Windows WDDM VRAM Budget (RTX 5080 16 GB)

On Windows 11 under WDDM, oversubscribing dedicated VRAM silently spills allocations into PCIe-backed *Shared GPU Memory*, collapsing inference speed by 10×–30×. `fast-krea` prevents WDDM spill structurally:

1. **Hard WDDM Safety Margin (`WddmVramBudget`)**: Queries `cudaMemGetInfo`, reserves `1.5 GiB` headroom for Windows DWM + CUDA driver context + display compositor, leaving **~14.4 GiB usable VRAM** on a 16 GiB RTX 5080.
2. **3-Stage Strict Component Residency** (inspired by `h3-ncnn-vulkan`):
   - **Stage 1 (Text Encoding)**: Load Qwen3-VL-4B-Instruct (~8.0 GiB BF16 or ~2.5–4.5 GiB quantized) -> extract 12 tapped layer hidden states `[S_txt, 12, 2560]` -> copy compact prompt tensor (~30 MiB) to host/VRAM -> **completely free Qwen3-VL VRAM**.
   - **Stage 2 (DiT Flow Matching — 8 Steps)**:
     - Full 28-layer NVFP4 DiT weight footprint: ~12.9B params × (~0.5625 bytes/param incl. `UE4M3` 16-elem scales) ≈ **7.25 GiB** (plus BF16 norms/modulations/embeddings ≈ **~7.8–8.5 GiB** total!).
     - **Resident Mode** (when `model_bytes + activation_arena + cublas_workspace <= usable_vram`): Keep all 28 NVFP4 DiT blocks resident in VRAM simultaneously (~8.5 GiB weights + ~1.5 GiB arena = ~10.0 GiB < 14.4 GiB) for maximum throughput (~8 steps with zero PCIe stalls!).
     - **Double-Buffered Streaming Mode** (automatic fallback for BF16/FP8 checkpoints or smaller GPUs): Keep all blocks in `Pinned Host RAM` (`cudaMallocHost`) and stream block `i+1` over PCIe Gen5 via a dedicated `copy_stream` while `compute_stream` executes block `i`, synchronized purely via GPU-side `cudaEvent_t` (`cudaStreamWaitEvent`) — using only `2 × block_size` VRAM (~560 MiB for NVFP4 or ~1.9 GiB for BF16).
   - **Stage 3 (VAE Decode)**: Free DiT weights -> load 16-ch AutoencoderKL decoder (~160 MiB) -> decode `[1, 16, H/8, W/8]` -> RGB PNG.

---

## 4. Blackwell `sm_120` NVFP4 GEMM & Scale Swizzling

`fast-krea` targets NVIDIA Blackwell's native FP4 Tensor Cores via `cublasLtMatmul`:

- **Data format**: `CUDA_R_4F_E2M1` (4-bit signed float: 1 sign, 2 exponent, 1 mantissa; representable magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), packed 2 elements per byte (low nibble = even index, high nibble = odd index).
- **Two-level scaling**:
  1. Per-16-element micro-block scale along `K` stored as `CUDA_R_8F_UE4M3` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`, unsigned FP8 E4M3, max 448.0).
  2. Per-tensor FP32 global scale folded into `alpha = global_scale_a * global_scale_b` at zero extra memory cost.
- **TN Layout Mapping**:
  - Row-major linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` is invoked in cuBLASLt column-major convention as:
    `D_col[N, M] = alpha * (W_col[K, N])^T @ X_col[K, M] + beta * C_col[N, M]`
  - Both `W` and `X` keep `K` as the contiguous innermost dimension (`transA = CUBLAS_OP_T`, `transB = CUBLAS_OP_N`), matching Blackwell Tensor Core requirements.
- **128×4 Hardware Scale Factor Swizzle**:
  - For a matrix of logical shape `[R, K]` with `K_sf = K / 16` scale blocks per row, pad `R` to a multiple of `128` (`R_tiles = ceil(R / 128)`) and `K_sf` to a multiple of `4` (`K_tiles = ceil(K_sf / 4)`).
  - Each `(r, kb)` scale maps to physical byte offset:
    ```
    m_tile  = r / 128
    m_sub4  = (r % 128) / 32
    m_sub32 = (r % 128) % 32
    k_tile  = kb / 4
    k_sub4  = kb % 4
    offset  = (((m_tile * K_tiles + k_tile) * 32 + m_sub32) * 4 + m_sub4) * 4 + k_sub4
    ```
  - Our dynamic activation quantizer kernel (`quantize_bf16_to_nvfp4_vec16`) computes each 16-element `absmax`, derives the `UE4M3` block scale, quantizes 16 BF16 values to 8 packed bytes of `E2M1`, and writes the scale directly into the swizzled offset in one fused pass.

---

## 5. Core Engine Module Layout

```
fast-krea/
├── CMakeLists.txt              # C++20 + CUDA 13.1 (sm_120), optional cuDNN
├── docs/architecture.md        # This architecture specification
├── include/fk/
│   ├── safetensors.h           # Zero-dep mmap safetensors + minimal JSON parser
│   ├── memory.h                # WDDM VRAM budget, VramArena, AsyncWeightStreamer
│   ├── cuda_ops.cuh            # cuBLASLt BF16/FP8/NVFP4 GEMM + fused Krea-2 kernels
│   └── krea2_dit.h             # Krea-2 DiT config, weight descriptors, block graph, scheduler
├── src/
│   ├── safetensors.cpp
│   ├── memory.cpp
│   ├── cuda_ops.cu
│   └── krea2_dit.cpp
└── tests/
    └── test_core.cu            # End-to-end GPU verification & RTX 5080 benchmarks
```
