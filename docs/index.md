# `fast-krea` Architecture & Optimization Docs

This directory documents the core engineering architecture and inference optimizations implemented in **`fast-krea`**—a standalone C++20/CUDA native inference engine for **Krea-2** targeting consumer NVIDIA Blackwell GPUs (RTX 5080 16 GB, Windows WDDM, CUDA 13.1).

---

## Documentation Index

| Document | Focus | Key Impact |
| :--- | :--- | :--- |
| [**`architecture.md`**](architecture.md) | Core engine architecture & Krea-2 schema | Zero-Python C++20/CUDA runtime, Blackwell `sm_120` NVFP4 (`820+ TFLOPS`), `WddmVramBudget`, and 3-stage component residency (`TE -> DiT -> VAE`). |
| [**`bf16_pinned_ring.md`**](bf16_pinned_ring.md) | BF16 3-stage streaming, adaptive WDDM & hot reuse | Runs full **24.5 GiB BF16 DiT** on 16 GB WDDM GPUs with **`1.62 GiB` pinned RAM** (-88.9%), adaptive `R` step-down, 4-thread `ParallelMemcpyPool`, hot DiT reuse across tiled VAE: Krea-2 **NVFP4 `1.88 s`**, **FP8 `3.46 s`**, **BF16 `21.06 s`** (hot 1024×1024 8-step). |
| [**`bf16_weight_fusion.md`**](bf16_weight_fusion.md) | Zero-VRAM BF16 GEMM fusion (`QKV+Gate` & `Gate+Up`) | Fuses 6 input projections per block into 2 large GEMMs (`4-in-1` + `2-in-1`) using contiguous `BlockBlobLayout`, `VramArena` dead-region reuse, and 128-bit `uint4` kernels (**-67%** input `d_h` GDDR7 traffic, 0 extra VRAM, bit-exact). |
| [**`prompt_embedding_cache.md`**](prompt_embedding_cache.md) | Two-tier Qwen3-VL prompt embedding cache | Caches `[L_out, 12, 2560]` BF16 tapped hiddens in RAM + temp disk (`.fkpc`), cutting repeated-prompt `Staged` TE latency from **`12,960 ms -> 1.1 ms`** (bit-exact). |
| [**`lora_side_branch.md`**](lora_side_branch.md) | Runtime BF16 LoRA side-branch (`--lora-mode side`) | Keeps quantized NVFP4/FP8 weights bit-exact (**0 quantization loss** vs ~13% survival on NVFP4 merge), eliminates ~20.7 s load-time merge on streamed BF16 blocks, and supports per-request `lora_scale`. |
| [**`qwen_image_21.md`**](qwen_image_21.md) | Qwen-Image-2.1-Turbo T2I / I2I / LoRA (`--model qwen21`) | Full zero-Python pipeline with `--serve` resident mode, **QKV 3-in-1 + MLP 2-in-1 fusion**, **SM120 FP8 FlashAttention**, **hybrid LoRA** (Diffusers/ComfyUI/Kohya), and ComfyUI live `ProgressBar`: **`6.43–7.04 s`** hot E2E (**`588.7 ms`/decode step**, 5.07× vs one-shot). |
| [**`qwen21_inpaint.md`**](qwen21_inpaint.md) | Qwen-Image-2.1 Latent Mask Inpainting (`--mask`) | Exact Flow-Matching latent mask blending with separable box-blur feathering (`--mask-blur`), ComfyUI `MASK` port & `workflows/qwen21_inpaint.json`: **`43.51 dB PSNR`** (`MAE=0.89`) unmasked fidelity. |

---

## Visual Overview

- **BF16 Three-Stage Streaming & Overlap Pipeline**: [`images/bf16_offload_pipeline.svg`](images/bf16_offload_pipeline.svg)
- **LoRA Side-Branch vs Weight-Space Merge Comparison**: [`images/lora_side_branch_compare.jpg`](images/lora_side_branch_compare.jpg) · [`images/lora_side_branch_zoom.jpg`](images/lora_side_branch_zoom.jpg)

---

## Suggested Reading Order

1. Start with [**`architecture.md`**](architecture.md) for the overall model schema, precision formats (`NVFP4` / `FP8_E4M3` / `BF16`), and WDDM VRAM budget model.
2. Read [**`bf16_pinned_ring.md`**](bf16_pinned_ring.md) and [**`bf16_weight_fusion.md`**](bf16_weight_fusion.md) for how full-precision 24.5 GiB BF16 execution achieves near-100% PCIe overlap with minimal host pinned memory and fused Tensor Core GEMMs.
3. See [**`prompt_embedding_cache.md`**](prompt_embedding_cache.md) and [**`lora_side_branch.md`**](lora_side_branch.md) for end-to-end latency and multi-LoRA fidelity optimizations.
