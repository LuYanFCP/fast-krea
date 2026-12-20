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
| [**`qwen_image_21.md`**](qwen_image_21.md) | Qwen-Image-2.1-Turbo T2I / I2I / FP8 / LoRA | Full zero-Python pipeline with `--serve` resident mode, **SM120 row-wise FP8 W8A8 Tensor Core GEMM** + fused QKV/SwiGLU epilogue (**`32/32 res`**, **`7.17 GiB`**, **`233.6 ms`/decode step**, **`2.54 s` denoise**, **`28.43 dB PSNR`** vs BF16), and online FP8 **Qwen3-VL-8B TE** (**`6.47 GiB`**). |
| [**`qwen21_inpaint.md`**](qwen21_inpaint.md) | Qwen-Image-2.1 Latent Mask Inpainting (`--mask`) | Exact Flow-Matching latent mask blending with separable box-blur feathering (`--mask-blur`), ComfyUI `MASK` port & `workflows/qwen21_inpaint.json`: **`43.51 dB PSNR`** (`MAE=0.89`) unmasked fidelity. |
| [**`moss_image.md`**](moss_image.md) | MOSS-Image-SFT T2I (`--model moss`) | **5B 42-layer DiT** + **Qwen3.5-9B** (64 KiB SMEM Gated DeltaNet + SM120 FP8 W8A8 TC) + **FLUX.2 VAE** (Flash `mid_attn` + 2K tiling): **`405.2 ms/step`** (**2.63×**), **`5.04 GiB` DiT VRAM**, **`12.52 s` hot `--serve` E2E**, `workflows/moss_t2i.json`. |

## Recent Milestones (`LUY-10` – `LUY-19`)

- **Krea-2 Img2Img & Latent Mask Inpainting** (`LUY-10`, `LUY-15`): Native CUDA `QwenImageVaeEncoder` (`47.49 dB PSNR` roundtrip), `denoise` schedule truncation, and per-step latent mask blending (**`47.04 dB PSNR`** unmasked fidelity).
- **Prompt Weighting & 1024+ Tokens** (`LUY-11`, `LUY-14`): ComfyUI `(phrase:weight)` / `(phrase)` / `[phrase]` parsing with RMS-preserving BF16 scaling on both Krea-2 & Qwen-Image-2.1, plus `1024` output token support.
- **ComfyUI Experience** (`LUY-12`, `LUY-13`, `LUY-16`, `LUY-19`): Real-time Krea-2 `--serve` progress events (`1/N..N/N`), safetensors header LoRA diagnostics, `batch_size` (`1..16`), `dit_precision` (`auto/fp8/bf16`), `web/js/` inline status preview, and **6 example workflows** under `workflows/`.

---

## Visual Overview

- **BF16 Three-Stage Streaming & Overlap Pipeline**: [`images/bf16_offload_pipeline.svg`](images/bf16_offload_pipeline.svg)
- **LoRA Side-Branch vs Weight-Space Merge Comparison**: [`images/lora_side_branch_compare.jpg`](images/lora_side_branch_compare.jpg) · [`images/lora_side_branch_zoom.jpg`](images/lora_side_branch_zoom.jpg)
- **Krea-2 `dskchan` Img2Img & Latent Mask Inpainting Demo (`46.39 dB` unmasked)**: [`images/krea2_dskchan_inpaint_demo.png`](images/krea2_dskchan_inpaint_demo.png)
- **Qwen-Image-2.1 `dskchan` BF16 vs FP8 W8A8 TC Demo (`242 ms/step`, `7.22 GiB`, `26.24 dB`)**: [`images/qwen21_dskchan_fp8_vs_bf16.png`](images/qwen21_dskchan_fp8_vs_bf16.png)
- **Krea-2 (`29_c1-st9000`) → Qwen-Image-2.1 FP8 I2I Edit (`dafeiyu` Bedroom)**: [`images/krea2_to_qwen21_dafeiyu_demo.png`](images/krea2_to_qwen21_dafeiyu_demo.png)
- **MOSS-Image-SFT BF16 vs SM120 FP8 W8A8 TC + FP8-FA (`405 ms/step`, `5.04 GiB`, bilingual text)**: [`images/moss_whale_bf16_vs_fp8.png`](images/moss_whale_bf16_vs_fp8.png)

---

## Suggested Reading Order

1. Start with [**`architecture.md`**](architecture.md) for the overall model schema, precision formats (`NVFP4` / `FP8_E4M3` / `BF16`), and WDDM VRAM budget model.
2. Read [**`bf16_pinned_ring.md`**](bf16_pinned_ring.md) and [**`bf16_weight_fusion.md`**](bf16_weight_fusion.md) for how full-precision 24.5 GiB BF16 execution achieves near-100% PCIe overlap with minimal host pinned memory and fused Tensor Core GEMMs.
3. See [**`prompt_embedding_cache.md`**](prompt_embedding_cache.md) and [**`lora_side_branch.md`**](lora_side_branch.md) for end-to-end latency and multi-LoRA fidelity optimizations.
