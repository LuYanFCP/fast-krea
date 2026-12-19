# Qwen-Image-2.1-Turbo Native CUDA Support (`--model qwen21`)

`fast-krea` includes a zero-Python, native C++20/CUDA Text-to-Image (T2I) and Reference-Image Editing (I2I) pipeline for **Qwen-Image-2.1-Turbo** (`Qwen/Qwen-Image-2.1-Turbo`, 7B BF16 DiT + Qwen3-VL-8B BF16 Vision-Language Encoder + 64-channel 16× RGBA VAE Encoder & Decoder), running comfortably within 16 GB WDDM VRAM on RTX 5080 (`sm_120`).

---

## 1. Architecture Summary

| Component | Specification | `fast-krea` Implementation |
|---|---|---|
| **Image I/O** | PNG / JPEG / BMP / WebP RGBA + Bicubic Resize | `image_io.{h,cpp}` using Windows WIC (`windowscodecs.lib`), zero external deps; `calculate_qwen21_dimensions()` aligns ref images to multiples of 32. |
| **Tokenizer** | `Qwen3VLProcessor` (`processor/tokenizer.json`, 151,669 vocab) | `Qwen3Tokenizer::load()` auto-falls back to `tokenizer.json`; `encode_qwen21_t2i_prompt()` and `encode_qwen21_i2i_prompt()` apply exact templates and expand `<|image_pad|>` slots. |
| **Vision Encoder** | `Qwen3VLVisionModel` (`model.visual.*`, 27 ViT blocks, `dim=1152`, 16×72, `48×48` bilinear `pos_embed`, axial 2D RoPE, main merger + 3 DeepStack mergers at blocks 8/16/24) | `Qwen3VLVisionEncoder` (`qwen3_vision.{h,cu}`, `~1.1 GiB` VRAM): runs in Stage 0b and unloads before the 36-layer LLM loads. |
| **Text / VLM Encoder** | `Qwen3VLForConditionalGeneration` 8B BF16 (`hidden=4096`, `inter=12288`, 36 layers, 32Q/8KV GQA, `head_dim=128`, 3D Interleaved MRoPE `[24,20,20]`) | `Qwen3TextEncoder` (`Qwen3OutputMode::LastLayerPreNorm`): keeps `embed_tokens` on CPU mmap (`1.16 GiB`), loads all 36 BF16 layers resident (`12.94 GiB` VRAM), supports DeepStack injection at layers 0–2, extracts `layers.35` output **before** `model.language_model.norm`. |
| **DiT** | `QwenImage21Transformer2DModel` (~7.1B, 297 BF16 tensors across 2 shards, `13.25 GiB`) | `QwenImage21DitEngine`: 32 single-stream blocks (`dim=4096`, 32-head MHA × 128, SwiGLU `12288`, zero biases), single shared `modulation.1` (`4×4096`, scale+tanh gate, no shift), non-affine `LayerNorm`, 3-axis interleaved RoPE `(16, 56, 56)` (`theta=10000`), **Multi-Segment Block-Causal prefill + Prefix KV Cache** (`causal_condition=true`), and hybrid resident + `PinnedRingStreamer`/`AsyncWeightStreamer` streaming. |
| **Scheduler** | 8-step `FlowMatchEulerDiscreteScheduler` (`CFG=1`, `shift=1.0`, no dynamic shifting) | `QwenImage21Scheduler`: exact `sample_sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]`. |
| **VAE Encoder & Decoder** | `AutoencoderKLQwenImage21` (`z_dim=64`, 16× spatial scale, 4-ch RGBA, `base_dim=96` enc / `144` dec, `dim_mult=[1,2,4,8,8]`, `is_residual=true`) | `Qwen21VaeEncoder` (`148.7 MiB`, exact `AvgDown3D` shortcuts, **41.83 dB PSNR / 0.999950 cos_sim** roundtrip) and `Qwen21VaeDecoder` (`482.8 MiB`, exact `DupUp3D` shortcuts, seamless tiled/untiled RGBA PNG output). |

---

## 2. Usage

Place the official `Qwen/Qwen-Image-2.1-Turbo` snapshot in `models/qwen_image_2.1_turbo/` (or override paths with `--dit`, `--te`, `--tokenizer`, `--vae`):

### Text-to-Image (T2I)
```powershell
.\build\fast-krea.exe --model qwen21 `
  --prompt "A capybara wearing a wizard hat, reading a book by candlelight, oil painting" `
  -W 1024 -H 1024 --seed 42 -o qwen21_out.png
```

### Reference-Image Editing (I2I — Repeatable `--ref-image`)
```powershell
.\build\fast-krea.exe --model qwen21 `
  --ref-image input.png `
  --prompt "Make the character wear stylish round gold-rimmed glasses and a red scarf, keep everything else consistent" `
  -W 1024 -H 1024 --seed 42 -o qwen21_edit.png
```

### LoRA Support (Repeatable `--lora` + ComfyUI `FastQwen21Sampler`)
```powershell
.\build\fast-krea.exe --model qwen21 `
  --lora models\loras\qwen21_style.safetensors:0.8 `
  --prompt "A cinematic portrait in warm golden hour light" `
  -W 1024 -H 1024 --seed 42 -o qwen21_lora.png
```
- **Format support**: Automatically normalizes **Diffusers / PEFT** (`lora_A`/`lora_B`, `transformer.*`, `base_model.model.*`), **ComfyUI** (`diffusion_model.*`), and **Kohya** (`lora_down`/`lora_up` + `.alpha`, `lora_unet_*`) keys across all 8 resident linears and all 32 `transformer_blocks.{0..31}` (`attn.to_{q,k,v,out.0}`, `img_mlp.{gate_layer,proj,out}`).
- **Hybrid execution (`--lora-mode merge`, default for Qwen-Image-2.1 BF16)**:
  - **Resident linears & resident blocks (`0..R-1`)**: Lossless BF16 weight-space merge on GPU at load time (`W += scale * B @ A`), adding **0 ms runtime overhead** and **0 extra VRAM**.
  - **Streamed blocks (`R..31`)**: Runtime GPU BF16 side-branch (`y += scale * (x @ A^T) @ B^T`), keeping `mmap` base weights 100% read-only with **0 extra host RAM**.
  - Pass `--lora-mode side` to run GPU BF16 side-branch on all 32 transformer blocks.
- **ComfyUI**: Connect `Fast Common LoRA` or `Fast Common LoRA Stack` into the optional `loras` input of `Fast Qwen-Image 2.1 Turbo Sampler (T2I / I2I)`.

Dimensions are automatically aligned to multiples of 32 (`16 × 2`). Strict staged residency (`VAE Enc -> ViT -> VLM -> DiT -> VAE Dec`) guarantees zero WDDM VRAM spillover on 16 GB GPUs.

---

## 3. Verified RTX 5080 (16 GB WDDM, CUDA 13.1) Benchmarks

### T2I (1024×1024, 8-step Turbo, `nan=0`)
| Stage / Mode | Residency / Details | Load Time | Compute / E2E Time | Peak VRAM |
|---|---|---:|---:|---:|
| **Stage 1: Qwen3-VL-8B BF16** | 36/36 layers resident (`embed_tokens` CPU mmap) | `12.07 s` | `9.11 s` (cold; `0 ms` cached) | `12.98 GiB` |
| **Stage 2: Qwen-Image-2.1 DiT** | `29/32` res + `3/32` stream (QKV 3-in-1 + MLP 2-in-1 + SM120 FP8 FA) | `5.28 s` (warm) | **`decode_avg=588.7 ms`** | `13.26 GiB` |
| **Stage 3: 64-ch 16× RGBA VAE** | Untiled `1×1` (CLI) / `32×32` `3×3` tiled (`--serve`) | `0.42–0.82 s` | `0.59–1.04 s` | `< 1.0 GiB` |
| **`--serve` Cold Request (via `fk_engine.py`)** | `27/32` res + `5/32` stream, Prompt Cache hit | `4.43–7.24 s` | **`11.25–14.73 s`** (vs `32.57 s` one-shot) | `12.45 GiB` |
| **`--serve` Hot Request (via `fk_engine.py`)** | `27/32` res + `5/32` stream, DiT kept resident across `3×3` VAE | **`0.0 ms`** | **`7.04 s`** (`dit=5.07–5.14 s`, **4.63× faster**) | `12.45 GiB` |

### Reference-Image Editing I2I (1024×1024 ref + 1024×1024 output, 8-step Turbo, `nan=0`)
| Stage | Details | Compute Time | Peak VRAM |
|---|---|---:|---:|
| **Stage 0a: VAE Encoder** | `1024×1024 RGBA -> [64, 64, 64]` (roundtrip **41.83 dB PSNR**) | `8.00 s` | `~0.8 GiB` |
| **Stage 0b: Qwen3-VL ViT** | 27-layer ViT + 3 DeepStack mergers (`1024` merged slots) | `4.07 s` | `~1.5 GiB` |
| **Stage 1: Qwen3-VL-8B VLM** | Multimodal prefill (`1072 -> 1058` tokens, 3D MRoPE + DeepStack) | **`365–376 ms`** | `13.0 GiB` |
| **Stage 2: Qwen-Image-2.1 DiT** | 23 resident + 9 streamed blocks, Block-Causal Prefix KV Cache (`4140` prefix tokens) | **`11.26–12.34 s`** (`decode_avg=823 ms`) | `13.22 GiB` |
| **Stage 3: 64-ch 16× RGBA VAE** | Untiled `1×1` decode -> RGBA PNG | **`589–695 ms`** | `< 1.0 GiB` |

At **2048×2048** T2I (`128×128` latents), `WddmVramBudget` automatically selects **27 resident + 5 streamed blocks** (`13.67 GiB` VRAM + `2.03 GiB` pinned host RAM).

---

## Native FP8 E4M3 & SM120 Row-wise W8A8 Tensor Core GEMM

Passing `--dit models\qwen_image_2.1_turbo\Qwen-Image-2.1-Turbo-FP8.safetensors` (or selecting `dit_precision = auto/fp8` in ComfyUI `FastQwen21Sampler`) enables the native TorchAO row-wise FP8 E4M3 path (`._weight_qdata` + `._weight_scale` `[out, 1]`):

| Metric (`1024×1024`, RTX 5080, 8-step) | BF16 (`29 res + 3 stream`) | FP8 W8A16 Dequant (`32/32`) | **FP8 W8A8 Row-wise TC (`32/32`)** | **+ Fused Epilogue (`LUY-17`)** |
| :--- | :---: | :---: | :---: | :---: |
| DiT Load | 15.81 s | 7.40 s | 7.83 s | 8.15 s |
| Peak VRAM | 13.26 GiB | 7.17 GiB | **7.17 GiB** | **7.17 GiB** |
| Step 0 (Prefill) | 1,583.0 ms | 1,461.2 ms | **409.4 ms** | — |
| Decode avg (steps 1..7) | 579.1 ms | 609.3 ms | 252.7 ms | **233.6–242.6 ms** |
| Total Denoise (8 steps) | 6,105.5 ms | 5,734.4 ms | **2,544.6 ms** | — |
| Fidelity vs BF16 | baseline | `MAE=4.70` / `28.28 dB` | **`MAE=4.68` / `28.43 dB`** | `nan=0` |

- **Per-token FP8 activation quantization** eliminates outlier squashing (`15.16 dB -> 28.43 dB PSNR`) without `cudaMemset`/`atomicMax`.
- **Fused QKV Split & SwiGLU epilogue (`LUY-17`)** folds `row_scale[m] * rel_scale[n]` directly into `q21_split_qkv_bf16_kernel` and `q21_swiglu_packed_bf16_kernel`, removing 64 kernel launches/step and 2 full HBM tensor roundtrips per block.
- **Online FP8 Qwen3-VL-8B Text Encoder (`LUY-18`)** quantizes BF16 weights on load (`~12.9 GiB -> 6.47 GiB`), keeping all 36 layers resident on 16 GB VRAM (measured warm compute: `layers 1..35 = 187.5 ms`, `5.3 ms/layer`).

### Visual Comparison (`1024×1024`, RTX 5080, `dskchan` Whale-Girl Prompt)

![Qwen-Image-2.1-Turbo BF16 vs FP8 W8A8 TC](images/qwen21_dskchan_fp8_vs_bf16.png)
