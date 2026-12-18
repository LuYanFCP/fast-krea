# Qwen-Image-2.1-Turbo Native CUDA Support (`--model qwen21`)

`fast-krea` includes a zero-Python, native C++20/CUDA Text-to-Image (T2I) pipeline for **Qwen-Image-2.1-Turbo** (`Qwen/Qwen-Image-2.1-Turbo`, 7B BF16 DiT + Qwen3-VL-8B BF16 Text Encoder + 64-channel 16× RGBA VAE), running comfortably within 16 GB WDDM VRAM on RTX 5080 (`sm_120`).

---

## 1. Architecture Summary

| Component | Specification | `fast-krea` Implementation |
|---|---|---|
| **Tokenizer** | `Qwen3VLProcessor` (`processor/tokenizer.json`, 151,669 vocab) | `Qwen3Tokenizer::load()` auto-falls back to `tokenizer.json`; `encode_qwen21_t2i_prompt()` applies the exact system/user/assistant template and computes `drop_prefix` dynamically. |
| **Text Encoder** | `Qwen3VLForConditionalGeneration` 8B BF16 (`hidden=4096`, `inter=12288`, 36 layers, 32Q/8KV GQA, `head_dim=128`) | `Qwen3TextEncoder` (`Qwen3OutputMode::LastLayerPreNorm`): skips `model.visual.*` and `lm_head.*`, keeps `embed_tokens` on CPU mmap (`1.16 GiB`), loads all 36 BF16 layers resident (`12.94 GiB` VRAM), extracts `layers.35` output **before** `model.language_model.norm`. |
| **DiT** | `QwenImage21Transformer2DModel` (~7.1B, 297 BF16 tensors across 2 shards, `13.25 GiB`) | `QwenImage21DitEngine`: 32 single-stream blocks (`dim=4096`, 32-head MHA × 128, SwiGLU `12288`, zero biases), single shared `modulation.1` (`4×4096`, scale+tanh gate, no shift), non-affine `LayerNorm`, 3-axis interleaved RoPE `(16, 56, 56)` (`theta=10000`), **Block-Causal prefill + Prefix KV Cache** (`causal_condition=true`), and hybrid resident + `PinnedRingStreamer`/`AsyncWeightStreamer` streaming. |
| **Scheduler** | 8-step `FlowMatchEulerDiscreteScheduler` (`CFG=1`, `shift=1.0`, no dynamic shifting) | `QwenImage21Scheduler`: exact `sample_sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]`. |
| **VAE Decoder** | `AutoencoderKLQwenImage21` (`z_dim=64`, 16× spatial scale, 4-ch RGBA, `decoder_base_dim=144`, `dim_mult=[1,2,4,8,8]`, `is_residual=true`) | `Qwen21VaeDecoder`: 134 BF16 2D decoder weights (`482.8 MiB` VRAM), exact `QwenImage21DupUp3D` residual shortcuts (`T=1, first_chunk=true`), feathered tiled decoding (`32×32` latent tiles -> `512×512` px) outputting 8-bit RGBA PNG. |

---

## 2. Usage

Place the official `Qwen/Qwen-Image-2.1-Turbo` snapshot in `models/qwen_image_2.1_turbo/` (or override paths with `--dit`, `--te`, `--tokenizer`, `--vae`):

```powershell
.\build\fast-krea.exe --model qwen21 `
  --prompt "A capybara wearing a wizard hat, reading a book by candlelight, oil painting" `
  -W 1024 -H 1024 --seed 42 -o qwen21_out.png
```

Dimensions are automatically aligned to multiples of 32 (`16 × 2`). Strict 3-stage residency (`TE -> DiT -> VAE`) ensures zero WDDM VRAM spillover on 16 GB GPUs, and the existing two-tier `PromptEmbeddingCache` skips reloading Qwen3-VL-8B on repeated prompts.

---

## 3. Verified RTX 5080 (16 GB WDDM, CUDA 13.1) Benchmarks

Measured at **1024×1024**, 8-step Turbo (`qwen21_test_1024.png`, `nan=0`):

| Stage | Residency / Mode | Load Time | Compute Time | Peak VRAM |
|---|---|---:|---:|---:|
| **Stage 1: Qwen3-VL-8B BF16** | 36/36 layers resident (`embed_tokens` CPU mmap) | `12.07 s` | `9.11 s` (cold) | `12.98 GiB` |
| **Stage 2: Qwen-Image-2.1 DiT** | 29 resident + 3 streamed blocks (`PinnedRingStreamer`) | `14.38 s` | `6.84 s` (`step0=2.28 s`, **`decode_avg=646 ms`**) | `13.26 GiB` |
| **Stage 3: 64-ch 16× RGBA VAE** | Tiled `3×3` (`32×32` latent tiles) | `0.82 s` | `1.03 s` | `< 1.0 GiB` |

At **2048×2048** (`128×128` latents), `WddmVramBudget` automatically selects **27 resident + 5 streamed blocks** (`13.67 GiB` VRAM + `2.03 GiB` pinned host RAM).
