# MOSS-Image-SFT Native CUDA Support (`--model moss`)

`fast-krea` includes a zero-Python, native C++20/CUDA Text-to-Image (T2I) pipeline for **`OpenMOSS-Team/MOSS-Image-SFT`** (**5B 42-layer Single-Stream DiT** + **Qwen3.5-9B Hybrid Gated DeltaNet / GQA Text Encoder** + **FLUX.2 VAE**), with strong bilingual Chinese/English text rendering and native JSON bounding-box layout support.

---

## 1. Architecture Summary

| Component | Specification | `fast-krea` Implementation |
| :--- | :--- | :--- |
| **Text Encoder** | `Qwen3_5Model` 9B BF16 (`32` layers: `24` Gated DeltaNet + `8` Full GQA `head_dim=256`, `attn_output_gate=true`, Zero-Centered RMSNorm `(1+w)`) | `Qwen35TextEncoder` (`src/qwen35_encoder.cu`): `embed_tokens` kept on CPU mmap, online **SM120 FP8 W8A8 TC** (`6.45 GiB` VRAM), **64 KiB dynamic SMEM** Gated DeltaNet kernel, WDDM VRAM guard. |
| **DiT** | `MOSSImageTransformer` (~5B, `42` single-stream blocks, `dim=3072`, `ffn_dim=8192`, `24` heads, **SiTU**, 4D axial RoPE, `uncond_skip_layers={22}`) | `MossDitEngine` (`src/moss_dit.{cpp,cu}`): fused **3-in-1 QKV**, fused `split/norm/rope/scale`, fused `SiTU+scale`, vectorized `uint4` RMSNorm+AdaLN, **SM120 online row-wise FP8 W8A8 TC** (`5.04 GiB`) + **FP8 FlashAttention-2**, exact **3-forward SLG** support. |
| **Scheduler** | `MOSSImageScheduler` V2 nearest-grid snapped FlowMatch (`shift=5.0`, `training_shift=1.0`, `N=1000`) | `build_moss_schedule()` in `src/moss_dit.cpp`. |
| **VAE Decoder** | `AutoencoderKLFlux2` (`128 -> 32` 2×2 unpatchify + BatchNorm denorm, 8× spatial decoder, FP32) | `Flux2VaeDecoder` (`src/flux2_vae.cu`): zero-score-matrix streaming online-softmax **Flash `mid_attn`** + overlap-feathered **2D tiling** (`2048×2048` zero OOM). |

---

## 2. Verified RTX 5080 (16 GB WDDM, CUDA 13.1) Benchmarks (`1024×1024`, 30 steps, `CFG=3.0`)

| Configuration | DiT Step Time (2× fwd) | 30-Step Denoise | DiT VRAM | Warm E2E | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BF16 Baseline** (`18cbca3`) | `1064.4 ms/step` | `31.93 s` | `9.47 GiB` | `66.54 s` (cold) | Exact reference |
| **BF16 Fused** (QKV 3-in-1 + fused epilogues) | `1024.9 ms/step` | `30.75 s` | `9.47 GiB` | `62.97 s` (cold) | `1.04×` |
| **FP8 W8A8 TC** (`--fp8-dit`) | `473.5 ms/step` | `14.21 s` | **`5.04 GiB`** | `46.12 s` (cold) | `2.25×` (`PSNR=19.91 dB`) |
| **FP8 W8A8 TC + FP8-FA** (`--fp8-dit --fp8-attn`) | **`405.2 ms/step`** | **`12.16 s`** | **`5.04 GiB`** | `44.09 s` (cold) | **`2.63×`** (`PSNR=20.30 dB`) |
| **`--serve` Hot Reuse + `.fkpc` Cache** | **`397.1 ms/step`** | **`11.91 s`** | **`5.04 GiB`** | **`12.52 s`** | **`5.3×` E2E vs baseline**, `te=6.6 ms`, `9.17 GiB` free |

- **`2048×2048` Tiled FLUX.2 VAE**: decodes seamlessly in `12.59 s` with zero OOM / zero seams.
- **Visual Comparison** (`1024×1024`, bilingual 「极速推理」 + `fast-krea`):

![MOSS-Image-SFT BF16 vs FP8 W8A8 TC + FP8-FA](images/moss_whale_bf16_vs_fp8.png)

---

## 3. Usage

Download `openmoss/MOSS-Image-SFT` via ModelScope into `models/moss_image_sft/`:
```powershell
ms download openmoss/MOSS-Image-SFT --local-dir models\moss_image_sft
```

### One-Shot CLI (Fastest FP8 W8A8 TC + FP8-FA)
```powershell
.\build\fast-krea.exe --model moss --fp8-dit --fp8-attn `
  --prompt "一只可爱的蓝色鲸鱼玩偶坐在深色书桌上，手里举着一块发光的蓝色霓虹灯牌，牌子上写着中文「极速推理」和英文「fast-krea」" `
  -W 1024 -H 1024 --steps 30 --cfg 3.0 --seed 42 -o moss_out.png
```

### Prompt Weighting & Skip-Layer Guidance (SLG)
```powershell
.\build\fast-krea.exe --model moss --fp8-dit --fp8-attn `
  --prompt "A (cute blue whale plush:1.3) holding a glowing sign fast-krea" `
  --uncond-skip-layers 22 --slg-layers 24 --slg-scale 2.0 --slg-start 0.1 --slg-stop 0.8 `
  -W 1024 -H 1024 --steps 30 --cfg 3.0 -o moss_slg.png
```

### ComfyUI
Use **`Fast MOSS-Image-SFT Sampler (T2I)`** under `fast-krea/moss`, or load [`workflows/moss_t2i.json`](../workflows/moss_t2i.json). Runs persistently over `--model moss --serve` with real-time progress events, `.fkpc` prompt caching, `batch_size`, and inline `fk_status_preview`.
