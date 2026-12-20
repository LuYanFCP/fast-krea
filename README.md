<p align="center">
  <img src="docs/images/banner.png" alt="fast-krea — Zero-Python Native C++20 / CUDA Inference Engine for Krea-2 & Qwen-Image-2.1" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_ZH.md">简体中文</a>
</p>

**`fast-krea`** is a zero-Python, pure C++20/CUDA native inference engine for **Krea 2** (`Krea-2-Turbo` and `Krea-2-Raw`). Inspired by the standalone engineering philosophy and automatic weight streaming of [`nihui/h3-ncnn-vulkan`](https://github.com/nihui/h3-ncnn-vulkan), `fast-krea` is purpose-built for NVIDIA CUDA GPUs—leveraging **Blackwell (`sm_120`) native NVFP4 Tensor Cores**, **custom PTX Tensor Core FlashAttention-2**, **fused quantization kernels**, **CUDA Graph capture**, and **hybrid VRAM + Pinned-RAM async double-buffered weight streaming**.

On an **RTX 5080 (16 GB, Windows WDDM)**, `fast-krea` keeps the entire 3-model pipeline (**Qwen3-VL-4B FP8 + 12.9B Krea-2 NVFP4 DiT + Qwen-Image VAE**) resident in VRAM simultaneously and generates a **1024×1024** image in **1.94 seconds** end-to-end (warm) with zero Python/PyTorch overhead.

---

## Key Features

- **Zero Python / PyTorch / cuDNN Dependencies**: Compiles to a single standalone executable (`fast-krea.exe`). Directly memory-maps (`mmap` / `CreateFileMappingA`) HuggingFace & Comfy-Org `.safetensors` checkpoints with zero offline conversion.
- **Multi-Precision DiT Engine (`NVFP4`, `FP8_E4M3`, `BF16`)**:
  - Auto-detects checkpoint precision from `blocks.0.attn.wq.weight`.
  - **Blackwell `sm_120` NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`)**: Hits **820+ TFLOPS** (`7.37×` faster than BF16) via `cublasLtMatmul`.
  - Supports `--fp4-mode all` (max speed) and `--fp4-mode mixed` (respects `full_precision_matrix_mult` metadata on `attn.gate`, `attn.wo`, `mlp.down`).
- **Custom PTX Tensor Core FlashAttention-2 (`flash_attn.cu`)**:
  - Native `mma.sync.aligned.m16n8k16` / `m16n8k32` with `cp.async.cg.shared.global.L2::128B` ping-pong SMEM double buffering and `ldmatrix.x4` (0 register spills).
  - **FP16-Tile-MMA (default, lossless)**: `~2.7 ms/layer` (`161.5 TFLOPS`, `cos_sim = 0.999999` vs FP32).
  - **FP8 E4M3 (`--fp8-attn`)**: `~1.33–1.42 ms/layer` (`325.4 TFLOPS`, `cos_sim = 0.999264`).
- **Bandwidth-Saving Fused Kernels & CUDA Graphs**:
  - `fused_rmsnorm_adaln_quant_nvfp4`, `fused_sigmoid_gate_quant_nvfp4`, and `fused_swiglu_quant_nvfp4` quantize activations on the fly in registers—eliminating ~16.4 GB/step of intermediate GDDR7 traffic at 1024×1024.
  - Precomputed 3D-RoPE `(cos, sin)` tables + CUDA Graph capture of the entire denoising loop (including Cond+Uncond CFG).
- **Hybrid Resident + Async Double-Buffered Weight Streaming**:
  - Windows WDDM-aware VRAM budget planner (`1.5 GiB` safety margin) + static `VramArena` + `PinnedHostBuffer` + dedicated `copy_stream`.
  - Keeps `R` blocks resident in VRAM and double-buffer streams remaining `28 - R` blocks over PCIe (`32.8 GiB/s` on PCIe 5.0), hiding **~95%** of H2D transfer latency under Tensor Core compute with **bit-exact parity (`cos_sim = 1.000000`)**.
- **Built-in Qwen3-VL-4B FP8 Text Encoder & C++ BPE Tokenizer**:
  - Zero-dependency GPT-2 byte-level BPE tokenizer + Windows `GetCommandLineW` UTF-8 CLI handling.
  - Keeps `embed_tokens` on CPU via `mmap` (saving `742 MiB` VRAM), runs only layers `0..34` (`16–45 ms` prefill), extracts the 12 tapped hidden states, and caches `TextFusion` once per prompt.
- **Tiled Qwen-Image VAE & Zero-Dependency PNG Writer**:
  - Exploits `T=1` CausalConv3d equivalence (`kT=2` 2D 3×3 slice, `48.3 MiB` weights) in NHWC BF16 Tensor Core GEMMs.
  - Overlap-feathered tiled decoding keeps peak VAE VRAM at `~354 MiB` (`1024×1024`) and `~468 MiB` (`2048×2048`).
- **Multi-LoRA Stacking (`--lora`, `--lora-mode`)**:
  - Supports Diffusers/PEFT (`lora_A/B`), native, and Kohya (`lora_down/up` + `.alpha`) `.safetensors` LoRAs.
  - `--lora-mode merge`: fuses stacked LoRAs on GPU at load time and re-quantizes back to target precision — **0 ms** inference overhead, but on **NVFP4 only ~13% of the delta survives** the 4-bit grid.
  - `--lora-mode side` (**default**): keeps the quantized weights **bit-exact** and adds `scale * B (A x)` as a BF16 side branch at runtime — **zero quantization loss** (~1% extra FLOPs, ~20% wall-clock at 2560x1088), and the strength can be changed **per request** (`"lora_scale"` in `--serve`) without reloading.

---

## Benchmarks (RTX 5080 16 GB, Windows 11 WDDM, CUDA 13.1)

| Scenario | Resolution | Steps | DiT Time | **Warm E2E Time** | VRAM Used (incl. ~2.5G OS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All-Resident (`--fp8-attn`, `--fp4-mode all`)** | `1024×1024` | 8 | `1.79 s` (`223.6 ms/step`) | **`1.94 s`** | `14.29 / 15.89 GiB` |
| **Hybrid Streaming (`14/28` VRAM + `14/28` Pinned)** | `1024×1024` | 8 | `1.83 s` (`227.6 ms/step`) | **`1.99 s`** | **`10.87 / 15.89 GiB`** |
| **Long Prompt (243 txt tokens) + 1× LoRA** | `1024×1024` | 8 | `1.86 s` (`232.3 ms/step`) | **`2.04 s`** | `14.52 / 15.89 GiB` |
| **Portrait + 6× Stacked LoRAs (1,584 pairs, Tiled VAE)** | `1152×1664` | 8 | `3.74 s` (`466.9 ms/step`) | **`4.04 s`** | `14.59 / 15.89 GiB` |
| **Landscape 3:2 (`--fp8-attn`, Tiled VAE)** | `1440×960` | 8 | `2.64 s` (`330.6 ms/step`) | **`2.90 s`** | `14.49 / 15.89 GiB` |
| **Landscape 3:2 High-Precision (`--fp4-mode mixed`, FP16-MMA)** | `1440×960` | 8 | `7.45 s` (`934.1 ms/step`) | **`7.71 s`** | `14.61 / 15.89 GiB` |
| **MOSS-Image-SFT (`--model moss --fp8-dit --fp8-attn --serve`)** | `1024×1024` | 30 | `11.91 s` (`397 ms/step`) | **`12.52 s`** | **`5.04 GiB` DiT** (`9.17 GiB` free) |

---

## Build & Setup

### Prerequisites
- Windows 10/11 (or Linux) with NVIDIA GPU (`sm_120` Blackwell default; configurable via `-DFK_CUDA_ARCHS="89;120"`).
- CUDA Toolkit 12.8+ (tested with **CUDA 13.1**), CMake 3.24+, Ninja, MSVC (Visual Studio 2022/2026) or GCC/Clang with C++20.

### Build
```powershell
cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

### Model Directory Layout (`models/`)
Download from `Comfy-Org/Krea-2` (HuggingFace / ModelScope) and `Qwen/Qwen3-VL-4B-Instruct` (tokenizer JSONs only):
```text
models/
├── diffusion_models/
│   └── krea2_turbo_nvfp4.safetensors   (or fp8_scaled / bf16)
├── text_encoders/
│   ├── qwen3vl_4b_fp8_scaled.safetensors
│   └── qwen3vl_tokenizer/              (vocab.json, merges.txt, tokenizer_config.json)
├── vae/
│   └── qwen_image_vae.safetensors
└── loras/                              (optional .safetensors LoRAs)
```

---

## Usage

```powershell
# Fastest 1024x1024 Krea-2 generation (~1.94s warm)
.\build\fast-krea.exe --fp8-attn --lora-mode side `
  --lora "models\loras\deepseek girl.safetensors:1.0" `
  -p "dskchan, a (blue-haired whale girl:1.2) with fin-like ears and a whale tail, wearing a black and white maid dress on a mirror-like salt lake under a starry night sky, 85mm f/1.4" `
  -o dskchan.png

# Krea-2 Img2Img + Latent Mask Inpainting
.\build\fast-krea.exe --fp8-attn --init-image dskchan.png --mask mask.png --mask-blur 1 --denoise 1.0 `
  -p "dskchan, holding a (glowing crystal lantern:1.3) on a mirror-like salt lake under stars" `
  -o dskchan_inpaint.png

# Qwen-Image-2.1-Turbo FP8 W8A8 Tensor Core (32/32 resident, 7.17 GiB VRAM, 233.6 ms/step)
.\build\fast-krea.exe --model qwen21 `
  --dit models\qwen_image_2.1_turbo\Qwen-Image-2.1-Turbo-FP8.safetensors `
  --width 1024 --height 1024 --seed 42 `
  -p "dskchan, a (blue-haired whale girl:1.2) with fin-like ears and a whale tail, standing on a mirror-like salt lake under a starry night sky" `
  -o dskchan_q21_fp8.png
```

### Demo Showcase (`dskchan` Whale-Girl)

**Krea-2 Latent Mask Inpainting + Prompt Weight + `--lora-mode side`** (`1024×1024`, `3.43 s` E2E, **`46.39 dB PSNR`** unmasked):
![Krea-2 dskchan Inpainting Demo](docs/images/krea2_dskchan_inpaint_demo.png)

**Qwen-Image-2.1-Turbo BF16 vs SM120 FP8 W8A8 Tensor Core** (`1024×1024`, `242 ms/step`, `7.22 GiB VRAM`, `26.24 dB PSNR`):
![Qwen-Image-2.1 dskchan BF16 vs FP8](docs/images/qwen21_dskchan_fp8_vs_bf16.png)

**Krea-2 (`29_c1-st9000` LoRA) → Qwen-Image-2.1 FP8 Multi-Stage I2I Edit** (`1024×1024`, `2.99 s` + `2.63 s` denoise, `9.58 GiB VRAM`):
![Krea-2 to Qwen-Image-2.1 FP8 dafeiyu Demo](docs/images/krea2_to_qwen21_dafeiyu_demo.png)

```powershell

# Interactive resident mode (load once, ~2s per prompt)
.\build\fast-krea.exe --fp8-attn --interactive -o gen.png

# Multi-LoRA stacking + Tiled VAE at 1152x1664 (0 ms inference overhead)
.\build\fast-krea.exe --fp8-attn `
  --lora models\loras\krea2_retroanime.safetensors:0.65 `
  --lora models\loras\krea2_softwatercolor.safetensors:0.65 `
  -W 1152 -H 1664 --steps 8 --seed 2026 -p "your prompt" -o out.png

# Hybrid Pinned-RAM async streaming (auto-enabled for 24.5 GiB BF16 checkpoints, or cap manually)
.\build\fast-krea.exe --fp8-attn --max-resident-blocks 14 -p "your prompt" -o stream.png

# Low-VRAM staged mode (TE -> DiT -> Tiled VAE sequentially)
.\build\fast-krea.exe --staged --tiled-vae -p "your prompt" -o staged.png

# Krea-2-Raw with CFG and resolution-aware dynamic mu
.\build\fast-krea.exe --dit models\diffusion_models\krea2_raw_bf16.safetensors --steps 28 --cfg 4.5 -p "your prompt" -o raw.png

# JSON-lines server mode (used by the ComfyUI nodes; models stay resident in VRAM)
.\build\fast-krea.exe --fp8-attn --serve
```

### `--serve` Protocol (JSON-lines)

One JSON object per line on **stdin**; replies are written to **stdout** prefixed with `@@FK@@`
(everything else on stdout is the human-readable engine log). A `ready` event is emitted once
the models are loaded:

```jsonc
// stdin
{"id": 1, "prompt": "a red fox in snow", "out": "out.png", "width": 1024, "height": 1024, "steps": 8, "seed": 42, "cfg": 0.0, "mu": -1.0, "fp4_mode": "all", "fp8_attn": true, "cuda_graph": true, "tiled_vae": -1}
// stdout
@@FK@@{"id":1,"ok":true,"out":"out.png","width":1024,"height":1024,"steps":8,"seed":42,"tokens_in":49,"tokens_out":15,"mu":1.15,"cfg":0.0,"timings_ms":{"te":312.1,"textfusion":20.5,"dit":266.0,"vae":157.9,"total":757.3},"vram_free_gib":1.8}
```

Optional request fields: `neg_prompt`, `fp4_mode` (`all`|`mixed`), `tiled_vae` (`-1` auto / `0` / `1`),
and `cmd` (`ping` | `quit`). Load-time settings (model paths, LoRAs, residency) stay CLI flags.

---

## ComfyUI Custom Nodes

`fast-krea` is also a ComfyUI custom node package. The nodes drive the same native executable
through `--serve`, so the models stay resident in VRAM between prompts (**~2 s** per 1024×1024
image after the first load, instead of ~14 s of model loading per run).

### Install

```powershell
git clone https://github.com/LuYanFCP/fast-krea ComfyUI/custom_nodes/fast-krea
cd ComfyUI/custom_nodes/fast-krea
cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

Restart ComfyUI — no extra Python dependencies (only `torch`, `numpy` and `Pillow`, which ComfyUI
already ships). The nodes look for `build/fast-krea.exe` inside the plugin folder; override with the
`FK_EXE` environment variable or the loader's `executable` input.

### Models

Point the loader's `model_dir` at ComfyUI's `models/` folder (the default) and use the standard
layout — `diffusion_models/`, `text_encoders/` (plus `qwen3vl_tokenizer/`), `vae/`, `loras/` — or
point it at this repository's own `models/` directory.

### Nodes

| Node | Purpose |
| :--- | :--- |
| **Fast Krea 2 Model Loader** | Resolves model paths; residency (`auto` / `resident` / `staged`), `max_resident_blocks`, executable override, optional LoRA stack |
| **Fast Krea 2 LoRA** / **LoRA Stack** | Pick LoRAs from `models/loras` with strengths and stack up to 6 |
| **Fast Krea 2 Sampler** | Prompt, negative prompt, size, steps, seed, CFG, mu, FP4 mode, FP8/FP16 attention, CUDA Graph, tiled VAE → `IMAGE` |

### Behaviour Notes

- The loader starts **one resident engine process** and reuses it; changing load-time settings
  (models, LoRAs, residency, `max_resident_blocks`) restarts it and reloads the weights.
- LoRAs are merged into the DiT weights at load time (0 ms inference overhead), which is why they
  are loader inputs rather than sampler inputs.
- Engine output is echoed to the ComfyUI console; set `FK_LOG=0` to silence it.
- Environment variables: `FK_EXE` (engine path), `FK_IDLE_TIMEOUT` (release VRAM after N idle
  seconds, `0` = keep resident), `FK_STARTUP_TIMEOUT`, `FK_REQUEST_TIMEOUT`.
- On a 16 GB card the resident engine holds ~13.5 GiB of VRAM; use `staged` residency or
  `max_resident_blocks` when other ComfyUI models share the same GPU.

---

## Engineering Lessons & Pitfalls (Field Notes)

1. **Comfy-Org NVFP4 Storage Conventions (`comfy-kitchen`)**:
   - `weight_scale` in `Comfy-Org/Krea-2` NVFP4 checkpoints is **already pre-swizzled** in Blackwell 128×4 `to_blocked` layout on disk—do not swizzle it a second time.
   - 4-bit E2M1 nibble packing uses **`HiFirst = true`** (high nibble = even column, low nibble = odd column). Getting this reversed swaps every adjacent pair of columns and produces pure noise.
   - **LoRA merge on NVFP4 must preserve the checkpoint's block scales.** Re-deriving every 16-element UE4M3 micro-scale from the merged block amax re-normalizes blocks whose largest code is not 6 and lands the values off the E2M1 grid, injecting noise on the same order as the LoRA delta itself (a no-op merge changed the output by `cos_sim = 0.91`). `requantize_nvfp4_preserving_scales()` keeps the original global + per-block scales and only grows a block scale when the merged values actually overflow, which makes a no-delta round trip bit-exact.
2. **Krea-2 Exact Math Quirks**:
   - DiT `RMSNorm` uses `scale + 1.0` (`eps = 1e-5`), whereas Qwen3-VL (`eps = 1e-6`) and Qwen-Image VAE (`eps = 1e-12`) use `weight` / `gamma` directly without `+ 1.0`.
   - `DoubleSharedModulation` splits `tproj + mod.lin` in the exact order `(prescale, preshift, pregate, postscale, postshift, postgate)`.
   - `TextFusion` (`layerwise_blocks` + `projector` + `refiner_blocks` + `txtmlp`) depends only on text tokens—compute and cache it **once** before the denoising loop, and strip masked padding tokens.
   - `Qwen3-VL-4B` taps HF `hidden_states` `{2,5,8,11,14,17,20,23,26,29,32,35}`, meaning layer `35`, `model.norm`, and `model.visual.*` are never needed.
3. **Turbo Sampling, CFG & Prompting**:
   - `Krea-2-Turbo` is **CFG-distilled** (`--cfg 0.0 --mu 1.15 --steps 8`). Passing `--cfg 4.0` to Turbo oversaturates colors and contrast; reserve `--cfg 3.5–4.5` for `Krea-2-Raw`.
   - Style descriptors strongly steer texture: `"crisp vibrant anime digital illustration"` pushes flat cel-shading, while `"delicate thin linework, painterly shading, sunlight bloom and halation, backlit rim light, photorealistic lighting"` yields luminous, textured Japanese illustration.
   - For maximum micro-detail on fine textures, use `--fp4-mode mixed` without `--fp8-attn`.
4. **Windows WDDM & Build Tooling**:
   - Always reserve ~`1.5 GiB` VRAM headroom on Windows WDDM; approaching 100% triggers silent OS paging into Shared GPU Memory and severe slowdowns.
   - MSVC 19.52 (VS 2026) + CUDA 13.1 requires `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`, and `/Z7` avoids `mspdbsrv.exe` locks under parallel Ninja builds.
   - On Windows, `main(int argc, char** argv)` receives ANSI (GBK) bytes; use `CommandLineToArgvW(GetCommandLineW())` → `UTF-8` so em-dashes, accents, and CJK prompts pass through cleanly.

---

## Project Structure

- [CMakeLists.txt](CMakeLists.txt) — C++20 + CUDA 13.1 build configuration
- [docs/architecture.md](docs/architecture.md) — Verified Krea-2 tensor specs & memory layout
- [src/main.cpp](src/main.cpp) — Standalone CLI (`fast-krea.exe`)
- [src/krea2_dit.cpp](src/krea2_dit.cpp) — Multi-format DiT engine, hybrid streaming, CUDA Graph, CFG & FlowMatch scheduler
- [src/cuda_ops.cu](src/cuda_ops.cu) — cuBLASLt BF16/FP8/NVFP4 GEMM & fused activation/quantization kernels
- [src/flash_attn.cu](src/flash_attn.cu) — PTX Tensor Core FlashAttention-2 (FP16-MMA & FP8 E4M3)
- [src/qwen3_tokenizer.cpp](src/qwen3_tokenizer.cpp) & [src/qwen3_encoder.cu](src/qwen3_encoder.cu) — Zero-Python Qwen3-VL BPE tokenizer & FP8 text encoder
- [src/qwen_vae.cu](src/qwen_vae.cu) & [src/png_writer.cpp](src/png_writer.cpp) — Tiled Qwen-Image VAE decoder & pure-C++ PNG writer
- [src/lora.cpp](src/lora.cpp) — Multi-LoRA safetensors parser & GPU weight-space merger (plus `--lora-mode side` runtime branches)
- [src/safetensors.cpp](src/safetensors.cpp) & [src/memory.cpp](src/memory.cpp) — `mmap` reader, WDDM VRAM budget planner, `VramArena` & `AsyncWeightStreamer`
- [tests/](tests/) — Verification suites (`test_core`, `test_dit_e2e`, `test_encoder`, `test_vae`, `test_lora`)
- [src/json_mini.cpp](src/json_mini.cpp) & [include/fk/json_mini.h](include/fk/json_mini.h) — Dependency-free JSON helpers for the `--serve` protocol
- [__init__.py](__init__.py), [nodes.py](nodes.py), [fk_engine.py](fk_engine.py) — ComfyUI custom nodes and the resident-engine process manager
- [tools/](tools/) — Python smoke tests for the `--serve` protocol and the ComfyUI nodes
