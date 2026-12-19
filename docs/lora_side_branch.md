# Runtime Side-Branch LoRA (`--lora-mode side`)

`fast-krea` supports two ways of applying LoRA deltas:

| Mode | What happens at load time | Inference cost | Delta fidelity on NVFP4 |
| :--- | :--- | :---: | :---: |
| `side` (**default**) | Quantized weights stay **bit-exact**; `scale * B (A x)` is added as a BF16 branch at runtime | +16–22% wall-clock | **100%** |
| `merge` | Deltas are fused into the weights on GPU, then the fused weights are **re-quantized** back to the checkpoint format | 0 ms | **~13%** |

---

## 1. Why side mode exists

The `merge` path is exact for BF16 weights, but NVFP4/FP8 weights must be re-quantized after the
delta is added. On NVFP4 that loses most of the LoRA:

* a LoRA delta is only **1–2%** of the weight magnitude (`|delta| / |W|` measured 1.17–2.44%),
* the E2M1 (4-bit) grid has **50–100% relative steps**, so a delta far below half a grid step is
  mostly rounded away,
* the UE4M3 per-16-element block scales are re-derived from the merged block amax, which
  re-normalizes blocks whose largest code is not 6 and pushes their values off the E2M1 grid.

Measured on `DeepSeekChan-Plus` (strength 1.0, CPU replica of the exact GPU path):

| Layer | `\|delta\|/\|W\|` | applied `surv` | **effective `proj`** | direction `cos` |
| :--- | :---: | :---: | :---: | :---: |
| `blocks.0.attn.wq` | 1.39% | 0.40 | **0.10** | 0.25 |
| `blocks.0.attn.wo` | 2.44% | 0.65 | **0.29** | 0.45 |
| `blocks.0.mlp.up` | 1.17% | 0.17 | **0.02** | 0.10 |
| `blocks.13.mlp.down` | 1.77% | 0.36 | **0.10** | 0.26 |

`proj = <W_after - W_base, delta> / ||delta||^2` — the fraction of the delta that actually lands in
its own direction. FP8 scores `proj = 0.70`, `cos = 0.76`; BF16 is 1.0 by construction.

Side mode removes the re-quantization from the LoRA path entirely.

---

## 2. What it does

For every **quantized** linear that has a LoRA delta:

```text
y[rows, out] = W_quant · x[rows, in]  +  scale · ( x[rows, in] · A[rank, in]^T ) · B[out, rank]^T
```

* `A` and `B` are uploaded once at load time as BF16 and stay resident in VRAM.
* The base weights are **never touched** — no re-quantization, no `weight_scale` change.
* Two extra BF16 GEMMs per layer and step (`rows x rank x in` and `rows x out x rank`), i.e. roughly
  **1% extra FLOPs** for rank 32 against `K = 6144`.
* BF16 linears keep the load-time merge, which is already lossless (no re-quantization involved).

The branch uses the **un-quantized BF16 activations** that are already available at every projection
site, so it does not inherit the W4A4 activation quantization error either.

---

## 3. Code map

| File | What was added |
| :--- | :--- |
| `include/fk/lora.h` | `enum class LoraMode { Merge, Side }` |
| `include/fk/krea2_dit.h` | `LoraBranch` (`d_a`, `d_b`, `rank`, `out/in`, `scale`), `BlockLoraPtrs`, `DeviceLinear::lora`, `SampleConfig::lora_scale`, `set_lora_scale()`, `apply_lora_branches()`, `ensure_lora_scratch()` |
| `src/krea2_dit.cpp` | `load_weights(..., LoraMode)` builds a canonical-key → format map, uploads A/B for quantized layers only, builds `block_lora_ptrs_` once, and hooks the branch into `run_proj_nvfp4` / `run_proj_fp8` / `linear_bf16_in` (covers DiT blocks, TextFusion blocks, resident **and** pinned-streamed weight views) |
| `src/main.cpp` | `--lora-mode <merge\|side>`, serve request field `lora_scale` |
| `fk_engine.py` | `LaunchConfig.lora_mode` (added to `argv()` and the process cache key) |
| `nodes.py` | `Fast Krea 2 Model Loader` input `lora_mode` (default `side`) |

Scratch for the intermediate `t[rows, rank]` is allocated **before** CUDA Graph capture, so pointers
stay stable across captures; branches are plain stream-ordered GEMMs and capture cleanly.

---

## 4. Usage

```powershell
# CLI
.\build\fast-krea.exe --lora-mode side `
  --lora "models\loras\deepseek girl.safetensors:1.0" -p "..." -o out.png

# --serve: strength can be changed per request, no reload
{"id":1,"prompt":"...","out":"a.png","lora_scale":0.6}
```

`lora_scale` is a **global multiplier** on top of every branch scale (`strength * alpha / rank`), so a
single request can dial the whole stack up or down; changing *which* LoRAs are loaded still requires a
reload (the A/B tensors are uploaded at load time).

### ComfyUI `Fast Common LoRA` Diagnostics (`LUY-12`)

- **`Fast Common LoRA` / `Fast Common LoRA Stack`** now inspect `.safetensors` headers lazily (no weight loading) and expose a trailing `info` (`STRING`) output + UI text summarizing:
  - detected architecture (`Krea-2` / `Qwen-Image-2.1` / `hybrid/both` / `unknown`),
  - LoRA rank (`r=...`), tensor count, file size (`MiB`), dtype, and effective `strength`,
  - warnings on unrecognized key layouts or mixed architectures in the same stack.
- **`Fast Krea 2 Sampler` / `Fast Qwen-Image 2.1 Turbo Sampler`** log and return live `lora_scale`, `lora_mode`, VRAM residency (e.g. `res=26/32 + stream=6/32` or `res=staged`), and free VRAM (`GiB`) from `--serve`.

---

## 5. Measured cost (RTX 5080, NVFP4, `deepseek girl` @1.0, 8 steps, warm runs)

| Resolution | Mode | DiT (ms) min/mean | Total (ms) min/mean | vs `merge` |
| :--- | :--- | :---: | :---: | :---: |
| 2560×1088 | `merge` | 6118 / 6149 | 6576 / 6668 | — |
| | **`side`** | **7174 / 7215** | **7647 / 7800** | **+16.3%** |
| | no LoRA | 6141 / 6180 | 6619 / 6756 | ≈ 0% |
| 1024×1024 | `merge` | 1806 / 1828 | 1962 / 2020 | — |
| | **`side`** | **2194 / 2211** | **2347 / 2472** | **+19.6%** |
| | no LoRA | 1807 / 1828 | 1961 / 2083 | ≈ 0% |

Memory: `256 branches on 256 quantized layers, 217.9 MiB VRAM` for this LoRA (≈ 1.3 GiB for a
six-LoRA stack). `merge` adds no inference-time memory.

Reproduce with `build/bench_lora_mode.py` (edit the LoRA path / resolutions at the top).

---

## 6. Quality check

Same prompt and seed, `deepseek girl` @1.0, 2560×1088:

![merge vs side-branch comparison](images/lora_side_branch_compare.jpg)

| Path | Result |
| :--- | :--- |
| FP8 `merge` | full character (reference) |
| NVFP4 `merge` | visibly weakened — shorter hair, simplified tail, fewer frills |
| **NVFP4 `side`** | **matches FP8** — long blue hair, fin ears, frilled apron, textured whale tail |
| NVFP4 `side`, `lora_scale = 0` | equals the base model (per-request strength works) |

Character close-up (same seed, cropped from the 2560×1088 renders):

![character close-up: FP8 merge vs NVFP4 merge vs NVFP4 side](images/lora_side_branch_zoom.jpg)

---

## 7. LoRA sources

LoRA weights are **not** redistributed in this repository (`models/` is gitignored) — download them
from the sources below and drop them into `models/loras/`. The LoRAs used for the measurements above
come from:

| LoRA | Source |
| :--- | :--- |
| `deepseek girl` (character LoRA, rank 32, trigger word `dskchan`) | <https://civarchive.com/models/3047174?modelVersionId=3464459> |
| `DeepSeekChan-Plus_c1-st6000` (trigger `Char_FreeLoaderFatFish_DeepSeekChan`) | ModelScope `Artanis202608/Krea2Turbo-Char_FreeLoaderFatFish_DeepSeekChan-Plus` |
| `devilworld/*` style LoRAs (`93biscuit-krea`, `real-anime-krea2`, `anima-krea2`, `anime-krea2`, `mo-dare-krea2`, `nendoroid-krea2`, `1999-krea`, `paruno-krea-2-Turbo`, `tamomoko-krea2`, `torinon-mix`) | ModelScope `Devilworld/*` |

The comparison images in `docs/images/` are renders produced with these LoRAs and are stored with
Git LFS; no weights are included in the repository.

---

## 8. Notes and limitations

* Branch A/B tensors live in VRAM for the whole run; a large stack (6 LoRAs ≈ 1.3 GiB) eats into the
  activation budget on a 16 GB card. They could be moved to pinned host memory and uploaded per
  layer if that ever becomes the bottleneck.
* Streamed (pinned) DiT blocks still stream their base weights; only the small A/B branches stay
  resident, so side mode composes with hybrid streaming.
* Caching cuBLASLt descriptors per shape was tried to remove the per-call setup of the tiny branch
  GEMMs and caused an access violation in `gemm_bf16`; the current implementation keeps the original
  per-call descriptor path.
* `side` is the default everywhere (CLI, `--serve`, ComfyUI loader) because it is the only mode that
  preserves a LoRA on NVFP4; pass `--lora-mode merge` for the old zero-overhead behaviour.
