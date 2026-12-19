# Qwen-Image-2.1 Latent Mask Inpainting (`--mask`)

`fast-krea` supports native **mask-guided local inpainting** for **Qwen-Image-2.1-Turbo** across the CLI (`--mask`), the resident `--serve` JSON-lines protocol, and the ComfyUI plugin (`Fast Qwen-Image 2.1 Turbo Sampler (T2I / I2I)` + [`workflows/qwen21_inpaint.json`](../workflows/qwen21_inpaint.json)).

![Qwen-Image-2.1 Inpainting Demo (Before / Mask / After)](images/qwen21_inpaint_demo.png)

---

## 1. Method: Exact Flow-Matching Latent Blending

Given a base image encoded to clean latent $z_0 \in \mathbb{R}^{64 \times H_{\text{lat}} \times W_{\text{lat}}}$, the initial Gaussian noise $\varepsilon$, and a soft mask $m \in [0, 1]^{H_{\text{lat}} \times W_{\text{lat}}}$ (`1.0` = regenerate, `0.0` = preserve):

After each Euler step to noise level $\sigma_{\text{next}}$:

$$z_{\text{known}} = (1 - \sigma_{\text{next}}) \cdot z_0 + \sigma_{\text{next}} \cdot \varepsilon$$

$$z \leftarrow m \odot z + (1 - m) \odot z_{\text{known}}$$

- Implemented in `q21_inpaint_blend_f32_kernel` ([`src/qwen21_dit_cuda.cu`](../src/qwen21_dit_cuda.cu)), running in FP32 immediately after `q21_euler_step_f32_kernel` (adds `< 0.1 ms/step` and `~1 MiB` temporary VRAM, zero impact on the captured resident Decode CUDA Graph).
- On the terminal step ($\sigma_{\text{next}} = 0$), unmasked regions ($m = 0$) receive the exact original latent $z_0$.
- The mask image is downsampled per `16×16` patch using luminance and optionally feathered with a separable latent-space box blur (`--mask-blur`, default `1`).
- When `--mask` is enabled, `ref_image_1` is resized directly to the exact target `(width, height)` so latent coordinates align 1:1 with the mask.

---

## 2. Usage

### CLI
```powershell
.\build\fast-krea.exe --model qwen21 `
  --ref-image base.png `
  --mask mask.png `
  --mask-blur 1 `
  --prompt "Put stylish round gold-rimmed sunglasses and a cozy red knitted scarf on the corgi dog, keep everything else consistent" `
  -W 1024 -H 1024 --seed 123 -o out_inpaint.png
```

### ComfyUI
Open [`workflows/qwen21_inpaint.json`](../workflows/qwen21_inpaint.json) (imported under **Workflows → `fast-krea` → `qwen21_inpaint`**):
1. Load your base image in `LoadImage`.
2. Right-click `LoadImage` → **Open in MaskEditor** and paint the area to regenerate (`white` / painted = regenerated, unpainted = preserved).
3. Connect `IMAGE` → `ref_image_1` and `MASK` → `mask` on `FastQwen21Sampler`.
4. Adjust `mask_blur` (`0..8`, default `1`) for feathered edge blending.

---

## 3. Verified RTX 5080 (16 GB WDDM, 1024×1024, 8-step Turbo)

| Metric | Value |
| :--- | :---: |
| **Mask active area / feather** | `9.3%`, `mask_blur=1` |
| **Unmasked region fidelity** | `MAE = 0.89` (**`PSNR = 43.51 dB`**) |
| **Masked region change** | `MAE = 25.27` (`nan = 0`) |
| **VAE Encode (`1024×1024`)** | `152.2 ms` |
| **Qwen3-VL ViT (`1024` slots)** | `3.94 s` |
| **Qwen3-VL-8B VLM prefill** | `421.0 ms` |
| **DiT 8-step denoise (`23/32` res + `9/32` stream)** | `8.90 s` (`decode_avg = 728.8 ms`) |
| **VAE Decode (`1×1` untiled)** | `531.3 ms` |
