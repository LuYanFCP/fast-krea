"""ComfyUI nodes for the fast-krea native C++/CUDA Krea-2 engine.

The nodes are a thin wrapper around the standalone ``fast-krea`` executable: the
engine keeps the models resident in VRAM and answers JSON-lines requests, so a
1024x1024 image takes ~2 s after the first load (see fk_engine.py).
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # package-relative import (ComfyUI loads custom_nodes/<name>/__init__.py)
    from .fk_engine import ENGINE, FastKreaError, LaunchConfig, log
except ImportError:  # standalone import (tests, tooling)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fk_engine import ENGINE, FastKreaError, LaunchConfig, log  # type: ignore

try:
    import folder_paths  # type: ignore
except ImportError:  # pragma: no cover - allows importing outside ComfyUI
    folder_paths = None

CATEGORY = "fast-krea"
CATEGORY_COMMON = "fast-krea/common"
CATEGORY_KREA2 = "fast-krea/krea2"
CATEGORY_QWEN21 = "fast-krea/qwen21"
AUTO = "auto"
PLUGIN_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def default_model_dir() -> str:
    if folder_paths is not None:
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            return str(models_dir)
    return str(PLUGIN_DIR / "models")


def plugin_model_dir() -> Path:
    return PLUGIN_DIR / "models"


def list_model_files(folder_name: str, subdir: str) -> List[str]:
    """Combo entries: ComfyUI's registered folder plus this repo's own models/ dir."""
    names: List[str] = []
    if folder_paths is not None:
        try:
            names.extend(folder_paths.get_filename_list(folder_name))
        except Exception:
            pass
    for root in (Path(default_model_dir()) / subdir, plugin_model_dir() / subdir):
        if root.is_dir():
            names.extend(
                str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.safetensors")
            )
    seen = set()
    unique = [n for n in names if not (n in seen or seen.add(n))]
    return [AUTO] + sorted(unique)


def resolve_model_file(folder_name: str, subdir: str, model_dir: str, name: str) -> str:
    """Turns a combo entry (or a raw path) into an absolute file path ('' = engine default)."""
    if not name or name == AUTO:
        return ""
    if folder_paths is not None:
        try:
            full = folder_paths.get_full_path(folder_name, name)
            if full and os.path.isfile(full):
                return str(Path(full).resolve())
        except Exception:
            pass
    for cand in (Path(model_dir) / subdir / name, plugin_model_dir() / subdir / name, Path(name)):
        if cand.is_file():
            return str(cand.resolve())
    raise FastKreaError(f"model file not found: {name} (looked in {Path(model_dir) / subdir})")


def resolve_dir(model_dir: str, name: str) -> str:
    if not name:
        return ""
    cand = Path(name)
    if not cand.is_absolute():
        cand = Path(model_dir) / name
    return str(cand.resolve())


def temp_dir() -> Path:
    if folder_paths is not None:
        try:
            return Path(folder_paths.get_temp_directory())
        except Exception:
            pass
    return PLUGIN_DIR / "build" / "comfy_temp"


def load_image_tensor(path: str):
    """PNG -> ComfyUI IMAGE tensor [B, H, W, 3] float32 in [0, 1]."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


def save_image_tensor(image_tensor: Any, path: str) -> str:
    """ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1] -> PNG file on disk."""
    import numpy as np
    from PIL import Image

    arr = image_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        img = Image.fromarray(arr, mode="RGBA")
    else:
        img = Image.fromarray(arr[:, :, :3], mode="RGB")
    img.save(path, format="PNG")
    return path


def save_mask_tensor(mask_tensor: Any, path: str) -> str:
    """ComfyUI MASK tensor [B, H, W] or [H, W] float32 in [0, 1] -> grayscale PNG file."""
    import numpy as np
    from PIL import Image

    arr = mask_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    u8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, format="PNG")
    return path


def default_qwen21_dir() -> str:
    return "qwen_image_2.1_turbo"


def resolve_qwen21_dir(name: str) -> str:
    """Resolve a relative or absolute Qwen-Image-2.1 directory against ComfyUI's models/ then plugin models/."""
    raw = str(name or "").strip() or default_qwen21_dir()
    p = Path(raw)
    if p.is_absolute():
        return str(p.resolve())
    for base in (Path(default_model_dir()), Path(default_model_dir()) / "diffusion_models", plugin_model_dir()):
        cand = base / p
        if cand.is_dir():
            return str(cand.resolve())
    return str((Path(default_model_dir()) / p).resolve())


def free_comfy_vram() -> None:
    """Ask ComfyUI to release cached PyTorch models so native CUDA gets maximum VRAM."""
    try:
        import comfy.model_management as mm  # type: ignore
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass


def make_progress_callback(total_steps: int):
    """Return a step progress callback backed by ComfyUI's ProgressBar when available."""
    try:
        from comfy.utils import ProgressBar  # type: ignore
        pbar = ProgressBar(max(1, int(total_steps)))
        last = [0]

        def _cb(step: int, total: int) -> None:
            if total > 0 and pbar.total != total:
                pbar.total = total
            if step > last[0]:
                pbar.update(step - last[0])
                last[0] = step

        return _cb
    except Exception:
        return None


def engine_from_input(engine: Any) -> Dict[str, Any]:
    if not isinstance(engine, dict) or "launch" not in engine:
        raise FastKreaError("the 'engine' input must come from a Fast Krea 2 Model Loader node")
    return engine


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------
class FastKreaModelLoader:
    """Resolves model paths and holds the launch-time (load-time) engine settings."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_dir": ("STRING", {"default": default_model_dir(), "multiline": False}),
                "dit": (list_model_files("diffusion_models", "diffusion_models"), {"default": AUTO}),
                "text_encoder": (list_model_files("text_encoders", "text_encoders"), {"default": AUTO}),
                "tokenizer_dir": ("STRING", {"default": "text_encoders/qwen3vl_tokenizer", "multiline": False}),
                "vae": (list_model_files("vae", "vae"), {"default": AUTO}),
                "residency": (["auto", "resident", "staged"], {"default": "auto"}),
                "lora_mode": (["side", "merge"], {"default": "side"}),
                "max_resident_blocks": ("INT", {"default": -1, "min": -1, "max": 28, "step": 1}),
                "prompt_cache": ("BOOLEAN", {"default": True}),
                "executable": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "loras": ("FK_LORAS",),
            },
        }

    RETURN_TYPES = ("FK_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "load"
    CATEGORY = CATEGORY_KREA2

    def load(self, model_dir, dit, text_encoder, tokenizer_dir, vae, residency,
             max_resident_blocks, executable, lora_mode="side", prompt_cache=True, loras=None):
        model_dir = str(model_dir).strip() or default_model_dir()
        if not Path(model_dir).is_dir():
            raise FastKreaError(f"model_dir does not exist: {model_dir}")

        launch = LaunchConfig(
            model_dir=str(Path(model_dir).resolve()),
            dit=resolve_model_file("diffusion_models", "diffusion_models", model_dir, dit),
            text_encoder=resolve_model_file("text_encoders", "text_encoders", model_dir, text_encoder),
            tokenizer_dir=resolve_dir(model_dir, tokenizer_dir),
            vae=resolve_model_file("vae", "vae", model_dir, vae),
            loras=[(str(spec["path"]), float(spec["strength"])) for spec in (loras or [])],
            residency=residency,
            max_resident_blocks=int(max_resident_blocks),
            lora_mode=str(lora_mode),
            prompt_cache=bool(prompt_cache),
        )

        if launch.tokenizer_dir and not (Path(launch.tokenizer_dir) / "vocab.json").is_file():
            raise FastKreaError(
                f"tokenizer_dir '{launch.tokenizer_dir}' does not contain vocab.json "
                "(expected the Qwen3-VL tokenizer folder)"
            )
        for label, path in (("DiT", launch.dit), ("text encoder", launch.text_encoder), ("VAE", launch.vae)):
            if path and not Path(path).is_file():
                raise FastKreaError(f"{label} checkpoint not found: {path}")

        log(f"engine configured: model_dir={launch.model_dir} residency={launch.residency} "
            f"loras={len(launch.loras)}")
        return ({
            "launch": launch,
            "executable": str(executable).strip(),
            "label": "fast-krea",
        },)


class FastKreaLora:
    """Common LoRA selector shared by Krea-2 and Qwen-Image-2.1-Turbo (from ComfyUI's models/loras)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora": (list_model_files("loras", "loras")[1:] or [AUTO],),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FK_LORA",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "select"
    CATEGORY = CATEGORY_COMMON

    def select(self, lora, strength):
        if lora == AUTO:
            raise FastKreaError("no LoRA file found in models/loras")
        path = None
        if folder_paths is not None:
            try:
                full = folder_paths.get_full_path("loras", lora)
                if full and os.path.isfile(full):
                    path = str(Path(full).resolve())
            except Exception:
                path = None
        if path is None:
            for root in (Path(default_model_dir()) / "loras", plugin_model_dir() / "loras"):
                cand = root / lora
                if cand.is_file():
                    path = str(cand.resolve())
                    break
        if path is None:
            raise FastKreaError(f"LoRA file not found: {lora}")
        return ({"path": path, "strength": float(strength), "name": lora},)


class FastKreaLoraStack:
    """Common LoRA stack (up to 6 LoRAs) shared by Krea-2 and Qwen-Image-2.1-Turbo."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {f"lora_{i}": ("FK_LORA",) for i in range(1, 7)},
        }

    RETURN_TYPES = ("FK_LORAS",)
    RETURN_NAMES = ("loras",)
    FUNCTION = "stack"
    CATEGORY = CATEGORY_COMMON

    def stack(self, **kwargs):
        loras = [kwargs[f"lora_{i}"] for i in range(1, 7) if kwargs.get(f"lora_{i}")]
        return (loras,)


class FastKreaSampler:
    """Generates an image with the resident fast-krea engine."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("FK_ENGINE",),
                "prompt": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 200, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFF, "control_after_generate": True}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.05}),
                "mu": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 10.0, "step": 0.01}),
                "fp4_mode": (["all", "mixed"], {"default": "all"}),
                "attention": (["fp8", "fp16"], {"default": "fp8"}),
                "cuda_graph": ("BOOLEAN", {"default": True}),
                "tiled_vae": (["auto", "on", "off"], {"default": "auto"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": True}),
                "init_image": ("IMAGE",),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
                "unload_after": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY_KREA2

    def generate(self, engine, prompt, width, height, steps, seed, cfg, mu, fp4_mode,
                 attention, cuda_graph, tiled_vae, negative_prompt="", init_image=None,
                 denoise=1.0, lora_scale=1.0, free_comfy_vram=True, unload_after=False):
        engine = engine_from_input(engine)
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        if free_comfy_vram:
            globals()["free_comfy_vram"]()

        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = uuid.uuid4().hex[:12]
        filename = f"fast_krea_{run_tag}.png"
        out_path = str(out_dir / filename)

        init_path = ""
        try:
            if init_image is not None:
                init_path = str(out_dir / f"fast_krea_init_{run_tag}.png")
                save_image_tensor(init_image, init_path)

            request = {
                "prompt": str(prompt),
                "neg_prompt": str(negative_prompt or ""),
                "out": out_path,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "seed": int(seed),
                "cfg": float(cfg),
                "mu": float(mu),
                "fp4_mode": str(fp4_mode),
                "fp8_attn": attention == "fp8",
                "cuda_graph": bool(cuda_graph),
                "tiled_vae": {"auto": -1, "on": 1, "off": 0}[tiled_vae],
                "lora_scale": float(lora_scale),
                "denoise": float(denoise),
            }
            if init_path:
                request["init_image"] = init_path

            t0 = time.time()
            reply = ENGINE.generate(
                engine["launch"],
                request,
                exe_hint=engine.get("executable", ""),
                on_progress=make_progress_callback(int(steps)),
            )
            elapsed = time.time() - t0
        finally:
            if init_path:
                try:
                    os.remove(init_path)
                except OSError:
                    pass
        timings = reply.get("timings_ms", {})
        log(
            f"generated {reply.get('width', width)}x{reply.get('height', height)} in {elapsed:.2f}s "
            f"(engine total {timings.get('total', 0.0) / 1000.0:.2f}s, mode={reply.get('mode', 'serve')})"
        )

        if unload_after:
            ENGINE.shutdown()

        if not os.path.isfile(out_path):
            raise FastKreaError(f"engine did not produce an image at {out_path}")
        image = load_image_tensor(out_path)

        return {
            "ui": {"images": [{"filename": filename, "subfolder": "", "type": "temp"}]},
            "result": (image,),
        }


class FastQwen21Sampler:
    """Qwen-Image-2.1-Turbo 8-step T2I & multi-reference I2I editing node (native BF16 CUDA)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": True}),
                "qwen21_dir": ("STRING", {"default": default_qwen21_dir(), "multiline": False}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFF, "control_after_generate": True}),
                "max_resident_blocks": ("INT", {"default": -1, "min": -1, "max": 32, "step": 1}),
                "tiled_vae": (["auto", "on", "off"], {"default": "auto"}),
                "prompt_cache": ("BOOLEAN", {"default": True}),
                "executable": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "loras": ("FK_LORAS",),
                "lora_mode": (["merge", "side"], {"default": "merge"}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "mask": ("MASK",),
                "mask_blur": ("INT", {"default": 1, "min": 0, "max": 8, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY_QWEN21

    def generate(
        self,
        prompt,
        qwen21_dir,
        width,
        height,
        seed,
        max_resident_blocks,
        tiled_vae,
        prompt_cache,
        executable,
        loras=None,
        lora_mode="merge",
        lora_scale=1.0,
        free_comfy_vram=True,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        mask=None,
        mask_blur=1,
    ):
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        if free_comfy_vram:
            globals()["free_comfy_vram"]()

        qdir = resolve_qwen21_dir(qwen21_dir)
        if not Path(qdir).is_dir():
            raise FastKreaError(
                f"qwen21_dir not found: '{qwen21_dir}' "
                f"(checked {Path(default_model_dir()) / qwen21_dir} and {plugin_model_dir() / qwen21_dir})"
            )

        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = uuid.uuid4().hex[:12]
        filename = f"fast_qwen21_{run_tag}.png"
        out_path = str(out_dir / filename)

        ref_paths: List[str] = []
        mask_path = ""
        try:
            for idx, ref_img in enumerate((ref_image_1, ref_image_2, ref_image_3, ref_image_4), start=1):
                if ref_img is not None:
                    ref_path = str(out_dir / f"fast_qwen21_ref{idx}_{run_tag}.png")
                    save_image_tensor(ref_img, ref_path)
                    ref_paths.append(ref_path)
            if mask is not None and ref_paths:
                mask_path = str(out_dir / f"fast_qwen21_mask_{run_tag}.png")
                save_mask_tensor(mask, mask_path)

            lora_list: List[Tuple[str, float]] = []
            eff_scale = float(lora_scale)
            is_side = (str(lora_mode) == "side")
            for spec in (loras or []):
                if isinstance(spec, dict) and spec.get("path"):
                    s = float(spec.get("strength", 1.0))
                    lora_list.append((str(spec["path"]), s if is_side else s * eff_scale))
                elif isinstance(spec, (tuple, list)) and len(spec) >= 2 and spec[0]:
                    s = float(spec[1])
                    lora_list.append((str(spec[0]), s if is_side else s * eff_scale))
            t0 = time.time()
            reply = ENGINE.generate_qwen21(
                prompt=str(prompt),
                out_path=out_path,
                width=int(width),
                height=int(height),
                seed=int(seed),
                qwen21_dir=str(Path(qdir).resolve()),
                ref_images=ref_paths,
                mask_path=mask_path,
                mask_blur=int(mask_blur),
                loras=lora_list,
                lora_mode=str(lora_mode),
                lora_scale=eff_scale if is_side else 1.0,
                max_resident_blocks=int(max_resident_blocks),
                tiled_vae={"auto": -1, "on": 1, "off": 0}[tiled_vae],
                prompt_cache=bool(prompt_cache),
                exe_hint=str(executable).strip(),
                on_progress=make_progress_callback(8),
            )
            elapsed = time.time() - t0
            log(
                f"Qwen-Image-2.1 ({reply.get('mode', 'qwen21')}) generated "
                f"{width}x{height} in {elapsed:.2f}s (refs={len(ref_paths)}, mask={bool(mask_path)}, loras={len(lora_list)})"
            )
        finally:
            for p in ref_paths + ([mask_path] if mask_path else []):
                try:
                    os.remove(p)
                except OSError:
                    pass

        if not os.path.isfile(out_path):
            raise FastKreaError(f"Qwen-Image-2.1 did not produce an image at {out_path}")
        image = load_image_tensor(out_path)
        return {
            "ui": {"images": [{"filename": filename, "subfolder": "", "type": "temp"}]},
            "result": (image,),
        }


class FastKreaUnload:
    """Stops the resident fast-krea engine to immediately release all native CUDA VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "unload"
    CATEGORY = CATEGORY_COMMON

    def unload(self, image):
        ENGINE.shutdown()
        return (image,)


NODE_CLASS_MAPPINGS = {
    "FastKreaModelLoader": FastKreaModelLoader,
    "FastKreaLora": FastKreaLora,
    "FastKreaLoraStack": FastKreaLoraStack,
    "FastKreaSampler": FastKreaSampler,
    "FastQwen21Sampler": FastQwen21Sampler,
    "FastKreaUnload": FastKreaUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FastKreaModelLoader": "Fast Krea 2 Model Loader",
    "FastKreaLora": "Fast Common LoRA",
    "FastKreaLoraStack": "Fast Common LoRA Stack",
    "FastKreaSampler": "Fast Krea 2 Sampler",
    "FastQwen21Sampler": "Fast Qwen-Image 2.1 Turbo Sampler (T2I / I2I)",
    "FastKreaUnload": "Fast Common Unload / Free VRAM",
}
