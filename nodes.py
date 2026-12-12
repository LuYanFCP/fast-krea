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
                "executable": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "loras": ("FK_LORAS",),
            },
        }

    RETURN_TYPES = ("FK_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, model_dir, dit, text_encoder, tokenizer_dir, vae, residency,
             max_resident_blocks, executable, lora_mode="side", loras=None):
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
    """Picks a single LoRA from ComfyUI's models/loras folder."""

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
    CATEGORY = CATEGORY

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
    """Stacks up to 6 LoRAs (merged into the DiT weights at load time)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {f"lora_{i}": ("FK_LORA",) for i in range(1, 7)},
        }

    RETURN_TYPES = ("FK_LORAS",)
    RETURN_NAMES = ("loras",)
    FUNCTION = "stack"
    CATEGORY = CATEGORY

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
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(self, engine, prompt, width, height, steps, seed, cfg, mu, fp4_mode,
                 attention, cuda_graph, tiled_vae, negative_prompt=""):
        engine = engine_from_input(engine)
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"fast_krea_{uuid.uuid4().hex[:12]}.png"
        out_path = str(out_dir / filename)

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
        }

        t0 = time.time()
        reply = ENGINE.generate(engine["launch"], request, exe_hint=engine.get("executable", ""))
        elapsed = time.time() - t0
        timings = reply.get("timings_ms", {})
        log(
            f"generated {reply.get('width', width)}x{reply.get('height', height)} in {elapsed:.2f}s "
            f"(engine total {timings.get('total', 0.0) / 1000.0:.2f}s, mode={reply.get('mode', 'serve')})"
        )

        if not os.path.isfile(out_path):
            raise FastKreaError(f"engine did not produce an image at {out_path}")
        image = load_image_tensor(out_path)

        return {
            "ui": {"images": [{"filename": filename, "subfolder": "", "type": "temp"}]},
            "result": (image,),
        }


NODE_CLASS_MAPPINGS = {
    "FastKreaModelLoader": FastKreaModelLoader,
    "FastKreaLora": FastKreaLora,
    "FastKreaLoraStack": FastKreaLoraStack,
    "FastKreaSampler": FastKreaSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FastKreaModelLoader": "Fast Krea 2 Model Loader",
    "FastKreaLora": "Fast Krea 2 LoRA",
    "FastKreaLoraStack": "Fast Krea 2 LoRA Stack",
    "FastKreaSampler": "Fast Krea 2 Sampler",
}
