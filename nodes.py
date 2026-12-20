"""ComfyUI nodes for the fast-krea native C++/CUDA Krea-2 engine.

The nodes are a thin wrapper around the standalone ``fast-krea`` executable: the
engine keeps the models resident in VRAM and answers JSON-lines requests, so a
1024x1024 image takes ~2 s after the first load (see fk_engine.py).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
CATEGORY_MOSS = "fast-krea/moss"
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


def make_batch_progress_callback(batch_size: int, steps_per_item: int):
    """Return (set_item_idx, on_progress) spanning batch_size * steps_per_item."""
    batch_size = max(1, int(batch_size))
    steps_per_item = max(1, int(steps_per_item))
    if batch_size == 1:
        return (lambda _idx: None), make_progress_callback(steps_per_item)
    try:
        from comfy.utils import ProgressBar  # type: ignore
        pbar = ProgressBar(batch_size * steps_per_item)
        state = {"item": 0, "done": 0}

        def _set_item(idx: int) -> None:
            state["item"] = int(idx)

        def _cb(step: int, total: int) -> None:
            per = max(1, int(total) if total > 0 else steps_per_item)
            target_total = batch_size * per
            if pbar.total != target_total:
                pbar.total = target_total
            cur = state["item"] * per + max(0, min(int(step), per))
            if cur > state["done"]:
                pbar.update(cur - state["done"])
                state["done"] = cur

        return _set_item, _cb
    except Exception:
        return (lambda _idx: None), None


def concat_image_tensors(images: List[Any]) -> Any:
    if len(images) == 1:
        return images[0]
    import torch  # type: ignore
    return torch.cat(images, dim=0)


def engine_from_input(engine: Any) -> Dict[str, Any]:
    if not isinstance(engine, dict) or "launch" not in engine:
        raise FastKreaError("the 'engine' input must come from a Fast Krea 2 Model Loader node")
    return engine


def inspect_lora_safetensors(path: str) -> Dict[str, Any]:
    """Read only the JSON header of a LoRA .safetensors file to detect arch, rank, and tensor count."""
    info: Dict[str, Any] = {
        "arch": "unknown",
        "tensors": 0,
        "rank": None,
        "dtypes": [],
        "size_mib": 0.0,
        "warning": "",
    }
    try:
        p = Path(path)
        if not p.is_file():
            info["warning"] = "file not found"
            return info
        info["size_mib"] = p.stat().st_size / (1024.0 * 1024.0)
        with p.open("rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) != 8:
                info["warning"] = "invalid safetensors header"
                return info
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
                info["warning"] = f"unexpected header length ({hdr_len})"
                return info
            header = json.loads(f.read(hdr_len).decode("utf-8", errors="replace"))
    except Exception as exc:
        info["warning"] = f"header read failed: {exc}"
        return info

    keys = [k for k in header.keys() if k != "__metadata__"]
    info["tensors"] = len(keys)
    if not keys:
        info["warning"] = "no tensors in safetensors"
        return info

    dtypes = sorted({str(header[k].get("dtype", "")) for k in keys if isinstance(header[k], dict) and header[k].get("dtype")})
    info["dtypes"] = dtypes

    has_qwen21 = any(
        ("img_mod" in k or "txt_mod" in k or "img_mlp" in k or "txt_mlp" in k
         or "add_q_proj" in k or "add_k_proj" in k or "add_v_proj" in k or "to_add_out" in k)
        for k in keys
    )
    has_krea2 = any(
        ("text_fusion." in k or "final_layer.linear" in k)
        or ("blocks." in k and ("attn.wq" in k or "attn.wk" in k or "attn.wv" in k or "attn.wo" in k or "attn.gate" in k or "mlp.gate" in k))
        or ("double_blocks." in k or "single_blocks." in k)
        for k in keys
    )
    if has_qwen21 and not has_krea2:
        info["arch"] = "Qwen-Image-2.1"
    elif has_krea2 and not has_qwen21:
        info["arch"] = "Krea-2"
    elif has_qwen21 and has_krea2:
        info["arch"] = "hybrid/both"
    else:
        info["arch"] = "unknown"
        info["warning"] = "unrecognized LoRA key layout (may have unmatched layers)"

    ranks: set[int] = set()
    for k in keys:
        if any(tag in k for tag in ("lora_down", "lora_A", ".lora_a")):
            meta = header.get(k)
            if isinstance(meta, dict):
                shape = meta.get("shape")
                if isinstance(shape, list) and len(shape) == 2:
                    ranks.add(int(min(shape[0], shape[1])))
    if ranks:
        info["rank"] = sorted(ranks)[0] if len(ranks) == 1 else sorted(ranks)
    return info


def format_lora_summary(name: str, strength: float, meta: Dict[str, Any]) -> str:
    rank_str = f"r={meta['rank']}" if meta.get("rank") is not None else "r=?"
    dtype_str = "/".join(meta.get("dtypes") or ["?"])
    line = (
        f"{name} | strength={strength:+.2f} | arch={meta.get('arch', 'unknown')} | "
        f"{rank_str} | {meta.get('tensors', 0)} tensors | {meta.get('size_mib', 0.0):.1f} MiB ({dtype_str})"
    )
    if meta.get("warning"):
        line += f" | WARN: {meta['warning']}"
    return line


def format_residency_status(ready_info: Dict[str, Any], reply: Dict[str, Any]) -> str:
    parts: List[str] = []
    if ready_info.get("staged"):
        parts.append("res=staged")
    elif "resident_blocks" in ready_info and "streamed_blocks" in ready_info:
        res_b = int(ready_info.get("resident_blocks", 0))
        str_b = int(ready_info.get("streamed_blocks", 0))
        tot_b = res_b + str_b
        parts.append(f"res={res_b}/{tot_b} + stream={str_b}/{tot_b}")
    vram_free = reply.get("vram_free_gib", ready_info.get("vram_free_gib"))
    if vram_free is not None:
        parts.append(f"vram_free={float(vram_free):.2f}GiB")
    return " | ".join(parts) if parts else "res=unknown"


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

    RETURN_TYPES = ("FK_LORA", "STRING")
    RETURN_NAMES = ("lora", "info")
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
        meta = inspect_lora_safetensors(path)
        summary = format_lora_summary(lora, float(strength), meta)
        log(f"LoRA selected: {summary}")
        spec = {"path": path, "strength": float(strength), "name": lora, "meta": meta}
        return {"ui": {"text": [summary]}, "result": (spec, summary)}


class FastKreaLoraStack:
    """Common LoRA stack (up to 6 LoRAs) shared by Krea-2 and Qwen-Image-2.1-Turbo."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {f"lora_{i}": ("FK_LORA",) for i in range(1, 7)},
        }

    RETURN_TYPES = ("FK_LORAS", "STRING")
    RETURN_NAMES = ("loras", "info")
    FUNCTION = "stack"
    CATEGORY = CATEGORY_COMMON

    def stack(self, **kwargs):
        loras = [kwargs[f"lora_{i}"] for i in range(1, 7) if kwargs.get(f"lora_{i}")]
        lines: List[str] = []
        arches: set[str] = set()
        for spec in loras:
            meta = spec.get("meta") or inspect_lora_safetensors(spec.get("path", ""))
            arches.add(str(meta.get("arch", "unknown")))
            lines.append(format_lora_summary(str(spec.get("name", "?")), float(spec.get("strength", 1.0)), meta))
        if len(arches) > 1:
            lines.append(f"WARN: mixed LoRA architectures detected: {sorted(arches)}")
        summary = "\n".join(lines) if lines else "(empty LoRA stack)"
        if loras:
            log(f"LoRA stack ({len(loras)}):\n  " + summary.replace("\n", "\n  "))
        return {"ui": {"text": [summary]}, "result": (loras, summary)}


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
                "mask": ("MASK",),
                "mask_blur": ("INT", {"default": 1, "min": 0, "max": 8, "step": 1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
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
                 denoise=1.0, mask=None, mask_blur=1, batch_size=1, lora_scale=1.0,
                 free_comfy_vram=True, unload_after=False):
        engine = engine_from_input(engine)
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        if free_comfy_vram:
            globals()["free_comfy_vram"]()

        n_batch = max(1, min(16, int(batch_size)))
        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = uuid.uuid4().hex[:12]

        init_path = ""
        mask_path = ""
        images: List[Any] = []
        ui_images: List[Dict[str, str]] = []
        reply: Dict[str, Any] = {}
        set_item, on_progress = make_batch_progress_callback(n_batch, int(steps))
        t0 = time.time()
        try:
            if init_image is not None:
                init_path = str(out_dir / f"fast_krea_init_{run_tag}.png")
                save_image_tensor(init_image, init_path)
            if mask is not None and init_path:
                mask_path = str(out_dir / f"fast_krea_mask_{run_tag}.png")
                save_mask_tensor(mask, mask_path)

            for b in range(n_batch):
                set_item(b)
                filename = f"fast_krea_{run_tag}.png" if n_batch == 1 else f"fast_krea_{run_tag}_{b}.png"
                out_path = str(out_dir / filename)
                request = {
                    "prompt": str(prompt),
                    "neg_prompt": str(negative_prompt or ""),
                    "out": out_path,
                    "width": int(width),
                    "height": int(height),
                    "steps": int(steps),
                    "seed": int(seed) + b,
                    "cfg": float(cfg),
                    "mu": float(mu),
                    "fp4_mode": str(fp4_mode),
                    "fp8_attn": attention == "fp8",
                    "cuda_graph": bool(cuda_graph),
                    "tiled_vae": {"auto": -1, "on": 1, "off": 0}[tiled_vae],
                    "lora_scale": float(lora_scale),
                    "denoise": float(denoise),
                    "mask_blur": int(mask_blur),
                }
                if init_path:
                    request["init_image"] = init_path
                if mask_path:
                    request["mask"] = mask_path

                reply = ENGINE.generate(
                    engine["launch"],
                    request,
                    exe_hint=engine.get("executable", ""),
                    on_progress=on_progress,
                )
                if not os.path.isfile(out_path):
                    raise FastKreaError(f"engine did not produce an image at {out_path}")
                images.append(load_image_tensor(out_path))
                ui_images.append({"filename": filename, "subfolder": "", "type": "temp"})
            elapsed = time.time() - t0
        finally:
            for p in (init_path, mask_path):
                if p:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        timings = reply.get("timings_ms", {})
        res_status = format_residency_status(ENGINE.ready_info(), reply)
        status_line = (
            f"generated {n_batch}x {reply.get('width', width)}x{reply.get('height', height)} in {elapsed:.2f}s "
            f"(last engine {timings.get('total', 0.0) / 1000.0:.2f}s, mode={reply.get('mode', 'serve')}, "
            f"lora_scale={float(lora_scale):.2f}, {res_status})"
        )
        log(status_line)

        if unload_after:
            ENGINE.shutdown()

        return {
            "ui": {
                "images": ui_images,
                "text": [status_line],
            },
            "result": (concat_image_tensors(images),),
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
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
                "dit_precision": (["auto", "fp8", "bf16"], {"default": "auto"}),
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
        batch_size=1,
        dit_precision="auto",
    ):
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        if free_comfy_vram:
            globals()["free_comfy_vram"]()

        qdir = resolve_qwen21_dir(qwen21_dir)
        qdir_path = Path(qdir)
        if not qdir_path.is_dir():
            raise FastKreaError(
                f"qwen21_dir not found: '{qwen21_dir}' "
                f"(checked {Path(default_model_dir()) / qwen21_dir} and {plugin_model_dir() / qwen21_dir})"
            )

        dit_path = ""
        prec = str(dit_precision or "auto").lower()
        if prec in ("auto", "fp8"):
            fp8_cand = qdir_path / "Qwen-Image-2.1-Turbo-FP8.safetensors"
            if not fp8_cand.is_file():
                matches = sorted(qdir_path.glob("*FP8*.safetensors")) + sorted(qdir_path.glob("*fp8*.safetensors"))
                if matches:
                    fp8_cand = matches[0]
            if fp8_cand.is_file():
                dit_path = str(fp8_cand.resolve())
                prec = "fp8"
            elif prec == "fp8":
                raise FastKreaError(
                    f"dit_precision='fp8' requested, but no FP8 .safetensors found in {qdir_path}"
                )
            else:
                prec = "bf16"

        n_batch = max(1, min(16, int(batch_size)))
        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = uuid.uuid4().hex[:12]

        ref_paths: List[str] = []
        mask_path = ""
        images: List[Any] = []
        ui_images: List[Dict[str, str]] = []
        reply: Dict[str, Any] = {}
        set_item, on_progress = make_batch_progress_callback(n_batch, 8)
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
            for b in range(n_batch):
                set_item(b)
                filename = f"fast_qwen21_{run_tag}.png" if n_batch == 1 else f"fast_qwen21_{run_tag}_{b}.png"
                out_path = str(out_dir / filename)
                reply = ENGINE.generate_qwen21(
                    prompt=str(prompt),
                    out_path=out_path,
                    width=int(width),
                    height=int(height),
                    seed=int(seed) + b,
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
                    dit_path=dit_path,
                    exe_hint=str(executable).strip(),
                    on_progress=on_progress,
                )
                if not os.path.isfile(out_path):
                    raise FastKreaError(f"Qwen-Image-2.1 did not produce an image at {out_path}")
                images.append(load_image_tensor(out_path))
                ui_images.append({"filename": filename, "subfolder": "", "type": "temp"})
            elapsed = time.time() - t0
            res_status = format_residency_status(ENGINE.ready_info(), reply)
            status_line = (
                f"Qwen-Image-2.1 [{prec}] ({reply.get('mode', 'qwen21')}) generated "
                f"{n_batch}x {width}x{height} in {elapsed:.2f}s "
                f"(refs={len(ref_paths)}, mask={bool(mask_path)}, loras={len(lora_list)}, "
                f"lora_mode={lora_mode}, lora_scale={eff_scale:.2f}, {res_status})"
            )
            log(status_line)
        finally:
            for p in ref_paths + ([mask_path] if mask_path else []):
                try:
                    os.remove(p)
                except OSError:
                    pass

        return {
            "ui": {
                "images": ui_images,
                "text": [status_line],
            },
            "result": (concat_image_tensors(images),),
        }


class FastMossSampler:
    """MOSS-Image-SFT T2I node (5B 42-layer DiT + Qwen3.5-9B TE + FLUX.2 VAE, native CUDA)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": True}),
                "moss_dir": ("STRING", {"default": "moss_image_sft", "multiline": False}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100, "step": 1}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFF, "control_after_generate": True}),
                "fp8_dit": ("BOOLEAN", {"default": True}),
                "fp8_attn": ("BOOLEAN", {"default": True}),
                "prompt_cache": ("BOOLEAN", {"default": True}),
                "executable": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "neg_prompt": ("STRING", {"default": "", "multiline": True}),
                "free_comfy_vram": ("BOOLEAN", {"default": True}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
                "uncond_skip_layers": ("STRING", {"default": "22", "multiline": False}),
                "slg_layers": ("STRING", {"default": "", "multiline": False}),
                "slg_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY_MOSS

    def generate(
        self,
        prompt,
        moss_dir,
        width,
        height,
        steps,
        cfg,
        seed,
        fp8_dit,
        fp8_attn,
        prompt_cache,
        executable,
        neg_prompt="",
        free_comfy_vram=True,
        batch_size=1,
        uncond_skip_layers="22",
        slg_layers="",
        slg_scale=0.0,
    ):
        if not str(prompt).strip():
            raise FastKreaError("prompt is empty")

        if free_comfy_vram:
            globals()["free_comfy_vram"]()

        # Resolve moss_dir against ComfyUI models/, plugin models/, or absolute path
        raw = str(moss_dir or "moss_image_sft").strip()
        mdir: Optional[Path] = None
        if os.path.isabs(raw) and Path(raw).is_dir():
            mdir = Path(raw).resolve()
        else:
            for base in (Path(default_model_dir()), plugin_model_dir()):
                cand = base / raw
                if cand.is_dir():
                    mdir = cand.resolve()
                    break
        if mdir is None:
            raise FastKreaError(
                f"moss_dir not found: '{raw}' "
                f"(checked {Path(default_model_dir()) / raw} and {plugin_model_dir() / raw})"
            )

        n_batch = max(1, min(16, int(batch_size)))
        out_dir = temp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = uuid.uuid4().hex[:12]

        images: List[Any] = []
        ui_images: List[Dict[str, str]] = []
        reply: Dict[str, Any] = {}
        set_item, on_progress = make_batch_progress_callback(n_batch, int(steps))
        t0 = time.time()
        for b in range(n_batch):
            set_item(b)
            filename = f"fast_moss_{run_tag}.png" if n_batch == 1 else f"fast_moss_{run_tag}_{b}.png"
            out_path = str(out_dir / filename)
            reply = ENGINE.generate_moss(
                prompt=str(prompt),
                neg_prompt=str(neg_prompt or ""),
                out_path=out_path,
                width=int(width),
                height=int(height),
                steps=int(steps),
                cfg=float(cfg),
                seed=int(seed) + b,
                moss_dir=str(mdir),
                fp8_dit=bool(fp8_dit),
                fp8_attn=bool(fp8_attn),
                prompt_cache=bool(prompt_cache),
                uncond_skip_layers=str(uncond_skip_layers),
                slg_layers=str(slg_layers),
                slg_scale=float(slg_scale),
                exe_hint=str(executable).strip(),
                on_progress=on_progress,
            )
            if not os.path.isfile(out_path):
                raise FastKreaError(f"MOSS-Image-SFT did not produce an image at {out_path}")
            images.append(load_image_tensor(out_path))
            ui_images.append({"filename": filename, "subfolder": "", "type": "temp"})

        elapsed = time.time() - t0
        tm = reply.get("timings_ms", {}) or {}
        fmt = "FP8 W8A8 TC" if fp8_dit else "BF16"
        fa = "+FP8-FA" if fp8_attn else ""
        free_g = reply.get("vram_free_gib", "")
        status_line = (
            f"MOSS-Image-SFT [{fmt}{fa}] {n_batch}x {width}x{height} ({steps} steps, CFG={cfg:.1f}) "
            f"in {elapsed:.2f}s (te={tm.get('te', 0):.0f}ms, dit={tm.get('dit', 0):.0f}ms, "
            f"vae={tm.get('vae', 0):.0f}ms, free={free_g} GiB)"
        )
        log(status_line)

        return {
            "ui": {
                "images": ui_images,
                "text": [status_line],
            },
            "result": (concat_image_tensors(images),),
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
    "FastMossSampler": FastMossSampler,
    "FastKreaUnload": FastKreaUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FastKreaModelLoader": "Fast Krea 2 Model Loader",
    "FastKreaLora": "Fast Common LoRA",
    "FastKreaLoraStack": "Fast Common LoRA Stack",
    "FastKreaSampler": "Fast Krea 2 Sampler",
    "FastQwen21Sampler": "Fast Qwen-Image 2.1 Turbo Sampler (T2I / I2I)",
    "FastMossSampler": "Fast MOSS-Image-SFT Sampler (T2I)",
    "FastKreaUnload": "Fast Common Unload / Free VRAM",
}
