"""Standalone smoke test for the ComfyUI nodes (no ComfyUI server required).

Usage (from the repo root):
    python tools/comfy_node_test.py
"""

import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFYUI = os.environ.get("COMFYUI_ROOT", r"D:\comfyui\runtime\ComfyUI\ComfyUI")

sys.path.insert(0, REPO)
if os.path.isdir(COMFYUI):
    sys.path.insert(0, COMFYUI)

# Load the plugin's nodes.py under a unique name: ComfyUI's own top-level `nodes`
# module would otherwise shadow it.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("fast_krea_plugin_nodes", os.path.join(REPO, "nodes.py"))
nodes = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(nodes)

print("nodes:", sorted(nodes.NODE_CLASS_MAPPINGS))
print("display:", nodes.NODE_DISPLAY_NAME_MAPPINGS)

loader = nodes.FastKreaModelLoader()
(engine,) = loader.load(
    model_dir=os.path.join(REPO, "models"),
    dit="auto",
    text_encoder="auto",
    tokenizer_dir="text_encoders/qwen3vl_tokenizer",
    vae="auto",
    residency="auto",
    max_resident_blocks=-1,
    executable="",
)
print("engine:", engine["launch"])

sampler = nodes.FastKreaSampler()
t0 = time.time()
out = sampler.generate(
    engine=engine,
    prompt="a red fox sitting in fresh snow, golden hour, photorealistic",
    width=512,
    height=512,
    steps=4,
    seed=7,
    cfg=0.0,
    mu=-1.0,
    fp4_mode="all",
    attention="fp8",
    cuda_graph=True,
    tiled_vae="auto",
)
image = out["result"][0]
print("ui:", out["ui"])
print("tensor:", tuple(image.shape), image.dtype, float(image.min()), float(image.max()))
print(f"first call (includes model load): {time.time() - t0:.2f}s")

t0 = time.time()
out2 = sampler.generate(
    engine=engine,
    prompt="a cat, crisp vibrant anime digital illustration",
    width=640,
    height=480,
    steps=4,
    seed=11,
    cfg=0.0,
    mu=-1.0,
    fp4_mode="all",
    attention="fp8",
    cuda_graph=True,
    tiled_vae="auto",
)
print("second call (resident):", tuple(out2["result"][0].shape), f"{time.time() - t0:.2f}s")
print("OK")
