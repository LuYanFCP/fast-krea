"""ComfyUI custom node package for fast-krea (native C++20/CUDA Krea-2 engine).

Install by cloning this repository into ``ComfyUI/custom_nodes/fast-krea`` and
building the engine (``cmake -B build -G Ninja && cmake --build build``).
"""

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError:  # pragma: no cover - ComfyUI loads the folder as a top-level module
    import importlib.util
    import os
    import sys

    _dir = os.path.dirname(os.path.abspath(__file__))
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    _spec = importlib.util.spec_from_file_location("fast_krea_nodes", os.path.join(_dir, "nodes.py"))
    _module = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_module)
    NODE_CLASS_MAPPINGS = _module.NODE_CLASS_MAPPINGS
    NODE_DISPLAY_NAME_MAPPINGS = _module.NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
