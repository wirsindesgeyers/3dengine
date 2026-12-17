"""Shared start of the Pixal3D workers: they run in Pixal3D's own venv, from its own folder
(PIXAL3D_HOME, set by backend/app/workers/registry.py). Call enter() before importing torch."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def enter() -> Path:
    """Point caches at the install, chdir into it and make its packages importable -> <home>/app."""
    app = Path(os.environ["PIXAL3D_HOME"]).resolve() / "app"
    os.environ.update({
        "HF_HOME": str(app / "models"),
        "TORCH_HOME": str(app / "models" / "torch"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OPENCV_IO_ENABLE_OPENEXR": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "ATTN_BACKEND": "flash_attn",
        "FLEX_GEMM_AUTOTUNE_CACHE_PATH": str(app / "autotune_cache.json"),
    })
    os.chdir(app)
    sys.path.insert(0, str(app))
    return app
