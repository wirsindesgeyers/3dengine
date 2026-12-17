"""MoGe-2 on the input image: depth, normals and camera intrinsics, used to rank shape candidates.

The model is loaded, run once and released before the shape model comes in (peak ~1.5 GB VRAM).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

WEIGHTS = "model.pt"


def estimate_geometry(image: Any, model_dir: str | Path, device: str = "cuda") -> dict[str, np.ndarray]:
    """image: PIL image (RGBA cut-out). Returns depth, normal, mask (H,W[,3]) and 3x3 intrinsics."""
    import torch
    from moge.model.v2 import MoGeModel

    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:] + (1.0 - rgba[..., 3:])  # the cut-out on white
    model = MoGeModel.from_pretrained(Path(model_dir) / WEIGHTS).to(device).eval()
    try:
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(device)
        out = model.infer(tensor)
        result = {k: out[k].float().cpu().numpy() for k in ("depth", "intrinsics", "normal") if k in out}
        result["mask"] = out["mask"].cpu().numpy().astype(bool)
        return result
    finally:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
