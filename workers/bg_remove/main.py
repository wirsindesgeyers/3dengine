"""Background removal + 3D-ready framing (BiRefNet).

params:
  input        path to an RGB/RGBA image
  model        folder name under storage/models (birefnet | birefnet_lite)   [birefnet]
  size         output square size in px                                       [1024]
  fg_ratio     fraction of the square occupied by the object's longest side  [0.85]
  fp16         run the network in fp16                                        [true]

Output: rgba.png — object centered on a transparent square with uniform padding,
the framing image->3D models expect.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024
NET_RES = 1024  # BiRefNet was trained at 1024x1024


def main(ctx: StageContext) -> dict:
    p = ctx.params
    model_dir = Path(os.environ["HARNESS_STORAGE"]) / "models" / p.get("model", "birefnet")
    size = int(p.get("size", 1024))
    fg_ratio = float(p.get("fg_ratio", 0.85))

    ctx.progress(5, label="Carregando BiRefNet", step=1, total=3)
    t = time.perf_counter()
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageSegmentation

    dtype = torch.float16 if p.get("fp16", True) else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(str(model_dir), trust_remote_code=True)
    model = model.to("cuda", dtype=dtype).eval()
    load_s = time.perf_counter() - t

    ctx.check_cancel()
    ctx.progress(40, label="Segmentando", step=2, total=3)
    img = Image.open(p["input"]).convert("RGB")
    t = time.perf_counter()
    x = np.asarray(img.resize((NET_RES, NET_RES), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda", dtype=dtype)
    with torch.inference_mode():
        pred = model(x)[-1].sigmoid().float()[0, 0].cpu().numpy()
    torch.cuda.synchronize()
    infer_s = time.perf_counter() - t

    ctx.progress(80, label="Recorte e padding", step=3, total=3)
    alpha = Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    rgba = img.copy()
    rgba.putalpha(alpha)
    framed, bbox = frame_object(rgba, size, fg_ratio)
    out = ctx.out("rgba.png")
    framed.save(out)
    ctx.artifact(out, "image/rgba", width=size, height=size)

    return {
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 3),
        "bbox": bbox,
        "source_size": list(img.size),
        "size": size,
        "fg_ratio": fg_ratio,
        "fg_coverage": round(float((np.asarray(alpha) > 127).mean()), 4),
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / MB),
    }


def frame_object(rgba, size: int, fg_ratio: float):
    """Crop to the alpha bbox, center on a transparent square, scale longest side to fg_ratio."""
    from PIL import Image

    bbox = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    if bbox is None:
        raise RuntimeError("no foreground detected")
    obj = rgba.crop(bbox)
    scale = fg_ratio * size / max(obj.size)
    obj = obj.resize((max(1, round(obj.width * scale)), max(1, round(obj.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(obj, ((size - obj.width) // 2, (size - obj.height) // 2), obj)
    return canvas, list(bbox)


run_stage(main)
