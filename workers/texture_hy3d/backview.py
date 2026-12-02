"""Back of the model from an image AI (optional; needs an image provider in Ajustes).

Hunyuan3D-Paint invents the back from the front picture alone. With an image generator
configured, `generate_back` asks it for the same subject seen from behind, cuts it out with
BiRefNet and frames it like the front; `main.apply_reference` then aligns it to the mesh's
back silhouette and projects it through the back camera (azim 180), under the front
projection (the uploaded picture always wins where both see the surface).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

BACK_PROMPT = (
    "Show this exact same character or object seen from directly behind (back view, turned 180 degrees). "
    "Same pose, same proportions, same art style, same colors and materials, whole subject visible, "
    "centered, same size in the frame, plain pure white background, even lighting, no text."
)


def generate_back(ctx, front_rgba):
    """-> framed RGBA back view (PIL) or None when no image provider is configured."""
    from PIL import Image

    from _sdk import ai

    cfg = ai.image_config(ai.load_settings())
    if not cfg:
        ctx.log("costas por IA: nenhum gerador de imagem configurado", "warning")
        return None
    src = front_rgba.convert("RGBA")
    flat = Image.new("RGB", src.size, (255, 255, 255))
    flat.paste(src, mask=src.getchannel("A"))
    flat.thumbnail((1024, 1024))
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    out = ai.edit_image(cfg, buf.getvalue(), BACK_PROMPT)
    if cfg.get("model_used"):
        ctx.log(f"costas por IA: o modelo '{cfg['model']}' não existe; usei {cfg['model_used']}", "warning")
    img = Image.open(io.BytesIO(out)).convert("RGB")
    img.save(ctx.out("back_ai.png"))
    framed = frame(matte(img), src.size[0])
    framed.save(ctx.out("back_rgba.png"))
    return framed


def matte(img):
    """BiRefNet cut-out (same model and settings as the bg_remove stage)."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageSegmentation

    model_dir = Path(os.environ["HARNESS_STORAGE"]) / "models" / "birefnet"
    model = AutoModelForImageSegmentation.from_pretrained(str(model_dir), trust_remote_code=True)
    model = model.to("cuda", dtype=torch.float16).eval()
    try:
        x = np.asarray(img.resize((1024, 1024), Image.BILINEAR), np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda", dtype=torch.float16)
        with torch.inference_mode():
            pred = model(x)[-1].sigmoid().float()[0, 0].cpu().numpy()
    finally:
        del model
        torch.cuda.empty_cache()
    alpha = Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    rgba = img.copy()
    rgba.putalpha(alpha)
    return rgba


def frame(rgba, size: int, fg_ratio: float = 0.85):
    """Crop to the alpha bbox and center it on a transparent square (like bg_remove)."""
    from PIL import Image

    bbox = rgba.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    w, h = rgba.size
    k = fg_ratio * size / max(w, h)
    rgba = rgba.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(rgba, ((size - rgba.size[0]) // 2, (size - rgba.size[1]) // 2))
    return out
