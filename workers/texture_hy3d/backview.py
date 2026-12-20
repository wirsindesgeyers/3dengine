"""Side and back views of the model from an image AI (optional; needs an image provider in Ajustes).

Hunyuan3D-Paint v2.0 turbo invents the unseen sides from the front picture alone and tends to
flatten detailed materials (rust, labels, patterns, hair, clothing) into dull solid colors.
With an image generator configured, `generate_turnaround` asks for ONE 4-view orthographic
turnaround sheet (front, right, back, left) in a single API call—same cost as requesting only
the back—cuts out right/back/left with a single BiRefNet pass and frames them like the front.
`main.apply_reference` then checks right/left orientation against the mesh silhouettes, aligns
each view with optical flow, blends them seamlessly around 360 degrees with cosine-squared
weights, and lays the original front photo on top so the uploaded picture always wins.

If the generated sheet cannot be split into 4 clean panels (or the provider rejects the wide
aspect ratio), `generate_turnaround` falls back automatically to `generate_back` (single back).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

BACK_PROMPT = (
    "Show this exact same character or object seen from directly behind (back view, turned 180 degrees). "
    "Same pose, same proportions, same art style, same colors, surface wear, textures and materials, "
    "whole subject visible, centered, same size in the frame, plain pure white background, even lighting, no text."
)

TURNAROUND_EXTRA = (
    " Carry the exact same level of surface detail, texture richness, wear, rust, scuffs, patterns, "
    "material finish and color palette all the way around the right, back and left sides so no side looks blank or flat."
)


def _flatten_rgba(front_rgba):
    from PIL import Image

    src = front_rgba.convert("RGBA")
    flat = Image.new("RGB", src.size, (255, 255, 255))
    flat.paste(src, mask=src.getchannel("A"))
    flat.thumbnail((1024, 1024))
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    return buf.getvalue(), src.size[0]


def generate_turnaround(ctx, front_rgba, description: str = "") -> dict:
    """-> {"right": RGBA, "back": RGBA, "left": RGBA} (or {"back": RGBA} fallback, or {})."""
    import numpy as np
    from PIL import Image

    from _sdk import ai
    from texture_faces.turnaround import ORDER, PROMPT, split_sheet

    cfg = ai.image_config(ai.load_settings())
    if not cfg:
        ctx.log("vistas por IA: nenhum gerador de imagem configurado", "warning")
        return {}
    raw_in, size = _flatten_rgba(front_rgba)
    desc = str(description or "").strip()[:400]
    prompt = PROMPT + TURNAROUND_EXTRA + (f" The subject: {desc}" if desc else "")
    panels = None
    try:
        out = ai.edit_image(cfg, raw_in, prompt, size="1536x1024")
        if cfg.get("model_used"):
            ctx.log(f"vistas por IA: o modelo '{cfg['model']}' não existe; usei {cfg['model_used']}", "warning")
        sheet = Image.open(io.BytesIO(out)).convert("RGB")
        sheet.save(ctx.out("turnaround_ai.png"))
        got = split_sheet(np.asarray(sheet))
        if got:
            panels = {name: Image.fromarray(arr) for name, arr in zip(ORDER, got) if name != "front"}
            ctx.log("vistas por IA: folha com 4 lados gerada (1 chamada)")
        else:
            ctx.log("vistas por IA: folha não veio com 4 vistas separadas; tentando só as costas", "warning")
    except Exception as e:  # noqa: BLE001 — fall back to single back view
        ctx.log(f"vistas por IA: folha falhou ({str(e)[:160]}); tentando só as costas", "warning")

    if panels:
        names = list(panels)
        matted = matte_many([panels[k] for k in names])
        framed = {}
        for name, rgba in zip(names, matted):
            f = frame(rgba, size)
            fname = "back_rgba.png" if name == "back" else f"side_{name}_rgba.png"
            f.save(ctx.out(fname))
            framed[name] = f
        return framed

    back = generate_back(ctx, front_rgba)
    return {"back": back} if back is not None else {}


def generate_back(ctx, front_rgba):
    """-> framed RGBA back view (PIL) or None when no image provider is configured."""
    from PIL import Image

    from _sdk import ai

    cfg = ai.image_config(ai.load_settings())
    if not cfg:
        ctx.log("costas por IA: nenhum gerador de imagem configurado", "warning")
        return None
    raw_in, size = _flatten_rgba(front_rgba)
    out = ai.edit_image(cfg, raw_in, BACK_PROMPT)
    if cfg.get("model_used"):
        ctx.log(f"costas por IA: o modelo '{cfg['model']}' não existe; usei {cfg['model_used']}", "warning")
    img = Image.open(io.BytesIO(out)).convert("RGB")
    img.save(ctx.out("back_ai.png"))
    framed = frame(matte(img), size)
    framed.save(ctx.out("back_rgba.png"))
    return framed


def matte_many(imgs: list) -> list:
    """BiRefNet cut-out for multiple PIL images in one GPU model load."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageSegmentation

    if not imgs:
        return []
    model_dir = Path(os.environ["HARNESS_STORAGE"]) / "models" / "birefnet"
    model = AutoModelForImageSegmentation.from_pretrained(str(model_dir), trust_remote_code=True)
    model = model.to("cuda", dtype=torch.float16).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    try:
        for img in imgs:
            x = np.asarray(img.resize((1024, 1024), Image.BILINEAR), np.float32) / 255.0
            x = (x - mean) / std
            x = torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda", dtype=torch.float16)
            with torch.inference_mode():
                pred = model(x)[-1].sigmoid().float()[0, 0].cpu().numpy()
            alpha = Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
            rgba = img.copy()
            rgba.putalpha(alpha)
            out.append(rgba)
    finally:
        del model
        torch.cuda.empty_cache()
    return out


def matte(img):
    """BiRefNet cut-out (same model and settings as the bg_remove stage)."""
    return matte_many([img])[0]


def pick_side_order(align_fn, front_mask_fn, render, refs: dict, base_azim: float, bias: float = 0.03):
    """Verify right/left assignment and horizontal mirroring against mesh silhouettes.

    Returns (aligned_dict, notes) where aligned_dict maps side -> (ref_np, theta, stats).
    """
    import numpy as np

    if "right" in refs and "left" in refs:
        m_right = front_mask_fn(render, 1024, base_azim + 90, 0)
        m_left = front_mask_fn(render, 1024, base_azim + 270, 0)
        cands = {}
        for src in ("right", "left"):
            for flip_x in (False, True):
                arr = np.ascontiguousarray(refs[src][:, ::-1]) if flip_x else refs[src]
                for target, m in (("right", m_right), ("left", m_left)):
                    th, st = align_fn(arr, m)
                    cands[(src, flip_x, target)] = (arr, th, st)
        best_key, best_score = (("right", False), ("left", False)), -1.0
        for swap in (False, True):
            src_r, src_l = ("left", "right") if swap else ("right", "left")
            for f_r in (False, True):
                for f_l in (False, True):
                    pen = (bias if swap else 0.0) + (bias if f_r else 0.0) + (bias if f_l else 0.0)
                    sc = cands[(src_r, f_r, "right")][2]["iou"] + cands[(src_l, f_l, "left")][2]["iou"] - pen
                    if sc > best_score:
                        best_score = sc
                        best_key = ((src_r, f_r), (src_l, f_l))
        (src_r, f_r), (src_l, f_l) = best_key
        notes = []
        if src_r != "right":
            notes.append("painéis right/left trocados na folha: corrigido")
        if f_r:
            notes.append("painel right espelhado na folha: corrigido")
        if f_l:
            notes.append("painel left espelhado na folha: corrigido")
        return {"right": cands[(src_r, f_r, "right")], "left": cands[(src_l, f_l, "left")]}, notes

    out, notes = {}, []
    for side, offset in (("right", 90), ("left", 270)):
        if side in refs:
            m = front_mask_fn(render, 1024, base_azim + offset, 0)
            th_0, st_0 = align_fn(refs[side], m)
            flipped = np.ascontiguousarray(refs[side][:, ::-1])
            th_1, st_1 = align_fn(flipped, m)
            if st_1["iou"] - st_0["iou"] > bias:
                out[side] = (flipped, th_1, st_1)
                notes.append(f"painel {side} espelhado na folha: corrigido")
            else:
                out[side] = (refs[side], th_0, st_0)
    return out, notes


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
