"""Retro texture looks, applied to a finished texture atlas.

The atlas is shrunk to a coarse pixel grid (averaging only texels that the model actually uses,
so the empty space between UV islands does not bleed in as dark seams), the colours are reduced
to a small palette with the PlayStation's 4x4 ordered dither, and the result is blown back up
with nearest-neighbour so the pixels stay hard in any engine, even ones that only do bilinear
filtering (Roblox).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

PRESETS: dict[str, dict] = {
    # PS1: tiny textures, 15-bit colour, palettes, ordered dither, no normal maps, matte
    "psx": {"pixels": 128, "colors": 64, "dither": True, "bits": 5, "matte": True},
    # chunky pixel art: harder colours, no dither
    "pixel": {"pixels": 96, "colors": 16, "dither": False, "bits": 0, "matte": True},
    # only lower the resolution (keeps colours and relief)
    "lowres": {"pixels": 256, "colors": 0, "dither": False, "bits": 0, "matte": False},
}

# PS1 GPU dither matrix (added to 8-bit colour before dropping to 5 bits)
BAYER_PSX = np.array([[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]], np.float32)


def resolve(spec: dict) -> dict:
    """Preset defaults overridden by explicit values."""
    base = dict(PRESETS.get(spec.get("preset") or "psx", PRESETS["psx"]))
    for k in ("pixels", "colors", "dither", "bits", "matte"):
        if spec.get(k) is not None:
            base[k] = spec[k]
    base["pixels"] = int(min(1024, max(16, int(base["pixels"]))))
    base["colors"] = int(base["colors"] or 0)
    if base["colors"] and not 2 <= base["colors"] <= 256:
        base["colors"] = min(256, max(2, base["colors"]))
    base["preset"] = spec.get("preset") or "psx"
    return base


def uv_mask(size: tuple[int, int], tris_uv: list[np.ndarray]) -> np.ndarray:
    """Texels covered by the model's UV triangles (bool, H x W). `tris_uv`: (n, 3, 2) arrays in 0..1."""
    w, h = size
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for tri in tris_uv:
        px = tri * np.array([w, h])  # glTF UV origin is the top-left corner, like images
        for t in px:
            draw.polygon([tuple(p) for p in t], fill=255, outline=255)
    return np.asarray(img) > 0


def _resize_f(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize(size, Image.BOX), np.float32)


def stylize(img: Image.Image, mask: np.ndarray | None, cfg: dict, out_max: int = 1024) -> Image.Image:
    rgba = img.convert("RGBA")
    W, H = rgba.size
    a = np.asarray(rgba, np.float32)
    rgb, alpha = a[..., :3], a[..., 3]
    m = (mask if mask is not None else np.ones((H, W), bool)).astype(np.float32)

    gw = max(4, round(cfg["pixels"] * W / max(W, H)))
    gh = max(4, round(cfg["pixels"] * H / max(W, H)))
    cov = _resize_f(m, (gw, gh))
    col = np.stack([_resize_f(rgb[..., c] * m, (gw, gh)) for c in range(3)], -1)
    filled = cov > 0.02
    col[filled] /= cov[filled][:, None]
    # empty grid cells (between islands) take their neighbours' colour, so edges never pick up the background
    for _ in range(max(gw, gh)):
        if filled.all():
            break
        acc = np.zeros_like(col)
        n = np.zeros((gh, gw), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sf = np.roll(filled, (dy, dx), (0, 1))
            acc += np.roll(col, (dy, dx), (0, 1)) * sf[..., None]
            n += sf
        grow = ~filled & (n > 0)
        col[grow] = acc[grow] / n[grow][:, None]
        filled = filled | grow
    alpha_g = _resize_f(alpha, (gw, gh))

    if cfg.get("dither"):
        yy, xx = np.mgrid[0:gh, 0:gw]
        # the console's own strength: about +-4 of 255, enough to break up banding at palette edges
        col = col + BAYER_PSX[yy % 4, xx % 4][..., None] * float(cfg.get("dither_strength", 1.5))
    col = np.clip(col, 0, 255)
    bits = int(cfg.get("bits") or 0)
    if 0 < bits < 8:
        q = 2 ** (8 - bits)
        col = np.floor(col / q) * q * 255.0 / (255 - q + 1)  # 5-bit steps, still reaching white
    small = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB")
    if cfg["colors"]:
        small = small.quantize(cfg["colors"], method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGB")

    k = max(1, out_max // max(gw, gh))
    big = small.resize((gw * k, gh * k), Image.NEAREST)
    if alpha.min() < 250:  # keep cut-outs (leaves, fur cards) as hard-edged alpha
        am = Image.fromarray(((alpha_g > 127) * 255).astype(np.uint8), "L").resize(big.size, Image.NEAREST)
        big.putalpha(am)
    return big
