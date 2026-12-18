"""The agent's workbench camera: what a `view` request may ask for, checked before Blender is started.

A request is either a list of `views` (one camera each) or a `preset` that expands to one. The Blender side
(`workers/render_blender/view.py`) renders each view; `compose` lays the tiles out with a label on each.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SHADINGS = ("textured", "clay", "weights", "skeleton")
PRESETS = ("turntable", "turntable8", "clip", "weights", "front_back")
MAX_VIEWS = 16
MAX_TILE = 768


def _num(v: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} deve ser um número")
    if not lo <= float(v) <= hi:
        raise ValueError(f"{name} deve estar entre {lo} e {hi}")
    return float(v)


def clean_view(raw: Any, defaults: dict) -> dict:
    """One camera: yaw (0 front, 90 the model's right side, 180 back), elev, zoom, box, clip, frame, pose, shading, bone."""
    if not isinstance(raw, dict):
        raise ValueError("cada view deve ser um objeto")
    unknown = set(raw) - {"yaw", "elev", "zoom", "box", "clip", "frame", "pose", "shading", "bone", "label"}
    if unknown:
        raise ValueError(f"campos desconhecidos em view: {', '.join(sorted(unknown))}")
    v: dict[str, Any] = {**defaults, **raw}
    out: dict[str, Any] = {
        "yaw": _num(v.get("yaw", 0), "yaw", -360, 360),
        "elev": _num(v.get("elev", 8), "elev", -89, 89),
        "zoom": _num(v.get("zoom", 1), "zoom", 0.2, 8),
        "shading": v.get("shading") or "textured",
    }
    if out["shading"] not in SHADINGS:
        raise ValueError(f"shading deve ser um de {', '.join(SHADINGS)}")
    if v.get("box") is not None:
        b = v["box"]
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            raise ValueError("box deve ser [u0, v0, u1, v1] (0..1)")
        b = [_num(x, "box", 0, 1) for x in b]
        if b[2] - b[0] < 0.02 or b[3] - b[1] < 0.02:
            raise ValueError("box é pequena demais")
        out["box"] = b
    if v.get("clip"):
        out["clip"] = str(v["clip"])[:60]
        if v.get("frame") is not None:
            out["frame"] = int(_num(v["frame"], "frame", 0, 100000))
    if v.get("pose"):
        p = v["pose"]
        if not isinstance(p, dict) or len(p) > 40:
            raise ValueError("pose deve ser {osso: [rx, ry, rz]} em graus")
        out["pose"] = {}
        for name, deg in p.items():
            if not isinstance(deg, (list, tuple)) or len(deg) != 3:
                raise ValueError(f"pose[{name}] deve ser [rx, ry, rz] em graus")
            out["pose"][str(name)] = [_num(a, f"pose[{name}]", -360, 360) for a in deg]
    if out["shading"] == "weights":
        if not v.get("bone"):
            raise ValueError("shading=weights precisa de `bone` (nome do osso, veja a lista em `bones`)")
        out["bone"] = str(v["bone"])
    if v.get("label"):
        out["label"] = str(v["label"])[:60]
    return out


def normalize(body: dict, clip_ranges: dict[str, tuple[int, int]] | None = None) -> dict:
    """The spec for Blender. `clip_ranges` (name → first/last frame) lets a `clip` preset pick its frames."""
    if not isinstance(body, dict):
        raise ValueError("o pedido deve ser um objeto")
    tile = int(_num(body.get("size", 384), "size", 128, MAX_TILE))
    defaults = {k: body[k] for k in ("shading", "bone", "elev", "zoom", "box", "clip", "pose") if body.get(k) is not None}
    if body.get("views"):
        if not isinstance(body["views"], list) or len(body["views"]) > MAX_VIEWS:
            raise ValueError(f"views deve ser uma lista de até {MAX_VIEWS} câmeras")
        views = [clean_view(v, {k: d for k, d in defaults.items() if k in ("shading", "bone", "pose")}) for v in body["views"]]
    else:
        preset = body.get("preset") or "turntable"
        if preset not in PRESETS:
            raise ValueError(f"preset deve ser um de {', '.join(PRESETS)}")
        base = {k: v for k, v in defaults.items() if k != "clip"}
        if preset in ("turntable", "turntable8"):
            n = 8 if preset == "turntable8" else 4
            yaws = [round(360 * k / n) for k in range(n)]
            views = [clean_view({"yaw": y, "label": f"yaw {y}"}, base) for y in yaws]
        elif preset == "front_back":
            views = [clean_view({"yaw": y, "label": f"yaw {y}"}, base) for y in (0, 180)]
        elif preset == "weights":
            if not body.get("bone"):
                raise ValueError("preset weights precisa de `bone`")
            views = [clean_view({"yaw": y, "shading": "weights", "label": f"{body['bone']} yaw {y}"}, base) for y in (0, 90, 180)]
        else:  # clip: the same camera over the clip's frames
            clip = body.get("clip")
            if not clip:
                raise ValueError("preset clip precisa de `clip` (nome da animação)")
            first, last = 1, 60
            if clip_ranges:
                hit = clip_ranges.get(clip) or next((r for n, r in clip_ranges.items() if n.lower().startswith(str(clip).lower())), None)
                if hit is None:
                    raise ValueError(f"animação desconhecida {clip!r}; existem: {', '.join(sorted(clip_ranges))}")
                first, last = hit
            n = int(_num(body.get("frames", 6), "frames", 2, MAX_VIEWS))
            frames = [round(first + (last - first) * k / n) for k in range(n)]  # one cycle: the last frame repeats the first
            yaw = _num(body.get("yaw", 0), "yaw", -360, 360)
            views = [clean_view({"yaw": yaw, "clip": clip, "frame": f, "label": f"{clip}@{f}"}, {k: v for k, v in base.items() if k != "yaw"})
                     for f in frames]
    if not views:
        raise ValueError("nenhuma câmera pedida")
    return {"tile": tile, "views": views, "cols": int(_num(body.get("cols", min(len(views), 4)), "cols", 1, 8))}


def spec_key(model: Path, spec: dict, script: Path) -> str:
    """Same model file + same request + same script = same picture (cached on disk)."""
    st = model.stat()
    blob = json.dumps([spec, st.st_mtime_ns, st.st_size, script.stat().st_mtime_ns], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def view_label(v: dict) -> str:
    if v.get("label"):
        return v["label"]
    bits = [f"yaw {v['yaw']:g}", f"elev {v['elev']:g}"]
    if v.get("clip"):
        bits.append(f"{v['clip']}@{v.get('frame', 'start')}")
    if v.get("pose"):
        bits.append("pose: " + ", ".join(v["pose"]))
    if v["shading"] != "textured":
        bits.append(v["shading"] + (f" {v['bone']}" if v.get("bone") else ""))
    return " · ".join(bits)


def compose(tiles: list[Path], labels: list[str], cols: int, out: Path) -> None:
    """Tiles in a grid, each with its label in a strip on top."""
    from PIL import Image, ImageDraw

    ims = [Image.open(p).convert("RGB") for p in tiles]
    w, h = ims[0].size
    bar = 18
    cols = max(1, min(cols, len(ims)))
    rows = -(-len(ims) // cols)
    sheet = Image.new("RGB", (w * cols, (h + bar) * rows), (24, 24, 28))
    d = ImageDraw.Draw(sheet)
    for k, (im, lab) in enumerate(zip(ims, labels)):
        x, y = (k % cols) * w, (k // cols) * (h + bar)
        sheet.paste(im, (x, y + bar))
        d.text((x + 6, y + 3), lab, fill=(235, 235, 235))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "PNG")
