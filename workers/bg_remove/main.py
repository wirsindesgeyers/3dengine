"""Background removal + 3D-ready framing (BiRefNet), single or multi-view.

params:
  input        path to an RGB/RGBA image (single-view mode)
  views        list of paths or {"path", "name", "label"} dicts (multi-view mode)
  remove_bg    "auto" | "always" | "never" (used for multi-view)               ["auto"]
  model        folder name under storage/models (birefnet | birefnet_lite)   ["birefnet"]
  size         output square size in px                                       [1024]
  fg_ratio     fraction of the square occupied by the object's longest side  [0.85]
  fp16         run the network in fp16                                        [true]
  use_vision   allow Vision LLM contact-sheet classification on unlabelled views [true]

Output: rgba.png (+ per-view view_<name>.png and `views` mapping in multi-view mode).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024
NET_RES = 1024  # BiRefNet was trained at 1024x1024


def _has_real_alpha(rgba) -> bool:
    if rgba.mode not in ("RGBA", "LA", "PA") and not (rgba.mode == "P" and "transparency" in rgba.info):
        return False
    alpha = rgba.convert("RGBA").getchannel("A")
    lo, _ = alpha.getextrema()
    if lo == 255:
        return False
    hist = alpha.histogram()
    transparent = sum(hist[:16]) / max(1, alpha.width * alpha.height)
    return transparent > 0.05


def _load_birefnet(model_dir: Path, fp16: bool):
    import torch
    from transformers import AutoModelForImageSegmentation

    dtype = torch.float16 if fp16 else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(str(model_dir), trust_remote_code=True)
    model = model.to("cuda", dtype=dtype).eval()
    return model, dtype


def _segment_image(model, dtype, img):
    import numpy as np
    import torch
    from PIL import Image

    rgb = img.convert("RGB")
    x = np.asarray(rgb.resize((NET_RES, NET_RES), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda", dtype=dtype)
    with torch.inference_mode():
        pred = model(x)[-1].sigmoid().float()[0, 0].cpu().numpy()
    torch.cuda.synchronize()
    alpha = Image.fromarray((pred * 255).astype(np.uint8)).resize(rgb.size, Image.BILINEAR)
    rgba = rgb.copy()
    rgba.putalpha(alpha)
    return rgba, float((np.asarray(alpha) > 127).mean())


def frame_object(rgba, size: int, fg_ratio: float):
    """Crop to the alpha bbox, center on a transparent square, scale longest side to fg_ratio."""
    from PIL import Image

    rgba = rgba.convert("RGBA")
    bbox = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    if bbox is None:
        raise RuntimeError("no foreground detected")
    obj = rgba.crop(bbox)
    scale = fg_ratio * size / max(obj.size)
    obj = obj.resize((max(1, round(obj.width * scale)), max(1, round(obj.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(obj, ((size - obj.width) // 2, (size - obj.height) // 2), obj)
    return canvas, list(bbox)


def _white_bg_cutout(img, size: int, fg_ratio: float):
    """Fallback when remove_bg='never' on an opaque image: white border flood-fill -> RGBA."""
    import numpy as np
    from PIL import Image

    rgba = img.convert("RGBA")
    arr = np.asarray(rgba).copy()
    if not _has_real_alpha(img):
        bg = arr[..., :3].min(axis=-1) >= 246
        arr[..., 3] = np.where(bg, 0, 255).astype(np.uint8)
        rgba = Image.fromarray(arr, "RGBA")
    return frame_object(rgba, size, fg_ratio)


def _run_multiview(ctx: StageContext, view_entries: list, size: int, fg_ratio: float) -> dict:
    from _sdk import ai
    from classify_views import classify_views
    from PIL import Image

    remove_bg = str(ctx.params.get("remove_bg") or "auto").lower()
    model_dir = Path(os.environ["HARNESS_STORAGE"]) / "models" / ctx.params.get("model", "birefnet")
    fp16 = bool(ctx.params.get("fp16", True))

    parsed = []
    for raw in view_entries:
        if isinstance(raw, dict):
            path = str(raw["path"])
            name = str(raw.get("name") or Path(path).name)
            label = raw.get("label")
        else:
            path = str(raw)
            name = Path(path).name
            label = None
        if os.path.exists(path):
            parsed.append({"path": path, "name": name, "label": label})
    if not parsed:
        raise RuntimeError("nenhuma imagem de vista válida encontrada")

    needs_cut = []
    loaded = []
    for item in parsed:
        im = Image.open(item["path"])
        cut = remove_bg == "always" or (remove_bg != "never" and not _has_real_alpha(im))
        needs_cut.append(cut)
        loaded.append(im)

    model = dtype = None
    load_s = infer_s = 0.0
    if any(needs_cut):
        ctx.progress(5, label="Carregando BiRefNet", step=1, total=3)
        t = time.perf_counter()
        model, dtype = _load_birefnet(model_dir, fp16)
        load_s = time.perf_counter() - t

    items = []
    t_inf0 = time.perf_counter()
    for i, (meta, im, cut) in enumerate(zip(parsed, loaded, needs_cut)):
        ctx.check_cancel()
        if cut:
            ctx.progress(15 + 55 * i / max(1, len(parsed)), label="Recortando vistas", step=2, total=3,
                         msg=f"{i + 1}/{len(parsed)}")
            rgba, _ = _segment_image(model, dtype, im)
            framed, _ = frame_object(rgba, size, fg_ratio)
        else:
            framed, _ = _white_bg_cutout(im, size, fg_ratio) if not _has_real_alpha(im) else frame_object(im, size, fg_ratio)
        items.append({"image": framed, "name": meta["name"], "label": meta["label"]})
    infer_s = time.perf_counter() - t_inf0 if any(needs_cut) else 0.0

    ctx.progress(78, label="Classificando ângulos", step=3, total=3)
    settings = ai.load_settings()
    assigned = classify_views(
        items,
        settings=settings,
        use_vision=bool(ctx.params.get("use_vision", True)),
        log_fn=ctx.log,
    )
    if not assigned:
        assigned = {"front": 0}

    views_map: dict[str, str] = {}
    for view_name, idx in assigned.items():
        p_out = ctx.out(f"view_{view_name}.png")
        items[idx]["image"].save(p_out)
        views_map[view_name] = str(p_out)
        ctx.artifact(p_out, "image/rgba", width=size, height=size, preview=True, role=f"view_{view_name}")

    primary_key = "front" if "front" in views_map else ("threequarter" if "threequarter" in views_map else next(iter(views_map)))
    out = ctx.out("rgba.png")
    items[assigned[primary_key]]["image"].save(out)
    ctx.artifact(out, "image/rgba", width=size, height=size)

    best_single = views_map.get("threequarter") or views_map.get("front") or str(out)
    peak_mb = 0
    if any(needs_cut):
        import torch

        peak_mb = round(torch.cuda.max_memory_reserved() / MB)

    ctx.log("vistas classificadas: " + ", ".join(f"{k} <- {parsed[i]['name']}" for k, i in assigned.items()))
    return {
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 3),
        "views": views_map,
        "view_names": list(views_map),
        "best_single": best_single,
        "total_views": len(items),
        "cutouts": sum(1 for c in needs_cut if c),
        "size": size,
        "fg_ratio": fg_ratio,
        "torch_peak_reserved_mb": peak_mb,
    }


def main(ctx: StageContext) -> dict:
    p = ctx.params
    model_dir = Path(os.environ["HARNESS_STORAGE"]) / "models" / p.get("model", "birefnet")
    size = int(p.get("size", 1024))
    fg_ratio = float(p.get("fg_ratio", 0.85))

    if p.get("views"):
        return _run_multiview(ctx, list(p["views"]), size, fg_ratio)

    ctx.progress(5, label="Carregando BiRefNet", step=1, total=3)
    t = time.perf_counter()
    import numpy as np
    import torch
    from PIL import Image

    model, dtype = _load_birefnet(model_dir, bool(p.get("fp16", True)))
    load_s = time.perf_counter() - t

    ctx.check_cancel()
    ctx.progress(40, label="Segmentando", step=2, total=3)
    img = Image.open(p["input"]).convert("RGB")
    t = time.perf_counter()
    rgba, fg_cov = _segment_image(model, dtype, img)
    infer_s = time.perf_counter() - t

    ctx.progress(80, label="Recorte e padding", step=3, total=3)
    bbox = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    if bbox is None:
        raise RuntimeError("no foreground detected")
    framed, _ = frame_object(rgba, size, fg_ratio)
    out = ctx.out("rgba.png")
    framed.save(out)
    ctx.artifact(out, "image/rgba", width=size, height=size)

    return {
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 3),
        "bbox": list(bbox),
        "source_size": list(img.size),
        "size": size,
        "fg_ratio": fg_ratio,
        "fg_coverage": round(fg_cov, 4),
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / MB),
    }


if __name__ == "__main__":
    run_stage(main)
