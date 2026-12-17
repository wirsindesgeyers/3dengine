"""Classify arbitrary uploaded view images into canonical views (front, right, back, left, top, threequarter).

Priority:
1. Explicit caller labels (`view_labels` / per-item `label`), normalized across EN/PT aliases.
2. Unambiguous filename tokens (e.g. `galinha_frente.png`, `side_right.png`, `costas.png`, `3_4.png`).
3. Optional Vision LLM contact-sheet classification (`_sdk.ai.vision_config`) when slots remain.
4. Deterministic geometric silhouette fallback (symmetry, left-right mirror pairs, aspect ratio).
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

CANONICAL_VIEWS = ("front", "right", "back", "left", "top", "bottom", "threequarter")
CARDINAL_VIEWS = ("front", "right", "back", "left")

_ALIASES: dict[str, tuple[str, ...]] = {
    "front": ("front", "frente", "frontal", "fwd", "forward", "face", "rosto"),
    "back": ("back", "costas", "tras", "traseira", "traseiro", "rear", "behind", "verso"),
    "right": ("right", "direita", "direito", "ladodireito", "rightside"),
    "left": ("left", "esquerda", "esquerdo", "ladoesquerdo", "leftside"),
    "top": ("top", "topo", "cima", "overhead", "above", "planta"),
    "bottom": ("bottom", "baixo", "base", "underside", "underneath", "sola"),
    "threequarter": ("threequarter", "threequarters", "34", "3quarter", "iso", "isometric", "isometrica", "persp", "perspective", "3d"),
}

_TOKEN_TO_VIEW = {alias: canon for canon, aliases in _ALIASES.items() for alias in aliases}


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def normalize_view_label(label: str | None) -> str | None:
    if not label:
        return None
    clean = re.sub(r"[^a-z0-9]+", "", _norm(str(label)))
    if clean in _TOKEN_TO_VIEW:
        return _TOKEN_TO_VIEW[clean]
    if clean in CANONICAL_VIEWS:
        return clean
    return None


def infer_label_from_filename(name: str) -> str | None:
    """Return canonical view name if the filename stem unambiguously names one."""
    stem = _norm(name.rsplit(".", 1)[0])
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    if not tokens:
        return None
    hits: set[str] = set()
    for i, tok in enumerate(tokens):
        if tok in _TOKEN_TO_VIEW:
            hits.add(_TOKEN_TO_VIEW[tok])
        if i + 1 < len(tokens):
            pair = tok + tokens[i + 1]
            if pair in _TOKEN_TO_VIEW:
                hits.add(_TOKEN_TO_VIEW[pair])
    return next(iter(hits)) if len(hits) == 1 else None


def _mask_from_rgba(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGBA"))
    a = arr[..., 3] > 127
    if 0 < int(a.sum()) < int(a.size * 0.98):
        return a
    rgb = arr[..., :3]
    return rgb.min(axis=-1) < 245


def _tight_crop_mask(mask: np.ndarray, size: int = 64) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return np.zeros((size, size), dtype=bool)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    im = Image.fromarray((crop.astype(np.uint8) * 255)).resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(im) > 127


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def _silhouette_features(img: Image.Image) -> dict[str, Any]:
    mask = _mask_from_rgba(img)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return {
            "mask64": np.zeros((64, 64), bool),
            "aspect": 1.0,
            "sym": 0.0,
            "head_x": 0.5,
            "upper_detail": 0.0,
            "fill": 0.0,
        }
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    h, w = max(1, y1 - y0), max(1, x1 - x0)
    aspect = float(w / h)
    m64 = _tight_crop_mask(mask, 64)
    sym = _iou(m64, m64[:, ::-1])

    # Where upper third sits relative to lower body center (proxy for head/beak facing left vs right)
    crop_m = mask[y0:y1, x0:x1]
    top_band = crop_m[: max(1, h // 3), :]
    _, txs = np.nonzero(top_band)
    head_x = float(txs.mean() / w) if len(txs) else 0.5

    # Upper visual detail density (faces/eyes/beaks have higher local gradient variance than flat backs)
    rgb = np.asarray(img.convert("RGB"))[y0:y1, x0:x1].astype(np.float32)
    top_rgb = rgb[: max(2, h // 2), :, :]
    top_m = crop_m[: max(2, h // 2), :]
    if top_rgb.shape[0] > 2 and top_rgb.shape[1] > 2 and top_m[1:, 1:].any():
        gx = np.abs(np.diff(top_rgb, axis=1))[:-1, :, :].mean(axis=-1)
        gy = np.abs(np.diff(top_rgb, axis=0))[:, :-1, :].mean(axis=-1)
        detail = float((gx + gy)[top_m[:-1, :-1]].mean())
    else:
        detail = 0.0

    return {
        "mask64": m64,
        "aspect": aspect,
        "sym": sym,
        "head_x": head_x,
        "upper_detail": detail,
        "fill": float(mask[y0:y1, x0:x1].mean()),
    }


def _contact_sheet(images: list[Image.Image], indices: list[int], tile: int = 256) -> bytes:
    cols = min(4, max(1, math.ceil(math.sqrt(len(indices)))))
    rows = math.ceil(len(indices) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), (235, 235, 238))
    draw = ImageDraw.Draw(sheet)
    for slot, idx in enumerate(indices):
        r, c = divmod(slot, cols)
        x0, y0 = c * tile, r * tile
        im = images[idx].convert("RGBA")
        im.thumbnail((tile - 16, tile - 28), Image.Resampling.LANCZOS)
        px = x0 + (tile - im.width) // 2
        py = y0 + 22 + (tile - 24 - im.height) // 2
        sheet.paste(im, (px, py), im)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 42, y0 + 22], fill=(24, 24, 30))
        draw.text((x0 + 10, y0 + 7), f"#{idx + 1}", fill=(255, 255, 255))
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


_VISION_PROMPT = """You are classifying multiple 2D images/angles of ONE 3D object into canonical orthographic view slots.
Each tile in the grid has a 1-based number `#1`, `#2`, ... at the top-left corner.

Canonical view definitions (MUST follow viewer coordinates):
- "front": straight-on front view of the subject's face / front.
- "back": straight-on rear view from behind.
- "right": viewer's RIGHT side when facing the front (the subject's nose/front points toward the LEFT edge of this image).
- "left": viewer's LEFT side when facing the front (the subject's nose/front points toward the RIGHT edge of this image).
- "top": looking straight down from directly above.
- "threequarter": angled 3/4 view showing front + one side/top (best single-view image for 3D reconstruction).

Return STRICT JSON mapping ONLY clearly identifiable views to their 1-based `#N` integer (or `null` if not present). Never assign the same image number to two different cardinal views (`front`, `right`, `back`, `left`, `top`).
Example:
{"front": 2, "right": 5, "back": 8, "left": 3, "top": 1, "threequarter": 4}"""


def _vision_classify(
    images: list[Image.Image],
    candidate_indices: list[int],
    missing_slots: list[str],
    settings: dict,
    log_fn=None,
) -> dict[str, int]:
    from _sdk import ai

    cfg = ai.vision_config(settings)
    if not cfg or not candidate_indices or not missing_slots:
        return {}
    try:
        sheet = _contact_sheet(images, candidate_indices)
        user = (
            f"Identify which `#N` image fits these missing slots: {', '.join(missing_slots)}. "
            f"Ignore duplicates or irrelevant angles. Return JSON."
        )
        res = ai.llm_json(cfg, _VISION_PROMPT, user, images=[sheet], timeout=90)
        allowed = set(candidate_indices)
        used: set[int] = set()
        picked: dict[str, int] = {}
        for slot in CANONICAL_VIEWS:
            if slot not in missing_slots:
                continue
            raw_v = res.get(slot)
            if isinstance(raw_v, str) and raw_v.lstrip("#").isdigit():
                raw_v = int(raw_v.lstrip("#"))
            if isinstance(raw_v, int) and not isinstance(raw_v, bool):
                idx = raw_v - 1
                if idx in allowed and idx not in used:
                    picked[slot] = idx
                    used.add(idx)
        if log_fn and picked:
            log_fn("visão classificou vistas: " + ", ".join(f"{k}=#{v + 1}" for k, v in picked.items()))
        return picked
    except Exception as e:
        if log_fn:
            log_fn(f"classificação por visão ignorada ({e})")
        return {}


def classify_views(
    items: list[dict[str, Any]],
    *,
    settings: dict | None = None,
    use_vision: bool = True,
    log_fn=None,
) -> dict[str, int]:
    """Map view names (`front`, `right`, `back`, `left`, `top`, `bottom`, `threequarter`) -> item index.

    Each item is a dict with keys: `image` (PIL Image RGBA), `name` (original filename), optional `label`.
    """
    assigned: dict[str, int] = {}
    used: set[int] = set()

    # 1. Explicit labels
    for i, it in enumerate(items):
        lbl = normalize_view_label(it.get("label"))
        if lbl and lbl not in assigned and i not in used:
            assigned[lbl] = i
            used.add(i)

    # 2. Filename heuristics
    for i, it in enumerate(items):
        if i in used:
            continue
        lbl = infer_label_from_filename(str(it.get("name") or ""))
        if lbl and lbl not in assigned:
            assigned[lbl] = i
            used.add(i)

    # 3. Vision AI when slots remain unassigned
    imgs = [it["image"] for it in items]
    remaining = [i for i in range(len(items)) if i not in used]
    important = [v for v in ("front", "right", "back", "left", "top", "threequarter") if v not in assigned]
    if use_vision and settings and remaining and important:
        vis = _vision_classify(imgs, remaining, important, settings, log_fn=log_fn)
        for slot, idx in vis.items():
            if slot not in assigned and idx not in used:
                assigned[slot] = idx
                used.add(idx)

    # 4. Geometric silhouette fallback for any still-missing slots
    remaining = [i for i in range(len(items)) if i not in used]
    if remaining and len(assigned) < len(items):
        feats = {i: _silhouette_features(imgs[i]) for i in remaining}

        # Pick strongest mirrored pair as left/right side profiles when both sides are still missing
        if "right" not in assigned and "left" not in assigned and len(remaining) >= 2:
            best_pair = None
            best_score = -1.0
            for a_pos, i in enumerate(remaining):
                for j in remaining[a_pos + 1 :]:
                    mirror_iou = _iou(feats[i]["mask64"], feats[j]["mask64"][:, ::-1])
                    # Prefer less horizontally self-symmetric silhouettes (true profiles) whose mirror agrees strongly
                    asym_bonus = 0.25 * (1.0 - 0.5 * (feats[i]["sym"] + feats[j]["sym"]))
                    score = mirror_iou + asym_bonus
                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)
            if best_pair is not None:
                i, j = best_pair
                # If neither is overwhelmingly symmetric (front/back twin silhouettes also mirror nicely):
                # check if there are 2 MORE remaining symmetric candidates; if so, check aspect/symmetry cleanly.
                others = [k for k in remaining if k not in best_pair]
                is_profile_pair = (feats[i]["sym"] + feats[j]["sym"]) * 0.5 < 0.88 or len(others) < 2
                if not is_profile_pair and len(others) >= 2:
                    # Pick the less-symmetric pair between best_pair and best other pair
                    other_avg_sym = sum(feats[k]["sym"] for k in sorted(others, key=lambda k: feats[k]["sym"])[:2]) * 0.5
                    if other_avg_sym + 0.05 < (feats[i]["sym"] + feats[j]["sym"]) * 0.5:
                        cands = sorted(others, key=lambda k: feats[k]["sym"])[:2]
                        best_pair = (cands[0], cands[1])
                        i, j = best_pair
                # Viewer's right (+X): head/beak faces LEFT edge (smaller head_x)
                if feats[i]["head_x"] <= feats[j]["head_x"]:
                    assigned["right"], assigned["left"] = i, j
                else:
                    assigned["right"], assigned["left"] = j, i
                used.update((i, j))

        rem_fb = [i for i in range(len(items)) if i not in used]
        if rem_fb and ("front" not in assigned or "back" not in assigned):
            # Upright & symmetric views ordered by symmetry + upper visual detail
            ranked = sorted(rem_fb, key=lambda i: (feats[i]["sym"], feats[i]["upper_detail"]), reverse=True)
            if "front" not in assigned and ranked:
                f_idx = max(ranked[:2], key=lambda i: feats[i]["upper_detail"])
                assigned["front"] = f_idx
                used.add(f_idx)
                ranked = [i for i in ranked if i != f_idx]
            if "back" not in assigned and ranked:
                # Pick view most symmetric / closest in aspect to front
                front_asp = feats[assigned["front"]]["aspect"] if "front" in assigned and assigned["front"] in feats else None
                b_idx = min(
                    ranked,
                    key=lambda i: (-feats[i]["sym"], abs(feats[i]["aspect"] - front_asp) if front_asp else 0.0),
                )
                assigned["back"] = b_idx
                used.add(b_idx)

        rem_rest = [i for i in range(len(items)) if i not in used]
        if rem_rest and "threequarter" not in assigned:
            # Prefer intermediate aspect / moderate symmetry between front and side
            tq = rem_rest[0]
            assigned["threequarter"] = tq
            used.add(tq)
            rem_rest = rem_rest[1:]
        if rem_rest and "top" not in assigned:
            assigned["top"] = rem_rest[0]
            used.add(rem_rest[0])

    return assigned
