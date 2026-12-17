"""Turnaround sheet support for face-painted (geometric) models.

One image-AI call draws all straight orthographic views (front, right, back, left in one row)
or two high-resolution pairs (`front + back`, then `right + left`). Because all sides come from
the same pass, their palette, proportions, and edge trim agree cleanly.

`split_sheet` cuts the sheet along white gaps and returns `None` unless the expected panel
count is found. `match_panels` checks whether the AI swapped `left`/`right` or mirrored a side
view compared to the mesh silhouettes, and corrects it automatically before non-rigid fitting.
"""

from __future__ import annotations

import numpy as np

ORDER = ("front", "right", "back", "left")
PAIR_ORDERS = (("front", "back"), ("right", "left"))

PROMPT = (
    "Draw a turnaround reference sheet of the object shown in the pictures: four separate orthographic views of the "
    "same object in one row, left to right: FRONT view, RIGHT side view (the side on your right when you face its "
    "front), BACK view, LEFT side view. Same scale and same height in all four, each view standing on the same "
    "baseline, with a wide plain white gap between them and a plain white background. No perspective, no labels, "
    "no text outside the object, no arrows, no shadows, no reflections. Flat, evenly lit colors showing the real "
    "materials, printed details, labels, buttons and panel lines of each side. Keep every view consistent with the "
    "others and with the pictures."
)


def pair_prompt(sides: tuple[str, str], has_pair1: bool = False) -> str:
    """Prompt for a 2-panel landscape turnaround sheet (`expect=2`) with double the resolution per view."""
    labels = {
        "front": "FRONT view",
        "back": "BACK view",
        "right": "RIGHT side view (the side on your right when you face its front)",
        "left": "LEFT side view (the side on your left when you face its front)",
    }
    a, b = labels[sides[0]], labels[sides[1]]
    ref_hint = " Use the last image's already drawn views for exact palette, materials, scale and line consistency." if has_pair1 else ""
    return (
        f"Draw a two-view orthographic turnaround sheet of the object shown in the pictures: two separate orthographic "
        f"views side by side in one row, left to right: {a} on the left, and {b} on the right. Same scale and same "
        f"height in both, standing on the same baseline, with a wide plain white gap between them and a plain white "
        f"background. No perspective, no labels, no text outside the object, no arrows, no shadows, no reflections. "
        f"Flat, evenly lit colors showing the real materials, printed details, labels, buttons and panel lines of each "
        f"side.{ref_hint}"
    )


def split_sheet(img: np.ndarray, expect: int = len(ORDER), white: int = 235, min_gap: float = 0.012) -> list[np.ndarray] | None:
    """The drawings of a sheet, left to right, each cropped to its content; None unless there
    are exactly `expect` of them. A drawing is a run of columns holding non-white pixels;
    runs closer than `min_gap` (share of the width) are one drawing (a gap inside an object)."""
    ink = (img[..., :3] < white).any(-1)
    ink &= (img[..., :3].astype(int).max(-1) - img[..., :3].astype(int).min(-1) > 8) | (img[..., :3] < 200).any(-1)
    cols = ink.mean(0) > 0.002
    H, W = img.shape[:2]
    runs, start = [], None
    for x, on in enumerate(np.append(cols, False)):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append([start, x])
            start = None
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap * W:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    min_w = 0.02 * W
    min_h = 4
    min_box = 0.0003 * H * W
    filtered: list[tuple[int, int, int, int]] = []
    for x0, x1 in merged:
        if x1 - x0 <= min_w:
            continue
        rows = np.nonzero(ink[:, x0:x1].any(1))[0]
        if not len(rows):
            continue
        h = int(rows[-1] - rows[0] + 1)
        if h < min_h or (x1 - x0) * h < min_box:
            continue
        filtered.append((x0, x1, int(rows[0]), int(rows[-1])))

    if len(filtered) != expect:
        return None
    pad = 4
    return [
        img[max(0, y0 - pad) : y1 + pad + 1, max(0, x0 - pad) : x1 + pad]
        for x0, x1, y0, y1 in filtered
    ]


def panel_for(view_name: str, panels: dict[str, np.ndarray]) -> np.ndarray | None:
    """The panel for a painting view: straight sides only (a slanted or top view is not drawn)."""
    base, _, slant = view_name.partition(" ")
    return None if slant else panels.get(base)


def match_panels(panels: dict[str, np.ndarray], sils: dict[str, np.ndarray],
                 bias: float = 0.03) -> tuple[dict[str, np.ndarray], list[str]]:
    """Verify left/right panel assignment and horizontal orientation against mesh silhouettes.

    Image models occasionally swap viewer-left with object-left or draw both side panels facing
    the same direction. Returns `(corrected panels copy, list of corrections logged)`.
    Only overrides canonical assignment when silhouette IoU improves by more than `bias`.
    """
    from align import foreground_mask, quick_affine_iou

    out = dict(panels)
    fixes: list[str] = []

    if "right" in out and "left" in out and "right" in sils and "left" in sils:
        pR, pL = out["right"], out["left"]
        mR = foreground_mask(pR)
        mL = foreground_mask(pL)
        sR, sL = sils["right"], sils["left"]
        cand_masks = {
            ("right", False): mR,
            ("right", True): mR[:, ::-1],
            ("left", False): mL,
            ("left", True): mL[:, ::-1],
        }
        scores = {
            (key, fl, target): quick_affine_iou(mask, sil)
            for (key, fl), mask in cand_masks.items()
            for target, sil in (("right", sR), ("left", sL))
        }
        best_cfg = (("right", False), ("left", False))
        best_val = -1.0
        for swap in (False, True):
            src_r, src_l = ("left", "right") if swap else ("right", "left")
            for fR in (False, True):
                for fL in (False, True):
                    penalty = (bias if swap else 0.0) + (bias if fR else 0.0) + (bias if fL else 0.0)
                    val = scores[(src_r, fR, "right")] + scores[(src_l, fL, "left")] - penalty
                    if val > best_val:
                        best_val = val
                        best_cfg = ((src_r, fR), (src_l, fL))
        (src_r, fR), (src_l, fL) = best_cfg
        raw_r, raw_l = out[src_r], out[src_l]
        if src_r != "right":
            fixes.append("painéis left/right trocados na folha: corrigido")
        out["right"] = np.ascontiguousarray(raw_r[:, ::-1]) if fR else raw_r
        out["left"] = np.ascontiguousarray(raw_l[:, ::-1]) if fL else raw_l
        if fR:
            fixes.append("painel right espelhado na folha: corrigido")
        if fL:
            fixes.append("painel left espelhado na folha: corrigido")
        return out, fixes

    for side in ("right", "left"):
        if side in out and side in sils:
            m = foreground_mask(out[side])
            iou_orig = quick_affine_iou(m, sils[side])
            iou_flip = quick_affine_iou(m[:, ::-1], sils[side])
            if iou_flip - iou_orig > bias:
                out[side] = np.ascontiguousarray(out[side][:, ::-1])
                fixes.append(f"painel {side} espelhado na folha: corrigido")
    if "top" in out and "top" in sils:
        m = foreground_mask(out["top"])
        scores_top = [(rot, quick_affine_iou(np.rot90(m, rot), sils["top"])) for rot in range(4)]
        best_rot, best_iou = max(scores_top, key=lambda x: x[1])
        if best_rot != 0 and best_iou - scores_top[0][1] > bias:
            out["top"] = np.ascontiguousarray(np.rot90(out["top"], best_rot))
            fixes.append(f"painel top rotacionado {best_rot * 90}°: corrigido")
    return out, fixes
