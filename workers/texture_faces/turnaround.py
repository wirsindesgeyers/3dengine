"""Side references for the per-side painting: one image-AI call draws a turnaround sheet (front,
right, back, left in a row) and each side's painting gets its own panel as a reference.

Without it every side is painted from the front picture alone, so each call invents the unseen
sides on its own (colors drift, a chrome rim gets a different shade on every side). The sheet is
one drawing of the whole object, so its sides agree with each other.

The sheet is split by the white gaps between the drawings; anything other than exactly four
panels is discarded and the painting goes on without it, so a sheet the AI laid out wrong can
only cost one call, never a wrong reference.
"""

from __future__ import annotations

import numpy as np

ORDER = ("front", "right", "back", "left")

PROMPT = (
    "Draw a turnaround reference sheet of the object shown in the pictures: four separate orthographic views of the "
    "same object in one row, left to right: FRONT view, RIGHT side view (the side on your right when you face its "
    "front), BACK view, LEFT side view. Same scale and same height in all four, each view standing on the same "
    "baseline, with a wide plain white gap between them and a plain white background. No perspective, no labels, "
    "no text outside the object, no arrows, no shadows, no reflections. Flat, evenly lit colors showing the real "
    "materials, printed details, labels, buttons and panel lines of each side. Keep every view consistent with the "
    "others and with the pictures."
)


def split_sheet(img: np.ndarray, expect: int = len(ORDER), white: int = 235, min_gap: float = 0.012) -> list[np.ndarray] | None:
    """The drawings of a sheet, left to right, each cropped to its content; None unless there
    are exactly `expect` of them. A drawing is a run of columns holding non-white pixels;
    runs closer than `min_gap` (share of the width) are one drawing (a gap inside an object)."""
    ink = (img[..., :3] < white).any(-1)
    ink &= (img[..., :3].astype(int).max(-1) - img[..., :3].astype(int).min(-1) > 8) | (img[..., :3] < 200).any(-1)
    cols = ink.mean(0) > 0.003
    W = img.shape[1]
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
    merged = [r for r in merged if r[1] - r[0] > 0.04 * W]  # specks are not drawings
    if len(merged) != expect:
        return None
    panels = []
    for x0, x1 in merged:
        rows = np.nonzero(ink[:, x0:x1].any(1))[0]
        if not len(rows):
            return None
        pad = 4
        panels.append(img[max(0, rows[0] - pad): rows[-1] + pad + 1, max(0, x0 - pad): x1 + pad])
    return panels


def panel_for(view_name: str, panels: dict[str, np.ndarray]) -> np.ndarray | None:
    """The panel for a painting view: straight sides only (a slanted or top view is not drawn)."""
    base, _, slant = view_name.partition(" ")
    return None if slant else panels.get(base)
