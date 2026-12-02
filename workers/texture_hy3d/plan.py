"""Decide the texture focus from what the user said (and saw).

Order: an explicit focus_box (drawn in the UI) > an LLM reading the description and the
image (when a key is configured in Ajustes) > a heuristic head box for characters and
creatures (top of the silhouette) > nothing.
"""

from __future__ import annotations

import io
import re

HEAD_WORDS = re.compile(r"\b(rosto|cara|face|cabe[çc]a|olhos?|boca|express[aã]o|head|eyes?)\b", re.I)
FIDELITY_WORDS = re.compile(r"\b(fiel|igual|parecid[oa]|desenho|cartoon|ilustra[çc][aã]o|pintura|anime)\b", re.I)


def head_box(image) -> list[float] | None:
    """Top ~20% of the alpha silhouette, as [x0, y0, x1, y1] normalized to the image."""
    import numpy as np

    if image.mode != "RGBA":
        return None
    a = np.asarray(image)[:, :, 3] > 127
    rows = np.nonzero(a.any(1))[0]
    if rows.size == 0:
        return None
    H, W = a.shape
    y0, y1 = rows[0], rows[-1]
    band_end = y0 + max(2, int((y1 - y0) * 0.2))
    band_cols = np.nonzero(a[y0:band_end].any(0))[0]
    if band_cols.size == 0:
        return None
    # ignore thin strands (hair, horns) when sizing the band horizontally
    counts = a[y0:band_end].sum(0)
    solid = np.nonzero(counts > counts.max() * 0.15)[0]
    x0, x1 = (solid[0], solid[-1]) if solid.size else (band_cols[0], band_cols[-1])
    return [round(float(v), 4) for v in (x0 / W, y0 / H, (x1 + 1) / W, band_end / H)]


def plan_texture(ctx, p: dict, image) -> dict:
    """Mutates `p` (focus_box, reference_colors, reference_strength) and returns what was decided."""
    desc = str(p.get("description") or "").strip()
    preset = str(p.get("preset") or "")
    plan: dict = {"source": "none"}
    if p.get("focus_box"):
        plan.update(source="manual", focus_box=p["focus_box"])
    elif desc or preset in ("character", "creature"):
        llm = None
        try:
            from _sdk import ai

            llm = ai.llm_config(ai.load_settings())
        except Exception as e:  # noqa: BLE001 — settings are optional
            ctx.log(f"plano: ajustes ilegíveis ({e})", "warning")
        if llm and desc:
            try:
                small = image.copy()
                small.thumbnail((1024, 1024))
                buf = io.BytesIO()
                small.save(buf, "PNG")
                out = ai.plan_texture(llm, buf.getvalue(), desc, preset)
                plan.update(source="ia", **out)
                if "focus_box" in out:
                    p["focus_box"] = out["focus_box"]
                if "colors" in out and "reference_colors" not in p:
                    p["reference_colors"] = out["colors"]
                if "strength" in out and "reference_strength" not in p:
                    p["reference_strength"] = out["strength"]
            except Exception as e:  # noqa: BLE001 — fall back to the heuristic
                ctx.log(f"plano: a IA falhou ({e}); usando heurística", "warning")
                plan["ia_error"] = str(e)[:200]
        if "focus_box" not in p and (preset in ("character", "creature") or HEAD_WORDS.search(desc)):
            box = head_box(image)
            if box:
                p["focus_box"] = box
                plan.update(source="heuristica" if plan["source"] == "none" else plan["source"], focus_box=box,
                            note=plan.get("note") or "foco automático na cabeça (topo da silhueta)")
        if FIDELITY_WORDS.search(desc) and "reference_colors" not in p:
            p["reference_colors"] = "original"
    ctx.log(f"plano: {plan}")
    return plan
