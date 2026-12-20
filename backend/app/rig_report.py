"""What an agent needs to judge a skeleton and to correct it: the joints in the coordinates `rig_model(guidance=...)`
takes, a picture of the skeleton on the body map, and a list of what looks wrong with a way to fix each.

Pure functions over the rig stage's metrics (no Blender, no network), so they are cheap to test."""

from __future__ import annotations

import io
import math
from typing import Any

from PIL import Image as PILImage
from PIL import ImageDraw

# Bones to draw per joint name (only the pairs whose two ends exist are drawn).
SKELETON_LINES: tuple[tuple[str, str], ...] = (
    ("root", "hips"), ("hips", "waist"), ("waist", "neck"), ("neck", "head_top"),
    ("pelvis", "chest"), ("chest", "neck"), ("neck", "head_base"), ("head_base", "head_top"),
    ("pelvis", "tail"), ("pelvis", "tail_base"), ("tail_base", "tail_tip"),
    *[(a, b) for s in ("L", "R") for a, b in (
        ("neck", f"shoulder{s}"), (f"shoulder{s}", f"elbow{s}"), (f"elbow{s}", f"wrist{s}"), (f"wrist{s}", f"hand{s}"),
        ("hips", f"hip{s}"), (f"hip{s}", f"knee{s}"), (f"knee{s}", f"ankle{s}"), (f"ankle{s}", f"toe{s}"),
        (f"wing_h{s}", f"wing_t{s}"), ("pelvis", f"hip{s}"), (f"hip{s}", f"ankle{s}"),
    )],
)


def _span(box: dict[str, Any] | None, lo: str, hi: str) -> tuple[float, float] | None:
    try:
        a, b = float(box[lo]), float(box[hi])  # type: ignore[index]
    except (TypeError, ValueError, KeyError):
        return None
    return (a, b - a) if abs(b - a) > 1e-9 else None


def joints_uv(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The joints as {name: {u, uy, v}} over the body map (0..1): exactly what `guidance.joints` takes back.
    u: left-right (0 = the model's right, 1 = its left), uy: front to back, v: top to bottom."""
    joints = metrics.get("joints") or {}
    bm, sm = metrics.get("body_map"), metrics.get("side_map")
    xs, zs = _span(bm, "x0", "x1"), _span(bm, "z0", "z1")
    if not isinstance(joints, dict) or not xs or not zs:
        return {}
    ys = _span(sm, "y0", "y1")
    out: dict[str, dict[str, float]] = {}
    for name, p in joints.items():
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            continue
        j = {"u": round((p[0] - xs[0]) / xs[1], 3), "v": round((zs[0] + zs[1] - p[2]) / zs[1], 3)}
        if ys:
            j["uy"] = round((p[1] - ys[0]) / ys[1], 3)
        out[name] = {k: min(1.0, max(0.0, v)) for k, v in j.items()}
    return out


def _draw_panel(
    rgb: PILImage.Image,
    uv: dict[str, dict[str, float]],
    *,
    title: str,
    x_key: str,
    flip_x: bool = False,
    subtitle: str = "",
) -> PILImage.Image:
    """Draw a 0..1 coordinate grid, bones and labelled joints over one orthographic view."""
    canvas = rgb.copy()
    d = ImageDraw.Draw(canvas)
    w, h = canvas.size
    header_h = 26
    d.rectangle([0, 0, w, header_h], fill=(20, 22, 28))
    d.text((8, 6), f"{title}  {subtitle}".strip(), fill=(255, 220, 120))
    for k in range(1, 10):
        x, y = k * w / 10, k * h / 10
        d.line([(x, header_h), (x, h)], fill=(90, 80, 40), width=1)
        d.line([(0, y), (w, y)], fill=(90, 80, 40), width=1)
        if k % 2 == 0:
            lbl = f"{(10 - k) / 10:.1f}" if flip_x else f"{k / 10:.1f}"
            d.text((x + 3, header_h + 3), lbl, fill=(255, 220, 120))
            d.text((3, y + 3), f"{k / 10:.1f}", fill=(255, 220, 120))
    pos: dict[str, tuple[float, float]] = {}
    for n, j in uv.items():
        if x_key not in j or "v" not in j:
            continue
        ux = (1.0 - j[x_key]) if flip_x else j[x_key]
        pos[n] = (ux * w, j["v"] * h)
    for a, b in SKELETON_LINES:
        if a in pos and b in pos:
            d.line([pos[a], pos[b]], fill=(60, 255, 120), width=3)
    for name, (x, y) in pos.items():
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 60, 60), outline=(255, 255, 255))
        d.text((x + 7, y - 5), name, fill=(255, 255, 255))
    return canvas


def draw_skeleton(
    raw_png: bytes,
    uv: dict[str, dict[str, float]],
    side_png: bytes | None = None,
    back_png: bytes | None = None,
) -> bytes:
    """3-panel orthographic skeleton sheet: FRONT (u, v) | SIDE (uy, v) | BACK (1-u, v).
    Uses real `side_map.png` and `back_map.png` when present; older rigs gracefully fall back."""
    with PILImage.open(io.BytesIO(raw_png)) as im:
        front_rgb = im.convert("RGB")
    w, h = front_rgb.size
    has_side_vals = any("uy" in j for j in uv.values())
    front = _draw_panel(front_rgb, uv, title="FRONT", x_key="u", subtitle="(u: R->L, v: top->bottom)")
    panels = [front]
    if side_png is not None or has_side_vals:
        if side_png is not None:
            with PILImage.open(io.BytesIO(side_png)) as sim:
                side_rgb = sim.convert("RGB").resize((w, h), PILImage.BILINEAR)
            side_sub = "(uy: front->back, v)"
        else:
            side_rgb = PILImage.new("RGB", (w, h), (26, 28, 34))
            side_sub = "(uy: front->back, grid only)"
        panels.append(_draw_panel(side_rgb, uv, title="SIDE", x_key="uy", subtitle=side_sub))
    if back_png is not None:
        with PILImage.open(io.BytesIO(back_png)) as bim:
            back_bg = bim.convert("RGB").resize((w, h), PILImage.BILINEAR)
        back_sub = "(real back, u=0..1)"
    else:
        back_bg = front_rgb.transpose(PILImage.FLIP_LEFT_RIGHT)
        back_sub = "(front ref. mirror, u=0..1)"
    panels.append(_draw_panel(back_bg, uv, title="BACK", x_key="u", flip_x=True, subtitle=back_sub))

    gap = 4
    sheet = PILImage.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), h), (16, 16, 20))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + gap
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


def _dist(a: list[float], b: list[float]) -> float:
    return math.dist(a[:3], b[:3])


def rig_findings(metrics: dict[str, Any]) -> list[dict[str, str]]:
    """What looks wrong with the skeleton: [{severity: 'high'|'medium'|'info', what, fix}]. Empty = nothing found
    (look at the pictures anyway: these are the checks a program can make, not all that an eye can)."""
    out: list[dict[str, str]] = []

    def add(sev: str, what: str, fix: str) -> None:
        out.append({"severity": sev, "what": what, "fix": fix})

    rt = metrics.get("rig_type")
    joints = metrics.get("joints") or {}
    H = float(metrics.get("height") or 0.0)
    if metrics.get("detected") is False:
        add("high", "The body was not recognised: the skeleton sits on standard proportions, not on this model.",
            "Read the joint positions from the picture and send them with rig_model(guidance={'joints': {...}}), "
            "or set rig_type if the type is wrong.")
    pose = metrics.get("body_pose") or {}
    arms = pose.get("arms")
    if rt == "humanoid" and arms == "arms_down":
        add("high", "The arms hang against the body: lifting them pulls skin from the chest (the 'tent').",
            "Best: create it again with pose='tpose' (paid image AI, ask first). Free: check the shoulders below and "
            "move shoulderL/R and the elbows with guidance; regions can pin torso skin with follow='torso'.")
    elif rt == "humanoid" and arms in ("unknown", "arms_up"):
        add("medium", f"Arm pose reads '{arms}': the clips assume arms at the sides or held out.",
            "Check the arm joints in the picture and correct shoulder/elbow/wrist/hand with guidance.")
    if rt == "humanoid" and all(f"{k}{s}" in joints for k in ("shoulder", "hand") for s in "LR") and H:
        reach = {s: _dist(joints[f"shoulder{s}"], joints[f"hand{s}"]) for s in "LR"}
        lo, hi = min(reach.values()), max(reach.values())
        if hi > 1.8 * max(lo, 1e-6):
            add("high", f"The arms were measured {reach['L'] / H:.2f}H and {reach['R'] / H:.2f}H long: one is wrong "
                        "(a shield, a sword or a cape was taken for part of the arm).",
                "Put elbow/wrist/hand of the wrong side where the arm really is (mirror the good side) with guidance.")
        if "head_top" in joints and any(joints[f"hand{s}"][2] > joints["head_top"][2] for s in "LR") and arms != "arms_up":
            add("medium", "A hand joint is above the head though the arms are not raised.",
                "The wrist/hand joints probably sit on something held up (hat, staff): correct them with guidance.")
        if "ankleL" in joints and "ankleR" in joints and "hipL" in joints and "hipR" in joints:
            legs = {s: _dist(joints[f"hip{s}"], joints[f"ankle{s}"]) for s in "LR"}
            if max(legs.values()) > 1.5 * max(min(legs.values()), 1e-6):
                add("high", "The legs were measured with very different lengths.",
                    "Correct hipL/R, kneeL/R, ankleL/R with guidance (the feet are where the soles touch the ground).")
        sh = (joints["shoulderL"][2] + joints["shoulderR"][2]) / 2
        if "neck" in joints and sh > joints["neck"][2] + 0.03 * H:
            add("medium", "The shoulders sit above the neck joint.", "Lower shoulderL/R or raise neck with guidance.")
    q = metrics.get("rig_quality") or {}
    if q and not q.get("ok"):
        clip = q.get("worst_clip") or "?"
        what = (f"Skin deforms badly in '{clip}': stretch {q.get('stretch_max')}x, torn {q.get('torn_pct')}%, "
                f"bleed {q.get('bleed_pct')}% (fine is < 1.8x, < 2%, < 2.5%).")
        if (q.get("torn_pct") or 0) >= 2 or (q.get("stretch_max") or 0) >= 6:
            fix = ("Look at rig_poses.png for where. Wrong joints cause most of it: fix them with guidance first. A held "
                   "item or hair sticking to an arm: regions=[{'box': ..., 'follow': 'Head'|'torso'|...}] or "
                   "arm_lift='low'. Still bad: regenerate_model(count=3, rig=False) and rig the best one.")
        else:
            fix = "Small: arm_lift='low' or a regions box over the stretched spot."
        add("high" if (q.get("torn_pct") or 0) >= 5 else "medium", what, fix)
        if q.get("retried") and not q.get("retry_improved"):
            add("info", "The automatic retry (softer lift, smoothed weights) did not help.", "Do not just repeat rig_model.")
    if (metrics.get("loose_pieces") or 0) > 12:
        add("info", f"{metrics['loose_pieces']} loose mesh pieces move rigidly with one bone each.",
            "Fine for armour or accessories; if a piece follows the wrong bone, give its box a regions follow.")
    fc = metrics.get("foot_contact") or {}
    if fc and not fc.get("ok", True):
        add("medium",
            f"Foot contact issue in Walk/Run/Idle: floor penetration {fc.get('floor_penetration_h')}H, "
            f"slide {fc.get('foot_slide_h')}H (good <= 0.035H / 0.14H).",
            "Check ankleL/R and toeL/R heights with inspect_rig and adjust them with guidance.")
    return out


def rig_view_url(job: dict[str, Any], role: str) -> str | None:
    """URL of a picture the rig stage made ('body_map' | 'poses') for this job, if any."""
    res = job.get("result") or {}
    url = (res.get("rig_views") or {}).get(role)
    for stage in res.get("stages") or []:
        if stage.get("worker") == "rig_blender":
            for a in stage.get("artifacts") or []:
                if a.get("role") == role and a.get("url"):
                    url = a["url"]
    return url.split("?")[0] if url else None


def build_report(job: dict[str, Any]) -> dict[str, Any]:
    """Everything the numbers of a finished rig say: type, pose, quality, joints (0..1 body-map coordinates, the
    ones `guidance` takes back), findings and how to fix them."""
    metrics = (job.get("result") or {}).get("metrics") or {}
    params = job.get("params") or {}
    return {
        "id": job.get("id"), "title": job.get("title"), "rig_type": metrics.get("rig_type"),
        "detected": metrics.get("detected"), "guided_by_you": bool(metrics.get("guided")),
        "notes": metrics.get("notes"), "body_pose": metrics.get("body_pose"), "rig_quality": metrics.get("rig_quality"),
        "bones": metrics.get("bones"), "sockets": metrics.get("sockets") or [], "foot_contact": metrics.get("foot_contact"),
        "animations": [c.get("name") for c in metrics.get("clips") or []] or metrics.get("animations"),
        "joints": joints_uv(metrics), "guidance_in_use": params.get("guidance") or None,
        "findings": rig_findings(metrics),
        "how_to_fix": (
            "Wrong joint: rig_model(job_id, guidance={'joints': {name: {'u', 'v', 'uy'?}}}), only the ones to move. "
            "Skin stretching at a spot: regions=[{'box': [x0,y0,x1,y1], 'follow': ...}] (boxes on the same 0..1 map). "
            "Wrong type: rig_type. Then inspect the rig again and compare."),
    }
