"""Quadruped (4-legged creature) skeleton archetype."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from rig_weights import connected_limbs, voxel_heat_weights

NAME = "quadruped"
ROLL_TYPE = "GLOBAL_POS_Y"


def foot_pairs(clusters: list[dict], cx: float, H: float) -> tuple[list[dict], list[dict]] | None:
    """Two left/right pairs of ground contacts, one clearly ahead of the other: (front, back), each sorted by x.

    Front and back are judged against each other, not against the middle of the bounding box: a long neck,
    trunk or tail moves that middle, and a tail resting on the ground is not a fifth foot."""
    big = clusters[:8]
    pairs = [
        (a, b) for a, b in combinations(big, 2)
        if (a["x"] - cx) * (b["x"] - cx) < 0 and abs(a["x"] - b["x"]) >= 0.06 * H and abs(a["y"] - b["y"]) <= 0.35 * H
    ]
    best = None
    for p, q in combinations(pairs, 2):
        if {id(p[0]), id(p[1])} & {id(q[0]), id(q[1])}:
            continue
        yp, yq = (p[0]["y"] + p[1]["y"]) / 2, (q[0]["y"] + q[1]["y"]) / 2
        score = (sum(c["count"] for c in (*p, *q)), abs(yp - yq))
        if abs(yp - yq) >= 0.2 * H and (best is None or score > best[0]):
            front, back = (p, q) if yp < yq else (q, p)
            best = (score, sorted(front, key=lambda c: c["x"]), sorted(back, key=lambda c: c["x"]))
    return None if best is None else (best[1], best[2])


def ground_pairs(ctx) -> tuple[list[dict], list[dict]] | None:
    """`foot_pairs` from the lowest slice of the model, else from a taller one: a generated mesh often stands
    with one pair of paws a few percent above the other, and those never reach the lowest slice."""
    for top in (0.075, 0.14):
        feet = foot_pairs(ctx.ground_foot_clusters(z_hi=top), ctx.cx, ctx.H)
        if feet:
            return feet
    return None


def detect(ctx) -> dict | None:
    preset = str(ctx.params.get("preset") or "").lower()
    if preset == "roblox":
        return None
    feet = ground_pairs(ctx)
    if feet and ctx.Y_SPAN > 0.65 * ctx.H:
        return {"feet": feet}
    return None


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    H, Y_SPAN, X_SPAN = ctx.H, ctx.Y_SPAN, ctx.X_SPAN
    ymin, ymax, zmin, zmax, cx, PTS = ctx.ymin, ctx.ymax, ctx.zmin, ctx.zmax, ctx.cx, ctx.PTS

    feet = detected_info["feet"] if detected_info and "feet" in detected_info else ground_pairs(ctx)
    mid_y = (ymin + ymax) / 2
    if feet:
        (fr_r, fr_l), (bk_r, bk_l) = feet
        detected = True
        notes = ["esqueleto quadrúpede detectado (4 apoios + coluna horizontal)"]
    else:
        spread_x = max(0.14 * H, 0.28 * X_SPAN)
        spread_y = max(0.22 * H, 0.28 * Y_SPAN)
        fr_r = {"x": cx - spread_x, "y": mid_y - spread_y}
        fr_l = {"x": cx + spread_x, "y": mid_y - spread_y}
        bk_r = {"x": cx - spread_x, "y": mid_y + spread_y}
        bk_l = {"x": cx + spread_x, "y": mid_y + spread_y}
        detected = False
        notes = ["4 apoios não separados no chão: usei proporções quadrúpedes"]

    belly_z = zmin + 0.36 * H
    for z in np.linspace(zmin + 0.12 * H, zmin + 0.65 * H, 50):
        ry = ctx.runs_yz_at(z)
        if len(ry) == 1 and (ry[0][1] - ry[0][0]) > 0.55 * Y_SPAN:
            belly_z = float(z)
            break

    trunk_pts = PTS[(PTS[:, 2] >= belly_z) & (PTS[:, 2] <= zmax - 0.08 * H)]
    if len(trunk_pts) < 30:
        trunk_pts = PTS
    pelvis_y = (bk_r["y"] + bk_l["y"]) / 2
    chest_y = (fr_r["y"] + fr_l["y"]) / 2
    spine_z = belly_z + 0.28 * max(zmax - belly_z, 0.2 * H)

    head_pts = PTS[(PTS[:, 1] < chest_y + 0.05 * Y_SPAN) & (PTS[:, 2] > spine_z)]
    if len(head_pts) > 15:
        head_y = float(np.percentile(head_pts[:, 1], 25))
        head_z = float(np.percentile(head_pts[:, 2], 78))
    else:
        head_y = ymin + 0.12 * Y_SPAN
        head_z = zmax - 0.12 * H
    neck = Vector((cx, chest_y - 0.08 * Y_SPAN, spine_z + 0.12 * H))
    head_base = Vector((cx, (neck.y + head_y) / 2, (neck.z + head_z) / 2))
    head_top = Vector((cx, head_y, head_z))

    rear_pts = PTS[(PTS[:, 1] > pelvis_y + 0.08 * Y_SPAN) & (PTS[:, 2] >= belly_z)]
    if len(rear_pts) > 10:
        q75 = np.percentile(rear_pts[:, 1], 75)
        tail_pts = rear_pts[rear_pts[:, 1] >= q75]
        tail_y = float(np.percentile(rear_pts[:, 1], 95))
        tail_z = float(np.median(tail_pts[:, 2])) if len(tail_pts) else spine_z
    else:
        tail_y = ymax - 0.03 * Y_SPAN
        tail_z = spine_z
    pelvis = Vector((cx, pelvis_y, spine_z))
    chest = Vector((cx, chest_y, spine_z))
    spine = (pelvis + chest) / 2
    tail_mid = Vector((cx, (pelvis_y + tail_y) / 2, (spine_z + tail_z) / 2))
    tail_tip = Vector((cx, tail_y, tail_z))

    jts = {
        "root": Vector((cx, mid_y, zmin)),
        "pelvis": pelvis,
        "spine": spine,
        "chest": chest,
        "neck": neck,
        "head_base": head_base,
        "head_top": head_top,
        "tail_mid": tail_mid,
        "tail_tip": tail_tip,
    }
    for prefix, spec, bend_y in (
        ("BackL", bk_l, 0.025 * H),
        ("BackR", bk_r, 0.025 * H),
        ("FrontL", fr_l, -0.02 * H),
        ("FrontR", fr_r, -0.02 * H),
    ):
        fx, fy = spec["x"], spec["y"]
        hip = Vector((fx, fy, belly_z + 0.06 * H))
        ankle = Vector((fx, fy, zmin + 0.04 * H))
        knee = Vector((fx, fy + bend_y, (hip.z + ankle.z) / 2))
        toe = Vector((fx, fy - 0.07 * H, zmin + 0.01 * H))
        jts[f"{prefix}_hip"] = hip
        jts[f"{prefix}_knee"] = knee
        jts[f"{prefix}_ankle"] = ankle
        jts[f"{prefix}_toe"] = toe

    return {
        "rig_type": NAME,
        "detected": detected,
        "notes": notes,
        "belly_z": float(belly_z),
        "center": float(cx),
        "joints": jts,
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    from mathutils import Vector

    P = rig_info["joints"]
    H = ctx.H
    add_bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    add_bone("Pelvis", P["pelvis"], P["spine"], "Root")
    add_bone("Spine", P["spine"], P["chest"], "Pelvis", connect=True)
    add_bone("Chest", P["chest"], P["neck"], "Spine", connect=True)
    add_bone("Neck", P["neck"], P["head_base"], "Chest", connect=True)
    add_bone("Head", P["head_base"], P["head_top"], "Neck", connect=True)
    add_bone("TailBase", P["pelvis"], P["tail_mid"], "Pelvis")
    add_bone("TailTip", P["tail_mid"], P["tail_tip"], "TailBase", connect=True)
    for prefix, parent in (("BackL", "Pelvis"), ("BackR", "Pelvis"), ("FrontL", "Chest"), ("FrontR", "Chest")):
        add_bone(f"{prefix}UpperLeg", P[f"{prefix}_hip"], P[f"{prefix}_knee"], parent)
        add_bone(f"{prefix}LowerLeg", P[f"{prefix}_knee"], P[f"{prefix}_ankle"], f"{prefix}UpperLeg", connect=True)
        add_bone(f"{prefix}Foot", P[f"{prefix}_ankle"], P[f"{prefix}_toe"], f"{prefix}LowerLeg", connect=True)


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    P = rig_info["joints"]
    if y is not None and "spine" in P:
        return "Chest" if y < P["spine"].y else "Pelvis"
    return "Pelvis"


def weights(wctx, prepare: bool = False):
    if prepare:
        return voxel_heat_weights(wctx)
    chains = [((f"{p}UpperLeg", f"{p}LowerLeg", f"{p}Foot"), f"{p}Foot", "leg") for p in ("BackL", "BackR", "FrontL", "FrontR")]
    limbs_n = connected_limbs(wctx, chains)
    wctx.ctx.log(f"quadruped legs cleaned: {limbs_n} vertices")


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    P = rig_info["joints"]
    H = ctx.H
    X, Y, Z = anim.X, anim.Y, anim.Z
    world_rot = anim.world_rot
    key, reset, new_action, move = anim.key, anim.reset, anim.new_action, anim.move

    leg = max((P["FrontL_hip"] - P["FrontL_ankle"]).length, 0.1 * H)
    actions: list[str] = []

    def quad_crouch(frame, deg):
        for p in ("BackL", "BackR", "FrontL", "FrontR"):
            key(f"{p}UpperLeg", frame, world_rot(f"{p}UpperLeg", X, -deg))
            key(f"{p}LowerLeg", frame, world_rot(f"{p}LowerLeg", X, 2 * deg))
        return -leg * (1 - math.cos(math.radians(deg)))

    new_action("Idle")
    for f, s in ((1, 0), (15, 1), (30, -1), (45, 1), (60, 0)):
        key("Chest", f, world_rot("Chest", X, -2 * abs(s)))
        key("TailBase", f, world_rot("TailBase", Z, 22 * s))
        key("TailTip", f, world_rot("TailTip", Z, 28 * s))
    actions.append("Idle")

    new_action("Walk")
    for i in range(5):
        f = 1 + i * 7
        ph = math.sin(i * math.pi / 2)
        key("FrontLUpperLeg", f, world_rot("FrontLUpperLeg", X, -28 * ph))
        key("BackRUpperLeg", f, world_rot("BackRUpperLeg", X, -28 * ph))
        key("FrontRUpperLeg", f, world_rot("FrontRUpperLeg", X, 28 * ph))
        key("BackLUpperLeg", f, world_rot("BackLUpperLeg", X, 28 * ph))
        key("TailBase", f, world_rot("TailBase", Z, 12 * ph))
    actions.append("Walk")

    new_action("Run")
    for i in range(5):
        f = 1 + i * 4
        ph = math.sin(i * math.pi / 2)
        key("FrontLUpperLeg", f, world_rot("FrontLUpperLeg", X, -42 * ph))
        key("FrontRUpperLeg", f, world_rot("FrontRUpperLeg", X, -36 * ph))
        key("BackLUpperLeg", f, world_rot("BackLUpperLeg", X, 42 * ph))
        key("BackRUpperLeg", f, world_rot("BackRUpperLeg", X, 36 * ph))
        key("Spine", f, world_rot("Spine", X, 12 * ph))
        move(f, (0, 0, 0.04 * H * max(0.0, ph)))
    actions.append("Run")

    new_action("Jump")
    reset(1)
    move(1, (0, 0, 0))
    move(8, (0, 0, quad_crouch(8, 35)))
    quad_crouch(16, 0)
    move(16, (0, 0, 0.25 * H))
    key("Pelvis", 16, world_rot("Pelvis", X, -15))
    move(28, (0, 0, quad_crouch(28, 25)))
    reset(36)
    move(36, (0, 0, 0))
    actions.append("Jump")

    new_action("Crouch")
    reset(1)
    move(1, (0, 0, 0))
    for f in (18, 34):
        move(f, (0, 0, quad_crouch(f, 48)))
    reset(50)
    move(50, (0, 0, 0))
    actions.append("Crouch")

    new_action("Attack")
    reset(1)
    key("Chest", 10, world_rot("Chest", X, 15))
    key("Head", 10, world_rot("Head", X, -12))
    key("FrontLUpperLeg", 10, world_rot("FrontLUpperLeg", X, -45))
    key("FrontRUpperLeg", 10, world_rot("FrontRUpperLeg", X, -45))
    reset(28)
    actions.append("Attack")

    new_action("LookAround")
    reset(1)
    for f, deg in ((12, 40), (28, -40)):
        key("Head", f, world_rot("Head", Z, deg))
    reset(44)
    actions.append("LookAround")

    new_action("Fall")
    reset(1)
    move(1, (0, 0, 0))
    for f in (24, 42):
        key("Root", f, world_rot("Root", Y, 88))
        move(f, (0, 0, 0.08 * H))
    actions.append("Fall")

    new_action("RangeOfMotion")
    reset(1)
    move(1, (0, 0, 0))
    key("Head", 12, world_rot("Head", Z, 45))
    key("TailBase", 26, world_rot("TailBase", Z, 40))
    key("FrontLUpperLeg", 42, world_rot("FrontLUpperLeg", X, -50))
    key("BackLUpperLeg", 56, world_rot("BackLUpperLeg", X, -50))
    reset(72)
    actions.append("RangeOfMotion")
    pose_frames = [("Idle", 15), ("Walk", 8), ("Run", 5), ("Jump", 16), ("Crouch", 18), ("Attack", 10)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 36.0
