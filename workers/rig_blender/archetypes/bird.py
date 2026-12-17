"""Avian biped (`bird`: chicken, duck, owl, penguin) skeleton archetype."""

from __future__ import annotations

import math

import numpy as np

from rig_weights import connected_limbs, smoothstep, voxel_heat_weights

NAME = "bird"
ROLL_TYPE = "GLOBAL_POS_Y"


def detect(ctx, humanoid_probe: dict | None = None) -> dict | None:
    preset = str(ctx.params.get("preset") or "").lower()
    if preset == "roblox":
        return None
    body_deep = ctx.Y_SPAN > 1.10 * ctx.X_SPAN and ctx.Y_SPAN > 0.52 * ctx.H
    if humanoid_probe is not None:
        hum = humanoid_probe["hum"]
        arms_missing = humanoid_probe["arms_missing"]
        want_check = (hum is None and (arms_missing or body_deep)) or (
            hum is not None and body_deep and preset != "character" and hum["crotch"] < ctx.zmin + 0.40 * ctx.H
        )
        if not want_check:
            return None
    info = joints(ctx)
    return {"info": info} if info["detected"] else None


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    if detected_info and "info" in detected_info:
        return detected_info["info"]

    H, zmin, zmax, V, PTS = ctx.H, ctx.zmin, ctx.zmax, ctx.V, ctx.PTS
    legs, _ = ctx.track_biped_legs(min_crotch_frac=0.07)
    foot_clusters = ctx.ground_foot_clusters()
    if legs is not None:
        crotch = legs["crotch"]
        hip_x = legs["leg_x"]
        feet_x = legs["feet_x"]
        center = legs["center"]
        detected = True
        notes = ["esqueleto de ave detectado (2 patas + corpo horizontal)"]
    elif len(foot_clusters) >= 2:
        two = sorted(foot_clusters[:2], key=lambda c: c["x"])
        feet_x = [two[0]["x"], two[1]["x"]]
        hip_x = list(feet_x)
        center = (feet_x[0] + feet_x[1]) / 2
        crotch = zmin + 0.25 * H
        for z in np.linspace(zmin + 0.08 * H, zmin + 0.50 * H, 40):
            cl = [c for c in ctx.runs_at(z) if c[3] >= 5]
            if len(cl) == 1 and (cl[0][1] - cl[0][0]) > (feet_x[1] - feet_x[0]) * 1.4:
                crotch = float(z)
                break
        detected = True
        notes = ["esqueleto de ave detectado pela base das patas"]
    else:
        crotch = zmin + 0.24 * H
        hip_x = [ctx.cx - 0.12 * H, ctx.cx + 0.12 * H]
        feet_x = list(hip_x)
        center = ctx.cx
        detected = False
        notes = ["patas não separadas na silhueta: usei proporções de ave"]

    body_pts = PTS[PTS[:, 2] >= crotch]
    if len(body_pts) < 30:
        body_pts = PTS
    by_min, by_max = float(body_pts[:, 1].min()), float(body_pts[:, 1].max())
    by_span = max(by_max - by_min, 0.2 * H)
    bz_span = max(zmax - crotch, 0.3 * H)
    half_bx = max(float(np.percentile(np.abs(body_pts[:, 0] - center), 95)), 0.14 * H)

    leg_profiles = {}
    for side, idx in (("R", 0), ("L", 1)):
        fx = feet_x[idx]
        hx = hip_x[idx]
        lo_x = min(fx, hx) - 0.08 * H
        hi_x = max(fx, hx) + 0.08 * H
        ay, ky, hy = ctx.leg_y_profile(lo_x, hi_x, zmin + 0.03 * H, crotch)
        if ky <= (ay + hy) / 2 + 0.005 * H:
            ky = (ay + hy) / 2 + 0.025 * H
        foot = V[(np.abs(V[:, 0] - fx) < 0.09 * H) & (V[:, 2] < zmin + 0.06 * H)]
        toe_y = float(foot[:, 1].min()) if len(foot) else ay - 0.08 * H
        toe_y = min(toe_y, ay - 0.03 * H)
        leg_profiles[side] = {
            "hip": Vector((hx, hy, crotch + 0.03 * bz_span)),
            "knee": Vector(((hx + fx) / 2, ky, (crotch + zmin + 0.04 * H) / 2)),
            "ankle": Vector((fx, ay, zmin + 0.04 * H)),
            "toe": Vector((fx, toe_y, zmin + 0.01 * H)),
        }

    legs_y = (leg_profiles["L"]["hip"].y + leg_profiles["R"]["hip"].y) / 2
    pelvis_z = crotch + 0.22 * bz_span
    pelvis = Vector((center, legs_y, pelvis_z))

    front_pts = body_pts[(body_pts[:, 1] < legs_y) & (body_pts[:, 2] < crotch + 0.65 * bz_span)]
    chest_y = float(np.percentile(front_pts[:, 1], 35)) if len(front_pts) > 20 else by_min + 0.25 * by_span
    chest_z = crotch + 0.40 * bz_span
    chest = Vector((center, chest_y, chest_z))

    rear_pts = body_pts[body_pts[:, 1] > legs_y + 0.2 * max(by_max - legs_y, 0.05 * H)]
    if len(rear_pts) > 15:
        q75 = np.percentile(rear_pts[:, 1], 75)
        tail_pts = rear_pts[rear_pts[:, 1] >= q75]
        tail_y = float(np.percentile(rear_pts[:, 1], 95))
        tail_z = float(np.median(tail_pts[:, 2])) if len(tail_pts) else (pelvis_z + 0.12 * bz_span)
    else:
        tail_y = by_max - 0.03 * by_span
        tail_z = pelvis_z + 0.12 * bz_span
    tail = Vector((center, tail_y, tail_z))

    top_pts = body_pts[body_pts[:, 2] > crotch + 0.62 * bz_span]
    if len(top_pts) > 15:
        head_y = float(np.median(top_pts[:, 1]))
        neck_z = crotch + 0.58 * bz_span
        neck_band = body_pts[(np.abs(body_pts[:, 2] - neck_z) < 0.06 * H) & (body_pts[:, 1] < legs_y + 0.1 * by_span)]
        neck_y = float(np.median(neck_band[:, 1])) if len(neck_band) > 10 else (chest_y + head_y) / 2
    else:
        neck_z = crotch + 0.58 * bz_span
        neck_y = chest_y
        head_y = by_min + 0.25 * by_span
    neck = Vector((center, neck_y, neck_z))
    head_base = Vector((center, (neck_y + head_y) / 2, crotch + 0.74 * bz_span))
    head_top = Vector((center, head_y, zmax - 0.02 * H))

    wide_wings = ctx.X_SPAN > 1.25 * max(ctx.Y_SPAN, H * 0.6)
    wings = {}
    for side, sgn in (("L", 1), ("R", -1)):
        if wide_wings:
            wpts = body_pts[(body_pts[:, 0] - center) * sgn > 0.35 * ctx.X_SPAN / 2]
            if len(wpts) > 10:
                tip = wpts[np.argmax((wpts[:, 0] - center) * sgn)]
                wh = Vector((center + sgn * 0.45 * half_bx, chest_y, chest_z + 0.08 * bz_span))
                wt = Vector((float(tip[0]), float(tip[1]), float(tip[2])))
                wings[side] = (wh, wt, True)
                continue
        wh = Vector((center + sgn * 0.65 * half_bx, chest_y + 0.05 * by_span, chest_z + 0.06 * bz_span))
        wt = Vector((center + sgn * 0.88 * half_bx, legs_y + 0.28 * max(by_max - legs_y, 0.1 * H), chest_z - 0.04 * bz_span))
        wings[side] = (wh, wt, False)

    jts = {
        "root": Vector((center, legs_y, zmin)),
        "pelvis": pelvis,
        "chest": chest,
        "neck": neck,
        "head_base": head_base,
        "head_top": head_top,
        "tail": tail,
    }
    for side in ("L", "R"):
        for k, v in leg_profiles[side].items():
            jts[f"{k}{side}"] = v
        jts[f"wing_h{side}"], jts[f"wing_t{side}"], jts[f"wing_open{side}"] = wings[side]

    return {
        "rig_type": NAME,
        "detected": detected,
        "notes": notes,
        "crotch": float(crotch),
        "center": float(center),
        "half_bx": float(half_bx),
        "legs_y": float(legs_y),
        "joints": jts,
        "wide_wings": wide_wings,
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    from mathutils import Vector

    P = rig_info["joints"]
    H = ctx.H
    add_bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    add_bone("Pelvis", P["pelvis"], P["chest"], "Root")
    add_bone("Chest", P["chest"], P["neck"], "Pelvis", connect=True)
    add_bone("Neck", P["neck"], P["head_base"], "Chest", connect=True)
    add_bone("Head", P["head_base"], P["head_top"], "Neck", connect=True)
    add_bone("Tail", P["pelvis"], P["tail"], "Pelvis")
    for side, name in (("L", "Left"), ("R", "Right")):
        add_bone(f"{name}Wing", P[f"wing_h{side}"], P[f"wing_t{side}"], "Chest")
        add_bone(f"{name}UpperLeg", P[f"hip{side}"], P[f"knee{side}"], "Pelvis")
        add_bone(f"{name}LowerLeg", P[f"knee{side}"], P[f"ankle{side}"], f"{name}UpperLeg", connect=True)
        add_bone(f"{name}Foot", P[f"ankle{side}"], P[f"toe{side}"], f"{name}LowerLeg", connect=True)


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    return "Chest" if z > rig_info["joints"]["chest"].z - 0.02 * ctx.H else "Pelvis"


def _isolate_parts(wctx) -> int:
    """Keep wings localized to the flanks or Vision wing_boxes so flapping doesn't drag belly/legs."""
    rig_info = wctx.rig_info
    wboxes = rig_info.get("wing_boxes") or {}
    if rig_info["wide_wings"] and not wboxes:
        return 0
    V, W, IDX, H = wctx.V, wctx.W, wctx.IDX, wctx.H
    P = rig_info["joints"]
    before = W.copy()
    c = rig_info["center"]
    hw = rig_info["half_bx"]
    margin = 0.03 * H
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        wi = IDX[f"{name}Wing"]
        wb = wboxes.get(side)
        if wb:
            dx = np.maximum(wb["x0"] - V[:, 0], V[:, 0] - wb["x1"])
            dy = np.maximum(wb["y0"] - V[:, 1], V[:, 1] - wb["y1"])
            dz = np.maximum(wb["z0"] - V[:, 2], V[:, 2] - wb["z1"])
            out_d = np.maximum.reduce([dx, dy, dz])
            vs = np.where((out_d > 0) & (W[:, wi] > 1e-4))[0]
            if len(vs):
                fade = 1.0 - smoothstep(0.0, margin, out_d[vs])
                wctx.hand_back(vs, np.clip(fade, 0, 1), [wi], IDX["Chest"])
        elif not rig_info["wide_wings"]:
            inner = ((V[:, 0] - c) * sgn < 0.42 * hw) | (V[:, 2] < rig_info["crotch"]) | (V[:, 2] > P["neck"].z)
            vs = np.where(inner & (W[:, wi] > 1e-4))[0]
            if len(vs):
                fade = np.where(V[vs, 2] < rig_info["crotch"], 1.0, 1 - smoothstep(0.15 * hw, 0.42 * hw, (V[vs, 0] - c) * sgn))
                wctx.hand_back(vs, np.clip(fade, 0, 1), [wi], IDX["Chest"])
    return int((np.abs(W - before).sum(1) > 1e-4).sum())


def weights(wctx, prepare: bool = False):
    if prepare:
        return voxel_heat_weights(wctx)
    chains = [((f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"), f"{s}Foot", "leg") for s in ("Left", "Right")]
    limbs_n = connected_limbs(wctx, chains)
    wctx.ctx.log(f"bird legs cleaned: {limbs_n} vertices")
    wings_n = _isolate_parts(wctx)
    wctx.ctx.log(f"bird wings isolated: {wings_n} vertices")


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    from mathutils import Quaternion

    P = rig_info["joints"]
    H = ctx.H
    X, Y, Z = anim.X, anim.Y, anim.Z
    world_rot, wr = anim.world_rot, anim.wr
    key, reset, new_action, move = anim.key, anim.reset, anim.new_action, anim.move

    leg = max((P["hipL"] - P["ankleL"]).length, 0.08 * H)
    actions: list[str] = []

    def bird_crouch(frame, deg):
        for s in ("Left", "Right"):
            key(f"{s}UpperLeg", frame, world_rot(f"{s}UpperLeg", X, deg))
            key(f"{s}LowerLeg", frame, world_rot(f"{s}LowerLeg", X, -2 * deg))
            key(f"{s}Foot", frame, world_rot(f"{s}Foot", X, deg))
        return -leg * (1 - math.cos(math.radians(deg)))

    def flap(frame, lift_deg):
        key("LeftWing", frame, wr("LeftWing", (Z, -0.8 * lift_deg), (X, -0.55 * lift_deg)))
        key("RightWing", frame, wr("RightWing", (Z, 0.8 * lift_deg), (X, -0.55 * lift_deg)))

    new_action("Idle")
    for f, s in ((1, 0), (15, 1), (30, -0.5), (45, 0.6), (60, 0)):
        key("Chest", f, world_rot("Chest", X, -3 * s))
        key("Head", f, wr("Head", (Z, 12 * s), (X, 4 * s)))
        key("Tail", f, world_rot("Tail", X, -6 * s))
    actions.append("Idle")

    new_action("Walk")
    for i in range(5):
        f = 1 + i * 6
        ph = math.sin(i * math.pi / 2)
        key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -32 * ph))
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 32 * ph))
        key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, -25 * max(0.0, -ph)))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, -25 * max(0.0, ph)))
        bob = abs(ph)
        key("Neck", f, world_rot("Neck", X, 12 * bob))
        key("Head", f, world_rot("Head", X, -10 * bob))
        key("Tail", f, world_rot("Tail", X, 8 * ph))
        key("Pelvis", f, world_rot("Pelvis", Z, 5 * ph))
        move(f, (0, 0, 0.025 * H * bob))
    actions.append("Walk")

    new_action("Run")
    for i in range(5):
        f = 1 + i * 4
        ph = math.sin(i * math.pi / 2)
        key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -48 * ph))
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 48 * ph))
        key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, -35 * max(0.0, -ph)))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, -35 * max(0.0, ph)))
        key("Pelvis", f, world_rot("Pelvis", X, 12))
        key("Neck", f, world_rot("Neck", X, 16 * abs(ph)))
        flap(f, 22 + 12 * abs(ph))
        move(f, (0, 0, 0.04 * H * abs(ph)))
    actions.append("Run")

    new_action("Jump")
    reset(1)
    move(1, (0, 0, 0))
    move(8, (0, 0, bird_crouch(8, 35)))
    bird_crouch(15, 0)
    move(15, (0, 0, 0.25 * H))
    flap(15, 45)
    key("Tail", 15, world_rot("Tail", X, 15))
    move(22, (0, 0, 0.12 * H))
    flap(22, -15)
    move(28, (0, 0, bird_crouch(28, 25)))
    flap(28, 10)
    reset(36)
    move(36, (0, 0, 0))
    actions.append("Jump")

    new_action("Fly")
    reset(1)
    for f, up_deg, bob_h, leg_deg in (
        (1, -12, 0.10, -28),
        (10, 52, 0.16, -20),
        (19, -18, 0.08, -32),
        (28, 52, 0.16, -20),
        (37, -12, 0.10, -28),
    ):
        flap(f, up_deg)
        key("Chest", f, world_rot("Chest", X, 14 if up_deg > 0 else 8))
        key("Neck", f, world_rot("Neck", X, -12))
        key("Head", f, world_rot("Head", X, -6))
        key("Tail", f, world_rot("Tail", X, -14 if up_deg > 0 else 4))
        for s in ("Left", "Right"):
            key(f"{s}UpperLeg", f, world_rot(f"{s}UpperLeg", X, leg_deg))
            key(f"{s}LowerLeg", f, world_rot(f"{s}LowerLeg", X, 42))
        move(f, (0, 0, bob_h * H))
    actions.append("Fly")

    new_action("Crouch")
    reset(1)
    move(1, (0, 0, 0))
    for f in (18, 34):
        move(f, (0, 0, bird_crouch(f, 52)))
        key("Tail", f, world_rot("Tail", X, -18))
        key("Neck", f, world_rot("Neck", X, -15))
    reset(50)
    move(50, (0, 0, 0))
    actions.append("Crouch")

    new_action("Attack")
    reset(1)
    for f in (8, 18):
        key("Chest", f, world_rot("Chest", X, 22))
        key("Neck", f, world_rot("Neck", X, 32))
        key("Head", f, world_rot("Head", X, 25))
        key("Tail", f, world_rot("Tail", X, -20))
        flap(f, 28)
    for f in (13, 24):
        key("Chest", f, Quaternion())
        key("Neck", f, Quaternion())
        key("Head", f, Quaternion())
        flap(f, 8)
    reset(32)
    actions.append("Attack")

    new_action("Cheer")
    reset(1)
    for f, up_w in ((7, 42), (14, -10), (21, 42), (28, -10)):
        flap(f, up_w)
        key("Head", f, world_rot("Head", X, -14 if up_w > 0 else 4))
        key("Tail", f, world_rot("Tail", X, -12 if up_w > 0 else 6))
    reset(36)
    actions.append("Cheer")

    new_action("LookAround")
    reset(1)
    for f, deg in ((12, 45), (28, -45), (42, 0)):
        key("Head", f, world_rot("Head", Z, deg))
        key("Neck", f, world_rot("Neck", Z, deg * 0.4))
    reset(52)
    actions.append("LookAround")

    new_action("Fall")
    reset(1)
    move(1, (0, 0, 0))
    for f in (24, 42):
        key("Root", f, world_rot("Root", Y, 85))
        move(f, (0, 0, 0.08 * H))
        flap(f, 25)
    actions.append("Fall")

    new_action("RangeOfMotion")
    reset(1)
    move(1, (0, 0, 0))
    key("Head", 12, world_rot("Head", Z, 45))
    key("Head", 24, world_rot("Head", X, 30))
    reset(34)
    flap(44, 45)
    reset(54)
    key("Tail", 64, world_rot("Tail", X, -28))
    reset(74)
    key("LeftUpperLeg", 84, world_rot("LeftUpperLeg", X, -45))
    reset(94)
    key("RightUpperLeg", 104, world_rot("RightUpperLeg", X, -45))
    reset(116)
    actions.append("RangeOfMotion")
    pose_frames = [("Idle", 15), ("Walk", 7), ("Fly", 10), ("Jump", 15), ("Attack", 8), ("Cheer", 7)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 36.0
