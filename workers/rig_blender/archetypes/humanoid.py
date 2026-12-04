"""Humanoid (R15-compatible biped) skeleton archetype."""

from __future__ import annotations

import math

import numpy as np

from rig_weights import connected_limbs, smoothstep, tube_dist, voxel_heat_weights

NAME = "humanoid"
ROLL_TYPE = "GLOBAL_POS_Y"


def thin_arm(points: np.ndarray, center: float, H: float, sgn: int) -> dict | None:
    """An arm held straight out, walked from the side tip inwards: slices of similar, small height that
    suddenly meet the body. Returns where it meets the body, its tip, height and thickness."""
    reach = (points[:, 0] - center) * sgn
    tip, step = float(reach.max()), 0.02 * H
    heights, run = [], []
    for k in range(int(tip / step)):
        sl = points[(reach <= tip - k * step) & (reach > tip - (k + 1) * step)]
        if len(sl) < 3:
            return None
        h = float(np.ptp(sl[:, 2]))
        if len(heights) >= 4:
            thick = float(np.median(heights))
            if h > max(1.8 * thick, thick + 0.12 * H):
                junction = tip - k * step
                arm = np.concatenate(run)
                return {"junction": junction, "tip": tip, "z": float(np.median(arm[:, 2])), "thick": thick}
        if h > 0.18 * H:
            return None
        heights.append(h)
        run.append(sl)
    return None


def _open_arms(ctx) -> dict | None:
    """Estimate for open-armed characters whose legs cannot be told apart (cape, skirt, round belly).
    The arms-down default would put the arm bones inside such a body and drag the head along."""
    H, zmin, c, pts = ctx.H, ctx.zmin, ctx.cx, ctx.PTS
    found = {side: thin_arm(pts, c, H, sgn) for side, sgn in (("L", 1), ("R", -1))}
    if None in found.values():
        return None
    if abs(found["L"]["z"] - found["R"]["z"]) > 0.08 * H or any(a["z"] < zmin + 0.3 * H for a in found.values()):
        return None
    arm_z = (found["L"]["z"] + found["R"]["z"]) / 2
    arms = {}
    for side, sgn in (("L", 1), ("R", -1)):
        a = found[side]
        arms[side] = {"shoulder": (c + sgn * (a["junction"] - 0.02 * H), arm_z), "hand": (c + sgn * a["tip"], a["z"]),
                      "width": min(a["thick"], 0.12 * H), "t_pose": True}
    crotch = zmin + float(np.clip(arm_z - zmin - 0.22 * H, 0.15 * H, 0.45 * H))
    feet = ctx.ground_foot_clusters()
    right, left = ([f for f in feet if (f["x"] - c) * sgn > 0.03 * H] for sgn in (-1, 1))
    feet_x = [right[0]["x"], left[0]["x"]] if right and left else [c - 0.1 * H, c + 0.1 * H]
    neck_z = float(np.clip(ctx.neck_height(arm_z, c), arm_z + 0.03 * H, zmin + 0.85 * H))
    return {"crotch": crotch, "hip_x": list(feet_x), "center": c, "arms": arms, "neck_z": neck_z, "feet_x": feet_x}


def _estimate_silhouette(ctx):
    notes = []
    legs, err = ctx.track_biped_legs(min_crotch_frac=0.15)
    if legs is None:
        open_armed = _open_arms(ctx)
        if open_armed:
            return open_armed, [f"{err}: braços abertos medidos pelas pontas"], False
        return None, [f"{err}: usei proporções padrão"], False
    crotch, leg_x, center = legs["crotch"], legs["leg_x"], legs["center"]
    rows, dz = legs["rows"], legs["dz"]
    H, zmin, V = ctx.H, ctx.zmin, ctx.V

    def lateral(z, cl, side):
        sgn = 1 if side == "L" else -1
        if z < crotch:
            edge = max(leg_x) if side == "L" else min(leg_x)
            return [c for c in cl if (c[2] - edge) * sgn > 0.04 * H]
        core = min(cl, key=lambda c: abs(c[2] - center))
        return [c for c in cl if c is not core and (c[2] - center) * sgn > 0]

    widths = [(z, cl[-1][1] - cl[0][0]) for z, cl in rows.items() if cl and z > crotch]
    max_w = max((w for _, w in widths), default=0.0)
    out = {}
    if max_w > 0.55 * H:
        chest = V[V[:, 2] > crotch + 0.2 * H]
        for side, sgn in (("L", 1), ("R", -1)):
            pts = chest[(chest[:, 0] - center) * sgn > 0.35 * max_w / 2]
            if len(pts) < 10:
                return None, ["braços abertos sem vértices: usei proporções padrão"], True
            tip = pts[np.argmax((pts[:, 0] - center) * sgn)]
            arm_z = float(np.median(pts[:, 2]))
            mid_x = center + sgn * 0.5 * (abs(float(tip[0]) - center) + 0.1 * H)
            colv = pts[np.abs(pts[:, 0] - mid_x) < 0.01 * H]
            aw = float(np.ptp(colv[:, 2])) if len(colv) > 3 else 0.07 * H
            core_pts = chest[np.abs(chest[:, 2] - arm_z) < max(aw, 0.04 * H)]
            inner_pts = core_pts[np.abs(core_pts[:, 0] - center) < 0.25 * max_w]
            half_chest = float(np.percentile(np.abs(inner_pts[:, 0] - center), 92)) if len(inner_pts) > 10 else 0.11 * H
            half_chest = float(np.clip(half_chest, 0.07 * H, 0.22 * H))
            sx = center + sgn * 0.85 * half_chest
            out[side] = {
                "shoulder": (sx, arm_z),
                "hand": (float(tip[0]), float(tip[2])),
                "width": min(aw, 0.12 * H),
                "t_pose": True,
            }
        notes.append("pose T/A detectada")
    else:
        for side in ("L", "R"):
            start = None
            for z, cl in rows.items():
                if z < zmin + 0.1 * H or z > zmin + 0.8 * H:
                    continue
                lat = lateral(z, cl, side)
                if lat:
                    start = (z, max(lat, key=lambda c: c[3]))
                    break
            if start is None:
                return None, [f"braço {'esquerdo' if side == 'L' else 'direito'} não encontrado: usei proporções padrão"], True
            hand_z, run = start
            x, top, gap = run[2], hand_z, 0.0
            path = []
            for z, cl in rows.items():
                if z <= hand_z:
                    continue
                near = [c for c in lateral(z, cl, side) if abs(c[2] - x) < 0.05 * H]
                if near:
                    pk = min(near, key=lambda c: abs(c[2] - x))
                    x, top, gap = pk[2], z, 0.0
                    path.append((z, pk[2], pk[1] - pk[0]))
                else:
                    gap += dz
                    if gap > 0.03 * H:
                        break
            sx, sz, aw = ctx.shoulder_joint(path, top, x, center, side)
            out[side] = {"shoulder": (sx, sz), "hand": (run[2], hand_z), "armpit": float(top), "width": aw}
        notes.append("braços ao lado do corpo")

    shoulder_z_min = min(out["L"]["shoulder"][1], out["R"]["shoulder"][1])
    shoulder_z = max(out["L"]["shoulder"][1], out["R"]["shoulder"][1])
    if shoulder_z_min < crotch + 0.12 * H:
        return None, ["ombros abaixo do esperado: usei proporções padrão"], True
    for s in ("L", "R"):
        sx, sz = out[s]["shoulder"]
        hx, hz = out[s]["hand"]
        arm_len = math.hypot(hx - sx, hz - sz)
        if arm_len < 0.16 * H or float(out[s].get("width") or 0) < 0.025 * H:
            return None, ["braços curtos ou finos demais para humanoide: usei proporções padrão"], True
    neck_z = ctx.neck_height(shoulder_z, center)
    return {
        "crotch": crotch,
        "hip_x": leg_x,
        "center": center,
        "arms": out,
        "neck_z": float(neck_z),
        "feet_x": legs["feet_x"],
    }, notes, False


def detect(ctx) -> dict | None:
    hum, notes, arms_missing = _estimate_silhouette(ctx)
    return {"hum": hum, "notes": notes, "arms_missing": arms_missing}


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    info = detected_info if detected_info is not None else detect(ctx)
    hum = info["hum"]
    notes = list(info["notes"])
    H, zmin, zmax, V = ctx.H, ctx.zmin, ctx.zmax, ctx.V

    if hum is None:
        w = ctx.X_SPAN
        c0 = ctx.cx
        hum = {
            "crotch": zmin + 0.48 * H,
            "hip_x": [c0 - 0.08 * H, c0 + 0.08 * H],
            "center": c0,
            "arms": {
                "L": {"shoulder": (c0 + 0.12 * H, zmin + 0.8 * H), "hand": (c0 + min(w / 2, 0.2 * H), zmin + 0.42 * H)},
                "R": {"shoulder": (c0 - 0.12 * H, zmin + 0.8 * H), "hand": (c0 - min(w / 2, 0.2 * H), zmin + 0.42 * H)},
            },
            "neck_z": zmin + 0.86 * H,
            "feet_x": [c0 - 0.08 * H, c0 + 0.08 * H],
        }
        detected = False
    else:
        detected = True

    c = hum["center"]
    r = 0.05 * H
    P = {}
    hip_z = hum["crotch"] + 0.04 * H
    P["root"] = Vector((c, ctx.depth_at(c, zmin + 0.02 * H, 0.2 * H), zmin))
    P["hips"] = Vector((c, ctx.depth_at(c, hip_z, r), hip_z))
    waist_z = hip_z + (hum["neck_z"] - hip_z) * 0.4
    P["waist"] = Vector((c, ctx.depth_at(c, waist_z, r), waist_z))
    P["neck"] = Vector((c, ctx.depth_at(c, hum["neck_z"], r), hum["neck_z"]))
    P["head_top"] = Vector((c, P["neck"].y, zmax))
    for side, i in (("L", 1), ("R", 0)):
        hx = hum["hip_x"][i]
        fx = hum["feet_x"][i]
        hip = Vector((hx, ctx.depth_at(hx, hum["crotch"], r), hum["crotch"]))
        ankle_z = zmin + 0.05 * H
        ankle = Vector((fx, ctx.depth_at(fx, ankle_z, r), ankle_z))
        knee = (hip + ankle) / 2
        knee.y -= 0.02 * H
        foot = V[(np.abs(V[:, 0] - fx) < 0.06 * H) & (V[:, 2] < zmin + 0.06 * H)]
        toe_y = float(foot[:, 1].min()) if len(foot) else ankle.y - 0.08 * H
        toe = Vector((fx, toe_y, zmin + 0.01 * H))
        P[f"hip{side}"], P[f"knee{side}"], P[f"ankle{side}"], P[f"toe{side}"] = hip, knee, ankle, toe
        a = hum["arms"][side]
        sh = Vector((a["shoulder"][0], 0, a["shoulder"][1]))
        hand_end = Vector((a["hand"][0], 0, a["hand"][1]))
        sh.y = ctx.depth_at(sh.x, sh.z, r)
        hand_end.y = ctx.depth_at(hand_end.x, hand_end.z, r)
        arm_len = (hand_end - sh).length
        wrist = hand_end + (sh - hand_end).normalized() * min(0.09 * H, arm_len * 0.22)
        elbow = (sh + wrist) / 2
        elbow.y += 0.02 * H
        P[f"shoulder{side}"], P[f"elbow{side}"], P[f"wrist{side}"], P[f"hand{side}"] = sh, elbow, wrist, hand_end
    arm_r = {s: float(np.clip((hum["arms"][s].get("width") or 0.07 * H) / 2, 0.012 * H, 0.06 * H)) for s in ("L", "R")}
    return {
        "rig_type": NAME,
        "detected": detected,
        "notes": notes,
        "est": hum,
        "joints": P,
        "arm_r": arm_r,
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    from mathutils import Vector

    P = rig_info["joints"]
    H = ctx.H
    add_bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    add_bone("LowerTorso", P["hips"], P["waist"], "Root")
    add_bone("UpperTorso", P["waist"], P["neck"], "LowerTorso", connect=True)
    add_bone("Head", P["neck"], P["head_top"], "UpperTorso", connect=True)
    for side, name in (("L", "Left"), ("R", "Right")):
        add_bone(f"{name}UpperArm", P[f"shoulder{side}"], P[f"elbow{side}"], "UpperTorso")
        add_bone(f"{name}LowerArm", P[f"elbow{side}"], P[f"wrist{side}"], f"{name}UpperArm", connect=True)
        add_bone(f"{name}Hand", P[f"wrist{side}"], P[f"hand{side}"], f"{name}LowerArm", connect=True)
        add_bone(f"{name}UpperLeg", P[f"hip{side}"], P[f"knee{side}"], "LowerTorso")
        add_bone(f"{name}LowerLeg", P[f"knee{side}"], P[f"ankle{side}"], f"{name}UpperLeg", connect=True)
        add_bone(f"{name}Foot", P[f"ankle{side}"], P[f"toe{side}"], f"{name}LowerLeg", connect=True)


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    return "UpperTorso" if z > rig_info["joints"]["waist"].z else "LowerTorso"


def _arm_depth(V: np.ndarray, S: np.ndarray, E: np.ndarray, r: float, sgn: int) -> float:
    seg = E - S
    t = ((V - S) @ seg) / max(seg @ seg, 1e-12)
    axis = S + np.clip(t, 0, 1)[:, None] * seg
    off = V - axis
    band = (t > 0.25) & (t < 0.9) & (off[:, 0] * sgn > 0) & (np.abs(off[:, 0]) < 1.2 * r) & (np.abs(off[:, 2]) < 0.5 * np.linalg.norm(seg))
    if band.sum() < 12:
        return r
    rd = float(np.percentile(np.abs(off[band, 1]), 95))
    return float(np.clip(rd, 0.6 * r, 2.5 * r))


def _separate_arms(wctx) -> int:
    """Separate hanging arms from the torso wherever the front silhouette has an armpit gap."""
    rig_info = wctx.rig_info
    if not rig_info["detected"]:
        return 0
    est = rig_info["est"]
    arms = est["arms"]
    if any("armpit" not in arms[s] for s in ("L", "R")):
        return 0
    ctx = wctx.ctx
    V, W, IDX, H, zmin = wctx.V, wctx.W, wctx.IDX, wctx.H, ctx.zmin
    before = W.copy()
    FEATHER = 0.02 * H
    zs, c = V[:, 2], est["center"]
    rows_idx = np.clip(((zs - zmin) / ctx.SIL_RES).astype(int), 0, ctx.SIL.shape[0] - 1)
    torso = [IDX[n] for n in ("LowerTorso", "UpperTorso", "Head")]
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        arm = [IDX[f"{name}{p}"] for p in ("UpperArm", "LowerArm", "Hand")]
        sel = np.where((zs > est["crotch"] + 0.05 * H) & (zs < arms[side]["armpit"] - 0.01 * H) & ((V[:, 0] - c) * sgn > 0))[0]
        for r in np.unique(rows_idx[sel]):
            cl = [k for k in ctx.runs_at(zmin + (r + 0.5) * ctx.SIL_RES) if k[3] >= 4]
            core = next((k for k in cl if k[0] <= c <= k[1]), None)
            lat = [k for k in cl if k is not core and (k[2] - c) * sgn > 0]
            if core is None or not lat:
                continue
            vs = sel[rows_idx[sel] == r]
            x = V[vs, 0]
            in_core = (x >= core[0]) & (x <= core[1])
            in_arm = np.zeros(len(vs), bool)
            for k in lat:
                in_arm |= (x >= k[0] - 2 * ctx.SIL_RES) & (x <= k[1] + 2 * ctx.SIL_RES)
            core_edge = core[1] if sgn > 0 else core[0]
            arm_edge = min(k[0] for k in lat) if sgn > 0 else max(k[1] for k in lat)
            keep_arm = 1 - np.clip((core_edge - x) * sgn / FEATHER, 0, 1)
            keep_torso = 1 - np.clip((x - arm_edge) * sgn / FEATHER, 0, 1)
            a, b = in_core, in_arm & ~in_core
            W[np.ix_(vs[a], arm)] *= keep_arm[a, None]
            W[np.ix_(vs[b], torso)] *= keep_torso[b, None]
            emptied = vs[W[vs].sum(1) < 1e-6]
            for vi in emptied:
                if in_core[np.searchsorted(vs, vi)]:
                    W[vi, IDX[torso_bone(ctx, rig_info, zs[vi])]] = 1
                else:
                    W[vi, IDX[f"{name}UpperArm"]] = 1
    return int((np.abs(W - before).sum(1) > 1e-6).sum())


def _shoulder_blend(wctx) -> int:
    """Anatomical ball-joint shoulder blend keeping deltoid smooth and ribcage/trapezius anchored."""
    rig_info = wctx.rig_info
    P = rig_info["joints"]
    est = rig_info["est"]
    c = est["center"]
    V, W, IDX = wctx.V, wctx.W, wctx.IDX
    moved = 0
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        S = np.array(P[f"shoulder{side}"][:])
        r = rig_info["arm_r"][side]
        E = np.array(P[f"elbow{side}"][:])
        Wr = np.array(P[f"wrist{side}"][:])
        n = np.array([sgn * 1.0, 0.0, 0.28])
        n /= np.linalg.norm(n)
        rel = V - S
        s = rel @ n
        dist = np.linalg.norm(rel, axis=1)
        mine = (V[:, 0] - c) * sgn > 0
        ua, ut = IDX[f"{name}UpperArm"], IDX["UpperTorso"]
        arm = [IDX[f"{name}{p}"] for p in ("UpperArm", "LowerArm", "Hand")]
        before = W.copy()

        f = 1 - smoothstep(2.6 * r, 4.2 * r, dist)
        sel = np.where(mine & (f > 0))[0]
        wa = smoothstep(-0.95 * r, 0.95 * r, s[sel])
        rd = _arm_depth(V, S, E, r, sgn)
        seg = E - S
        t = np.clip((rel[sel] @ seg) / max(seg @ seg, 1e-12), 0, 1)
        d_axis = tube_dist(V[sel], S, E, r, rd)
        along = t * np.linalg.norm(seg)
        core = (1 - smoothstep(1.05, 1.55, d_axis)) * smoothstep(0.45 * r, 1.45 * r, along)
        inward_far = np.where((rel[sel, 0] * sgn) < 0, smoothstep(1.45, 2.2, d_axis), 0.0)
        wa = np.maximum(wa, core) * (1 - inward_far)
        mass = W[sel, ua] + W[sel, ut]
        W[sel, ua] = (1 - f[sel]) * W[sel, ua] + f[sel] * mass * wa
        W[sel, ut] = (1 - f[sel]) * W[sel, ut] + f[sel] * mass * (1 - wa)

        far = mine & (dist >= 2.6 * r) & (s < -0.95 * r) & (V[:, 2] > S[2] - r)
        wctx.hand_back(np.where(far)[0], np.ones(int(far.sum())), arm, ut)

        d_tube = np.minimum(tube_dist(V, S, E, r, rd), tube_dist(V, E, Wr, r, rd, r_end=0.7))
        cand = np.where(mine & (dist >= 2.6 * r) & (W[:, arm].sum(1) > 1e-4))[0]
        mixed = np.clip((W[cand, ut] + W[cand, IDX["LowerTorso"]]) / 0.15, 0, 1)
        wctx.hand_back(cand, smoothstep(1.35, 2.1, d_tube[cand]) * mixed, arm, ut)
        wctx.ctx.log(f"shoulder {side}: arm radius {r:.3f} wide, {rd:.3f} deep")
        moved += int((np.abs(W - before).sum(1) > 1e-4).sum())
    return moved


def weights(wctx, prepare: bool = False):
    if prepare:
        return voxel_heat_weights(wctx)
    ctx = wctx.ctx
    arms_n = _separate_arms(wctx)
    ctx.log(f"arms separated from the torso: {arms_n} vertices reweighted")
    chains = [
        ((f"{s}UpperArm", f"{s}LowerArm", f"{s}Hand"), f"{s}Hand", "arm")
        for s in ("Left", "Right")
    ] + [
        ((f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"), f"{s}Foot", "leg")
        for s in ("Left", "Right")
    ]
    limbs_n = connected_limbs(wctx, chains)
    ctx.log(f"limb weights not connected to the limb removed: {limbs_n} vertices")
    shoulders_n = _shoulder_blend(wctx)
    ctx.log(f"shoulders: {shoulders_n} vertices reweighted around the ball joint")


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    from mathutils import Quaternion

    P = rig_info["joints"]
    H = ctx.H
    X, Y, Z = anim.X, anim.Y, anim.Z
    world_rot, toward, wr = anim.world_rot, anim.toward, anim.wr
    key, reset, new_action, move = anim.key, anim.reset, anim.new_action, anim.move
    LOW = anim.low

    leg = (P["hipL"] - P["ankleL"]).length
    actions: list[str] = []

    def crouch(frame, deg, side_deg=None):
        for s in ("Left", "Right"):
            d = deg if side_deg is None else side_deg[s]
            key(f"{s}UpperLeg", frame, world_rot(f"{s}UpperLeg", X, -d))
            key(f"{s}LowerLeg", frame, world_rot(f"{s}LowerLeg", X, 2 * d))
            key(f"{s}Foot", frame, world_rot(f"{s}Foot", X, -d))
        return -leg * (1 - math.cos(math.radians(deg)))

    def arms_to(frame, left_dir, right_dir):
        key("LeftUpperArm", frame, toward("LeftUpperArm", left_dir))
        key("RightUpperArm", frame, toward("RightUpperArm", right_dir))

    def overhead(x):
        return (x * 2.2, -0.25, 0.45) if LOW else (x, -0.18, 0.92)

    new_action("Idle")
    for f, s in ((1, 0), (30, 1), (60, 0)):
        key("UpperTorso", f, world_rot("UpperTorso", X, -2.5 * s))
        key("Head", f, world_rot("Head", X, 3 * s))
        key("LeftUpperArm", f, world_rot("LeftUpperArm", Y, -3 * s))
        key("RightUpperArm", f, world_rot("RightUpperArm", Y, 3 * s))
    actions.append("Idle")

    new_action("Walk")
    for i in range(5):
        f = 1 + i * 8
        ph = math.sin(i * math.pi / 2)
        key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -25 * ph))
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 25 * ph))
        key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, 30 * max(0.0, -ph)))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, 30 * max(0.0, ph)))
        key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 20 * ph))
        key("RightUpperArm", f, world_rot("RightUpperArm", X, -20 * ph))
        key("UpperTorso", f, world_rot("UpperTorso", Z, 4 * ph))
    actions.append("Walk")

    new_action("Wave")
    up = toward("RightUpperArm", (-0.95, -0.15, 0.2) if LOW else (-0.80, -0.18, 0.58))
    reset(1)
    for f, deg in ((12, 0), (20, 22), (28, -18), (36, 22), (44, 0)):
        key("RightUpperArm", f, up)
        key("RightLowerArm", f, world_rot("RightLowerArm", Y, 55 + deg))
        key("UpperTorso", f, world_rot("UpperTorso", Y, 4))
        key("Head", f, wr("Head", (Y, -4), (Z, -8)))
    reset(48)
    actions.append("Wave")

    new_action("Run")
    for i in range(5):
        f = 1 + i * 5
        ph = math.sin(i * math.pi / 2)
        key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -40 * ph))
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 40 * ph))
        key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, 20 + 55 * max(0.0, -ph)))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, 20 + 55 * max(0.0, ph)))
        key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 35 * ph))
        key("RightUpperArm", f, world_rot("RightUpperArm", X, -35 * ph))
        key("LeftLowerArm", f, world_rot("LeftLowerArm", X, -70))
        key("RightLowerArm", f, world_rot("RightLowerArm", X, -70))
        key("LowerTorso", f, world_rot("LowerTorso", X, 8))
        key("UpperTorso", f, world_rot("UpperTorso", Z, 6 * ph))
        move(f, (0, 0, 0.03 * H * (1 - abs(ph)) - 0.02 * H))
    actions.append("Run")

    new_action("Jump")
    reset(1)
    move(1, (0, 0, 0))
    move(10, (0, 0, crouch(10, 40)))
    key("LowerTorso", 10, world_rot("LowerTorso", X, 15))
    for s in ("Left", "Right"):
        key(f"{s}UpperArm", 10, world_rot(f"{s}UpperArm", X, 35))
    crouch(16, 0)
    move(16, (0, 0, 0.06 * H))
    key("LowerTorso", 16, world_rot("LowerTorso", X, 0))
    for s, sx in (("Left", 0.75), ("Right", -0.75)) if LOW else (("Left", 0.55), ("Right", -0.55)):
        key(f"{s}UpperArm", 16, toward(f"{s}UpperArm", (sx, -0.40, 0.72)))
    crouch(23, 30)
    move(23, (0, 0, 0.3 * H))
    for s, sx in (("Left", 0.8), ("Right", -0.8)):
        key(f"{s}UpperArm", 23, toward(f"{s}UpperArm", (sx, -0.3, 0.1 if LOW else 0.45)))
    crouch(30, 0)
    move(30, (0, 0, 0))
    for s in ("Left", "Right"):
        key(f"{s}UpperArm", 30, world_rot(f"{s}UpperArm", X, -15))
    move(34, (0, 0, crouch(34, 28)))
    key("LowerTorso", 34, world_rot("LowerTorso", X, 10))
    reset(40)
    move(40, (0, 0, 0))
    actions.append("Jump")

    new_action("Attack")
    reset(1)
    for f, twist, back in ((8, -18, 1.0), (14, 22, 0.0), (20, 22, 0.0)):
        key("UpperTorso", f, world_rot("UpperTorso", Z, twist))
        key("LeftUpperArm", f, world_rot("LeftUpperArm", X, -35))
        key("LeftLowerArm", f, world_rot("LeftLowerArm", X, -100))
        if back:
            key("RightUpperArm", f, world_rot("RightUpperArm", X, 30))
            key("RightLowerArm", f, world_rot("RightLowerArm", X, -110))
        else:
            key("RightUpperArm", f, toward("RightUpperArm", (0.1, -1, 0.15)))
            key("RightLowerArm", f, world_rot("RightLowerArm", X, 0))
    crouch(8, 12)
    crouch(14, 12, {"Left": 18, "Right": 6})
    reset(30)
    actions.append("Attack")

    new_action("LookAround")
    reset(1)
    for f, head, chest in ((14, ((Z, 55),), 10), (26, ((Z, 55),), 10), (44, ((Z, -55),), -10), (56, ((Z, -55),), -10),
                           (70, ((X, -25),), 0), (80, ((X, 25),), 0), (90, ((X, 0),), 0)):
        key("Head", f, wr("Head", *head))
        key("UpperTorso", f, world_rot("UpperTorso", Z, chest))
    reset(96)
    actions.append("LookAround")

    new_action("Nod")
    reset(1)
    for f, deg in ((7, 20), (13, -5), (19, 20), (25, -5), (31, 0)):
        key("Head", f, world_rot("Head", X, deg))
    reset(36)
    actions.append("Nod")
    new_action("HeadShake")
    reset(1)
    for f, deg in ((6, 32), (12, -32), (18, 32), (24, -32), (31, 0)):
        key("Head", f, world_rot("Head", Z, deg))
    reset(36)
    actions.append("HeadShake")

    new_action("Point")
    reset(1)
    for f in (12, 36):
        key("RightUpperArm", f, toward("RightUpperArm", (-0.12, -1, 0.12)))
        key("RightLowerArm", f, world_rot("RightLowerArm", X, -8))
        key("UpperTorso", f, world_rot("UpperTorso", Z, 10))
        key("Head", f, world_rot("Head", Z, -6))
        key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 8))
    reset(48)
    actions.append("Point")

    new_action("Cheer")
    reset(1)
    move(1, (0, 0, 0))
    for f, hop in ((6, 1), (14, 0), (21, 1), (29, 0), (35, 1)):
        arms_to(f, overhead(0.35 + 0.1 * hop), overhead(-0.35 - 0.1 * hop))
        for s in ("Left", "Right"):
            key(f"{s}LowerArm", f, world_rot(f"{s}LowerArm", X, -25 * (1 - hop)))
        key("UpperTorso", f, world_rot("UpperTorso", X, -5))
        key("Head", f, world_rot("Head", X, -10))
        move(f, (0, 0, crouch(f, 18) if not hop else 0.025 * H))
        if hop:
            crouch(f, 0)
    reset(40)
    move(40, (0, 0, 0))
    actions.append("Cheer")

    new_action("Crouch")
    reset(1)
    move(1, (0, 0, 0))
    for f in (22, 38):
        move(f, (0, 0, crouch(f, 62)))
        key("LowerTorso", f, world_rot("LowerTorso", X, 28))
        key("UpperTorso", f, world_rot("UpperTorso", X, 6))
        key("Head", f, world_rot("Head", X, -22))
        arms_to(f, (0.15, -1, 0.05), (-0.15, -1, 0.05))
    reset(60)
    move(60, (0, 0, 0))
    actions.append("Crouch")

    new_action("Dance")
    for i in range(9):
        f = 1 + i * 8
        sd = 1 if i % 2 == 0 else -1
        key("LowerTorso", f, world_rot("LowerTorso", Y, 7 * sd))
        key("UpperTorso", f, wr("UpperTorso", (Y, -11 * sd), (Z, 6 * sd)))
        key("Head", f, world_rot("Head", Y, 8 * sd))
        hi, lo = ("Left", "Right") if sd > 0 else ("Right", "Left")
        x = 1 if hi == "Left" else -1
        key(f"{hi}UpperArm", f, toward(f"{hi}UpperArm", overhead(0.45 * x)))
        key(f"{hi}LowerArm", f, world_rot(f"{hi}LowerArm", X, -20))
        key(f"{lo}UpperArm", f, world_rot(f"{lo}UpperArm", X, -25))
        key(f"{lo}LowerArm", f, world_rot(f"{lo}LowerArm", X, -85))
        move(f, (0, 0, crouch(f, 14)))
        if i < 8:
            mid = f + 4
            move(mid, (0, 0, crouch(mid, 3)))
    actions.append("Dance")

    new_action("Kick")
    reset(1)
    for f, thigh, knee, lean in ((9, -45, 75, -4), (15, -85, 5, -12), (21, -70, 10, -10), (30, -10, 20, 0)):
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, thigh))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, knee))
        key("LowerTorso", f, world_rot("LowerTorso", X, lean))
        key("UpperTorso", f, world_rot("UpperTorso", X, -lean * 0.5))
        key("LeftUpperArm", f, toward("LeftUpperArm", (0.9, -0.3, -0.3)))
        key("RightUpperArm", f, world_rot("RightUpperArm", X, 25))
    reset(36)
    actions.append("Kick")

    new_action("Hit")
    reset(1)
    move(1, (0, 0, 0))
    for f, k in ((5, 1.0), (12, 0.6), (20, 0.15)):
        key("UpperTorso", f, wr("UpperTorso", (X, -20 * k), (Z, 8 * k)))
        key("LowerTorso", f, world_rot("LowerTorso", X, -6 * k))
        key("Head", f, wr("Head", (X, -18 * k), (Y, 6 * k)))
        arms_to(f, (0.7, 0.2 * k, -0.7), (-0.7, 0.2 * k, -0.7))
        move(f, (0, 0.04 * H * k, 0))
    reset(30)
    move(30, (0, 0, 0))
    actions.append("Hit")

    new_action("Fall")
    reset(1)
    move(1, (0, 0, 0))
    key("UpperTorso", 10, world_rot("UpperTorso", X, -12))
    key("Head", 10, world_rot("Head", X, -10))
    arms_to(10, (0.7, 0.1, -0.7), (-0.7, 0.1, -0.7))
    move(10, (0, 0.03 * H, 0))
    move(22, (0, 0.06 * H, crouch(22, 45)))
    key("Root", 22, world_rot("Root", X, -20))
    key("LowerTorso", 22, world_rot("LowerTorso", X, 10))
    for f in (40, 60):
        crouch(f, 8)
        key("Root", f, world_rot("Root", X, -88))
        key("LowerTorso", f, world_rot("LowerTorso", X, 0))
        key("UpperTorso", f, world_rot("UpperTorso", X, 4))
        key("Head", f, world_rot("Head", X, 12))
        arms_to(f, (0.95, 0, 0.3), (-0.95, 0, 0.3))
        move(f, (0, 0.12 * H, 0.06 * H))
    actions.append("Fall")

    new_action("RangeOfMotion")
    reset(1)
    move(1, (0, 0, 0))
    for f, deg in ((12, 60), (24, -60)):
        key("Head", f, world_rot("Head", Z, deg))
    reset(34)
    for f, deg in ((42, 30), (52, -30)):
        key("Head", f, world_rot("Head", X, deg))
    reset(60)
    arms_to(75, (1, 0, 0), (-1, 0, 0))
    arms_to(90, overhead(0.25), overhead(-0.25))
    reset(100)
    arms_to(115, (0.1, -1, 0.1), (-0.1, -1, 0.1))
    arms_to(124, (0.1, -1, 0.1), (-0.1, -1, 0.1))
    for s in ("Left", "Right"):
        key(f"{s}LowerArm", 115, Quaternion())
        key(f"{s}LowerArm", 124, world_rot(f"{s}LowerArm", X, -100))
    reset(132)
    for s in ("Left", "Right"):
        key(f"{s}LowerArm", 142, world_rot(f"{s}LowerArm", X, -120))
    reset(152)
    key("UpperTorso", 160, world_rot("UpperTorso", Z, 30))
    key("UpperTorso", 168, world_rot("UpperTorso", Z, -30))
    key("UpperTorso", 174, Quaternion())
    key("LowerTorso", 174, Quaternion())
    key("LowerTorso", 182, world_rot("LowerTorso", X, 30))
    reset(190)
    key("LeftUpperLeg", 198, world_rot("LeftUpperLeg", X, -75))
    key("LeftLowerLeg", 198, world_rot("LeftLowerLeg", X, 95))
    reset(206)
    key("RightUpperLeg", 214, world_rot("RightUpperLeg", X, -75))
    key("RightLowerLeg", 214, world_rot("RightLowerLeg", X, 95))
    reset(222)
    key("LeftUpperLeg", 228, world_rot("LeftUpperLeg", Y, -35))
    reset(234)
    key("RightUpperLeg", 238, world_rot("RightUpperLeg", Y, 35))
    reset(244)
    actions.append("RangeOfMotion")
    pose_frames = [("Wave", 20), ("Cheer", 6), ("Jump", 16), ("Crouch", 22), ("Run", 6), ("Attack", 14)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 0.0
