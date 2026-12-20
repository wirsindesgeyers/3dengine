"""Arachnid / 8-legged creature archetype (`arachnid`: spiders, scorpions, mechanical walkers).

Builds a central `Root` -> `Body` -> `Abdomen` / `Head` spine with 4 pairs of 2-bone legs
(`Leg1..4` L/R, upper + lower), voxel heat weights (with radial nearest-bone fallback), and
alternating tripod-like game clips (`Idle`, `Walk`, `Run`, `Attack`, `Hit`, `Fall`, `LookAround`).
Explicit opt-in (`rig_type="arachnid"`).
"""

from __future__ import annotations

import math

import numpy as np

from rig_weights import voxel_heat_weights

NAME = "arachnid"
ROLL_TYPE = "GLOBAL_POS_Z"


def detect(ctx) -> dict | None:
    """Explicit opt-in archetype only."""
    return None


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    H, zmin, cx = ctx.H, ctx.zmin, ctx.cx
    cy = 0.5 * (ctx.ymin + ctx.ymax)
    rx = max(0.28 * ctx.X_SPAN, 0.25 * H)
    ry = max(0.26 * ctx.Y_SPAN, 0.20 * H)
    body_z = zmin + 0.45 * H
    j: dict[str, Vector] = {
        "root": Vector((cx, cy, zmin)),
        "body": Vector((cx, cy, body_z)),
        "head": Vector((cx, cy - 0.28 * ry, body_z + 0.05 * H)),
        "abdomen": Vector((cx, cy + 0.55 * ry, body_z + 0.08 * H)),
    }
    # 4 pairs of legs distributed front-to-back along Y
    y_fracs = (-0.52, -0.18, 0.16, 0.50)
    for k, yf in enumerate(y_fracs, 1):
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            hip = Vector((cx + sgn * 0.22 * rx, cy + yf * 0.45 * ry, body_z))
            knee = Vector((cx + sgn * 0.68 * rx, cy + yf * 0.85 * ry, zmin + 0.68 * H))
            foot = Vector((cx + sgn * 0.98 * rx, cy + yf * 1.05 * ry, zmin + 0.02 * H))
            j[f"leg{k}_hip{side}"] = hip
            j[f"leg{k}_knee{side}"] = knee
            j[f"leg{k}_foot{side}"] = foot
    return {
        "rig_type": NAME,
        "detected": True,
        "notes": ["arquétipo aracnídeo (8 patas, 2 segmentos por pata)"],
        "joints": j,
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    j = rig_info["joints"]
    add_bone("Root", j["root"], j["body"], None)
    add_bone("Body", j["body"], j["head"], "Root")
    add_bone("Abdomen", j["body"], j["abdomen"], "Body")
    for k in range(1, 5):
        for side in ("L", "R"):
            add_bone(f"Leg{k}Upper{side}", j[f"leg{k}_hip{side}"], j[f"leg{k}_knee{side}"], "Body")
            add_bone(f"Leg{k}Lower{side}", j[f"leg{k}_knee{side}"], j[f"leg{k}_foot{side}"], f"Leg{k}Upper{side}")


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    return "Body"


def weights(wctx, prepare: bool = False):
    if prepare:
        return None
    ok = voxel_heat_weights(wctx)
    if not ok:
        # Nearest bone segment distance fallback keeps thin spider legs crisp.
        names = [b.name for b in wctx.arm_data.bones]
        seg_a = np.array([b.head_local[:] for b in wctx.arm_data.bones], dtype=np.float32)
        seg_b = np.array([b.tail_local[:] for b in wctx.arm_data.bones], dtype=np.float32)
        ab = seg_b - seg_a
        ab_len2 = np.maximum((ab * ab).sum(axis=1), 1e-8)
        w = np.zeros((wctx.nv, len(names)), dtype=np.float32)
        for vi, p in enumerate(wctx.V):
            t = np.clip(((p[None, :] - seg_a) * ab).sum(axis=1) / ab_len2, 0.0, 1.0)
            proj = seg_a + t[:, None] * ab
            d2 = ((proj - p[None, :]) ** 2).sum(axis=1)
            inv = 1.0 / np.maximum(d2, 1e-5) ** 2
            top = np.argsort(inv)[-2:]
            vals = inv[top]
            vals /= max(float(vals.sum()), 1e-8)
            w[vi, top] = vals
        wctx.W[:] = w
        wctx.write_weights(np.arange(wctx.nv), w)
    return None


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    H = ctx.H
    X, Y, Z = anim.X, anim.Y, anim.Z
    new_action, key, world_rot, move, reset = (
        anim.new_action, anim.key, anim.world_rot, anim.move, anim.reset,
    )
    actions: list[str] = []

    new_action("Idle")
    for i in range(5):
        f = 1 + i * 12
        ph = math.sin(i * math.pi / 2)
        move(f, (0, 0, 0.025 * H * ph))
        key("Abdomen", f, world_rot("Abdomen", X, 4 * ph))
        for k in range(1, 5):
            for side in ("L", "R"):
                key(f"Leg{k}Upper{side}", f, world_rot(f"Leg{k}Upper{side}", Y, 3 * ph * (1 if side == "L" else -1)))
    actions.append("Idle")

    for cname, step_f, amp in (("Walk", 6, 18.0), ("Run", 4, 28.0)):
        new_action(cname)
        for i in range(5):
            f = 1 + i * step_f
            ph = math.sin(i * math.pi / 2)
            move(f, (0, 0, 0.02 * H * abs(ph)))
            key("Abdomen", f, world_rot("Abdomen", Z, 4 * ph))
            for k in range(1, 5):
                for side, sgn in (("L", 1.0), ("R", -1.0)):
                    alt = 1.0 if ((k + (0 if side == "L" else 1)) % 2 == 0) else -1.0
                    key(f"Leg{k}Upper{side}", f, world_rot(f"Leg{k}Upper{side}", Z, amp * ph * alt))
                    key(f"Leg{k}Lower{side}", f, world_rot(f"Leg{k}Lower{side}", Y, 10 * max(0.0, ph * alt) * sgn))
        actions.append(cname)

    new_action("Attack")
    reset(1)
    move(8, (0, 0.05 * H, 0.06 * H))
    key("Body", 8, world_rot("Body", X, -18))
    for side in ("L", "R"):
        key(f"Leg1Upper{side}", 8, world_rot(f"Leg1Upper{side}", X, -38))
    move(15, (0, -0.08 * H, 0.0))
    key("Body", 15, world_rot("Body", X, 16))
    for side in ("L", "R"):
        key(f"Leg1Upper{side}", 15, world_rot(f"Leg1Upper{side}", X, 14))
    reset(26)
    actions.append("Attack")

    new_action("Hit")
    reset(1)
    move(6, (0, 0.08 * H, 0.02 * H))
    key("Body", 6, world_rot("Body", X, -16))
    reset(22)
    actions.append("Hit")

    new_action("Fall")
    reset(1)
    for f in (18, 36):
        move(f, (0, 0, -0.1 * H))
        key("Root", f, world_rot("Root", X, -165))
        for k in range(1, 5):
            for side, sgn in (("L", 1.0), ("R", -1.0)):
                key(f"Leg{k}Upper{side}", f, world_rot(f"Leg{k}Upper{side}", Y, -25 * sgn))
    actions.append("Fall")

    new_action("LookAround")
    reset(1)
    for f, deg in ((14, 24), (30, 24), (50, -24), (66, -24), (80, 0)):
        key("Body", f, world_rot("Body", Z, deg))
        key("Abdomen", f, world_rot("Abdomen", Z, -deg * 0.6))
    reset(88)
    actions.append("LookAround")

    pose_frames = [("Idle", 13), ("Walk", 7), ("Attack", 8), ("Run", 5)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 0.0
