"""Floating entity archetype (`floating`: ghosts, drones, wisps, lanterns, hovering spirits).

Builds a clean vertical 4-bone spine (`Root` -> `Tail` -> `Core` -> `Head`) with smooth vertical
falloff weights and game-ready hovering clips (`Idle`, `Hover`, `Bob`, `Sway`, `Attack`, `Hit`,
`Fall`, `LookAround`). Selected explicitly via `rig_type="floating"` so it never hijacks bipeds.
"""

from __future__ import annotations

import math

import numpy as np

from rig_weights import voxel_heat_weights

NAME = "floating"
ROLL_TYPE = "GLOBAL_POS_Y"


def detect(ctx) -> dict | None:
    """Explicit opt-in archetype only (auto-detection never forces floating over humanoid/quadruped)."""
    return None


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    H, zmin, cx, cy = ctx.H, ctx.zmin, ctx.cx, ctx.cy
    return {
        "rig_type": NAME,
        "detected": True,
        "notes": ["arquétipo flutuante (Core + Head + Tail)"],
        "joints": {
            "root": Vector((cx, cy, zmin)),
            "tail": Vector((cx, cy, zmin + 0.14 * H)),
            "core": Vector((cx, cy, zmin + 0.48 * H)),
            "head_base": Vector((cx, cy, zmin + 0.72 * H)),
            "head_top": Vector((cx, cy, zmin + 0.96 * H)),
        },
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    j = rig_info["joints"]
    add_bone("Root", j["root"], j["tail"], None)
    add_bone("Tail", j["tail"], j["core"], "Root")
    add_bone("Core", j["core"], j["head_base"], "Tail")
    add_bone("Head", j["head_base"], j["head_top"], "Core")


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    return "Core"


def weights(wctx, prepare: bool = False):
    if prepare:
        return None
    ok, missing = voxel_heat_weights(wctx)
    if not ok:
        # Clean vertical gradient fallback guarantees smooth ghost/drone deformation without tears.
        z = wctx.V[:, 2]
        z0, h = float(z.min()), max(float(z.max() - z.min()), 1e-6)
        t = np.clip((z - z0) / h, 0.0, 1.0)
        names = [b.name for b in wctx.arm_data.bones]
        idx = {n: i for i, n in enumerate(names)}
        w = np.zeros((wctx.nv, len(names)), dtype=np.float32)
        if "Tail" in idx:
            w[:, idx["Tail"]] = np.clip(1.0 - t / 0.45, 0.0, 1.0)
        if "Core" in idx:
            w[:, idx["Core"]] = np.clip(1.0 - np.abs(t - 0.55) / 0.45, 0.0, 1.0)
        if "Head" in idx:
            w[:, idx["Head"]] = np.clip((t - 0.55) / 0.35, 0.0, 1.0)
        s = w.sum(axis=1, keepdims=True)
        w = np.where(s > 1e-6, w / np.maximum(s, 1e-6), 0.0)
        if "Core" in idx:
            empty = s[:, 0] <= 1e-6
            w[empty, idx["Core"]] = 1.0
        wctx.W[:] = w
        wctx.write_weights(np.arange(wctx.nv), w)
        return True, 0
    return ok, missing


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    H = ctx.H
    X, Y, Z = anim.X, anim.Y, anim.Z
    new_action, key, wr, world_rot, move, reset = (
        anim.new_action, anim.key, anim.wr, anim.world_rot, anim.move, anim.reset,
    )
    actions: list[str] = []

    new_action("Idle")
    for i in range(5):
        f = 1 + i * 15
        ph = math.sin(i * math.pi / 2)
        move(f, (0, 0, 0.05 * H * ph))
        key("Core", f, world_rot("Core", X, 4 * ph))
        key("Tail", f, world_rot("Tail", X, -8 * ph))
        key("Head", f, world_rot("Head", Z, 5 * ph))
    actions.append("Idle")

    new_action("Hover")
    for i in range(5):
        f = 1 + i * 10
        ph = math.sin(i * math.pi / 2)
        move(f, (0.04 * H * ph, 0, 0.07 * H * abs(ph)))
        key("Core", f, wr("Core", (X, 10), (Y, 6 * ph)))
        key("Tail", f, wr("Tail", (X, -14), (Y, -10 * ph)))
        key("Head", f, world_rot("Head", X, -6))
    actions.append("Hover")

    new_action("Sway")
    for i in range(5):
        f = 1 + i * 12
        ph = math.sin(i * math.pi / 2)
        move(f, (0.06 * H * ph, 0, 0.02 * H * (1 - abs(ph))))
        key("Core", f, world_rot("Core", Y, -12 * ph))
        key("Tail", f, world_rot("Tail", Y, 16 * ph))
        key("Head", f, world_rot("Head", Y, 8 * ph))
    actions.append("Sway")

    new_action("Attack")
    reset(1)
    move(10, (0, 0.08 * H, 0.04 * H))
    key("Core", 10, world_rot("Core", X, -18))
    key("Head", 10, world_rot("Head", X, -10))
    move(17, (0, -0.18 * H, 0.02 * H))
    key("Core", 17, world_rot("Core", X, 28))
    key("Tail", 17, world_rot("Tail", X, -24))
    reset(30)
    actions.append("Attack")

    new_action("Hit")
    reset(1)
    move(6, (0, 0.14 * H, 0.05 * H))
    key("Core", 6, wr("Core", (X, -24), (Z, 10)))
    key("Head", 6, world_rot("Head", X, -18))
    reset(26)
    actions.append("Hit")

    new_action("Fall")
    reset(1)
    move(12, (0, 0.05 * H, -0.06 * H))
    key("Core", 12, world_rot("Core", X, -35))
    for f in (28, 44):
        move(f, (0, 0.1 * H, -0.22 * H))
        key("Root", f, world_rot("Root", X, -85))
        key("Core", f, world_rot("Core", X, 5))
    actions.append("Fall")

    new_action("LookAround")
    reset(1)
    for f, deg in ((15, 45), (30, 45), (50, -45), (65, -45), (80, 0)):
        key("Head", f, world_rot("Head", Z, deg))
        key("Core", f, world_rot("Core", Z, deg * 0.25))
    reset(90)
    actions.append("LookAround")

    pose_frames = [("Idle", 16), ("Hover", 11), ("Attack", 17), ("Sway", 13)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 0.0
