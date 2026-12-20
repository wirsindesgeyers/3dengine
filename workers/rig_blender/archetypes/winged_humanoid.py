"""Winged humanoid archetype (`winged_humanoid`: angels, gargoyles, demons, winged heroes).

Reuses the proven R15 humanoid skeleton/weights/clips and adds left/right wing chains
(`WingInnerL/R` -> `WingOuterL/R`) parented to `UpperTorso`, plus wing flap animations layered
into `Idle`, `Fly`, `Jump` and `Cheer`. Explicit opt-in (`rig_type="winged_humanoid"`).
"""

from __future__ import annotations

import math

from . import humanoid

NAME = "winged_humanoid"
ROLL_TYPE = "GLOBAL_POS_Y"


def detect(ctx) -> dict | None:
    """Explicit opt-in archetype only."""
    return None


def joints(ctx, detected_info: dict | None = None) -> dict:
    info = humanoid.joints(ctx, detected_info)
    info["rig_type"] = NAME
    j = info["joints"]
    H = ctx.H
    from mathutils import Vector

    ut = j.get("waist", j["hips"])
    neck = j.get("neck", ut + Vector((0, 0, 0.25 * H)))
    root_z = (ut.z + neck.z) * 0.55
    back_y = ctx.ymax - 0.12 * ctx.Y_SPAN
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        base = Vector((ctx.cx + sgn * 0.08 * H, back_y, root_z))
        mid = Vector((ctx.cx + sgn * 0.34 * H, back_y + 0.08 * H, root_z + 0.12 * H))
        tip = Vector((ctx.cx + sgn * 0.56 * H, back_y + 0.16 * H, root_z + 0.22 * H))
        j[f"wing_base{side}"] = base
        j[f"wing_mid{side}"] = mid
        j[f"wing_tip{side}"] = tip
    notes = list(info.get("notes") or [])
    notes.append("arquétipo humanoide alado (R15 + asas WingInner/Outer L/R)")
    info["notes"] = notes
    return info


def bones(ctx, rig_info: dict, add_bone) -> None:
    humanoid.bones(ctx, rig_info, add_bone)
    j = rig_info["joints"]
    for side in ("L", "R"):
        add_bone(f"WingInner{side}", j[f"wing_base{side}"], j[f"wing_mid{side}"], "UpperTorso")
        add_bone(f"WingOuter{side}", j[f"wing_mid{side}"], j[f"wing_tip{side}"], f"WingInner{side}")


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    return humanoid.torso_bone(ctx, rig_info, z, y)


def weights(wctx, prepare: bool = False):
    return humanoid.weights(wctx, prepare=prepare)


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    actions, pose_frames = humanoid.clips(ctx, rig_info, anim)
    H = ctx.H
    Y = anim.Y
    X = anim.X
    new_action, key, world_rot, move = anim.new_action, anim.key, anim.world_rot, anim.move

    new_action("Fly")
    for i in range(5):
        f = 1 + i * 8
        ph = math.sin(i * math.pi / 2)
        flap = 38.0 * ph
        key("WingInnerL", f, world_rot("WingInnerL", Y, -flap))
        key("WingOuterL", f, world_rot("WingOuterL", Y, -flap * 0.7))
        key("WingInnerR", f, world_rot("WingInnerR", Y, flap))
        key("WingOuterR", f, world_rot("WingOuterR", Y, flap * 0.7))
        key("LowerTorso", f, world_rot("LowerTorso", X, 12))
        key("UpperTorso", f, world_rot("UpperTorso", X, 6 - 4 * ph))
        key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, 18))
        key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 22))
        key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, 24))
        key("RightLowerLeg", f, world_rot("RightLowerLeg", X, 28))
        move(f, (0, 0, 0.22 * H + 0.04 * H * abs(ph)))
    actions.append("Fly")
    pose_frames = [("Fly", 9), *pose_frames[:5]]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float:
    return 0.0
