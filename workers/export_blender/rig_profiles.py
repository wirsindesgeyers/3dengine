"""Engine-specific skeleton bone naming & weight profile mappings.

Pure Python stdlib so both `workers/export_blender/export.py` (inside Blender)
and backend unit tests can share the exact mapping table.
"""

from __future__ import annotations

EXPORT_TO_PROFILE: dict[str, str] = {
    "roblox": "roblox",
    "godot": "godot",
    "fbx_lod": "unity",
    "unreal": "unreal",
}

# Normalize Blender/Mixamo/Godot/Unity/Unreal names -> canonical internal names
_TO_CANON_HUMANOID: dict[str, str] = {
    "root": "Root",
    "humanoidrootpart": "Root",
    "humanoidrootnode": "Root",
    "hips": "LowerTorso",
    "pelvis": "LowerTorso",
    "lowertorso": "LowerTorso",
    "spine": "UpperTorso",
    "spine_01": "UpperTorso",
    "chest": "UpperTorso",
    "uppertorso": "UpperTorso",
    "neck": "Head",
    "neck_01": "Head",
    "head": "Head",
    "upper_arm.l": "LeftUpperArm",
    "upperarm.l": "LeftUpperArm",
    "upperarm_l": "LeftUpperArm",
    "leftarm": "LeftUpperArm",
    "leftupperarm": "LeftUpperArm",
    "forearm.l": "LeftLowerArm",
    "lowerarm.l": "LeftLowerArm",
    "lowerarm_l": "LeftLowerArm",
    "leftforearm": "LeftLowerArm",
    "leftlowerarm": "LeftLowerArm",
    "hand.l": "LeftHand",
    "hand_l": "LeftHand",
    "lefthand": "LeftHand",
    "upper_arm.r": "RightUpperArm",
    "upperarm.r": "RightUpperArm",
    "upperarm_r": "RightUpperArm",
    "rightarm": "RightUpperArm",
    "rightupperarm": "RightUpperArm",
    "forearm.r": "RightLowerArm",
    "lowerarm.r": "RightLowerArm",
    "lowerarm_r": "RightLowerArm",
    "rightforearm": "RightLowerArm",
    "rightlowerarm": "RightLowerArm",
    "hand.r": "RightHand",
    "hand_r": "RightHand",
    "righthand": "RightHand",
    "thigh.l": "LeftUpperLeg",
    "upper_leg.l": "LeftUpperLeg",
    "thigh_l": "LeftUpperLeg",
    "leftupleg": "LeftUpperLeg",
    "leftupperleg": "LeftUpperLeg",
    "shin.l": "LeftLowerLeg",
    "lower_leg.l": "LeftLowerLeg",
    "calf_l": "LeftLowerLeg",
    "leftleg": "LeftLowerLeg",
    "leftlowerleg": "LeftLowerLeg",
    "foot.l": "LeftFoot",
    "foot_l": "LeftFoot",
    "leftfoot": "LeftFoot",
    "thigh.r": "RightUpperLeg",
    "upper_leg.r": "RightUpperLeg",
    "thigh_r": "RightUpperLeg",
    "rightupleg": "RightUpperLeg",
    "rightupperleg": "RightUpperLeg",
    "shin.r": "RightLowerLeg",
    "lower_leg.r": "RightLowerLeg",
    "calf_r": "RightLowerLeg",
    "rightleg": "RightLowerLeg",
    "rightlowerleg": "RightLowerLeg",
    "foot.r": "RightFoot",
    "foot_r": "RightFoot",
    "rightfoot": "RightFoot",
}

HUMANOID_PROFILES: dict[str, dict[str, str]] = {
    # Roblox Studio R15 Skinned Mesh
    "roblox": {
        "Root": "Root",
        "LowerTorso": "LowerTorso",
        "UpperTorso": "UpperTorso",
        "Head": "Head",
        "LeftUpperArm": "LeftUpperArm",
        "LeftLowerArm": "LeftLowerArm",
        "LeftHand": "LeftHand",
        "RightUpperArm": "RightUpperArm",
        "RightLowerArm": "RightLowerArm",
        "RightHand": "RightHand",
        "LeftUpperLeg": "LeftUpperLeg",
        "LeftLowerLeg": "LeftLowerLeg",
        "LeftFoot": "LeftFoot",
        "RightUpperLeg": "RightUpperLeg",
        "RightLowerLeg": "RightLowerLeg",
        "RightFoot": "RightFoot",
    },
    # Godot 4 SkeletonProfileHumanoid & Unity Humanoid Avatar auto-mapping
    "godot": {
        "Root": "Root",
        "LowerTorso": "Hips",
        "UpperTorso": "Spine",
        "Head": "Head",
        "LeftUpperArm": "LeftUpperArm",
        "LeftLowerArm": "LeftLowerArm",
        "LeftHand": "LeftHand",
        "RightUpperArm": "RightUpperArm",
        "RightLowerArm": "RightLowerArm",
        "RightHand": "RightHand",
        "LeftUpperLeg": "LeftUpperLeg",
        "LeftLowerLeg": "LeftLowerLeg",
        "LeftFoot": "LeftFoot",
        "RightUpperLeg": "RightUpperLeg",
        "RightLowerLeg": "RightLowerLeg",
        "RightFoot": "RightFoot",
    },
    # Unreal Engine 4/5 Mannequin IK Retargeter names
    "unreal": {
        "Root": "root",
        "LowerTorso": "pelvis",
        "UpperTorso": "spine_01",
        "Head": "head",
        "LeftUpperArm": "upperarm_l",
        "LeftLowerArm": "lowerarm_l",
        "LeftHand": "hand_l",
        "RightUpperArm": "upperarm_r",
        "RightLowerArm": "lowerarm_r",
        "RightHand": "hand_r",
        "LeftUpperLeg": "thigh_l",
        "LeftLowerLeg": "calf_l",
        "LeftFoot": "foot_l",
        "RightUpperLeg": "thigh_r",
        "RightLowerLeg": "calf_r",
        "RightFoot": "foot_r",
    },
}
HUMANOID_PROFILES["unity"] = HUMANOID_PROFILES["godot"]

# Creature (bird / quadruped) bone mapping for Unreal Engine snake_case conventions.
CREATURE_UNREAL_MAP: dict[str, str] = {
    "Root": "root",
    "Pelvis": "pelvis",
    "Spine": "spine_01",
    "Chest": "spine_02",
    "Neck": "neck_01",
    "Head": "head",
    "Tail": "tail_01",
    "TailBase": "tail_01",
    "TailTip": "tail_02",
    "LeftWing": "wing_l",
    "RightWing": "wing_r",
    "LeftUpperLeg": "thigh_l",
    "LeftLowerLeg": "calf_l",
    "LeftFoot": "foot_l",
    "RightUpperLeg": "thigh_r",
    "RightLowerLeg": "calf_r",
    "RightFoot": "foot_r",
    "FrontLUpperLeg": "front_thigh_l",
    "FrontLLowerLeg": "front_calf_l",
    "FrontLFoot": "front_foot_l",
    "FrontRUpperLeg": "front_thigh_r",
    "FrontRLowerLeg": "front_calf_r",
    "FrontRFoot": "front_foot_r",
    "BackLUpperLeg": "back_thigh_l",
    "BackLLowerLeg": "back_calf_l",
    "BackLFoot": "back_foot_l",
    "BackRUpperLeg": "back_thigh_r",
    "BackRLowerLeg": "back_calf_r",
    "BackRFoot": "back_foot_r",
}


def is_humanoid_skeleton(bone_names: set[str] | list[str] | tuple[str, ...]) -> bool:
    """Detect whether a bone set is humanoid vs bird/quadruped creature."""
    low = {b.lower() for b in bone_names}
    if any(k in low for k in ("leftwing", "rightwing", "tailbase", "frontlupperleg", "backlupperleg", "wing_l", "wing_r")):
        return False
    return bool(low & {"lowertorso", "uppertorso", "hips", "upper_arm.l", "upperarm_l", "leftupperarm", "leftarm"})


def remap_skeleton(bone_names: list[str], profile: str) -> dict[str, str]:
    """Return {old_bone_name: new_bone_name} for `profile` ('roblox'|'godot'|'unity'|'unreal'|'keep')."""
    if profile not in HUMANOID_PROFILES:
        return {}
    hum = is_humanoid_skeleton(bone_names)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for orig in bone_names:
        if hum:
            canon = _TO_CANON_HUMANOID.get(orig.strip().lower().removeprefix("mixamorig:"))
            new_name = HUMANOID_PROFILES[profile].get(canon or "", orig)
        elif profile == "unreal":
            if orig.startswith("Body") and orig[4:].isdigit():  # serpent spine: Body01 (neck) .. BodyNN (tail)
                new_name = f"spine_{orig[4:]}"
            else:
                new_name = CREATURE_UNREAL_MAP.get(orig, orig.lower())
        else:
            new_name = orig
        if new_name != orig and new_name not in used:
            mapping[orig] = new_name
            used.add(new_name)
        else:
            used.add(orig)
    return mapping
