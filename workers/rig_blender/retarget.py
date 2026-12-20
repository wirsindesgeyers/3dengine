"""Retarget an external BVH or Mixamo FBX animation onto a 3dengine rigged GLB (Blender headless).

    blender -b --factory-startup --python retarget.py -- <target.glb> <anim.bvh|fbx> <out.glb> <clip_name>

Maps common Mixamo / BVH / Unity / Godot bone names to R15 humanoid names (`Root`, `LowerTorso`,
`UpperTorso`, `Head`, `Left/Right + UpperArm/LowerArm/Hand/UpperLeg/LowerLeg/Foot`), bakes the
motion onto the target armature as a new NLA track (with hip translation scaled by hip height),
removes the source armature/meshes, and writes a clean GLB keeping every existing clip and socket.
Prints `RETARGET_OK {json}`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1 :]
target_glb, anim_path, out_glb, clip_name = args[0], args[1], args[2], args[3]
clip_name = re.sub(r"[^A-Za-z0-9_ -]+", "_", clip_name).strip() or Path(anim_path).stem


def norm(name: str) -> str:
    n = name.split(":")[-1].strip().lower()
    for pfx in ("mixamorig", "bip01", "bip001", "valvebiped", "def-", "bone_"):
        if n.startswith(pfx):
            n = n[len(pfx) :]
    return re.sub(r"[\s._-]+", "", n)


# Canonical alias sets for R15 humanoid target bones.
R15_ALIASES: dict[str, tuple[str, ...]] = {
    "LowerTorso": ("hips", "pelvis", "lowertorso", "cog"),
    "UpperTorso": ("spine2", "spine1", "spine", "chest", "uppertorso", "torso"),
    "Head": ("head",),
    "LeftUpperArm": ("leftarm", "leftupperarm", "upperarml", "lupperarm", "larm", "leftshoulderarm"),
    "LeftLowerArm": ("leftforearm", "leftlowerarm", "lowerarml", "llowerarm", "lforearm", "leftelbow"),
    "LeftHand": ("lefthand", "handl", "lhand", "leftwrist"),
    "RightUpperArm": ("rightarm", "rightupperarm", "upperarmr", "rupperarm", "rarm", "rightshoulderarm"),
    "RightLowerArm": ("rightforearm", "rightlowerarm", "lowerarmr", "rlowerarm", "rforearm", "rightelbow"),
    "RightHand": ("righthand", "handr", "rhand", "rightwrist"),
    "LeftUpperLeg": ("leftupleg", "leftupperleg", "leftthigh", "thighl", "lthigh", "lupleg"),
    "LeftLowerLeg": ("leftleg", "leftlowerleg", "leftshin", "leftcalf", "calfl", "lcalf", "lleg", "shinl"),
    "LeftFoot": ("leftfoot", "footl", "lfoot", "leftankle"),
    "RightUpperLeg": ("rightupleg", "rightupperleg", "rightthigh", "thighr", "rthigh", "rupleg"),
    "RightLowerLeg": ("rightleg", "rightlowerleg", "rightshin", "rightcalf", "calfr", "rcalf", "rleg", "shinr"),
    "RightFoot": ("rightfoot", "footr", "rfoot", "rightankle"),
}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
bpy.ops.import_scene.gltf(filepath=target_glb)
target_objs = set(bpy.data.objects)
target_arm = next((o for o in target_objs if o.type == "ARMATURE"), None)
if target_arm is None:
    raise SystemExit("RETARGET_ERR: target GLB has no armature")

ext = Path(anim_path).suffix.lower()
if ext == ".bvh":
    bpy.ops.import_anim.bvh(filepath=anim_path)
elif ext in (".fbx",):
    bpy.ops.import_scene.fbx(filepath=anim_path)
else:
    raise SystemExit(f"RETARGET_ERR: unsupported animation format '{ext}' (use .bvh or .fbx)")

src_objs = [o for o in bpy.data.objects if o not in target_objs]
src_arm = next((o for o in src_objs if o.type == "ARMATURE"), None)
if src_arm is None:
    raise SystemExit("RETARGET_ERR: animation file has no armature")

src_action = src_arm.animation_data.action if src_arm.animation_data else None
if src_action is None:
    raise SystemExit("RETARGET_ERR: animation file has no keyframes/action")

# Build normalized bone map from source armature
src_by_norm = {norm(b.name): b.name for b in src_arm.data.bones}
mapping: dict[str, str] = {}
for tgt_bone, aliases in R15_ALIASES.items():
    if tgt_bone not in target_arm.data.bones:
        continue
    # Direct normalized match first
    t_norm = norm(tgt_bone)
    if t_norm in src_by_norm:
        mapping[tgt_bone] = src_by_norm[t_norm]
        continue
    for a in aliases:
        if a in src_by_norm:
            mapping[tgt_bone] = src_by_norm[a]
            break

if len(mapping) < 4:
    raise SystemExit(f"RETARGET_ERR: too few matching bones ({len(mapping)}): {mapping}")

f0 = int(round(src_action.frame_range[0]))
f1 = int(round(src_action.frame_range[1]))
if f1 <= f0:
    f1 = f0 + 1

# Match vertical scale based on hip height when both have a hips/LowerTorso bone.
tgt_hip = "LowerTorso" if "LowerTorso" in mapping else next(iter(mapping))
src_hip = mapping[tgt_hip]
tgt_hip_z = abs((target_arm.matrix_world @ target_arm.data.bones[tgt_hip].head_local).z)
src_hip_z = abs((src_arm.matrix_world @ src_arm.data.bones[src_hip].head_local).z)
hip_scale = (tgt_hip_z / src_hip_z) if src_hip_z > 1e-4 else 1.0
src_arm.scale = (src_arm.scale.x * hip_scale, src_arm.scale.y * hip_scale, src_arm.scale.z * hip_scale)
bpy.context.view_layer.update()

# Attach Copy Rotation constraints on target pose bones + Copy Location on hips.
bpy.ops.object.select_all(action="DESELECT")
target_arm.select_set(True)
bpy.context.view_layer.objects.active = target_arm
bpy.ops.object.mode_set(mode="POSE")
for pb in target_arm.pose.bones:
    pb.bone.select = pb.name in mapping
    if pb.name in mapping:
        c = pb.constraints.new("COPY_ROTATION")
        c.name = "_retarget_rot"
        c.target = src_arm
        c.subtarget = mapping[pb.name]
        c.owner_space = "WORLD"
        c.target_space = "WORLD"
        c.mix_mode = "REPLACE"
        if pb.name == "LowerTorso":
            cl = pb.constraints.new("COPY_LOCATION")
            cl.name = "_retarget_loc"
            cl.target = src_arm
            cl.subtarget = mapping[pb.name]
            cl.owner_space = "WORLD"
            cl.target_space = "WORLD"

bpy.ops.nla.bake(
    frame_start=f0,
    frame_end=f1,
    only_selected=True,
    visual_keying=True,
    clear_constraints=True,
    use_current_action=False,
    bake_types={"POSE"},
)
bpy.ops.object.mode_set(mode="OBJECT")

baked = target_arm.animation_data.action
baked.name = clip_name
baked.use_fake_user = True
tr = target_arm.animation_data.nla_tracks.new()
tr.name = clip_name
tr.strips.new(clip_name, 1, baked)
target_arm.animation_data.action = None

# Clean up imported source objects so only the target character + new clip remain.
for o in src_objs:
    if o.name in bpy.data.objects:
        bpy.data.objects.remove(o, do_unlink=True)

bpy.ops.object.select_all(action="SELECT")
Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format="GLB",
    export_yup=True,
    export_skins=True,
    export_animations=True,
    export_animation_mode="NLA_TRACKS",
    export_force_sampling=True,
    export_def_bones=False,
)
print(
    "RETARGET_OK "
    + json.dumps({
        "clip": clip_name,
        "frames": int(f1 - f0 + 1),
        "mapped_bones": len(mapping),
        "hip_scale": round(float(hip_scale), 4),
        "mapping": mapping,
    }),
    flush=True,
)
