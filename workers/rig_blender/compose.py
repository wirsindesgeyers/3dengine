"""Compile an agent-authored keyframe choreography recipe onto a rigged GLB (Blender headless).

    blender -b --factory-startup --python compose.py -- <in.glb> <recipe.json> <out.glb>

recipe.json:
    {
      "name": "Throw",
      "loop": false,
      "fps": 30,
      "keyframes": [
        {"frame": 1, "bones": {"UpperTorso": {"z": -12}, "RightUpperArm": {"x": 30}}, "root_move": [0, 0, 0]},
        {"frame": 12, "bones": {"UpperTorso": {"z": 18}, "RightUpperArm": {"x": -115}}, "root_move": [0, -0.04, 0]},
        {"frame": 26, "bones": {}, "root_move": [0, 0, 0]}
      ]
    }

Adds the compiled animation as a new NLA track keeping every existing clip and socket intact.
Measures foot contact (penetration & slide) when the character has feet, and prints:
`COMPOSE_OK {json}`.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

args = sys.argv[sys.argv.index("--") + 1 :]
in_glb, recipe_path, out_glb = args[0], args[1], args[2]
recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))

clip_name = re.sub(r"[^A-Za-z0-9_ -]+", "_", str(recipe.get("name") or "CustomClip")).strip() or "CustomClip"
keyframes = recipe.get("keyframes") or []
if not keyframes:
    raise SystemExit("COMPOSE_ERR: recipe.keyframes must be a non-empty list")
fps = int(recipe.get("fps") or 30)
is_loop = bool(recipe.get("loop", False))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = fps
bpy.ops.import_scene.gltf(filepath=in_glb)

rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if rig is None:
    raise SystemExit("COMPOSE_ERR: target GLB has no armature")

# Measure height for root_move sanity and foot-contact check
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
zmin, zmax = 0.0, 1.0
if meshes:
    zs = [(o.matrix_world @ Vector(c)).z for o in meshes for c in o.bound_box]
    zmin, zmax = min(zs), max(zs)
H = max(zmax - zmin, 1e-4)

bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="POSE")
for pb in rig.pose.bones:
    pb.rotation_mode = "QUATERNION"

rig.animation_data_create()
# Ensure existing action (if any) stays on its NLA track
act = bpy.data.actions.new(clip_name)
act.use_fake_user = True
rig.animation_data.action = act

# Detect resting upper-arm neutral direction if the model is in T/A-pose
neutral_q = {}
for name in ("LeftUpperArm", "RightUpperArm"):
    if name not in rig.data.bones:
        continue
    b = rig.data.bones[name]
    cur = (b.tail_local - b.head_local).normalized()
    if abs(cur.x) > 0.45:
        target = Vector((0.12 if "Left" in name else -0.12, 0.0, -1.0)).normalized()
        neutral_q[name] = cur.rotation_difference(target)

pp_cache = {}


def parent_neutral(bone):
    if bone.name in pp_cache:
        return pp_cache[bone.name]
    from mathutils import Quaternion

    q = Quaternion() if bone.parent is None else neutral_q.get(bone.parent.name, Quaternion()) @ parent_neutral(bone.parent)
    pp_cache[bone.name] = q
    return q


def world_to_local_quat(bname: str, deg_x: float, deg_y: float, deg_z: float):
    from mathutils import Quaternion

    rest = rig.data.bones[bname].matrix_local.to_quaternion()
    pp = parent_neutral(rig.data.bones[bname])
    n = neutral_q.get(bname, Quaternion())
    wq = Euler((math.radians(deg_x), math.radians(deg_y), math.radians(deg_z)), "XYZ").to_quaternion()
    return rest.inverted() @ pp.inverted() @ wq @ n @ pp @ rest


keyframes_sorted = sorted(keyframes, key=lambda k: int(k["frame"]))
f_start = int(keyframes_sorted[0]["frame"])
f_end = int(keyframes_sorted[-1]["frame"])

# Collect all referenced bones upfront + always pose detected T/A-pose arms into neutral
all_bones: set[str] = set(neutral_q.keys())
missing_bones: set[str] = set()
for kf in keyframes_sorted:
    for bname in (kf.get("bones") or {}).keys():
        if bname in rig.pose.bones:
            all_bones.add(bname)
        else:
            missing_bones.add(bname)
used_bones = set(all_bones)
prev_quats: dict[str, object] = {}

for kf in keyframes_sorted:
    f = int(kf["frame"])
    bones_spec = kf.get("bones") or {}
    # Key every used bone (plus unreferenced T/A-pose arms) on EVERY keyframe so none stay stuck
    for bname in sorted(all_bones):
        ang = bones_spec.get(bname) or {}
        if isinstance(ang, (list, tuple)):
            dx, dy, dz = (float(ang[i]) if i < len(ang) else 0.0 for i in range(3))
        else:
            dx = float(ang.get("x", 0.0))
            dy = float(ang.get("y", 0.0))
            dz = float(ang.get("z", 0.0))
        q = world_to_local_quat(bname, dx, dy, dz)
        pq = prev_quats.get(bname)
        if pq is not None and pq.dot(q) < 0.0:
            q = -q
        prev_quats[bname] = q.copy()
        pb = rig.pose.bones[bname]
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=f)
    if "root_move" in kf and "Root" in rig.pose.bones:
        rm = kf["root_move"]
        pb_r = rig.pose.bones["Root"]
        # Treat root_move as world-space offset scaled gently in meters
        pb_r.location = (float(rm[0]), float(rm[1]), float(rm[2]))
        pb_r.keyframe_insert("location", frame=f)

# Smooth Bezier interpolation for natural motion
if act.fcurves:
    for fc in act.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"

# Foot contact check on composed clip
foot_contact = None
feet = [b for b in ("LeftFoot", "RightFoot") if b in rig.pose.bones]
if feet and f_end > f_start:
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    step = max(1, (f_end - f_start) // 16)
    worst_pen, worst_slide = 0.0, 0.0
    for b in feet:
        pts = []
        for f in range(f_start, f_end + 1, step):
            scene.frame_set(f)
            deps.update()
            erig = rig.evaluated_get(deps)
            p = erig.matrix_world @ erig.pose.bones[b].head
            pts.append((float(p.x), float(p.y), float(p.z)))
        if pts:
            min_z = min(p[2] for p in pts)
            worst_pen = max(worst_pen, max(0.0, zmin - min_z) / H)
            gb = min_z + 0.03 * H
            prev = None
            for p in pts:
                if p[2] <= gb:
                    if prev is not None:
                        worst_slide = max(worst_slide, math.hypot(p[0] - prev[0], p[1] - prev[1]) / H)
                    prev = p
                else:
                    prev = None
    foot_contact = {
        "floor_penetration_h": round(worst_pen, 4),
        "foot_slide_h": round(worst_slide, 4),
        "ok": worst_pen <= 0.035 and worst_slide <= 0.14,
    }

tr = rig.animation_data.nla_tracks.new()
tr.name = clip_name
strip = tr.strips.new(clip_name, f_start, act)
strip.action_frame_start = f_start
strip.action_frame_end = f_end
rig.animation_data.action = None
bpy.context.scene.frame_start = f_start
bpy.context.scene.frame_end = f_end
bpy.ops.object.mode_set(mode="OBJECT")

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
    "COMPOSE_OK "
    + json.dumps({
        "clip": clip_name,
        "loop": is_loop,
        "fps": fps,
        "frames": int(f_end - f_start + 1),
        "used_bones": sorted(used_bones),
        "missing_bones": sorted(missing_bones),
        "foot_contact": foot_contact,
    }),
    flush=True,
)
