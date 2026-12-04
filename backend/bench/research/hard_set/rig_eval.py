"""Blender: deformation quality and joint placement of a rigged file (artist original or auto-rig).

    blender -b --factory-startup --disable-autoexec -P rig_eval.py -- <file.glb|gltf> [<drop regex>]

Locomotion clips only (idle/walk/run/gallop), so artist and automatic rigs are judged on the same kind
of motion. stretch = worst edge length / rest length; torn = % of edges beyond 1.5x.
Joints are printed in the frame of the rest mesh: centred, divided by the bounding-box diagonal.
"""
import json
import os
import re
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
path, drop = argv[0], argv[1] if len(argv) > 1 else ""
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.abspath(path), merge_vertices=True)
scene = bpy.context.scene
skip = {o.name for c in bpy.data.collections if c.name.startswith("glTF_not_exported") for o in c.all_objects}
rig = next((o for o in scene.objects if o.type == "ARMATURE"), None)
if rig is None:
    print("EVAL " + json.dumps({"error": "no armature"}))
    sys.exit(0)
skip |= {b.custom_shape.name for b in rig.pose.bones if b.custom_shape}
meshes = [o for o in scene.objects if o.type == "MESH" and o.name not in skip and not (drop and re.search(drop, o.name))]


def positions():
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        mw = np.array(ev.matrix_world)
        co = np.array([v.co[:] for v in me.vertices])
        out.append(co @ mw[:3, :3].T + mw[:3, 3])
        ev.to_mesh_clear()
    return out


rig.data.pose_position = "REST"
bpy.context.view_layer.update()
rest = positions()
offsets = np.cumsum([0] + [len(p) for p in rest])
P0 = np.vstack(rest)
E = np.vstack([np.array([e.vertices[:] for e in o.data.edges]) + offsets[i] for i, o in enumerate(meshes)])
L0 = np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1)
E, L0 = E[L0 > 1e-6 * np.ptp(P0)], L0[L0 > 1e-6 * np.ptp(P0)]
lo, hi = P0.min(0), P0.max(0)
center, diag = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
mw = np.array(rig.matrix_world)


def norm_point(v):
    return ((np.array(v) @ mw[:3, :3].T + mw[:3, 3] - center) / diag).round(4).tolist()


joints = {b.name: {"head": norm_point(b.head_local), "tail": norm_point(b.tail_local),
                   "children": len(b.children), "deform": bool(b.use_deform)} for b in rig.data.bones}
rig.data.pose_position = "POSE"
ad = rig.animation_data or rig.animation_data_create()
for track in list(ad.nla_tracks):
    ad.nla_tracks.remove(track)
clips = {}
for act in sorted(bpy.data.actions, key=lambda a: a.name):
    if not re.search(r"(?i)(^|[|_])(idle|walk(ing)?|run(ning)?|gallop)($|[|_.])", act.name):
        continue
    if re.search(r"(?i)hit|react|jump|attack|aim|crouch", act.name):
        continue
    for pb in rig.pose.bones:
        pb.matrix_basis.identity()
    ad.action = act
    if hasattr(ad, "action_slot") and ad.action_slot is None and act.slots:
        ad.action_slot = act.slots[0]
    f0, f1 = (int(x) for x in act.frame_range)
    worst = np.ones(len(E))
    moved = 0.0
    for f in range(f0, f1 + 1, 2):
        scene.frame_set(f)
        P = np.vstack(positions())
        worst = np.maximum(worst, np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / L0)
        moved = max(moved, float(np.linalg.norm(P - P0, axis=1).mean() / diag))
    clips[act.name] = {"stretch_max": round(float(worst.max()), 2), "torn_pct": round(100 * float((worst > 1.5).mean()), 2),
                       "stretch_p99": round(float(np.percentile(worst, 99)), 2), "motion_pct": round(100 * moved, 1)}
print("EVAL " + json.dumps({"bones": len(rig.data.bones), "joints": joints, "clips": clips}))
