"""Deformation quality of a rigged .glb, per animation clip (Blender headless).

    blender -b --factory-startup --python eval_rig.py -- <rigged.glb> [<rigged2.glb> ...]

For every clip, the skinned mesh is evaluated every 2nd frame and compared with the rest pose:
  stretch_max   worst edge length / rest length (1.0 = no stretch; > 2 means a torn-looking spot)
  torn_pct      % of edges that ever stretch beyond 1.5x
  bleed_pct     % of vertices that move more than 5% of the bounding-box diagonal away from the average motion of their
                mesh neighbours (a coil dragged by the coil lying on it)
  travel        how far the body's centre drifts during the clip, as % of the body length (in-place gaits
                should stay near 0)
Prints one JSON line per file.
"""
import json
import sys

import bpy
import numpy as np

files = sys.argv[sys.argv.index("--") + 1:]
for path in files:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    body = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    me = body.data
    me.calc_loop_triangles()
    rest = np.array([v.co[:] for v in me.vertices])
    E = np.array([e.vertices[:] for e in me.edges])
    L_rest = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1) + 1e-9
    span = float(np.linalg.norm(rest.max(0) - rest.min(0)))
    out = {"file": path.replace("\\", "/").split("/")[-1], "bones": len(rig.data.bones), "clips": {}}
    ad = rig.animation_data or rig.animation_data_create()
    for tr in list(ad.nla_tracks):  # play one action at a time, nothing layered on top
        ad.nla_tracks.remove(tr)
    acts = list(bpy.data.actions)
    for act in acts:
        ad.action = act
        f0, f1 = (int(x) for x in act.frame_range)
        name = act.name.split("_")[0] if act.name.split("_")[0] else act.name
        worst = np.ones(len(E))
        c0 = None
        travel = 0.0
        bleed = np.zeros(len(rest), bool)
        for f in range(f0, f1 + 1, 2):
            bpy.context.scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = body.evaluated_get(dg).to_mesh()
            P = np.array([v.co[:] for v in ev.vertices])
            body.evaluated_get(dg).to_mesh_clear()
            if len(P) != len(rest):
                continue
            worst = np.maximum(worst, np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / L_rest)
            d = P - rest
            nb = np.zeros_like(d)
            cnt = np.zeros(len(rest))
            np.add.at(nb, E[:, 0], d[E[:, 1]])
            np.add.at(nb, E[:, 1], d[E[:, 0]])
            np.add.at(cnt, E[:, 0], 1)
            np.add.at(cnt, E[:, 1], 1)
            nb /= np.maximum(cnt, 1)[:, None]
            bleed |= np.linalg.norm(d - nb, axis=1) > 0.05 * span
            c = P.mean(0)
            c0 = c if c0 is None else c0
            travel = max(travel, float(np.linalg.norm((c - c0)[:2])))
        out["clips"][name] = {"stretch_max": round(float(worst.max()), 2),
                                 "torn_pct": round(100 * float((worst > 1.5).mean()), 2),
                                 "bleed_pct": round(100 * float(bleed.mean()), 2),
                                 "travel": round(100 * travel / span, 1)}
    print("EVAL " + json.dumps(out), flush=True)
