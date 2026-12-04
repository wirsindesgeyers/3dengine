"""Blender: which skeleton the geometric auto rig would pick, for many meshes in one process.

    blender -b --factory-startup --disable-autoexec -P detect_type.py -- <list.json> <out.json>

list.json is [[key, mesh path], ...]. Meshes are decimated to about the triangle count the rig stage
receives after post-processing. Only the archetype choice runs (no skinning, no vision model).
"""
import json
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "workers" / "rig_blender"), str(ROOT / "workers")]
from archetypes import choose_rig  # noqa: E402
from rig_geom import RigContext  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
jobs = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
out = {}
for i, (key, path) in enumerate(jobs, 1):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        body = bpy.context.view_layer.objects.active
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        tris = sum(len(p.vertices) - 2 for p in body.data.polygons)
        if tris > 8000:
            mod = body.modifiers.new("d", "DECIMATE")
            mod.ratio = 6000 / tris
            bpy.ops.object.modifier_apply(modifier=mod.name)
        _, info = choose_rig(RigContext(body, {}, "unused.glb", lambda *_: None))
        out[key] = {"type": info["rig_type"], "detected": bool(info["detected"])}
    except Exception as e:  # a crash in detection is a result too
        out[key] = {"type": None, "error": f"{type(e).__name__}: {e}"}
    if i % 20 == 0 or i == len(jobs):
        Path(argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"DETECT {i}/{len(jobs)}", flush=True)
