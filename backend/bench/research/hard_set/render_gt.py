"""Blender: turn one downloaded asset into ground truth + model inputs.

    blender -b --factory-startup --disable-autoexec -P render_gt.py -- <data/id> <work/id>

Writes  gt.glb        static rest pose, one mesh, centred, largest side = 2
        gt_points.npy surface points visible from outside (glTF axes, unit bbox diagonal)
        stats.json    what the artist shipped: triangles, materials, textures, bones, clips, ...
        views/persp34.png  views/persp20.png  views/front.png  views/harsh.png   (RGBA, 35 deg perspective camera)
"""
import json
import math
import os
import re
import struct
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
data_dir, out = os.path.abspath(argv[0]), os.path.abspath(argv[1])
with open(os.path.join(data_dir, "asset.json"), encoding="utf-8") as f:
    asset = json.load(f)
src = os.path.join(data_dir, asset["main"])
os.makedirs(os.path.join(out, "views"), exist_ok=True)


def read_doc(path):
    with open(path, "rb") as f:
        blob = f.read()
    if path.endswith(".glb"):
        length = struct.unpack_from("<I", blob, 12)[0]
        return json.loads(blob[20:20 + length]), blob[20 + length:]
    return json.loads(blob), b""


def static_copy(path):
    """The same file without animations, so nodes import in their base pose."""
    doc, rest = read_doc(path)
    doc.pop("animations", None)
    body = json.dumps(doc).encode("utf-8")
    dst = os.path.join(os.path.dirname(path), "_static" + os.path.splitext(path)[1])
    if path.endswith(".glb"):
        body += b" " * (-len(body) % 4)
        blob = struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(rest)) + struct.pack("<I4s", len(body), b"JSON") + body + rest
    else:
        blob = body
    with open(dst, "wb") as f:
        f.write(blob)
    return dst


doc, _ = read_doc(src)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=static_copy(src))
scene = bpy.context.scene

skip = set()
for coll in bpy.data.collections:
    if coll.name.startswith("glTF_not_exported"):
        skip.update(o.name for o in coll.all_objects)
for o in scene.objects:
    if o.type == "ARMATURE":
        o.data.pose_position = "REST"
        skip.update(b.custom_shape.name for b in o.pose.bones if b.custom_shape)
dropped = []
if asset.get("drop"):
    for o in scene.objects:
        if o.type == "MESH" and re.search(asset["drop"], o.name):
            skip.add(o.name)
            dropped.append(o.name)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
sources = [o for o in scene.objects if o.type == "MESH" and o.name not in skip]
parts, max_influences, skinned = [], 0, 0
for o in sources:
    if any(m.type == "ARMATURE" for m in o.modifiers):
        skinned += 1
        for v in o.data.vertices:
            max_influences = max(max_influences, sum(g.weight > 1e-4 for g in v.groups))
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    me.transform(o.matrix_world)
    if o.matrix_world.determinant() < 0:
        me.flip_normals()
    new = bpy.data.objects.new("part", me)
    scene.collection.objects.link(new)
    parts.append(new)
for o in list(scene.objects):
    if o not in parts:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.object.select_all(action="DESELECT")
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
if len(parts) > 1:
    bpy.ops.object.join()
body = bpy.context.view_layer.objects.active
body.name = asset["id"]
body.vertex_groups.clear()
me = body.data

co = np.array([v.co[:] for v in me.vertices])
lo, hi = co.min(0), co.max(0)
scale = 2.0 / (hi - lo).max()
me.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(Vector(-(lo + hi) / 2)))
me.update()
me.calc_loop_triangles()

# --- what the artist shipped ------------------------------------------------------------------
bm = bmesh.new()
bm.from_mesh(me)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
open_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
welded_verts = len(bm.verts)
seen, shells = set(), 0
for v in bm.verts:
    if v.index in seen:
        continue
    shells += 1
    stack = [v]
    seen.add(v.index)
    while stack:
        a = stack.pop()
        for e in a.link_edges:
            b = e.other_vert(a)
            if b.index not in seen:
                seen.add(b.index)
                stack.append(b)
bm.free()
textures = [list(i.size) for i in bpy.data.images if i.size[0] and i.name not in ("Render Result", "Viewer Node")]

# --- visible surface samples ------------------------------------------------------------------
V = np.array([v.co[:] for v in me.vertices])
T = np.array([t.vertices[:] for t in me.loop_triangles])
a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
rng = np.random.default_rng(0)
N = 60000
pick = rng.choice(len(T), N, p=area / area.sum())
r1, r2 = np.sqrt(rng.random(N)), rng.random(N)
P = a[pick] * (1 - r1)[:, None] + b[pick] * (r1 * (1 - r2))[:, None] + c[pick] * (r1 * r2)[:, None]
bvh = BVHTree.FromPolygons([Vector(v) for v in V], [list(t) for t in T])
k = np.arange(64) + 0.5
phi, theta = np.arccos(1 - 2 * k / 64), math.pi * (1 + 5**0.5) * k
dirs = [Vector((math.sin(p) * math.cos(t), math.sin(p) * math.sin(t), math.cos(p))) for p, t in zip(phi, theta)]
visible = np.zeros(N, bool)
for i in range(N):
    p = Vector(P[i])
    for d in dirs:
        if bvh.ray_cast(p + d * 2e-4, d)[0] is None:
            visible[i] = True
            break
Q = P[visible]
Q = np.stack([Q[:, 0], Q[:, 2], -Q[:, 1]], axis=1)  # Blender Z-up -> glTF Y-up
qlo, qhi = Q.min(0), Q.max(0)
Q = (Q - (qlo + qhi) / 2) / np.linalg.norm(qhi - qlo)
np.save(os.path.join(out, "gt_points.npy"), Q.astype(np.float32))

joints = {j for s in doc.get("skins", []) for j in s["joints"]}
stats = {
    "tris": int(len(T)), "verts": int(welded_verts), "parts": len(sources), "dropped": dropped,
    "materials": len([m for m in me.materials if m]), "textures": textures,
    "open_edges": open_edges, "non_manifold_edges": non_manifold, "shells": shells,
    "hidden_surface_pct": round(100 * float(1 - visible.mean()), 1),
    "joints": len(joints), "skinned_meshes": skinned, "max_influences": max_influences,
    "clips": [x.get("name", "") for x in doc.get("animations", [])],
    "dims": [round(float(x), 3) for x in (hi - lo) * scale],
}
with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=1)
bpy.ops.export_scene.gltf(filepath=os.path.join(out, "gt.glb"), export_format="GLB", export_animations=False)

# --- renders ----------------------------------------------------------------------------------
for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 768
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (1, 1, 1, 1)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
scene.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.angle = math.radians(35)
scene.collection.objects.link(cam)
scene.camera = cam


def shot(name, azim, elev, sky, power, sun_rot):
    bg.inputs[1].default_value = sky
    sun.data.energy = power
    sun.rotation_euler = tuple(math.radians(x) for x in sun_rot)
    d = Vector((-math.sin(math.radians(azim)) * math.cos(math.radians(elev)),
                -math.cos(math.radians(azim)) * math.cos(math.radians(elev)), math.sin(math.radians(elev))))
    rot = (-d).to_track_quat("-Z", "Y")
    right, up = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    # closest distance at which every vertex stays inside 88% of the frame
    fit = 0.88 * math.tan(math.radians(35 / 2))
    cam.location = d * max(v.co.dot(d) + max(abs(v.co.dot(right)), abs(v.co.dot(up))) / fit for v in me.vertices)
    cam.rotation_euler = rot.to_euler()
    scene.render.filepath = os.path.join(out, "views", name + ".png")
    bpy.ops.render.render(write_still=True)


shot("persp34", 35, 20, 0.9, 2.0, (50, 0, 30))
shot("front", 0, 4, 0.9, 2.0, (50, 0, 30))
shot("persp20", 20, 12, 0.9, 2.0, (50, 0, 30))  # between the two: the face still reads
shot("harsh", 35, 20, 0.06, 6.0, (68, 0, 105))  # one hard side light, deep shadows
print("RENDER_OK", asset["id"], json.dumps({k: stats[k] for k in ("tris", "joints", "hidden_surface_pct")}))
