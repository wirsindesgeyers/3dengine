"""Blender: render a model from the comparison cameras and report what a game engine would receive.

    blender -b --factory-startup --disable-autoexec -P render_pair.py -- <model.glb|gltf> <out dir> [<drop regex>]

Same normalisation (largest side 2, rest pose) and lights for the artist original and for our output.
Writes  ref.png (azim 35, elev 20)   side.png (azim 90, elev 10)   back.png (azim 215, elev 20)
Prints  PAIR {"tris", "materials", "textures", "joints", "max_influences", "clips"}
"""
import json
import math
import os
import re
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = os.path.abspath(argv[0]), os.path.abspath(argv[1])
drop = argv[2] if len(argv) > 2 else ""
os.makedirs(out, exist_ok=True)

with open(src, "rb") as f:
    blob = f.read()
binary = src.lower().endswith(".glb")
length = struct.unpack_from("<I", blob, 12)[0] if binary else 0
doc = json.loads(blob[20:20 + length] if binary else blob)
clips = [a.get("name", "") for a in doc.pop("animations", [])]
body = json.dumps(doc).encode("utf-8")
if binary:  # the same file without animations, so nodes import in their base pose
    rest = blob[20 + length:]
    body += b" " * (-len(body) % 4)
    blob = struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(rest)) + struct.pack("<I4s", len(body), b"JSON") + body + rest
else:
    blob = body
static = os.path.join(os.path.dirname(src), "_pair" + os.path.splitext(src)[1])
with open(static, "wb") as f:
    f.write(blob)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=static)
os.remove(static)
scene = bpy.context.scene
skip = {o.name for c in bpy.data.collections if c.name.startswith("glTF_not_exported") for o in c.all_objects}
for o in scene.objects:
    if o.type == "ARMATURE":
        o.data.pose_position = "REST"
        skip.update(b.custom_shape.name for b in o.pose.bones if b.custom_shape)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
meshes = [o for o in scene.objects if o.type == "MESH" and o.name not in skip and not (drop and re.search(drop, o.name))]
parts, influences, tris = [], 0, 0
for o in meshes:
    if any(m.type == "ARMATURE" for m in o.modifiers):
        for v in o.data.vertices:
            influences = max(influences, sum(g.weight > 1e-4 for g in v.groups))
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    me.transform(o.matrix_world)
    if o.matrix_world.determinant() < 0:
        me.flip_normals()
    me.calc_loop_triangles()
    tris += len(me.loop_triangles)
    new = bpy.data.objects.new("part", me)
    scene.collection.objects.link(new)
    parts.append(new)
for o in list(scene.objects):
    if o not in parts:
        bpy.data.objects.remove(o, do_unlink=True)

co = np.array([v.co[:] for o in parts for v in o.data.vertices])
lo, hi = co.min(0), co.max(0)
move = Matrix.Scale(2.0 / (hi - lo).max(), 4) @ Matrix.Translation(Vector(-(lo + hi) / 2))
for o in parts:
    o.data.transform(move)
    o.data.update()
points = [v.co.copy() for o in parts for v in o.data.vertices]

used = {m for o in parts for m in o.data.materials if m}
images = {n.image for m in used if m.use_nodes for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}

for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (1, 1, 1, 1)
bg.inputs[1].default_value = 0.9
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
scene.collection.objects.link(sun)
sun.data.energy = 2.0
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.angle = math.radians(35)
scene.collection.objects.link(cam)
scene.camera = cam
fit = 0.88 * math.tan(math.radians(35 / 2))
for name, azim, elev in (("ref", 35, 20), ("side", 90, 10), ("back", 215, 20)):
    d = Vector((-math.sin(math.radians(azim)) * math.cos(math.radians(elev)),
                -math.cos(math.radians(azim)) * math.cos(math.radians(elev)), math.sin(math.radians(elev))))
    rot = (-d).to_track_quat("-Z", "Y")
    right, up = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    cam.location = d * max(p.dot(d) + max(abs(p.dot(right)), abs(p.dot(up))) / fit for p in points)
    cam.rotation_euler = rot.to_euler()
    sun.rotation_euler = (math.radians(50), 0, math.radians(azim - 5))  # the light follows the camera
    scene.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)

print("PAIR " + json.dumps({
    "tris": tris, "materials": len(used), "textures": sorted({max(i.size) for i in images}),
    "joints": len({j for s in doc.get("skins", []) for j in s["joints"]}), "max_influences": influences,
    "clips": len(clips),
}))
