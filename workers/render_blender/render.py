"""Render a finished model so an AI (or a person) can judge its 3D shape without a viewer.

    blender -b --factory-startup --python render.py -- <model.glb> <out.png> [tile_px] [closeup]

One strip of four views, left to right: front, front 3/4 from above, its right side, back.
With "closeup": two views of the top third (a character's head), front and 3/4.
Orthographic cameras framed on the bounding box, dark outline so thin parts, holes and blobs read
clearly. A textured model is drawn unlit, so the colours seen are the texture's own (studio light made
them look dark and dirty); an untextured one gets studio light, or its shape would not read.
Prints RENDER_OK when the picture was written.
"""

from __future__ import annotations

import math
import sys

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
model, out = args[0], args[1]
TILE = int(args[2]) if len(args) > 2 else 512
CLOSEUP = len(args) > 3 and args[3] == "closeup"
VIEWS = ((0, 5), (35, 8)) if CLOSEUP else ((0, 8), (40, 28), (90, 8), (180, 8))  # (azimuth from the front, elevation)
TOP_PART = 0.32  # share of the height a close-up shows

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=model)
scene = bpy.context.scene
meshes = []
for o in scene.objects:
    if o.type != "MESH":
        continue
    if o.visible_get():
        meshes.append(o)
    else:  # e.g. the hidden sphere the glTF importer makes to draw bones
        o.hide_render = True
if not meshes:
    raise SystemExit("no mesh in the model")

scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
textured = any(
    n.type == "TEX_IMAGE" and n.image
    for o in meshes for slot in o.material_slots if slot.material and slot.material.node_tree
    for n in slot.material.node_tree.nodes
)
sh.light = "FLAT" if textured else "STUDIO"
sh.color_type = "TEXTURE"
sh.show_cavity = True
sh.cavity_type = "SCREEN" if textured else "BOTH"
if textured:  # a hint of creases only, without tinting the colours
    sh.curvature_ridge_factor, sh.curvature_valley_factor = 0.0, 0.6
sh.show_object_outline = True
sh.object_outline_color = (0.05, 0.05, 0.05)
scene.display.render_aa = "8"
scene.render.resolution_x = scene.render.resolution_y = TILE
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("bg")
scene.world.color = (0.32, 0.32, 0.34)
scene.view_settings.view_transform = "Standard"

# the model as it rests (a skinned mesh is drawn in its bind pose)
pts = np.array([(o.matrix_world @ Vector(c))[:] for o in meshes for c in o.bound_box])
lo, hi = pts.min(0), pts.max(0)
center = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
if CLOSEUP:  # frame only what is in the top part (vertices, not boxes: a box would take in the whole body)
    verts = np.concatenate([
        np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices]) for o in meshes
    ])
    verts = verts[verts[:, 2] >= hi[2] - (hi[2] - lo[2]) * TOP_PART]
    top_lo, top_hi = verts.min(0), verts.max(0)
    center = Vector(((top_lo + top_hi) / 2).tolist())
    pts = np.array([[x, y, z] for x in (top_lo[0], top_hi[0]) for y in (top_lo[1], top_hi[1])
                    for z in (top_lo[2], top_hi[2])])

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_end = radius * 20

tiles = []
for k, (az, el) in enumerate(VIEWS):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))  # the model faces -Y
    cam.location = center + d * radius * 4
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()  # matrix_world follows location/rotation only after an update
    # frame the bounding box as this camera sees it
    inv = cam.matrix_world.inverted()
    local = np.array([(inv @ Vector(p.tolist()))[:2] for p in pts])
    span = local.max(0) - local.min(0)
    cam.data.ortho_scale = float(max(span)) * 1.12 or 1.0
    mid = (local.max(0) + local.min(0)) / 2
    cam.data.shift_x = float(mid[0] / cam.data.ortho_scale)
    cam.data.shift_y = float(mid[1] / cam.data.ortho_scale)
    tile = f"{out}.view{k}.png"
    scene.render.filepath = tile
    bpy.ops.render.render(write_still=True)
    tiles.append(tile)

imgs = [np.array(bpy.data.images.load(t).pixels[:]).reshape(TILE, TILE, 4) for t in tiles]
strip = bpy.data.images.new("render", TILE * len(imgs), TILE)
strip.pixels = np.concatenate(imgs, axis=1).ravel()
strip.filepath_raw = out
strip.file_format = "PNG"
strip.save()
import os

for t in tiles:
    os.remove(t)
print("RENDER_OK", flush=True)
