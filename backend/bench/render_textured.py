"""Flat albedo renders of textured GLBs (Blender headless, Workbench, texture colors, no lighting).

    blender -b --factory-startup --python backend/bench/render_textured.py -- <out.png> <mesh.glb> [mesh2.glb ...] [--size 512] [--zoom-head]

Each mesh becomes one row of 4 orthographic views (front, right, back, left), with
glTF +Z as the front. --zoom-head adds a 5th close-up of the top 18% of the front view.
"""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1 :]
size = 512
zoom = "--zoom-head" in args
if "--size" in args:
    i = args.index("--size")
    size = int(args[i + 1])
    del args[i : i + 2]
args = [a for a in args if a != "--zoom-head"]
out, meshes = Path(args[0]).resolve(), args[1:]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
shading = scene.display.shading
shading.light = "FLAT"
shading.color_type = "TEXTURE"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.film_transparent = False
world = bpy.data.worlds.new("w")
scene.world = world
world.color = (0.18, 0.2, 0.24)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

tiles = []
tmp = out.parent / "_tiles"
tmp.mkdir(parents=True, exist_ok=True)
for mi, path in enumerate(meshes):
    for o in list(scene.objects):
        if o.type != "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in scene.objects if o.type == "MESH"]
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    c, ext = (lo + hi) / 2, hi - lo
    span = max(ext) * 1.1
    # Blender is Z-up after glTF import: glTF +Z (front) becomes Blender -Y
    views = {"front": Vector((0, -1, 0)), "right": Vector((1, 0, 0)), "back": Vector((0, 1, 0)), "left": Vector((-1, 0, 0))}
    shots = [(k, d, c, span) for k, d in views.items()]
    if zoom:
        head_c = Vector((c.x, c.y, hi.z - ext.z * 0.09))
        shots.append(("head", views["front"], head_c, ext.z * 0.2))
    for name, d, center, sp in shots:
        cam_data.ortho_scale = sp
        cam.location = center + d * (max(ext) * 3)
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        f = tmp / f"{mi}_{name}.png"
        scene.render.filepath = str(f)
        bpy.ops.render.render(write_still=True)
        tiles.append((mi, f))

# stitch with Blender's image API (no PIL in Blender's Python by default)
cols = 5 if zoom else 4
rows = len(meshes)
W, H = cols * size, rows * size
canvas = [0.0] * (W * H * 4)
for idx, (mi, f) in enumerate(tiles):
    col = idx % cols
    img = bpy.data.images.load(str(f))
    px = list(img.pixels)
    for y in range(size):
        row_y = (rows - 1 - mi) * size + y
        start = (row_y * W + col * size) * 4
        canvas[start : start + size * 4] = px[y * size * 4 : (y + 1) * size * 4]
    bpy.data.images.remove(img)
res = bpy.data.images.new("sheet", W, H)
res.pixels = canvas
res.filepath_raw = str(out)
res.file_format = "PNG"
res.save()
print("saved", out)
