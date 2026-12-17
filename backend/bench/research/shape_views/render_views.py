"""Blender: render a glTF from the 4 sides Hunyuan3D-2mv expects (RGBA, orthographic, level).

usage: blender -b -P render_views.py -- <model.gltf> <out_dir> [size]

glTF faces +Z; Blender imports it facing -Y. View names follow hy3dgen's MVImageProcessorV2
(checked against Tencent's example): "left" is seen from the object's own left side (+X here),
so the object looks towards the image's left.
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
size = int(argv[2]) if len(argv) > 2 else 768

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
center, extent = (lo + hi) / 2, max(hi - lo)

root = bpy.data.objects.new("root", None)
scene.collection.objects.link(root)
for o in list(scene.objects):
    if o.parent is None and o is not root:
        o.parent = root
root.location = -center * (2.0 / extent)
root.scale = (2.0 / extent,) * 3  # largest side = 2 units, centered at the origin

for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"

world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (1, 1, 1, 1)
bg.inputs[1].default_value = 0.9  # soft, even light from everywhere
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 2.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30))
scene.collection.objects.link(sun)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.5
scene.collection.objects.link(cam)
scene.camera = cam

VIEWS = {"front": (0, -6, 0), "left": (6, 0, 0), "back": (0, 6, 0), "right": (-6, 0, 0)}
import math as _m
VIEWS["threequarter"] = (-6 * _m.sin(_m.radians(35)) * _m.cos(_m.radians(20)), -6 * _m.cos(_m.radians(35)) * _m.cos(_m.radians(20)),
                         6 * _m.sin(_m.radians(20)))
for name, pos in VIEWS.items():
    cam.location = pos
    cam.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
# held-out view: a real perspective camera from another side, closer to what product shots look like
cam.data.type = "PERSP"
cam.data.angle = math.radians(35)
pos = Vector((5.5 * math.sin(math.radians(45)) * math.cos(math.radians(15)),
              -5.5 * math.cos(math.radians(45)) * math.cos(math.radians(15)), 5.5 * math.sin(math.radians(15))))
cam.location = pos
cam.rotation_euler = (-pos).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = f"{out}/persp.png"
bpy.ops.render.render(write_still=True)
print("VIEWS_OK")
