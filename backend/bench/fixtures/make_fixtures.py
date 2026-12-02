"""Renders the benchmark fixtures with Blender headless (no downloads, reproducible).

    blender -b --factory-startup --python backend/bench/fixtures/make_fixtures.py -- backend/bench/fixtures

Outputs robot_gray.png (RGB on neutral gray, for bg removal) and robot_rgba.png
(transparent, for image->3D): a toy robot, 3/4 view, neutral studio lighting.
"""

import math
import sys
from pathlib import Path

import bpy

out_dir = Path(sys.argv[sys.argv.index("--") + 1]).resolve()  # Blender resolves relative render paths from C:\
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

engines = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
    if eng in engines:
        scene.render.engine = eng
        break
if scene.render.engine == "CYCLES":
    scene.cycles.samples = 64
else:
    scene.eevee.taa_render_samples = 64


def mat(name, rgb, rough=0.5, metal=0.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


ORANGE = mat("orange", (0.9, 0.35, 0.08), 0.45)
DARK = mat("dark", (0.08, 0.08, 0.1), 0.35, 0.6)
CYAN = mat("cyan", (0.1, 0.8, 1.0), 0.2, emit=2.0)
WHITE = mat("white", (0.85, 0.85, 0.82), 0.6)


def add(kind, loc, scale, material, bevel=0.0, rot=(0, 0, 0)):
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
    elif kind == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = scale
    o.data.materials.append(material)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    bpy.ops.object.shade_smooth()
    return o


add("cube", (0, 0, 1.0), (0.42, 0.3, 0.42), ORANGE, 0.08)  # torso
add("cube", (0, -0.31, 1.05), (0.22, 0.02, 0.18), WHITE, 0.02)  # chest plate
add("cube", (0, 0, 1.68), (0.32, 0.27, 0.24), ORANGE, 0.07)  # head
add("cube", (0, -0.26, 1.7), (0.26, 0.02, 0.13), DARK, 0.02)  # visor
for x in (-0.12, 0.12):
    add("sphere", (x, -0.285, 1.71), (0.055, 0.03, 0.055), CYAN)  # eyes
add("cyl", (0, 0, 2.0), (0.02, 0.02, 0.12), DARK)  # antenna
add("sphere", (0, 0, 2.14), (0.05, 0.05, 0.05), CYAN)
add("cyl", (0, 0, 1.47), (0.1, 0.1, 0.05), DARK)  # neck
for s in (-1, 1):
    add("sphere", (s * 0.5, 0, 1.3), (0.1, 0.1, 0.1), DARK)  # shoulder
    add("cyl", (s * 0.56, 0, 1.02), (0.07, 0.07, 0.26), DARK, rot=(0, s * 0.15, 0))  # arm
    add("sphere", (s * 0.6, 0, 0.72), (0.11, 0.11, 0.11), ORANGE)  # hand
    add("cyl", (s * 0.2, 0, 0.38), (0.09, 0.09, 0.22), DARK)  # leg
    add("cube", (s * 0.2, -0.06, 0.08), (0.14, 0.2, 0.08), ORANGE, 0.04)  # foot

target = bpy.data.objects.new("target", None)
target.location = (0, 0, 1.1)
scene.collection.objects.link(target)

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 70
cam = bpy.data.objects.new("cam", cam_data)
cam.location = (3.9, -4.6, 2.5)  # 3/4 view, slightly above
scene.collection.objects.link(cam)
c = cam.constraints.new("TRACK_TO")
c.target = target
scene.camera = cam


def light(name, kind, loc, energy, size=2.0):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    if kind == "AREA":
        data.size = size
    o = bpy.data.objects.new(name, data)
    o.location = loc
    tc = o.constraints.new("TRACK_TO")
    tc.target = target
    scene.collection.objects.link(o)


light("key", "AREA", (3, -3, 4), 600, 3)
light("fill", "AREA", (-4, -2, 2), 250, 4)
light("rim", "AREA", (0, 4, 3), 350, 2)

world = bpy.data.worlds.new("world")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
bg.inputs["Strength"].default_value = 0.6
scene.world = world

r = scene.render
r.resolution_x = r.resolution_y = 1024
r.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"

r.film_transparent = False
r.image_settings.color_mode = "RGB"
r.filepath = str(out_dir / "robot_gray.png")
bpy.ops.render.render(write_still=True)

r.film_transparent = True
r.image_settings.color_mode = "RGBA"
r.filepath = str(out_dir / "robot_rgba.png")
bpy.ops.render.render(write_still=True)
print("FIXTURES_OK", out_dir)
