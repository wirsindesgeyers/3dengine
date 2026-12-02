"""Clay turntable renders of benchmark meshes (Blender headless, EEVEE + material override).

    blender -b --factory-startup --python backend/bench/render_meshes.py -- <out_dir> <label=mesh.glb> ...

Each mesh is centered, scaled to unit height and rendered from 4 azimuths into
<out_dir>/<label>_<az>.png. Orientation is NOT corrected here on purpose: a wrong
up-axis or mirrored output is itself a finding.
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1 :]
out_dir = Path(args[0]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
jobs = [a.split("=", 1) for a in args[1:]]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
engines = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
    if eng in engines:
        scene.render.engine = eng
        break
if scene.render.engine != "CYCLES":
    scene.eevee.taa_render_samples = 16
scene.render.resolution_x = scene.render.resolution_y = 512
scene.view_settings.view_transform = "Standard"

clay = bpy.data.materials.new("clay")
clay.use_nodes = True
bsdf = next(n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
bsdf.inputs["Base Color"].default_value = (0.75, 0.72, 0.68, 1)
bsdf.inputs["Roughness"].default_value = 0.6
bpy.context.view_layer.material_override = clay

world = bpy.data.worlds.new("w")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.16, 0.16, 0.18, 1)
bg.inputs["Strength"].default_value = 1.0
scene.world = world

for name, loc, energy in (("key", (3, -3, 4), 500), ("fill", (-4, -2, 2), 200), ("rim", (0, 4, 3), 300)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size = energy, 3
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lo)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = 1.5
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def clear_meshes():
    for o in list(bpy.data.objects):
        if o.type not in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)


for label, path in jobs:
    clear_meshes()
    bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve()))
    objs = [o for o in scene.objects if o.type == "MESH"]
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center, size = (lo + hi) / 2, max(hi - lo)
    for o in scene.objects:
        if o.type == "MESH" and o.parent is None or (o.type == "EMPTY" and o.parent is None):
            o.location -= center
            o.scale *= 1.0 / size
            o.location *= 1.0 / size
    bpy.context.view_layer.update()
    for az in (-45, 45, 135, 225):
        a = math.radians(az)
        cam.location = (3 * math.sin(a), -3 * math.cos(a), 1.2)
        cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / f"{label}_{az:+04d}.png")
        bpy.ops.render.render(write_still=True)
print("RENDER_OK", out_dir)
