"""Workbench camera for agents: render a finished model from any angle, in any clip or pose, with any shading.

    blender -b --factory-startup --python view.py -- <model.glb> <out_prefix> <spec.json>

spec.json:
    {"tile": 384, "views": [{
        "yaw": 0, "elev": 8, "zoom": 1.0,            # camera: 0 = front, 90 = the model's right side, 180 = back
        "box": [u0, v0, u1, v1],                     # optional 0..1 crop of the model's box (u: its right -> left, v: top -> bottom)
        "clip": "Walk", "frame": 12,                 # optional: an animation clip at a frame (its own frame numbers)
        "pose": {"UpperArm_L": [0, 0, 60]},          # optional: extra local rotation in degrees per bone, on top of the clip
        "shading": "textured|clay|weights|skeleton|wire",
        "bone": "UpperArm_L"                         # weights: the bone whose influence is painted (blue 0 -> red 1)
    }, ...]}

Writes <out_prefix>.<k>.png for each view and <out_prefix>.info.json (bones, clips, bounds). Prints VIEW_OK.
Orthographic cameras, dark outline, same look as render.py. A textured model is drawn unlit (its own colours).
"""

from __future__ import annotations

import json
import math
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

args = sys.argv[sys.argv.index("--") + 1:]
model, prefix, spec_path = args[0], args[1], args[2]
spec = json.loads(open(spec_path, encoding="utf-8").read())
TILE = int(spec.get("tile") or 384)
VIEWS = spec["views"]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30  # the importer reads clip times against this
bpy.ops.import_scene.gltf(filepath=model)
scene = bpy.context.scene
meshes = []
for o in scene.objects:
    if o.type != "MESH":
        continue
    if o.visible_get():
        meshes.append(o)
    else:
        o.hide_render = True
if not meshes:
    raise SystemExit("no mesh in the model")
rig = next((o for o in scene.objects if o.type == "ARMATURE"), None)

scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
scene.display.render_aa = "8"
scene.render.resolution_x = scene.render.resolution_y = TILE
scene.render.film_transparent = bool(spec.get("transparent", False))
scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
scene.world = bpy.data.worlds.new("bg")
scene.world.color = (0.32, 0.32, 0.34)
scene.view_settings.view_transform = "Standard"
sh.show_object_outline = True
sh.object_outline_color = (0.05, 0.05, 0.05)

has_texture = any(
    n.type == "TEX_IMAGE" and n.image
    for o in meshes for slot in o.material_slots if slot.material and slot.material.node_tree
    for n in slot.material.node_tree.nodes
)

# ---------------------------------------------------------------- rest facts
def world_verts() -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        out.append(np.array([(e.matrix_world @ v.co)[:] for v in me.vertices]).reshape(-1, 3))
        e.to_mesh_clear()
    return np.concatenate(out)


rest = world_verts()
lo, hi = rest.min(0), rest.max(0)
H = float(hi[2] - lo[2]) or 1.0
SIZE = hi - lo


def bone_world(pb) -> tuple[np.ndarray, np.ndarray]:
    m = rig.matrix_world
    return np.array((m @ pb.head)[:]), np.array((m @ pb.tail)[:])


def uv_of(p) -> list[float]:  # 0..1 in the model's box seen from the front: u (its right -> left), v (top -> bottom)
    return [round(float((p[0] - lo[0]) / (SIZE[0] or 1)), 3), round(float((hi[2] - p[2]) / H), 3)]


info = {
    "bounds": {"min": [round(float(x), 4) for x in lo], "max": [round(float(x), 4) for x in hi], "height": round(H, 4)},
    "textured": has_texture,
    "meshes": len(meshes),
    "tris": int(sum(len(o.data.polygons) for o in meshes)),
    "bones": [],
    "clips": [],
}
if rig is not None:
    for pb in rig.pose.bones:
        h, t = bone_world(pb)
        info["bones"].append({"name": pb.name, "parent": pb.parent.name if pb.parent else None,
                              "head_uv": uv_of(h), "tail_uv": uv_of(t),
                              "weighted": any(pb.name in o.vertex_groups for o in meshes)})
    for act in bpy.data.actions:
        fr = act.frame_range
        info["clips"].append({"name": act.name, "start": int(fr[0]), "end": int(fr[1])})


def find_clip(name: str):
    act = bpy.data.actions.get(name) or next((a for a in bpy.data.actions if a.name.lower().startswith(name.lower())), None)
    if act is None:
        raise SystemExit(f"unknown clip {name!r}; clips: {[a.name for a in bpy.data.actions]}")
    return act


# ---------------------------------------------------------------- shading
def paint_weights(bone: str) -> None:
    for o in meshes:
        me = o.data
        idx = o.vertex_groups[bone].index if bone in o.vertex_groups else None
        w = np.zeros(len(me.vertices), dtype=np.float32)
        if idx is not None:
            for v in me.vertices:
                for g in v.groups:
                    if g.group == idx:
                        w[v.index] = g.weight
        # blue (0) -> cyan -> green -> yellow -> red (1)
        stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        ramp = np.array([[0.08, 0.08, 0.45], [0.0, 0.6, 0.9], [0.1, 0.8, 0.2], [0.95, 0.9, 0.1], [0.9, 0.1, 0.1]])
        cols = np.stack([np.interp(w, stops, ramp[:, c]) for c in range(3)], axis=1)
        rgba = np.concatenate([cols, np.ones((len(w), 1))], axis=1).astype(np.float32)
        attr = me.color_attributes.get("wv") or me.color_attributes.new("wv", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", rgba.ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = list(me.color_attributes).index(attr)


bone_objs: list = []


def clear_bone_objs() -> None:
    for b in bone_objs:
        bpy.data.objects.remove(b, do_unlink=True)
    bone_objs.clear()


def draw_bones() -> None:
    clear_bone_objs()
    if rig is None:
        return
    for pb in rig.pose.bones:
        h, t = bone_world(pb)
        if np.linalg.norm(t - h) < 1e-5:
            continue
        cu = bpy.data.curves.new("b", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = H * 0.009
        cu.bevel_resolution = 2
        sp = cu.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co = (*h, 1)
        sp.points[1].co = (*t, 1)
        ob = bpy.data.objects.new("bone", cu)
        scene.collection.objects.link(ob)
        left = pb.name.startswith("Left") or pb.name.endswith(("_L", ".L"))  # the model's left in orange, the rest green
        ob.color = (1.0, 0.45, 0.2, 1) if left else (0.15, 1.0, 0.35, 1)
        ob.show_in_front = True
        bone_objs.append(ob)


def set_shading(mode: str, bone: str | None) -> None:
    sh.show_xray = False
    sh.show_cavity = True
    for o in meshes:
        o.display_type = "TEXTURED"
    if mode == "textured" and has_texture:
        sh.light, sh.color_type = "FLAT", "TEXTURE"
        sh.cavity_type = "SCREEN"
        sh.curvature_ridge_factor, sh.curvature_valley_factor = 0.0, 0.6
    elif mode == "weights":
        if not bone:
            raise SystemExit("weights needs a bone")
        paint_weights(bone)
        sh.light, sh.color_type = "FLAT", "VERTEX"
        sh.show_cavity = False
    else:  # clay (also the fallback for untextured models), wire and skeleton sit on it
        sh.light, sh.color_type = "STUDIO", "SINGLE"
        sh.single_color = (0.78, 0.76, 0.72)
        sh.cavity_type = "BOTH"
        if mode == "skeleton":  # per-object colours: a pale ghost body, bones in front
            sh.color_type = "OBJECT"
            sh.show_xray = True
            sh.xray_alpha = 0.35
            for o in meshes:
                o.color = (0.8, 0.8, 0.8, 1)


# ---------------------------------------------------------------- the camera
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_end = H * 40


def pose_for(v: dict) -> None:
    if rig is None:
        if v.get("clip") or v.get("pose"):
            raise SystemExit("this model has no skeleton: clip and pose need one")
        return
    rig.animation_data_create()
    clip = v.get("clip")
    for pb in rig.pose.bones:  # back to the rest pose before anything else
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if clip:
        rig.animation_data.action = find_clip(clip)
        scene.frame_set(int(v.get("frame", rig.animation_data.action.frame_range[0])))
    else:
        rig.animation_data.action = None
    # the evaluated pose is what the render shows: freeze it into the pose bones, then add the agent's rotations
    if clip:
        rig.animation_data.action = None
    for name, deg in (v.get("pose") or {}).items():
        pb = rig.pose.bones.get(name)
        if pb is None:
            raise SystemExit(f"unknown bone {name!r}; bones: {[b.name for b in rig.pose.bones]}")
        q = Euler([math.radians(float(a)) for a in deg], "XYZ").to_quaternion()
        pb.rotation_quaternion = pb.rotation_quaternion @ q
    bpy.context.view_layer.update()


def frame_of(v: dict):
    """Centre and size of what this view shows (the model as it is posed, or the asked box of its rest size)."""
    pts = [rest]
    if rig is not None:
        pts.append(np.array([p for pb in rig.pose.bones for p in bone_world(pb)]))
    allp = np.concatenate(pts)
    plo, phi = allp.min(0), allp.max(0)
    box = v.get("box")
    if box:
        u0, v0, u1, v1 = box
        x0, x1 = lo[0] + u0 * SIZE[0], lo[0] + u1 * SIZE[0]
        z0, z1 = hi[2] - v1 * H, hi[2] - v0 * H
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (plo[1], phi[1]) for z in (z0, z1)])
        return corners, 1.1
    corners = np.array([[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1]) for z in (plo[2], phi[2])])
    return corners, 1.12


files = []
for k, v in enumerate(VIEWS):
    pose_for(v)
    mode = v.get("shading") or "textured"
    set_shading(mode, v.get("bone"))
    if mode == "skeleton":
        draw_bones()
    else:
        clear_bone_objs()
    corners, pad = frame_of(v)
    center = Vector(((corners.min(0) + corners.max(0)) / 2).tolist())
    a, e = math.radians(float(v.get("yaw", 0))), math.radians(float(v.get("elev", 8)))
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))  # the model faces -Y
    cam.location = center + d * H * 8
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    inv = cam.matrix_world.inverted()
    local = np.array([(inv @ Vector(p.tolist()))[:2] for p in corners])
    span = local.max(0) - local.min(0)
    cam.data.ortho_scale = float(max(span)) * pad / max(float(v.get("zoom", 1.0)), 0.05) or 1.0
    mid = (local.max(0) + local.min(0)) / 2
    cam.data.shift_x = float(mid[0] / cam.data.ortho_scale)
    cam.data.shift_y = float(mid[1] / cam.data.ortho_scale)
    path = f"{prefix}.{k}.png"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    files.append(path)

with open(f"{prefix}.info.json", "w", encoding="utf-8") as f:
    json.dump({**info, "files": files}, f)
print("VIEW_OK", flush=True)
