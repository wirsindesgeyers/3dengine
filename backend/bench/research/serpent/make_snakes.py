"""Synthetic limbless bodies for the serpent rig (Blender headless).

    blender -b --factory-startup --python make_snakes.py -- <out_dir>

Writes:
  snake_s.glb      S-shaped snake lying on the ground, head bulge + neck + tapering tail
  snake_coil.glb   the same body in a flat spiral whose coils touch (weights must not bleed across)
  snake_cobra.glb  S-shaped body with the front third reared up
  worm.glb         blunt worm, both ends the same size (head end is a coin toss, must still rig)
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
L = 3.0  # body length (m)


def radius(t, kind):
    if kind == "worm":
        return 0.07 * (0.35 + 0.65 * math.sin(math.pi * min(max(t, 0.02), 0.98)) ** 0.4)
    # t = 0 snout .. 1 tail tip
    head = 0.085 * math.exp(-((t - 0.035) / 0.03) ** 2)
    body = 0.06 * min(1.0, t / 0.08) ** 0.5 * (1 - t) ** 0.7
    return max(0.004, max(head, body) + 0.012 * (1 - t))


def path(kind, n=240):
    pts = []
    if kind == "coil":
        for i in range(n):  # Archimedean spiral, gap = 2 x body radius -> coils touch
            th = 0.7 + 12.4 * i / (n - 1)  # ~3 m of body, turns 0.11 m apart: thick parts touch
            r = 0.12 + 0.0175 * th
            pts.append(Vector((r * math.cos(th), r * math.sin(th), 0)))
        pts.reverse()  # head on the outside
    else:
        for i in range(n):
            u = i / (n - 1)
            pts.append(Vector((0.45 * math.sin(2 * math.pi * 1.1 * u), -L / 2 + L * 0.8 * u, 0)))
            if kind == "cobra" and u < 0.3:
                pts[-1].z = 0.9 * (0.3 - u) ** 1.3
        seg = [(pts[i + 1] - pts[i]).length for i in range(n - 1)]
        s = sum(seg)
        return [p * (L / s) for p in pts]
    return pts


def tube(name, kind):
    pts = path(kind if kind in ("coil", "cobra") else "s")
    n, ring = len(pts), 20
    bm = bmesh.new()
    rings = []
    up = Vector((0, 0, 1))
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        side = d.cross(up)
        if side.length < 1e-6:
            side = Vector((1, 0, 0))
        side.normalize()
        nrm = side.cross(d).normalized()
        r = radius(i / (n - 1), kind)
        flat = 0.8  # snakes are a little flatter than round
        rings.append([bm.verts.new(p + r * (math.cos(a) * side + flat * math.sin(a) * nrm))
                      for a in (2 * math.pi * k / ring for k in range(ring))])
    for i in range(n - 1):
        for k in range(ring):
            bm.faces.new((rings[i][k], rings[i][(k + 1) % ring], rings[i + 1][(k + 1) % ring], rings[i + 1][k]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    zmin = min(v.co.z for v in me.vertices)
    for v in me.vertices:
        v.co.z -= zmin
    return ob


bpy.ops.wm.read_factory_settings(use_empty=True)
for name, kind in (("snake_s", "s"), ("snake_coil", "coil"), ("snake_cobra", "cobra"), ("worm", "worm")):
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    ob = tube(name, kind)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, f"{name}.glb"), export_format="GLB", use_selection=True)
    print("wrote", name, len(ob.data.vertices))
