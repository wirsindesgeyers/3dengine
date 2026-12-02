"""Idea 1, offline: the turnaround sheet (1 image call, already made) as the texture of the straight
sides. Each panel is fitted to its side's silhouette with the worker's own _align; sides the sheet
does not cover (top, slanted) come from the earlier per-side painting (transfer), standing in for the
extra calls they would need. Writes reuse_dir paintings, then texture_faces builds the atlas with zero
API calls.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))  # repo root
sys.path[:0] = [os.path.join(ROOT, "workers"), os.path.join(ROOT, "workers", "texture_faces")]
os.environ.setdefault("HARNESS_STORAGE", os.path.join(ROOT, "storage"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

import main as tf  # noqa: E402  (texture_faces/main.py)
from turnaround import panel_for, split_sheet  # noqa: E402
from views import assign_faces, choose_views, crease_normals, frame, render_texture, template  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
MESH = os.path.join(FIX, "mesh_clean.glb")  # arcade cabinet after denoise + planes + primitives
OLD = os.path.join(FIX, "painted_per_side.glb")  # Gemini per-side painting (6 calls), for the uncovered sides
SHEET = os.path.join(FIX, "turnaround_sheet.png")  # 1 call to gpt-image-2.5-sunburst, medium
OUT = os.path.join(HERE, "out", "paintings")
os.makedirs(OUT, exist_ok=True)

mesh = trimesh.load(MESH, force="mesh")
mesh.merge_vertices()
V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
normals, areas = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
views = choose_views(normals, areas, max_views=7)
fr = frame(V, views, tf.AI_N)
owner, ids = assign_faces(V, F, normals, areas, views, fr)
cnorm = crease_normals(V, F)
panels = dict(zip(("front", "right", "back", "left"), split_sheet(np.asarray(Image.open(SHEET).convert("RGB")))))
old = trimesh.load(OLD, force="mesh", process=False)
tex = np.asarray(old.visual.material.baseColorTexture.convert("RGB"))

report = []
for k, vw in enumerate(views):
    if not len(vw.faces):
        continue
    tpl, sil = template(V, F, normals, vw, fr, k, ids[k], corner_normals=cnorm)
    panel = panel_for(vw.name, panels)
    if panel is not None:
        img, iou = tf._align(panel, sil)
        src = f"folha (IoU {iou:.3f})"
    else:
        r, have = render_texture(np.asarray(old.vertices), np.asarray(old.faces), np.asarray(old.visual.uv), tex, vw, fr, k)
        img, src = tf._bleed(r, have), "pintura anterior"
    Image.fromarray(img).save(os.path.join(OUT, tf._paint_name(vw.name)))
    report.append((vw.name, round(vw.share, 3), src))
for r in report:
    print(r)

params = json.load(open(os.path.join(FIX, "paint_params.json"), encoding="utf-8"))
params.update(mesh=MESH, image=os.path.join(FIX, "reference_rgba.png"), refs=[], reuse_dir=OUT, turnaround=False)
pj = os.path.join(HERE, "out", "params.json")
json.dump(params, open(pj, "w", encoding="utf-8"))
py = os.path.join(ROOT, "workers", "envs", "gpu", ".venv", "Scripts", "python.exe")
r = subprocess.run([py, os.path.join(HERE, "..", "tools", "run_stage.py"), "texture_faces", os.path.join(HERE, "out", "model"), pj],
                   capture_output=True, text=True)
print(r.stdout[-400:])
