"""Idea 2 experiment: N seeds per object (2mini, 3/4 view), score each candidate by silhouette IoU
against the input image (camera found by search, as in production where it is unknown), and check
whether the pick has lower error vs ground truth than seed 1234 (today's fixed seed).

usage: python seeds.py [n_seeds]   (needs views/ from render_all.py and gt/ from fetch_gt.py)
"""
# ruff: noqa: F821  -- torch, Image and pipe come from run_shape.py, exec'd below to reuse its loader
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pymeshlab
import trimesh

HERE = Path(__file__).parent
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = [sys.argv[0], "mini34"]  # run_shape.py reads the variant from argv
SEEDS = [1234, 1, 2, 3, 4, 5, 6, 7][:N_SEEDS]

# --- load the shape pipeline once (same loader as run_shape.py / workers/shape_hy3d) -------------
exec(compile((HERE / "run_shape.py").read_text(encoding="utf-8").split("out_dir = HERE")[0], "run_shape", "exec"))
from metrics import compare, load_gt, norm  # noqa: E402

S = 192


def mask_of(img_path: Path) -> np.ndarray:
    a = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(img_path).convert("RGBA"))[..., 3] > 127
    return square(a)


def square(m: np.ndarray) -> np.ndarray:
    """Crop to the mask, pad to a square, resize: IoU then ignores scale and position."""
    ys, xs = np.nonzero(m)
    if not len(ys):
        return np.zeros((S, S), bool)
    m = m[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = m.shape
    side = max(h, w)
    pad = np.zeros((side, side), np.uint8)
    pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = m
    return cv2.resize(pad, (S, S), interpolation=cv2.INTER_NEAREST) > 0


def silhouette(v: np.ndarray, f: np.ndarray, azim: float, elev: float) -> np.ndarray:
    a, e = np.radians(azim), np.radians(elev)
    d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])  # camera direction (Y up)
    up = np.array([0.0, 1.0, 0.0])
    u = np.cross(up, d)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    p = np.stack([v @ u, -(v @ w)], 1)
    p = (p - p.min(0)) / max(np.ptp(p, 0).max(), 1e-9) * (S * 4 - 1)
    img = np.zeros((S * 4, S * 4), np.uint8)
    for tri in p[f].astype(np.int32):
        cv2.fillConvexPoly(img, tri, 1)
    return square(img > 0)


def score(mesh: trimesh.Trimesh, target: np.ndarray) -> tuple[float, tuple]:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices, np.float64), face_matrix=np.asarray(mesh.faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=3000)
    v, f = ms.current_mesh().vertex_matrix(), ms.current_mesh().face_matrix()
    best = (-1.0, None)
    for elev in (0, 10, 20, 30, 40):
        for azim in range(0, 360, 10):
            s = silhouette(v, f, azim, elev)
            iou = (s & target).sum() / max((s | target).sum(), 1)
            if iou > best[0]:
                best = (float(iou), (azim, elev))
    return best


out = HERE / "results" / "seeds"
out.mkdir(parents=True, exist_ok=True)
rows = {}
for a in sorted(os.path.basename(d) for d in glob.glob(str(HERE / "views" / "*"))):
    img = Image.open(HERE / "views" / a / "threequarter.png").convert("RGBA")
    target = mask_of(HERE / "views" / a / "threequarter.png")
    gt = load_gt(a)
    cand = []
    for seed in SEEDS:
        t = time.perf_counter()
        mesh = pipe(image=img, num_inference_steps=5, guidance_scale=5.0, octree_resolution=256, num_chunks=20000,
                    generator=torch.Generator("cuda").manual_seed(seed), output_type="trimesh", enable_pbar=False)[0]
        gen_s = time.perf_counter() - t
        mesh.export(out / f"{a}_{seed}.glb")
        t = time.perf_counter()
        iou, cam = score(mesh, target)
        cand.append({"seed": seed, "iou": round(iou, 4), "cam": cam, "chamfer": float(compare(gt, norm(mesh))["chamfer"]),
                     "gen_s": round(gen_s, 1), "score_s": round(time.perf_counter() - t, 1)})
    pick = max(cand, key=lambda c: c["iou"])
    rows[a] = {"candidates": cand, "pick": pick["seed"], "pick_chamfer": pick["chamfer"],
               "fixed_chamfer": cand[0]["chamfer"], "oracle_chamfer": min(c["chamfer"] for c in cand)}
    print(a, json.dumps(rows[a]), flush=True)

agg = {k: round(float(np.mean([r[k] for r in rows.values()])), 3) for k in ("fixed_chamfer", "pick_chamfer", "oracle_chamfer")}
spread = round(float(np.mean([np.ptp([c["chamfer"] for c in r["candidates"]]) for r in rows.values()])), 3)
corr = float(np.mean([np.corrcoef([c["iou"] for c in r["candidates"]], [-c["chamfer"] for c in r["candidates"]])[0, 1]
                      for r in rows.values()]))
print("MEDIA", agg, "| spread médio entre sementes:", spread, "| correlação média IoU x (-chamfer):", round(corr, 2))
json.dump({"rows": rows, "mean": agg, "spread": spread, "corr": corr}, open(HERE / "seeds.json", "w"), indent=1)
