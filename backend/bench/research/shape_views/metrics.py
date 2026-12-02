"""Reconstruction error vs the ground-truth mesh, for each variant in results/.

Both meshes are centered and scaled to a unit bounding-box diagonal, then aligned (4 turns about
the up axis as starting points + ICP with scale). Reported, as % of the diagonal:
  chamfer  mean distance surface<->surface, both ways (lower is better)
  F@1%     share of points within 1% of the other surface, harmonic mean of both ways (higher is better)
  F@2.5%   same at 2.5%
"""
import glob
import json
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
N = 30000


def norm(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m = m.copy()
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2)
    m.apply_scale(1.0 / np.linalg.norm(hi - lo))
    return m


def load_gt(aid: str) -> trimesh.Trimesh:
    g = glob.glob(os.path.join(HERE, "gt", aid, "*.gltf"))[0]
    return norm(trimesh.load(g, force="mesh"))


def fscore(da, db, t):
    p, r = (da < t).mean(), (db < t).mean()
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def compare(gt: trimesh.Trimesh, rec: trimesh.Trimesh) -> dict:
    pg = gt.sample(N, return_index=False)
    pr = rec.sample(N, return_index=False)
    best = None
    for k in range(4):  # starting turns about Y (glTF up)
        c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        init = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])
        mat, moved, cost = trimesh.registration.icp(pr, pg, initial=init, threshold=1e-6, max_iterations=60,
                                                    reflection=False, translation=True, scale=True)
        if best is None or cost < best[2]:
            best = (mat, moved, cost)
    moved = best[1]
    da, _ = cKDTree(pg).query(moved)  # reconstruction -> ground truth (accuracy)
    db, _ = cKDTree(moved).query(pg)  # ground truth -> reconstruction (completeness)
    return {"chamfer": round(100 * (da.mean() + db.mean()) / 2, 2), "F@1%": round(100 * fscore(da, db, 0.01), 1),
            "F@2.5%": round(100 * fscore(da, db, 0.025), 1)}


def main() -> None:
    variants = sys.argv[1:] or sorted(d for d in os.listdir(os.path.join(HERE, "results")) if d != "seeds")
    assets = sorted(os.path.basename(d) for d in glob.glob(os.path.join(HERE, "views", "*")))
    table = {}
    for a in assets:
        gt = load_gt(a)
        table[a] = {v: compare(gt, norm(trimesh.load(os.path.join(HERE, "results", v, f"{a}.glb"), force="mesh")))
                    for v in variants}
        print(a, table[a], flush=True)
    mean = {v: {k: round(float(np.mean([table[a][v][k] for a in assets])), 2) for k in ("chamfer", "F@1%", "F@2.5%")}
            for v in variants}
    print("MÉDIA", mean)
    json.dump({"per_asset": table, "mean": mean}, open(os.path.join(HERE, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
