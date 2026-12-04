"""Reconstruction error vs the ground-truth mesh, for each variant in results/.

Both meshes are centered and scaled to a unit bounding-box diagonal, then aligned (12 turns about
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


def _turn(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def _icp(pr, pg, init, iterations):
    return trimesh.registration.icp(pr, pg, initial=init, threshold=1e-6, max_iterations=iterations,
                                    reflection=False, translation=True, scale=True)


def compare(gt: "trimesh.Trimesh | np.ndarray", rec: trimesh.Trimesh, yaws: int = 12, seed: int = 0) -> dict:
    """Deterministic (seeded sampling). Reconstructions can come out in the input view's frame (yawed
    by any angle) and ICP falls into local minima, so every start is tried coarsely and the three
    best are refined; the one with the lowest chamfer wins. `gt` may be surface points already
    sampled (and normalised), as the hard set does to leave out hidden surfaces."""
    if isinstance(gt, np.ndarray):
        pg = gt[np.random.default_rng(seed).permutation(len(gt))[:N]]
    else:
        pg = trimesh.sample.sample_surface(gt, N, seed=seed)[0]
    pr = trimesh.sample.sample_surface(rec, N, seed=seed + 1)[0]
    pg, pr = np.asarray(pg), np.asarray(pr)
    gt_tree = cKDTree(pg)

    def chamfer(moved, tree_pts=None):
        da, _ = gt_tree.query(moved)  # reconstruction -> ground truth (accuracy)
        db, _ = cKDTree(moved).query(pg if tree_pts is None else tree_pts)  # ground truth -> reconstruction
        return da, db

    coarse = []
    for k in range(yaws):  # starting turns about Y (glTF up)
        mat = _icp(pr[::10], pg[::10], _turn(k * 360 / yaws), 40)[0]
        moved = trimesh.transform_points(pr[::10], mat)
        da, db = chamfer(moved, pg[::10])
        coarse.append((da.mean() + db.mean(), k, mat))
    best = None
    for _, _, mat in sorted(coarse, key=lambda t: t[:2])[:3]:
        moved = _icp(pr, pg, mat, 60)[1]
        da, db = chamfer(moved)
        if best is None or da.mean() + db.mean() < best[0].mean() + best[1].mean():
            best = (da, db)
    da, db = best
    return {"chamfer": round(float(100 * (da.mean() + db.mean()) / 2), 3), "F@1%": round(float(100 * fscore(da, db, 0.01)), 1),
            "F@2.5%": round(float(100 * fscore(da, db, 0.025)), 1),
            # of the real surface, how much got built; of what got built, how much is real
            "recall": round(float(100 * (db < 0.025).mean()), 1), "precision": round(float(100 * (da < 0.025).mean()), 1)}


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
