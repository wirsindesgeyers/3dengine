"""Left-right symmetrization: the shape model's noise is random, most props are mirror images.

The object faces +Z with Y up, so its mirror plane (if it has one) is x = c. For every vertex we
look for its twin on the mirrored surface; where one exists within `tol` (a share of the object's
size), the vertex moves halfway to it, so both sides end up as the average of the two. Parts with
no twin (the hose on one side of a fuel pump, a handle) are left alone, and the move fades out
smoothly as the distance to the twin grows, so there is no seam between the two.

Averaging two independent noisy copies of the same surface halves the noise energy; the mirror
also lines features up (two buttons at the same height, a straight center line) so the result
reads as designed rather than molded.

Measured (2026-12-02, 5 library props, after denoise + plane snap): bumpiness changed by -0.14 to
+0.05 degrees, i.e. no real gain once `planar.denoise` has run. Kept opt-in (`symmetry` param) for
cases where alignment of the two halves matters more than noise.
"""

from __future__ import annotations

import numpy as np


def _mirror_score(points: np.ndarray, c: float, tol: float) -> tuple[float, np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    mirrored = points.copy()
    mirrored[:, 0] = 2 * c - mirrored[:, 0]
    d, idx = cKDTree(points).query(mirrored)
    return float((d < tol).mean()), d, idx


def symmetrize(vertices: np.ndarray, faces: np.ndarray, tol: float = 0.012, min_share: float = 0.6,
               iterations: int = 2) -> tuple[np.ndarray, dict]:
    """Vertices pulled towards their mirror twins, and stats. Nothing changes when less than
    `min_share` of the surface has a twin (the object is not symmetric)."""
    import trimesh

    V = np.asarray(vertices, np.float64).copy()
    mesh = trimesh.Trimesh(V, faces, process=False)
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    t = tol * diag
    pts, fid = trimesh.sample.sample_surface_even(mesh, 20000, seed=0)
    pts = np.asarray(pts)
    side = np.abs(np.asarray(mesh.face_normals)[fid, 0]) > 0.35
    # the plane: only surfaces facing left or right tell where it is (a top or a front maps onto
    # itself under any mirror x = c). Scan positions around the box center, keep the one with the
    # most left/right surface matching its twin, then refine on the matched pairs.
    lo, hi = mesh.bounds
    mid, width = float(lo[0] + hi[0]) / 2, float(hi[0] - lo[0])
    probe = pts[side] if side.sum() > 200 else pts
    best_c, best = mid, -1.0
    for c in mid + np.linspace(-0.08, 0.08, 33) * width:
        sc = _mirror_score(probe, c, t)[0]
        if sc > best:
            best_c, best = c, sc
    c = best_c
    _, d, idx = _mirror_score(probe, c, t)
    ok = d < t
    if ok.sum() > 50:
        c = float(np.median((probe[ok, 0] + probe[idx[ok], 0]) / 2))
    share, _, _ = _mirror_score(pts, c, t)
    stats = {"symmetric": bool(share >= min_share), "mirror_share": round(share, 3), "plane_x": round(c, 5)}
    if share < min_share:
        return V, stats

    from scipy.spatial import cKDTree

    moved = np.zeros(len(V), bool)
    for _ in range(iterations):
        m = trimesh.Trimesh(V, faces, process=False)
        q = V.copy()
        q[:, 0] = 2 * c - q[:, 0]  # mirrored vertices
        nq = np.asarray(m.vertex_normals).copy()
        nq[:, 0] = -nq[:, 0]
        dist, idx = cKDTree(q).query(V)
        # point-to-plane twin: only the offset along the surface normal is averaged, which is where
        # the noise lives (sliding along the surface would only shuffle triangles)
        n = nq[idx]
        facing = (n * np.asarray(m.vertex_normals)).sum(1) > 0.5  # a twin must face the same way
        off = ((q[idx] - V) * n).sum(1)
        w = np.clip(1 - dist / t, 0, 1) ** 2 * 0.5 * facing  # halfway when the twin is right there
        V += n * (off * w)[:, None]
        moved |= w > 0.05
    # the center line itself sits on the plane
    on_plane = np.abs(V[:, 0] - c) < 0.15 * t
    V[on_plane, 0] = c
    stats["vertices_mirrored"] = int(moved.sum())
    return V, stats
