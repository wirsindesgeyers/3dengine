"""Find loose bits of a mesh that float away from the body (shape-model debris, the ends of a cut
bridge between hand and knee...). Pure numpy, so it runs in any worker env and inside Blender.

    keep = debris_mask(verts, faces)   # bool per face, False = drop it

A piece is debris when it is small next to the main body and does not touch it. The vertex soup is
welded by position first, so UV seams and split normals do not break a piece into many.
"""

from __future__ import annotations

import numpy as np


def _components(faces: np.ndarray, n_verts: int) -> np.ndarray:
    """Connected component label per face (faces sharing a vertex are connected)."""
    parent = np.arange(n_verts)

    def find(a: np.ndarray) -> np.ndarray:
        while True:
            p = parent[a]
            if np.array_equal(p, a):
                return a
            parent[a] = parent[p]  # path halving
            a = parent[a]

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    for _ in range(64):  # label propagation until nothing changes
        ra, rb = find(edges[:, 0].copy()), find(edges[:, 1].copy())
        diff = ra != rb
        if not diff.any():
            break
        lo, hi = np.minimum(ra[diff], rb[diff]), np.maximum(ra[diff], rb[diff])
        np.minimum.at(parent, hi, lo)
    roots = find(np.arange(n_verts))
    return np.unique(roots[faces[:, 0]], return_inverse=True)[1]


def _min_dist(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> float:
    best = np.inf
    for i in range(0, len(a), chunk):
        d = ((a[i:i + chunk, None, :] - b[None, :, :]) ** 2).sum(-1)
        best = min(best, float(d.min()))
    return float(np.sqrt(best))


def connected_components(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Weld coincident vertices and return `(comp_per_face, area_per_comp, main_comp_idx)`."""
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    if len(faces) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.float64), 0
    size = float(np.ptp(verts, axis=0).max()) or 1.0
    q = np.round(verts / (size * 1e-5)).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.ravel()
    comp = _components(weld[faces], int(weld.max()) + 1)
    n = int(comp.max()) + 1
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    comp_area = np.bincount(comp, weights=area, minlength=n)
    return comp, comp_area, int(comp_area.argmax())


def debris_mask(verts: np.ndarray, faces: np.ndarray, *, max_share: float = 0.04, min_gap: float = 0.012,
                box: tuple[float, float, float, float] | None = None, box_share: float = 0.2,
                up: int = 1) -> tuple[np.ndarray, list[dict]]:
    """-> (keep per face, removed pieces [{faces, share, gap}]).

    max_share  a piece bigger than this share of the surface area is never debris
    min_gap    ...and it must float at least this far from the main body (share of the height)
    box        (u0, v0, u1, v1) on the front view (0..1, top-left origin, x across, `up` axis
               upward): every small piece whose centre falls inside goes, touching or not, up to
               `box_share` of the area
    """
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    keep = np.ones(len(faces), bool)
    if len(faces) < 8:
        return keep, []
    height = float(np.ptp(verts[:, up])) or (float(np.ptp(verts, axis=0).max()) or 1.0)
    comp, comp_area, main = connected_components(verts, faces)
    n = len(comp_area)
    if n < 2:
        return keep, []
    total = float(comp_area.sum()) or 1.0
    big = comp_area / total > max_share  # the body and other real parts (a sword, a second leg...)
    body_v = np.unique(faces[np.isin(comp, np.where(big)[0])])
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(verts[body_v])

        def gap_of(pts: np.ndarray) -> float:
            return float(tree.query(pts, k=1)[0].min())
    except ImportError:  # Blender's Python: exact, chunked brute force
        body_pts = verts[body_v]

        def gap_of(pts: np.ndarray) -> float:
            return _min_dist(pts, body_pts)

    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(n + 1))

    if box is not None:
        x = 0 if up != 0 else 2
        lo, hi = verts.min(0), verts.max(0)
        side = max(hi[x] - lo[x], hi[up] - lo[up]) * 1.08
        xc, yc = (lo[x] + hi[x]) / 2, (lo[up] + hi[up]) / 2
        u0, v0, u1, v1 = box

    removed = []
    for c in range(n):
        if c == main:
            continue
        share = comp_area[c] / total
        if share > max(max_share, box_share if box is not None else 0):
            continue
        fi = order[bounds[c]:bounds[c + 1]]
        pts = verts[np.unique(faces[fi])]
        in_box = False
        if box is not None and share <= box_share:
            ctr = pts.mean(0)
            u = (ctr[x] - (xc - side / 2)) / side
            v = ((yc + side / 2) - ctr[up]) / side
            in_box = u0 <= u <= u1 and v0 <= v <= v1
        if not in_box and big[c]:
            continue
        gap = gap_of(pts) / height
        if in_box or gap >= min_gap:
            keep[fi] = False
            removed.append({"faces": int(len(fi)), "share": round(float(share), 5), "gap": round(gap, 4),
                            "center": [round(float(t), 4) for t in pts.mean(0)], "in_box": in_box})
    return keep, removed
