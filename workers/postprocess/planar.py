"""Hard-surface simplification: crisp flat faces and straight edges from a blobby dense mesh.

The shape model outputs a smooth marching-cubes surface: a box comes out with rounded,
slightly wavy sides, and plain quadric decimation keeps that waviness with fewer triangles
(the "melted" low-poly look). This module finds the flat regions first and snaps the
surface onto them, so decimation afterwards has true planes to collapse:

1. region growing over face normals: faces join a region while they stay within
   `angle` degrees of its mean normal (curved parts split into facets, the low-poly look);
2. shallow detail lying on a big flat region (the keys of a keyboard, an engraved logo,
   embossed letters) is flattened into it, when every vertex of the detail is within
   `relief` (fraction of the object's size) of the plane: that detail belongs in the
   texture, not in the triangles;
3. every vertex moves onto the plane(s) of the big regions around it: on one plane it is
   projected, between two it lands on their edge, at three on their corner (least squares,
   with a small pull towards where it was so near-parallel planes stay stable).
"""

from __future__ import annotations

from collections import deque

import numpy as np


def _regions(normals: np.ndarray, areas: np.ndarray, adjacency: np.ndarray, angle: float) -> np.ndarray:
    """Face -> region id, grown from the largest faces outward."""
    n = len(normals)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in adjacency:
        nbrs[a].append(b)
        nbrs[b].append(a)
    cos_t = np.cos(np.radians(angle))
    label = np.full(n, -1, np.int64)
    rid = 0
    for seed in np.argsort(-areas):
        if label[seed] >= 0:
            continue
        label[seed] = rid
        acc = normals[seed] * areas[seed]
        mean = normals[seed]
        q = deque([seed])
        while q:
            f = q.popleft()
            for g in nbrs[f]:
                if label[g] < 0 and float(normals[g] @ mean) >= cos_t:
                    label[g] = rid
                    acc = acc + normals[g] * areas[g]
                    mean = acc / max(np.linalg.norm(acc), 1e-12)
                    q.append(g)
        rid += 1
    return label


def denoise(vertices: np.ndarray, faces: np.ndarray, normal_iters: int = 25, vertex_iters: int = 25,
            sigma_r: float = 0.3) -> np.ndarray:
    """Edge-preserving smoothing (bilateral normal filtering, Zheng et al. 2011, then the vertex
    update of Sun et al. 2007). The shape model's waviness is a slow drift of the face normals
    of a few degrees; real edges are tens of degrees. Averaging each normal with its neighbours
    weighted by how similar they are flattens the drift and leaves the edges alone, so the
    region growing afterwards finds whole sides instead of thousands of slivers.

    sigma_r  normal-difference scale (|n_i - n_j|): 0.3 keeps creases above ~20 degrees
    """
    import scipy.sparse as sp

    V = np.asarray(vertices, np.float64).copy()
    F = np.asarray(faces, np.int64)
    nf, nv = len(F), len(V)
    inc = sp.csr_matrix((np.ones(nf * 3), (np.repeat(np.arange(nf), 3), F.ravel())), shape=(nf, nv))
    ring = (inc @ inc.T).tocoo()  # faces sharing at least one vertex
    i, j = ring.row, ring.col

    def geometry(V):
        tri = V[F]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) / 2
        n = cr / np.maximum(2 * area[:, None], 1e-20)
        return tri.mean(1), n, area

    c, n, area = geometry(V)
    off = i != j
    sigma_s = float(np.linalg.norm(c[i[off]] - c[j[off]], axis=1).mean()) or 1e-6
    ws = area[j] * np.exp(-((c[i] - c[j]) ** 2).sum(1) / (2 * sigma_s**2))
    for _ in range(normal_iters):
        wr = np.exp(-((n[i] - n[j]) ** 2).sum(1) / (2 * sigma_r**2))
        W = sp.csr_matrix((ws * wr, (i, j)), shape=(nf, nf))
        m = W @ n
        n = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-20)

    # move the vertices so each face takes the filtered normal (orientation-preserving)
    vf = inc.T.tocsr()  # vertex -> faces
    count = np.maximum(np.asarray(vf.sum(1)).ravel(), 1)
    fv_f = np.repeat(np.arange(nf), 3)
    fv_v = F.ravel()
    for _ in range(vertex_iters):
        cen = V[F].mean(1)
        proj = (n[fv_f] * (cen[fv_f] - V[fv_v])).sum(1)
        delta = np.zeros_like(V)
        np.add.at(delta, fv_v, n[fv_f] * proj[:, None])
        V += delta / count[:, None]
    return V


def _fit_plane(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Weighted least-squares plane: (unit normal, offset d) with n.x = d."""
    w = weights / max(weights.sum(), 1e-12)
    c = (points * w[:, None]).sum(0)
    cov = ((points - c) * w[:, None]).T @ (points - c)
    _, vecs = np.linalg.eigh(cov)
    n = vecs[:, 0]
    return n, float(n @ c)


def _is_curved(normals: np.ndarray, centers: np.ndarray, areas: np.ndarray, n_fit: np.ndarray,
               explained: float = 0.6, turn: float = 12.0) -> bool:
    """A region grown within `angle` degrees is either a noisy plane or a slice of a curve. On a
    curve the normal turns steadily with position; on a noisy plane it wanders at random. So:
    regress the normal deviation on position; curved = the fit explains most of it AND the
    normal turns by more than `turn` degrees across the region. Measured after `denoise`: the
    rim slices of a clock explain ~0.9 with ~28 degrees of turn, the flat faces of a fuel pump
    0.05-0.45 with ~1-11 degrees."""
    n_fit = n_fit if float(normals.mean(0) @ n_fit) > 0 else -n_fit
    dn = normals - n_fit
    x = centers - centers.mean(0)
    X = np.hstack([x, np.ones((len(x), 1))])
    w = np.sqrt(areas)[:, None]
    B, *_ = np.linalg.lstsq(X * w, dn * w, rcond=None)
    sst = float((areas[:, None] * (dn - np.average(dn, 0, areas)) ** 2).sum())
    ssr = float((areas[:, None] * (dn - X @ B) ** 2).sum())
    r2 = 1 - ssr / max(sst, 1e-20)
    total_turn = np.degrees(2 * np.linalg.norm(x @ B[:3], axis=1).max())
    return r2 > explained and total_turn > turn


def _fit_cylinder(points: np.ndarray, normals: np.ndarray, weights: np.ndarray):
    """(axis, point on axis, radius, rms) or None. The axis is the direction every normal of a
    cylinder is perpendicular to; the section is then a least-squares circle."""
    M = (normals * weights[:, None]).T @ normals / max(weights.sum(), 1e-12)
    vals, vecs = np.linalg.eigh(M)
    if vals[0] > 0.03:  # the normals do not all lie in one plane: not a cylinder
        return None
    axis = vecs[:, 0]
    e1 = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    xy = np.stack([points @ e1, points @ e2], 1)
    A = np.hstack([2 * xy, np.ones((len(xy), 1))])
    sol, *_ = np.linalg.lstsq(A * np.sqrt(weights)[:, None], (xy**2).sum(1) * np.sqrt(weights), rcond=None)
    cx, cy, c = sol
    r = float(np.sqrt(max(c + cx * cx + cy * cy, 0)))
    rms = float(np.sqrt(np.average((np.linalg.norm(xy - [cx, cy], axis=1) - r) ** 2, weights=weights)))
    return axis, cx * e1 + cy * e2, r, rms


def _fit_sphere(points: np.ndarray, weights: np.ndarray):
    A = np.hstack([2 * points, np.ones((len(points), 1))])
    sol, *_ = np.linalg.lstsq(A * np.sqrt(weights)[:, None], (points**2).sum(1) * np.sqrt(weights), rcond=None)
    center = sol[:3]
    r = float(np.sqrt(max(sol[3] + center @ center, 0)))
    rms = float(np.sqrt(np.average((np.linalg.norm(points - center, axis=1) - r) ** 2, weights=weights)))
    return center, r, rms


def fit_primitives(vertices: np.ndarray, faces: np.ndarray, curved_faces: np.ndarray, normals: np.ndarray,
                   areas: np.ndarray, adjacency: np.ndarray, locked: np.ndarray, diag: float) -> tuple[np.ndarray, int]:
    """Curved patches (connected curved faces) that are a cylinder or a sphere within a small
    error get their vertices projected onto it: a clock rim becomes a true circle instead of the
    shape model's slightly wobbly one. Vertices already on a plane (`locked`) stay. Returns
    (vertices, number of patches fitted)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    out = vertices.copy()
    idx = np.nonzero(curved_faces)[0]
    if len(idx) < 8:
        return out, 0
    pos = -np.ones(len(faces), np.int64)
    pos[idx] = np.arange(len(idx))
    both = curved_faces[adjacency[:, 0]] & curved_faces[adjacency[:, 1]]
    a, b = pos[adjacency[both, 0]], pos[adjacency[both, 1]]
    g = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(idx), len(idx)))
    _, comp = connected_components(g, directed=False)
    fitted = 0
    for c in np.unique(comp):
        fs = idx[comp == c]
        if len(fs) < 8:
            continue
        vs = np.unique(faces[fs])
        vs = vs[~locked[vs]]
        if len(vs) < 6:
            continue
        P = vertices[vs]
        cyl = _fit_cylinder(vertices[faces[fs]].mean(1), normals[fs], areas[fs])
        if cyl is not None:
            axis, center, r, rms = cyl
            if r < diag and rms < min(0.004 * diag, 0.04 * r):
                rel = P - center
                along = rel @ axis
                radial = rel - along[:, None] * axis
                rn = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
                out[vs] = center + along[:, None] * axis + radial / rn * r
                fitted += 1
                continue
        center, r, rms = _fit_sphere(vertices[faces[fs]].mean(1), areas[fs])
        if r < 0.6 * diag and rms < min(0.004 * diag, 0.04 * r):
            d = P - center
            out[vs] = center + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12) * r
            fitted += 1
    return out, fitted


def snap_to_planes(vertices: np.ndarray, faces: np.ndarray, angle: float = 12.0, big: float = 0.004,
                   relief: float = 0.025, pull: float = 0.05, keep_curves: bool = False) -> tuple[np.ndarray, dict]:
    """New vertex positions (same faces) and stats. See the module docstring.

    angle   max deviation from a region's mean normal, degrees
    big     a region counts as a plane when its area is at least this share of the total
    relief  max height of detail flattened into a plane, as a share of the bounding-box diagonal
    pull    weight of the original position in the least-squares snap (vs 1 per plane)
    keep_curves  leave curved regions alone (the rim of a clock, a cylinder) instead of cutting
            them into flat facets. See `_is_curved`.
    """
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    normals = np.asarray(mesh.face_normals)
    areas = np.asarray(mesh.area_faces)
    total = float(areas.sum())
    label = _regions(normals, areas, np.asarray(mesh.face_adjacency), angle)
    nreg = int(label.max()) + 1
    reg_area = np.bincount(label, weights=areas, minlength=nreg)
    is_big = reg_area >= big * total

    centers = np.asarray(mesh.triangles_center)
    planes: dict[int, tuple[np.ndarray, float]] = {}
    curved = 0
    curved_reg = np.zeros(nreg, bool)
    for r in np.nonzero(is_big)[0]:
        sel = label == r
        n_r, d_r = _fit_plane(centers[sel], areas[sel])
        if keep_curves and _is_curved(normals[sel], centers[sel], areas[sel], n_r):
            is_big[r] = False
            curved_reg[r] = True
            curved += 1
            continue
        planes[int(r)] = (n_r, d_r)

    # region adjacency, to find the plane a small detail sits on
    adj = np.asarray(mesh.face_adjacency)
    la, lb = label[adj[:, 0]], label[adj[:, 1]]
    cross = la != lb
    reg_nbrs: dict[int, set[int]] = {}
    for a, b in zip(la[cross], lb[cross]):
        reg_nbrs.setdefault(int(a), set()).add(int(b))
        reg_nbrs.setdefault(int(b), set()).add(int(a))

    # 2. shallow detail: a connected group of small regions, flattened into the big plane it sits on
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    tol = relief * diag
    face_verts = faces
    merged_regions = 0
    seen: set[int] = set()
    for r0 in range(nreg):
        if is_big[r0] or r0 in seen:
            continue
        group, touching, q = [], set(), deque([r0])
        seen.add(r0)
        while q:
            r = q.popleft()
            group.append(r)
            for s in reg_nbrs.get(r, ()):
                if is_big[s]:
                    touching.add(s)
                elif s not in seen:
                    seen.add(s)
                    q.append(s)
        if not touching:
            continue
        gfaces = np.isin(label, group)
        gv = np.unique(face_verts[gfaces])
        best, best_h = None, np.inf
        for s in touching:
            n, d = planes[s]
            h = float(np.abs(vertices[gv] @ n - d).max())
            if h < best_h:
                best, best_h = s, h
        if best is not None and best_h <= tol:
            label[gfaces] = best
            merged_regions += len(group)

    # 3. snap: every vertex onto the planes of the big regions around it
    big_face = np.isin(label, list(planes))
    A = np.zeros((len(vertices), 3, 3))
    b = np.zeros((len(vertices), 3))
    hits = np.zeros(len(vertices), np.int64)
    for r, (n, d) in planes.items():
        fv = np.unique(face_verts[(label == r) & big_face])
        A[fv] += np.outer(n, n)
        b[fv] += n * d
        hits[fv] += 1
    moved = hits > 0
    A[moved] += pull * np.eye(3)
    b[moved] += pull * vertices[moved]
    out = vertices.copy()
    out[moved] = np.linalg.solve(A[moved], b[moved][..., None])[..., 0]
    # a corner of nearly parallel planes can still shoot far away: keep the move local
    step = np.linalg.norm(out - vertices, axis=1)
    far = step > 2 * tol
    out[far] = vertices[far]
    primitives = 0
    if keep_curves and curved:
        locked = np.zeros(len(vertices), bool)
        locked[moved & ~far] = True
        out, primitives = fit_primitives(out, faces, curved_reg[label], normals, areas, adj, locked, diag)
    stats = {
        "regions": nreg,
        "planes": len(planes),
        "plane_share": round(float(reg_area[is_big].sum() / max(total, 1e-12)), 3),
        "curved_kept": curved,
        "primitives_fitted": primitives,
        "detail_flattened": merged_regions,
        "vertices_snapped": int(moved.sum() - far.sum()),
    }
    return out, stats
