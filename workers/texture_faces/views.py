"""Geometry of per-face painting: which straight-on view paints each face, what each view looks
like (a line-art template for the image AI), and the UV atlas that maps every face back onto
its view. Pure numpy + OpenCV: no GPU, no network, testable on its own.

Conventions: the mesh is Y-up with its front facing +Z (the shape model's canonical pose after
postprocess). A view is an orthographic camera looking at the object along -d (d = the
direction the painted faces point to). In view images x grows to the right and y downwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FRONT = np.array([0.0, 0.0, 1.0])
UP = np.array([0.0, 1.0, 0.0])
AXES = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], np.float64)


@dataclass
class View:
    d: np.ndarray  # unit direction the faces of this view point to (the camera sits on that side)
    name: str  # front | back | right | left | top | bottom (+ " slanted")
    u: np.ndarray = field(default_factory=lambda: np.zeros(3))  # image right, in world space
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))  # image up, in world space
    faces: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    share: float = 0.0  # share of the surface area painted from this view


def _name(d: np.ndarray) -> str:
    """Name of a direction as the person looking at the object's front would say it."""
    labels = ("front", "back", "right", "left", "top", "bottom")
    dots = AXES @ d
    k = int(np.argmax(dots))
    return labels[k] + (" slanted" if dots[k] < np.cos(np.radians(20)) else "")


def _basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image right and up for a camera on side d looking at the object (never mirrored)."""
    if abs(d @ UP) < 0.9:
        up = UP
    else:  # looking down at the top (or up at the bottom): the front is at the image bottom (top)
        up = -FRONT if d @ UP > 0 else FRONT
    v = up - (up @ d) * d
    v /= np.linalg.norm(v)
    u = np.cross(-d, v)
    return u, v


def choose_views(normals: np.ndarray, areas: np.ndarray, max_views: int = 7, cone: float = 35.0,
                 min_share: float = 0.02, snap: float = 10.0) -> list[View]:
    """Directions that cover the surface: repeatedly take the direction whose cone holds the most
    unassigned area (its area-weighted mean normal), until little is left. Directions within
    `snap` degrees of an axis become that axis, so boxes get straight front/side/top views."""
    total = float(areas.sum()) or 1.0
    cos_c = np.cos(np.radians(cone))
    left = np.ones(len(normals), bool)
    dirs: list[np.ndarray] = []
    rng = np.random.default_rng(0)
    while len(dirs) < max_views and areas[left].sum() > min_share * total:
        idx = np.nonzero(left)[0]
        cand = idx if len(idx) <= 600 else rng.choice(idx, 600, replace=False, p=areas[idx] / areas[idx].sum())
        cands = np.vstack([normals[cand], AXES])
        score = ((normals[idx] @ cands.T) > cos_c).T.astype(np.float64) @ areas[idx]
        c = cands[int(np.argmax(score))]
        members = idx[normals[idx] @ c > cos_c]
        mean = (normals[members] * areas[members, None]).sum(0)
        d = mean / max(np.linalg.norm(mean), 1e-12)
        near = AXES @ d
        if near.max() > np.cos(np.radians(snap)):
            d = AXES[int(np.argmax(near))].astype(np.float64)
        if any(float(d @ e) > np.cos(np.radians(15)) for e in dirs):  # same view twice: just drop those faces
            left[members] = False
            continue
        dirs.append(d)
        left[normals @ d > cos_c] = False
    if not dirs:
        dirs = [FRONT.copy()]
    views = []
    for d in dirs:
        u, v = _basis(d)
        views.append(View(d=d, name=_name(d), u=u, v=v))
    return views


@dataclass
class Frame:
    """Shared orthographic framing: every view uses the same scale, so texel density is uniform."""
    N: int
    scale: float  # pixels per world unit
    centers: list[tuple[float, float]]  # per view, the projected center of the whole object


def frame(vertices: np.ndarray, views: list[View], N: int = 1024, fill: float = 0.82) -> Frame:
    extent, centers = 0.0, []
    for vw in views:
        x, y = vertices @ vw.u, vertices @ vw.v
        extent = max(extent, x.max() - x.min(), y.max() - y.min())
        centers.append(((x.max() + x.min()) / 2, (y.max() + y.min()) / 2))
    return Frame(N=N, scale=fill * N / max(extent, 1e-9), centers=centers)


def project(vertices: np.ndarray, vw: View, fr: Frame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates [n,2] and depth (bigger = closer to the camera) of vertices in view k."""
    cx, cy = fr.centers[k]
    px = (vertices @ vw.u - cx) * fr.scale + fr.N / 2
    py = fr.N / 2 - (vertices @ vw.v - cy) * fr.scale
    return np.stack([px, py], 1), vertices @ vw.d


def raster_ids(pix: np.ndarray, depth: np.ndarray, faces: np.ndarray, N: int, sub: int = 4) -> np.ndarray:
    """Face index + 1 visible at each pixel (0 = background), painter's algorithm far to near.
    Drawn with `sub` bits of sub-pixel precision so thin faces are not lost."""
    import cv2

    buf = np.zeros((N, N, 3), np.uint8)
    order = np.argsort(depth[faces].mean(1))
    pts = np.round(pix * (1 << sub)).astype(np.int32)
    for f in order:
        i = int(f) + 1
        cv2.fillPoly(buf, [pts[faces[f]]], (i & 255, (i >> 8) & 255, (i >> 16) & 255), lineType=cv2.LINE_8, shift=sub)
    return buf[..., 0].astype(np.int64) | (buf[..., 1].astype(np.int64) << 8) | (buf[..., 2].astype(np.int64) << 16)


def assign_faces(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, areas: np.ndarray, views: list[View],
                 fr: Frame) -> tuple[np.ndarray, list[np.ndarray]]:
    """Each face goes to the view that looks at it most squarely among those that actually see it
    (a recess or an overhang hides faces from the obvious view). Returns (view index per face,
    the face-id buffer of every view)."""
    ids = []
    seen = np.zeros((len(views), len(faces)), np.float64)
    for k, vw in enumerate(views):
        pix, depth = project(vertices, vw, fr, k)
        buf = raster_ids(pix, depth, faces, fr.N)
        ids.append(buf)
        counts = np.bincount(buf.ravel(), minlength=len(faces) + 1)[1:]
        tri = pix[faces]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        proj_area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2  # pixels, if unoccluded
        seen[k] = np.where(proj_area > 0.5, counts / np.maximum(proj_area, 1e-9), 0.0)
    facing = normals @ np.stack([vw.d for vw in views]).T  # [F, V]
    score = facing + 2.0 * (np.clip(seen.T, 0, 1) > 0.4) * (facing > 0.25)
    owner = np.argmax(score, 1)
    total = float(areas.sum()) or 1.0
    for k, vw in enumerate(views):
        vw.faces = np.nonzero(owner == k)[0]
        vw.share = float(areas[vw.faces].sum() / total)
    return owner, ids


def template(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, vw: View, fr: Frame, k: int,
             ids: np.ndarray, crease: float = 30.0, corner_normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What the image AI is asked to paint over: the object's silhouette in light gray, faces
    shaded a little by how much they turn away from the camera (so recesses and slopes read),
    and the creases between flat parts as dark lines. Returns (RGB uint8 [N,N,3], silhouette bool)."""
    import cv2

    N = fr.N
    sil = ids > 0
    img = np.full((N, N, 3), 255, np.uint8)
    face_of = np.clip(ids - 1, 0, None)
    if corner_normals is None:
        tone = 235 - 70 * (1 - np.clip(normals @ vw.d, 0, 1))  # squarely facing = light, oblique = darker
        img[sil] = np.clip(tone[face_of][sil], 0, 255).astype(np.uint8)[:, None]
    else:
        # smooth across curves (crease-angle normals): a flat tone per triangle drew a staircase of
        # grays on a clock rim, and the AI painted that staircase into the texture
        ys, xs = np.nonzero(sil)
        f = face_of[ys, xs]
        pix = project(vertices, vw, fr, k)[0]
        bc = barycentric(xs, ys, pix[faces[f]])
        n = (bc[:, :, None] * corner_normals.reshape(-1, 3, 3)[f]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        tone = 235 - 70 * (1 - np.clip(n @ vw.d, 0, 1))
        img[ys, xs] = np.clip(tone, 0, 255).astype(np.uint8)[:, None]
    # creases: pixel neighbours belonging to faces whose normals differ by more than `crease`
    edge = np.zeros((N, N), bool)
    cos_t = np.cos(np.radians(crease))
    for dy, dx in ((0, 1), (1, 0)):
        a, b = face_of[: N - dy, : N - dx], face_of[dy:, dx:]
        both = sil[: N - dy, : N - dx] & sil[dy:, dx:] & (a != b)
        diff = both & ((normals[a] * normals[b]).sum(-1) < cos_t)
        edge[: N - dy, : N - dx] |= diff
    # specks of crease from the mesh's leftover noise would come back painted as scratches
    n_lab, lab, st, _ = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_lab, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= N // 40
    edge = keep[lab]
    outline = sil & ~cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lines = cv2.dilate((edge | outline).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    img[lines] = (60, 60, 60)
    return img, sil


def pack(rects: list[tuple[int, int]], size: int, pad: int = 4) -> tuple[float, list[tuple[int, int]]]:
    """Shelf-pack rectangles (w, h in view pixels) into a size x size atlas at one common scale.
    Returns (scale, top-left corner of each rectangle in atlas pixels)."""

    def attempt(s: float):
        order = sorted(range(len(rects)), key=lambda i: -rects[i][1])
        x = y = shelf = 0
        pos: list[tuple[int, int]] = [(0, 0)] * len(rects)
        for i in order:
            w, h = int(np.ceil(rects[i][0] * s)) + 2 * pad, int(np.ceil(rects[i][1] * s)) + 2 * pad
            if w > size:
                return None
            if x + w > size:
                x, y, shelf = 0, y + shelf, 0
            if y + h > size:
                return None
            pos[i] = (x + pad, y + pad)
            x, shelf = x + w, max(shelf, h)
        return pos

    lo, hi = 0.01, 4.0
    best = None
    for _ in range(30):
        mid = (lo + hi) / 2
        got = attempt(mid)
        if got is None:
            hi = mid
        else:
            lo, best = mid, got
    if best is None:
        raise ValueError("as vistas não cabem no atlas")
    return lo, best


def islands(faces_of_view: np.ndarray, adjacency: np.ndarray) -> list[np.ndarray]:
    """The faces of one view split into edge-connected groups: each becomes its own UV island,
    so the atlas holds the painted parts and not the empty space between them."""
    sel = set(int(f) for f in faces_of_view)
    parent = {f: f for f in sel}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in adjacency:
        a, b = int(a), int(b)
        if a in sel and b in sel:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for f in sel:
        groups.setdefault(find(f), []).append(f)
    return [np.array(sorted(g), np.int64) for g in groups.values()]


def crease_normals(vertices: np.ndarray, faces: np.ndarray, angle: float = 35.0) -> np.ndarray:
    """Per-corner normals [F*3, 3] for the export: each corner averages (by area) the faces around
    its vertex that bend less than `angle` degrees from its own face. Real edges stay sharp; the
    flat sides read flat; curved parts (a clock rim) and the shape model's leftover millimetre
    bumps shade smooth instead of showing every triangle as a facet."""
    tri = vertices[faces]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 * area: area weighting
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-20)
    nf = len(faces)
    cos_t = np.cos(np.radians(angle))
    corner_f = np.repeat(np.arange(nf), 3)
    corner_v = faces.ravel()
    order = np.argsort(corner_v, kind="stable")
    sv = corner_v[order]
    starts = np.r_[0, np.nonzero(np.diff(sv))[0] + 1]
    ends = np.r_[starts[1:], len(sv)]
    out = np.zeros((nf * 3, 3))
    for a, b in zip(starts, ends):
        corners = order[a:b]  # corners at this vertex
        fs = corner_f[corners]
        same = (fn[fs] @ fn[fs].T) >= cos_t  # [k, k]: which faces smooth together
        acc = same.astype(np.float64) @ cr[fs]
        out[corners] = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-20)
    return out


def blend_views(normals: np.ndarray, vertices: np.ndarray, faces: np.ndarray, views: list[View], fr: Frame,
                ids: list[np.ndarray], paintings: dict[int, np.ndarray], power: float = 4.0) -> dict[int, np.ndarray]:
    """Each painted view with its oblique surfaces blended across the other paintings that see the
    same point. The AI paints every side on its own, so a curved strip (a clock rim, a bottle)
    seen by several views comes out in bands of different shades. Here every pixel takes the
    colors of all paintings that see its 3D point, weighted by facing**power: a face looked at
    squarely keeps its own painting (labels do not ghost), a 45-degree face mixes evenly, and the
    bands become a smooth transition."""
    N = fr.N
    keys = [k for k in paintings]
    D = np.stack([views[k].d for k in keys])  # [K, 3]
    out: dict[int, np.ndarray] = {}
    tri0 = vertices[faces[:, 0]]
    for k in keys:
        vw = views[k]
        buf = ids[k]
        ys, xs = np.nonzero(buf > 0)
        f = buf[ys, xs] - 1
        w = np.clip(normals[f] @ D.T, 0, 1) ** power  # [P, K]
        own = keys.index(k)
        if not len(f) or float((w.sum(1) - w[:, own]).max(initial=0)) < 1e-3:
            out[k] = paintings[k]
            continue
        # 3D point under each pixel: the orthographic ray meets the plane of the visible face
        cx, cy = fr.centers[k]
        u = (xs - N / 2) / fr.scale + cx
        v = (N / 2 - ys) / fr.scale + cy
        n = normals[f]
        nd = np.maximum(n @ vw.d, 1e-3)
        t = ((n * tri0[f]).sum(1) - u * (n @ vw.u) - v * (n @ vw.v)) / nd
        P = u[:, None] * vw.u + v[:, None] * vw.v + t[:, None] * vw.d
        w_own = np.maximum(w[:, own], 1e-6)  # never drop the view's own color entirely
        acc = paintings[k][ys, xs].astype(np.float64) * w_own[:, None]
        tot = w_own.copy()
        for j_i, j in enumerate(keys):
            if j == k:
                continue
            wj = w[:, j_i]
            sel = wj > 1e-3
            if not sel.any():
                continue
            cxj, cyj = fr.centers[j]
            px = np.round((P[sel] @ views[j].u - cxj) * fr.scale + N / 2).astype(int)
            py = np.round(N / 2 - (P[sel] @ views[j].v - cyj) * fr.scale).astype(int)
            inside = (px >= 0) & (px < N) & (py >= 0) & (py < N)
            idx = np.nonzero(sel)[0][inside]
            px, py = px[inside], py[inside]
            seen = ids[j][py, px] - 1 == f[idx]  # the same face is what that view shows there
            idx, px, py = idx[seen], px[seen], py[seen]
            acc[idx] += paintings[j][py, px].astype(np.float64) * wj[idx, None]
            tot[idx] += wj[idx]
        img = paintings[k].copy()
        img[ys, xs] = np.clip(acc / np.maximum(tot, 1e-9)[:, None], 0, 255).astype(np.uint8)
        out[k] = img
    return out


def barycentric(xs: np.ndarray, ys: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Barycentric weights [P, 3] of points (xs, ys) in 2D triangles tri [P, 3, 2] (clamped inside)."""
    a = tri[:, 0]
    v0, v1 = tri[:, 1] - a, tri[:, 2] - a
    v2 = np.stack([xs, ys], 1).astype(np.float64) - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bc = np.clip(np.stack([1 - v - w, v, w], 1), 0, 1)
    return bc / np.maximum(bc.sum(1, keepdims=True), 1e-12)


def render_texture(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, tex: np.ndarray, vw: View, fr: Frame,
                   k: int) -> tuple[np.ndarray, np.ndarray]:
    """An already textured mesh seen from view k (same framing as the new mesh): (RGB, mask).
    Used to carry a finished painting over to a cleaned-up mesh without asking the AI again."""
    N = fr.N
    pix, depth = project(vertices, vw, fr, k)
    ids = raster_ids(pix, depth, faces, N)
    ys, xs = np.nonzero(ids > 0)
    f = ids[ys, xs] - 1
    bc = barycentric(xs, ys, pix[faces[f]])
    t = (bc[:, :, None] * uv[faces[f]]).sum(1)
    H, W = tex.shape[:2]
    tx = np.clip((t[:, 0] * W).astype(int), 0, W - 1)
    ty = np.clip(((1 - t[:, 1]) * H).astype(int), 0, H - 1)
    img = np.full((N, N, 3), 255, np.uint8)
    img[ys, xs] = tex[ty, tx, :3]
    return img, ids > 0


def level_seams(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, owner: np.ndarray, views: list[View],
                fr: Frame, ids: list[np.ndarray], images: dict[int, np.ndarray], crease: float = 20.0,
                seam_w: float = 10.0, anchor: float = 0.05, max_offset: float = 40.0) -> dict[int, np.ndarray]:
    """Seam leveling (Lempitsky & Ivanov 2007): each side is painted by its own AI call, so where
    two sides meet on a smooth surface (a clock rim, a rounded corner) their colors differ and
    show as a band. Solve for a smooth color offset per (vertex, side) that makes both sides agree
    along those joins, then add it across each side's faces. Only continuous surfaces (joins under
    `crease` degrees) are leveled: at a bend between two panels (25-30 degrees, the front and top
    of an arcade control panel) different colors are usually on purpose, and pulling them together
    tinted the panel. The offset is capped at `max_offset` (0-255) per channel."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    import trimesh

    N = fr.N
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    adj = np.asarray(mesh.face_adjacency)
    edges = np.asarray(mesh.face_adjacency_edges)
    oa, ob = owner[adj[:, 0]], owner[adj[:, 1]]
    smooth = (normals[adj[:, 0]] * normals[adj[:, 1]]).sum(1) >= np.cos(np.radians(crease))
    seam = (oa != ob) & smooth & np.isin(oa, list(images)) & np.isin(ob, list(images))
    if not seam.any():
        return images

    K = len(views)
    keyset = np.unique(np.concatenate([faces[owner == k].ravel() * K + k for k in images if (owner == k).any()]))
    col = {int(x): i for i, x in enumerate(keyset)}
    nvar = len(keyset)
    pix_of = {k: project(vertices, views[k], fr, k)[0] for k in images}

    def color(k: int, v: np.ndarray) -> np.ndarray:  # mean of a 3x3 patch around the vertex in view k
        p = np.clip(np.round(pix_of[k][v]).astype(int), 1, N - 2)
        acc = np.zeros((len(v), 3))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += images[k][p[:, 1] + dy, p[:, 0] + dx].astype(np.float64)
        return acc / 9

    rows, cols, vals, rhs = [], [], [], []
    r = 0
    # seams: (c_a + g_a) == (c_b + g_b) at both ends of each smooth join
    sv = edges[seam].ravel()
    sa, sb = np.repeat(oa[seam], 2), np.repeat(ob[seam], 2)
    pairs = np.unique(np.stack([sv, sa, sb], 1), axis=0)
    for a in np.unique(pairs[:, 1]):
        for b in np.unique(pairs[:, 2]):
            sel = (pairs[:, 1] == a) & (pairs[:, 2] == b)
            if not sel.any():
                continue
            v = pairs[sel, 0]
            ia = np.array([col[int(x) * K + int(a)] for x in v])
            ib = np.array([col[int(x) * K + int(b)] for x in v])
            n = len(v)
            idx = np.arange(r, r + n)
            rows += [idx, idx]
            cols += [ia, ib]
            vals += [np.full(n, seam_w), np.full(n, -seam_w)]
            rhs.append(seam_w * (color(int(b), v) - color(int(a), v)))
            r += n
    # smoothness inside each side, along its own edges
    for k in images:
        fk = faces[owner == k]
        if not len(fk):
            continue
        e = np.unique(np.sort(np.concatenate([fk[:, [0, 1]], fk[:, [1, 2]], fk[:, [2, 0]]]), axis=1), axis=0)
        iu = np.array([col[int(x) * K + k] for x in e[:, 0]])
        iv = np.array([col[int(x) * K + k] for x in e[:, 1]])
        n = len(e)
        idx = np.arange(r, r + n)
        rows += [idx, idx]
        cols += [iu, iv]
        vals += [np.ones(n), -np.ones(n)]
        rhs.append(np.zeros((n, 3)))
        r += n
    # small pull to zero: offsets only where the seams ask for them
    idx = np.arange(r, r + nvar)
    rows.append(idx)
    cols.append(np.arange(nvar))
    vals.append(np.full(nvar, anchor))
    rhs.append(np.zeros((nvar, 3)))
    r += nvar
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nvar))
    b = np.concatenate(rhs)
    g = splu((A.T @ A).tocsc()).solve(A.T @ b)  # [nvar, 3]

    out = dict(images)
    for k in images:
        buf = ids[k]
        ys, xs = np.nonzero(buf > 0)
        f = buf[ys, xs] - 1
        mine = owner[f] == k
        ys, xs, f = ys[mine], xs[mine], f[mine]
        if not len(f):
            continue
        bc = barycentric(xs, ys, pix_of[k][faces[f]])
        gi = np.array([[col[int(x) * K + k] for x in row] for row in faces[f]])
        off = np.clip((bc[:, :, None] * g[gi]).sum(1), -max_offset, max_offset)
        img = images[k].astype(np.float64)
        img[ys, xs] += off
        out[k] = np.clip(img, 0, 255).astype(np.uint8)
    return out
