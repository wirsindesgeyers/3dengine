"""How well does a shape candidate explain the depth seen in the input image?

A monocular geometry model (MoGe-2, see `moge_geometry.py`) estimates depth, normals and camera
FOV of the input image once per job. Each candidate mesh is then rendered through a perspective
camera with that FOV, at the pose found by the silhouette search, and compared pixel by pixel.

Depth is compared in units of the object's lateral size, so the silhouette locks the scale and only
the distance offset is free (a free depth scale would let a flat slab match anything). Pure numpy.

Research only: as a Best-of-N selector it did not pass its gate (docs/PESQUISA_QUALIDADE_3D.md).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SIZE = 256
TRIM = 0.90  # share of pixels kept (best ones): the outline and MoGe's own mistakes fall outside


def prepare_target(geometry: dict[str, Any], alpha: np.ndarray, size: int = SIZE) -> dict[str, Any] | None:
    """Crop MoGe's maps to a square around the object and resample them to `size` pixels.

    geometry: `depth` (H,W), `normal` (H,W,3), `mask` (H,W), `intrinsics` (3,3, normalized by image
    width/height). alpha: (H,W) bool cut-out of the input image.
    """
    depth = np.asarray(geometry["depth"], dtype=np.float64)
    h, w = depth.shape
    alpha = np.asarray(alpha, dtype=bool)
    if alpha.shape != depth.shape or not alpha.any():
        return None
    ys, xs = np.nonzero(alpha)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * 1.12
    left = (x0 + x1) * 0.5 - side * 0.5
    top = (y0 + y1) * 0.5 - side * 0.5
    step = side / size
    px = left + (np.arange(size) + 0.5) * step
    py = top + (np.arange(size) + 0.5) * step
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    inside = (ix[None, :] >= 0) & (ix[None, :] < w) & (iy[:, None] >= 0) & (iy[:, None] < h)
    grid = np.ix_(np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1))

    z = depth[grid]
    valid = inside & alpha[grid] & np.asarray(geometry["mask"], dtype=bool)[grid] & np.isfinite(z) & (z > 0)
    if int(valid.sum()) < 400:
        return None
    k = np.asarray(geometry["intrinsics"], dtype=np.float64)
    # pinhole in crop pixels: u = f * X / Z + c
    fx, fy = k[0, 0] * w / step, k[1, 1] * h / step
    cx, cy = (k[0, 2] * w - left) / step, (k[1, 2] * h - top) / step
    z = np.where(valid, z, 0.0)
    cols, rows = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    lateral = _lateral_extent((cols[valid] - cx) / fx * z[valid], (rows[valid] - cy) / fy * z[valid])
    normal = np.asarray(geometry["normal"], dtype=np.float64)[grid] if geometry.get("normal") is not None else None
    ay, ax = np.nonzero(alpha[grid] & inside)
    return {
        "size": size,
        "depth": z,
        "valid": valid,
        "alpha": alpha[grid] & inside,
        "normal": normal,
        "intrinsics": (float(fx), float(fy), float(cx), float(cy)),
        "lateral": lateral,
        "bbox": (float(ax.min()), float(ax.max() + 1), float(ay.min()), float(ay.max() + 1)),
        "fov_x": math.degrees(2.0 * math.atan(0.5 / k[0, 0])),
    }


def _lateral_extent(x: np.ndarray, y: np.ndarray) -> float:
    lo_x, hi_x = np.percentile(x, (0.5, 99.5))
    lo_y, hi_y = np.percentile(y, (0.5, 99.5))
    return float(max(hi_x - lo_x, hi_y - lo_y, 1e-9))


def _camera_rotation(azim: float, elev: float) -> np.ndarray:
    """World (Y up) -> camera (x right, y down, z forward), same convention as the silhouette search."""
    a, e = math.radians(azim), math.radians(elev)
    d = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    u = np.cross([0.0, 1.0, 0.0], d)
    n = np.linalg.norm(u)
    u = np.array([1.0, 0.0, 0.0]) if n < 1e-8 else u / n
    w = np.cross(d, u)
    return np.stack([u, -w, -d])


def place_camera(v: np.ndarray, azim: float, elev: float, target: dict[str, Any]) -> np.ndarray:
    """Vertices in camera space, translated so the projection fills the target's bounding box."""
    fx, fy, cx, cy = target["intrinsics"]
    bx0, bx1, by0, by1 = target["bbox"]
    want = max(bx1 - bx0, by1 - by0)
    p = v @ _camera_rotation(azim, elev).T
    p = p - (p.max(0) + p.min(0)) * 0.5
    extent = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 1e-9))
    half_depth = float(np.abs(p[:, 2]).max())
    dist = max(fx * extent / want, half_depth * 1.2)
    t = np.array([((bx0 + bx1) * 0.5 - cx) / fx * dist, ((by0 + by1) * 0.5 - cy) / fy * dist, dist])
    for _ in range(6):
        q = p + t
        z = np.maximum(q[:, 2], 1e-6)
        sx, sy = fx * q[:, 0] / z + cx, fy * q[:, 1] / z + cy
        got = max(sx.max() - sx.min(), sy.max() - sy.min(), 1e-9)
        new_dist = max(t[2] * got / want, half_depth * 1.2)
        t[0] += ((bx0 + bx1) * 0.5 - (sx.max() + sx.min()) * 0.5) / fx * t[2]
        t[1] += ((by0 + by1) * 0.5 - (sy.max() + sy.min()) * 0.5) / fy * t[2]
        t[:2] *= new_dist / t[2]
        t[2] = new_dist
    return p + t


def rasterize(p: np.ndarray, f: np.ndarray, target: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Perspective z-buffer of camera-space vertices. Returns (depth with 0 = empty, face index or -1)."""
    size = target["size"]
    fx, fy, cx, cy = target["intrinsics"]
    z = p[:, 2]
    safe = np.maximum(z, 1e-6)
    s = np.stack([fx * p[:, 0] / safe + cx, fy * p[:, 1] / safe + cy], axis=1)
    depth = np.zeros(size * size)
    face = np.full(size * size, -1, dtype=np.int64)

    tri = s[f]
    inv = 1.0 / safe[f]
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 2, 0] - tri[:, 0, 0]) * (
        tri[:, 1, 1] - tri[:, 0, 1]
    )
    lo = np.clip(np.ceil(tri.min(1) - 0.5), 0, size).astype(np.int64)
    hi = np.clip(np.floor(tri.max(1) - 0.5) + 1, 0, size).astype(np.int64)
    wh = np.maximum(hi - lo, 0)
    count = wh[:, 0] * wh[:, 1]
    keep = np.nonzero((count > 0) & (np.abs(area) > 1e-9) & (z[f] > 1e-5).all(1))[0]
    if not len(keep):
        return depth.reshape(size, size), face.reshape(size, size)

    owner = np.repeat(keep, count[keep])
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(count[keep]) - count[keep], count[keep])
    col = lo[owner, 0] + offset % wh[owner, 0]
    row = lo[owner, 1] + offset // wh[owner, 0]
    qx, qy = col + 0.5, row + 0.5
    t = tri[owner]
    w1 = ((qx - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (qy - t[:, 0, 1])) / area[owner]
    w2 = ((t[:, 1, 0] - t[:, 0, 0]) * (qy - t[:, 0, 1]) - (qx - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])) / area[owner]
    w0 = 1.0 - w1 - w2
    hit = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    owner, col, row = owner[hit], col[hit], row[hit]
    iz = w0[hit] * inv[owner, 0] + w1[hit] * inv[owner, 1] + w2[hit] * inv[owner, 2]
    pix = row * size + col
    order = np.argsort(iz)  # far first: the nearest surface is written last and wins
    depth[pix[order]] = 1.0 / iz[order]
    face[pix[order]] = owner[order]
    return depth.reshape(size, size), face.reshape(size, size)


def _erode(mask: np.ndarray, n: int = 2) -> np.ndarray:
    for _ in range(n):
        m = mask.copy()
        m[1:] &= mask[:-1]
        m[:-1] &= mask[1:]
        m[:, 1:] &= mask[:, :-1]
        m[:, :-1] &= mask[:, 1:]
        mask = m
    return mask


def _trimmed_mean(values: np.ndarray, keep: float = TRIM) -> float:
    k = max(1, int(len(values) * keep))
    return float(np.partition(values, k - 1)[:k].mean())


SEARCH_NORMAL = 0.2  # camera search objective: depth_err + this * normal degrees ...
SEARCH_IOU = 20.0    # ... + this * (1 - silhouette overlap)


def depth_costs(fits: list[dict | None], valid: list[bool], w_normal: float) -> list[float | None]:
    """One number per candidate (lower is better). A valid candidate that cannot be compared at all
    (hardly overlaps the input) gets a cost worse than every measured one."""
    costs = [
        None if f is None or f["depth_err"] is None else f["depth_err"] + w_normal * (f["normal_deg"] or 0.0)
        for f in fits
    ]
    known = [c for c in costs if c is not None]
    if len(known) < 2:
        return [None] * len(fits)
    worst = max(known) * 1.5
    return [worst if c is None and ok else c for c, ok in zip(costs, valid)]


def search_camera(v: np.ndarray, f: np.ndarray, cam: tuple[float, float], target: dict[str, Any]) -> dict[str, Any]:
    """The fit at the camera that explains both the outline and the depth best.

    The silhouette search is orthographic and cannot tell a view from its mirror (front vs back of a
    symmetric object), so the opposite side is tried too, then the winner is nudged.
    Returns `fit_candidate`'s result plus the camera used (`cam`).
    """
    seen: dict[tuple[float, float], tuple[float, dict]] = {}

    def score(azim: float, elev: float) -> float:
        key = (azim % 360, max(-60.0, min(60.0, elev)))
        if key not in seen:
            fit = fit_candidate(v, f, key, target)
            cost = 1e3 if fit["depth_err"] is None else fit["depth_err"] + SEARCH_NORMAL * (fit["normal_deg"] or 0.0)
            seen[key] = (cost + SEARCH_IOU * (1.0 - fit["iou"]), {**fit, "cam": [key[0], key[1]]})
        return seen[key][0]

    az, el = float(cam[0]), float(cam[1])
    best = min(((az, el), (az + 180.0, el), (az + 180.0, -el)), key=lambda c: score(*c))
    for step in (6.0, 3.0):
        az, el = best
        best = min(((az, el), (az - step, el), (az + step, el), (az, el - step), (az, el + step)), key=lambda c: score(*c))
    return seen[(best[0] % 360, max(-60.0, min(60.0, best[1])))][1]


def fit_candidate(v: np.ndarray, f: np.ndarray, cam: tuple[float, float], target: dict[str, Any]) -> dict[str, Any]:
    """Depth/normal disagreement between one candidate (seen from `cam` = azim, elev) and the target.

    depth_err: trimmed mean |Δdepth| in % of the object's lateral size, after removing the median offset.
    normal_deg: trimmed mean angle between surface normals, degrees (None if the target has no normals).
    iou: silhouette overlap under the perspective camera.
    """
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    p = place_camera(v, cam[0], cam[1], target)
    depth, face = rasterize(p, f, target)
    cover = face >= 0
    union = int((cover | target["alpha"]).sum())
    iou = int((cover & target["alpha"]).sum()) / union if union else 0.0
    overlap = _erode(cover & target["valid"])
    n = int(overlap.sum())
    if n < 200:
        return {"depth_err": None, "normal_deg": None, "iou": round(iou, 4), "pixels": n}

    fx, fy, cx, cy = target["intrinsics"]
    rows, cols = np.nonzero(cover)
    zc = depth[cover]
    lateral = _lateral_extent((cols + 0.5 - cx) / fx * zc, (rows + 0.5 - cy) / fy * zc)
    zt = target["depth"][overlap]
    zr = depth[overlap]
    diff = (zr - np.median(zr)) / lateral - (zt - np.median(zt)) / target["lateral"]
    diff -= np.median(diff)
    depth_err = 100.0 * _trimmed_mean(np.abs(diff))

    normal_deg = None
    if target["normal"] is not None:
        tri = p[f[face[overlap]]]
        nr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
        nr[(nr * tri[:, 0]).sum(1) > 0] *= -1.0  # face the camera whatever the winding
        nt = target["normal"][overlap]
        length = np.linalg.norm(nt, axis=1)
        good = length > 0.5
        if good.sum() >= 200:
            cos = np.clip((nr[good] * (nt[good] / length[good, None])).sum(1), -1.0, 1.0)
            normal_deg = round(_trimmed_mean(np.degrees(np.arccos(cos))), 3)
    return {"depth_err": round(depth_err, 4), "normal_deg": normal_deg, "iou": round(iou, 4), "pixels": n}
