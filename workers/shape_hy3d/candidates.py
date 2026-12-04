"""Best-of-N candidate evaluation and selection for `shape_hy3d`.

Scores multiple diffusion seeds using:
1. Consensus bidirectional Chamfer distance across candidate point clouds (`cKDTree`, 15k pts).
2. Fast structural failure detectors: connected components, floating debris (`_sdk.debris`),
   double-sided thin-plate ratio, watertightness, and collapsed aspect ratio.
3. Fast vectorized input-mask silhouette IoU (coarse camera search on the first candidate, local
   refinement on subsequent candidates).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

DECIMATE_FACES = 3000
SAMPLE_POINTS = 15000
SILHOUETTE_SIZE = 128
AZIM_COARSE = tuple(range(0, 360, 15))
ELEV_COARSE = (0, 10, 20, 30, 40)

DEFAULT_WEIGHTS = {
    "consensus": 12.0,       # penalty per 1% mean symmetric chamfer vs peers
    "iou": 18.0,             # reward across 0..1 silhouette IoU
    "debris": 40.0,          # penalty per 1.0 floating-debris area share
    "thin": 20.0,            # penalty per 1.0 double-walled thin-plate area share
    "non_watertight": 0.8,   # mild tiebreaker when marching cubes shell is open
    "extra_comp": 0.6,       # penalty per excess detached component beyond main body
    "collapsed_aspect": 15.0,  # penalty if min/max extent ratio collapses below threshold
}


def _fast_voxel_cluster(verts: np.ndarray, faces: np.ndarray, bins: int = 56) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(V + F) 1D-hashed vertex clustering to pre-shrink huge meshes before quadric decimation."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = float((hi - lo).max())
    if ext <= 1e-12:
        return verts, faces
    step = ext / float(bins)
    q = np.clip(np.floor((verts - lo) / step).astype(np.int64), 0, bins)
    k1 = q[:, 0] + (q[:, 1] << 16) + (q[:, 2] << 32)
    _, inv, counts = np.unique(k1, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    vc = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(vc, inv, verts)
    vc /= counts[:, None]
    fc = inv[faces]
    valid = (fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 2] != fc[:, 0])
    fc = fc[valid]
    if len(fc) == 0:
        return verts, faces
    s = np.sort(fc, axis=1)
    kf = s[:, 0] + (s[:, 1] << 20) + (s[:, 2] << 40)
    _, keep = np.unique(kf, return_index=True)
    return vc, fc[keep]


def decimate_for_scoring(mesh, target_faces: int = DECIMATE_FACES):
    """Return a reduced copy (~3k faces) for fast geometry & silhouette scoring."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) <= target_faces + 200:
        return mesh.copy()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(faces) > 25000:
        verts, faces = _fast_voxel_cluster(verts, faces, bins=56)
    try:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=verts,
                face_matrix=faces.astype(np.int32),
            )
        )
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces))
        cm = ms.current_mesh()
        import trimesh

        out = trimesh.Trimesh(vertices=cm.vertex_matrix(), faces=cm.face_matrix(), process=False)
        if len(out.faces) >= 16:
            return out
    except Exception:
        pass
    import trimesh

    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _square_mask(mask: np.ndarray, size: int = SILHOUETTE_SIZE) -> np.ndarray:
    import cv2

    ys, xs = np.nonzero(mask)
    if not len(ys):
        return np.zeros((size, size), bool)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    pad = np.zeros((side, side), np.uint8)
    pad[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop.astype(np.uint8)
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def target_mask_from_image(image: Any, size: int = SILHOUETTE_SIZE) -> np.ndarray | None:
    """Convert an RGBA image (PIL Image, path, or ndarray) into a square-cropped bool silhouette."""
    if image is None:
        return None
    from PIL import Image

    if isinstance(image, (str, os.PathLike)):
        im = Image.open(image).convert("RGBA")
        arr = np.asarray(im)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"))
    else:
        arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] >= 4:
        mask = arr[..., 3] > 127
    elif arr.ndim == 3:
        mask = (arr[..., :3].min(-1) < 245)
    elif arr.dtype == bool:
        mask = arr
    else:
        mask = arr > 127
    if not mask.any():
        return None
    return _square_mask(mask, size=size)


def _render_silhouette(
    v: np.ndarray,
    f: np.ndarray,
    azim: float,
    elev: float,
    size: int = SILHOUETTE_SIZE,
    fn: np.ndarray | None = None,
) -> np.ndarray:
    """Fast orthographic silhouette rasterization using fillConvexPoly (never XORs overlaps)."""
    import cv2

    a, e = math.radians(azim), math.radians(elev)
    d = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(up, d)
    un = float(np.linalg.norm(u))
    if un < 1e-8:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u /= un
    w = np.cross(d, u)
    p = np.column_stack((v @ u, -(v @ w)))
    lo = p.min(0)
    span = np.ptp(p, 0)
    side = max(float(span[0]), float(span[1]), 1e-9)
    ctr = lo + span * 0.5
    q = (p - ctr) / side * (size - 2) + (size - 1) * 0.5
    tris_f = f if fn is None else f[(fn @ d) >= -0.05]
    polys = np.rint(q[tris_f]).astype(np.int32)
    img = np.zeros((size, size), np.uint8)
    for tri in polys:
        cv2.fillConvexPoly(img, tri, 1)
    return img > 0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def _find_best_silhouette(
    v: np.ndarray,
    f: np.ndarray,
    target: np.ndarray,
    prior_cams: list[tuple[int, int]] | None = None,
    fn: np.ndarray | None = None,
) -> tuple[float, tuple[int, int]]:
    size = target.shape[0]
    tested: dict[tuple[int, int], float] = {}

    def eval_cam(azim: int, elev: int) -> float:
        key = (azim % 360, max(0, min(60, elev)))
        if key not in tested:
            tested[key] = _iou(_render_silhouette(v, f, key[0], key[1], size=size, fn=fn), target)
        return tested[key]

    if not prior_cams:
        for elev in ELEV_COARSE:
            for azim in AZIM_COARSE:
                eval_cam(azim, elev)
        seeds = sorted(tested.items(), key=lambda kv: kv[1], reverse=True)[:3]
        for (az0, el0), _ in seeds:
            for da in (-10, -5, 0, 5, 10):
                for de in (-5, 0, 5):
                    eval_cam(az0 + da, el0 + de)
    else:
        for az0, el0 in prior_cams[:2]:
            for da in (-10, -5, 0, 5, 10):
                for de in (-5, 0, 5):
                    eval_cam(az0 + da, el0 + de)
        best_local = max(tested.values()) if tested else 0.0
        if best_local < 0.70:
            for elev in ELEV_COARSE:
                for azim in range(0, 360, 30):
                    eval_cam(azim, elev)
            seeds = sorted(tested.items(), key=lambda kv: kv[1], reverse=True)[:2]
            for (az0, el0), _ in seeds:
                for da in (-10, -5, 0, 5, 10):
                    for de in (-5, 0, 5):
                        eval_cam(az0 + da, el0 + de)

    best_cam, best_score = max(tested.items(), key=lambda kv: kv[1])
    return float(best_score), best_cam


def _thin_plate_share(v: np.ndarray, f: np.ndarray, thickness: float = 0.020, search_r: float = 0.08) -> float:
    """Fraction of surface area belonging to double-sided paper-thin walls/fins."""
    from scipy.spatial import cKDTree

    if len(f) < 8:
        return 0.0
    tri = v[f]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    double_area = np.linalg.norm(cross, axis=1)
    total = float(double_area.sum())
    if total <= 1e-12:
        return 1.0
    area = double_area * 0.5
    safe = double_area > 1e-12
    normals = np.zeros_like(cross)
    normals[safe] = cross[safe] / double_area[safe, None]
    centers = tri.mean(axis=1)

    k = min(14, len(centers))
    dists, idxs = cKDTree(centers).query(centers, k=k)
    thin = np.zeros(len(f), dtype=bool)
    for col in range(1, k):
        nb = idxs[:, col]
        d = dists[:, col]
        close = (d < search_r) & safe & safe[nb]
        if not close.any():
            continue
        ndot = (normals[close] * normals[nb[close]]).sum(axis=1)
        opp = ndot < -0.75
        if not opp.any():
            continue
        ci = np.where(close)[0][opp]
        cj = nb[ci]
        diff = centers[cj] - centers[ci]
        # Perpendicular thickness: opposite wall lies just behind each face (< thickness)
        depth_i = -(diff * normals[ci]).sum(axis=1)
        depth_j = -(-diff * normals[cj]).sum(axis=1)
        hit = (depth_i > 1e-5) & (depth_i < thickness) & (depth_j > 1e-5) & (depth_j < thickness)
        thin[ci[hit]] = True
    return float(area[thin].sum() / (total * 0.5))


def _main_body_transform(v: np.ndarray, f: np.ndarray, comp: np.ndarray, comp_area: np.ndarray, main_idx: int) -> tuple[np.ndarray, float]:
    """Center and diagonal over all real body components (>5% share), ignoring tiny floating specks."""
    total = float(comp_area.sum()) or 1.0
    real_comps = np.where((comp_area / total) > 0.05)[0]
    if len(real_comps) == 0:
        real_comps = np.array([main_idx])
    keep_faces = f[np.isin(comp, real_comps)]
    pts = v[np.unique(keep_faces)]
    if len(pts) == 0:
        pts = v
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ctr = (lo + hi) * 0.5
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    return ctr, diag


def _detect_failures(raw_mesh, dec_mesh) -> dict[str, Any]:
    from _sdk.debris import connected_components, debris_mask

    v_raw = np.asarray(raw_mesh.vertices, dtype=np.float64)
    f_raw = np.asarray(raw_mesh.faces, dtype=np.int64)
    v = np.asarray(dec_mesh.vertices, dtype=np.float64)
    f = np.asarray(dec_mesh.faces, dtype=np.int64)

    valid = (
        len(f_raw) >= 32
        and len(f) >= 16
        and np.isfinite(v_raw).all()
        and np.isfinite(v).all()
        and np.ptp(v, axis=0).max() > 1e-6
    )
    if not valid:
        return {
            "valid": False,
            "tris": int(len(f_raw)),
            "watertight": False,
            "components": 0,
            "main_share": 0.0,
            "debris_share": 1.0,
            "floating_pieces": 0,
            "thin_share": 1.0,
            "aspect_min": 0.0,
            "_v_norm": np.zeros((0, 3)),
            "_f": np.zeros((0, 3), np.int64),
        }

    watertight = bool(getattr(raw_mesh, "is_watertight", False))
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    full_diag = float(np.linalg.norm(ext)) or 1.0
    aspect_min = float(ext.min() / max(float(ext.max()), 1e-9))

    comp, comp_area, main_idx = connected_components(v, f)
    total_area = float(comp_area.sum()) or 1.0
    main_share = float(comp_area[main_idx] / total_area)
    n_comp = int(len(comp_area))

    ctr, main_diag = _main_body_transform(v, f, comp, comp_area, main_idx)
    v_norm = (v - ctr) / main_diag

    tri = v_norm[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = np.linalg.norm(cross, axis=1, keepdims=True)
    fn = np.divide(cross, nrm, out=np.zeros_like(cross), where=nrm > 1e-12)

    # Small and medium floating pieces detached from the main body (up to 20% share)
    _, removed = debris_mask(v_norm, f, max_share=0.20, min_gap=0.012)
    debris_share = float(sum(r["share"] for r in removed))
    thin_share = _thin_plate_share((v - (lo + hi) * 0.5) / full_diag, f)

    return {
        "valid": True,
        "tris": int(len(f_raw)),
        "watertight": watertight,
        "components": n_comp,
        "main_share": round(main_share, 4),
        "debris_share": round(debris_share, 4),
        "floating_pieces": len(removed),
        "thin_share": round(thin_share, 4),
        "aspect_min": round(aspect_min, 4),
        "_v_norm": v_norm,
        "_f": f,
        "_fn": fn if watertight else None,
        "_ctr": ctr,
        "_diag": main_diag,
    }


def _sample_cloud(dec_mesh, ctr: np.ndarray, diag: float, n_pts: int = SAMPLE_POINTS, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = (np.asarray(dec_mesh.vertices, dtype=np.float64) - ctr) / diag
    f = np.asarray(dec_mesh.faces, dtype=np.int64)
    tri = v[f]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    total = float(areas.sum())
    if total <= 1e-12:
        return np.zeros((n_pts, 3), dtype=np.float64)
    probs = areas / total
    choice = rng.choice(len(f), size=n_pts, p=probs)
    chosen = tri[choice]
    r1 = np.sqrt(rng.random(n_pts))[:, None]
    r2 = rng.random(n_pts)[:, None]
    pts = (1.0 - r1) * chosen[:, 0] + (r1 * (1.0 - r2)) * chosen[:, 1] + (r1 * r2) * chosen[:, 2]
    return pts


def _consensus_chamfer(clouds: list[np.ndarray | None], healthy: list[bool]) -> list[float | None]:
    """Mean symmetric Chamfer (% of main bbox diagonal) from each candidate to valid peers."""
    from scipy.spatial import cKDTree

    n = len(clouds)
    valid_idx = [i for i, c in enumerate(clouds) if c is not None]
    if len(valid_idx) < 2:
        return [None] * n

    trees = {i: cKDTree(clouds[i]) for i in valid_idx}
    healthy_idx = [i for i in valid_idx if healthy[i]]
    pair_cache: dict[tuple[int, int], float] = {}

    def dist(i: int, j: int) -> float:
        key = (min(i, j), max(i, j))
        if key not in pair_cache:
            da, _ = trees[j].query(clouds[i], k=1)
            db, _ = trees[i].query(clouds[j], k=1)
            pair_cache[key] = 100.0 * float(da.mean() + db.mean()) * 0.5
        return pair_cache[key]

    out: list[float | None] = [None] * n
    for i in valid_idx:
        # Compare against healthy peers when at least 2 exist, so one broken mesh does not distort others
        peers = [j for j in (healthy_idx if len(healthy_idx) >= 2 else valid_idx) if j != i]
        if not peers:
            peers = [j for j in valid_idx if j != i]
        out[i] = float(np.mean([dist(i, j) for j in peers])) if peers else None
    return out


def _find_best_multiview_silhouette(
    v: np.ndarray,
    f: np.ndarray,
    view_masks: dict[str, np.ndarray],
    fn: np.ndarray | None = None,
) -> tuple[float, tuple[int, int]]:
    """Score candidate silhouette agreement consistently across multiple user views around one rigid yaw."""
    cardinal = {k: m for k, m in view_masks.items() if k in ("front", "right", "back", "left")}
    if not cardinal:
        # Only threequarter/top available: score each independently at its best camera
        scores_and_cams = [_find_best_silhouette(v, f, m, fn=fn) for m in view_masks.values()]
        return float(np.mean([sc for sc, _ in scores_and_cams])), scores_and_cams[0][1]

    sample = next(iter(cardinal.values()))
    size = sample.shape[0]
    cache: dict[tuple[int, int], np.ndarray] = {}

    def render(azim: int, elev: int) -> np.ndarray:
        key = (azim % 360, max(-90, min(90, elev)))
        if key not in cache:
            cache[key] = _render_silhouette(v, f, key[0], key[1], size=size, fn=fn)
        return cache[key]

    offsets_cw = {"front": 0, "right": 90, "back": 180, "left": 270}
    offsets_ccw = {"front": 0, "right": 270, "back": 180, "left": 90}

    def eval_yaw(az0: int, offsets: dict[str, int]) -> float:
        vals = [_iou(render(az0 + offsets[k], 0), m) for k, m in cardinal.items()]
        return float(np.mean(vals))

    best_score, best_az, best_off = -1.0, 0, offsets_cw
    for az0 in range(0, 360, 15):
        for off in (offsets_cw, offsets_ccw):
            sc = eval_yaw(az0, off)
            if sc > best_score:
                best_score, best_az, best_off = sc, az0, off
    for da in (-10, -5, 0, 5, 10):
        sc = eval_yaw(best_az + da, best_off)
        if sc > best_score:
            best_score, best_az = sc, (best_az + da) % 360

    per_view = [_iou(render(best_az + best_off[k], 0), m) for k, m in cardinal.items()]
    if "top" in view_masks:
        top_m = view_masks["top"]
        top_r = render(best_az, 89)
        per_view.append(max(_iou(np.rot90(top_r, k), top_m) for k in range(4)))
    if "threequarter" in view_masks:
        tq_sc, _ = _find_best_silhouette(v, f, view_masks["threequarter"], prior_cams=[(best_az - 35, 20), (best_az + 35, 20)], fn=fn)
        per_view.append(tq_sc)

    return float(np.mean(per_view)), (best_az, 0)


def score_candidates(
    candidates: list[tuple[int, Any, float]] | list[tuple[int, Any]] | list[tuple[int, Any, float, str | None]],
    target_image: Any = None,
    *,
    target_views: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    sample_points: int = SAMPLE_POINTS,
) -> dict[str, Any]:
    """Score N shape candidates and pick the best one.

    candidates: list of `(seed, trimesh_mesh)`, `(seed, trimesh_mesh, gen_s)`, or
      `(seed, trimesh_mesh, gen_s, model_tag)`.
    Returns dict with `best_index`, `best_seed`, `selected_model`, `scores`, `timing_s`.
    """
    t_total0 = time.perf_counter()
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    parsed = []
    for item in candidates:
        if len(item) == 2:
            seed, mesh, gen_s, model_tag = item[0], item[1], 0.0, None
        elif len(item) == 3:
            seed, mesh, gen_s, model_tag = item[0], item[1], float(item[2]), None
        else:
            seed, mesh, gen_s, model_tag = item[0], item[1], float(item[2]), item[3]
        parsed.append((int(seed), mesh, gen_s, model_tag))

    target_mask = target_mask_from_image(target_image)
    view_masks = {
        k: m
        for k, img in (target_views or {}).items()
        if (m := target_mask_from_image(img)) is not None
    }

    t0 = time.perf_counter()
    decimated = [decimate_for_scoring(mesh) for _, mesh, _, _ in parsed]
    decimate_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    detectors = [_detect_failures(raw, dec) for (_, raw, _, _), dec in zip(parsed, decimated)]
    detect_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ious: list[float | None] = [None] * len(parsed)
    cams: list[tuple[int, int] | None] = [None] * len(parsed)
    prior_cams: list[tuple[int, int]] | None = None
    if view_masks:
        for i, det in enumerate(detectors):
            if not det["valid"]:
                ious[i] = 0.0
                continue
            iou, cam = _find_best_multiview_silhouette(det["_v_norm"], det["_f"], view_masks, fn=det["_fn"])
            ious[i] = iou
            cams[i] = cam
    elif target_mask is not None:
        for i, det in enumerate(detectors):
            if not det["valid"]:
                ious[i] = 0.0
                continue
            iou, cam = _find_best_silhouette(det["_v_norm"], det["_f"], target_mask, prior_cams=prior_cams, fn=det["_fn"])
            ious[i] = iou
            cams[i] = cam
            if prior_cams is None:
                prior_cams = [cam]
    silhouette_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    clouds: list[np.ndarray | None] = []
    healthy: list[bool] = []
    for i, (dec, det) in enumerate(zip(decimated, detectors)):
        if not det["valid"]:
            clouds.append(None)
            healthy.append(False)
            continue
        is_healthy = det["debris_share"] < 0.08 and det["aspect_min"] >= 0.04 and det["thin_share"] < 0.35
        healthy.append(is_healthy)
        clouds.append(_sample_cloud(dec, det["_ctr"], det["_diag"], n_pts=sample_points, seed=i) if len(parsed) > 1 else None)
    consensus = _consensus_chamfer(clouds, healthy)
    consensus_s = time.perf_counter() - t0

    rows: list[dict[str, Any]] = []
    for i, ((seed, _, gen_s, model_tag), det) in enumerate(zip(parsed, detectors)):
        if not det["valid"]:
            rows.append(
                {
                    "seed": seed,
                    **({"model": model_tag} if model_tag else {}),
                    "gen_s": round(gen_s, 2),
                    "valid": False,
                    "tris": det["tris"],
                    "watertight": False,
                    "components": 0,
                    "debris_share": 1.0,
                    "floating_pieces": 0,
                    "thin_share": 1.0,
                    "aspect_min": 0.0,
                    "silhouette_iou": 0.0 if (target_mask is not None or view_masks) else None,
                    "cam": None,
                    "consensus_chamfer": None,
                    "penalty": 1e6,
                    "score": -1e6,
                }
            )
            continue

        comp_excess = max(0, det["components"] - 1)
        collapsed = max(0.0, 0.05 - det["aspect_min"]) / 0.05  # ramps 0..1 below 5% thinness
        penalty = (
            w["debris"] * det["debris_share"]
            + w["thin"] * det["thin_share"]
            + (0.0 if det["watertight"] else w["non_watertight"])
            + w["extra_comp"] * min(comp_excess, 8)
            + w["collapsed_aspect"] * collapsed
        )
        cons_val = consensus[i]
        iou_val = ious[i]
        score = 100.0 - penalty
        if cons_val is not None:
            score -= w["consensus"] * cons_val
        if iou_val is not None:
            score += w["iou"] * iou_val

        rows.append(
            {
                "seed": seed,
                **({"model": model_tag} if model_tag else {}),
                "gen_s": round(gen_s, 2),
                "valid": True,
                "tris": det["tris"],
                "watertight": det["watertight"],
                "components": det["components"],
                "debris_share": det["debris_share"],
                "floating_pieces": det["floating_pieces"],
                "thin_share": det["thin_share"],
                "aspect_min": det["aspect_min"],
                "silhouette_iou": round(iou_val, 4) if iou_val is not None else None,
                "cam": list(cams[i]) if cams[i] is not None else None,
                "consensus_chamfer": round(cons_val, 3) if cons_val is not None else None,
                "penalty": round(penalty, 3),
                "score": round(score, 3),
            }
        )

    best_idx = max(range(len(rows)), key=lambda idx: rows[idx]["score"])
    return {
        "best_index": best_idx,
        "best_seed": rows[best_idx]["seed"],
        "selected_model": rows[best_idx].get("model"),
        "scores": rows,
        "timing_s": {
            "decimate_s": round(decimate_s, 3),
            "detect_s": round(detect_s, 3),
            "silhouette_s": round(silhouette_s, 3),
            "consensus_s": round(consensus_s, 3),
            "total_s": round(time.perf_counter() - t_total0, 3),
        },
    }
