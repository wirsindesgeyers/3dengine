"""Gradient-free silhouette mesh refinement in the camera's image plane.

Fits the input image's camera (azimuth, elevation, mild perspective, 2D scale/offset) to the
mesh, extracts true outer/hole silhouette contour vertices, computes exact target boundary
displacements from `distance_transform_edt`, and propagates smooth in-plane (zero depth drift)
deformations via a screened Laplacian linear solve.

Safety guards:
- Front-hemisphere camera prior prevents symmetric 180-degree flips.
- In-plane (u, w) deformation keeps camera-ray depth untouched.
- Acceptance gate requires train silhouette IoU gain and non-degenerate triangle checks.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

RENDER_SIZE = 256
SEARCH_SIZE = 128


def _camera_basis(azim: float, elev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, e = math.radians(azim), math.radians(elev)
    d = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(up, d)
    un = float(np.linalg.norm(u))
    u = np.array([1.0, 0.0, 0.0], dtype=np.float64) if un < 1e-8 else (u / un)
    w = np.cross(d, u)
    return d, u, w


def _square_target_mask(image: Any, size: int = RENDER_SIZE, margin: float = 0.08) -> np.ndarray | None:
    """Extract target foreground mask centered in a square with `margin` padding on each side."""
    import cv2
    from PIL import Image

    if image is None:
        return None
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"))
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        arr = np.asarray(Image.open(image).convert("RGBA"))

    if arr.ndim == 3 and arr.shape[2] >= 4:
        raw = arr[..., 3] > 127
    elif arr.ndim == 3:
        raw = arr[..., :3].min(-1) < 245
    else:
        raw = arr > 127

    ys, xs = np.nonzero(raw)
    if not len(ys):
        return None
    crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    h, w = crop.shape
    inner = max(8, int(round(size * (1.0 - 2.0 * margin))))
    scale = inner / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas > 0


def _project_vertices(
    v: np.ndarray,
    d: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    *,
    center: np.ndarray,
    radius: float,
    inv_focal: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project centered object vertices into normalized [-1, 1]-like coordinates + perspective factor."""
    vc = (v - center) / max(radius, 1e-9)
    z = vc @ d
    persp = 1.0 / np.maximum(1.0 - inv_focal * z, 0.35) if inv_focal > 1e-6 else np.ones(len(vc), dtype=np.float64)
    xy = np.column_stack(((vc @ u) * persp, -(vc @ w) * persp))
    return xy, persp


def _fit_box_params(xy: np.ndarray, target_mask: np.ndarray) -> tuple[float, float, float]:
    """Initial (scale_px_per_unit, tx_px, ty_px) aligning projected bbox to target mask bbox."""
    ys, xs = np.nonzero(target_mask)
    tx0, tx1 = float(xs.min()), float(xs.max() + 1)
    ty0, ty1 = float(ys.min()), float(ys.max() + 1)
    tcx, tcy = (tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5
    tside = max(tx1 - tx0, ty1 - ty0, 1.0)

    lo, hi = xy.min(0), xy.max(0)
    mcx, mcy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    mside = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1e-6)
    scale = tside / mside
    tx = tcx - mcx * scale
    ty = tcy - mcy * scale
    return scale, tx, ty


def _render_mask(
    xy: np.ndarray,
    f: np.ndarray,
    scale: float,
    tx: float,
    ty: float,
    size: int,
    *,
    fn_mask: np.ndarray | None = None,
) -> np.ndarray:
    import cv2

    px = xy * scale + np.array([tx, ty], dtype=np.float64)
    tris = f if fn_mask is None else f[fn_mask]
    polys = np.rint(px[tris]).astype(np.int32)
    img = np.zeros((size, size), np.uint8)
    for tri in polys:
        cv2.fillConvexPoly(img, tri, 1)
    return img > 0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def fit_camera_pose(
    v: np.ndarray,
    f: np.ndarray,
    target_mask: np.ndarray,
    *,
    watertight: bool = True,
    center: np.ndarray | None = None,
    radius: float | None = None,
) -> dict[str, Any]:
    """Find best (azim, elev, inv_focal, scale, tx, ty) matching `target_mask` with front-hemisphere prior."""
    import cv2
    from scipy.optimize import minimize

    if center is None or radius is None:
        lo, hi = v.min(0), v.max(0)
        center = (lo + hi) * 0.5
        radius = float(np.linalg.norm(hi - lo) * 0.5) or 1.0

    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = np.linalg.norm(cross, axis=1, keepdims=True)
    fn = np.divide(cross, nrm, out=np.zeros_like(cross), where=nrm > 1e-12)

    S = target_mask.shape[0]
    small_target = cv2.resize(target_mask.astype(np.uint8), (SEARCH_SIZE, SEARCH_SIZE), interpolation=cv2.INTER_NEAREST) > 0

    def eval_coarse(az: float, el: float) -> float:
        d, u, w = _camera_basis(az, el)
        xy, _ = _project_vertices(v, d, u, w, center=center, radius=radius)
        sc, tx, ty = _fit_box_params(xy, small_target)
        fn_m = (fn @ d) >= -0.05 if watertight else None
        m = _render_mask(xy, f, sc, tx, ty, SEARCH_SIZE, fn_mask=fn_m)
        return _iou(m, small_target)

    # Front / 3-4 hemisphere search first (-70..+70 deg, elev 0..35)
    coarse = []
    for el in (0, 10, 20, 30):
        for az in range(-70, 71, 10):
            coarse.append((eval_coarse(az % 360, el), az % 360, el))
    coarse.sort(reverse=True)

    # Only widen to full 360 if front hemisphere matches poorly
    if coarse[0][0] < 0.72:
        back = []
        for el in (0, 15, 30):
            for az in range(80, 281, 20):
                back.append((eval_coarse(az, el) - 0.04, az, el))
        coarse = sorted(coarse + back, reverse=True)

    # Fine refinement at RENDER_SIZE over top 2 candidates
    best = None
    for _, az0, el0 in coarse[:2]:
        d0, u0, w0 = _camera_basis(az0, el0)
        xy0, _ = _project_vertices(v, d0, u0, w0, center=center, radius=radius)
        sc0, tx0, ty0 = _fit_box_params(xy0, target_mask)

        def loss(x: np.ndarray) -> float:
            az, el, inv_f, sc, tx, ty = x
            if el < -5 or el > 45 or inv_f < 0.0 or inv_f > 0.32 or sc <= 5.0:
                return 1.0
            d, u, w = _camera_basis(az, el)
            xy, _ = _project_vertices(v, d, u, w, center=center, radius=radius, inv_focal=float(inv_f))
            fn_m = (fn @ d) >= -0.05 if watertight else None
            m = _render_mask(xy, f, float(sc), float(tx), float(ty), S, fn_mask=fn_m)
            return 1.0 - _iou(m, target_mask)

        # Quick check across focal priors (with box re-fitted per focal length) + balanced simplex
        best_x = None
        best_l = 1.0
        for f_try in (0.0, 0.08, 0.16, 0.24):
            xy_f, _ = _project_vertices(v, d0, u0, w0, center=center, radius=radius, inv_focal=f_try)
            scf, txf, tyf = _fit_box_params(xy_f, target_mask)
            x_try = np.array([float(az0), float(el0), f_try, scf, txf, tyf], dtype=np.float64)
            val = loss(x_try)
            if val < best_l:
                best_l = val
                best_x = x_try

        x0 = best_x if best_x is not None else np.array([float(az0), float(el0), 0.0, sc0, tx0, ty0], dtype=np.float64)
        steps = np.array([4.0, 3.0, 0.06, max(4.0, x0[3] * 0.04), 3.0, 3.0], dtype=np.float64)
        simplex = np.vstack([x0, x0 + np.diag(steps)])
        res = minimize(
            loss,
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 90, "fatol": 1e-4},
        )
        iou_val = 1.0 - float(res.fun)
        if best is None or iou_val > best["iou"]:
            az, el, inv_f, sc, tx, ty = [float(val) for val in res.x]
            best = {
                "azim": az % 360.0,
                "elev": el,
                "inv_focal": inv_f,
                "scale": sc,
                "tx": tx,
                "ty": ty,
                "iou": iou_val,
            }
    return best


def _weld_vertices(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weld coincident vertices so UV seams never split silhouette edges or Laplacian neighbors."""
    size = float(np.ptp(v, axis=0).max()) or 1.0
    q = np.round(v / (size * 1e-5)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return v[first], inv[f], inv.ravel()


def _edge_face_map(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique undirected edges `[E, 2]` and incident face indices `(f0, f1)` (`f1 == -1` for boundary)."""
    e01 = f[:, [0, 1]]
    e12 = f[:, [1, 2]]
    e20 = f[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_f = np.concatenate([np.arange(len(f)), np.arange(len(f)), np.arange(len(f))])
    sorted_e = np.sort(all_e, axis=1)
    order = np.lexsort((sorted_e[:, 1], sorted_e[:, 0]))
    se = sorted_e[order]
    sf = all_f[order]

    same_next = np.zeros(len(se), dtype=bool)
    same_next[:-1] = (se[:-1, 0] == se[1:, 0]) & (se[:-1, 1] == se[1:, 1])
    is_second = np.zeros(len(se), dtype=bool)
    is_second[1:] = same_next[:-1]

    idx_first = np.where(~is_second)[0]
    edges = se[idx_first]
    f0 = sf[idx_first]
    f1 = np.full(len(edges), -1, dtype=np.int64)
    has_pair = same_next[idx_first]
    f1[has_pair] = sf[idx_first[has_pair] + 1]
    return edges, f0, f1


def _build_laplacian(v: np.ndarray, f: np.ndarray):
    """Distance-weighted graph Laplacian on welded mesh vertices (`L` with positive diagonal)."""
    import scipy.sparse as sp

    edges, _, _ = _edge_face_map(f)
    nv = len(v)
    d = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    mean_d = float(d.mean()) or 1.0
    # Normalized edge weight: independent of overall object scale, ~1.0 for average edges
    w = mean_d / np.maximum(d, mean_d * 0.15)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    vals = np.concatenate([w, w])
    adj = sp.csr_matrix((vals, (rows, cols)), shape=(nv, nv))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lap = sp.diags(deg) - adj
    return lap, edges


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    import cv2

    u8 = mask.astype(np.uint8)
    er = cv2.erode(u8, np.ones((3, 3), np.uint8))
    return (u8 - er) > 0


def _silhouette_anchors(
    v: np.ndarray,
    f: np.ndarray,
    edges: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    fn: np.ndarray,
    d: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    *,
    center: np.ndarray,
    radius: float,
    pose: dict[str, Any],
    rend_mask: np.ndarray,
    target_mask: np.ndarray,
    edt_y: np.ndarray,
    edt_x: np.ndarray,
    max_step_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute anchor mask `[N_v]` and desired 2D normalized-screen delta `[N_v, 2]`."""
    import cv2

    S = target_mask.shape[0]
    xy, persp = _project_vertices(v, d, u, w, center=center, radius=radius, inv_focal=pose["inv_focal"])
    px = xy * pose["scale"] + np.array([pose["tx"], pose["ty"]], dtype=np.float64)

    # Topological silhouette edges (adjacent faces straddling view direction or mesh boundary)
    nd = fn @ d
    sil_edge = (f1 < 0) | ((nd[f0] * nd[f1]) <= 0.0)
    cand_verts = np.unique(edges[sil_edge])

    # Keep only outer / hole silhouette vertices lying right on the rendered mask boundary
    rend_bnd = _mask_boundary(rend_mask)
    dist_rend_bnd = cv2.distanceTransform((~rend_bnd).astype(np.uint8), cv2.DIST_L2, 3)

    # Vertex outward normals for directional consistency filtering
    v_nrm = np.zeros_like(v)
    np.add.at(v_nrm, f[:, 0], fn)
    np.add.at(v_nrm, f[:, 1], fn)
    np.add.at(v_nrm, f[:, 2], fn)
    n2d = np.column_stack((v_nrm @ u, -(v_nrm @ w)))
    n2d_norm = np.linalg.norm(n2d, axis=1, keepdims=True)
    n2d = np.divide(n2d, n2d_norm, out=np.zeros_like(n2d), where=n2d_norm > 1e-8)

    anchor_mask = np.zeros(len(v), dtype=bool)
    anchor_delta_xy = np.zeros((len(v), 2), dtype=np.float64)

    for vi in cand_verts:
        x_f, y_f = px[vi]
        xi, yi = int(round(x_f)), int(round(y_f))
        if not (1 <= xi < S - 1 and 1 <= yi < S - 1):
            continue
        if dist_rend_bnd[yi, xi] > 2.6:
            continue  # interior self-occlusion crease, NOT the object silhouette

        bx = float(edt_x[yi, xi])
        by = float(edt_y[yi, xi])
        dx_px = bx - x_f
        dy_px = by - y_f
        dist_px = math.hypot(dx_px, dy_px)
        if dist_px <= 1.25:
            # Tiny quantization difference: anchor near zero so settled contour parts stay pinned
            anchor_mask[vi] = True
            anchor_delta_xy[vi] = 0.0
            continue

        # Check outward vs inward normal alignment so gaps/concavities don't fold wrong
        inside_target = bool(target_mask[yi, xi])
        vnx, vny = n2d[vi]
        if vnx * vnx + vny * vny > 0.25:
            dot = (dx_px * vnx + dy_px * vny) / dist_px
            if inside_target and dot < 0.05:
                continue
            if (not inside_target) and dot > -0.05:
                continue

        cap = min(dist_px, max_step_px)
        scale_step = (cap / dist_px) * 0.75  # damped step for smooth multi-iter convergence
        dx_world_norm = (dx_px * scale_step) / pose["scale"] / max(persp[vi], 0.35)
        dy_world_norm = (dy_px * scale_step) / pose["scale"] / max(persp[vi], 0.35)
        anchor_mask[vi] = True
        anchor_delta_xy[vi] = (dx_world_norm * radius, dy_world_norm * radius)

    return anchor_mask, anchor_delta_xy


def refine_silhouette(
    mesh,
    image: Any,
    *,
    max_iters: int = 5,
    w_anchor: float = 1.8,
    w_reg: float = 0.03,
    max_total_disp_frac: float = 0.055,
) -> tuple[Any, dict[str, Any]]:
    """Adjust `mesh` silhouette smoothly toward `image` foreground contour in the fitted image plane.

    Returns `(refined_mesh_or_original, stats_dict)`. Never modifies depth along camera ray `d`,
    and rolls back to original if silhouette IoU does not improve cleanly or triangles invert.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.ndimage import distance_transform_edt

    t0 = time.perf_counter()
    target_mask = _square_target_mask(image, size=RENDER_SIZE)
    if target_mask is None or len(mesh.faces) < 32:
        return mesh, {"applied": False, "reason": "no_target_or_tiny_mesh"}

    v_orig = np.asarray(mesh.vertices, dtype=np.float64)
    f_orig = np.asarray(mesh.faces, dtype=np.int64)
    v_w, f_w, inv = _weld_vertices(v_orig, f_orig)
    if len(v_w) < 16 or len(f_w) < 32:
        return mesh, {"applied": False, "reason": "degenerate_welded_mesh"}

    lo, hi = v_w.min(axis=0), v_w.max(axis=0)
    center = (lo + hi) * 0.5
    radius = float(np.linalg.norm(hi - lo) * 0.5) or 1.0
    watertight = bool(getattr(mesh, "is_watertight", False))

    pose = fit_camera_pose(v_w, f_w, target_mask, watertight=watertight, center=center, radius=radius)
    iou_before = pose["iou"]
    if iou_before >= 0.985 or iou_before < 0.55:
        return mesh, {
            "applied": False,
            "reason": "already_aligned" if iou_before >= 0.985 else "low_pose_confidence",
            "iou_before": round(iou_before, 4),
            "azim": round(pose["azim"], 1),
            "elev": round(pose["elev"], 1),
        }

    d, u, w = _camera_basis(pose["azim"], pose["elev"])
    lap, edges = _build_laplacian(v_w, f_w)
    _, f0, f1 = _edge_face_map(f_w)

    tgt_bnd = _mask_boundary(target_mask)
    _, (edt_y, edt_x) = distance_transform_edt(~tgt_bnd, return_indices=True)

    v_cur = v_w.copy()
    best_v = v_w.copy()
    best_iou = iou_before
    max_step_px = max(4.0, 0.04 * RENDER_SIZE)
    max_total_disp = max_total_disp_frac * (radius * 2.0)

    iters_run = 0
    for it in range(max_iters):
        tri = v_cur[f_w]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm = np.linalg.norm(cross, axis=1, keepdims=True)
        fn = np.divide(cross, nrm, out=np.zeros_like(cross), where=nrm > 1e-12)
        fn_m = (fn @ d) >= -0.05 if watertight else None

        xy, _ = _project_vertices(v_cur, d, u, w, center=center, radius=radius, inv_focal=pose["inv_focal"])
        rend_mask = _render_mask(xy, f_w, pose["scale"], pose["tx"], pose["ty"], RENDER_SIZE, fn_mask=fn_m)

        anchors, delta_xy = _silhouette_anchors(
            v_cur, f_w, edges, f0, f1, fn, d, u, w,
            center=center, radius=radius, pose=pose,
            rend_mask=rend_mask, target_mask=target_mask,
            edt_y=edt_y, edt_x=edt_x, max_step_px=max_step_px,
        )
        if int(anchors.sum()) < 4:
            break

        diag_a = sp.diags(anchors.astype(np.float64) * w_anchor)
        mat = lap + diag_a + sp.eye(len(v_cur), format="csr") * w_reg
        rhs = (anchors.astype(np.float64) * w_anchor)[:, None] * delta_xy
        sol_2d = spla.spsolve(mat, rhs)  # [N_v, 2]

        disp_3d = sol_2d[:, 0:1] * u[None, :] - sol_2d[:, 1:2] * w[None, :]
        v_next = v_cur + disp_3d
        # Enforce total cumulative in-plane displacement cap from original position
        tot = v_next - v_w
        tot_mag = np.linalg.norm(tot, axis=1, keepdims=True)
        over = tot_mag[:, 0] > max_total_disp
        if over.any():
            tot[over] *= max_total_disp / tot_mag[over]
            v_next = v_w + tot

        # Guard against inverted / collapsed faces
        tri_n = v_next[f_w]
        cr_n = np.cross(tri_n[:, 1] - tri_n[:, 0], tri_n[:, 2] - tri_n[:, 0])
        if (np.linalg.norm(cr_n, axis=1) < 1e-14).mean() > 0.05:
            break

        xy_n, _ = _project_vertices(v_next, d, u, w, center=center, radius=radius, inv_focal=pose["inv_focal"])
        fn_m_n = ((cr_n / np.maximum(np.linalg.norm(cr_n, axis=1, keepdims=True), 1e-12)) @ d) >= -0.05 if watertight else None
        iou_next = _iou(_render_mask(xy_n, f_w, pose["scale"], pose["tx"], pose["ty"], RENDER_SIZE, fn_mask=fn_m_n), target_mask)
        iters_run = it + 1
        if iou_next > best_iou + 0.0005:
            best_iou = iou_next
            best_v = v_next
            v_cur = v_next
        else:
            break

    elapsed_s = round(time.perf_counter() - t0, 3)
    if best_iou < iou_before + 0.002:
        return mesh, {
            "applied": False,
            "reason": "no_iou_gain",
            "iou_before": round(iou_before, 4),
            "iou_after": round(best_iou, 4),
            "azim": round(pose["azim"], 1),
            "elev": round(pose["elev"], 1),
            "iters": iters_run,
            "time_s": elapsed_s,
        }

    # Map welded vertices back to original vertices (`v_orig + welded_delta`) preserving UVs
    delta_w = best_v - v_w
    out_mesh = mesh.copy()
    out_mesh.vertices = v_orig + delta_w[inv]
    mean_disp_pct = float(np.linalg.norm(delta_w, axis=1).mean() / (2.0 * radius) * 100.0)
    return out_mesh, {
        "applied": True,
        "iou_before": round(iou_before, 4),
        "iou_after": round(best_iou, 4),
        "iou_gain": round(best_iou - iou_before, 4),
        "azim": round(pose["azim"], 1),
        "elev": round(pose["elev"], 1),
        "inv_focal": round(pose["inv_focal"], 3),
        "iters": iters_run,
        "mean_disp_pct": round(mean_disp_pct, 3),
        "time_s": elapsed_s,
    }
