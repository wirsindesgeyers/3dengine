"""Non-rigid alignment of an orthogonal AI painting onto a mesh view's silhouette.

Stage 1 aligns bounding boxes (with a small scale/offset refinement) so straight-box views fit
cleanly without distortion. When slanted roofs, bevels, or overhanging details leave the contour
below near-exact alignment, Stage 2 solves a regularized Thin-Plate Spline between matched
contours (checking the Jacobian determinant so no fold occurs), and Stage 3 applies bounded
signed-distance optical flow. Any remaining sub-percent border sliver inside the silhouette is
filled from the eroded foreground edge so white background halos never reach the 3D UV edges.
"""

from __future__ import annotations

import numpy as np


def bleed_outside(img: np.ndarray, sil: np.ndarray, px: int = 24) -> np.ndarray:
    """Repeat the nearest interior object color outside `sil` so UV mip edges show no white seams."""
    import cv2

    out = img.copy()
    eroded = cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    have = eroded if eroded.sum() > 0 else sil.astype(bool)
    out[~have] = 0
    acc = out.astype(np.float32)
    w = have.astype(np.float32)
    k = np.ones((3, 3), np.float32)
    for _ in range(px):
        grown_c = cv2.filter2D(acc * w[..., None], -1, k)
        grown_w = cv2.filter2D(w, -1, k)
        new = (grown_w > 0) & (w == 0)
        if not new.any():
            break
        acc[new] = grown_c[new] / grown_w[new, None]
        w[new] = 1
    return np.clip(acc, 0, 255).astype(np.uint8)


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """Object silhouette on a plain white/light sheet via border flood-fill (keeps interior white art)."""
    import cv2

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3] > 128
        if 0 < int(alpha.sum()) < int(alpha.size * 0.98):
            return cv2.morphologyEx(alpha.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    rgb = img[..., :3]
    H, W = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_min = int(np.percentile(border.min(-1), 25))
    if bg_min >= 250:
        thresh, chroma = 245, 12
    else:
        thresh, chroma = min(244, max(220, bg_min - 14)), 16

    def flood(t: int, c: int) -> np.ndarray:
        pad = cv2.copyMakeBorder(rgb, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        w = (pad.min(-1) >= t) & ((pad.max(-1).astype(int) - pad.min(-1).astype(int)) <= c)
        bg = np.zeros((H + 18, W + 18), np.uint8)
        cv2.floodFill((w.astype(np.uint8) * 255).copy(), bg, (0, 0), 128)
        fg = ~(bg[1:-1, 1:-1] > 0)[8:-8, 8:-8]
        if min(H, W) < 80:
            return fg
        return cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    fg = flood(thresh, chroma)
    if fg.mean() < 0.01 and bg_min >= 245:
        fg = flood(min(251, bg_min - 4), 10)
    return fg


def _box(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    return float(np.percentile(xs, 0.5)), float(np.percentile(ys, 0.5)), float(np.percentile(xs, 99.5)), float(np.percentile(ys, 99.5))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def quick_affine_iou(panel: np.ndarray, sil: np.ndarray, work: int = 192) -> float:
    """Fast coarse IoU between a cropped panel's foreground mask and a target silhouette."""
    import cv2

    fg = panel if panel.dtype == bool else foreground_mask(panel)
    if fg.sum() < 50 or sil.sum() < 50:
        return 0.0
    s_small = cv2.resize(sil.astype(np.uint8), (work, work), interpolation=cv2.INTER_NEAREST) > 0
    ax0, ay0, ax1, ay1 = _box(fg)
    bx0, by0, bx1, by1 = _box(s_small)
    sx = (bx1 - bx0) / max(ax1 - ax0, 1.0)
    sy = (by1 - by0) / max(ay1 - ay0, 1.0)
    M = np.array([[sx, 0, bx0 - ax0 * sx], [0, sy, by0 - ay0 * sy]], np.float32)
    warped = cv2.warpAffine(fg.astype(np.uint8), M, (work, work), flags=cv2.INTER_NEAREST) > 0
    return _iou(warped, s_small)


def _sample_contour(mask: np.ndarray, n_pts: int = 180) -> np.ndarray | None:
    import cv2

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 200 or len(best) < 12:
        return None
    cnt = best[:, 0, :].astype(np.float64)
    x, y = cnt[:, 0], cnt[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        cnt = cnt[::-1]
    d = np.linalg.norm(np.diff(np.vstack([cnt, cnt[:1]]), axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    if s[-1] < 10.0:
        return None
    t = np.linspace(0, s[-1], n_pts, endpoint=False)
    return np.stack([np.interp(t, s, np.r_[cnt[:, 0], cnt[0, 0]]),
                     np.interp(t, s, np.r_[cnt[:, 1], cnt[0, 1]])], 1)


def _curvature(pts: np.ndarray, step: int = 4) -> np.ndarray:
    a = np.roll(pts, step, axis=0) - pts
    b = np.roll(pts, -step, axis=0) - pts
    na = np.linalg.norm(a, axis=1) + 1e-6
    nb = np.linalg.norm(b, axis=1) + 1e-6
    return 1.0 + np.clip((a * b).sum(1) / (na * nb), -1.0, 1.0)


def _warp_tps(img: np.ndarray, mask: np.ndarray, sil: np.ndarray, cur_iou: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Smooth corner-aware contour TPS warp, accepted only when Jacobian > 0 and IoU clearly improves."""
    import cv2
    from scipy.interpolate import RBFInterpolator
    from scipy.optimize import linear_sum_assignment

    N = sil.shape[0]
    n_pts = 180
    p_dst = _sample_contour(sil, n_pts)
    p_src = _sample_contour(mask, n_pts)
    if p_dst is None or p_src is None:
        return img, mask, cur_iou
    k_dst, k_src = _curvature(p_dst), _curvature(p_src)

    best_sh, best_sc = 0, 1e18
    for sh in range(0, n_pts, 2):
        ps, ks = np.roll(p_src, sh, axis=0), np.roll(k_src, sh)
        sc = float(np.sum((p_dst - ps) ** 2)) + (N * 0.04) ** 2 * float(np.sum((k_dst - ks) ** 2))
        if sc < best_sc:
            best_sc, best_sh = sc, sh
    for sh in range(best_sh - 2, best_sh + 3):
        ps, ks = np.roll(p_src, sh, axis=0), np.roll(k_src, sh)
        sc = float(np.sum((p_dst - ps) ** 2)) + (N * 0.04) ** 2 * float(np.sum((k_dst - ks) ** 2))
        if sc < best_sc:
            best_sc, best_sh = sc, sh

    p_src, k_src = np.roll(p_src, best_sh, axis=0), np.roll(k_src, best_sh)
    t_dst = np.roll(p_dst, -3, axis=0) - np.roll(p_dst, 3, axis=0)
    t_src = np.roll(p_src, -3, axis=0) - np.roll(p_src, 3, axis=0)
    t_dst /= np.maximum(np.linalg.norm(t_dst, axis=1, keepdims=True), 1e-6)
    t_src /= np.maximum(np.linalg.norm(t_src, axis=1, keepdims=True), 1e-6)
    idx = np.arange(n_pts)
    di = np.minimum(np.abs(idx[:, None] - idx[None, :]), n_pts - np.abs(idx[:, None] - idx[None, :]))
    cost = (
        np.sum((p_dst[:, None, :] - p_src[None, :, :]) ** 2, axis=-1)
        + (di * 1.5) ** 2
        + (1.0 - (t_dst @ t_src.T)) * (N * 0.025) ** 2
        + ((k_dst[:, None] - k_src[None, :]) ** 2) * (N * 0.03) ** 2
    )
    _, ci = linear_sum_assignment(cost)

    corners = np.array([
        [0, 0], [N - 1, 0], [N - 1, N - 1], [0, N - 1],
        [N // 2, 0], [N // 2, N - 1], [0, N // 2], [N - 1, N // 2],
    ], np.float64)
    all_dst = np.vstack([p_dst, corners]) / N
    all_src = np.vstack([p_src[ci], corners]) / N
    rbf = RBFInterpolator(all_dst, all_src - all_dst, kernel="thin_plate_spline", smoothing=3.0e-4)

    g = 128
    gy, gx = np.mgrid[0:g, 0:g].astype(np.float64) / (g - 1)
    dxy = rbf(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(g, g, 2) * N
    mx, my = gx * (N - 1) + dxy[..., 0], gy * (N - 1) + dxy[..., 1]
    dx_x, dx_y = np.gradient(mx)
    dy_x, dy_y = np.gradient(my)
    min_det = float(((dx_y * dy_x - dx_x * dy_y) / ((N - 1) / (g - 1)) ** 2).min())
    if min_det <= 0.08:
        return img, mask, cur_iou

    map_x = cv2.resize(mx.astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    map_y = cv2.resize(my.astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    out = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mout = cv2.remap(mask.astype(np.uint8), map_x, map_y, interpolation=cv2.INTER_NEAREST) > 0
    iou = _iou(mout, sil)
    if iou >= cur_iou + 0.003:
        return out, mout, iou
    return img, mask, cur_iou


def _warp_sdf_flow(img: np.ndarray, mask: np.ndarray, sil: np.ndarray, cur_iou: float, max_px: float = 10.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Bounded DIS optical flow over smoothed signed distance maps of silhouette and foreground."""
    import cv2

    N = sil.shape[0]
    w = 256
    ms = cv2.resize(mask.astype(np.uint8), (w, w), interpolation=cv2.INTER_NEAREST)
    ss = cv2.resize(sil.astype(np.uint8), (w, w), interpolation=cv2.INTER_NEAREST)

    def sdf(m: np.ndarray) -> np.ndarray:
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        return (np.clip(dist / 10.0 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    flow = dis.calc(sdf(ss), sdf(ms), None)
    flow = cv2.GaussianBlur(flow, (0, 0), w * 0.015)
    lim = max_px * w / max(N, 1)
    mag = np.linalg.norm(flow, axis=-1, keepdims=True)
    flow = flow * np.minimum(1.0, lim / np.maximum(mag, 1e-6))

    fl_full = cv2.resize(flow, (N, N), interpolation=cv2.INTER_LINEAR) * (N / w)
    gy, gx = np.mgrid[0:N, 0:N].astype(np.float32)
    out = cv2.remap(img, gx + fl_full[..., 0], gy + fl_full[..., 1], interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mout = cv2.remap(mask.astype(np.uint8), gx + fl_full[..., 0], gy + fl_full[..., 1], interpolation=cv2.INTER_NEAREST) > 0
    iou = _iou(mout, sil)
    if iou >= cur_iou + 0.002:
        return out, mout, iou
    return img, mask, cur_iou


def align_panel(img: np.ndarray, sil: np.ndarray, *, nonrigid: bool = True, fill_edges: bool = True) -> tuple[np.ndarray, float]:
    """Fit a cropped panel (or square AI painting) onto `sil` [N,N].

    Returns `(aligned RGB [N,N,3], geometric silhouette IoU before edge sliver bleed)`.
    """
    import cv2

    N = sil.shape[0]
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        rgb = np.clip(img[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
        fg = foreground_mask(img)
    else:
        rgb = img
        fg = foreground_mask(rgb)

    if fg.sum() < 100 or sil.sum() < 100:
        return cv2.resize(rgb, (N, N), interpolation=cv2.INTER_AREA), 0.0

    ax0, ay0, ax1, ay1 = _box(fg)
    bx0, by0, bx1, by1 = _box(sil)
    sx, sy = (bx1 - bx0) / max(ax1 - ax0, 1.0), (by1 - by0) / max(ay1 - ay0, 1.0)
    best_M = np.array([[sx, 0, bx0 - ax0 * sx], [0, sy, by0 - ay0 * sy]], np.float32)
    fg_u8 = fg.astype(np.uint8)
    best_mask = cv2.warpAffine(fg_u8, best_M, (N, N), flags=cv2.INTER_NEAREST) > 0
    best_iou = _iou(best_mask, sil)

    # Small scale/translation refinement over 256x256 to prevent thin knobs from throwing off main body
    if best_iou < 0.99:
        w = min(256, N)
        s_small = cv2.resize(sil.astype(np.uint8), (w, w), interpolation=cv2.INTER_NEAREST) > 0
        cx_a, cy_a = (ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5
        cx_b, cy_b = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
        best_small, cand_M = -1.0, best_M
        for dsx in (0.97, 0.99, 1.0, 1.01, 1.03):
            for dsy in (0.97, 0.99, 1.0, 1.01, 1.03):
                ssx, ssy = sx * dsx, sy * dsy
                for ox in (-4, 0, 4):
                    for oy in (-4, 0, 4):
                        tx, ty = (cx_b + ox) - cx_a * ssx, (cy_b + oy) - cy_a * ssy
                        Ms = np.array([[ssx * w / N, 0, tx * w / N], [0, ssy * w / N, ty * w / N]], np.float32)
                        wm = cv2.warpAffine(fg_u8, Ms, (w, w), flags=cv2.INTER_NEAREST) > 0
                        sc = _iou(wm, s_small)
                        if sc > best_small:
                            best_small, cand_M = sc, np.array([[ssx, 0, tx], [0, ssy, ty]], np.float32)
        m_cand = cv2.warpAffine(fg_u8, cand_M, (N, N), flags=cv2.INTER_NEAREST) > 0
        iou_cand = _iou(m_cand, sil)
        if iou_cand > best_iou:
            best_M, best_mask, best_iou = cand_M, m_cand, iou_cand

    aligned = cv2.warpAffine(rgb, best_M, (N, N), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    if nonrigid and 0.72 <= best_iou < 0.985:
        try:
            aligned, best_mask, best_iou = _warp_tps(aligned, best_mask, sil, best_iou)
        except Exception:
            pass
    if nonrigid and 0.72 <= best_iou < 0.990:
        try:
            aligned, best_mask, best_iou = _warp_sdf_flow(aligned, best_mask, sil, best_iou)
        except Exception:
            pass

    if fill_edges and best_iou >= 0.72:
        core = cv2.erode(best_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        src_mask = core if core.sum() > 0.5 * best_mask.sum() else best_mask
        if (sil & ~src_mask).any():
            bled = bleed_outside(aligned, src_mask, px=16)
            anti_halo = sil & (~best_mask | (~src_mask & ((aligned.min(-1).astype(int) - bled.min(-1).astype(int)) > 25)))
            if anti_halo.any():
                out = aligned.copy()
                out[anti_halo] = bled[anti_halo]
                aligned = out

    return aligned, best_iou
