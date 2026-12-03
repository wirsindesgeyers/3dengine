"""Offline scientific benchmark for Idea 1 ("folha de lados vira a textura"):

Evaluates alignment IoU, uncovered silhouette miss rate, 3D re-projection PSNR/SSIM,
swap/mirror detection (`match_panels`), and 4-panel/2-panel splitting across:
  1. Real OpenAI turnaround sheet fixture (`arcade cabinet`).
  2. Real hard-surface assets from `storage/jobs` (`gaspump`, `vcr`, `vhs`, `clock`, `batteries`)
     with realistic synthetic sheet perturbations (aspect drift, bulge/taper overhang, perspective
     trapezoid keystoning, slight rotation) rendered from ground-truth orthographic textures.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "workers"), str(ROOT / "workers" / "texture_faces")]
os.environ.setdefault("HARNESS_STORAGE", str(ROOT / "storage"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

from align import align_panel, foreground_mask  # noqa: E402
from turnaround import ORDER, match_panels, panel_for, split_sheet  # noqa: E402
from views import assign_faces, choose_views, crease_normals, frame, render_texture, template  # noqa: E402

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
JOBS = ROOT / "storage" / "jobs"


def _legacy_bbox_align(img: np.ndarray, sil: np.ndarray) -> tuple[np.ndarray, float]:
    """Original bounding-box alignment before Idea 1 upgrade (for exact A/B comparison)."""
    N = sil.shape[0]
    if img.shape[:2] != (N, N):
        img = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)
    ink = (255 - img.min(-1)) > 28
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if ink.sum() < 100:
        return img, 0.0

    def box(m: np.ndarray):
        ys, xs = np.nonzero(m)
        return np.percentile(xs, 0.5), np.percentile(ys, 0.5), np.percentile(xs, 99.5), np.percentile(ys, 99.5)

    ax0, ay0, ax1, ay1 = box(ink)
    bx0, by0, bx1, by1 = box(sil)
    sx, sy = (bx1 - bx0) / max(ax1 - ax0, 1), (by1 - by0) / max(ay1 - ay0, 1)
    M = np.array([[sx, 0, bx0 - ax0 * sx], [0, sy, by0 - ay0 * sy]], np.float32)
    out = cv2.warpAffine(img, M, (N, N), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    moved = cv2.warpAffine(ink.astype(np.uint8), M, (N, N), flags=cv2.INTER_NEAREST).astype(bool)
    iou = float((moved & sil).sum()) / max(1, int((moved | sil).sum()))
    return out, iou


def _psnr_and_ssim(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """PSNR (dB) and simplified SSIM over masked foreground pixels."""
    if not mask.any():
        return 0.0, 0.0
    p = pred.astype(np.float64)[mask]
    g = gt.astype(np.float64)[mask]
    mse = float(np.mean((p - g) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Windowed SSIM inside tight foreground bbox
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    p_box = cv2.resize(pred[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    g_box = cv2.resize(gt[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    m_box = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_p = cv2.GaussianBlur(p_box, (11, 11), 1.5)
    mu_g = cv2.GaussianBlur(g_box, (11, 11), 1.5)
    sig_p = cv2.GaussianBlur(p_box ** 2, (11, 11), 1.5) - mu_p ** 2
    sig_g = cv2.GaussianBlur(g_box ** 2, (11, 11), 1.5) - mu_g ** 2
    sig_pg = cv2.GaussianBlur(p_box * g_box, (11, 11), 1.5) - mu_p * mu_g
    ssim_map = ((2 * mu_p * mu_g + C1) * (2 * sig_pg + C2)) / ((mu_p ** 2 + mu_g ** 2 + C1) * (sig_p + sig_g + C2))
    return psnr, float(ssim_map[m_box].mean())


def _miss_rate(img: np.ndarray, sil: np.ndarray) -> float:
    fg = foreground_mask(img)
    return float((sil & ~fg).sum()) / max(1, int(sil.sum()))


def _perturb_panel(img: np.ndarray, sil: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Apply realistic AI-turnaround geometric distortions (scale drift, bulge/taper, keystone, tilt)."""
    N = sil.shape[0]
    ys, xs = np.nonzero(sil)
    if not len(xs):
        return img
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    w, h = max(x1 - x0, 10.0), max(y1 - y0, 10.0)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5

    # Normalized coordinates [-1, 1] inside bbox
    gy, gx = np.mgrid[0:N, 0:N].astype(np.float32)
    nx = (gx - cx) / (w * 0.5)
    ny = (gy - cy) / (h * 0.5)

    # Random smooth deformation (non-uniform top/bottom taper, side bulge, perspective, tilt)
    sx = 1.0 + rng.uniform(-0.06, 0.06) * strength
    sy = 1.0 + rng.uniform(-0.06, 0.06) * strength
    taper_x = rng.uniform(-0.06, 0.06) * strength
    bulge_x = rng.uniform(-0.07, 0.07) * strength
    slope_y = rng.uniform(-0.06, 0.06) * strength
    rot = rng.uniform(-0.025, 0.025) * strength  # radians

    src_nx = nx / sx + taper_x * ny * nx + bulge_x * np.sin(np.pi * ny) * nx + rot * ny
    src_ny = ny / sy + slope_y * nx * (ny + 1.0) * 0.5 - rot * nx
    map_x = (cx + src_nx * (w * 0.5)).astype(np.float32)
    map_y = (cy + src_ny * (h * 0.5)).astype(np.float32)

    warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mask = cv2.remap(sil.astype(np.uint8), map_x, map_y, interpolation=cv2.INTER_NEAREST) > 0
    warped[~mask] = 255
    wys, wxs = np.nonzero(mask)
    if not len(wxs):
        return img
    return warped[max(0, wys.min() - 4) : wys.max() + 5, max(0, wxs.min() - 4) : wxs.max() + 5]


def _pack_row(panels: list[np.ndarray], canvas_size: tuple[int, int] = (1536, 1024)) -> np.ndarray:
    """Pack 2 or 4 panels horizontally into a turnaround sheet image."""
    W, H = canvas_size
    sheet = np.full((H, W, 3), 255, np.uint8)
    n = len(panels)
    gap = max(24, W // (n * 8))
    slot_w = (W - gap * (n + 1)) // n
    max_h = int(H * 0.78)
    for i, p in enumerate(panels):
        ph, pw = p.shape[:2]
        sc = min(slot_w / max(pw, 1), max_h / max(ph, 1))
        nw, nh = max(8, int(round(pw * sc))), max(8, int(round(ph * sc)))
        resized = cv2.resize(p, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = gap + i * (slot_w + gap) + (slot_w - nw) // 2
        y0 = (H - nh) // 2
        sheet[y0 : y0 + nh, x0 : x0 + nw] = resized
    return sheet


def eval_arcade_fixture() -> dict:
    mesh = trimesh.load(str(FIX / "mesh_clean.glb"), force="mesh")
    mesh.merge_vertices()
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    normals, areas = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    views = choose_views(normals, areas, max_views=7)
    fr = frame(V, views, 1024)
    owner, ids = assign_faces(V, F, normals, areas, views, fr)
    cnorm = crease_normals(V, F)
    sheet = np.asarray(Image.open(FIX / "turnaround_sheet.png").convert("RGB"))
    got = split_sheet(sheet)
    assert got is not None and len(got) == 4
    panels = dict(zip(ORDER, got))

    sils = {}
    for k, vw in enumerate(views):
        if " " not in vw.name and vw.name in ORDER:
            sils[vw.name] = template(V, F, normals, vw, fr, k, ids[k], corner_normals=cnorm)[1]

    # Test orientation invariance: normal + swapped + flipped
    matched_norm, fixes_norm = match_panels(panels, sils)
    swapped = {**panels, "left": panels["right"], "right": panels["left"]}
    matched_swap, fixes_swap = match_panels(swapped, sils)
    mirrored = {**panels, "left": np.ascontiguousarray(panels["left"][:, ::-1])}
    matched_mir, fixes_mir = match_panels(mirrored, sils)

    rows = []
    for k, vw in enumerate(views):
        panel = panel_for(vw.name, matched_norm)
        if panel is None:
            continue
        sil = sils[vw.name]
        t0 = time.perf_counter()
        old_img, old_iou = _legacy_bbox_align(panel, sil)
        t1 = time.perf_counter()
        new_img, new_iou = align_panel(panel, sil)
        t2 = time.perf_counter()
        rows.append({
            "view": vw.name,
            "old_iou": round(old_iou, 4),
            "new_iou": round(new_iou, 4),
            "old_miss_pct": round(_miss_rate(old_img, sil) * 100, 2),
            "new_miss_pct": round(_miss_rate(new_img, sil) * 100, 2),
            "old_ms": round((t1 - t0) * 1000, 1),
            "new_ms": round((t2 - t1) * 1000, 1),
        })
    return {
        "views": rows,
        "norm_fixes": fixes_norm,
        "swap_detected": bool(fixes_swap),
        "mirror_detected": bool(fixes_mir),
    }


def eval_multi_object(strength: float = 1.0) -> list[dict]:
    rng = np.random.default_rng(42 if strength == 1.0 else 99)
    candidates = [
        ("gaspump", JOBS / "e3dd87afe961"),
        ("vcr", JOBS / "a043faa454cc"),
        ("vhs", JOBS / "a609d4ce8a01"),
        ("clock", JOBS / "47eac6e0926a"),
        ("batteries", JOBS / "d3ceb89fc87c"),
    ]
    results = []
    for name, jdir in candidates:
        post_glb = jdir / "04_postprocess" / "model.glb"
        tex_glb = jdir / "05_texture_faces" / "model.glb"
        if not post_glb.exists() or not tex_glb.exists():
            continue
        mesh = trimesh.load(str(post_glb), force="mesh")
        mesh.merge_vertices()
        V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
        normals, areas = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
        views = choose_views(normals, areas, max_views=7)
        fr = frame(V, views, 1024)
        owner, ids = assign_faces(V, F, normals, areas, views, fr)

        gt_mesh = trimesh.load(str(tex_glb), force="mesh", process=False)
        gt_tex = np.asarray(gt_mesh.visual.material.baseColorTexture.convert("RGB"))
        gV, gF, gUV = np.asarray(gt_mesh.vertices), np.asarray(gt_mesh.faces), np.asarray(gt_mesh.visual.uv)

        gt_panels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, vw in enumerate(views):
            if " " not in vw.name and vw.name in ORDER and len(vw.faces):
                r, have = render_texture(gV, gF, gUV, gt_tex, vw, fr, k)
                gt_panels[vw.name] = (r, ids[k] > 0)

        # Build perturbed sheet
        raw_list = []
        avail_sides = [s for s in ORDER if s in gt_panels]
        for s in avail_sides:
            gt_img, sil = gt_panels[s]
            raw_list.append(_perturb_panel(gt_img, sil, rng, strength=strength))
        if len(raw_list) == 4:
            sheet4 = _pack_row(raw_list, (1536, 1024))
            split4 = split_sheet(sheet4, expect=4)
            pair1 = split_sheet(_pack_row([raw_list[0], raw_list[2]], (1536, 1024)), expect=2)
            pair2 = split_sheet(_pack_row([raw_list[1], raw_list[3]], (1536, 1024)), expect=2)
            assert split4 is not None and pair1 is not None and pair2 is not None, f"{name} split failed"
            panels = dict(zip(avail_sides, split4))
            w_4 = int(np.mean([p.shape[1] for p in split4]))
            w_2 = int(np.mean([p.shape[1] for p in (pair1 + pair2)]))
        else:
            panels = dict(zip(avail_sides, raw_list))
            w_4 = int(np.mean([p.shape[1] for p in raw_list]))
            w_2 = w_4

        old_ious, new_ious = [], []
        side_old, side_new = [], []
        old_psnr, new_psnr, old_ssim, new_ssim = [], [], [], []
        accepted_old = accepted_new = 0

        for s in avail_sides:
            gt_img, sil = gt_panels[s]
            p = panels[s]
            o_img, o_iou = _legacy_bbox_align(p, sil)
            n_img, n_iou = align_panel(p, sil)
            old_ious.append(o_iou)
            new_ious.append(n_iou)
            if s in ("left", "right"):
                side_old.append(o_iou)
                side_new.append(n_iou)
            if o_iou >= 0.90:
                accepted_old += 1
            if n_iou >= 0.90:
                accepted_new += 1
            op, os_ = _psnr_and_ssim(o_img, gt_img, sil)
            np_, ns_ = _psnr_and_ssim(n_img, gt_img, sil)
            old_psnr.append(op)
            new_psnr.append(np_)
            old_ssim.append(os_)
            new_ssim.append(ns_)

        results.append({
            "object": name,
            "straight_views": len(avail_sides),
            "old_iou_mean": round(float(np.mean(old_ious)), 4),
            "new_iou_mean": round(float(np.mean(new_ious)), 4),
            "old_side_min": round(float(np.min(side_old)) if side_old else 0.0, 4),
            "new_side_min": round(float(np.min(side_new)) if side_new else 0.0, 4),
            "accepted_old": f"{accepted_old}/{len(avail_sides)}",
            "accepted_new": f"{accepted_new}/{len(avail_sides)}",
            "old_psnr": round(float(np.mean(old_psnr)), 2),
            "new_psnr": round(float(np.mean(new_psnr)), 2),
            "old_ssim": round(float(np.mean(old_ssim)), 4),
            "new_ssim": round(float(np.mean(new_ssim)), 4),
            "panel_px_4up": w_4,
            "panel_px_2up": w_2,
        })
    return results


def eval_edge_cases() -> dict:
    """Verify light-colored objects keep interior, wrong shapes don't hallucinate, and swaps work."""
    # 1. Off-white object on pure white sheet
    sil = np.zeros((512, 512), dtype=bool)
    sil[80:430, 140:370] = True
    panel = np.full((380, 260, 3), 255, np.uint8)
    panel[16:364, 16:244] = (238, 236, 232)  # light off-white cabinet
    panel[40:100, 40:220] = (252, 252, 250)  # white label inside
    aligned, iou = align_panel(panel, sil)
    fg = foreground_mask(aligned)
    interior_hole = int((sil[120:390, 170:340] & ~fg[120:390, 170:340]).sum())

    # 2. Completely wrong silhouette (thin horizontal bar vs tall rectangle) -> must stay below 0.72 and NOT warp to 0.90!
    bar = np.full((200, 400, 3), 255, np.uint8)
    bar[85:115, 20:380] = (40, 80, 180)
    tall = np.zeros((512, 512), dtype=bool)
    tall[40:472, 200:312] = True
    # Note bbox fit alone stretches width->width and height->height for axis-aligned rectangles, so test circle vs L-shape!
    l_sil = np.zeros((512, 512), dtype=bool)
    l_sil[60:450, 80:190] = True
    l_sil[340:450, 80:430] = True
    tri_panel = np.full((400, 400, 3), 255, np.uint8)
    pts = np.array([[200, 20], [380, 380], [20, 380]], np.int32)
    cv2.fillPoly(tri_panel, [pts], (40, 100, 200))
    _, wrong_iou = align_panel(tri_panel, l_sil)

    return {
        "offwhite_iou": round(iou, 4),
        "offwhite_interior_holes": interior_hole,
        "wrong_shape_iou": round(wrong_iou, 4),
        "wrong_shape_rejected_below_0_9": wrong_iou < 0.90,
    }


def main() -> None:
    print("=== 1. Real OpenAI Turnaround Fixture (Arcade Cabinet) ===")
    arc = eval_arcade_fixture()
    for r in arc["views"]:
        print(f"  {r['view']:6s}: IoU {r['old_iou']:.4f} -> {r['new_iou']:.4f} | "
              f"miss {r['old_miss_pct']:.2f}% -> {r['new_miss_pct']:.2f}% | "
              f"time {r['old_ms']}ms -> {r['new_ms']}ms")
    print(f"  match_panels: normal_fixes={arc['norm_fixes']} swap_detected={arc['swap_detected']} mirror_detected={arc['mirror_detected']}")

    for label, s in (("2A. Multi-Object Stress (Moderate Drift)", 1.0), ("2B. Multi-Object Stress (Heavy Drift)", 1.6)):
        print(f"\n=== {label} ===")
        rows = eval_multi_object(strength=s)
        for r in rows:
            print(f"  {r['object']:10s} ({r['straight_views']}v): IoU {r['old_iou_mean']:.4f}->{r['new_iou_mean']:.4f} "
                  f"(side min {r['old_side_min']:.4f}->{r['new_side_min']:.4f}) | "
                  f"acc {r['accepted_old']}->{r['accepted_new']} | "
                  f"PSNR {r['old_psnr']}->{r['new_psnr']}dB | SSIM {r['old_ssim']:.4f}->{r['new_ssim']:.4f} | "
                  f"px(4up/2up)={r['panel_px_4up']}/{r['panel_px_2up']}")

    print("\n=== 3. Edge Cases ===")
    print(" ", json.dumps(eval_edge_cases(), ensure_ascii=False))


if __name__ == "__main__":
    main()
