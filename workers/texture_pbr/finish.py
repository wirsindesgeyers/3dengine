"""Inline PBR finish stage executed inside `workers/texture_pbr` (same warm Python/CUDA process).

Eliminates the ~25-30 s cold start of spawning `workers/texture_hy3d` a second time by importing
`MeshRender` directly without pulling in `hy3dgen.texgen.__init__` (`diffusers`/`xatlas`), using
the pure-PyTorch `custom_rasterizer` shim already bundled in `workers/texture_hy3d/shims`.
"""

from __future__ import annotations

import io
import os
import sys
import time
import types
from pathlib import Path

WORKERS_DIR = Path(__file__).resolve().parent.parent
HY_DIR = WORKERS_DIR / "texture_hy3d"
HY_SHIMS = HY_DIR / "shims"
HY_THIRD = WORKERS_DIR / "third_party" / "Hunyuan3D-2"
FACES_DIR = WORKERS_DIR / "texture_faces"


def _ensure_hy_imports() -> None:
    """Expose `MeshRender`, `bake`, `reference`, and `uv` without loading diffusers/xatlas."""
    for p in (str(WORKERS_DIR), str(HY_DIR), str(HY_SHIMS), str(HY_THIRD)):
        if p not in sys.path:
            sys.path.insert(0, p)
    for stub_name in ("xatlas", "diffusers", "transformers", "accelerate"):
        sys.modules.setdefault(stub_name, types.ModuleType(stub_name))
    dr_dir = HY_THIRD / "hy3dgen" / "texgen" / "differentiable_renderer"
    if "hy3dgen.texgen.differentiable_renderer" not in sys.modules:
        p1 = types.ModuleType("hy3dgen")
        p1.__path__ = [str(dr_dir.parents[1])]
        p2 = types.ModuleType("hy3dgen.texgen")
        p2.__path__ = [str(dr_dir.parent)]
        p3 = types.ModuleType("hy3dgen.texgen.differentiable_renderer")
        p3.__path__ = [str(dr_dir)]
        sys.modules["hy3dgen"] = p1
        sys.modules["hy3dgen.texgen"] = p2
        sys.modules["hy3dgen.texgen.differentiable_renderer"] = p3


def _white_matte_rgba(img, size: int = 1024):
    """Fast pure-OpenCV background removal for clean white-background turnaround panels."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(img.convert("RGB"), np.uint8)
    h, w = rgb.shape[:2]
    # Flood-fill connected near-white background starting from image borders
    mask = np.zeros((h + 2, w + 2), np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg_seed = np.zeros((h, w), np.uint8)
    for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if gray[sy, sx] > 235:
            cv2.floodFill(gray.copy(), mask, (sx, sy), 0, loDiff=18, upDiff=18, flags=cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    bg_seed = mask[1:-1, 1:-1] > 0
    fg = (~bg_seed).astype(np.uint8)
    # Remove tiny specks and soften edge 1px
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == largest).astype(np.uint8)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (3, 3), 0.7)
    ys, xs = np.nonzero(fg)
    if ys.size == 0:
        return Image.fromarray(np.concatenate([rgb, (alpha * 255).astype(np.uint8)[..., None]], -1), "RGBA")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    rgba = np.concatenate([rgb, np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., None]], -1)
    crop = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")
    cw, ch = crop.size
    side = int(round(max(cw, ch) / 0.85))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def _load_extra_views(ctx, p: dict) -> dict:
    """Load optional zero-cost turnaround views from `turnaround_path` sheet or `extra_views` dict."""
    import numpy as np
    from PIL import Image

    out: dict = {}
    sheet_path = p.get("turnaround_path")
    if sheet_path and Path(sheet_path).is_file():
        try:
            if str(FACES_DIR) not in sys.path:
                sys.path.insert(0, str(FACES_DIR))
            from turnaround import ORDER, split_sheet  # type: ignore

            with Image.open(sheet_path) as im:
                rgb_arr = np.asarray(im.convert("RGB"))
            got = split_sheet(rgb_arr)
            if got:
                for name, arr in zip(ORDER, got):
                    if name != "front":
                        out[name] = _white_matte_rgba(Image.fromarray(arr), 1024)
            else:
                ctx.log("turnaround_path: não encontrei 4 vistas separadas na folha", "warning")
        except Exception as e:  # noqa: BLE001 — optional turnaround input
            ctx.log(f"falha ao dividir turnaround_path: {e}", "warning")
    extra = p.get("extra_views") or {}
    if isinstance(extra, dict):
        for name in ("right", "back", "left"):
            vp = extra.get(name)
            if vp and Path(vp).is_file():
                out[name] = Image.open(vp).convert("RGBA")
    return out


def _infer_transform(high_bounds, low_bounds) -> dict:
    (hl, hh), (ll, lh) = high_bounds, low_bounds
    scale = float((lh[1] - ll[1]) / max(hh[1] - hl[1], 1e-9))
    if abs(scale - 1.0) < 0.02:
        scale = 1.0
    return {"translate": [-(hl[0] + hh[0]) / 2, -hl[1], -(hl[2] + hh[2]) / 2], "scale": scale}


def _align_turnaround(align_fn, front_mask_fn, render, refs_np: dict, base_azim: float) -> tuple[dict, float]:
    """Align turnaround panels (right/back/left) picking the best base azimuth offset.

    Straight-on orthographic sheets match `base_azim=0` even when the user's front photo was 3/4
    (e.g. `azim=30°`). Trying both `azim` and `0` when `abs(azim) >= 15` keeps sides crisp.
    """
    from backview import pick_side_order

    offsets = [base_azim]
    if abs(base_azim) >= 15:
        offsets.append(0.0)
    best_aligned: dict = {}
    best_azim = base_azim
    best_score = -1.0
    for az in offsets:
        aligned, _ = pick_side_order(align_fn, front_mask_fn, render, refs_np, az)
        if "back" in refs_np:
            th_b, st_b = align_fn(refs_np["back"], front_mask_fn(render, 1024, az + 180, 0))
            aligned["back"] = (refs_np["back"], th_b, st_b)
        mean_iou = sum(v[2]["iou"] for v in aligned.values()) / max(1, len(aligned))
        if mean_iou > best_score:
            best_score = mean_iou
            best_aligned = aligned
            best_azim = az
    return best_aligned, best_azim


def bake_ambient_occlusion(
    raster,
    verts_np,
    faces_np,
    uvs_np,
    normals_np,
    tex_size: int,
    *,
    n_views: int = 28,
    rast_res: int = 256,
) -> tuple:
    """Fast GPU multi-view hemisphere depth-buffer Ambient Occlusion -> uint8 [tex_size, tex_size].

    Packs real 3D self-occlusion into the `R` channel of glTF ORM (`metallic_roughness.png`),
    so Godot/Unity/Unreal/Blender get contact shadows in crevices, pockets, and under rims.
    """
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F

    device = "cuda"
    v_t = torch.from_numpy(verts_np.astype(np.float32)).to(device)
    n_t = F.normalize(torch.from_numpy(normals_np.astype(np.float32)).to(device), dim=-1)
    f_t = torch.from_numpy(faces_np.astype(np.int32)).to(device)
    uv_t = torch.from_numpy(uvs_np.astype(np.float32)).to(device)

    lo = v_t.min(0).values
    hi = v_t.max(0).values
    center = (lo + hi) * 0.5
    radius = float((hi - lo).norm().item()) * 0.55
    if radius < 1e-6:
        return np.full((tex_size, tex_size), 255, dtype=np.uint8), {"ao_mean": 1.0, "ao_min": 1.0, "views": 0}

    # Pre-rasterize UV-space world position & normal once at tex_size (downsampled to <= 1024 for speed)
    ao_size = min(tex_size, 1024)
    one = torch.ones_like(uv_t[:, :1])
    uv_clip = torch.cat([uv_t[:, :1] * 2.0 - 1.0, (1.0 - uv_t[:, 1:2]) * 2.0 - 1.0, torch.zeros_like(one), one], dim=-1)[None]
    findices, bary = raster.rasterize(uv_clip, f_t, (ao_size, ao_size))
    covered = findices > 0
    if not bool(covered.any()):
        return np.full((tex_size, tex_size), 255, dtype=np.uint8), {"ao_mean": 1.0, "ao_min": 1.0, "views": 0}
    attrs = torch.cat([v_t, n_t], dim=-1)[None]
    texel = raster.interpolate(attrs, findices, bary, f_t)[0]
    P = texel[..., :3]
    N = F.normalize(texel[..., 3:6], dim=-1)

    # Fibonacci sphere directions (biased slightly toward upper/equatorial hemisphere)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n_views):
        y = 1.0 - (i / float(max(1, n_views - 1))) * 1.65  # +1.0 down to -0.65
        r_xz = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append((math.cos(theta) * r_xz, y, math.sin(theta) * r_xz))

    vis_sum = torch.zeros((ao_size, ao_size), device=device, dtype=torch.float32)
    w_sum = torch.zeros((ao_size, ao_size), device=device, dtype=torch.float32)
    bias = radius * 0.032
    soft = radius * 0.065

    v_rel = v_t - center
    p_rel = P - center
    for dx, dy, dz in dirs:
        d = torch.tensor([dx, dy, dz], device=device, dtype=torch.float32)
        d = F.normalize(d, dim=0)
        up = torch.tensor([0.0, 1.0, 0.0], device=device) if abs(dy) < 0.9 else torch.tensor([0.0, 0.0, 1.0], device=device)
        right = F.normalize(torch.cross(up, d, dim=0), dim=0)
        true_up = torch.cross(d, right, dim=0)

        # Orthographic projection in [-radius, +radius], depth increases away from camera
        vx = (v_rel @ right) / radius
        vy = (v_rel @ true_up) / radius
        vz = -(v_rel @ d) / radius  # smaller = closer to camera
        v_clip = torch.stack([vx, vy, vz.clamp(-0.99, 0.99), torch.ones_like(vx)], dim=-1)[None]
        dfi, dbary = raster.rasterize(v_clip, f_t, (rast_res, rast_res))
        dmap = raster.interpolate(vz[None, :, None].contiguous(), dfi, dbary, f_t)[0, ..., 0]
        dmap = torch.where(dfi > 0, dmap, torch.full_like(dmap, 1e6))

        cos = (N @ d).clamp(min=0.0)
        active = covered & (cos > 0.05)
        if not bool(active.any()):
            continue
        px = (p_rel @ right) / radius
        py = (p_rel @ true_up) / radius
        pz = -(p_rel @ d) / radius
        grid = torch.stack([px, py], dim=-1)[None]
        surf_z = F.grid_sample(dmap[None, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
        # Occluded if camera hit a surface strictly closer than this texel (beyond self-bias)
        diff = (pz - surf_z) * radius
        occ = ((diff - bias) / max(soft, 1e-5)).clamp(0.0, 1.0)
        vis = 1.0 - occ
        vis_sum = torch.where(active, vis_sum + vis * cos, vis_sum)
        w_sum = torch.where(active, w_sum + cos, w_sum)

    ao = torch.where(w_sum > 1e-4, vis_sum / w_sum.clamp(min=1e-4), torch.ones_like(vis_sum))
    # Gentle shaping keeps crevices crisp without crushing dark painted surfaces
    ao = ao.clamp(0.18, 1.0).pow(0.85)
    vals = ao[covered]
    ao_u8 = (ao.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    if ao_size != tex_size:
        import cv2

        ao_u8 = cv2.resize(ao_u8, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)
    stats = {
        "ao_mean": round(float(vals.mean().item()), 4) if vals.numel() else 1.0,
        "ao_p10": round(float(torch.quantile(vals, 0.10).item()), 4) if vals.numel() else 1.0,
        "views": n_views,
    }
    return ao_u8, stats


def run_finish_inline(
    ctx,
    mesh,
    base_u8,
    mr_u8,
    p: dict,
    tex_size: int,
    render_size: int,
    *,
    moge_normal_path: Path | None = None,
) -> dict:
    """Apply front photo projection, OKLab 3-band color match, soft border feathering, optional
    free turnaround views, dense normal bake (+ MoGe-2 detail), and write final PBR artifacts."""
    _ensure_hy_imports()

    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    import custom_rasterizer as raster
    from bake import bake_normal_map, blend_highfreq_normal, blend_projected_views, extend_charts, uv_coverage
    from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
    from reference import (
        align,
        appearance,
        debug_overlay,
        feather_mask,
        fidelity,
        fill_gaps,
        find_camera,
        front_mask,
        gather,
        hires_reference,
        match_oklab,
        mirror_of,
        project,
        warp_affine,
    )
    from uv import recenter_with_transform

    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    uvs = np.asarray(mesh.visual.uv, np.float32)
    smooth_n = np.asarray(mesh.vertex_normals, np.float32)
    covered = uv_coverage(raster, uvs, np.asarray(mesh.faces), tex_size)

    pbr_alb = base_u8.astype(np.float32) / 255.0
    if pbr_alb.shape[:2] != (tex_size, tex_size):
        pbr_alb = np.asarray(Image.fromarray(base_u8, "RGB").resize((tex_size, tex_size), Image.BICUBIC), np.float32) / 255.0
    tex_t = torch.from_numpy(pbr_alb).cuda()

    mr_img = Image.fromarray(mr_u8, "RGB") if mr_u8 is not None else None
    if mr_img is not None and mr_img.size != (tex_size, tex_size):
        mr_img = mr_img.resize((tex_size, tex_size), Image.BILINEAR)

    has_moge_n = moge_normal_path is not None and moge_normal_path.is_file() and bool(p.get("moge_normal_detail", True))
    moge_n_proj = None
    ref_stats: dict = {"applied": False}
    extra_imgs = _load_extra_views(ctx, p)

    if bool(p.get("reference_projection", True)) or extra_imgs:
        t = time.perf_counter()
        raw_img = Image.open(p["image"])
        raw_img = raw_img.convert("RGBA") if raw_img.mode != "RGB" else raw_img
        ref_src, _ = recenter_with_transform(raw_img)
        if ref_src.mode == "RGBA":
            ref = hires_reference(ref_src, None)
            render = MeshRender(default_resolution=render_size, texture_size=tex_size)
            render.set_mesh(
                np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64),
                uvs, np.asarray(mesh.faces, np.int64),
            )
            cam, cams = find_camera(render, ref)
            alt = mirror_of(cam, cams, render, ref)
            if alt is not None:
                scores = {
                    (c["elev"], c["azim"]): appearance(render, tex_t, warp_affine(ref, c["theta"], 512, tex_t.device), c["azim"], c["elev"])
                    for c in (cam, alt)
                }
                if scores[(alt["elev"], alt["azim"])] > scores[(cam["elev"], cam["azim"])] + 0.05:
                    cam = alt
            elev, azim = cam["elev"], cam["azim"]
            R = render_size * 2
            fmask = front_mask(render, R, azim, elev)
            view = warp_affine(ref, cam["theta"], R, tex_t.device)
            debug_overlay(view, fmask, ctx.out("reference_align.png"))
            del fmask
            ref_stats = {**cam["stats"], "camera": {"elev": elev, "azim": azim}, "applied": False}
            if cam["stats"]["iou"] >= 0.6:
                strength = float(p.get("reference_strength", 1.0))
                rgb, w = project(render, view, strength, azim=azim, elev=elev)
                rgb, w, gap_n = fill_gaps(rgb, w, *gather(render, view, strength, azim=azim, elev=elev))
                use_feather = bool(p.get("feather", True))
                w_blend = feather_mask(w) if use_feather else w
                both = w[..., 0] > 0.5
                color_mode = str(p.get("color_match") or "oklab").lower()
                out = tex_t
                if color_mode == "rgb":
                    if int(both.sum()) > 500:
                        ref_px, pbr_px = rgb[both], tex_t[both]
                        mu_r, mu_p = ref_px.mean(0), pbr_px.mean(0)
                        sd_r, sd_p = ref_px.std(0).clamp(min=1e-3), pbr_px.std(0).clamp(min=1e-3)
                        gain = (sd_r / sd_p).clamp(0.55, 1.65)
                        out = ((tex_t - mu_p) * gain + mu_r).clamp(0.0, 1.0)
                        ref_stats["color_match"] = {
                            "space": "rgb",
                            "mean_shift": [round(float(x), 3) for x in (mu_r - mu_p)],
                            "std_gain": [round(float(x), 3) for x in gain],
                        }
                else:
                    out, cm_stats = match_oklab(tex_t, rgb, both, bands=int(p.get("color_bands", 3)))
                    ref_stats["color_match"] = cm_stats

                if extra_imgs:
                    refs_np = {k: hires_reference(im, None) for k, im in extra_imgs.items() if k in ("right", "back", "left")}
                    aligned_sides, side_base_az = _align_turnaround(align, front_mask, render, refs_np, azim)
                    side_offsets = {"right": 90, "back": 180, "left": 270}
                    side_layers = []
                    side_stats = {}
                    for name in ("right", "back", "left"):
                        if name not in aligned_sides:
                            continue
                        ref_s, th_s, st_s = aligned_sides[name]
                        cam_az = side_base_az + side_offsets[name]
                        view_s = warp_affine(ref_s, th_s, R, tex_t.device)
                        if st_s["iou"] >= 0.55:
                            rgb_s, w_s = project(render, view_s, strength, azim=cam_az, elev=0)
                            rgb_s, w_s, st_s["gap_texels"] = fill_gaps(rgb_s, w_s, *gather(render, view_s, strength, azim=cam_az, elev=0))
                            if use_feather:
                                w_s = feather_mask(w_s)
                            side_layers.append((rgb_s, w_s))
                            st_s.update(applied=True, coverage=round(float((w_s > 0.05).float().mean()), 4), base_azim=side_base_az)
                        else:
                            st_s["applied"] = False
                        side_stats[name] = st_s
                    blended_sides = blend_projected_views(side_layers)
                    if blended_sides is not None:
                        rgb_ai, w_ai = blended_sides
                        out = (out * (1.0 - w_ai) + rgb_ai * w_ai).clamp(0.0, 1.0)
                    ref_stats["turnaround"] = side_stats

                if bool(p.get("reference_projection", True)):
                    w_apply = w_blend
                    patch_box = p.get("patch_box")
                    if isinstance(patch_box, (list, tuple)) and len(patch_box) == 4:
                        # Optional localized projection mask inside normalized [x0, y0, x1, y1] on the reference photo
                        bx0, by0, bx1, by1 = (max(0.0, min(1.0, float(v))) for v in patch_box)
                        ys = torch.linspace(0.0, 1.0, view.shape[0], device=view.device)[:, None]
                        xs = torch.linspace(0.0, 1.0, view.shape[1], device=view.device)[None, :]
                        pm = ((xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)).float()[..., None]
                        p_view = view * pm
                        p_rgb, p_w = project(render, p_view, strength, azim=azim, elev=elev)
                        w_apply = feather_mask(p_w) if use_feather else p_w
                        rgb = p_rgb
                        ref_stats["patch_box"] = [bx0, by0, bx1, by1]
                    tex_t = (out * (1.0 - w_apply) + rgb * w_apply).clamp(0.0, 1.0)
                    # Optional high-resolution head/face reinforcement for characters and creatures
                    if bool(p.get("face_closeup", False)) and not patch_box:
                        try:
                            h_cut = int(view.shape[0] * 0.42)
                            face_view = torch.zeros_like(view)
                            face_view[:h_cut] = view[:h_cut]
                            f_rgb, f_w = project(render, face_view, min(1.0, strength * 1.1), azim=azim, elev=elev)
                            f_w = (feather_mask(f_w) if use_feather else f_w) * 0.45
                            tex_t = (tex_t * (1.0 - f_w) + f_rgb * f_w).clamp(0.0, 1.0)
                            ref_stats["face_closeup"] = True
                        except Exception as e:  # noqa: BLE001 — optional boost
                            ctx.log(f"face_closeup failed: {e}", "warning")
                else:
                    tex_t = out
                if bool(p.get("symmetry_x", False)):
                    # Optional soft X-axis symmetry blend between left/right mirrored texels
                    try:
                        mir_view = torch.flip(view, dims=[1])
                        m_rgb, m_w = project(render, mir_view, strength * 0.85, azim=-azim, elev=elev)
                        m_w = feather_mask(m_w) if use_feather else m_w
                        tex_t = (tex_t * (1.0 - m_w * 0.5) + m_rgb * (m_w * 0.5)).clamp(0.0, 1.0)
                        ref_stats["symmetry_x"] = True
                    except Exception as e:  # noqa: BLE001 — optional symmetry
                        ctx.log(f"symmetry_x failed: {e}", "warning")
                ref_stats["gap_texels"] = gap_n
                ref_stats["feather"] = use_feather
                ref_stats["coverage"] = round(float((w_blend > 0.05).float().mean()), 4)
                ref_stats["applied"] = True
                try:
                    ref_stats["fidelity"] = fidelity(render, tex_t, view, None, azim=azim, elev=elev)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"fidelity score failed: {e}", "warning")

                if has_moge_n and moge_normal_path is not None:
                    try:
                        mn_img = Image.open(moge_normal_path).convert("RGB").resize((ref_src.size[0], ref_src.size[1]), Image.BILINEAR)
                        mn_rgba = np.concatenate(
                            [np.asarray(mn_img, np.float32) / 255.0, np.asarray(ref_src.getchannel("A"), np.float32)[..., None] / 255.0],
                            axis=-1,
                        )
                        mn_view = warp_affine(mn_rgba, cam["theta"], render_size, tex_t.device)
                        mn_rgb, mn_w = project(render, mn_view, 1.0, azim=azim, elev=elev)
                        moge_n_proj = (mn_rgb, mn_w)
                    except Exception as e:  # noqa: BLE001
                        ctx.log(f"moge normal projection failed: {e}", "warning")
            del render
        timings["front_s"] = round(time.perf_counter() - t, 2)

    # Optional Style DNA transfer (OKLab 3-band palette + contrast match from an approved anchor asset).
    style_ref_albedo = p.get("style_ref_albedo")
    if style_ref_albedo and Path(style_ref_albedo).is_file():
        try:
            with Image.open(style_ref_albedo) as sim:
                s_np = np.asarray(sim.convert("RGB").resize((tex_size, tex_size), Image.BILINEAR), np.float32) / 255.0
            s_t = torch.from_numpy(s_np).to(tex_t.device)
            cov_mask = torch.from_numpy(covered).to(tex_t.device)
            ref_valid = (s_t.max(dim=-1).values > 0.02)
            if not ref_valid.any():
                ref_valid = torch.ones_like(cov_mask)
            if cov_mask.any():
                matched, dna_stats = match_oklab(
                    tex_t, s_t, cov_mask, bands=int(p.get("color_bands", 3)), ref_mask=ref_valid
                )
                strength_dna = max(0.0, min(1.0, float(p.get("style_strength", 0.75))))
                tex_t = (tex_t * (1.0 - strength_dna) + matched * strength_dna).clamp(0.0, 1.0)
                ref_stats["style_dna"] = {**dna_stats, "strength": strength_dna, "anchor": str(Path(style_ref_albedo).name)}
        except Exception as e:  # noqa: BLE001 — optional style DNA
            ctx.log(f"style_dna failed: {e}", "warning")

    albedo = (tex_t.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    albedo = extend_charts(albedo, covered)
    albedo_img = Image.fromarray(albedo)
    albedo_png = ctx.out("albedo.png")
    albedo_img.save(albedo_png)

    normal_img, normal_stats = None, None
    highpoly = p.get("highpoly")
    if highpoly and Path(highpoly).is_file():
        t = time.perf_counter()
        high = trimesh.load(str(highpoly), force="mesh")
        high.merge_vertices()
        tf = p.get("transform") or _infer_transform(high.bounds, mesh.bounds)
        high_v = (np.asarray(high.vertices) + np.asarray(tf["translate"])) * float(tf["scale"])
        normal_np, normal_stats = bake_normal_map(
            raster, np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces), uvs, smooth_n,
            high_v, np.asarray(high.vertex_normals), tex_size,
        )
        if moge_n_proj is not None:
            normal_np, moge_n_stats = blend_highfreq_normal(
                normal_np, moge_n_proj[0], moge_n_proj[1],
                strength=float(p.get("moge_normal_strength", 0.35)),
            )
            normal_stats["moge_detail"] = moge_n_stats
        normal_img = Image.fromarray(extend_charts(normal_np, covered) if covered.shape == normal_np.shape[:2] else normal_np)
        timings["normal_s"] = round(time.perf_counter() - t, 2)

    buf = io.BytesIO()
    albedo_img.save(buf, format="JPEG", quality=92)
    mr_out_img = None
    ao_stats = None
    metallic_max_raw = p.get("metallic_max")
    metallic_cap = None
    if metallic_max_raw is not None:
        metallic_cap = max(0.0, min(1.0, float(metallic_max_raw)))
    if mr_img is not None:
        mr_arr = np.asarray(mr_img, np.uint8).copy()
        if metallic_cap is not None and metallic_cap < 0.999:
            mr_arr[..., 2] = np.minimum(mr_arr[..., 2], int(round(metallic_cap * 255.0)))
        try:
            t_ao = time.perf_counter()
            ao_u8, ao_stats = bake_ambient_occlusion(
                raster, np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64),
                uvs, smooth_n, tex_size,
            )
            ao_u8 = extend_charts(ao_u8, covered)
            mr_arr[..., 0] = ao_u8
            timings["ao_s"] = round(time.perf_counter() - t_ao, 2)
        except Exception as e:  # noqa: BLE001 — keep ORM export alive if AO fails
            ctx.log(f"AO bake failed, keeping R=255: {e}", "warning")
        mr_out_img = Image.fromarray(mr_arr, "RGB")
        mr_out_img.save(ctx.out("metallic_roughness.png"))
    material = trimesh.visual.material.PBRMaterial(
        name="trellis2_pbr",
        baseColorTexture=Image.open(io.BytesIO(buf.getvalue())),
        metallicRoughnessTexture=mr_out_img,
        occlusionTexture=mr_out_img,
        normalTexture=normal_img,
        metallicFactor=1.0 if mr_out_img is not None else 0.0,
        roughnessFactor=1.0 if mr_out_img is not None else float(p.get("roughness", 0.8)),
    )
    out_mesh = mesh.copy()
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    if p.get("flat"):
        out_mesh.unmerge_vertices()
    else:
        out_mesh.vertex_normals = smooth_n
    out_glb = ctx.out("model.glb")
    out_mesh.export(str(out_glb), include_normals=True)

    maps = ["baseColor"] + (["metallicRoughness"] if mr_out_img is not None else []) + (["normal"] if normal_img is not None else [])
    ctx.artifact(out_glb, "mesh/glb", tris=int(len(out_mesh.faces)), verts=int(len(out_mesh.vertices)),
                 texture_size=tex_size, maps=maps)
    ctx.artifact(albedo_png, "image/png", map="baseColor")
    if mr_out_img is not None:
        ctx.artifact(ctx.out("metallic_roughness.png"), "image/png", map="metallicRoughness")
    if normal_img is not None:
        normal_png = ctx.out("normal.png")
        normal_img.save(normal_png)
        ctx.artifact(normal_png, "image/png", map="normal")

    uv_cov = round(float(covered.mean()), 3)
    res = {
        "tris": int(len(out_mesh.faces)),
        "verts": int(len(out_mesh.vertices)),
        "size_bytes": os.path.getsize(out_glb),
        "maps": maps,
        "pbr": True,
        "texture_seen": uv_cov,
        "uv_seen": 1.0,
        "reference": ref_stats,
        "finish_s": round(time.perf_counter() - t0, 2),
        **timings,
    }
    if normal_stats:
        res["normal_bake"] = normal_stats
    if mr_img is not None:
        mr_np = np.asarray(mr_out_img, np.float32) / 255.0
        cov_px = mr_np[covered] if covered.any() else mr_np.reshape(-1, 3)
        res["ao_mean"] = round(float(cov_px[:, 0].mean()), 4)
        res["roughness_mean"] = round(float(cov_px[:, 1].mean()), 4)
        res["metallic_mean"] = round(float(cov_px[:, 2].mean()), 4)
        if metallic_cap is not None and metallic_cap < 0.999:
            res["metallic_max"] = round(metallic_cap, 3)
            res["metallic_clamped"] = True
    if ao_stats:
        res["ao_bake"] = ao_stats
    return res
