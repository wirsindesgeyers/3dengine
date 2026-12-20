"""PBR texturing: albedo from Hunyuan3D-Paint v2.0 turbo + normal map baked from the dense mesh.

params:
  mesh          mesh to texture (postprocess output; any position/scale)
  image         reference image, RGBA preferred (the one the shape stage saw)
  highpoly      dense mesh to bake a tangent-space normal map from (shape output)  [none]
  transform     {"translate": [x,y,z], "scale": s}: highpoly -> mesh space          [identity]
  texture_size  atlas resolution, 1024 | 2048                                       [2048]
  render_size   multiview back-projection resolution                               [2048]
  delight       strip baked light/shadows from the photo first (+~10 s)             [true]
  roughness     constant roughness factor (no roughness map yet)                   [0.8]
  flat          faceted shading in the export                                      [false]
  reference_projection  paint the full-res reference over the front (sharp faces)  [true]
  reference_strength    0..1, how much the projection wins over the multiview      [1.0]
  reference_colors  "original" | "delit" (delight + original detail)              [original]
  highlights    "auto": glints/reflections in the picture are left to the multiview
                (needs delight); "keep": project them like any other color        [auto]
                The picture's camera (front, 3/4, from above) is found automatically.
  focus_box     [x0,y0,x1,y1] in the input image (0..1): region that gets ~3x more
                texture resolution (a face, a logo)                                 [none]
  front_boost   extra UV area for what the front camera sees                        [1.5]
  seed                                                                             [0]
  model         folder under storage/models                                        [hy3d2_paint]

Memory plan (8 GB card, 16 GB host): models run one after another and are freed in
between: delight (SD-1.5 pix2pix, ~1.7 GB fp16) -> multiview UNet (dual stream,
~3.5 GB fp16) -> bake (rasterizer + KD-tree, < 1 GB). Each is built directly on the
GPU and weights stream in tensor by tensor (see _sdk/gpu_load.py). The paint text
encoder is never loaded: the turbo pipeline only uses learned prompt embeddings.

Outputs: model.glb (PBR material: baseColor + normal, metallic 0), albedo.png, normal.png.
"""

from __future__ import annotations

import gc
import io
import json
import os
import sys
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024
TOTAL = 6


def main(ctx: StageContext) -> dict:
    p = ctx.params
    tex_size = int(p.get("texture_size", 2048))
    render_size = int(p.get("render_size", 2048))
    if p.get("pbr_dir"):
        return finish_pbr(ctx, p, tex_size, render_size)
    root = Path(os.environ["HARNESS_STORAGE"]) / "models" / p.get("model", "hy3d2_paint")
    timings: dict[str, float] = {}

    ctx.progress(1, label="Preparando malha", step=1, total=TOTAL)
    import numpy as np
    import torch
    import trimesh
    import xatlas
    from PIL import Image

    import custom_rasterizer as raster
    from hy3dgen.texgen.differentiable_renderer.mesh_processor import meshVerticeInpaint
    from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
    from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig

    from diffusers.utils import logging as diffusers_logging

    from bake import bake_multiview, bake_normal_map, extend_charts, pull_push, uv_coverage
    from plan import plan_texture
    from reference import find_camera, hires_reference
    from uv import face_weights, front_faces, recenter_with_transform, unwrap

    from _sdk.gpu_load import cap_vram_to_free

    diffusers_logging.set_verbosity_error()  # silences the per-module fp16 cast notice

    # --- 1. mesh, reference alignment, importance-weighted UV atlas ------------------------
    t = time.perf_counter()
    mesh = trimesh.load(p["mesh"], force="mesh")
    mesh.merge_vertices()
    smooth_n = np.asarray(mesh.vertex_normals, np.float32)  # before UV seams split vertices
    V, F = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64)

    image = Image.open(p["image"])
    image = image.convert("RGBA") if image.mode != "RGB" else image
    plan = plan_texture(ctx, p, image)  # runs LLM/vision planning before CUDA cap & allocations
    try:
        from _sdk import ai

        freed = ai.unload_local_models()
        if freed:
            ctx.log(f"VRAM local liberada antes da GPU 3D: {', '.join(freed)}")
    except Exception:  # noqa: BLE001 — fail-open
        pass
    vram_cap_mb = cap_vram_to_free()
    image, to_square = recenter_with_transform(image)
    ref_src = image  # full-resolution reference, projected onto the front after the multiview bake
    use_ref = bool(p.get("reference_projection", True)) and ref_src.mode == "RGBA"

    # where the front camera looks (and the optional focus box) gets more texels
    probe = MeshRender(default_resolution=1024, texture_size=tex_size)
    probe.set_mesh(V.copy(), F.copy())
    theta, weights, w_stats, cam, cams = None, None, {}, None, []
    if use_ref:
        # the picture is often a 3/4 view: find the camera it was taken from instead of
        # squeezing it onto the front
        cam, cams = find_camera(probe, hires_reference(ref_src, None))
        theta = cam["theta"]
        tried = ", ".join("{}/{}: {}".format(c["elev"], c["azim"], c["stats"]["iou"]) for c in cams)
        ctx.log(f"câmera da referência: elev {cam['elev']}°, azim {cam['azim']}° (candidatas {tried})")
        visible, centroids = front_faces(probe, elev=cam["elev"], azim=cam["azim"])
        weights, w_stats = face_weights(visible, centroids, theta, p.get("focus_box"), to_square,
                                        front_boost=float(p.get("front_boost", 1.5)))
    del probe
    ctx.progress(3, label="UV unwrap (xatlas)", step=1, total=TOTAL, msg=f"{len(mesh.faces):,} tris")
    vmap, faces, uvs, uv_stats = unwrap(xatlas, V, F, tex_size, weights)
    low = trimesh.Trimesh(np.asarray(mesh.vertices)[vmap], faces, process=False)
    low.visual = trimesh.visual.TextureVisuals(uv=uvs)
    low_n = smooth_n[vmap]
    uv_stats.update(w_stats)
    timings["uv_s"] = time.perf_counter() - t
    ctx.log(f"uv: {uv_stats}")
    _mem(ctx, "uv")
    ctx.check_cancel()

    # --- 2. reference image (+ delight) ---------------------------------------------------
    if p.get("delight", True):
        t = time.perf_counter()
        ctx.progress(6, label="Carregando delight", step=2, total=TOTAL)
        image = run_delight(ctx, root / "hunyuan3d-delight-v2-0", image)
        image.save(ctx.out("delit.png"))  # debug aid
        timings["delight_s"] = time.perf_counter() - t
        _free()
        _mem(ctx, "delight")
    ctx.check_cancel()

    # --- 3. geometry conditioning: normal + position maps from 6 cameras ---------------------
    cfg = Hunyuan3DTexGenConfig(str(root / "hunyuan3d-delight-v2-0"), str(root / "hunyuan3d-paint-v2-0-turbo"), "hunyuan3d-paint-v2-0-turbo")
    cfg.render_size, cfg.texture_size = render_size, tex_size
    paint = Hunyuan3DPaintPipeline.__new__(Hunyuan3DPaintPipeline)
    paint.config, paint.models = cfg, {}
    paint.render = MeshRender(default_resolution=render_size, texture_size=tex_size)
    paint.render.load_mesh(low)
    elevs, azims = cfg.candidate_camera_elevs, cfg.candidate_camera_azims
    normal_maps = paint.render_normal_multiview(elevs, azims, use_abs_coor=True)
    position_maps = paint.render_position_multiview(elevs, azims)
    camera_info = [
        (((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[elev] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev]
        for azim, elev in zip(azims, elevs)
    ]

    # --- 4. multiview diffusion --------------------------------------------------------
    t = time.perf_counter()
    ctx.progress(30, label="Carregando Hunyuan3D-Paint", step=3, total=TOTAL)
    views = run_multiview(ctx, root / "hunyuan3d-paint-v2-0-turbo", image, normal_maps, position_maps, camera_info, int(p.get("seed", 0)))
    timings["paint_s"] = time.perf_counter() - t
    vram_peak_mb = round(torch.cuda.max_memory_allocated() / MB)
    _free()
    _mem(ctx, "multiview")
    ctx.check_cancel()

    # --- 5. back-project to the UV atlas + fill unseen texels ------------------------------
    t = time.perf_counter()
    ctx.progress(75, label="Projetando na textura", step=4, total=TOTAL)
    _save_strip(views, ctx.out("multiview.png"))
    views = [v.resize((render_size, render_size)) for v in views]
    texture, mask = bake_multiview(paint.render, views, elevs, azims)
    ref_stats = None
    ai_views, back_error = {}, None
    if use_ref and p.get("ai_back"):
        ctx.progress(77, label="Pedindo lados e costas para a IA", step=4, total=TOTAL)
        try:
            from backview import generate_turnaround

            ai_views = generate_turnaround(ctx, ref_src, str(p.get("description") or ""))
        except Exception as e:  # noqa: BLE001 — the extra views are a bonus; the texture still finishes
            back_error = str(e)[:200]
            ctx.log(f"vistas por IA falharam: {back_error}", "warning")
    if use_ref:
        # original colors by default: in drawings the shading IS the design (eye sockets, a
        # mouth), and delight washes it out; "delit" suits photos with harsh lighting
        colors = p.get("reference_colors", "original")
        delit_img = image if p.get("delight", True) else None
        highlights = None
        if delit_img is not None and p.get("highlights", "auto") != "keep":  # glints and reflections are light, not paint
            from reference import highlight_mask

            highlights = highlight_mask(ref_src, delit_img)
        side_guides = {
            name: _view_at(views, elevs, azims, 0, az)
            for name, az in (("right", 90), ("back", 180), ("left", 270))
        }
        texture, mask, ref_stats = apply_reference(
            ctx, paint.render, ref_src, delit_img if colors == "delit" else None,
            views[0], cam, cams, texture, mask, render_size,
            float(p.get("reference_strength", 1.0)), uv_stats.get("focus_box_view"),
            None, side_guides.get("back"), highlights,
            ai_views=ai_views or None, side_guides=side_guides,
        )
        if back_error:
            ref_stats["back"] = {"applied": False, "error": back_error}
    mask_np = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    vtx_pos, pos_idx, vtx_uv, uv_idx = paint.render.get_mesh()
    tex_np, mask_np = meshVerticeInpaint(texture.cpu().numpy(), mask_np, vtx_pos, vtx_uv, pos_idx, uv_idx)
    albedo = pull_push(torch.from_numpy(tex_np).cuda().float(), torch.from_numpy(mask_np > 0).cuda())
    albedo = (albedo.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    covered = uv_coverage(raster, np.asarray(uvs), np.asarray(low.faces), albedo.shape[0])
    albedo = extend_charts(albedo, covered)  # no thin lines along the UV seams
    seen = round(float((mask.float().mean()).item()), 3)
    uv_seen = round(float((mask.squeeze(-1).cpu().numpy() & covered).sum()) / max(1, int(covered.sum())), 3)
    timings["bake_s"] = time.perf_counter() - t
    del paint, texture, mask
    _free()
    _mem(ctx, "bake")

    # --- 6. normal map from the dense mesh ------------------------------------------------
    normal_img, normal_stats = None, None
    if p.get("highpoly"):
        t = time.perf_counter()
        ctx.progress(85, label="Bake de normal map", step=5, total=TOTAL)
        high = trimesh.load(p["highpoly"], force="mesh")
        high.merge_vertices()
        tf = p.get("transform") or _infer_transform(high.bounds, low.bounds)
        high_v = (np.asarray(high.vertices) + np.asarray(tf["translate"])) * float(tf["scale"])
        normal_np, normal_stats = bake_normal_map(
            raster, np.asarray(low.vertices, np.float32), np.asarray(low.faces), np.asarray(uvs), low_n,
            high_v, np.asarray(high.vertex_normals), tex_size,
        )
        normal_img = Image.fromarray(extend_charts(normal_np, covered) if covered.shape == normal_np.shape[:2] else normal_np)
        timings["normal_s"] = time.perf_counter() - t
        _mem(ctx, "normal")

    # --- export --------------------------------------------------------------------------
    ctx.progress(94, label="Exportando .glb", step=6, total=TOTAL)
    albedo_img = Image.fromarray(albedo)
    albedo_png = ctx.out("albedo.png")
    albedo_img.save(albedo_png)
    buf = io.BytesIO()
    albedo_img.save(buf, format="JPEG", quality=92)  # trimesh embeds images in their own format
    material = trimesh.visual.material.PBRMaterial(
        name="harness_pbr",
        baseColorTexture=Image.open(io.BytesIO(buf.getvalue())),
        normalTexture=normal_img,
        metallicFactor=0.0,
        roughnessFactor=float(p.get("roughness", 0.8)),
    )
    low.visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    if p.get("flat"):
        low.unmerge_vertices()
    else:
        low.vertex_normals = low_n  # shared normals across UV seams: no shading cracks
    out = ctx.out("model.glb")
    low.export(out, include_normals=True)

    lo, hi = low.bounds
    metrics = {
        "tris": int(len(mesh.faces)),
        "verts": int(len(low.vertices)),
        "watertight": bool(mesh.is_watertight),
        "size_bytes": os.path.getsize(out),
        "dimensions_m": [round(float(v), 4) for v in (hi - lo)],
        "texture_size": tex_size,
        "maps": ["baseColor"] + (["normal"] if normal_img is not None else []),
        "texture_seen": seen,
        "uv_seen": uv_seen,
        "uv": uv_stats,
        "plan": plan,
        "vram_peak_mb": vram_peak_mb,
        "vram_cap_mb": vram_cap_mb,
        **{k: round(v, 2) for k, v in timings.items()},
    }
    if normal_stats:
        metrics["normal_bake"] = normal_stats
    if ref_stats:
        metrics["reference"] = ref_stats
    ctx.artifact(out, "mesh/glb", **{k: metrics[k] for k in ("tris", "verts", "texture_size", "maps")})
    ctx.artifact(albedo_png, "image/png", map="baseColor")
    if normal_img is not None:
        normal_png = ctx.out("normal.png")
        normal_img.save(normal_png)
        ctx.artifact(normal_png, "image/png", map="normal")
    return metrics


def finish_pbr(ctx: StageContext, p: dict, tex_size: int, render_size: int) -> dict:
    """Finish a `texture_pbr` stage: project the full-res front photo (and optional free
    turnaround views), perceptually OKLab color-match the 3D PBR albedo over the overlap,
    feather the seam, bake the dense normal map (+ optional MoGe-2 micro-relief), and export."""
    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    import custom_rasterizer as raster
    from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender

    from bake import bake_normal_map, blend_highfreq_normal, blend_projected_views, extend_charts, uv_coverage
    from reference import (align, appearance, debug_overlay, feather_mask, fidelity, fill_gaps, find_camera, front_mask,
                           gather, hires_reference, match_oklab, mirror_of, project, warp_affine)
    from uv import recenter_with_transform

    t0 = time.perf_counter()
    pbr_dir = Path(p["pbr_dir"])
    timings: dict[str, float] = {}

    ctx.progress(10, label="Carregando textura PBR", step=1, total=3)
    mesh = trimesh.load(str(pbr_dir / "model.glb"), force="mesh", process=False)
    uvs = np.asarray(mesh.visual.uv, np.float32)
    smooth_n = np.asarray(mesh.vertex_normals, np.float32)
    covered = uv_coverage(raster, uvs, np.asarray(mesh.faces), tex_size)

    alb_img = Image.open(pbr_dir / "albedo.png").convert("RGB")
    if alb_img.size != (tex_size, tex_size):
        alb_img = alb_img.resize((tex_size, tex_size), Image.BICUBIC)
    pbr_alb = np.asarray(alb_img, np.float32) / 255.0
    tex_t = torch.from_numpy(pbr_alb).cuda()

    mr_path = pbr_dir / "metallic_roughness.png"
    mr_img = Image.open(mr_path).convert("RGB") if mr_path.is_file() else None
    if mr_img is not None and mr_img.size != (tex_size, tex_size):
        mr_img = mr_img.resize((tex_size, tex_size), Image.BILINEAR)

    moge_n_proj = None
    moge_n_stats = None
    moge_n_path = Path(p["moge_normal"]) if p.get("moge_normal") else (pbr_dir / "moge_normal.png")
    has_moge_n = moge_n_path.is_file() and bool(p.get("moge_normal_detail", True))

    ref_stats: dict = {"applied": False}
    extra_imgs = _load_extra_pbr_views(ctx, p)
    if bool(p.get("reference_projection", True)) or extra_imgs:
        ctx.progress(30, label="Projetando a imagem original", step=2, total=3)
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
                        ref_px = rgb[both]
                        pbr_px = tex_t[both]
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

                # Project optional free turnaround views (right/back/left) over the PBR base
                if extra_imgs:
                    from backview import pick_side_order

                    refs_np = {k: hires_reference(im, None) for k, im in extra_imgs.items() if k in ("right", "back", "left")}
                    aligned_sides, side_notes = pick_side_order(align, front_mask, render, refs_np, azim)
                    for msg in side_notes:
                        ctx.log(msg, "warning")
                    if "back" in refs_np:
                        th_b, st_b = align(refs_np["back"], front_mask(render, 1024, azim + 180, 0))
                        aligned_sides["back"] = (refs_np["back"], th_b, st_b)
                    side_offsets = {"right": 90, "back": 180, "left": 270}
                    side_layers = []
                    side_stats = {}
                    for name in ("right", "back", "left"):
                        if name not in aligned_sides:
                            continue
                        ref_s, th_s, st_s = aligned_sides[name]
                        cam_az = azim + side_offsets[name]
                        view_s = warp_affine(ref_s, th_s, R, tex_t.device)
                        if st_s["iou"] >= 0.55:
                            rgb_s, w_s = project(render, view_s, strength, azim=cam_az, elev=0)
                            rgb_s, w_s, st_s["gap_texels"] = fill_gaps(rgb_s, w_s, *gather(render, view_s, strength, azim=cam_az, elev=0))
                            if use_feather:
                                w_s = feather_mask(w_s)
                            side_layers.append((rgb_s, w_s))
                            st_s.update(applied=True, coverage=round(float((w_s > 0.05).float().mean()), 4))
                        else:
                            st_s["applied"] = False
                        side_stats[name] = st_s
                    blended_sides = blend_projected_views(side_layers)
                    if blended_sides is not None:
                        rgb_ai, w_ai = blended_sides
                        out = (out * (1.0 - w_ai) + rgb_ai * w_ai).clamp(0.0, 1.0)
                    ref_stats["turnaround"] = side_stats

                if bool(p.get("reference_projection", True)):
                    tex_t = (out * (1.0 - w_blend) + rgb * w_blend).clamp(0.0, 1.0)
                else:
                    tex_t = out
                ref_stats["gap_texels"] = gap_n
                ref_stats["feather"] = use_feather
                ref_stats["coverage"] = round(float((w_blend > 0.05).float().mean()), 4)
                ref_stats["applied"] = True
                try:
                    ref_stats["fidelity"] = fidelity(render, tex_t, view, None, azim=azim, elev=elev)
                except Exception as e:  # noqa: BLE001 — never fail texture for a metric
                    ctx.log(f"fidelity score failed: {e}", "warning")

                if has_moge_n:
                    try:
                        mn_img = Image.open(moge_n_path).convert("RGB").resize((ref_src.size[0], ref_src.size[1]), Image.BILINEAR)
                        mn_rgba = np.concatenate(
                            [np.asarray(mn_img, np.float32) / 255.0, np.asarray(ref_src.getchannel("A"), np.float32)[..., None] / 255.0],
                            axis=-1,
                        )
                        mn_view = warp_affine(mn_rgba, cam["theta"], render_size, tex_t.device)
                        mn_rgb, mn_w = project(render, mn_view, 1.0, azim=azim, elev=elev)
                        moge_n_proj = (mn_rgb, mn_w)
                    except Exception as e:  # noqa: BLE001 — optional detail enhancement
                        ctx.log(f"moge normal projection failed: {e}", "warning")
            del render
        timings["front_s"] = time.perf_counter() - t

    albedo = (tex_t.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    albedo = extend_charts(albedo, covered)
    albedo_img = Image.fromarray(albedo)
    albedo_png = ctx.out("albedo.png")
    albedo_img.save(albedo_png)

    normal_img, normal_stats = None, None
    if p.get("highpoly"):
        t = time.perf_counter()
        ctx.progress(70, label="Bake de normal map", step=3, total=3)
        high = trimesh.load(p["highpoly"], force="mesh")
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
        timings["normal_s"] = time.perf_counter() - t

    ctx.progress(92, label="Exportando .glb", step=3, total=3)
    buf = io.BytesIO()
    albedo_img.save(buf, format="JPEG", quality=92)
    mr_out_img = None
    if mr_img is not None:
        mr_out_png = ctx.out("metallic_roughness.png")
        mr_img.save(mr_out_png)
        mr_out_img = mr_img
    material = trimesh.visual.material.PBRMaterial(
        name="trellis2_pbr",
        baseColorTexture=Image.open(io.BytesIO(buf.getvalue())),
        metallicRoughnessTexture=mr_out_img,
        normalTexture=normal_img,
        metallicFactor=1.0 if mr_out_img is not None else 0.0,
        roughnessFactor=1.0 if mr_out_img is not None else float(p.get("roughness", 0.8)),
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    if p.get("flat"):
        mesh.unmerge_vertices()
    else:
        mesh.vertex_normals = smooth_n
    out = ctx.out("model.glb")
    mesh.export(out, include_normals=True)

    maps = ["baseColor"] + (["metallicRoughness"] if mr_out_img is not None else []) + (["normal"] if normal_img is not None else [])
    lo, hi = mesh.bounds
    uv_cov = round(float(covered.mean()), 3)
    metrics = {
        "tris": int(len(mesh.faces)),
        "verts": int(len(mesh.vertices)),
        "size_bytes": os.path.getsize(out),
        "dimensions_m": [round(float(v), 4) for v in (hi - lo)],
        "texture_size": tex_size,
        "maps": maps,
        "pbr": True,
        "texture_seen": uv_cov,  # full 360-degree 3D PBR volume covers the entire UV surface
        "uv_seen": 1.0,
        "reference": ref_stats,
        "finish_s": round(time.perf_counter() - t0, 2),
        **{k: round(v, 2) for k, v in timings.items()},
    }
    if normal_stats:
        metrics["normal_bake"] = normal_stats
    if mr_img is not None:
        mr_np = np.asarray(mr_img, np.float32) / 255.0
        cov_px = mr_np[covered] if covered.any() else mr_np.reshape(-1, 3)
        metrics["roughness_mean"] = round(float(cov_px[:, 1].mean()), 4)
        metrics["metallic_mean"] = round(float(cov_px[:, 2].mean()), 4)

    ctx.artifact(out, "mesh/glb", **{k: metrics[k] for k in ("tris", "verts", "texture_size", "maps")})
    ctx.artifact(albedo_png, "image/png", map="baseColor")
    if mr_out_img is not None:
        ctx.artifact(ctx.out("metallic_roughness.png"), "image/png", map="metallicRoughness")
    if normal_img is not None:
        normal_png = ctx.out("normal.png")
        normal_img.save(normal_png)
        ctx.artifact(normal_png, "image/png", map="normal")
    return metrics


# --------------------------------------------------------------------------------------------


def run_delight(ctx: StageContext, d: Path, image):
    import torch
    from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    from _sdk.gpu_load import build_on_gpu, stream_weights
    from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover

    fp16 = torch.float16
    unet = build_on_gpu(lambda: UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(d / "unet")), fp16)
    stream_weights(d / "unet" / "diffusion_pytorch_model.safetensors", {"": unet}, strict_groups=("",))
    ctx.progress(10, label="Carregando delight", step=2, total=TOTAL)
    vae = build_on_gpu(lambda: AutoencoderKL.from_config(AutoencoderKL.load_config(d / "vae")), fp16)
    stream_weights(d / "vae" / "diffusion_pytorch_model.safetensors", {"": vae}, strict_groups=("",))
    text = build_on_gpu(lambda: CLIPTextModel(CLIPTextConfig.from_pretrained(d / "text_encoder")), fp16)
    stream_weights(d / "text_encoder" / "model.safetensors", {"": text}, strict_groups=("",))
    sched = EulerAncestralDiscreteScheduler.from_config(EulerAncestralDiscreteScheduler.load_config(d / "scheduler"))
    pipe = StableDiffusionInstructPix2PixPipeline(
        vae=vae, text_encoder=text, tokenizer=CLIPTokenizer.from_pretrained(d / "tokenizer"), unet=unet,
        scheduler=sched, safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)

    remover = Light_Shadow_Remover.__new__(Light_Shadow_Remover)
    remover.device, remover.cfg_image, remover.cfg_text = "cuda", 1.5, 1.0
    remover.pipeline = _WithSteps(pipe, ctx, "Removendo luz/sombra (delight)", 2, 12, 26)
    return remover(image)


def run_multiview(ctx: StageContext, d: Path, image, normal_maps, position_maps, camera_info, seed: int):
    import torch
    from diffusers import AutoencoderKL, LCMScheduler, UNet2DConditionModel
    from transformers import CLIPImageProcessor, CLIPTokenizer

    from _sdk.gpu_load import build_on_gpu, legacy_diffusers_attention, load_torch_file, stream_weights
    from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
    from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel

    fp16 = torch.float16
    unet_cfg = json.loads((d / "unet" / "config.json").read_text(encoding="utf-8"))

    def make_unet():
        base = UNet2DConditionModel(**unet_cfg)
        base.to(fp16)  # halve before the dual-stream deepcopy doubles it
        return UNet2p5DConditionModel(base)

    unet = build_on_gpu(make_unet, fp16)
    stream_weights(d / "unet" / "diffusion_pytorch_model.safetensors", {"": unet}, strict_groups=("",))
    ctx.progress(38, label="Carregando Hunyuan3D-Paint", step=3, total=TOTAL)
    vae = build_on_gpu(lambda: AutoencoderKL.from_config(AutoencoderKL.load_config(d / "vae")), fp16)
    load_torch_file(d / "vae" / "diffusion_pytorch_model.bin", {"": vae}, strict_groups=("",), rename=legacy_diffusers_attention)
    sched = LCMScheduler.from_config(LCMScheduler.load_config(d / "scheduler"), timestep_spacing="trailing")
    pipe = HunyuanPaintPipeline(
        vae=vae, text_encoder=None, tokenizer=CLIPTokenizer.from_pretrained(d / "tokenizer"), unet=unet,
        scheduler=sched, feature_extractor=CLIPImageProcessor.from_pretrained(d / "feature_extractor"),
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.set_turbo(True)
    vae.enable_slicing()  # encode the 12 condition maps / decode the 6 views one at a time

    # same preprocessing as hy3dgen.texgen.utils.multiview_utils.Multiview_Diffusion_Net
    size = 512
    controls = [m.resize((size, size)) for m in normal_maps + position_maps]
    n = len(normal_maps)
    torch.manual_seed(seed)

    def on_step(_pipe, i, _t, _kw):
        ctx.check_cancel()
        ctx.progress(42 + 30 * (i + 1) / 10, label="Difusão multivista", step=3, total=TOTAL, msg=f"passo {i + 1}/10")
        return {}

    ctx.progress(42, label="Difusão multivista", step=3, total=TOTAL)
    return pipe(
        [image.resize((size, size))],
        num_inference_steps=30,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        width=size,
        height=size,
        num_in_batch=n,
        camera_info_gen=[camera_info],
        camera_info_ref=[[0]],
        normal_imgs=[controls[:n]],
        position_imgs=[controls[n:]],
        callback_on_step_end=on_step,
    ).images


MAX_FLOW_SHARE = 0.025  # a non-rigid fix moving the picture more than this (x view size) bends straight lines


def apply_reference(ctx: StageContext, render, ref_src, delit, guide, cam, cams, texture, mask, render_size: int, strength: float,
                    focus_box_view=None, back_rgba=None, back_guide=None, highlights=None,
                    ai_views=None, side_guides=None):
    """Project the full-resolution reference over the multiview texture (see reference.py).
    `cam`: the camera the picture was taken from and its alignment, found before the UV unwrap
    (`cams`: every candidate that was aligned). `highlights` [S,S]: reflections to leave out.
    `ai_views`: optional dict of framed RGBA turnaround views (right/back/left) generated by IA."""
    import numpy as np

    from backview import pick_side_order
    from bake import blend_projected_views
    from reference import (align, appearance, blend, debug_overlay, fidelity, fill_gaps, front_mask, gather, hires_reference,
                           mirror_of, project, project_focus, refine_flow, render_guide, warp_affine)

    t = time.perf_counter()
    ctx.progress(80, label="Projetando a imagem original", step=4, total=TOTAL)
    ref = hires_reference(ref_src, delit)
    alt = mirror_of(cam, cams, render, ref)
    if alt is not None:  # same silhouette from both sides: keep the side whose colors match
        dev = texture.device
        scores = {(c["elev"], c["azim"]): appearance(render, texture, warp_affine(ref, c["theta"], 512, dev), c["azim"], c["elev"])
                  for c in (cam, alt)}
        if scores[(alt["elev"], alt["azim"])] > scores[(cam["elev"], cam["azim"])] + 0.05:
            cam = alt
        ctx.log(f"lado espelhado parecido; cores decidiram: {scores} -> azim {cam['azim']}")
    elev, azim = cam["elev"], cam["azim"]
    stats = {**cam["stats"], "camera": {"elev": elev, "azim": azim}}
    hl_share = 0.0
    if highlights is not None and highlights.max() > 0:
        inside = ref[..., 3] > 0.5
        hl_share = float((highlights[inside] > 0.5).mean()) if inside.any() else 0.0
        if hl_share < 0.2:  # more than that is the object's own light color, not a reflection
            ref = np.concatenate([ref, highlights[..., None]], -1)
        stats["highlights"] = round(hl_share, 4)
    R = render_size * 2  # projected in 2x2 tiles, see reference.project

    def fit_flow(view_t, cam_guide, mask_t, cam_azim: float, cam_elev: float):
        is_exact = cam_elev == 0 and (cam_azim % 360) in (0, 180, 90, 270) and cam_guide is not None
        g = cam_guide if is_exact else render_guide(render, texture, cam_azim, cam_elev, min(512, R))
        warped, fstats = refine_flow(view_t, g, mask_t)
        fstats["guide"] = "multiview" if is_exact else "rendered"
        if fstats.get("flow_mean_px", 0) > MAX_FLOW_SHARE * R:
            fstats.update(iou_after=fstats["iou_before"], skipped="deformaria demais a imagem")
            return view_t, fstats
        return warped, fstats

    fmask = front_mask(render, R, azim, elev)
    view = warp_affine(ref, cam["theta"], R, fmask.device)
    view, fstats = fit_flow(view, guide, fmask, azim, elev)
    stats["flow"] = fstats
    stats["iou"] = fstats["iou_after"]
    debug_overlay(view, fmask, ctx.out("reference_align.png"))
    del fmask
    if stats["iou"] < 0.6:  # the shape does not match the picture well enough to trust a projection
        ctx.log(f"reference projection skipped: {stats}")
        return texture, mask, {**stats, "applied": False}
    if view.shape[-1] == 5:  # reflections get no weight: the multiview (painted from the de-lit image) shows there
        view = view[..., :4] * (1 - view[..., 4:5])

    rgb, w = project(render, view, strength, azim=azim, elev=elev)
    if focus_box_view:
        extra = project_focus(render, view, focus_box_view, strength, azim=azim, elev=elev)
        if extra is not None:
            rgb2, w2 = extra
            gain = (w2 > w + 0.05).float()  # only texels the normal pass left to the multiview
            stats["focus_pass_texels"] = int(gain.sum())
            rgb = rgb * (1 - gain) + rgb2 * gain
            w = w * (1 - gain) + w2 * gain
    # texels along creases and UV seams that the splat skipped (thin lines across the eyes)
    rgb, w, stats["gap_texels"] = fill_gaps(rgb, w, *gather(render, view, strength, azim=azim, focus_box_view=focus_box_view, elev=elev))

    # Color-match the multiview base texture to the front first so unseen top/bottom/crevices
    # stay consistent WITHOUT desaturating the AI-painted side/back views laid on top next.
    texture, m, bstats = blend(texture, mask[..., 0], rgb, w)

    # Merge any AI-generated orthographic turnaround views (right, back, left) smoothly around 360°
    extra_imgs = dict(ai_views or {})
    if back_rgba is not None and "back" not in extra_imgs:
        extra_imgs["back"] = back_rgba
    if extra_imgs:
        # Turnaround sheets are drawn straight-on (elev 0); keep the front camera's azimuth offset.
        is_turnaround = any(k in extra_imgs for k in ("right", "left"))
        side_elev = 0 if is_turnaround else elev
        refs_np = {name: hires_reference(img, None) for name, img in extra_imgs.items() if name in ("right", "back", "left")}
        aligned_sides, side_notes = pick_side_order(align, front_mask, render, refs_np, azim)
        for msg in side_notes:
            ctx.log(msg, "warning")
        if "back" in refs_np:
            th_b, st_b = align(refs_np["back"], front_mask(render, 1024, azim + 180, side_elev))
            aligned_sides["back"] = (refs_np["back"], th_b, st_b)

        side_offsets = {"right": 90, "back": 180, "left": 270}
        guides_map = dict(side_guides or {})
        if back_guide is not None and "back" not in guides_map:
            guides_map["back"] = back_guide
        ai_layers = []
        side_stats = {}
        for name in ("right", "back", "left"):
            if name not in aligned_sides:
                continue
            ref_s, th_s, st_s = aligned_sides[name]
            cam_az = azim + side_offsets[name]
            smask = front_mask(render, R, cam_az, side_elev)
            view_s = warp_affine(ref_s, th_s, R, view.device)
            view_s, sflow = fit_flow(view_s, guides_map.get(name), smask, cam_az, side_elev)
            st_s = {**st_s, "flow": sflow, "iou": sflow["iou_after"], "camera": {"elev": side_elev, "azim": cam_az}}
            if st_s["iou"] >= 0.6:
                dbg_name = "back_align.png" if name == "back" else f"side_{name}_align.png"
                debug_overlay(view_s, smask, ctx.out(dbg_name))
                rgb_s, w_s = project(render, view_s, strength, azim=cam_az, elev=side_elev)
                rgb_s, w_s, st_s["gap_texels"] = fill_gaps(rgb_s, w_s, *gather(render, view_s, strength, azim=cam_az, elev=side_elev))
                ai_layers.append((rgb_s, w_s))
                st_s.update(applied=True, coverage=round(float((w_s > 0.05).float().mean()), 4))
            else:
                st_s["applied"] = False
            del smask
            side_stats[name] = st_s
            ctx.log(f"{name} projection: {st_s}")

        blended_ai = blend_projected_views(ai_layers)
        if blended_ai is not None:
            rgb_ai, w_ai = blended_ai
            # Lay blended side/back layer over the multiview base, then re-lay the uploaded front on top
            # so the user's original picture always wins where both see the surface.
            base_mv = texture * (1 - w_ai) + rgb_ai * w_ai
            # Re-apply front smoothly where w > 0
            texture = base_mv * (1 - w) + rgb * w
            m = m | (w_ai[..., 0] > 0.05) | (w[..., 0] > 0.05)
        if "back" in side_stats:
            stats["back"] = side_stats["back"]
        if any(k in side_stats for k in ("right", "left")):
            stats["sides"] = {k: v for k, v in side_stats.items() if k in ("right", "left")}

    try:
        stats["fidelity"] = fidelity(render, texture, view, focus_box_view, azim=azim, elev=elev)
    except Exception as e:  # noqa: BLE001 — a score must never fail the texture
        ctx.log(f"fidelity score failed: {e}", "warning")
    stats.update(bstats, applied=True, seconds=round(time.perf_counter() - t, 2))
    ctx.log(f"reference projection: {stats}")
    return texture, m[..., None], stats


def _load_extra_pbr_views(ctx: StageContext, p: dict) -> dict:
    """Load optional zero-cost turnaround views supplied via `extra_views` dict or `turnaround_path` sheet."""
    import numpy as np
    from PIL import Image

    out: dict = {}
    sheet_path = p.get("turnaround_path")
    if sheet_path and Path(sheet_path).is_file():
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "texture_faces"))
            from backview import frame, matte_many
            from turnaround import ORDER, split_sheet  # type: ignore

            with Image.open(sheet_path) as im:
                rgb_arr = np.asarray(im.convert("RGB"))
            got = split_sheet(rgb_arr)
            if got:
                raw_panels = {name: Image.fromarray(arr) for name, arr in zip(ORDER, got) if name != "front"}
                names = list(raw_panels)
                matted = matte_many([raw_panels[k] for k in names])
                for name, rgba in zip(names, matted):
                    out[name] = frame(rgba, 1024)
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


def _view_at(views, elevs, azims, elev: float, azim: float):
    """The multiview image generated for one camera (None if that camera is not in the set)."""
    for v, e, a in zip(views, elevs, azims):
        if e == elev and a % 360 == azim % 360:
            return v
    return None


class _WithSteps:
    """Wraps a diffusers pipeline so a third-party caller still reports per-step progress."""

    def __init__(self, pipe, ctx: StageContext, label: str, step: int, lo: float, hi: float) -> None:
        self.pipe, self.ctx, self.label, self.step, self.lo, self.hi = pipe, ctx, label, step, lo, hi

    def __call__(self, *args, **kwargs):
        total = int(kwargs.get("num_inference_steps", 50))

        def cb(_pipe, i, _t, _kw):
            self.ctx.check_cancel()
            self.ctx.progress(self.lo + (self.hi - self.lo) * (i + 1) / total, label=self.label, step=self.step, total=TOTAL)
            return {}

        return self.pipe(*args, callback_on_step_end=cb, **kwargs)


def _infer_transform(high_bounds, low_bounds) -> dict:
    """Jobs made before postprocess reported its transform: redo its normalization
    (center X/Z, base at Y=0, uniform scale) from the bounding boxes."""
    (hl, hh), (ll, lh) = high_bounds, low_bounds
    scale = float((lh[1] - ll[1]) / max(hh[1] - hl[1], 1e-9))
    if abs(scale - 1.0) < 0.02:  # decimation shrinks the box a little; only real rescales count
        scale = 1.0
    return {"translate": [-(hl[0] + hh[0]) / 2, -hl[1], -(hl[2] + hh[2]) / 2], "scale": scale}


def _save_strip(views, path) -> None:
    """The 6 generated views side by side (debug aid, not an artifact)."""
    from PIL import Image

    w = 256
    strip = Image.new("RGB", (w * len(views), w), "white")
    for i, v in enumerate(views):
        strip.paste(v.convert("RGB").resize((w, w)), (i * w, 0))
    strip.save(path)


def _free() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _mem(ctx: StageContext, where: str) -> None:
    import psutil

    uss = psutil.Process().memory_full_info().uss / MB
    ctx.log(f"mem[{where}] uss={uss:.0f} MB, system available={psutil.virtual_memory().available / MB:.0f} MB")


run_stage(main)
