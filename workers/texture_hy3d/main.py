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
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024
TOTAL = 6


def main(ctx: StageContext) -> dict:
    p = ctx.params
    root = Path(os.environ["HARNESS_STORAGE"]) / "models" / p.get("model", "hy3d2_paint")
    tex_size = int(p.get("texture_size", 2048))
    render_size = int(p.get("render_size", 2048))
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

    from bake import bake_normal_map, extend_charts, pull_push, uv_coverage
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
    elevs, azims, weights = cfg.candidate_camera_elevs, cfg.candidate_camera_azims, cfg.candidate_view_weights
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
    texture, mask = paint.bake_from_multiview(views, elevs, azims, weights, method=cfg.merge_method)
    ref_stats = None
    back_rgba, back_error = None, None
    if use_ref and p.get("ai_back"):
        ctx.progress(77, label="Pedindo as costas para a IA", step=4, total=TOTAL)
        try:
            from backview import generate_back

            back_rgba = generate_back(ctx, ref_src)
        except Exception as e:  # noqa: BLE001 — the back is a bonus; the texture still finishes
            back_error = str(e)[:200]
            ctx.log(f"costas por IA falharam: {back_error}", "warning")
    if use_ref:
        # original colors by default: in drawings the shading IS the design (eye sockets, a
        # mouth), and delight washes it out; "delit" suits photos with harsh lighting
        colors = p.get("reference_colors", "original")
        delit_img = image if p.get("delight", True) else None
        highlights = None
        if delit_img is not None and p.get("highlights", "auto") != "keep":  # glints and reflections are light, not paint
            from reference import highlight_mask

            highlights = highlight_mask(ref_src, delit_img)
        texture, mask, ref_stats = apply_reference(ctx, paint.render, ref_src, delit_img if colors == "delit" else None,
                                                   views[0], cam, cams, texture, mask, render_size,
                                                   float(p.get("reference_strength", 1.0)), uv_stats.get("focus_box_view"),
                                                   back_rgba, _view_at(views, elevs, azims, 0, 180), highlights)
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
                    focus_box_view=None, back_rgba=None, back_guide=None, highlights=None):
    """Project the full-resolution reference over the multiview texture (see reference.py).
    `cam`: the camera the picture was taken from and its alignment, found before the UV unwrap
    (`cams`: every candidate that was aligned). `highlights` [S,S]: reflections to leave out."""
    import numpy as np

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
        is_exact = cam_elev == 0 and (cam_azim % 360) in (0, 180) and cam_guide is not None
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
    if back_rgba is not None:  # under the front: the uploaded picture wins where both see the surface
        back_azim = azim + 180
        back_ref = hires_reference(back_rgba, None)
        theta_b, bstats = align(back_ref, front_mask(render, 1024, back_azim, elev))
        bmask = front_mask(render, R, back_azim, elev)
        view_b = warp_affine(back_ref, theta_b, R, view.device)
        view_b, bflow = fit_flow(view_b, back_guide, bmask, back_azim, elev)
        bstats.update(flow=bflow, iou=bflow["iou_after"])
        if bstats["iou"] >= 0.6:
            debug_overlay(view_b, bmask, ctx.out("back_align.png"))
            rgb_b, w_b = project(render, view_b, strength, azim=back_azim, elev=elev)
            rgb_b, w_b, bstats["gap_texels"] = fill_gaps(rgb_b, w_b, *gather(render, view_b, strength, azim=back_azim, elev=elev))
            texture = texture * (1 - w_b) + rgb_b * w_b
            mask = mask | (w_b > 0.05)
            bstats.update(applied=True, coverage=round(float((w_b > 0.05).float().mean()), 4))
        else:
            bstats["applied"] = False
        stats["back"] = bstats
        ctx.log(f"back projection: {bstats}")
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
    texture, m, bstats = blend(texture, mask[..., 0], rgb, w)
    try:
        stats["fidelity"] = fidelity(render, texture, view, focus_box_view, azim=azim, elev=elev)
    except Exception as e:  # noqa: BLE001 — a score must never fail the texture
        ctx.log(f"fidelity score failed: {e}", "warning")
    stats.update(bstats, applied=True, seconds=round(time.perf_counter() - t, 2))
    ctx.log(f"reference projection: {stats}")
    return texture, m[..., None], stats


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
