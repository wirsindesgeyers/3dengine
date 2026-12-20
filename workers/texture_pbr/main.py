"""3D PBR texturing for any Hunyuan3D-2 mesh using Pixal3D/TRELLIS.2 texture flow.

Generates a full 360-degree PBR voxel volume (baseColor + metallic + roughness) conditioned on
the input RGBA image and the mesh's own encoded shape latent, then bakes it onto the mesh UVs
(reusing existing UVs when present, or unwrapping with CuMesh otherwise).

Runs in the Pixal3D venv (`external = "pixal3d"`), loading one network at a time on GPU so
it fits comfortably in 8 GB VRAM. On <= 9 GB cards, resolution automatically steps down from
1024 to keep surface tokens under `max_tokens` (~11,500), avoiding shared-memory slowdowns.

params:
  mesh          mesh to texture (postprocess output or existing GLB, Y-up, front +Z)
  image         cut-out RGBA image (bg_remove output)
  texture_size  atlas resolution, 1024 | 2048                                  [2048]
  resolution    voxel grid resolution, stepped down if tokens exceed cap       [1024]
  max_tokens    token cap (0 = auto by GPU VRAM)                               [0]
  seed                                                                         [1234]
  flat          faceted shading if exporting standalone                        [false]

Outputs: model.glb (baseColor + metallicRoughness), albedo.png, metallic.png,
         roughness.png, metallic_roughness.png.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

SHAPE_ENC_REL = Path("models") / "trellis2_shape_enc" / "shape_enc_next_dc_f16c32_fp16"
TRELLIS2_TEX_FLOW_REL = Path("models") / "trellis2_tex" / "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"
TRELLIS2_TEX_DEC_REL = Path("models") / "trellis2_tex" / "tex_dec_next_dc_f16c32_fp16"
RESOLUTION_LADDER = (1024, 896, 768, 640, 512)
AUTO_MAX_TOKENS_8GB = 11_500
AUTO_MAX_TOKENS_BIG = 32_000
# Conservative lower bound of surface tokens per unit area in the [-0.5, 0.5]^3 cube:
# measured on 10 props at res=1024 -> tok/area = 4,352..5,907 (theoretical floor = (res/16)^2 = 4,096).
# Factor 1.08 avoids false downsteps while skipping wasted dual_grid(1024) calls on dense meshes.
TOKEN_AREA_FACTOR = 1.08


def estimate_tokens_from_area(area: float, resolution: int, factor: float = TOKEN_AREA_FACTOR) -> int:
    """Cheap O(F) lower-bound estimate of active surface tokens before running `dual_grid`."""
    side = max(1, resolution >> 4)
    return int(max(0.0, area) * (side * side) * factor)


def choose_start_resolution(requested: int, area: float, max_tokens: int) -> int:
    """Pick the highest rung whose conservative area-based token estimate fits under `max_tokens`."""
    candidates = [r for r in RESOLUTION_LADDER if r <= requested] or [RESOLUTION_LADDER[-1]]
    for res in candidates:
        if estimate_tokens_from_area(area, res) <= max_tokens:
            return res
    return candidates[-1]
TRELLIS2_DEFAULT_NORM = {
    "shape": {
        "mean": [
            0.781296, 0.018091, -0.495192, -0.558457, 1.06053, 0.093252, 1.518149, -0.933218,
            -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
            0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
            -0.059621, 2.22078, 1.621212, 0.87723, 0.567247, -3.175944, -3.186688, 1.578665,
        ],
        "std": [
            5.972266, 4.706852, 5.44501, 5.209927, 5.32022, 4.547237, 5.020802, 5.444004,
            5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
            4.805265, 5.124013, 5.530808, 5.619001, 5.10393, 5.41767, 5.269677, 5.547194,
            5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
        ],
    },
    "tex": {
        "mean": [
            3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075,
            0.029398, -0.339596, -0.869527, 1.038479, -0.972385, 0.126042, -1.129303, 0.455149,
            -1.209521, 2.069067, 0.544735, 2.569128, -0.323407, 2.293, -1.925608, -1.217717,
            1.213905, 0.971588, -0.023631, 0.10675, 2.021786, 0.250524, -0.662387, -0.768862,
        ],
        "std": [
            2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822,
            2.969419, 2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588,
            2.295916, 3.234985, 3.233086, 2.26014, 2.874801, 2.810596, 3.29272, 2.674999,
            2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.77519,
        ],
    },
}


def choose_resolution(requested: int, count_fn, max_tokens: int) -> tuple[int, int, int]:
    """Pick the highest voxel resolution in the ladder whose token count <= max_tokens.

    Returns (resolution, voxels, tokens). Never fails above the lowest rung (512).
    """
    candidates = [r for r in RESOLUTION_LADDER if r <= requested] or [RESOLUTION_LADDER[-1]]
    last = (candidates[-1], 0, 0)
    for res in candidates:
        voxels, tokens = count_fn(res)
        last = (res, int(voxels), int(tokens))
        if tokens <= max_tokens:
            return last
    return last


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fit_cube(verts, pad: float = 0.499):
    lo, hi = verts.min(0), verts.max(0)
    center = (lo + hi) * 0.5
    extent = float((hi - lo).max())
    scale = (2.0 * pad) / max(extent, 1e-8)
    return (verts - center) * scale, center, scale


def _auto_max_tokens(device: str = "cuda") -> int:
    import torch

    if not torch.cuda.is_available():
        return AUTO_MAX_TOKENS_8GB
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    return AUTO_MAX_TOKENS_BIG if total_gb >= 11.0 else AUTO_MAX_TOKENS_8GB


def _ensure_uvs(mesh, verts_cube):
    """Reuse existing UVs on `mesh`, or unwrap cleanly with CuMesh when missing."""
    import numpy as np
    import torch
    import trimesh

    has_uv = hasattr(mesh.visual, "uv") and mesh.visual.uv is not None and len(mesh.visual.uv) == len(mesh.vertices)
    if has_uv:
        return mesh, verts_cube, np.asarray(mesh.visual.uv, np.float32).copy()

    import cumesh

    cm = cumesh.CuMesh()
    v_t = torch.from_numpy(verts_cube.astype(np.float32)).cuda()
    f_t = torch.from_numpy(np.asarray(mesh.faces, np.int32)).cuda()
    cm.init(v_t, f_t)
    new_v, new_f, new_uv, vmap = cm.uv_unwrap(return_vmaps=True)
    new_v_np = new_v.cpu().numpy()
    new_f_np = new_f.cpu().numpy()
    new_uv_np = new_uv.cpu().numpy().astype(np.float32)
    # CuMesh returns top-down V; store standard glTF bottom-up V (flip back on rasterize).
    uv_gltf = new_uv_np.copy()
    uv_gltf[:, 1] = 1.0 - uv_gltf[:, 1]
    orig_v = np.asarray(mesh.vertices, np.float32)[vmap.cpu().numpy()]
    unwrapped = trimesh.Trimesh(orig_v, new_f_np, process=False)
    unwrapped.visual = trimesh.visual.TextureVisuals(uv=uv_gltf)
    del cm, v_t, f_t, new_v, new_f, new_uv, vmap
    _free()
    return unwrapped, new_v_np, uv_gltf


def _bake_pbr(mesh_with_uv, verts_cube, coords, attrs, attr_layout, resolution: int, tex_size: int, ctx: StageContext,
              *, export_standalone: bool = True) -> dict:
    import nvdiffrast.torch as dr
    import numpy as np
    import torch
    import trimesh
    from flex_gemm.ops.grid_sample import grid_sample_3d
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    device = "cuda"
    v_t = torch.from_numpy(verts_cube.astype(np.float32)).to(device)
    f_t = torch.from_numpy(np.asarray(mesh_with_uv.faces, np.int32)).to(device)
    uv = np.asarray(mesh_with_uv.visual.uv, np.float32).copy()
    uv_rast = uv.copy()
    uv_rast[:, 1] = 1.0 - uv_rast[:, 1]
    uv_t = torch.from_numpy(uv_rast).to(device)
    uv_clip = torch.cat([uv_t * 2.0 - 1.0, torch.zeros_like(uv_t[:, :1]), torch.ones_like(uv_t[:, :1])], dim=-1).unsqueeze(0)

    rctx = dr.RasterizeCudaContext()
    rast, _ = dr.rasterize(rctx, uv_clip, f_t, resolution=[tex_size, tex_size])
    mask_t = rast[0, ..., 3] > 0
    pos = dr.interpolate(v_t.unsqueeze(0), rast, f_t)[0][0]

    pts = pos[mask_t]
    grid = ((pts + 0.5) * float(resolution)).clamp(0.0, float(resolution) - 1e-3)
    out_vals = torch.zeros((pts.shape[0], attrs.shape[1]), device=device, dtype=torch.float32)
    coords_gpu = coords.to(device)
    if coords_gpu.shape[1] == 3:
        coords_gpu = torch.cat([torch.zeros((coords_gpu.shape[0], 1), device=device, dtype=coords_gpu.dtype), coords_gpu], dim=1)
    attrs_gpu = attrs.to(device=device, dtype=torch.float32)
    shape = torch.Size([1, attrs_gpu.shape[1], resolution, resolution, resolution])
    chunk = 1 << 18
    with torch.no_grad():
        for s in range(0, pts.shape[0], chunk):
            e = min(s + chunk, pts.shape[0])
            sampled = grid_sample_3d(attrs_gpu, coords_gpu, shape=shape, grid=grid[s:e].reshape(1, -1, 3), mode="trilinear")
            out_vals[s:e] = sampled[0]
    del coords_gpu, attrs_gpu

    vol = torch.zeros((tex_size, tex_size, out_vals.shape[1]), device=device, dtype=torch.float32)
    vol[mask_t] = out_vals
    mask_np = mask_t.cpu().numpy()

    def _ch(name: str) -> np.ndarray:
        arr = vol[..., attr_layout[name]].clamp(0.0, 1.0).cpu().numpy()
        return (arr * 255.0 + 0.5).astype(np.uint8)

    base = _ch("base_color")
    metal = _ch("metallic")[..., 0]
    rough = _ch("roughness")[..., 0]
    m_vals = metal[mask_np] / 255.0
    r_vals = rough[mask_np] / 255.0

    if mask_np.any() and not mask_np.all():
        _, (iy, ix) = distance_transform_edt(~mask_np, return_indices=True)
        base = base[iy, ix]
        metal = metal[iy, ix]
        rough = rough[iy, ix]

    mr_u8 = np.stack([np.full_like(rough, 255), rough, metal], axis=-1)
    albedo_img = Image.fromarray(base, mode="RGB")
    metal_img = Image.fromarray(metal, mode="L")
    rough_img = Image.fromarray(rough, mode="L")
    mr_img = Image.fromarray(mr_u8, mode="RGB")

    metal_png = ctx.out("metallic.png")
    rough_png = ctx.out("roughness.png")
    metal_img.save(metal_png)
    rough_img.save(rough_png)
    ctx.artifact(metal_png, "image/png", map="metallic")
    ctx.artifact(rough_png, "image/png", map="roughness")

    stats = {
        "tris": int(len(mesh_with_uv.faces)),
        "verts": int(len(mesh_with_uv.vertices)),
        "uv_coverage": round(float(mask_np.mean()), 4),
        "metallic_mean": round(float(m_vals.mean()), 4) if m_vals.size else 0.0,
        "metallic_std": round(float(m_vals.std()), 4) if m_vals.size else 0.0,
        "roughness_mean": round(float(r_vals.mean()), 4) if r_vals.size else 0.0,
        "roughness_std": round(float(r_vals.std()), 4) if r_vals.size else 0.0,
    }
    if not export_standalone:
        return {**stats, "_mesh": mesh_with_uv, "_base_u8": base, "_mr_u8": mr_u8}

    albedo_png = ctx.out("albedo.png")
    mr_png = ctx.out("metallic_roughness.png")
    albedo_img.save(albedo_png)
    mr_img.save(mr_png)
    mat = trimesh.visual.material.PBRMaterial(
        name="trellis2_pbr",
        baseColorTexture=albedo_img,
        metallicRoughnessTexture=mr_img,
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    out_mesh = mesh_with_uv.copy()
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    out_glb = ctx.out("model.glb")
    out_mesh.export(str(out_glb), include_normals=True)

    ctx.artifact(out_glb, "mesh/glb", tris=int(len(out_mesh.faces)), verts=int(len(out_mesh.vertices)),
                 texture_size=tex_size, maps=["baseColor", "metallicRoughness"])
    ctx.artifact(albedo_png, "image/png", map="baseColor")
    ctx.artifact(mr_png, "image/png", map="metallicRoughness")
    return {**stats, "size_bytes": os.path.getsize(out_glb)}


def main(ctx: StageContext) -> dict:
    p = ctx.params
    t0 = time.perf_counter()
    tex_size = int(p.get("texture_size") or 2048)
    req_res = int(p.get("resolution") or 1024)
    seed = int(p.get("seed", 1234))
    storage_root = Path(os.environ["HARNESS_STORAGE"])

    shape_enc_stem = storage_root / SHAPE_ENC_REL
    if not Path(f"{shape_enc_stem}.safetensors").is_file():
        raise RuntimeError(f"encoder de forma ausente: {shape_enc_stem}.safetensors")

    t2_flow_stem = storage_root / TRELLIS2_TEX_FLOW_REL
    t2_dec_stem = storage_root / TRELLIS2_TEX_DEC_REL
    has_trellis2 = Path(f"{t2_flow_stem}.safetensors").is_file() and Path(f"{t2_dec_stem}.safetensors").is_file()

    req_backend = str(p.get("backend") or "auto").lower()
    if req_backend not in ("auto", "trellis2", "pixal3d"):
        raise RuntimeError(f"backend PBR inválido: {req_backend}")
    backend = ("trellis2" if has_trellis2 else "pixal3d") if req_backend == "auto" else req_backend
    if backend == "trellis2" and not has_trellis2:
        raise RuntimeError(f"pesos TRELLIS.2 PBR ausentes: {t2_flow_stem}.safetensors")

    ctx.progress(2, label="Preparando textura PBR", step=1, total=6)
    from _sdk.p3d_env import enter

    app = enter()
    models_root = app / "models"
    snapshot = None
    args = None
    if backend == "pixal3d":
        snaps = models_root / "hub" / "models--TencentARC--Pixal3D" / "snapshots"
        snapshot = next((s for s in sorted(snaps.glob("*")) if (s / "pipeline.json").is_file()), None)
        if snapshot is None:
            raise RuntimeError(f"pesos do Pixal3D não encontrados em {snaps}")
        args = json.loads((snapshot / "pipeline.json").read_text(encoding="utf-8"))["args"]

    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    from pixal3d.modules import int8
    from pixal3d.modules.sparse import SparseTensor
    from pixal3d.pipelines import decode as p3d_decode
    from pixal3d.pipelines import proj_cond, samplers
    from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline
    from pixal3d.staged import hi3d
    from pixal3d.staged.builders import default_builders, default_paths
    from pixal3d.staged.loader import NetworkLoader

    torch.cuda.reset_peak_memory_stats()
    builders = default_builders(default_paths(models_root))
    loader = NetworkLoader(device="cuda", safety_mib=400)
    need_moge = backend == "pixal3d" or bool(p.get("save_moge_normal", False))
    if need_moge:
        loader.register_builder("moge", builders["moge"])
    loader.register_builder("dino", builders["dino"])
    if backend == "pixal3d":
        loader.register_builder("naf", builders["naf"])
    loader.register_checkpoint("shape_enc", shape_enc_stem)
    if backend == "trellis2":
        loader.register_checkpoint("tex_flow", t2_flow_stem, lambda m: int8.convert(m, "tex", t2_flow_stem.name))
        loader.register_checkpoint("tex_dec", t2_dec_stem)
    else:
        assert snapshot is not None and args is not None
        tex_rel = args["models"]["tex_slat_flow_model_1024"]
        dec_rel = args["models"]["tex_slat_decoder"]
        loader.register_checkpoint("tex_flow", snapshot / tex_rel, lambda m: int8.convert(m, "tex", Path(tex_rel).name))
        loader.register_checkpoint("tex_dec", snapshot / dec_rel)

    stub = type("Stub", (), {"low_vram": False, "rembg_model": None})()
    with Image.open(p["image"]) as pic:
        rgba = pic.convert("RGBA")
        if rgba.getchannel("A").getextrema()[0] == 255:
            raise RuntimeError("a textura PBR precisa de uma imagem sem fundo")
        image = Pixal3DImageTo3DPipeline.preprocess_image(stub, rgba)

    raw_mesh = trimesh.load(p["mesh"], force="mesh", process=False)
    verts_cube, _, _ = _fit_cube(np.asarray(raw_mesh.vertices, np.float64), pad=0.499)
    # TRELLIS.2 operates in Z-up (-Y front), matching Trellis2TexturingPipeline.preprocess_mesh:
    # (x, y, z)_yup -> (x, -z, y)_zup. Exported GLB stays in original Y-up frame.
    if backend == "trellis2":
        verts_work = np.empty_like(verts_cube)
        verts_work[:, 0] = verts_cube[:, 0]
        verts_work[:, 1] = -verts_cube[:, 2]
        verts_work[:, 2] = verts_cube[:, 1]
    else:
        verts_work = verts_cube
    solid = trimesh.Trimesh(verts_work, np.asarray(raw_mesh.faces, np.int64), process=True)
    v_solid_np = np.asarray(solid.vertices, np.float32)
    f_solid_np = np.asarray(solid.faces, np.int32)
    v_solid = torch.from_numpy(v_solid_np)
    f_solid = torch.from_numpy(f_solid_np)

    # 1. Camera estimate (+ optional normal map) via MoGe-2
    angle = 0.0
    distance = 0.0
    cam_dict = None
    t_cam = 0.0
    moge_normal_path = None
    if need_moge:
        ctx.check_cancel()
        ctx.progress(10, label="Estimando câmera", step=1, total=6)
        t = time.perf_counter()
        import inference

        moge = loader.load("moge")
        rgb = image.convert("RGB")
        w = rgb.size[0]
        img_t = torch.from_numpy(np.array(rgb, np.float32) / 255.0).permute(2, 0, 1).to("cuda")
        with torch.no_grad():
            mout = moge.infer(img_t)
        fx = float(mout["intrinsics"].squeeze().cpu().numpy()[0, 0]) * w
        angle = 2.0 * math.atan(w / (2.0 * fx))
        distance = float(inference.distance_from_fov(angle, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]), 1.0, 512)["distance_from_x"])
        cam_dict = {"camera_angle_x": angle, "distance": distance, "mesh_scale": 1.0}
        if "normal" in mout and bool(p.get("save_moge_normal", False)):
            nmap = mout["normal"].squeeze().detach().cpu().numpy()
            if nmap.ndim == 3 and nmap.shape[-1] == 3:
                n_img = np.clip(nmap * 0.5 + 0.5, 0.0, 1.0)
                moge_normal_path = ctx.out("moge_normal.png")
                Image.fromarray((n_img * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(moge_normal_path)
        loader.drop("moge")
        _free()
        t_cam = time.perf_counter() - t

    # 2. Compute dual grid & auto-step resolution down when surface tokens exceed the VRAM-safe cap
    ctx.check_cancel()
    max_tokens = int(p.get("max_tokens") or 0) or _auto_max_tokens("cuda")
    ctx.progress(22, label="Codificando geometria 3D", step=2, total=6, msg=f"grade {req_res}")
    t = time.perf_counter()

    def _count_tokens(fine_coords, res: int) -> int:
        side = max(1, res >> 4)
        c = fine_coords.long() >> 4
        keys = (c[:, 0] * side + c[:, 1]) * side + c[:, 2]
        return int(torch.unique(keys).shape[0])

    resolution = choose_start_resolution(req_res, float(solid.area), max_tokens)
    if resolution < req_res:
        est_pre = estimate_tokens_from_area(float(solid.area), req_res)
        ctx.log(
            f"PBR: pré-estimativa por área pulou {req_res} -> {resolution} "
            f"(~{est_pre:,}+ tokens estimados, limite {max_tokens:,})"
        )
    fine, dual, intersected = hi3d.dual_grid(v_solid, f_solid, resolution)
    fine = fine.int()
    est_tok = _count_tokens(fine, resolution)
    if est_tok > max_tokens:
        target_res = max(512, int(resolution * math.sqrt(max_tokens / est_tok)) // 64 * 64)
        candidates = [r for r in RESOLUTION_LADDER if r <= target_res] or [512]
        for cand in candidates:
            if cand >= resolution:
                continue
            fine, dual, intersected = hi3d.dual_grid(v_solid, f_solid, cand)
            fine = fine.int()
            new_tok = _count_tokens(fine, cand)
            ctx.log(f"PBR: resolução ajustada de {resolution} para {cand} ({est_tok:,} -> {new_tok:,} tokens, limite {max_tokens:,})")
            resolution, est_tok = cand, new_tok
            if est_tok <= max_tokens:
                break

    shape_enc = loader.load("shape_enc")
    with torch.no_grad():
        shape_slat = hi3d.encode_mesh(shape_enc, fine, dual, intersected, resolution, "cuda")
        subs = [s.cpu() for s in hi3d.guide_subs(shape_slat.coords[:, 1:], fine.to("cuda"), resolution)]
        coords_cpu = shape_slat.coords.int().cpu()
        shape_feats_cpu = shape_slat.feats.float().cpu()
    n_voxels = int(fine.shape[0])
    n_tokens = int(coords_cpu.shape[0])
    del shape_slat, fine, dual, intersected
    loader.drop("shape_enc")
    _free()
    t_enc = time.perf_counter() - t

    # 3. Image conditioning: DINOv3 alone for TRELLIS.2, DINOv3 + NAF projection for Pixal3D
    ctx.check_cancel()
    ctx.progress(36, label="Lendo a imagem", step=3, total=6)
    t = time.perf_counter()
    dino = loader.load("dino")
    with torch.no_grad():
        z1024 = proj_cond.encode(dino, proj_cond.image_tensor([image], 1024, "cuda"))
    loader.drop("dino")
    _free()
    coords_gpu = coords_cpu.to("cuda")
    if backend == "trellis2":
        pair = {"cond": z1024, "neg_cond": torch.zeros_like(z1024)}
        del z1024
    else:
        naf = loader.load("naf")
        view = proj_cond.Camera.single(cam_dict, "cuda")
        with torch.no_grad():
            cond_tex = proj_cond.cond_tokens(
                proj_cond.SPECS["tex_1024"], z1024, proj_cond.image_tensor([image], 1024, "cuda"),
                naf, view, coords_gpu, resolution // 16,
            )
        del z1024, view
        loader.drop("naf")
        _free()
        pair = {
            "cond": {
                "global": cond_tex["global"],
                "proj": SparseTensor(feats=cond_tex["proj"], coords=coords_gpu),
                "proj_cache": int(p.get("proj_cache_blocks", 8)),
            }
        }
        del cond_tex
    t_cond = time.perf_counter() - t

    # 4. Sample 3D PBR texture latent
    ctx.check_cancel()
    ctx.progress(48, label="Gerando textura PBR 3D", step=4, total=6, msg=f"{backend} · {n_tokens:,} tokens")
    t = time.perf_counter()
    flow = loader.load("tex_flow")
    if backend == "trellis2":
        s_norm, t_norm = TRELLIS2_DEFAULT_NORM["shape"], TRELLIS2_DEFAULT_NORM["tex"]
        sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
        sp = {"steps": int(p.get("steps") or 12), "guidance_strength": float(p.get("guidance_strength", 1.0)),
              "guidance_rescale": 0.0, "guidance_interval": [0.6, 0.9], "rescale_t": 3.0}
    else:
        assert args is not None
        s_norm, t_norm = args["shape_slat_normalization"], args["tex_slat_normalization"]
        sampler = getattr(samplers, args["tex_slat_sampler"]["name"])(**args["tex_slat_sampler"]["args"])
        sp = {**args["tex_slat_sampler"]["params"]}
    s_std = torch.tensor(s_norm["std"], device="cuda")[None]
    s_mean = torch.tensor(s_norm["mean"], device="cuda")[None]
    t_std = torch.tensor(t_norm["std"], device="cuda")[None]
    t_mean = torch.tensor(t_norm["mean"], device="cuda")[None]
    shape_in = (SparseTensor(feats=shape_feats_cpu.to("cuda"), coords=coords_gpu) - s_mean) / s_std
    gen = torch.Generator("cpu").manual_seed(seed)
    noise = shape_in.replace(feats=torch.randn((coords_gpu.shape[0], flow.in_channels - shape_in.feats.shape[1]), generator=gen).to("cuda"))

    def on_step(step: int, total: int) -> None:
        ctx.check_cancel()
        ctx.progress(48 + 30 * (step / max(1, total)), label="Gerando textura PBR 3D", step=4, total=6, msg=f"passo {step}/{total}")

    with torch.no_grad():
        tex_slat = sampler.sample(flow, noise, concat_cond=shape_in, **pair, **sp, verbose=False, step_callback=on_step).samples
        tex_slat = tex_slat * t_std + t_mean
        tex_feats_cpu = tex_slat.feats.float().cpu()
    del tex_slat, shape_in, noise, pair
    loader.drop("tex_flow")
    _free()
    t_flow = time.perf_counter() - t

    # 5. Decode PBR voxel attributes
    ctx.check_cancel()
    ctx.progress(80, label="Decodificando mapas PBR", step=5, total=6)
    t = time.perf_counter()
    tex_dec = loader.load("tex_dec")
    with torch.no_grad():
        tex_coords, attrs = p3d_decode.decode_texture(tex_dec, tex_feats_cpu.to("cuda"), coords_gpu, [s.to("cuda") for s in subs])
        tex_coords, attrs = tex_coords.cpu(), attrs.cpu()
    loader.drop("tex_dec")
    _free()
    t_dec = time.perf_counter() - t

    # 6. UV unwrap (when missing) & bake PBR textures (+ inline finish_pbr!)
    ctx.check_cancel()
    finish_inline = bool(p.get("finish_inline", True))
    ctx.progress(88, label="Assando mapas PBR", step=6, total=6)
    t = time.perf_counter()
    uv_mesh, uv_verts_work, _ = _ensure_uvs(raw_mesh, verts_work)
    attr_layout = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
    bake_stats = _bake_pbr(
        uv_mesh, uv_verts_work, tex_coords, attrs, attr_layout, resolution, tex_size, ctx,
        export_standalone=not finish_inline,
    )
    t_bake = time.perf_counter() - t

    fin_stats: dict = {}
    if finish_inline:
        ctx.check_cancel()
        ctx.progress(94, label="Projetando frente e normal map", step=6, total=6)
        from finish import run_finish_inline

        mesh_in = bake_stats.pop("_mesh")
        base_u8 = bake_stats.pop("_base_u8")
        mr_u8 = bake_stats.pop("_mr_u8")
        render_size = int(p.get("render_size") or tex_size)
        fin_stats = run_finish_inline(
            ctx, mesh_in, base_u8, mr_u8, p, tex_size, render_size,
            moge_normal_path=moge_normal_path,
        )

    out = {
        **bake_stats,
        "backend": backend,
        "texture_size": tex_size,
        "maps": ["baseColor", "metallicRoughness"],
        "resolution": resolution,
        "requested_resolution": req_res,
        "max_tokens": max_tokens,
        "voxels": n_voxels,
        "tokens": n_tokens,
        "fov_deg": round(math.degrees(angle), 2) if angle else 0.0,
        "distance": round(distance, 3) if distance else 0.0,
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "cam_s": round(t_cam, 2),
        "enc_s": round(t_enc, 2),
        "cond_s": round(t_cond, 2),
        "flow_s": round(t_flow, 2),
        "dec_s": round(t_dec, 2),
        "bake_s": round(t_bake, 2),
        **fin_stats,
        "total_s": round(time.perf_counter() - t0, 2),
    }
    if moge_normal_path is not None:
        out["moge_normal"] = str(moge_normal_path)
    return out


run_stage(main)
