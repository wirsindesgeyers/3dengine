"""Pixal3D, second half: the decoded mesh + colour volume -> a textured .glb in this project's
convention (Y up, facing +Z, centred on X/Z, base at Y = 0, same size range as the default engine).
What the camera saw is painted with the input picture itself (_sdk/p3d_front.py).

params:
  input          mesh.pt written by pixal3d_gen (deleted after a successful export: it is large)
  target_tris    triangle budget (0 = MAX_TRIS)                              [20000]
  texture_size   1024 | 2048                                                 [2048]
  height_m       scale so the object is this tall in meters (null = keep)    [null]
  flat           faceted look (no shared normals)                            [false]
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MAX_TRIS = 300_000
DEFAULT_SCALE = 2.0  # its box is 1 unit; the default engine's models span about 2


def main(ctx: StageContext) -> dict:
    p = ctx.params
    t0 = time.perf_counter()
    source = Path(p["input"]).resolve()
    out = ctx.stage_dir.resolve() / "model.glb"
    albedo = ctx.stage_dir.resolve() / "albedo.png"
    texture = int(p.get("texture_size") or 2048)
    target = int(p.get("target_tris") or 0) or MAX_TRIS

    ctx.progress(5, label="Lendo a malha", step=1, total=3)
    from _sdk.p3d_env import enter
    from _sdk.p3d_front import apply_to_mesh

    enter()
    import numpy as np
    import o_voxel
    import torch
    import trimesh

    data = torch.load(source, map_location="cpu", weights_only=True)
    ctx.check_cancel()
    ctx.progress(20, label="Malha e textura", step=2, total=3, msg=f"{target:,} triângulos · {texture} px")
    glb = o_voxel.postprocess.to_glb(
        vertices=data["vertices"].cuda(), faces=data["faces"].cuda(), attr_volume=data["attrs"].cuda(),
        coords=data["coords"].cuda(),
        attr_layout={k: slice(*v) for k, v in data["attr_layout"].items()},
        grid_size=data["resolution"], aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=target, texture_size=texture, remesh=True, remesh_band=1, remesh_project=0,
        use_tqdm=False,
    )
    ctx.check_cancel()
    ctx.progress(75, label="Frente a partir da imagem", step=3, total=3)
    glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
    glb.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))  # front on +Z, like every model here
    # still in the model's own box, where the camera is known: paint what it saw with the picture
    front_metrics, notes = {}, []
    if data.get("front") and glb.visual.material.baseColorTexture is not None:
        info = apply_to_mesh(glb, data["front"])
        front_metrics = {"front_iou": round(info["iou"], 4), "front_seen": round(info["seen"], 4)}
        ctx.log(f"front from the picture: applied={info['applied']} silhouette overlap {info['iou']:.3f}, "
                f"texels seen {info['seen']:.1%}")
        if not info["applied"]:
            notes.append(f"a imagem não alinhou com o modelo (silhueta {info['iou']:.0%}): "
                         "a textura ficou como o Pixal3D gerou")
    ctx.progress(85, label="Normalizando e exportando", step=3, total=3)
    lo, hi = glb.bounds
    glb.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    scale = float(p["height_m"]) / max(hi[1] - lo[1], 1e-9) if p.get("height_m") else DEFAULT_SCALE
    glb.apply_scale(scale)

    # matte: the model sometimes marks cloth as metal, which renders nearly black
    material = glb.visual.material
    material.metallicFactor, material.roughnessFactor, material.metallicRoughnessTexture = 0.0, 1.0, None
    if p.get("flat"):
        glb.unmerge_vertices()
    glb.export(out, include_normals=True)

    maps = []
    base = material.baseColorTexture
    if base is not None:
        base.convert("RGB").save(albedo)
        maps.append("baseColor")
    solid = trimesh.Trimesh(glb.vertices, glb.faces, process=True)  # positions only: UV seams do not count as holes
    lo, hi = glb.bounds
    metrics = {
        "tris": int(len(glb.faces)),
        "verts": int(len(glb.vertices)),
        "texture_size": texture,
        "maps": maps,
        "watertight": bool(solid.is_watertight),
        "size_bytes": os.path.getsize(out),
        "dimensions_m": [round(float(v), 4) for v in (hi - lo)],
        "export_s": round(time.perf_counter() - t0, 2),
        **front_metrics,
    }
    if notes:
        metrics["notes"] = notes
    ctx.artifact(out, "mesh/glb", **{k: metrics[k] for k in ("tris", "verts", "texture_size", "maps")})
    if maps:
        ctx.artifact(albedo, "image/png", map="baseColor")
    if source.suffix == ".pt":
        source.unlink(missing_ok=True)
    return metrics


run_stage(main)
