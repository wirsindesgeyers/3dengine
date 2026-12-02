"""Debug/preview: render a textured GLB through Hunyuan's own cameras (albedo only, unlit).

    python preview.py <model.glb> <out.png> [--size 768] [--azims 0,90,180,270] [--head]

Uses exactly the renderer and camera conventions the texture stage bakes with, so a
"front" here is the view the reference image was projected from.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image


def render_albedo(render, tex, azim: float, elev: float, R: int, crop=None):
    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    uv, _ = render.raster_interpolate(render.vtx_uv[None], rast, render.uv_idx)
    vis = rast[0, ..., 3:4] > 0
    grid = (uv[0, ..., :2] * 2 - 1)[None]
    col = F.grid_sample(tex.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    img = torch.where(vis, col, torch.tensor([0.35, 0.37, 0.42], device=col.device))
    return img


def main() -> None:
    from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender

    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--azims", default="0,90,180,270")
    ap.add_argument("--head", action="store_true", help="add a 3x close-up of the top of the front view")
    a = ap.parse_args()

    scene = trimesh.load(a.glb)
    mesh = scene.dump(concatenate=True) if isinstance(scene, trimesh.Scene) else scene
    teximg = mesh.visual.material.baseColorTexture.convert("RGB")
    r = MeshRender(default_resolution=a.size, texture_size=teximg.size[0])
    r.set_mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64),
               np.asarray(mesh.visual.uv, np.float32), np.asarray(mesh.faces, np.int64))
    tex = torch.from_numpy(np.asarray(teximg, np.float32) / 255.0).cuda()
    # set_mesh flips v; texture rows run top-down, so sample with the flipped v as-is
    tiles = [render_albedo(r, tex, float(az), 0, a.size) for az in a.azims.split(",")]
    if a.head:
        big = render_albedo(r, tex, 0, 0, a.size * 3)
        vis = (big != torch.tensor([0.35, 0.37, 0.42], device=big.device)).any(-1)
        ys = torch.nonzero(vis.any(1)).flatten()
        y0, h = int(ys[0]), int(ys[-1] - ys[0])
        xs = torch.nonzero(vis[y0 : y0 + h // 8].any(0)).flatten()
        cx = int((xs[0] + xs[-1]) // 2)
        half = a.size // 2
        y0 = max(0, y0 - a.size // 16)
        tiles.append(big[y0 : y0 + a.size, max(0, cx - half) : max(0, cx - half) + a.size])
    strip = torch.cat([t[: a.size, : a.size] for t in tiles], 1)
    Image.fromarray((strip.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(a.out)


if __name__ == "__main__":
    main()
