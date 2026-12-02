"""Importance-weighted UV atlas.

xatlas gives every chart the same texel density, so on a full-body character the face
ends up with ~8% of the texture. Here every face gets an area multiplier (what the front
camera sees, i.e. what the sharp reference projection will paint, matters more; an
optional focus box matters a lot more), charts are rescaled by the square root of their
mean multiplier and the atlas is packed again.
"""

from __future__ import annotations

import numpy as np


def recenter_with_transform(image, border_ratio: float = 0.2):
    """Same result as Hunyuan3DPaintPipeline.recenter_image, plus the mapping from
    original-image normalized coords (0..1) to the square image's normalized coords (0..1)."""
    from PIL import Image

    if image.mode != "RGBA":
        return image.convert("RGB"), None
    alpha = np.asarray(image)[:, :, 3]
    nz = np.argwhere(alpha > 0)
    if nz.size == 0:
        raise ValueError("a imagem é totalmente transparente")
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    crop = image.crop((c0, r0, c1 + 1, r1 + 1))
    w, h = crop.size
    bw, bh = int(w * border_ratio), int(h * border_ratio)
    nw, nh = w + 2 * bw, h + 2 * bh
    S = max(nw, nh)
    out = Image.new("RGBA", (S, S), (255, 255, 255, 0))
    px, py = (S - nw) // 2 + bw, (S - nh) // 2 + bh
    out.paste(crop, (px, py))
    W, H = image.size

    def to_square(x: float, y: float) -> tuple[float, float]:
        return ((x * W - c0 + px) / S, (y * H - r0 + py) / S)

    return out, to_square


def front_faces(render, R: int = 1024, elev: float = 0, azim: float = 0):
    """Per-face visibility from the reference's camera (the front by default) and each face's
    centroid in view-normalized coords (-1..1, y down, same convention as the rasterized image)."""
    import torch

    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    fid = rast[0, ..., 3].long()
    nf = render.pos_idx.shape[0]
    visible = torch.zeros(nf + 1, dtype=torch.bool, device=fid.device)
    visible[fid.flatten()] = True
    ndc = pos_clip[..., :2] / pos_clip[..., 3:4]
    ndc = ndc.reshape(-1, 2)
    cent = ndc[render.pos_idx.long()].mean(1)
    return visible[1:].cpu().numpy(), cent.cpu().numpy()


def face_weights(visible, centroids, theta=None, focus_box=None, to_square=None,
                 front_boost: float = 1.5, focus_boost: float = 6.0) -> tuple[np.ndarray, dict]:
    """Area multiplier per face. `focus_box` = [x0, y0, x1, y1] in the ORIGINAL image's
    normalized coords; mapped into the view through the recenter transform and the
    reference alignment `theta` (view -> reference)."""
    w = np.ones(len(visible), np.float32)
    w[visible] += front_boost
    stats = {"front_faces": int(visible.sum())}
    if focus_box is not None and theta is not None and to_square is not None:
        x0, y0, x1, y1 = focus_box
        # 15% margin: the flow refinement can still move things a little
        mx, my = (x1 - x0) * 0.15, (y1 - y0) * 0.15
        corners = [to_square(x, y) for x, y in ((x0 - mx, y0 - my), (x1 + mx, y1 + my))]
        (a, _, tx), (_, d, ty) = theta  # x_ref = a * x_view + tx
        # square-normalized 0..1 -> reference coords -1..1 -> view coords
        xs = sorted(((2 * cx - 1) - tx) / a for cx, _ in corners)
        ys = sorted(((2 * cy - 1) - ty) / d for _, cy in corners)
        inside = (centroids[:, 0] >= xs[0]) & (centroids[:, 0] <= xs[1]) & (centroids[:, 1] >= ys[0]) & (centroids[:, 1] <= ys[1])
        focus = inside & visible
        # the whole head, not only its front: neighbours of the box that face sideways
        # count half, so the transition to the multiview texture also stays sharp
        w[focus] += focus_boost
        w[inside & ~visible] += focus_boost * 0.5
        stats.update(focus_faces=int(focus.sum()), focus_box_view=[round(float(v), 3) for v in (xs[0], ys[0], xs[1], ys[1])])
    return w, stats


def unwrap(xatlas, V, F, tex_size: int, weights=None):
    """(vmap, faces, uvs, stats). Two passes when `weights` is given: charts from the
    geometry, then each chart scaled by sqrt(mean weight) and the UV mesh repacked."""
    pack = _pack_options(xatlas, tex_size)
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.asarray(V, np.float32), np.asarray(F, np.uint32))
    atlas.generate(pack_options=pack)
    vmap, faces, uvs = atlas[0]
    stats = {"utilization": round(float(atlas.utilization[0]) if hasattr(atlas.utilization, "__len__") else float(atlas.utilization), 3)}
    if weights is None or np.allclose(weights, weights[0]):
        return vmap, faces, uvs, stats

    labels = _charts(faces, len(uvs))
    n = labels.max() + 1
    uv3 = np.concatenate([uvs[faces], np.zeros((len(faces), 3, 1))], -1)
    area = np.abs(np.cross(uv3[:, 1] - uv3[:, 0], uv3[:, 2] - uv3[:, 0])[:, 2]) / 2 + 1e-12
    wsum = np.bincount(labels, weights=weights * area, minlength=n)
    asum = np.bincount(labels, weights=area, minlength=n)
    scale = np.sqrt(wsum / np.maximum(asum, 1e-12))  # per chart
    # every UV vertex belongs to exactly one chart
    vchart = np.zeros(len(uvs), np.int64)
    vchart[faces.reshape(-1)] = np.repeat(labels, 3)
    cen = np.zeros((n, 2))
    np.add.at(cen, vchart, uvs)
    cen /= np.maximum(np.bincount(vchart, minlength=n), 1)[:, None]
    uvs_scaled = (uvs - cen[vchart]) * scale[vchart, None] + cen[vchart]

    atlas2 = xatlas.Atlas()
    atlas2.add_uv_mesh(uvs_scaled.astype(np.float32), faces.astype(np.uint32))
    atlas2.generate(pack_options=pack)
    vmap2, faces2, uvs2 = atlas2[0]
    stats.update(charts=int(n), utilization=round(float(np.mean(atlas2.utilization)), 3),
                 scale_max=round(float(scale.max()), 2))
    return vmap[vmap2], faces2, uvs2, stats


def _charts(faces, nverts: int) -> np.ndarray:
    """Chart id per face: faces sharing a UV vertex are in the same chart."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nf = len(faces)
    rows = np.repeat(np.arange(nf), 3)
    g = coo_matrix((np.ones(nf * 3), (rows, faces.reshape(-1))), shape=(nf, nverts)).tocsr()
    _, labels = connected_components(g @ g.T, directed=False)
    return labels


def _pack_options(xatlas, tex_size: int):
    opts = xatlas.PackOptions()
    for name, value in (("resolution", tex_size), ("padding", 4), ("bilinear", True)):
        if hasattr(opts, name):
            setattr(opts, name, value)
    return opts
