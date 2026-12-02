"""Pure-PyTorch drop-in for Hunyuan3D's `custom_rasterizer` CUDA extension.

The original needs nvcc to build; this machine has none. Same API and conventions as
rasterizer.cpp / rasterizer_gpu.cu:

  rasterize(pos[1,N,4] clip-space, tri[F,3], (H, W)) -> (findices[H,W] int32, bary[H,W,3])
    findices is 1-based (0 = background); bary is perspective-correct.
  interpolate(attr[1,N,C], findices, bary, tri) -> [1,H,W,C]

Algorithm: enumerate each face's pixel bounding box in chunks, test pixel centers with
edge functions, and resolve visibility with an int64 (depth << 31 | face) `amin` scatter,
exactly the z-token trick the CUDA kernel uses. Fully vectorized; a 2048^2 view of a
50k-triangle mesh takes tens of milliseconds on an RTX 4060.
"""

from __future__ import annotations

import torch

_FACE_BITS = 31
_BG = torch.iinfo(torch.int64).max
_CHUNK = 1 << 22  # candidate pixels per pass (~200 MB of temporaries)


def _screen(pos: torch.Tensor, H: int, W: int):
    v = pos.float()
    w = v[:, 3]
    sx = (v[:, 0] / w * 0.5 + 0.5) * (W - 1) + 0.5
    sy = (v[:, 1] / w * 0.5 + 0.5) * (H - 1) + 0.5
    sz = v[:, 2] / w * 0.49999 + 0.5
    return sx, sy, sz, w


def _edge_bary(x0, y0, x1, y1, x2, y2, cx, cy):
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    inv = 1.0 / area
    b0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv
    b1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv
    return b0, b1, 1.0 - b0 - b1


@torch.no_grad()
def rasterize(pos, tri, resolution, clamp_depth=None, use_depth_prior=0):
    H, W = int(resolution[0]), int(resolution[1])
    device = pos.device
    sx, sy, sz, w = _screen(pos[0], H, W)
    tri = tri.long()
    fx, fy, fz = sx[tri], sy[tri], sz[tri]  # [F,3]

    # pixel p is a candidate when its center p+0.5 lies inside the face's bbox
    x0 = torch.ceil(fx.min(1).values - 0.5).clamp_(0, W).long()
    x1 = torch.floor(fx.max(1).values - 0.5).clamp_(-1, W - 1).long()
    y0 = torch.ceil(fy.min(1).values - 0.5).clamp_(0, H).long()
    y1 = torch.floor(fy.max(1).values - 0.5).clamp_(-1, H - 1).long()
    nx = (x1 - x0 + 1).clamp_(min=0)
    ny = (y1 - y0 + 1).clamp_(min=0)
    valid = (w[tri] > 0).all(1) & torch.isfinite(fx).all(1) & torch.isfinite(fy).all(1)
    count = torch.where(valid, nx * ny, torch.zeros_like(nx))

    zbuf = torch.full((H * W,), _BG, dtype=torch.int64, device=device)
    faces = torch.nonzero(count, as_tuple=True)[0]
    if faces.numel():
        csum = torch.cumsum(count[faces], 0).cpu()
        start, total, done = 0, int(csum[-1]), 0
        while done < total:
            end = int(torch.searchsorted(csum, done + _CHUNK, right=True))
            end = max(end, start + 1)
            _raster_chunk(faces[start:end], count, x0, y0, nx, fx, fy, fz, zbuf, W, device)
            done = int(csum[end - 1])
            start = end

    covered = zbuf != _BG
    fid = torch.where(covered, zbuf & ((1 << _FACE_BITS) - 1), torch.zeros_like(zbuf))
    findices = fid.view(H, W).to(torch.int32)

    # perspective-correct barycentrics of the winning face at each pixel center
    bary = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    pix = torch.nonzero(covered, as_tuple=True)[0]
    if pix.numel():
        f = fid[pix] - 1
        cx = (pix % W).float() + 0.5
        cy = (pix // W).float() + 0.5
        b0, b1, b2 = _edge_bary(fx[f, 0], fy[f, 0], fx[f, 1], fy[f, 1], fx[f, 2], fy[f, 2], cx, cy)
        wf = w[tri[f]]
        b = torch.stack((b0 / wf[:, 0], b1 / wf[:, 1], b2 / wf[:, 2]), 1)
        bary[pix] = b / b.sum(1, keepdim=True)
    return findices, bary.view(H, W, 3)


def _raster_chunk(faces, count, x0, y0, nx, fx, fy, fz, zbuf, W, device):
    c = count[faces]
    fid = torch.repeat_interleave(faces, c)
    starts = torch.cumsum(c, 0) - c
    local = torch.arange(fid.numel(), device=device) - torch.repeat_interleave(starts, c)
    n = nx[fid]
    px = x0[fid] + local % n
    py = y0[fid] + local // n
    cx = px.float() + 0.5
    cy = py.float() + 0.5
    X, Y, Z = fx[fid], fy[fid], fz[fid]
    b0, b1, b2 = _edge_bary(X[:, 0], Y[:, 0], X[:, 1], Y[:, 1], X[:, 2], Y[:, 2], cx, cy)
    inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0) & torch.isfinite(b0)
    if not bool(inside.any()):
        return
    depth = (b0 * Z[:, 0] + b1 * Z[:, 1] + b2 * Z[:, 2])[inside]
    token = (depth * (1 << 18)).long() * (1 << _FACE_BITS) + (fid[inside] + 1)
    zbuf.scatter_reduce_(0, (py * W + px)[inside], token, reduce="amin")


def interpolate(col, findices, barycentric, tri):
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
