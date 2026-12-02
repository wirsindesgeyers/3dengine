"""Texture-space helpers: hole filling, tangent frames, high->low normal map bake."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def pull_push(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fill texels where `mask` is False from their known neighbourhood at growing scales.

    img [H,W,C] float, mask [H,W] bool. Known texels are kept exactly. This is the
    classic pull-push (mip pyramid) fill: milliseconds on the GPU, where cv2.inpaint on a
    2048^2 atlas with ~40% empty texels takes tens of seconds.
    """
    c = (img * mask[..., None]).permute(2, 0, 1)[None].float()
    w = mask[None, None].float()
    pyramid = [(c, w)]
    while min(c.shape[-2:]) > 1:
        c = F.avg_pool2d(c, 2, ceil_mode=True)
        w = F.avg_pool2d(w, 2, ceil_mode=True)
        pyramid.append((c, w))
    c, w = pyramid[-1]
    filled = c / w.clamp(min=1e-8)
    for c, w in reversed(pyramid[:-1]):
        up = F.interpolate(filled, size=c.shape[-2:], mode="bilinear", align_corners=False)
        filled = torch.where(w > 0, c / w.clamp(min=1e-8), up)
    return filled[0].permute(1, 2, 0)


@torch.no_grad()
def uv_coverage(raster, uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """[size,size] bool: texels whose center falls inside some UV triangle (same layout as the baked maps)."""
    t = torch.from_numpy(uv.astype(np.float32)).cuda()
    one = torch.ones_like(t[:, :1])
    pos = torch.cat([t[:, :1] * 2 - 1, (1 - t[:, 1:2]) * 2 - 1, one * 0, one], 1)[None]
    findices, _ = raster.rasterize(pos, torch.from_numpy(faces.astype(np.int32)).cuda(), (size, size))
    return (findices > 0).cpu().numpy()


def extend_charts(img: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Fill every texel outside the UV charts with its nearest texel inside one (bake "margin: extend").

    Bilinear filtering and mipmaps read a few texels past each chart's border. Pull-push
    fills that gutter with an average of whatever is near in UV space, which is often another
    chart (a white cheek next to a black eye socket) and shows on the model as thin bright or
    dark lines along the UV seams. Copying the chart's own border outwards removes them.
    """
    from scipy.ndimage import distance_transform_edt

    if covered.all() or not covered.any():
        return img
    _, (iy, ix) = distance_transform_edt(~covered, return_indices=True)
    return img[iy, ix]


def vertex_tangents(V: np.ndarray, Fc: np.ndarray, UV: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Per-vertex tangent frame (xyz + handedness w) from UVs, orthogonal to N. [V,4]."""
    v0, v1, v2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    w0, w1, w2 = UV[Fc[:, 0]], UV[Fc[:, 1]], UV[Fc[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    d1, d2 = w1 - w0, w2 - w0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1, det), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    T = np.zeros_like(V)
    B = np.zeros_like(V)
    for k in range(3):
        np.add.at(T, Fc[:, k], t)
        np.add.at(B, Fc[:, k], b)
    T -= N * np.sum(N * T, 1, keepdims=True)
    length = np.linalg.norm(T, axis=1, keepdims=True)
    fallback = np.cross(N, np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    T = np.where(length > 1e-12, T / np.maximum(length, 1e-12), fallback / np.linalg.norm(fallback, axis=1, keepdims=True))
    w = np.where(np.sum(np.cross(N, T) * B, 1) < 0, -1.0, 1.0)
    return np.concatenate([T, w[:, None]], 1).astype(np.float32)


@torch.no_grad()
def bake_normal_map(
    raster,
    low_v: np.ndarray,
    low_f: np.ndarray,
    low_uv: np.ndarray,
    low_n: np.ndarray,
    high_v: np.ndarray,
    high_n: np.ndarray,
    size: int,
    k: int = 4,
) -> tuple[np.ndarray, dict]:
    """Tangent-space (OpenGL, +Y) normal map of the dense mesh, on the low mesh's UVs.

    For every covered texel: position/normal/tangent of the low surface, then the
    k nearest dense-mesh vertices, weighted by distance and by agreement with the low
    normal (so the opposite side of a thin part never bleeds through).
    """
    from scipy.spatial import cKDTree

    dev = "cuda"
    tan = vertex_tangents(low_v.astype(np.float64), low_f, low_uv.astype(np.float64), low_n.astype(np.float64))
    uv = torch.from_numpy(low_uv.astype(np.float32)).to(dev)
    one = torch.ones_like(uv[:, :1])
    pos = torch.cat([uv[:, :1] * 2 - 1, (1 - uv[:, 1:2]) * 2 - 1, one * 0, one], 1)[None]
    tri = torch.from_numpy(low_f.astype(np.int32)).to(dev)
    findices, bary = raster.rasterize(pos, tri, (size, size))
    covered = findices > 0
    attrs = torch.from_numpy(np.concatenate([low_v, low_n, tan], 1).astype(np.float32)).to(dev)[None]
    texel = raster.interpolate(attrs, findices, bary, tri)[0][covered].cpu().numpy()
    P, Nl, Tl, Wl = texel[:, :3], texel[:, 3:6], texel[:, 6:9], texel[:, 9]
    Nl /= np.linalg.norm(Nl, axis=1, keepdims=True).clip(1e-8)
    Tl -= Nl * np.sum(Nl * Tl, 1, keepdims=True)
    Tl /= np.linalg.norm(Tl, axis=1, keepdims=True).clip(1e-8)
    Bl = np.cross(Nl, Tl) * np.where(Wl < 0, -1.0, 1.0)[:, None]

    tree = cKDTree(high_v)
    high_n = high_n.astype(np.float32)
    scale = float(np.ptp(low_v, axis=0).max())
    probe = slice(0, len(P), max(1, len(P) // 4096))  # dense mesh wound the other way round?
    _, pidx = tree.query(P[probe], k=1, workers=-1)
    flipped = float(np.median(np.sum(high_n[pidx] * Nl[probe], 1))) < 0
    if flipped:
        high_n = -high_n

    n = np.empty_like(Nl)
    step = 1 << 19  # bounded temporaries: ~60 MB per chunk instead of ~1 GB for a 2K atlas
    for s in range(0, len(P), step):
        e = min(s + step, len(P))
        dist, idx = tree.query(P[s:e], k=k, workers=-1)
        nh = high_n[idx]  # [m,k,3]
        agree = np.einsum("mkc,mc->mk", nh, Nl[s:e])
        weight = (np.clip(agree, 0, 1) ** 2 / (dist + 1e-4 * scale)).astype(np.float32)
        acc = np.einsum("mk,mkc->mc", weight, nh)
        acc = np.where(weight.sum(1, keepdims=True) > 1e-12, acc, Nl[s:e])
        n[s:e] = acc / np.linalg.norm(acc, axis=1, keepdims=True).clip(1e-8)

    ts = np.stack([np.sum(n * Tl, 1), np.sum(n * Bl, 1), np.sum(n * Nl, 1)], 1)
    ts[:, 2] = np.maximum(ts[:, 2], 0.05)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)

    out = torch.zeros((size, size, 3), device=dev)
    out[covered] = torch.from_numpy(ts * 0.5 + 0.5).to(dev).float()
    out = pull_push(out, covered)
    stats = {
        "texels": int(covered.sum()),
        "coverage": round(float(covered.float().mean()), 3),
        "mean_deviation_deg": round(float(np.degrees(np.arccos(np.clip(ts[:, 2], -1, 1))).mean()), 2),
        "flipped_highpoly": flipped,
    }
    return (out.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8), stats
