"""The front of a Pixal3D model painted with the picture itself.

Pixal3D builds the object pixel-aligned: its box and camera are known, so every texel the camera sees
can take its colour straight from the input picture. Its own colours drift from the picture and small
face features come out wrong. The rest of the texture is pulled towards the picture's palette with a
colour correction learned on the texels both of them cover.

numpy and PIL only at import time; torch, nvdiffrast and OpenCV are loaded when projecting.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

VIEW = 1536  # side of the camera view the projection is worked out in
PHOTO_MAX = 2048
MIN_IOU = 0.85  # silhouette overlap below this: the model is not where the picture says, leave it alone
MIN_SEEN = 2000  # texels needed to learn a colour correction
MAX_SHIFT = 0.3  # largest change the correction may make to a channel (0..1)


def square_crop(picture: Image.Image) -> Image.Image:
    """The framing of Pixal3D's preprocess_image, cut from the original pixels (it shrinks to 1024 first)."""
    rgba = picture.convert("RGBA")
    k = min(1.0, 1024 / max(rgba.size))
    small = rgba.resize((int(rgba.width * k), int(rgba.height * k)), Image.Resampling.LANCZOS) if k < 1 else rgba
    ys, xs = np.nonzero(np.asarray(small)[:, :, 3] > 0.8 * 255)
    if not len(xs):
        raise ValueError("a imagem não tem nenhuma parte opaca")
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    size = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.1)
    box = [int(round(v)) for v in (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)]
    crop = rgba.crop(tuple(int(round(v / k)) for v in box))
    side = min(max(crop.size), PHOTO_MAX)
    return crop if crop.size == (side, side) else crop.resize((side, side), Image.Resampling.LANCZOS)


def _features(c: np.ndarray) -> np.ndarray:
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return np.stack([np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, r * b, g * b], 1)


def fit_color(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """A smooth (quadratic) colour map source -> target, pulled towards "no change", ignoring the worst 20%
    (texels where the two simply show different things)."""
    x, y = _features(source.astype(np.float64)), target.astype(np.float64)
    identity = np.zeros((10, 3))
    identity[1:4] = np.eye(3)
    keep = np.ones(len(x), bool)
    for _ in range(4):
        a, b = x[keep], y[keep]
        lam = 1e-3 * len(a) / 100
        coef = np.linalg.solve(a.T @ a + lam * np.eye(10), a.T @ b + lam * identity)
        error = np.linalg.norm(x @ coef - y, axis=1)
        keep = error <= np.percentile(error, 80)
    return coef


def apply_color(colors: np.ndarray, coef: np.ndarray) -> np.ndarray:
    shift = np.clip(_features(colors) @ coef - colors, -MAX_SHIFT, MAX_SHIFT)
    return np.clip(colors + shift, 0, 1)


def smooth_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted normals, welded by position so texture seams do not split them."""
    _, weld = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    face = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    total = np.zeros((weld.max() + 1, 3))
    for i in range(3):
        np.add.at(total, weld[faces[:, i]], face)
    normals = total[weld]
    return normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)


def project(vertices, faces, uv, albedo: np.ndarray, photo: Image.Image, fov: float, distance: float):
    """vertices in Pixal3D's box frame (camera on +Z at `distance`, +Y up), uv in trimesh convention,
    albedo H x W x 3 in 0..1. Returns (new albedo, {"applied", "iou", "seen"})."""
    import cv2
    import nvdiffrast.torch as dr
    import torch

    dev = "cuda"
    ctx = dr.RasterizeCudaContext()
    vertices = np.asarray(vertices, np.float64)
    faces_np = np.asarray(faces, np.int64)
    tri = torch.from_numpy(faces_np.astype(np.int32)).to(dev)
    points = torch.from_numpy(vertices.astype(np.float32)).to(dev)
    shot = torch.from_numpy(np.asarray(photo.convert("RGBA").resize((VIEW, VIEW), Image.Resampling.LANCZOS),
                                       np.float32) / 255).to(dev)
    focal = 0.5 / math.tan(fov / 2)  # in picture widths

    def on_picture(p):
        depth = distance - p[..., 2]
        return 0.5 + focal * p[..., 0] / depth, 0.5 - focal * p[..., 1] / depth, depth

    # the model as the camera sees it
    u, v, depth = on_picture(points)
    z = (depth - (distance - 1.0)) - 1.0  # -1..1 over the box
    clip = torch.stack([(2 * u - 1) * depth, (2 * v - 1) * depth, z * depth, depth], -1)[None].contiguous()
    rast, _ = dr.rasterize(ctx, clip, tri, (VIEW, VIEW))
    mask = rast[0, :, :, 3] > 0
    zbuf = dr.interpolate(depth[None, :, None].contiguous(), rast, tri)[0][0, :, :, 0]
    zbuf = torch.where(mask, zbuf, torch.full_like(zbuf, distance + 1))

    silhouette, opaque = mask.cpu().numpy(), shot[:, :, 3].cpu().numpy() > 0.5
    iou = float((silhouette & opaque).sum() / max((silhouette | opaque).sum(), 1))
    if iou < MIN_IOU:
        return albedo, {"applied": False, "iou": iou, "seen": 0.0}

    # every texel: where it is in space and where that lands on the picture
    h, w = albedo.shape[:2]
    coords = torch.from_numpy(np.stack([uv[:, 0], 1 - uv[:, 1]], -1).astype(np.float32)).to(dev)  # row 0 = top
    flat = torch.cat([coords * 2 - 1, torch.zeros_like(coords[:, :1]), torch.ones_like(coords[:, :1])], -1)[None]
    rast, _ = dr.rasterize(ctx, flat.contiguous(), tri, (h, w))
    covered = rast[0, :, :, 3] > 0
    position = dr.interpolate(points[None].contiguous(), rast, tri)[0][0]
    normals = torch.from_numpy(smooth_normals(vertices, faces_np).astype(np.float32)).to(dev)
    normal = torch.nn.functional.normalize(dr.interpolate(normals[None].contiguous(), rast, tri)[0][0], dim=-1)
    eye = torch.tensor([0.0, 0.0, distance], device=dev)
    facing = (normal * torch.nn.functional.normalize(eye - position, dim=-1)).sum(-1)
    u, v, depth = on_picture(position)
    grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)[None]

    def sample(image, mode="bilinear"):
        out = torch.nn.functional.grid_sample(image.permute(2, 0, 1)[None], grid, mode=mode, align_corners=False)
        return out[0].permute(1, 2, 0)

    # how much each picture pixel can be trusted: inside both outlines, away from edges and depth steps
    zmap = zbuf.cpu().numpy().astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    step = ((cv2.dilate(zmap, kernel) - cv2.erode(zmap, kernel)) > 0.02).astype(np.uint8)
    inside = cv2.erode((silhouette & opaque).astype(np.uint8), np.ones((7, 7), np.uint8))
    trust = inside.astype(np.float32) * (1 - cv2.dilate(step, np.ones((5, 5), np.uint8)))
    trust = cv2.GaussianBlur(trust, (0, 0), 3.0) * inside

    visible = (depth - sample(zbuf[:, :, None], "nearest")[:, :, 0]) < 0.006
    t = ((facing - 0.25) / 0.45).clamp(0, 1)  # fades out on surfaces seen at a grazing angle
    weight = t * t * (3 - 2 * t) * visible * covered * sample(torch.from_numpy(trust).to(dev)[:, :, None])[:, :, 0]

    has = covered.cpu().numpy()
    weight = weight.cpu().numpy().astype(np.float32)
    soft = cv2.GaussianBlur(weight, (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(has.astype(np.float32), (0, 0), 1.5), 1e-4)
    weight = np.minimum(weight, soft) * has
    picture = sample(shot[:, :, :3]).cpu().numpy()

    base = albedo.astype(np.float32).copy()
    seen = weight > 0.8
    if seen.sum() >= MIN_SEEN:
        coef = fit_color(albedo[seen], picture[seen])
        base[has] = apply_color(albedo[has], coef)
    share = weight[has][:, None]
    base[has] = base[has] * (1 - share) + picture[has] * share

    # bleed the new colours into the gutter around each UV island
    filled = has.copy()
    for _ in range(12):
        total = cv2.blur(base * filled[:, :, None].astype(np.float32), (3, 3))
        count = cv2.blur(filled.astype(np.float32), (3, 3))
        new = ~filled & (count > 1e-3)
        base[new] = total[new] / count[new][:, None]
        filled |= new
    base[~filled] = albedo[~filled]
    return np.clip(base, 0, 1), {"applied": True, "iou": iou, "seen": float(seen.sum() / max(has.sum(), 1))}


def apply_to_mesh(mesh, front: dict) -> dict:
    """Repaint a textured trimesh that is still in Pixal3D's box frame. `front` is what pixal3d_gen saved."""
    material = mesh.visual.material
    texture = material.baseColorTexture
    rgba = np.asarray(texture.convert("RGBA"), np.float32) / 255
    photo = Image.fromarray(np.asarray(front["photo"], np.uint8), "RGBA")
    color, info = project(mesh.vertices, mesh.faces, np.asarray(mesh.visual.uv), rgba[:, :, :3], photo,
                          float(front["fov"]), float(front["distance"]))
    if info["applied"]:
        out = (np.dstack([color, rgba[:, :, 3]]) * 255 + 0.5).astype(np.uint8)
        material.baseColorTexture = Image.fromarray(out, "RGBA").convert(texture.mode)
    return info
