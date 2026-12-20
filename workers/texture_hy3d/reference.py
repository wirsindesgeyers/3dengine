"""Reference projection: paint the original image straight onto the front of the mesh.

Hunyuan3D-Paint sees the reference at 512 px (delight and the multiview UNet both work at
512), so small, important details such as a face come out blurry. The shape stage built
the mesh so that its front view (azim 0, elev 0) matches the reference. This module:

  1. rebuilds a full-resolution "delit" reference: the 512 delight output gives the
     low frequencies (lighting removed) and the original image gives the detail;
  2. aligns it to the mesh's front silhouette (bbox fit + IoU grid search over scale and
     offset, flips checked as a safety net);
  3. back-projects it with the renderer's own visibility/grazing-angle logic and blends it
     over the multiview texture, weighted by facing angle and reference alpha.

Everything runs on the GPU in well under a second at 2048^2.
"""

from __future__ import annotations

import numpy as np


def hires_reference(orig_rgba, delit_rgb=None):
    """float32 [S,S,4] in 0..1, premultiplied alpha. `orig_rgba` is the recentered square RGBA image; `delit_rgb`
    the 512 px delight output for that same image (None = use the original colors)."""
    import cv2

    orig = np.asarray(orig_rgba.convert("RGBA"), np.float32) / 255.0
    S = orig.shape[0]
    rgb, alpha = orig[..., :3], orig[..., 3:]
    if delit_rgb is not None:
        delit = np.asarray(delit_rgb.convert("RGB").resize((S, S), resample=3), np.float32) / 255.0
        # high-pass of the original = original - its own 512 px round trip
        lo = cv2.resize(cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_CUBIC)
        rgb = np.clip(delit + (rgb - lo), 0.0, 1.0)
    # keep background fringes out: erode alpha a few px and zero color outside
    k = max(3, S // 512 * 2 + 1)
    a = cv2.erode((alpha[..., 0] > 0.5).astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), max(1.0, k / 3))[..., None]
    return np.concatenate([rgb * a, a], axis=-1).astype(np.float32)  # premultiplied


def front_mask(render, R: int, azim: float = 0, elev: float = 0):
    """Silhouette of the mesh from the front camera (or `azim`, 180 = back; `elev` above/below),
    in view-image convention: bool [R,R]."""
    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    return rast[0, ..., 3] > 0


def _bbox(mask):
    """Normalized (-1..1, align_corners=False) center and size of a [H,W] mask."""
    import torch

    H, W = mask.shape
    ys = torch.nonzero(mask.any(1)).flatten()
    xs = torch.nonzero(mask.any(0)).flatten()
    x0, x1, y0, y1 = xs[0].item(), xs[-1].item() + 1, ys[0].item(), ys[-1].item() + 1
    to_n = lambda v, n: v / n * 2 - 1  # noqa: E731
    cx, cy = (to_n(x0, W) + to_n(x1, W)) / 2, (to_n(y0, H) + to_n(y1, H)) / 2
    return np.array([cx, cy]), np.array([to_n(x1, W) - to_n(x0, W), to_n(y1, H) - to_n(y0, H)])


def _theta(c_m, c_r, k, flip):
    """affine_grid matrix mapping view coords -> reference coords for x_v = c_m + (x_r - c_r) * k
    (with the reference optionally mirrored about its own center first)."""
    fx, fy = flip
    return [[fx / k, 0.0, c_r[0] - fx * c_m[0] / k], [0.0, fy / k, c_r[1] - fy * c_m[1] / k]]


def align(ref, mask, ctx_log=None):
    """Find the similarity transform that best lays `ref` [S,S,4] over the view mask [R,R].
    Returns (theta 2x3, stats)."""
    import torch
    import torch.nn.functional as F

    dev = mask.device
    n = 256
    m_small = F.interpolate(mask[None, None].float(), size=(n, n), mode="area")[0, 0] > 0.5
    a_full = torch.from_numpy(ref[..., 3]).to(dev)
    a_small = F.interpolate(a_full[None, None], size=(n, n), mode="area")[0, 0]

    c_m, s_m = _bbox(m_small)
    c_r, s_r = _bbox(a_small > 0.5)
    # height is the reliable dimension (thin limbs and accessories change the width most)
    k0 = float(s_m[1] / max(s_r[1], 1e-6))

    def iou(cands):
        thetas = torch.tensor([_theta(c, c_r, k, f) for c, k, f in cands], dtype=torch.float32, device=dev)
        grid = F.affine_grid(thetas, (len(cands), 1, n, n), align_corners=False)
        warped = F.grid_sample(a_small[None, None].expand(len(cands), 1, n, n), grid, align_corners=False)[:, 0] > 0.5
        inter = (warped & m_small).flatten(1).sum(1).float()
        union = (warped | m_small).flatten(1).sum(1).float().clamp(min=1)
        return inter / union

    def search(center, k, flip, span_s, span_t, steps=9):
        cands = [
            (center + np.array([dx, dy]), k * s, flip)
            for s in np.linspace(1 - span_s, 1 + span_s, steps)
            for dx in np.linspace(-span_t, span_t, steps)
            for dy in np.linspace(-span_t, span_t, steps)
        ]
        scores = torch.cat([iou(cands[i : i + 243]) for i in range(0, len(cands), 243)])
        i = int(scores.argmax())
        return cands[i], float(scores[i])

    results = {}
    for flip in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)):
        (c, k, f), _ = search(c_m, k0, flip, 0.06, 0.06)
        (c, k, f), score = search(c, k, f, 0.03, 0.015)
        results[flip] = (c, k, score)
    best = max(results, key=lambda f: results[f][2])
    if results[best][2] - results[(1.0, 1.0)][2] < 0.05:  # identity unless a flip is clearly better
        best = (1.0, 1.0)
    c, k, score = results[best]
    stats = {
        "iou": round(score, 3),
        "scale": round(float(k), 4),
        "flip": [int(best[0]), int(best[1])],
        "iou_flips": {f"{int(f[0])},{int(f[1])}": round(v[2], 3) for f, v in results.items()},
    }
    return _theta(c, c_r, k, best), stats


# cameras a picture may have been taken from: product shots and photos are often 3/4 views
# from a little above, and the shape model still builds the object facing the front camera
SEARCH_AZIMS = tuple(range(-60, 61, 10))
SEARCH_ELEVS = (0, 15, 30)


def _quick_iou(ref_alpha_small, mask_small) -> float:
    """Silhouette IoU after only centering and scaling by height (no search): ranks cameras."""
    import torch
    import torch.nn.functional as F

    n = mask_small.shape[0]
    if not bool(mask_small.any()):
        return 0.0
    c_m, s_m = _bbox(mask_small)
    c_r, s_r = _bbox(ref_alpha_small > 0.5)
    k = float(s_m[1] / max(s_r[1], 1e-6))
    theta = torch.tensor([_theta(c_m, c_r, k, (1.0, 1.0))], dtype=torch.float32, device=mask_small.device)
    grid = F.affine_grid(theta, (1, 1, n, n), align_corners=False)
    warped = F.grid_sample(ref_alpha_small[None, None], grid, align_corners=False)[0, 0] > 0.5
    return float((warped & mask_small).sum()) / max(1, int((warped | mask_small).sum()))


def find_camera(render, ref, prefer_front: float = 0.01, top: int = 3) -> tuple[dict, list]:
    """The camera the picture was taken from. Each candidate view of the mesh is scored by how
    well its silhouette matches the picture's; the best few get the full alignment. The
    straight front wins unless another camera fits clearly better (`prefer_front`).
    Returns (best {"elev", "azim", "theta", "stats"}, every fully aligned candidate)."""
    import torch
    import torch.nn.functional as F

    n = 256
    probe = front_mask(render, n)
    a_small = F.interpolate(torch.from_numpy(ref[..., 3]).to(probe.device)[None, None], size=(n, n), mode="area")[0, 0]
    quick = []
    for elev in SEARCH_ELEVS:
        for azim in SEARCH_AZIMS:
            quick.append((_quick_iou(a_small, front_mask(render, n, azim, elev)), elev, azim))
    quick.sort(reverse=True)
    picks = [(0, 0)] + [(e, a) for _, e, a in quick[:top] if (e, a) != (0, 0)]
    full = []
    for elev, azim in picks:
        theta, stats = align(ref, front_mask(render, 1024, azim, elev))
        full.append({"elev": elev, "azim": azim, "theta": theta, "stats": stats})
    front = full[0]

    def score(c: dict) -> float:
        # a fit that needs the picture mirrored is usually the mirror camera's fit: prefer the plain one
        return c["stats"]["iou"] - (0.03 if c["stats"]["flip"] != [1, 1] else 0.0)

    best = max(full, key=score)
    if score(best) - score(front) < prefer_front:
        best = front
    return best, full


def mirror_of(best: dict, full: list, render, ref, tie: float = 0.02) -> dict | None:
    """The camera on the mirrored side when its silhouette fits about as well: a box looks the
    same from 30 degrees left and right, and only the colors can tell the two apart."""
    if best["azim"] == 0:
        return None
    c = next((c for c in full if c["elev"] == best["elev"] and c["azim"] == -best["azim"]), None)
    if c is None:
        theta, stats = align(ref, front_mask(render, 1024, -best["azim"], best["elev"]))
        c = {"elev": best["elev"], "azim": -best["azim"], "theta": theta, "stats": stats}
        full.append(c)
    # a fit that needs the picture mirrored is the same view seen in a mirror, not the other side
    if c["stats"]["flip"] != best["stats"]["flip"]:
        return None
    return c if best["stats"]["iou"] - c["stats"]["iou"] < tie else None


def appearance(render, texture, view, azim: float, elev: float, R: int = 256) -> float:
    """Gray-level correlation between the textured mesh seen from a camera and the picture
    laid into that camera's frame: tells which of two look-alike cameras matches the colors."""
    import torch.nn.functional as F

    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    uv, _ = render.raster_interpolate(render.vtx_uv[None], rast, render.uv_idx)
    vis = rast[0, ..., 3] > 0
    col = F.grid_sample(texture.permute(2, 0, 1)[None].float(), (uv[0, ..., :2] * 2 - 1)[None], mode="bilinear",
                        align_corners=False)[0].permute(1, 2, 0)
    ref = F.interpolate(view[..., :4].permute(2, 0, 1)[None], size=(R, R), mode="area")[0].permute(1, 2, 0)
    both = (vis & (ref[..., 3] > 0.5)).cpu().numpy()
    if both.sum() < 100:
        return 0.0
    g1 = col[..., :3].clamp(0, 1).mean(-1).cpu().numpy()[both]
    g2 = (ref[..., :3] / ref[..., 3:4].clamp(min=1e-4)).clamp(0, 1).mean(-1).cpu().numpy()[both]
    return float(np.nan_to_num(np.corrcoef(g1, g2)[0, 1]))


def highlight_mask(orig_rgba, delit_rgb):
    """Where the picture shows light bouncing off the surface (glints, reflections on glass and
    chrome) instead of the surface's own color: float32 [S,S] in 0..1. The projection leaves
    those pixels to the multiview texture, which was painted from the de-lit image.

    A glint is nearly white and much brighter than the de-lit color at the same spot. The
    delight model works at 512 px, so the test runs at that scale: thin bright strokes (the
    letters on a key, a label) blur away there instead of looking like light."""
    import cv2

    orig = np.asarray(orig_rgba.convert("RGBA"), np.float32) / 255.0
    S = orig.shape[0]
    lo = cv2.resize(orig[..., :3], (512, 512), interpolation=cv2.INTER_AREA)
    delit = np.asarray(delit_rgb.convert("RGB").resize((512, 512), resample=3), np.float32) / 255.0
    to_luma = np.array([0.299, 0.587, 0.114], np.float32)
    luma = lo @ to_luma

    def ramp(x, a, b):
        return np.clip((x - a) / (b - a), 0, 1)

    # measured: glints on glass/chrome have saturation ~0.00-0.03; a pale green display ~0.05-0.1
    white = ramp(0.06 - (lo.max(-1) - lo.min(-1)), 0.0, 0.03) * ramp(luma, 0.5, 0.7)
    mask = ramp(luma - delit @ to_luma, 0.12, 0.28) * white
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    mask = cv2.GaussianBlur(cv2.resize(mask, (S, S), interpolation=cv2.INTER_LINEAR), (0, 0), max(1.0, S / 1024))
    return (np.clip(mask, 0, 1) * (orig[..., 3] > 0.5)).astype(np.float32)


def warp_affine(ref, theta, R: int, device):
    """The reference laid into the front view frame by the similarity transform: [R,R,4]."""
    import torch
    import torch.nn.functional as F

    src = torch.from_numpy(ref).to(device).permute(2, 0, 1)[None]
    grid = F.affine_grid(torch.tensor([theta], dtype=torch.float32, device=device), (1, 4, R, R), align_corners=False)
    return F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)


def render_guide(render, texture, azim: float = 0, elev: float = 0, R: int = 512):
    """Render `texture` [T,T,3] from camera `(azim, elev)` onto pure white as a PIL RGB guide
    for `refine_flow` when the matched camera is oblique (3/4 or elevated)."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    uv, _ = render.raster_interpolate(render.vtx_uv[None], rast, render.uv_idx)
    vis = rast[0, ..., 3:4] > 0
    grid = (uv[0, ..., :2] * 2 - 1)[None]
    col = F.grid_sample(texture.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    img = torch.where(vis, col.clamp(0, 1), torch.ones_like(col))
    return Image.fromarray((img.detach().cpu().numpy() * 255 + 0.5).astype(np.uint8), mode="RGB")


def refine_flow(view, guide, mask, work: int = 512, smooth: float = 0.03, good_iou: float = 0.93):
    """Non-rigid correction. `guide` is the multiview model's own front view (PIL, any size),
    which was generated on the mesh's geometry and so sits exactly on its silhouette; dense
    optical flow from it to the affinely aligned reference tells where every part of the
    picture has to move (fatter limbs, a head a bit lower, ...).
    view [R,R,4] premultiplied, mask [R,R] bool. Returns (warped view, stats).

    The flow also follows the guide's interior, and the guide is the multiview model's
    guess: when it put the face on the back (flat cartoon art does that) the flow drags the
    real eyes and mouth into a blank area and squashes them. So it only runs when the
    affine fit leaves the silhouette clearly off (IoU < `good_iou`), and the warp is kept
    only if it actually improves the silhouette."""
    import cv2
    import torch
    import torch.nn.functional as F

    def iou(a):
        a, b = a > 0.5, mask
        return float((a & b).sum()) / max(1, int((a | b).sum()))

    R = view.shape[0]
    before = iou(view[..., 3])
    if before >= good_iou:
        return view, {"iou_before": round(before, 3), "iou_after": round(before, 3), "skipped": "silhueta já encaixa"}
    m = F.interpolate(mask[None, None].float(), size=(work, work), mode="area")[0, 0].cpu().numpy()
    g = np.asarray(guide.convert("RGB").resize((work, work), resample=3), np.float32) / 255.0
    g = g * m[..., None] + (1 - m[..., None])  # the model paints its own background; force white
    v = F.interpolate(view.permute(2, 0, 1)[None], size=(work, work), mode="area")[0].permute(1, 2, 0).cpu().numpy()
    v = v[..., :3] + (1 - v[..., 3:4])  # composite over white, like the guide
    # flow on blurred gray images: only the large-scale layout should drive the warp, never
    # the fine detail the guide does not have (its face is the blurry part we are replacing)
    to8 = lambda x: (cv2.GaussianBlur(cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2GRAY), (0, 0), work / 256) * 255).astype(np.uint8)  # noqa: E731
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    flow = dis.calc(to8(g), to8(v), None)  # guide(x) ~ view(x + flow(x))
    flow = cv2.GaussianBlur(flow, (0, 0), work * smooth)  # rigid-ish locally: shapes move, they don't swirl
    mag = np.linalg.norm(flow, axis=-1)

    # apply at full resolution: grid_sample coordinates are normalized to [-1, 1]
    fl = torch.from_numpy(flow).to(view.device).permute(2, 0, 1)[None]
    fl = F.interpolate(fl, size=(R, R), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) * (2.0 / work)
    ys, xs = torch.meshgrid(
        torch.linspace(-1 + 1 / R, 1 - 1 / R, R, device=view.device),
        torch.linspace(-1 + 1 / R, 1 - 1 / R, R, device=view.device),
        indexing="ij",
    )
    grid = torch.stack([xs + fl[..., 0], ys + fl[..., 1]], -1)[None]
    warped = F.grid_sample(view.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    warped = warped[0].permute(1, 2, 0)

    after = iou(warped[..., 3])
    stats = {
        "iou_before": round(before, 3),
        "iou_after": round(after, 3),
        "flow_mean_px": round(float(mag[m > 0.5].mean()) * R / work, 1),
        "flow_max_px": round(float(np.percentile(mag[m > 0.5], 99)) * R / work, 1),
    }
    if after < before + 0.02:  # moved things around without fitting better: not worth the distortion
        stats.update(iou_after=round(before, 3), skipped="não melhorou o encaixe")
        return view, stats
    return warped, stats


def project(render, view, strength: float = 1.0, tiles: int = 2, angle_thres: float = 75.0,
            facing: tuple[float, float] = (0.26, 0.6), azim: float = 0, elev: float = 0):
    """Back-project an aligned front view [R,R,4] (premultiplied) through the front camera.

    The view is split into tiles x tiles crops, each rendered by an orthographic camera
    covering just that crop, so a 4096 view costs four 2048 passes instead of one huge one
    and the face of a full-body figure gets ~2x the pixels it would get in a single pass.
    `angle_thres`/`facing`: surfaces more oblique than angle_thres are skipped, and trust
    ramps from facing[0] to facing[1] (cosine of the view angle).
    Returns (rgb [T,T,3], weight [T,T,1]) on the GPU."""
    import torch

    from hy3dgen.texgen.differentiable_renderer.camera_utils import get_orthographic_projection_matrix

    R = view.shape[0]
    r = R // tiles
    half = render.ortho_scale * 0.5
    saved = render.camera_proj_mat, render.bake_unreliable_kernel_size, render.bake_angle_thres
    render.bake_angle_thres = angle_thres
    # The renderer drops a band around every depth discontinuity (17 px at 2048) because a
    # generated view is unreliable there. The reference is exact, and that band erased whole
    # features (an eye behind a strand of hair): keep only a thin safety margin.
    render.bake_unreliable_kernel_size = 2
    acc = cos_acc = cnt = None
    try:
        for i in range(tiles):  # image rows run with clip-space y
            for j in range(tiles):
                tile = view[i * r : (i + 1) * r, j * r : (j + 1) * r]
                if float(tile[..., 3].max()) < 0.05:
                    continue
                x0, x1 = -half + 2 * half * j / tiles, -half + 2 * half * (j + 1) / tiles
                y0, y1 = -half + 2 * half * i / tiles, -half + 2 * half * (i + 1) / tiles
                render.camera_proj_mat = get_orthographic_projection_matrix(left=x0, right=x1, bottom=y0, top=y1, near=0.1, far=100)
                try:
                    tex, cos_map, _ = render.back_project(tile.contiguous(), elev, azim)
                except RuntimeError:  # no mesh pixel in this tile (empty max() inside)
                    continue
                valid = (cos_map > 0).float()
                acc = tex * valid if acc is None else acc + tex * valid
                cos_acc = cos_map if cos_acc is None else cos_acc + cos_map
                cnt = valid if cnt is None else cnt + valid
    finally:
        render.camera_proj_mat, render.bake_unreliable_kernel_size, render.bake_angle_thres = saved
    if acc is None:
        T = render.texture_size
        z = torch.zeros(T + (1,), device=view.device)
        return torch.zeros(T + (3,), device=view.device), z
    tex = acc / cnt.clamp(min=1)
    cos_map = cos_acc / cnt.clamp(min=1)
    alpha = tex[..., 3:4]
    rgb = tex[..., :3] / alpha.clamp(min=1e-4)  # un-premultiply the bilinear splat at silhouette edges
    # full trust when facing the camera, fading out towards 75 deg (where the renderer stops)
    lo, hi = facing
    trust = ((cos_map - lo) / (hi - lo)).clamp(0, 1)
    weight = trust * ((alpha - 0.5) * 2).clamp(0, 1) * float(strength)
    return rgb.clamp(0, 1), weight


def gather(render, view, strength: float = 1.0, azim: float = 0, facing: tuple[float, float] = (0.26, 0.6),
           focus_box_view=None, focus_facing: tuple[float, float] = (0.035, 0.2), elev: float = 0):
    """Texel-driven projection: every texel of the atlas looks itself up in the aligned view.

    `project` goes the other way (it splats view pixels into the atlas) and drops the pixels
    next to every depth edge. On a face those edges are the rims of the eye sockets and the
    mouth, which is also where the UV seams run, so the texels along them keep the multiview's
    lighter guess and show as thin lines across the eyes. Here each texel gets its own 3D
    point, a depth test against the camera's depth map decides whether the camera sees it, and
    its color is sampled straight from the view: no gaps along seams or creases.
    Same camera, conventions and output as `project` ((rgb [T,T,3], weight [T,T,1]));
    `focus_box_view` (view coords -1..1, y down) gets the more permissive `focus_facing`."""
    import torch
    import torch.nn.functional as F
    import trimesh

    R = view.shape[0]
    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    pc = pos_camera[..., :3] / pos_camera[..., 3:4]
    pc = pc.reshape(-1, 3)
    clip = pos_clip.reshape(-1, 4)
    ndc = clip[:, :2] / clip[:, 3:4]
    tri = render.pos_idx.long()
    fn = F.normalize(torch.cross(pc[tri[:, 1]] - pc[tri[:, 0]], pc[tri[:, 2]] - pc[tri[:, 0]], dim=-1), dim=-1)
    vn = trimesh.geometry.mean_vertex_normals(vertex_count=pc.shape[0], faces=tri.cpu().numpy(), face_normals=fn.cpu().numpy())
    vn = torch.from_numpy(vn).float().to(pc.device)
    feat = torch.cat([ndc, pc[:, 2:3], vn], 1).contiguous()
    tmap = render.uv_feature_map(feat)  # [T,T,6] per texel: screen xy, depth, normal
    covered = render.uv_feature_map(torch.ones_like(feat[:, :1]))[..., 0] > 0.5

    # the camera's own depth map at the view's resolution
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    depth, _ = render.raster_interpolate(pc[None, :, 2:3].contiguous(), rast, render.pos_idx)
    seen = rast[0, ..., 3] > 0
    depth = torch.where(seen, depth[0, ..., 0], torch.full_like(depth[0, ..., 0], -1e9))

    xy = tmap[..., :2]
    grid = xy[None]  # x right, y with the image rows (the view-image convention of front_mask)
    surf = F.grid_sample(depth[None, None], grid, mode="nearest", align_corners=False)[0, 0]
    zr = float(pc[:, 2].max() - pc[:, 2].min())
    pix = 2.0 * render.ortho_scale / R  # world size of ~2 view pixels
    visible = covered & ((tmap[..., 2] - surf).abs() < max(pix, 0.004 * zr))

    cos = F.cosine_similarity(tmap[..., 3:6], torch.tensor([0.0, 0.0, -1.0], device=pc.device).expand_as(tmap[..., 3:6]), dim=-1)
    lo = torch.full_like(cos, facing[0])
    hi = torch.full_like(cos, facing[1])
    if focus_box_view:
        x0, y0, x1, y1 = focus_box_view
        inside = (xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)
        lo = torch.where(inside, torch.full_like(cos, focus_facing[0]), lo)
        hi = torch.where(inside, torch.full_like(cos, focus_facing[1]), hi)
    trust = ((cos - lo) / (hi - lo)).clamp(0, 1)

    col = F.grid_sample(view.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    alpha = col[..., 3:4]
    rgb = col[..., :3] / alpha.clamp(min=1e-4)
    weight = trust[..., None] * ((alpha - 0.5) * 2).clamp(0, 1) * visible[..., None].float() * float(strength)
    return rgb.clamp(0, 1), weight


def fill_gaps(rgb, w, rgb_g, w_g, thres: float = 0.05):
    """Texels the splat left (almost) empty take the gathered color. Returns (rgb, w, count)."""
    gap = ((w < thres) & (w_g > w + thres)).float()
    return rgb * (1 - gap) + rgb_g * gap, w * (1 - gap) + w_g * gap, int(gap.sum())


def project_focus(render, view, box_view, strength: float = 1.0, azim: float = 0, elev: float = 0):
    """Second pass inside the focus box only (box in view coords -1..1, y down): thin geometry
    seen almost edge-on from the front (a strand of hair in front of an eye) is skipped by
    the normal pass and keeps the multiview's dark guess, a crack across the face. Here it
    takes the picture's colors too, so from the front the face reads like the drawing."""
    R = view.shape[0]
    x0, y0, x1, y1 = box_view
    px = [max(0, min(R, int(round((v + 1) / 2 * R)))) for v in (x0, y0, x1, y1)]
    if px[2] - px[0] < 4 or px[3] - px[1] < 4:
        return None
    crop = view.new_zeros(view.shape)
    crop[px[1] : px[3], px[0] : px[2]] = view[px[1] : px[3], px[0] : px[2]]
    return project(render, crop, strength, angle_thres=88.0, facing=(0.035, 0.2), azim=azim, elev=elev)


def debug_overlay(view, mask, path) -> None:
    """Aligned reference over the mesh silhouette (red = mesh only), for eyeballing the fit."""
    import torch.nn.functional as F
    from PIL import Image

    v = F.interpolate(view.permute(2, 0, 1)[None], size=(512, 512), mode="area")[0].permute(1, 2, 0)
    m = F.interpolate(mask[None, None].float(), size=(512, 512), mode="area")[0, 0, ..., None]
    a = v[..., 3:4]
    img = v[..., :3] + (1 - a) * m * torch_tensor([0.85, 0.15, 0.15], v) + (1 - a) * (1 - m) * 1.0
    Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(path)


def torch_tensor(values, like):
    import torch

    return torch.tensor(values, dtype=like.dtype, device=like.device)


def blend(mv_tex, mv_mask, ref_rgb, ref_w):
    """Lay the reference over the multiview texture. The multiview colors get one global
    per-channel gain so the back and sides match the reference's brightness."""
    import torch

    both = (ref_w[..., 0] > 0.5) & mv_mask
    gain = torch.ones(3, device=mv_tex.device)
    chroma = None
    out = mv_tex
    if int(both.sum()) > 500:
        m_ref = ref_rgb[both].mean(0)
        m_mv = mv_tex[both].mean(0).clamp(min=1e-3)
        gain = (m_ref / m_mv).clamp(0.75, 1.33)
        out = mv_tex * gain
        out, chroma = match_chroma(out, mv_mask, ref_rgb, both)
    out = out * (1 - ref_w) + ref_rgb * ref_w
    mask = mv_mask | (ref_w[..., 0] > 0.05)
    stats = {"coverage": round(float((ref_w > 0.05).float().mean()), 4), "gain": [round(float(g), 3) for g in gain]}
    if chroma:
        stats["chroma"] = chroma
    return out.clamp(0, 1), mask, stats


# BT.601 luma/chroma: linear, so it maps straight back to RGB
_YCC = ((0.299, 0.587, 0.114), (-0.168736, -0.331264, 0.5), (0.5, -0.418688, -0.081312))


def match_chroma(mv_rgb, mv_region, ref_rgb, ref_region):
    """The multiview model invents the back and sides with its own palette (a black-and-white
    drawing comes back brownish). Shift and scale the multiview chroma (Cb, Cr) so that its
    mean and spread over the whole model match the reference's over the projected front.
    Luma is left alone: the shading of the back is the multiview's."""
    import torch

    M = torch.tensor(_YCC, device=mv_rgb.device, dtype=mv_rgb.dtype)
    Minv = torch.linalg.inv(M)
    mv = mv_rgb @ M.T
    ref = ref_rgb @ M.T
    a, b = mv[mv_region][:, 1:], ref[ref_region][:, 1:]
    mu_a, mu_b = a.mean(0), b.mean(0)
    sd_a, sd_b = a.std(0).clamp(min=1e-4), b.std(0)
    ratio = (sd_b / sd_a).clamp(0.1, 1.0)  # never adds saturation: that only amplifies noise
    mv[..., 1:] = (mv[..., 1:] - mu_a) * ratio + mu_b
    out = (mv @ Minv.T).clamp(0, 1)
    sat = lambda c: round(float(c.std(0).norm()), 4)  # noqa: E731
    return out, {"ratio": [round(float(r), 3) for r in ratio], "mv_spread": sat(a), "ref_spread": sat(b)}


def _srgb_to_linear(c):
    import torch

    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055).clamp(min=0.0) ** 2.4)


def _linear_to_srgb(c):
    import torch

    c = c.clamp(min=0.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * (c.clamp(min=1e-8) ** (1.0 / 2.4)) - 0.055)


def srgb_to_oklab(rgb):
    """sRGB [..., 3] in 0..1 -> perceptual OKLab [..., 3] (L in 0..1, a/b ~ -0.4..0.4)."""
    import torch

    lin = _srgb_to_linear(rgb.clamp(0.0, 1.0))
    m1 = torch.tensor(
        ((0.4122214708, 0.5363325363, 0.0514459929),
         (0.2119034982, 0.6806995451, 0.1073969566),
         (0.0883024619, 0.2817188376, 0.6299787005)),
        device=rgb.device, dtype=rgb.dtype,
    )
    lms = (lin @ m1.T).clamp(min=0.0) ** (1.0 / 3.0)
    m2 = torch.tensor(
        ((0.2104542553, 0.7936177850, -0.0040720468),
         (1.9779984951, -2.4285922050, 0.4505937099),
         (0.0259040371, 0.7827717662, -0.8086757660)),
        device=rgb.device, dtype=rgb.dtype,
    )
    return lms @ m2.T


def oklab_to_srgb(lab):
    """OKLab [..., 3] -> sRGB [..., 3] clamped to 0..1."""
    import torch

    m1_inv = torch.tensor(
        ((1.0, 0.3963377774, 0.2158037573),
         (1.0, -0.1055613458, -0.0638541728),
         (1.0, -0.0894841775, -1.2914855480)),
        device=lab.device, dtype=lab.dtype,
    )
    lms = (lab @ m1_inv.T) ** 3
    m2_inv = torch.tensor(
        ((4.0767416621, -3.3077115913, 0.2309699292),
         (-1.2684380046, 2.6097574011, -0.3413193965),
         (-0.0041960863, -0.7034186147, 1.7076147010)),
        device=lab.device, dtype=lab.dtype,
    )
    return _linear_to_srgb(lms @ m2_inv.T).clamp(0.0, 1.0)


def match_oklab(pbr_rgb, ref_rgb, overlap_mask, *, bands: int = 3, sigma: float = 0.22, ref_mask=None):
    """Perceptual OKLab multi-band color transfer from `ref_rgb` onto `pbr_rgb` over `overlap_mask`.

    When transferring palette from a different UV layout (Style DNA), pass `ref_mask` for `ref_rgb`'s
    own valid pixels so statistics ignore unrelated gutters.

    Replaces global RGB mean/std matching so multi-material props (metal + wood + painted labels)
    keep their distinct hues while shadows, midtones, and highlights align smoothly to the photo.
    """
    import torch

    n_ov = int(overlap_mask.sum())
    rm = overlap_mask if ref_mask is None else ref_mask
    if n_ov < 500 or int(rm.sum()) < 500:
        return pbr_rgb, {"space": "oklab", "bands": 0, "skipped": "pouca sobreposição"}

    pbr_lab = srgb_to_oklab(pbr_rgb)
    ref_px = srgb_to_oklab(ref_rgb[rm])
    pbr_px = pbr_lab[overlap_mask]

    # Global affine baseline in OKLab (gently clamped so noise/glints never blow out saturation)
    mu_r, mu_p = ref_px.mean(0), pbr_px.mean(0)
    sd_r, sd_p = ref_px.std(0).clamp(min=1e-3), pbr_px.std(0).clamp(min=1e-3)
    gain = torch.stack([
        (sd_r[0] / sd_p[0]).clamp(0.65, 1.50),
        (sd_r[1] / sd_p[1]).clamp(0.65, 1.40),
        (sd_r[2] / sd_p[2]).clamp(0.65, 1.40),
    ])
    out_lab = (pbr_lab - mu_p) * gain + mu_r
    base_ov = (pbr_px - mu_p) * gain + mu_r

    # Smooth luminance-band residual shift for multi-material props (shadows / midtones / highlights)
    used_bands = 0
    if bands >= 2 and n_ov >= 2000 and ref_mask is None:
        L_ov = pbr_px[:, 0]
        qs = torch.linspace(0.2, 0.8, bands, device=pbr_rgb.device)
        centers = torch.quantile(L_ov, qs)
        res_acc = torch.zeros_like(out_lab)
        w_sum = torch.zeros_like(out_lab[..., :1])
        inv_2s2 = 1.0 / max(2.0 * sigma * sigma, 1e-4)
        for c in centers:
            w_ov = torch.exp(-((L_ov - c) ** 2) * inv_2s2)
            if float(w_ov.sum()) < 250.0:
                continue
            w_norm = w_ov / w_ov.sum()
            delta = ((ref_px - base_ov) * w_norm[:, None]).sum(0)
            delta = torch.stack([delta[0].clamp(-0.12, 0.12), delta[1].clamp(-0.08, 0.08), delta[2].clamp(-0.08, 0.08)])
            w_img = torch.exp(-((pbr_lab[..., 0:1] - c) ** 2) * inv_2s2)
            res_acc = res_acc + w_img * delta
            w_sum = w_sum + w_img
            used_bands += 1
        if used_bands > 0:
            out_lab = out_lab + res_acc / w_sum.clamp(min=1e-4)

    out_lab[..., 0] = out_lab[..., 0].clamp(0.0, 1.0)
    out_lab[..., 1:] = out_lab[..., 1:].clamp(-0.4, 0.4)
    out = oklab_to_srgb(out_lab)
    return out, {
        "space": "oklab",
        "bands": used_bands,
        "mean_shift": [round(float(x), 3) for x in (mu_r - mu_p)],
        "std_gain": [round(float(x), 3) for x in gain],
    }


def feather_mask(w, radius: int | None = None):
    """Softly feather the outer border of projection weight `w` [T,T,1] on GPU so the crisp front
    photo blends seamlessly into the 3D PBR base along grazing/silhouette edges."""
    import torch
    import torch.nn.functional as F

    T = w.shape[0]
    if radius is None:
        radius = max(3, int(round(8 * T / 2048)))
    k = radius * 2 + 1
    wt = w.permute(2, 0, 1)[None].float()
    # Two-pass separable box blur acts as a smooth triangular ramp around the boundary
    pad = radius
    b1 = F.avg_pool2d(F.pad(wt, (pad, pad, 0, 0), mode="replicate"), kernel_size=(1, k), stride=1)
    b1 = F.avg_pool2d(F.pad(b1, (0, 0, pad, pad), mode="replicate"), kernel_size=(k, 1), stride=1)
    # Keep high-confidence interior crisp; soften only where weight drops near the border
    soft = torch.minimum(wt, b1)
    inner = (wt > 0.85).float() * (b1 > 0.80).float()
    out = torch.where(inner > 0.5, wt, soft)
    return out[0].permute(1, 2, 0).to(w.dtype)


def fidelity(render, texture, view, focus_box_view=None, R: int = 512, azim: float = 0, elev: float = 0) -> dict:
    """How much the textured model, seen from the front, looks like the picture: silhouette IoU
    and structural similarity (SSIM, grayscale) inside the focus box (the face) or over the
    whole front. `texture` [T,T,3] in UV space, `view` the aligned reference [Rv,Rv,4]."""
    import torch
    import torch.nn.functional as F

    pos_camera, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(R, R))
    uv, _ = render.raster_interpolate(render.vtx_uv[None], rast, render.uv_idx)
    vis = rast[0, ..., 3] > 0
    grid = (uv[0, ..., :2] * 2 - 1)[None]
    col = F.grid_sample(texture.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    ref = F.interpolate(view.permute(2, 0, 1)[None], size=(R, R), mode="area")[0].permute(1, 2, 0)
    a = ref[..., 3]
    ref_rgb = ref[..., :3] / a[..., None].clamp(min=1e-4)
    inside = a > 0.5
    iou = float((vis & inside).sum()) / max(1, int((vis | inside).sum()))
    region = vis & inside
    label = "frente"
    if focus_box_view:
        x0, y0, x1, y1 = [int(round((v + 1) / 2 * R)) for v in focus_box_view]
        box = torch.zeros_like(region)
        box[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = True
        if int((region & box).sum()) > 200:
            region, label = region & box, "rosto"
    ys, xs = torch.nonzero(region, as_tuple=True)
    if len(ys) < 50:
        return {"silhouette": round(iou, 3)}
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    gray = torch.tensor([0.299, 0.587, 0.114], device=col.device)
    g1 = (col[y0:y1, x0:x1].clamp(0, 1) @ gray).cpu().numpy()
    g2 = (ref_rgb[y0:y1, x0:x1].clamp(0, 1) @ gray).cpu().numpy()
    m = region[y0:y1, x0:x1].cpu().numpy()
    try:
        from skimage.metrics import structural_similarity

        _, smap = structural_similarity(g1, g2, data_range=1.0, full=True, win_size=7)
        detail = float(smap[m].mean())
    except Exception:  # noqa: BLE001 — tiny regions or no skimage: plain correlation
        detail = float(np.corrcoef(g1[m], g2[m])[0, 1])
    detail = max(0.0, detail)
    return {"silhouette": round(iou, 3), "detail": round(detail, 3), "region": label,
            "score": int(round(100 * (0.6 * detail + 0.4 * iou)))}
