"""Geometry slicing, surface graph, and silhouette queries for headless Blender rigging."""

from __future__ import annotations

import heapq
import math
import os
from typing import Any

import numpy as np


def _vec(xyz) -> Any:
    from mathutils import Vector

    return Vector(xyz)


def split_long_edges(pos: np.ndarray, tris: np.ndarray, target: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-split edges until the surface has roughly `target` evenly spread points (watertightness
    is kept: both triangles of an edge see the same midpoint). Meshes that already have half that many
    come back unchanged."""
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    if len(pos) >= target // 2:
        return pos, tris
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    limit = 1.6 * math.sqrt(area / (0.866 * target))
    for _ in range(10):
        edges = tris[:, [[0, 1], [1, 2], [2, 0]]]
        split = np.linalg.norm(pos[edges[..., 0]] - pos[edges[..., 1]], axis=2) > limit
        if not split.any() or len(pos) > 6 * target:
            break
        uniq, inv = np.unique(np.sort(edges[split], 1), axis=0, return_inverse=True)
        mid = np.full(split.shape, -1)
        mid[split] = len(pos) + inv.ravel()
        pos = np.vstack([pos, (pos[uniq[:, 0]] + pos[uniq[:, 1]]) / 2])
        count = split.sum(1)
        out = [tris[count == 0]]
        for k in (1, 2, 3):
            t, m = tris[count == k], mid[count == k]
            if not len(t):
                continue
            # rotate each triangle so the split edges come first
            r = np.argmax(m >= 0, 1) if k == 1 else (np.argmax(m < 0, 1) + 1) % 3 if k == 2 else np.zeros(len(t), int)
            rot = (np.arange(3)[None] + r[:, None]) % 3
            (A, B, C), (ab, bc, ca) = np.take_along_axis(t, rot, 1).T, np.take_along_axis(m, rot, 1).T
            if k == 1:
                new = [(A, ab, C), (ab, B, C)]
            elif k == 2:
                new = [(ab, B, bc), (A, ab, bc), (A, bc, C)]
            else:
                new = [(A, ab, ca), (ab, B, bc), (ca, bc, C), (ab, bc, ca)]
            out += [np.stack(x, 1) for x in new]
        tris = np.concatenate(out)
    return pos, tris


class RigContext:
    """Precomputed mesh bounds, orthographic silhouettes, and surface queries for rig archetypes."""

    def __init__(self, body, params: dict, out_path: str, log_fn) -> None:
        self.body = body
        self.params = params
        self.out = out_path
        self.log = log_fn

        self.V = np.array([v.co[:] for v in body.data.vertices], dtype=np.float64)
        self.nv = len(self.V)
        self.zmin, self.zmax = float(self.V[:, 2].min()), float(self.V[:, 2].max())
        self.ymin, self.ymax = float(self.V[:, 1].min()), float(self.V[:, 1].max())
        self.xmin, self.xmax = float(self.V[:, 0].min()), float(self.V[:, 0].max())
        self.H = max(self.zmax - self.zmin, 1e-6)
        self.Y_SPAN = self.ymax - self.ymin
        self.X_SPAN = self.xmax - self.xmin
        self.cx = (self.xmin + self.xmax) / 2

        body.data.calc_loop_triangles()
        self.F = np.array([t.vertices[:] for t in body.data.loop_triangles], dtype=np.int64)
        self.FPOLY = np.array([t.polygon_index for t in body.data.loop_triangles], dtype=np.int64)

        self.SIL, self.SIL_YZ, self.SIL_RES, self.PTS = self._build_silhouettes()
        self.MAP = self._map_bounds()
        self.SMAP = self._side_map_bounds(self.MAP)
        self.MESH_BOUNDS = {
            "xmin": self.xmin, "xmax": self.xmax,
            "ymin": self.ymin, "ymax": self.ymax,
            "zmin": self.zmin, "zmax": self.zmax,
        }

    def _build_silhouettes(self, rows: int = 1000):
        """Front (X-Z) and side (Y-Z) boolean silhouettes + surface point cloud for footprint/depth."""
        tri = self.V[self.F]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        rng = np.random.default_rng(0)
        n = 1_500_000
        idx = rng.choice(len(self.F), n, p=area / max(area.sum(), 1e-12))
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        pts = tri[idx, 0] + u[:, None] * (tri[idx, 1] - tri[idx, 0]) + v[:, None] * (tri[idx, 2] - tri[idx, 0])
        res = self.H / rows
        cols_x = max(4, int(self.X_SPAN / res) + 2)
        cols_y = max(4, int(self.Y_SPAN / res) + 2)
        rz = np.clip(((pts[:, 2] - self.zmin) / res).astype(int), 0, rows + 1)
        rx = np.clip(((pts[:, 0] - self.xmin) / res).astype(int), 0, cols_x - 1)
        ry = np.clip(((pts[:, 1] - self.ymin) / res).astype(int), 0, cols_y - 1)
        sil_xz = np.zeros((rows + 2, cols_x), bool)
        sil_xz[rz, rx] = True
        sil_yz = np.zeros((rows + 2, cols_y), bool)
        sil_yz[rz, ry] = True
        return sil_xz, sil_yz, res, pts[::10]  # 150k points is ample for slices & footprint

    def _map_bounds(self) -> dict[str, float]:
        xc = (self.xmin + self.xmax) / 2
        zc = (self.zmin + self.zmax) / 2
        side = max(self.X_SPAN, self.H) * 1.08
        return {
            "x0": float(xc - side / 2), "x1": float(xc + side / 2),
            "z0": float(zc - side / 2), "z1": float(zc + side / 2),
        }

    def _side_map_bounds(self, front_map: dict[str, float]) -> dict[str, float]:
        yc = (self.ymin + self.ymax) / 2
        zc = (front_map["z0"] + front_map["z1"]) / 2
        side = max(self.Y_SPAN * 1.08, front_map["z1"] - front_map["z0"])
        return {
            "y0": float(yc - side / 2), "y1": float(yc + side / 2),
            "z0": float(zc - side / 2), "z1": float(zc + side / 2),
        }

    def _runs_in_row(self, img: np.ndarray, origin: float, z: float) -> list[tuple[float, float, float, int]]:
        row = img[min(img.shape[0] - 1, max(0, int((z - self.zmin) / self.SIL_RES)))]
        padded = np.concatenate([[False], row, [False]])
        d = np.diff(padded.astype(np.int8))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        merged: list[list[int]] = []
        for a, b in zip(starts, ends):
            if merged and a - merged[-1][1] <= 2:
                merged[-1][1] = b
            else:
                merged.append([int(a), int(b)])
        out = []
        for a, b in merged:
            lo, hi = origin + a * self.SIL_RES, origin + b * self.SIL_RES
            out.append((lo, hi, (lo + hi) / 2, int(b - a)))
        return out

    def runs_at(self, z: float):
        return self._runs_in_row(self.SIL, self.xmin, z)

    def runs_yz_at(self, z: float):
        return self._runs_in_row(self.SIL_YZ, self.ymin, z)

    def sil_row(self, z: float) -> int:
        return min(self.SIL.shape[0] - 1, max(0, int((z - self.zmin) / self.SIL_RES)))

    def depth_at(self, x: float, z: float, rad: float) -> float:
        s = self.PTS[(np.abs(self.PTS[:, 0] - x) < rad) & (np.abs(self.PTS[:, 2] - z) < rad)]
        if len(s) < 5:
            s = self.V[(np.abs(self.V[:, 0] - x) < rad) & (np.abs(self.V[:, 2] - z) < rad)]
        return float(s[:, 1].mean()) if len(s) else float(self.V[:, 1].mean())

    def ground_foot_clusters(self, z_lo: float = 0.015, z_hi: float = 0.075) -> list[dict]:
        """2D connected components of surface points near the ground in (X, Y)."""
        pts = self.PTS[(self.PTS[:, 2] >= self.zmin + z_lo * self.H) & (self.PTS[:, 2] <= self.zmin + z_hi * self.H)]
        if len(pts) < 20:
            return []
        cell = max(0.02 * self.H, 1e-5)
        gx = ((pts[:, 0] - self.xmin) / cell).astype(int)
        gy = ((pts[:, 1] - self.ymin) / cell).astype(int)
        nx, ny = int(gx.max()) + 2, int(gy.max()) + 2
        grid = np.zeros((nx, ny), bool)
        grid[gx, gy] = True
        seen = np.zeros_like(grid)
        clusters = []
        for ix, iy in zip(*np.where(grid)):
            if seen[ix, iy]:
                continue
            stack = [(int(ix), int(iy))]
            seen[ix, iy] = True
            cells = []
            while stack:
                cx_i, cy_i = stack.pop()
                cells.append((cx_i, cy_i))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        qx, qy = cx_i + dx, cy_i + dy
                        if 0 <= qx < nx and 0 <= qy < ny and grid[qx, qy] and not seen[qx, qy]:
                            seen[qx, qy] = True
                            stack.append((qx, qy))
            cell_set = set(cells)
            mask = np.array([(int(px), int(py)) in cell_set for px, py in zip(gx, gy)])
            cpts = pts[mask]
            if len(cpts) < max(15, 0.002 * len(self.PTS)):
                continue
            clusters.append({
                "x": float(cpts[:, 0].mean()),
                "y": float(cpts[:, 1].mean()),
                "x_lo": float(cpts[:, 0].min()),
                "x_hi": float(cpts[:, 0].max()),
                "y_lo": float(cpts[:, 1].min()),
                "y_hi": float(cpts[:, 1].max()),
                "count": int(len(cpts)),
            })
        clusters.sort(key=lambda c: -c["count"])
        return clusters

    def torso_half_width_at(self, z: float, center: float) -> float:
        cl = [c for c in self.runs_at(z) if c[3] >= 4]
        if not cl:
            return 0.14 * self.H
        core = min(cl, key=lambda c: 0 if c[0] <= center <= c[1] else min(abs(c[0] - center), abs(c[1] - center)))
        return max(0.06 * self.H, (core[1] - core[0]) / 2)

    def shoulder_joint(self, path, armpit_z: float, armpit_x: float, center: float, side: str):
        """Ball-joint pivot of a hanging arm -> (x, z, arm width)."""
        H = self.H
        sgn = 1 if side == "L" else -1
        up = [p for p in path if p[0] > armpit_z - 0.12 * H]
        if len(up) < 3:
            return (center + (armpit_x - center) * 0.72, armpit_z + 0.03 * H, 0.07 * H)
        zs, xs, ws = (np.array(v) for v in zip(*up))
        w = float(np.median(ws))
        a, b = (np.polyfit(zs, xs, 1) if np.ptp(zs) > 0.02 * H else (0.0, armpit_x))
        col = int((armpit_x - self.xmin) / self.SIL_RES)
        r0 = r = self.sil_row(armpit_z)
        limit = r0 + int(0.2 * H / self.SIL_RES)
        miss = 0
        while r + 1 < self.SIL.shape[0] and r < limit and miss <= 2:
            r += 1
            miss = 0 if self.SIL[r, max(0, col - 1) : col + 2].any() else miss + 1
        top_z = self.zmin + (r - miss) * self.SIL_RES
        if r >= limit:
            z = armpit_z + 0.6 * w
            self.log(f"shoulder {side}: no shoulder top above the arm, pivot from the armpit")
        else:
            z = max(armpit_z + 0.02 * H, min(top_z - 0.56 * w, top_z - 0.02 * H))
        x = float(a * z + b) - sgn * 0.35 * w
        min_x = center + sgn * 0.05 * H
        if (x - center) * sgn < 0.05 * H:
            x = min_x
        self.log(f"shoulder {side}: arm width={w:.3f} shoulder top z={top_z:.3f} pivot x={x:.3f}, z={z:.3f}")
        return (x, float(z), w)

    def neck_height(self, shoulder_z: float, center: float) -> float:
        H, zmax = self.H, self.zmax
        fallback = min(zmax - 0.08 * H, shoulder_z + 0.04 * H)

        def core_w(z: float) -> float:
            cl = self.runs_at(z)
            if not cl:
                return 0.0
            c = min(cl, key=lambda c: 0 if c[0] <= center <= c[1] else min(abs(c[0] - center), abs(c[1] - center)))
            return c[1] - c[0]

        dz, step = H / 500, 0.015 * H
        z = shoulder_z + 0.01 * H
        while z < min(zmax - 0.12 * H, shoulder_z + 0.25 * H):
            w, above, held = core_w(z), core_w(z + step), core_w(z + 2 * step)
            if w > 0 and 0 < above < 0.8 * w and 0 < held < 0.85 * w:
                self.log(f"neck: z={z:.3f} width {w:.3f} -> {above:.3f}")
                return float(z)
            z += dz
        self.log("neck: no narrowing found, fixed offset")
        return fallback

    def track_biped_legs(self, min_crotch_frac: float = 0.15):
        """Track 2 ground feet upward until they merge into the torso."""
        H, zmin, zmax = self.H, self.zmin, self.zmax
        dz = H / 300
        zs = np.arange(zmin + 0.02 * H, zmax - 0.02 * H, dz)
        rows = {round(float(z), 6): [c for c in self.runs_at(z) if c[3] >= 4] for z in zs}
        feet = [c for c in self.runs_at(zmin + 0.04 * H) if c[3] >= 6]
        if len(feet) < 2:
            return None, "pés não separados na silhueta"
        feet = sorted(sorted(feet, key=lambda c: -c[3])[:2], key=lambda c: c[2])  # [right(-x), left(+x)]
        track = [feet[0][2], feet[1][2]]
        mid = (track[0] + track[1]) / 2
        leg_w = min(feet[0][1] - feet[0][0], feet[1][1] - feet[1][0])
        last_sep, merged = None, 0.0
        for z, cl in rows.items():
            if z < zmin + 0.05 * H:
                continue
            if z > zmin + 0.65 * H:
                break
            if not cl:
                continue
            has_wide_core = any(c[0] < mid < c[1] and (c[1] - c[0]) > 1.35 * leg_w for c in cl)
            pick = [min(cl, key=lambda c: abs(c[2] - t)) for t in track]
            legs_ok = (
                not has_wide_core
                and pick[0] is not pick[1]
                and pick[0][2] < mid < pick[1][2]
                and all(pk[1] - pk[0] > 0.4 * leg_w for pk in pick)
                and all(abs(pk[2] - t) < 0.04 * H for pk, t in zip(pick, track))
            )
            if legs_ok:
                track = [pick[0][2], pick[1][2]]
                last_sep, merged = z, 0.0
            else:
                merged += dz
                if merged > 0.05 * H:
                    break
        if last_sep is None or last_sep < zmin + min_crotch_frac * H:
            return None, "virilha não encontrada"
        return {
            "crotch": float(last_sep + 0.01 * H),
            "leg_x": list(track),
            "feet_x": [feet[0][2], feet[1][2]],
            "center": float((track[0] + track[1]) / 2),
            "rows": rows,
            "dz": dz,
        }, None

    def leg_y_profile(self, fx_lo: float, fx_hi: float, z_lo: float, z_hi: float) -> list[float]:
        """Measure real front-to-back Y center at 20%, 55%, 90% height along a leg column."""
        ys = []
        for frac in (0.2, 0.55, 0.9):
            zc = z_lo + frac * (z_hi - z_lo)
            band = self.PTS[
                (self.PTS[:, 0] >= fx_lo) & (self.PTS[:, 0] <= fx_hi)
                & (np.abs(self.PTS[:, 2] - zc) < max(0.03 * self.H, 1e-4))
            ]
            ys.append(float(band[:, 1].mean()) if len(band) >= 5 else float(self.V[:, 1].mean()))
        return ys  # [ankle_y, knee_y, hip_y]

    def surface_graph(self):
        """Welded vertex graph of the mesh: (weld index per vertex, CSR offsets, neighbours, edge lengths).

        Long edges are split first, so geodesic measurements do not depend on the polygon count: the
        extra points come after the welded originals, and `weld` still maps each mesh vertex."""
        key = np.round((self.V - self.V.min(0)) / (1e-5 * self.H)).astype(np.int64)
        _, weld = np.unique(key, axis=0, return_inverse=True)
        weld = weld.ravel()
        pos = np.zeros((int(weld.max()) + 1, 3))
        pos[weld] = self.V
        pos, a = split_long_edges(pos, weld[self.F].reshape(-1, 3))
        nw = len(pos)
        e = np.concatenate([a[:, [0, 1]], a[:, [1, 2]], a[:, [2, 0]]])
        e = e[e[:, 0] != e[:, 1]]
        e = np.unique(np.sort(e, 1), axis=0)
        e = np.concatenate([e, e[:, ::-1]])
        e = e[np.argsort(e[:, 0], kind="stable")]
        offs = np.searchsorted(e[:, 0], np.arange(nw + 1))
        lens = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
        return weld, pos, offs, e[:, 1], lens

    @staticmethod
    def dijkstra(src: int, offs, nbr, lens, n: int) -> np.ndarray:
        dist = np.full(n, np.inf)
        dist[src] = 0.0
        heap = [(0.0, int(src))]
        nb, ln = nbr.tolist(), lens.tolist()
        of = offs.tolist()
        d_list = dist.tolist()
        while heap:
            d, u = heapq.heappop(heap)
            if d > d_list[u]:
                continue
            for k in range(of[u], of[u + 1]):
                w = nb[k]
                nd = d + ln[k]
                if nd < d_list[w]:
                    d_list[w] = nd
                    heapq.heappush(heap, (nd, w))
        return np.array(d_list)


def render_setup():
    import bpy

    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
    except TypeError:
        return None
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("bg")
    world.color = (0.16, 0.16, 0.17)
    scene.world = world
    cam_data = bpy.data.cameras.new("map_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("map_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_euler = (math.pi / 2, 0, 0)
    return cam


def frame_camera(cam, ctx: RigContext, u0: float, u1: float, z0: float, z1: float, yaw_deg: float = 0.0) -> None:
    uc = (u0 + u1) / 2
    cz_f = (z0 + z1) / 2
    if abs(abs(yaw_deg) - 90.0) < 1e-3:
        cx_f, cy_f = (ctx.xmin + ctx.xmax) / 2, uc
    else:
        cx_f, cy_f = uc, (ctx.ymin + ctx.ymax) / 2
    dist = 10 * max(ctx.H, ctx.Y_SPAN, ctx.X_SPAN)
    yaw = math.radians(yaw_deg)
    cam.data.ortho_scale = max(u1 - u0, z1 - z0)
    cam.location = (cx_f + dist * math.sin(yaw), cy_f - dist * math.cos(yaw), cz_f)
    cam.rotation_euler = (math.pi / 2, 0, yaw)
    cam.data.clip_end = 4 * dist


def render_png(path: str, size: int) -> None:
    import bpy

    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def render_gridded_png_bytes(cam, ctx: RigContext, u0: float, u1: float, z0: float, z1: float,
                             yaw_deg: float, title: str, tmp_path: str, size: int = 512) -> bytes:
    import bpy
    import vision_rig

    frame_camera(cam, ctx, u0, u1, z0, z1, yaw_deg=yaw_deg)
    render_png(tmp_path, size)
    img = bpy.data.images.load(tmp_path)
    try:
        arr = np.array(img.pixels[:], dtype=np.float32).reshape(size, size, 4)
        top_down = np.clip(np.flipud(arr) * 255.0, 0, 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(img)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    gridded = vision_rig.draw_grid_rgba(top_down, title)
    return vision_rig.encode_png_rgba(gridded)
