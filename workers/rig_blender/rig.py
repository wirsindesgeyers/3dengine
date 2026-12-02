"""Auto-rig a generated 3D character or creature (Blender headless).

    blender -b --factory-startup --python rig.py -- <in.glb> <out.glb> <params.json>

Supports three skeleton archetypes (selected automatically when `rig_type="auto"`):
  - `humanoid`: R15-compatible biped (LowerTorso, UpperTorso, Head, Left/Right arms & legs)
    with ball-joint shoulder placement and upward-tilted deltoid blending for clean overhead lifts.
  - `bird`: Avian biped (Pelvis, Chest, Neck, Head, Tail, Left/Right wings & legs) with Y-Z
    side-profile detection so low-poly chickens, ducks, owls, etc. walk, peck, and flap cleanly.
  - `quadruped`: 4-legged creature (Pelvis, Spine, Chest, Neck, Head, TailBase/Tip, 4x 3-bone legs)
    detected from a 4-cluster ground footprint.

Prints one line `RIG_RESULT {json}` with the chosen rig_type, joints, clips, and diagnostics.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKERS = os.path.dirname(_HERE)
for _p in (_HERE, _WORKERS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vision_rig  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1 :]
IN, OUT = argv[0], argv[1]
PARAMS = json.loads(open(argv[2], encoding="utf-8").read()) if len(argv) > 2 else {}


def log(msg):
    print(f"RIG_LOG {msg}", flush=True)


# ------------------------------------------------------------------ import
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=IN, merge_vertices=True)  # UV seams would split the skin
for o in bpy.context.scene.objects:
    if o.type == "MESH":
        for m in [m for m in o.modifiers if m.type == "ARMATURE"]:
            o.modifiers.remove(m)
        o.vertex_groups.clear()
        if o.parent and o.parent.type == "ARMATURE":
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
for o in [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]:
    bpy.data.objects.remove(o, do_unlink=True)
for act in list(bpy.data.actions):
    bpy.data.actions.remove(act)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh in input")
for o in bpy.context.scene.objects:
    o.select_set(o in meshes)
bpy.context.view_layer.objects.active = meshes[0]
for o in meshes:
    if o.parent:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
if len(meshes) > 1:
    bpy.ops.object.join()
body = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in list(bpy.context.scene.objects):
    if o.type == "EMPTY":
        bpy.data.objects.remove(o, do_unlink=True)
body.name = "Body"

V = np.array([v.co[:] for v in body.data.vertices], dtype=np.float64)
zmin, zmax = float(V[:, 2].min()), float(V[:, 2].max())
ymin, ymax = float(V[:, 1].min()), float(V[:, 1].max())
xmin, xmax = float(V[:, 0].min()), float(V[:, 0].max())
H = max(zmax - zmin, 1e-6)
Y_SPAN = ymax - ymin
X_SPAN = xmax - xmin
cx = (xmin + xmax) / 2

body.data.calc_loop_triangles()
F = np.array([t.vertices[:] for t in body.data.loop_triangles], dtype=np.int64)
FPOLY = np.array([t.polygon_index for t in body.data.loop_triangles], dtype=np.int64)


def build_silhouettes(rows: int = 1000):
    """Front (X-Z) and side (Y-Z) boolean silhouettes + surface point cloud for footprint/depth."""
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(0)
    n = 1_500_000
    idx = rng.choice(len(F), n, p=area / max(area.sum(), 1e-12))
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = tri[idx, 0] + u[:, None] * (tri[idx, 1] - tri[idx, 0]) + v[:, None] * (tri[idx, 2] - tri[idx, 0])
    res = H / rows
    cols_x = max(4, int(X_SPAN / res) + 2)
    cols_y = max(4, int(Y_SPAN / res) + 2)
    rz = np.clip(((pts[:, 2] - zmin) / res).astype(int), 0, rows + 1)
    rx = np.clip(((pts[:, 0] - xmin) / res).astype(int), 0, cols_x - 1)
    ry = np.clip(((pts[:, 1] - ymin) / res).astype(int), 0, cols_y - 1)
    sil_xz = np.zeros((rows + 2, cols_x), bool)
    sil_xz[rz, rx] = True
    sil_yz = np.zeros((rows + 2, cols_y), bool)
    sil_yz[rz, ry] = True
    return sil_xz, sil_yz, res, pts[::10]  # 150k points is ample for slices & footprint


SIL, SIL_YZ, SIL_RES, PTS = build_silhouettes()


# ------------------------------------------------------------------ 2D/3D slicing helpers
def _runs_in_row(img, origin, z):
    row = img[min(img.shape[0] - 1, max(0, int((z - zmin) / SIL_RES)))]
    padded = np.concatenate([[False], row, [False]])
    d = np.diff(padded.astype(np.int8))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    merged = []
    for a, b in zip(starts, ends):
        if merged and a - merged[-1][1] <= 2:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        lo, hi = origin + a * SIL_RES, origin + b * SIL_RES
        out.append((lo, hi, (lo + hi) / 2, int(b - a)))
    return out


def runs_at(z):
    return _runs_in_row(SIL, xmin, z)


def runs_yz_at(z):
    return _runs_in_row(SIL_YZ, ymin, z)


def sil_row(z):
    return min(SIL.shape[0] - 1, max(0, int((z - zmin) / SIL_RES)))


def depth_at(x, z, rad):
    s = PTS[(np.abs(PTS[:, 0] - x) < rad) & (np.abs(PTS[:, 2] - z) < rad)]
    if len(s) < 5:
        s = V[(np.abs(V[:, 0] - x) < rad) & (np.abs(V[:, 2] - z) < rad)]
    return float(s[:, 1].mean()) if len(s) else float(V[:, 1].mean())


def ground_foot_clusters(z_lo=0.015, z_hi=0.075):
    """2D connected components of surface points near the ground in (X, Y)."""
    pts = PTS[(PTS[:, 2] >= zmin + z_lo * H) & (PTS[:, 2] <= zmin + z_hi * H)]
    if len(pts) < 20:
        return []
    cell = max(0.02 * H, 1e-5)
    gx = ((pts[:, 0] - xmin) / cell).astype(int)
    gy = ((pts[:, 1] - ymin) / cell).astype(int)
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
        if len(cpts) < max(15, 0.002 * len(PTS)):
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


# ------------------------------------------------------------------ humanoid estimator
def torso_half_width_at(z, center):
    cl = [c for c in runs_at(z) if c[3] >= 4]
    if not cl:
        return 0.14 * H
    core = min(cl, key=lambda c: 0 if c[0] <= center <= c[1] else min(abs(c[0] - center), abs(c[1] - center)))
    return max(0.06 * H, (core[1] - core[0]) / 2)


def shoulder_joint(path, armpit_z, armpit_x, center, side):
    """Ball-joint pivot of a hanging arm -> (x, z, arm width).
    Places the pivot inside the true glenohumeral socket (~0.35*w inside the upper arm line)
    rather than near the outer edge, preventing inward shoulder folding when lifting overhead."""
    sgn = 1 if side == "L" else -1
    up = [p for p in path if p[0] > armpit_z - 0.12 * H]
    if len(up) < 3:
        return (center + (armpit_x - center) * 0.72, armpit_z + 0.03 * H, 0.07 * H)
    zs, xs, ws = (np.array(v) for v in zip(*up))
    w = float(np.median(ws))
    a, b = (np.polyfit(zs, xs, 1) if np.ptp(zs) > 0.02 * H else (0.0, armpit_x))
    col = int((armpit_x - xmin) / SIL_RES)
    r0 = r = sil_row(armpit_z)
    limit = r0 + int(0.2 * H / SIL_RES)
    miss = 0
    while r + 1 < SIL.shape[0] and r < limit and miss <= 2:
        r += 1
        miss = 0 if SIL[r, max(0, col - 1) : col + 2].any() else miss + 1
    top_z = zmin + (r - miss) * SIL_RES
    if r >= limit:
        z = armpit_z + 0.6 * w
        log(f"shoulder {side}: no shoulder top above the arm, pivot from the armpit")
    else:
        z = max(armpit_z + 0.02 * H, min(top_z - 0.56 * w, top_z - 0.02 * H))
    # Tuck the pivot inward toward the glenohumeral socket instead of the outer deltoid line
    x = float(a * z + b) - sgn * 0.35 * w
    min_x = center + sgn * 0.05 * H
    if (x - center) * sgn < 0.05 * H:
        x = min_x
    log(f"shoulder {side}: arm width={w:.3f} shoulder top z={top_z:.3f} pivot x={x:.3f}, z={z:.3f}")
    return (x, float(z), w)


def neck_height(shoulder_z, center):
    fallback = min(zmax - 0.08 * H, shoulder_z + 0.04 * H)

    def core_w(z):
        cl = runs_at(z)
        if not cl:
            return 0.0
        c = min(cl, key=lambda c: 0 if c[0] <= center <= c[1] else min(abs(c[0] - center), abs(c[1] - center)))
        return c[1] - c[0]

    dz, step = H / 500, 0.015 * H
    z = shoulder_z + 0.01 * H
    while z < min(zmax - 0.12 * H, shoulder_z + 0.25 * H):
        w, above, held = core_w(z), core_w(z + step), core_w(z + 2 * step)
        if w > 0 and 0 < above < 0.8 * w and 0 < held < 0.85 * w:
            log(f"neck: z={z:.3f} width {w:.3f} -> {above:.3f}")
            return float(z)
        z += dz
    log("neck: no narrowing found, fixed offset")
    return fallback


def track_biped_legs(min_crotch_frac=0.15):
    """Track 2 ground feet upward until they merge into the torso. Returns (crotch, leg_x, feet_x, center) or (None, reason)."""
    dz = H / 300
    zs = np.arange(zmin + 0.02 * H, zmax - 0.02 * H, dz)
    rows = {round(float(z), 6): [c for c in runs_at(z) if c[3] >= 4] for z in zs}
    feet = [c for c in runs_at(zmin + 0.04 * H) if c[3] >= 6]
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


def estimate_humanoid():
    notes = []
    legs, err = track_biped_legs(min_crotch_frac=0.15)
    if legs is None:
        return None, [f"{err}: usei proporções padrão"], False
    crotch, leg_x, center = legs["crotch"], legs["leg_x"], legs["center"]
    rows, dz = legs["rows"], legs["dz"]

    def lateral(z, cl, side):
        sgn = 1 if side == "L" else -1
        if z < crotch:
            edge = max(leg_x) if side == "L" else min(leg_x)
            return [c for c in cl if (c[2] - edge) * sgn > 0.04 * H]
        core = min(cl, key=lambda c: abs(c[2] - center))
        return [c for c in cl if c is not core and (c[2] - center) * sgn > 0]

    widths = [(z, cl[-1][1] - cl[0][0]) for z, cl in rows.items() if cl and z > crotch]
    max_w = max((w for _, w in widths), default=0.0)
    out = {}
    if max_w > 0.55 * H:
        chest = V[V[:, 2] > crotch + 0.2 * H]
        for side, sgn in (("L", 1), ("R", -1)):
            pts = chest[(chest[:, 0] - center) * sgn > 0.35 * max_w / 2]
            if len(pts) < 10:
                return None, ["braços abertos sem vértices: usei proporções padrão"], True
            tip = pts[np.argmax((pts[:, 0] - center) * sgn)]
            arm_z = float(np.median(pts[:, 2]))
            mid_x = center + sgn * 0.5 * (abs(float(tip[0]) - center) + 0.1 * H)
            colv = pts[np.abs(pts[:, 0] - mid_x) < 0.01 * H]
            aw = float(np.ptp(colv[:, 2])) if len(colv) > 3 else 0.07 * H
            # Measure actual torso width at shoulder height (inside the arm tips)
            core_pts = chest[np.abs(chest[:, 2] - arm_z) < max(aw, 0.04 * H)]
            inner_pts = core_pts[np.abs(core_pts[:, 0] - center) < 0.25 * max_w]
            half_chest = float(np.percentile(np.abs(inner_pts[:, 0] - center), 92)) if len(inner_pts) > 10 else 0.11 * H
            half_chest = float(np.clip(half_chest, 0.07 * H, 0.22 * H))
            sx = center + sgn * 0.85 * half_chest
            out[side] = {
                "shoulder": (sx, arm_z),
                "hand": (float(tip[0]), float(tip[2])),
                "width": min(aw, 0.12 * H),
                "t_pose": True,
            }
        notes.append("pose T/A detectada")
    else:
        for side in ("L", "R"):
            start = None
            for z, cl in rows.items():
                if z < zmin + 0.1 * H or z > zmin + 0.8 * H:
                    continue
                lat = lateral(z, cl, side)
                if lat:
                    start = (z, max(lat, key=lambda c: c[3]))
                    break
            if start is None:
                return None, [f"braço {'esquerdo' if side == 'L' else 'direito'} não encontrado: usei proporções padrão"], True
            hand_z, run = start
            x, top, gap = run[2], hand_z, 0.0
            path = []
            for z, cl in rows.items():
                if z <= hand_z:
                    continue
                near = [c for c in lateral(z, cl, side) if abs(c[2] - x) < 0.05 * H]
                if near:
                    pk = min(near, key=lambda c: abs(c[2] - x))
                    x, top, gap = pk[2], z, 0.0
                    path.append((z, pk[2], pk[1] - pk[0]))
                else:
                    gap += dz
                    if gap > 0.03 * H:
                        break
            sx, sz, aw = shoulder_joint(path, top, x, center, side)
            out[side] = {"shoulder": (sx, sz), "hand": (run[2], hand_z), "armpit": float(top), "width": aw}
        notes.append("braços ao lado do corpo")

    shoulder_z_min = min(out["L"]["shoulder"][1], out["R"]["shoulder"][1])
    shoulder_z = max(out["L"]["shoulder"][1], out["R"]["shoulder"][1])
    if shoulder_z_min < crotch + 0.12 * H:
        return None, ["ombros abaixo do esperado: usei proporções padrão"], True
    for s in ("L", "R"):
        sx, sz = out[s]["shoulder"]
        hx, hz = out[s]["hand"]
        arm_len = math.hypot(hx - sx, hz - sz)
        if arm_len < 0.16 * H or float(out[s].get("width") or 0) < 0.025 * H:
            return None, ["braços curtos ou finos demais para humanoide: usei proporções padrão"], True
    neck_z = neck_height(shoulder_z, center)
    return {
        "crotch": crotch,
        "hip_x": leg_x,
        "center": center,
        "arms": out,
        "neck_z": float(neck_z),
        "feet_x": legs["feet_x"],
    }, notes, False


# ------------------------------------------------------------------ bird (chicken / avian) estimator
def _leg_y_profile(fx_lo, fx_hi, z_lo, z_hi):
    """Measure real front-to-back Y center at 25%, 55%, 90% height along a leg column."""
    ys = []
    for frac in (0.2, 0.55, 0.9):
        zc = z_lo + frac * (z_hi - z_lo)
        band = PTS[(PTS[:, 0] >= fx_lo) & (PTS[:, 0] <= fx_hi) & (np.abs(PTS[:, 2] - zc) < max(0.03 * H, 1e-4))]
        ys.append(float(band[:, 1].mean()) if len(band) >= 5 else float(V[:, 1].mean()))
    return ys  # [ankle_y, knee_y, hip_y]


def estimate_bird():
    """Estimate joints for an avian biped (chicken, duck, penguin, owl) from X-Z + Y-Z slices."""
    legs, err = track_biped_legs(min_crotch_frac=0.07)
    foot_clusters = ground_foot_clusters()
    if legs is not None:
        crotch = legs["crotch"]
        hip_x = legs["leg_x"]
        feet_x = legs["feet_x"]
        center = legs["center"]
        detected = True
        notes = ["esqueleto de ave detectado (2 patas + corpo horizontal)"]
    elif len(foot_clusters) >= 2:
        two = sorted(foot_clusters[:2], key=lambda c: c["x"])
        feet_x = [two[0]["x"], two[1]["x"]]
        hip_x = list(feet_x)
        center = (feet_x[0] + feet_x[1]) / 2
        # Estimate belly where legs meet torso from X-Z core widening
        crotch = zmin + 0.25 * H
        for z in np.linspace(zmin + 0.08 * H, zmin + 0.50 * H, 40):
            cl = [c for c in runs_at(z) if c[3] >= 5]
            if len(cl) == 1 and (cl[0][1] - cl[0][0]) > (feet_x[1] - feet_x[0]) * 1.4:
                crotch = float(z)
                break
        detected = True
        notes = ["esqueleto de ave detectado pela base das patas"]
    else:
        crotch = zmin + 0.24 * H
        hip_x = [cx - 0.12 * H, cx + 0.12 * H]
        feet_x = list(hip_x)
        center = cx
        detected = False
        notes = ["patas não separadas na silhueta: usei proporções de ave"]

    body_pts = PTS[PTS[:, 2] >= crotch]
    if len(body_pts) < 30:
        body_pts = PTS
    by_min, by_max = float(body_pts[:, 1].min()), float(body_pts[:, 1].max())
    by_span = max(by_max - by_min, 0.2 * H)
    bz_span = max(zmax - crotch, 0.3 * H)
    half_bx = max(float(np.percentile(np.abs(body_pts[:, 0] - center), 95)), 0.14 * H)

    # Real Y profiles of both legs
    leg_profiles = {}
    for side, idx in (("R", 0), ("L", 1)):
        fx = feet_x[idx]
        hx = hip_x[idx]
        lo_x = min(fx, hx) - 0.08 * H
        hi_x = max(fx, hx) + 0.08 * H
        ay, ky, hy = _leg_y_profile(lo_x, hi_x, zmin + 0.03 * H, crotch)
        # Avian hock/knee bends backward (+Y) if mesh column is straight
        if ky <= (ay + hy) / 2 + 0.005 * H:
            ky = (ay + hy) / 2 + 0.025 * H
        foot = V[(np.abs(V[:, 0] - fx) < 0.09 * H) & (V[:, 2] < zmin + 0.06 * H)]
        toe_y = float(foot[:, 1].min()) if len(foot) else ay - 0.08 * H
        toe_y = min(toe_y, ay - 0.03 * H)
        leg_profiles[side] = {
            "hip": Vector((hx, hy, crotch + 0.03 * bz_span)),
            "knee": Vector(((hx + fx) / 2, ky, (crotch + zmin + 0.04 * H) / 2)),
            "ankle": Vector((fx, ay, zmin + 0.04 * H)),
            "toe": Vector((fx, toe_y, zmin + 0.01 * H)),
        }

    legs_y = (leg_profiles["L"]["hip"].y + leg_profiles["R"]["hip"].y) / 2
    pelvis_z = crotch + 0.22 * bz_span
    pelvis = Vector((center, legs_y, pelvis_z))

    # Chest sits forward (-Y) of the hips
    front_pts = body_pts[(body_pts[:, 1] < legs_y) & (body_pts[:, 2] < crotch + 0.65 * bz_span)]
    chest_y = float(np.percentile(front_pts[:, 1], 35)) if len(front_pts) > 20 else by_min + 0.25 * by_span
    chest_z = crotch + 0.40 * bz_span
    chest = Vector((center, chest_y, chest_z))

    # Tail extends backward (+Y) behind legs_y
    rear_pts = body_pts[body_pts[:, 1] > legs_y + 0.2 * max(by_max - legs_y, 0.05 * H)]
    if len(rear_pts) > 15:
        tail_y = float(np.percentile(rear_pts[:, 1], 95))
        tail_z = float(np.median(rear_pts[rear_pts[:, 1] > np.percentile(rear_pts[:, 1], 75), 2]))
    else:
        tail_y = by_max - 0.03 * by_span
        tail_z = pelvis_z + 0.12 * bz_span
    tail = Vector((center, tail_y, tail_z))

    # Neck & head sit above and forward (-Y) on top of the chest
    top_pts = body_pts[body_pts[:, 2] > crotch + 0.62 * bz_span]
    if len(top_pts) > 15:
        head_y = float(np.median(top_pts[:, 1]))
        neck_z = crotch + 0.58 * bz_span
        neck_band = body_pts[(np.abs(body_pts[:, 2] - neck_z) < 0.06 * H) & (body_pts[:, 1] < legs_y + 0.1 * by_span)]
        neck_y = float(np.median(neck_band[:, 1])) if len(neck_band) > 10 else (chest_y + head_y) / 2
    else:
        neck_z = crotch + 0.58 * bz_span
        neck_y = chest_y
        head_y = by_min + 0.25 * by_span
    neck = Vector((center, neck_y, neck_z))
    head_base = Vector((center, (neck_y + head_y) / 2, crotch + 0.74 * bz_span))
    head_top = Vector((center, head_y, zmax - 0.02 * H))

    # Wings: check if outstretched in X-Z (wide wingspan) vs tucked against flanks
    wide_wings = X_SPAN > 1.25 * max(Y_SPAN, H * 0.6)
    wings = {}
    for side, sgn in (("L", 1), ("R", -1)):
        if wide_wings:
            wpts = body_pts[(body_pts[:, 0] - center) * sgn > 0.35 * X_SPAN / 2]
            if len(wpts) > 10:
                tip = wpts[np.argmax((wpts[:, 0] - center) * sgn)]
                wh = Vector((center + sgn * 0.45 * half_bx, chest_y, chest_z + 0.08 * bz_span))
                wt = Vector((float(tip[0]), float(tip[1]), float(tip[2])))
                wings[side] = (wh, wt, True)
                continue
        wh = Vector((center + sgn * 0.65 * half_bx, chest_y + 0.05 * by_span, chest_z + 0.06 * bz_span))
        wt = Vector((center + sgn * 0.88 * half_bx, legs_y + 0.28 * max(by_max - legs_y, 0.1 * H), chest_z - 0.04 * bz_span))
        wings[side] = (wh, wt, False)

    joints = {
        "root": Vector((center, legs_y, zmin)),
        "pelvis": pelvis,
        "chest": chest,
        "neck": neck,
        "head_base": head_base,
        "head_top": head_top,
        "tail": tail,
    }
    for side in ("L", "R"):
        for k, v in leg_profiles[side].items():
            joints[f"{k}{side}"] = v
        joints[f"wing_h{side}"], joints[f"wing_t{side}"], joints[f"wing_open{side}"] = wings[side]

    return {
        "rig_type": "bird",
        "detected": detected,
        "notes": notes,
        "crotch": float(crotch),
        "center": float(center),
        "half_bx": float(half_bx),
        "legs_y": float(legs_y),
        "joints": joints,
        "wide_wings": wide_wings,
    }


# ------------------------------------------------------------------ quadruped estimator
def estimate_quadruped():
    """Estimate joints for a 4-legged animal from a 4-cluster ground footprint + Y-Z spine."""
    clusters = ground_foot_clusters()
    mid_y = (ymin + ymax) / 2
    front = sorted([c for c in clusters if c["y"] < mid_y], key=lambda c: c["x"])
    back = sorted([c for c in clusters if c["y"] >= mid_y], key=lambda c: c["x"])
    if len(front) >= 2 and len(back) >= 2:
        # Take two widest/largest in each pair: [right(-x), left(+x)]
        fr_r, fr_l = front[0], front[-1]
        bk_r, bk_l = back[0], back[-1]
        detected = True
        notes = ["esqueleto quadrúpede detectado (4 apoios + coluna horizontal)"]
    else:
        spread_x = max(0.14 * H, 0.28 * X_SPAN)
        spread_y = max(0.22 * H, 0.28 * Y_SPAN)
        fr_r = {"x": cx - spread_x, "y": mid_y - spread_y}
        fr_l = {"x": cx + spread_x, "y": mid_y - spread_y}
        bk_r = {"x": cx - spread_x, "y": mid_y + spread_y}
        bk_l = {"x": cx + spread_x, "y": mid_y + spread_y}
        detected = False
        notes = ["4 apoios não separados no chão: usei proporções quadrúpedes"]

    # Belly height: where Y-Z silhouette merges into one wide trunk
    belly_z = zmin + 0.36 * H
    for z in np.linspace(zmin + 0.12 * H, zmin + 0.65 * H, 50):
        ry = runs_yz_at(z)
        if len(ry) == 1 and (ry[0][1] - ry[0][0]) > 0.55 * Y_SPAN:
            belly_z = float(z)
            break

    trunk_pts = PTS[(PTS[:, 2] >= belly_z) & (PTS[:, 2] <= zmax - 0.08 * H)]
    if len(trunk_pts) < 30:
        trunk_pts = PTS
    pelvis_y = (bk_r["y"] + bk_l["y"]) / 2
    chest_y = (fr_r["y"] + fr_l["y"]) / 2
    spine_z = belly_z + 0.28 * max(zmax - belly_z, 0.2 * H)

    # Head/neck at front (-Y) above chest
    head_pts = PTS[(PTS[:, 1] < chest_y + 0.05 * Y_SPAN) & (PTS[:, 2] > spine_z)]
    if len(head_pts) > 15:
        head_y = float(np.percentile(head_pts[:, 1], 25))
        head_z = float(np.percentile(head_pts[:, 2], 78))
    else:
        head_y = ymin + 0.12 * Y_SPAN
        head_z = zmax - 0.12 * H
    neck = Vector((cx, chest_y - 0.08 * Y_SPAN, spine_z + 0.12 * H))
    head_base = Vector((cx, (neck.y + head_y) / 2, (neck.z + head_z) / 2))
    head_top = Vector((cx, head_y, head_z))

    # Tail at rear (+Y) behind pelvis
    rear_pts = PTS[(PTS[:, 1] > pelvis_y + 0.08 * Y_SPAN) & (PTS[:, 2] >= belly_z)]
    if len(rear_pts) > 10:
        tail_y = float(np.percentile(rear_pts[:, 1], 95))
        tail_z = float(np.median(rear_pts[rear_pts[:, 1] > np.percentile(rear_pts[:, 1], 75), 2]))
    else:
        tail_y = ymax - 0.03 * Y_SPAN
        tail_z = spine_z
    pelvis = Vector((cx, pelvis_y, spine_z))
    chest = Vector((cx, chest_y, spine_z))
    spine = (pelvis + chest) / 2
    tail_mid = Vector((cx, (pelvis_y + tail_y) / 2, (spine_z + tail_z) / 2))
    tail_tip = Vector((cx, tail_y, tail_z))

    joints = {
        "root": Vector((cx, mid_y, zmin)),
        "pelvis": pelvis,
        "spine": spine,
        "chest": chest,
        "neck": neck,
        "head_base": head_base,
        "head_top": head_top,
        "tail_mid": tail_mid,
        "tail_tip": tail_tip,
    }
    for prefix, spec, bend_y in (
        ("BackL", bk_l, 0.025 * H),
        ("BackR", bk_r, 0.025 * H),
        ("FrontL", fr_l, -0.02 * H),
        ("FrontR", fr_r, -0.02 * H),
    ):
        fx, fy = spec["x"], spec["y"]
        hip = Vector((fx, fy, belly_z + 0.06 * H))
        ankle = Vector((fx, fy, zmin + 0.04 * H))
        knee = Vector((fx, fy + bend_y, (hip.z + ankle.z) / 2))
        toe = Vector((fx, fy - 0.07 * H, zmin + 0.01 * H))
        joints[f"{prefix}_hip"] = hip
        joints[f"{prefix}_knee"] = knee
        joints[f"{prefix}_ankle"] = ankle
        joints[f"{prefix}_toe"] = toe

    return {
        "rig_type": "quadruped",
        "detected": detected,
        "notes": notes,
        "belly_z": float(belly_z),
        "center": float(cx),
        "joints": joints,
    }


# ------------------------------------------------------------------ rig archetype selection
def map_bounds():
    xc = (xmin + xmax) / 2
    zc = (zmin + zmax) / 2
    side = max(X_SPAN, H) * 1.08
    return {"x0": float(xc - side / 2), "x1": float(xc + side / 2), "z0": float(zc - side / 2), "z1": float(zc + side / 2)}


def side_map_bounds(front_map):
    yc = (ymin + ymax) / 2
    zc = (front_map["z0"] + front_map["z1"]) / 2
    side = max(Y_SPAN * 1.08, front_map["z1"] - front_map["z0"])
    return {"y0": float(yc - side / 2), "y1": float(yc + side / 2), "z0": float(zc - side / 2), "z1": float(zc + side / 2)}


MAP = map_bounds()
SMAP = side_map_bounds(MAP)
MESH_BOUNDS = {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "zmin": zmin, "zmax": zmax}


def _render_setup():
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


def _frame(cam, u0, u1, z0, z1, yaw_deg=0.0):
    uc = (u0 + u1) / 2
    cz_f = (z0 + z1) / 2
    if abs(abs(yaw_deg) - 90.0) < 1e-3:
        cx_f, cy_f = (xmin + xmax) / 2, uc
    else:
        cx_f, cy_f = uc, (ymin + ymax) / 2
    dist = 10 * max(H, Y_SPAN, X_SPAN)
    yaw = math.radians(yaw_deg)
    cam.data.ortho_scale = max(u1 - u0, z1 - z0)
    cam.location = (cx_f + dist * math.sin(yaw), cy_f - dist * math.cos(yaw), cz_f)
    cam.rotation_euler = (math.pi / 2, 0, yaw)
    cam.data.clip_end = 4 * dist


def render_png(path, size):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def _render_gridded_png_bytes(cam, u0, u1, z0, z1, yaw_deg, title, tmp_path, size=512):
    _frame(cam, u0, u1, z0, z1, yaw_deg=yaw_deg)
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


CAM = _render_setup()


def _run_vision_rig(req, preset):
    if not PARAMS.get("ai_rig", True) or CAM is None:
        return None
    from _sdk import ai

    settings = ai.load_settings()
    if not ai.vision_config(settings):
        return None
    try:
        front_bytes = _render_gridded_png_bytes(
            CAM, MAP["x0"], MAP["x1"], MAP["z0"], MAP["z1"], 0.0,
            "FRONT u=X v=Z", OUT + ".vfront.png", size=512,
        )
        side_bytes = _render_gridded_png_bytes(
            CAM, SMAP["y0"], SMAP["y1"], SMAP["z0"], SMAP["z1"], 90.0,
            "SIDE u=Y(front->back) v=Z", OUT + ".vside.png", size=512,
        )
        res = vision_rig.analyze_rig_with_vision(
            front_bytes, side_bytes,
            requested_rig_type=req, preset=preset,
            ref_images=PARAMS.get("ref_images") or [],
            settings=settings,
        )
        if res:
            log(f"vision_rig: type={res.get('rig_type')}, joints={len(res.get('joints') or {})}, "
                f"wing_boxes={list((res.get('wing_boxes') or {}).keys())}, regions={len(res.get('extra_regions') or [])}")
        return res
    except Exception as e:
        log(f"vision_rig skipped: {e}")
        return None


def choose_rig():
    req = str(PARAMS.get("rig_type") or "auto").lower()
    preset = str(PARAMS.get("preset") or "").lower()
    vision_data = _run_vision_rig(req, preset)
    vision_rt = vision_rig.pick_vision_rig_type(req, vision_data)
    eff_req = vision_rt or req

    def _finish(info):
        if vision_data:
            adj = vision_rig.extract_vision_adjustments(info["rig_type"], vision_data, MAP, SMAP, MESH_BOUNDS)
            applied_j = 0
            for jname, (jx, jy, jz) in adj["joints"].items():
                if jname in info["joints"]:
                    cur = info["joints"][jname]
                    info["joints"][jname] = Vector((jx, cur.y if jy is None else jy, jz))
                    applied_j += 1
            if adj["wing_boxes"]:
                info["wing_boxes"] = adj["wing_boxes"]
            if adj["extra_regions"]:
                info["extra_regions"] = adj["extra_regions"]
            for n in adj["notes"]:
                if n not in info["notes"]:
                    info["notes"].insert(0, n)
            info["vision_used"] = bool(vision_rt or applied_j or adj["wing_boxes"] or adj["extra_regions"])
        return info

    if eff_req == "quadruped":
        return _finish(estimate_quadruped())
    if eff_req == "bird":
        return _finish(estimate_bird())

    if eff_req == "auto" and preset != "roblox":
        clusters = ground_foot_clusters()
        mid_y = (ymin + ymax) / 2
        front = [c for c in clusters if c["y"] < mid_y - 0.06 * H]
        back = [c for c in clusters if c["y"] > mid_y + 0.06 * H]
        if len(front) >= 2 and len(back) >= 2 and Y_SPAN > 0.65 * H:
            return _finish(estimate_quadruped())

    hum, notes, arms_missing = estimate_humanoid()
    if eff_req == "auto" and preset != "roblox":
        body_deep = Y_SPAN > 1.10 * X_SPAN and Y_SPAN > 0.52 * H
        if (hum is None and (arms_missing or body_deep)) or (
            hum is not None and body_deep and preset != "character" and hum["crotch"] < zmin + 0.40 * H
        ):
            bird = estimate_bird()
            if bird["detected"]:
                return _finish(bird)

    if hum is None:
        w = X_SPAN
        hum = {
            "crotch": zmin + 0.48 * H,
            "hip_x": [cx - 0.08 * H, cx + 0.08 * H],
            "center": cx,
            "arms": {
                "L": {"shoulder": (cx + 0.12 * H, zmin + 0.8 * H), "hand": (cx + min(w / 2, 0.2 * H), zmin + 0.42 * H)},
                "R": {"shoulder": (cx - 0.12 * H, zmin + 0.8 * H), "hand": (cx - min(w / 2, 0.2 * H), zmin + 0.42 * H)},
            },
            "neck_z": zmin + 0.86 * H,
            "feet_x": [cx - 0.08 * H, cx + 0.08 * H],
        }
        detected = False
    else:
        detected = True

    c = hum["center"]
    r = 0.05 * H
    P = {}
    hip_z = hum["crotch"] + 0.04 * H
    P["root"] = Vector((c, depth_at(c, zmin + 0.02 * H, 0.2 * H), zmin))
    P["hips"] = Vector((c, depth_at(c, hip_z, r), hip_z))
    waist_z = hip_z + (hum["neck_z"] - hip_z) * 0.4
    P["waist"] = Vector((c, depth_at(c, waist_z, r), waist_z))
    P["neck"] = Vector((c, depth_at(c, hum["neck_z"], r), hum["neck_z"]))
    P["head_top"] = Vector((c, P["neck"].y, zmax))
    for side, i in (("L", 1), ("R", 0)):
        hx = hum["hip_x"][i]
        fx = hum["feet_x"][i]
        hip = Vector((hx, depth_at(hx, hum["crotch"], r), hum["crotch"]))
        ankle_z = zmin + 0.05 * H
        ankle = Vector((fx, depth_at(fx, ankle_z, r), ankle_z))
        knee = (hip + ankle) / 2
        knee.y -= 0.02 * H
        foot = V[(np.abs(V[:, 0] - fx) < 0.06 * H) & (V[:, 2] < zmin + 0.06 * H)]
        toe_y = float(foot[:, 1].min()) if len(foot) else ankle.y - 0.08 * H
        toe = Vector((fx, toe_y, zmin + 0.01 * H))
        P[f"hip{side}"], P[f"knee{side}"], P[f"ankle{side}"], P[f"toe{side}"] = hip, knee, ankle, toe
        a = hum["arms"][side]
        sh = Vector((a["shoulder"][0], 0, a["shoulder"][1]))
        hand_end = Vector((a["hand"][0], 0, a["hand"][1]))
        sh.y = depth_at(sh.x, sh.z, r)
        hand_end.y = depth_at(hand_end.x, hand_end.z, r)
        arm_len = (hand_end - sh).length
        wrist = hand_end + (sh - hand_end).normalized() * min(0.09 * H, arm_len * 0.22)
        elbow = (sh + wrist) / 2
        elbow.y += 0.02 * H
        P[f"shoulder{side}"], P[f"elbow{side}"], P[f"wrist{side}"], P[f"hand{side}"] = sh, elbow, wrist, hand_end
    arm_r = {s: float(np.clip((hum["arms"][s].get("width") or 0.07 * H) / 2, 0.012 * H, 0.06 * H)) for s in ("L", "R")}
    return _finish({
        "rig_type": "humanoid",
        "detected": detected,
        "notes": notes,
        "est": hum,
        "joints": P,
        "arm_r": arm_r,
    })


RIG_INFO = choose_rig()
RIG_TYPE = RIG_INFO["rig_type"]
detected = RIG_INFO["detected"]
notes = RIG_INFO["notes"]
P = RIG_INFO["joints"]
log(f"rig_type={RIG_TYPE}, detected={detected}, notes={notes}")

# ------------------------------------------------------------------ armature construction
arm_data = bpy.data.armatures.new("Armature")
rig = bpy.data.objects.new("Armature", arm_data)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_data.edit_bones


def bone(name, head, tail, parent=None, connect=False, deform=True):
    b = eb.new(name)
    b.head, b.tail = head, tail
    if (tail - head).length < 1e-4:
        b.tail = head + Vector((0, 0, 0.01 * H))
    b.use_deform = deform
    if parent:
        b.parent = eb[parent]
        b.use_connect = connect
    return b


if RIG_TYPE == "humanoid":
    bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    bone("LowerTorso", P["hips"], P["waist"], "Root")
    bone("UpperTorso", P["waist"], P["neck"], "LowerTorso", connect=True)
    bone("Head", P["neck"], P["head_top"], "UpperTorso", connect=True)
    for side, name in (("L", "Left"), ("R", "Right")):
        bone(f"{name}UpperArm", P[f"shoulder{side}"], P[f"elbow{side}"], "UpperTorso")
        bone(f"{name}LowerArm", P[f"elbow{side}"], P[f"wrist{side}"], f"{name}UpperArm", connect=True)
        bone(f"{name}Hand", P[f"wrist{side}"], P[f"hand{side}"], f"{name}LowerArm", connect=True)
        bone(f"{name}UpperLeg", P[f"hip{side}"], P[f"knee{side}"], "LowerTorso")
        bone(f"{name}LowerLeg", P[f"knee{side}"], P[f"ankle{side}"], f"{name}UpperLeg", connect=True)
        bone(f"{name}Foot", P[f"ankle{side}"], P[f"toe{side}"], f"{name}LowerLeg", connect=True)
elif RIG_TYPE == "bird":
    bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    bone("Pelvis", P["pelvis"], P["chest"], "Root")
    bone("Chest", P["chest"], P["neck"], "Pelvis", connect=True)
    bone("Neck", P["neck"], P["head_base"], "Chest", connect=True)
    bone("Head", P["head_base"], P["head_top"], "Neck", connect=True)
    bone("Tail", P["pelvis"], P["tail"], "Pelvis")
    for side, name in (("L", "Left"), ("R", "Right")):
        bone(f"{name}Wing", P[f"wing_h{side}"], P[f"wing_t{side}"], "Chest")
        bone(f"{name}UpperLeg", P[f"hip{side}"], P[f"knee{side}"], "Pelvis")
        bone(f"{name}LowerLeg", P[f"knee{side}"], P[f"ankle{side}"], f"{name}UpperLeg", connect=True)
        bone(f"{name}Foot", P[f"ankle{side}"], P[f"toe{side}"], f"{name}LowerLeg", connect=True)
else:  # quadruped
    bone("Root", P["root"], P["root"] + Vector((0, 0.1 * H, 0)), deform=False)
    bone("Pelvis", P["pelvis"], P["spine"], "Root")
    bone("Spine", P["spine"], P["chest"], "Pelvis", connect=True)
    bone("Chest", P["chest"], P["neck"], "Spine", connect=True)
    bone("Neck", P["neck"], P["head_base"], "Chest", connect=True)
    bone("Head", P["head_base"], P["head_top"], "Neck", connect=True)
    bone("TailBase", P["pelvis"], P["tail_mid"], "Pelvis")
    bone("TailTip", P["tail_mid"], P["tail_tip"], "TailBase", connect=True)
    for prefix, parent in (("BackL", "Pelvis"), ("BackR", "Pelvis"), ("FrontL", "Chest"), ("FrontR", "Chest")):
        bone(f"{prefix}UpperLeg", P[f"{prefix}_hip"], P[f"{prefix}_knee"], parent)
        bone(f"{prefix}LowerLeg", P[f"{prefix}_knee"], P[f"{prefix}_ankle"], f"{prefix}UpperLeg", connect=True)
        bone(f"{prefix}Foot", P[f"{prefix}_ankle"], P[f"{prefix}_toe"], f"{prefix}LowerLeg", connect=True)

bpy.ops.armature.select_all(action="SELECT")
bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Y")
bpy.ops.object.mode_set(mode="OBJECT")

# ------------------------------------------------------------------ skinning (voxel proxy heat + fallback)
K = 20.0 / max(H, 1e-6)
proxy = body.copy()
proxy.data = body.data.copy()
proxy.modifiers.clear()
tmp_rig = rig.copy()
tmp_rig.data = rig.data.copy()
for o in (proxy, tmp_rig):
    bpy.context.scene.collection.objects.link(o)
    o.scale = (K, K, K)
bpy.ops.object.select_all(action="DESELECT")
for o in (proxy, tmp_rig):
    o.select_set(True)
bpy.context.view_layer.objects.active = tmp_rig
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
proxy.data.remesh_voxel_size = H * K / 200
bpy.ops.object.select_all(action="DESELECT")
proxy.select_set(True)
bpy.context.view_layer.objects.active = proxy
bpy.ops.object.voxel_remesh()
proxy.select_set(True)
tmp_rig.select_set(True)
bpy.context.view_layer.objects.active = tmp_rig
heat_ok = True
try:
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
except RuntimeError as e:
    heat_ok = False
    log(f"heat weights failed: {e}")
proxy_weighted = sum(1 for v in proxy.data.vertices if v.groups)
log(f"proxy: {len(proxy.data.vertices)} verts, {proxy_weighted} weighted")
heat_ok = heat_ok and proxy_weighted > 0.5 * len(proxy.data.vertices)
proxy.parent = None
proxy.modifiers.clear()
proxy.scale = (1 / K, 1 / K, 1 / K)

for bn in rig.data.bones:
    if bn.use_deform:
        body.vertex_groups.new(name=bn.name)
if heat_ok:
    dt = body.modifiers.new("weights", "DATA_TRANSFER")
    dt.object = proxy
    dt.use_object_transform = True
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)
bpy.data.objects.remove(proxy, do_unlink=True)
bpy.data.objects.remove(tmp_rig, do_unlink=True)

bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type="ARMATURE")

deform = [b for b in arm_data.bones if b.use_deform]
groups = {b.name: body.vertex_groups.get(b.name) or body.vertex_groups.new(name=b.name) for b in deform}
nv = len(body.data.vertices)
total = np.zeros(nv)
for v in body.data.vertices:
    total[v.index] = sum(g.weight for g in v.groups)
missing = np.where(total < 1e-3)[0]
if len(missing):
    heads = np.array([b.head_local[:] for b in deform])
    tails = np.array([b.tail_local[:] for b in deform])
    seg = tails - heads
    seg_len2 = np.maximum((seg ** 2).sum(1), 1e-12)
    pts = V[missing]
    t = np.clip(((pts[:, None, :] - heads[None]) * seg[None]).sum(-1) / seg_len2[None], 0, 1)
    closest = heads[None] + t[..., None] * seg[None]
    d = np.linalg.norm(pts[:, None, :] - closest, axis=-1) + 1e-4 * H
    order = np.argsort(d, axis=1)[:, :2]
    for row, vi in enumerate(missing):
        w = 1.0 / d[row, order[row]] ** 4
        w /= w.sum()
        for k, bi in enumerate(order[row]):
            groups[deform[bi].name].add([int(vi)], float(w[k]), "REPLACE")
log(f"weights: heat={'ok' if heat_ok else 'failed'}, filled {len(missing)}/{nv} vertices by distance")


# ------------------------------------------------------------------ weight clean-up
NAMES = [b.name for b in deform]
IDX = {n: i for i, n in enumerate(NAMES)}
W = np.zeros((nv, len(NAMES)))
_gname = {g.index: g.name for g in body.vertex_groups}
for v in body.data.vertices:
    for g in v.groups:
        i = IDX.get(_gname[g.group])
        if i is not None:
            W[v.index, i] = g.weight
W_START = W.copy()

ARM_BONES = [n for n in NAMES if any(k in n for k in ("Arm", "Hand", "Wing"))]
LEG_BONES = [n for n in NAMES if any(k in n for k in ("Leg", "Foot"))]


def torso_bone(z, y=None):
    if RIG_TYPE == "humanoid":
        return "UpperTorso" if z > P["waist"].z else "LowerTorso"
    if RIG_TYPE == "bird":
        return "Chest" if z > P["chest"].z - 0.02 * H else "Pelvis"
    if y is not None and "spine" in P:
        return "Chest" if y < P["spine"].y else "Pelvis"
    return "Pelvis"


def welded_graph():
    key = np.round((V - V.min(0)) / (1e-5 * H)).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    a, b, c = weld[F[:, 0]], weld[F[:, 1]], weld[F[:, 2]]
    return weld, np.concatenate([a, b, c]), np.concatenate([b, c, a])


WELD, E0, E1 = welded_graph()
NW = int(WELD.max()) + 1


def components(e0=None, e1=None):
    lab = np.arange(NW)
    if e0 is None:
        e0, e1 = E0, E1
    for _ in range(200):
        m = np.minimum(lab[e0], lab[e1])
        new = lab.copy()
        np.minimum.at(new, e0, m)
        np.minimum.at(new, e1, m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab[WELD]


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _tube(pts, a, b, rw, rd, r_end=1.0):
    ab = b - a
    t = ((pts - a) @ ab) / max(ab @ ab, 1e-12)
    off = pts - (a + np.clip(t, 0, 1)[:, None] * ab)
    d = np.sqrt((off[:, 0] / rw) ** 2 + (off[:, 1] / rd) ** 2 + (off[:, 2] / rw) ** 2)
    return np.where(t <= r_end, d, 0.0)


def _hand_back(vs, frac, cols, fallback):
    if not len(vs):
        return
    leak = W[np.ix_(vs, cols)] * frac[:, None]
    total = leak.sum(1)
    ok = total > 1e-4
    vs, leak, total = vs[ok], leak[ok], total[ok]
    if not len(vs):
        return
    W[np.ix_(vs, cols)] -= leak
    other = W[vs].copy()
    other[:, cols] = 0
    best = np.argmax(other, axis=1)
    best[other.max(1) < 1e-6] = fallback
    W[vs, best] += total


def arm_depth(S, E, r, sgn):
    seg = E - S
    t = ((V - S) @ seg) / max(seg @ seg, 1e-12)
    axis = S + np.clip(t, 0, 1)[:, None] * seg
    off = V - axis
    band = (t > 0.25) & (t < 0.9) & (off[:, 0] * sgn > 0) & (np.abs(off[:, 0]) < 1.2 * r) & (np.abs(off[:, 2]) < 0.5 * np.linalg.norm(seg))
    if band.sum() < 12:
        return r
    rd = float(np.percentile(np.abs(off[band, 1]), 95))
    return float(np.clip(rd, 0.6 * r, 2.5 * r))


def separate_arms():
    """Separate hanging arms from the torso wherever the front silhouette has an armpit gap."""
    est = RIG_INFO["est"]
    arms = est["arms"]
    if not detected or any("armpit" not in arms[s] for s in ("L", "R")):
        return 0
    before = W.copy()
    FEATHER = 0.02 * H
    zs, c = V[:, 2], est["center"]
    rows_idx = np.clip(((zs - zmin) / SIL_RES).astype(int), 0, SIL.shape[0] - 1)
    torso = [IDX[n] for n in ("LowerTorso", "UpperTorso", "Head")]
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        arm = [IDX[f"{name}{p}"] for p in ("UpperArm", "LowerArm", "Hand")]
        sel = np.where((zs > est["crotch"] + 0.05 * H) & (zs < arms[side]["armpit"] - 0.01 * H) & ((V[:, 0] - c) * sgn > 0))[0]
        for r in np.unique(rows_idx[sel]):
            cl = [k for k in runs_at(zmin + (r + 0.5) * SIL_RES) if k[3] >= 4]
            core = next((k for k in cl if k[0] <= c <= k[1]), None)
            lat = [k for k in cl if k is not core and (k[2] - c) * sgn > 0]
            if core is None or not lat:
                continue
            vs = sel[rows_idx[sel] == r]
            x = V[vs, 0]
            in_core = (x >= core[0]) & (x <= core[1])
            in_arm = np.zeros(len(vs), bool)
            for k in lat:
                in_arm |= (x >= k[0] - 2 * SIL_RES) & (x <= k[1] + 2 * SIL_RES)
            core_edge = core[1] if sgn > 0 else core[0]
            arm_edge = min(k[0] for k in lat) if sgn > 0 else max(k[1] for k in lat)
            keep_arm = 1 - np.clip((core_edge - x) * sgn / FEATHER, 0, 1)
            keep_torso = 1 - np.clip((x - arm_edge) * sgn / FEATHER, 0, 1)
            a, b = in_core, in_arm & ~in_core
            W[np.ix_(vs[a], arm)] *= keep_arm[a, None]
            W[np.ix_(vs[b], torso)] *= keep_torso[b, None]
            emptied = vs[W[vs].sum(1) < 1e-6]
            for vi in emptied:
                if in_core[np.searchsorted(vs, vi)]:
                    W[vi, IDX[torso_bone(zs[vi])]] = 1
                else:
                    W[vi, IDX[f"{name}UpperArm"]] = 1
    return int((np.abs(W - before).sum(1) > 1e-6).sum())


def shoulder_blend():
    """Anatomical ball-joint shoulder blend: keeps the outer deltoid dome moving smoothly with
    UpperArm while keeping the ribcage/armpit and neck trapezius anchored to UpperTorso, so
    raising arms overhead does NOT cave the shoulder inward."""
    est = RIG_INFO["est"]
    c = est["center"]
    moved = 0
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        S = np.array(P[f"shoulder{side}"][:])
        r = RIG_INFO["arm_r"][side]
        E = np.array(P[f"elbow{side}"][:])
        Wr = np.array(P[f"wrist{side}"][:])
        # Upward-outward deltoid split normal: lets the upper-outer shoulder cap lift cleanly
        # instead of staying frozen on UpperTorso while the arm passes through it.
        n = np.array([sgn * 1.0, 0.0, 0.28])
        n /= np.linalg.norm(n)
        rel = V - S
        s = rel @ n
        dist = np.linalg.norm(rel, axis=1)
        mine = (V[:, 0] - c) * sgn > 0
        ua, ut = IDX[f"{name}UpperArm"], IDX["UpperTorso"]
        arm = [IDX[f"{name}{p}"] for p in ("UpperArm", "LowerArm", "Hand")]
        before = W.copy()

        # 1. Around the ball joint: wide smooth transition across the deltoid cap
        f = 1 - _smooth(2.6 * r, 4.2 * r, dist)
        sel = np.where(mine & (f > 0))[0]
        wa = _smooth(-0.95 * r, 0.95 * r, s[sel])
        rd = arm_depth(S, E, r, sgn)
        seg = E - S
        t = np.clip((rel[sel] @ seg) / max(seg @ seg, 1e-12), 0, 1)
        d_axis = _tube(V[sel], S, E, r, rd)
        along = t * np.linalg.norm(seg)
        core = (1 - _smooth(1.05, 1.55, d_axis)) * _smooth(0.45 * r, 1.45 * r, along)
        # Only taper off far from the arm axis on the torso/flank side (never zero out outer arm corners!)
        inward_far = np.where((rel[sel, 0] * sgn) < 0, _smooth(1.45, 2.2, d_axis), 0.0)
        wa = np.maximum(wa, core) * (1 - inward_far)
        mass = W[sel, ua] + W[sel, ut]
        W[sel, ua] = (1 - f[sel]) * W[sel, ua] + f[sel] * mass * wa
        W[sel, ut] = (1 - f[sel]) * W[sel, ut] + f[sel] * mass * (1 - wa)

        # 2. Inner shoulder / trapezius side of the split plane stays on UpperTorso
        far = mine & (dist >= 2.6 * r) & (s < -0.95 * r) & (V[:, 2] > S[2] - r)
        _hand_back(np.where(far)[0], np.ones(int(far.sum())), arm, ut)

        # 3. Along the arm (for both hanging and A/T-pose): prevent arm weights from leaking onto the flank
        d_tube = np.minimum(_tube(V, S, E, r, rd), _tube(V, E, Wr, r, rd, r_end=0.7))
        cand = np.where(mine & (dist >= 2.6 * r) & (W[:, arm].sum(1) > 1e-4))[0]
        mixed = np.clip((W[cand, ut] + W[cand, IDX["LowerTorso"]]) / 0.15, 0, 1)
        _hand_back(cand, _smooth(1.35, 2.1, d_tube[cand]) * mixed, arm, ut)
        log(f"shoulder {side}: arm radius {r:.3f} wide, {rd:.3f} deep")
        moved += int((np.abs(W - before).sum(1) > 1e-4).sum())
    return moved


def isolate_bird_parts():
    """Keep chicken/bird wings localized to the flanks or Vision wing_boxes so flapping doesn't drag belly/legs."""
    if RIG_TYPE != "bird":
        return 0
    wboxes = RIG_INFO.get("wing_boxes") or {}
    if RIG_INFO["wide_wings"] and not wboxes:
        return 0
    before = W.copy()
    c = RIG_INFO["center"]
    hw = RIG_INFO["half_bx"]
    margin = 0.03 * H
    for side, name, sgn in (("L", "Left", 1), ("R", "Right", -1)):
        wi = IDX[f"{name}Wing"]
        wb = wboxes.get(side)
        if wb:
            # Soft signed distance outside the Vision 3D wing bounding box
            dx = np.maximum(wb["x0"] - V[:, 0], V[:, 0] - wb["x1"])
            dy = np.maximum(wb["y0"] - V[:, 1], V[:, 1] - wb["y1"])
            dz = np.maximum(wb["z0"] - V[:, 2], V[:, 2] - wb["z1"])
            out_d = np.maximum.reduce([dx, dy, dz])
            vs = np.where((out_d > 0) & (W[:, wi] > 1e-4))[0]
            if len(vs):
                fade = 1.0 - _smooth(0.0, margin, out_d[vs])
                _hand_back(vs, np.clip(fade, 0, 1), [wi], IDX["Chest"])
        elif not RIG_INFO["wide_wings"]:
            # Suppress wing weights on the inner torso, head, or legs
            inner = ((V[:, 0] - c) * sgn < 0.42 * hw) | (V[:, 2] < RIG_INFO["crotch"]) | (V[:, 2] > P["neck"].z)
            vs = np.where(inner & (W[:, wi] > 1e-4))[0]
            if len(vs):
                fade = np.where(V[vs, 2] < RIG_INFO["crotch"], 1.0, 1 - _smooth(0.15 * hw, 0.42 * hw, (V[vs, 0] - c) * sgn))
                _hand_back(vs, np.clip(fade, 0, 1), [wi], IDX["Chest"])
    return int((np.abs(W - before).sum(1) > 1e-4).sum())


def rigid_islands():
    from mathutils.kdtree import KDTree

    comp = components()
    ids, counts = np.unique(comp, return_counts=True)
    loose = ids[counts < 0.1 * nv]
    if len(loose) == 0 or len(loose) == len(ids):
        return 0, 0
    body_v = np.where(~np.isin(comp, loose))[0]
    tree = KDTree(len(body_v))
    for k, vi in enumerate(body_v):
        tree.insert(V[vi], k)
    tree.balance()
    moved = 0
    for isl in loose:
        verts = np.where(comp == isl)[0]
        best = min((tree.find(V[vi]) for vi in verts), key=lambda r: r[2])
        W[verts] = W[body_v[best[1]]]
        moved += len(verts)
    return len(loose), moved


def connected_limbs():
    """Remove leaked limb weights on vertices not topologically connected to that limb's tip."""
    if RIG_TYPE == "humanoid":
        chains = [
            ((f"{s}UpperArm", f"{s}LowerArm", f"{s}Hand"), f"{s}Hand", "arm")
            for s in ("Left", "Right")
        ] + [
            ((f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"), f"{s}Foot", "leg")
            for s in ("Left", "Right")
        ]
    elif RIG_TYPE == "bird":
        chains = [
            ((f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"), f"{s}Foot", "leg")
            for s in ("Left", "Right")
        ]
    else:
        chains = [
            ((f"{p}UpperLeg", f"{p}LowerLeg", f"{p}Foot"), f"{p}Foot", "leg")
            for p in ("BackL", "BackR", "FrontL", "FrontR")
        ]

    fixed = 0
    for chain, tip, kind in chains:
        cols = [IDX[n] for n in chain if n in IDX]
        if not cols or tip not in IDX:
            continue
        limb_v = W[:, cols].sum(1)
        limb = np.zeros(NW)
        np.maximum.at(limb, WELD, limb_v)
        tipw = np.zeros(NW)
        np.maximum.at(tipw, WELD, W[:, IDX[tip]])
        reached = tipw > 0.5
        if not reached.any():
            continue
        allowed = limb > 0.02
        for _ in range(3000):
            grow = reached[E0] & allowed[E1] & ~reached[E1]
            if not grow.any():
                break
            reached[E1[grow]] = True
        leaked = np.where((limb_v > 1e-4) & ~reached[WELD])[0]
        if not len(leaked):
            continue
        W[np.ix_(leaked, cols)] = 0
        for vi in leaked[W[leaked].sum(1) < 1e-6]:
            fb = torso_bone(V[vi, 2], V[vi, 1]) if kind == "arm" else ("Pelvis" if "Pelvis" in IDX else "LowerTorso")
            W[vi, IDX[fb]] = 1
        fixed += len(leaked)
    return fixed


def apply_regions(regions):
    done = []
    u = (V[:, 0] - MAP["x0"]) / (MAP["x1"] - MAP["x0"])
    v = (MAP["z1"] - V[:, 2]) / (MAP["z1"] - MAP["z0"])
    for reg in regions[:12]:
        try:
            u0, v0, u1, v1 = (float(t) for t in reg["box"])
        except (KeyError, TypeError, ValueError):
            continue
        follow = str(reg.get("follow") or "torso")
        edge = np.minimum.reduce([u - u0, u1 - u, v - v0, v1 - v])
        f = np.clip(edge / 0.015, 0, 1)
        sel = np.where(f > 0)[0]
        if not len(sel):
            continue
        target = np.zeros((len(sel), len(NAMES)))
        if follow in IDX:
            target[:, IDX[follow]] = 1
        elif follow in ("not_arms", "not_legs"):
            drop = [IDX[n] for n in (ARM_BONES if follow == "not_arms" else LEG_BONES)]
            target = W[sel].copy()
            if drop:
                target[:, drop] = 0
            for k in np.where(target.sum(1) < 1e-6)[0]:
                target[k, IDX[torso_bone(V[sel[k], 2], V[sel[k], 1])]] = 1
            target /= target.sum(1, keepdims=True)
        else:
            for k, vi in enumerate(sel):
                target[k, IDX[torso_bone(V[vi, 2], V[vi, 1])]] = 1
        W[sel] = (1 - f[sel, None]) * W[sel] + f[sel, None] * target
        done.append(f"{follow}:{len(sel)}")
    return done


if RIG_TYPE == "humanoid":
    arms_n = separate_arms()
    log(f"arms separated from the torso: {arms_n} vertices reweighted")
    limbs_n = connected_limbs()
    log(f"limb weights not connected to the limb removed: {limbs_n} vertices")
    shoulders_n = shoulder_blend()
    log(f"shoulders: {shoulders_n} vertices reweighted around the ball joint")
elif RIG_TYPE == "bird":
    limbs_n = connected_limbs()
    log(f"bird legs cleaned: {limbs_n} vertices")
    wings_n = isolate_bird_parts()
    log(f"bird wings isolated: {wings_n} vertices")
else:
    limbs_n = connected_limbs()
    log(f"quadruped legs cleaned: {limbs_n} vertices")

islands_n = (0, 0)
if PARAMS.get("rigid_islands", True):
    islands_n = rigid_islands()
    log(f"loose pieces: {islands_n[0]} follow where they attach ({islands_n[1]} vertices)")
regions_done = apply_regions((RIG_INFO.get("extra_regions") or []) + (PARAMS.get("regions") or []))
if regions_done:
    log(f"regions: {', '.join(regions_done)}")


def write_weights(rows, before):
    W[rows] /= np.maximum(W[rows].sum(1, keepdims=True), 1e-9)
    for vi in rows:
        for i, n in enumerate(NAMES):
            if W[vi, i] > 1e-4:
                groups[n].add([int(vi)], float(W[vi, i]), "REPLACE")
            elif before[vi, i] > 0:
                groups[n].remove([int(vi)])


write_weights(np.where(np.abs(W - W_START).sum(1) > 1e-6)[0], W_START)


def bone_hops():
    adj = {n: set() for n in NAMES}
    for n in NAMES:
        p = rig.data.bones[n].parent
        while p is not None and p.name not in adj:
            p = p.parent
        if p is not None:
            adj[n].add(p.name)
            adj[p.name].add(n)
    D = np.full((len(NAMES), len(NAMES)), 99.0)
    for s in NAMES:
        D[IDX[s], IDX[s]] = 0
        frontier, d = [s], 0
        while frontier:
            d += 1
            nxt = [m for n in frontier for m in adj[n] if D[IDX[s], IDX[m]] > d]
            for m in nxt:
                D[IDX[s], IDX[m]] = d
            frontier = nxt
    return D


def cut_bridges(clips, step=3):
    from mathutils.kdtree import KDTree

    scene = bpy.context.scene
    Wn = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    Vh = np.c_[V, np.ones(nv)]
    tri_e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=2)
    E, e_of_tri = np.unique(tri_e.reshape(-1, 2), axis=0, return_inverse=True)
    e_of_tri = e_of_tri.reshape(-1, 3)
    rest = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    worst = rest.copy()
    R, Ri = rig.matrix_world, rig.matrix_world.inverted()
    pbones = rig.pose.bones
    inv_rest = {n: rig.data.bones[n].matrix_local.inverted() for n in NAMES}
    used = [i for i in range(len(NAMES)) if Wn[:, i].any()]
    for name in clips:
        act = bpy.data.actions[name]
        rig.animation_data.action = act
        for f in range(1, int(act.frame_range[1]) + 1, step):
            scene.frame_set(f)
            P_def = np.zeros((nv, 3))
            for i in used:
                n = NAMES[i]
                M = np.array(R @ pbones[n].matrix @ inv_rest[n] @ Ri)
                P_def += Wn[:, i : i + 1] * (Vh @ M[:3].T)
            worst = np.maximum(worst, np.linalg.norm(P_def[E[:, 0]] - P_def[E[:, 1]], axis=1))
    scene.frame_set(1)
    torn_e = (worst - rest > 0.10 * H) & (worst > 4 * rest)
    cand = np.where(torn_e)[0]
    if len(cand):
        D = bone_hops()
        a, b = Wn[E[cand, 0]], Wn[E[cand, 1]]
        hops = np.einsum("ei,ij,ej->e", a, D, b)
        torn_e[cand[hops < 2.5]] = False
    torn_t = torn_e[e_of_tri].any(1)
    if not torn_t.any():
        return None
    if torn_t.sum() > 0.02 * len(F):
        log(f"bridges: {int(torn_t.sum())} torn triangles, too many to cut")
        return None
    keep = ~torn_t
    a, b, c = WELD[F[keep, 0]], WELD[F[keep, 1]], WELD[F[keep, 2]]
    comp = components(np.concatenate([a, b, c]), np.concatenate([b, c, a]))
    in_face = np.zeros(nv, bool)
    in_face[F[keep].ravel()] = True
    ids, counts = np.unique(comp[in_face], return_counts=True)
    big = ids[counts >= 0.02 * nv]
    touched = np.unique(comp[np.unique(F[torn_t].ravel())])
    small = [p for p in touched if p not in big]
    before = W.copy()
    rows = []
    drop_t = torn_t.copy()
    floating = 0
    body_v = np.where(np.isin(comp, big) & in_face)[0]
    if small and len(body_v):
        tree = KDTree(len(body_v))
        for k, vi in enumerate(body_v):
            tree.insert(V[vi], k)
        tree.balance()
        for p in small:
            verts = np.where((comp == p) & in_face)[0]
            if not len(verts):
                continue
            best = min((tree.find(V[vi]) for vi in verts), key=lambda r: r[2])
            if best[2] > 0.012 * H:
                drop_t |= keep & (comp[F[:, 0]] == p)
                floating += 1
                continue
            W[verts] = W[body_v[best[1]]]
            rows.extend(verts.tolist())
    if rows:
        write_weights(np.array(rows), before)
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.unique(FPOLY[drop_t])], context="FACES")
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()
    if floating:
        log(f"bridges: {floating} floating leftover piece(s) removed")
    return int(torn_t.sum()), len(small) - floating


# ------------------------------------------------------------------ pictures for AI inspection
if PARAMS.get("body_map_png"):
    try:
        if CAM is None:
            CAM = _render_setup()
        if CAM:
            _frame(CAM, MAP["x0"], MAP["x1"], MAP["z0"], MAP["z1"])
            render_png(PARAMS["body_map_png"], 768)
    except Exception as e:
        log(f"body map failed: {e}")

# ------------------------------------------------------------------ test animations
actions = []
CLIP_GROUP = {
    "Idle": "move", "Walk": "move", "Run": "move", "Fly": "move", "Jump": "move", "Crouch": "move",
    "Attack": "action", "Kick": "action", "Hit": "action", "Fall": "action", "RangeOfMotion": "test",
}
ONE_SHOT = {"Fall"}
POSE_FRAMES = []

if PARAMS.get("animations", True):
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    pb = rig.pose.bones
    for p in pb:
        p.rotation_mode = "QUATERNION"

    def world_rot(name, axis, deg):
        rest = rig.data.bones[name].matrix_local.to_quaternion()
        q = Quaternion(Vector(axis), math.radians(deg))
        return rest.inverted() @ q @ rest

    def toward(name, target_dir):
        rest_b = rig.data.bones[name]
        cur = (rest_b.tail_local - rest_b.head_local).normalized()
        q = cur.rotation_difference(Vector(target_dir).normalized())
        rest = rest_b.matrix_local.to_quaternion()
        return rest.inverted() @ q @ rest

    def wr(name, *rots):
        rest = rig.data.bones[name].matrix_local.to_quaternion()
        q = Quaternion()
        for axis, deg in rots:
            q = Quaternion(Vector(axis), math.radians(deg)) @ q
        return rest.inverted() @ q @ rest

    def key(name, frame, q):
        if name not in pb:
            return
        p = pb[name]
        p.rotation_quaternion = q
        p.keyframe_insert("rotation_quaternion", frame=frame)

    def reset(frame):
        for p in pb:
            p.rotation_quaternion = (1, 0, 0, 0)
            p.location = (0, 0, 0)
            p.keyframe_insert("rotation_quaternion", frame=frame)

    def new_action(name):
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        rig.animation_data_create()
        rig.animation_data.action = act
        return act

    def move(frame, world_vec):
        p = pb["Root"]
        p.location = rig.data.bones["Root"].matrix_local.to_3x3().inverted() @ Vector(world_vec)
        p.keyframe_insert("location", frame=frame)

    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    LOW = PARAMS.get("arm_lift") == "low"

    if RIG_TYPE == "humanoid":
        leg = (P["hipL"] - P["ankleL"]).length

        def crouch(frame, deg, side_deg=None):
            for s in ("Left", "Right"):
                d = deg if side_deg is None else side_deg[s]
                key(f"{s}UpperLeg", frame, world_rot(f"{s}UpperLeg", X, -d))
                key(f"{s}LowerLeg", frame, world_rot(f"{s}LowerLeg", X, 2 * d))
                key(f"{s}Foot", frame, world_rot(f"{s}Foot", X, -d))
            return -leg * (1 - math.cos(math.radians(deg)))

        def arms_to(frame, left_dir, right_dir):
            key("LeftUpperArm", frame, toward("LeftUpperArm", left_dir))
            key("RightUpperArm", frame, toward("RightUpperArm", right_dir))

        def overhead(x):
            return ((x * 2.2, -0.25, 0.45) if LOW else (x, -0.18, 0.92))

        new_action("Idle")
        for f, s in ((1, 0), (30, 1), (60, 0)):
            key("UpperTorso", f, world_rot("UpperTorso", X, -2.5 * s))
            key("Head", f, world_rot("Head", X, 3 * s))
            key("LeftUpperArm", f, world_rot("LeftUpperArm", Y, -3 * s))
            key("RightUpperArm", f, world_rot("RightUpperArm", Y, 3 * s))
        actions.append("Idle")

        new_action("Walk")
        for i in range(5):
            f = 1 + i * 8
            ph = math.sin(i * math.pi / 2)
            key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -25 * ph))
            key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 25 * ph))
            key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, 30 * max(0.0, -ph)))
            key("RightLowerLeg", f, world_rot("RightLowerLeg", X, 30 * max(0.0, ph)))
            key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 20 * ph))
            key("RightUpperArm", f, world_rot("RightUpperArm", X, -20 * ph))
            key("UpperTorso", f, world_rot("UpperTorso", Z, 4 * ph))
        actions.append("Walk")

        new_action("Wave")
        up = toward("RightUpperArm", (-0.95, -0.15, 0.2) if LOW else (-0.80, -0.18, 0.58))
        reset(1)
        for f, deg in ((12, 0), (20, 22), (28, -18), (36, 22), (44, 0)):
            key("RightUpperArm", f, up)
            key("RightLowerArm", f, world_rot("RightLowerArm", Y, 55 + deg))
            key("UpperTorso", f, world_rot("UpperTorso", Y, 4))
            key("Head", f, wr("Head", (Y, -4), (Z, -8)))
        reset(48)
        actions.append("Wave")

        new_action("Run")
        for i in range(5):
            f = 1 + i * 5
            ph = math.sin(i * math.pi / 2)
            key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -40 * ph))
            key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 40 * ph))
            key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, 20 + 55 * max(0.0, -ph)))
            key("RightLowerLeg", f, world_rot("RightLowerLeg", X, 20 + 55 * max(0.0, ph)))
            key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 35 * ph))
            key("RightUpperArm", f, world_rot("RightUpperArm", X, -35 * ph))
            key("LeftLowerArm", f, world_rot("LeftLowerArm", X, -70))
            key("RightLowerArm", f, world_rot("RightLowerArm", X, -70))
            key("LowerTorso", f, world_rot("LowerTorso", X, 8))
            key("UpperTorso", f, world_rot("UpperTorso", Z, 6 * ph))
            move(f, (0, 0, 0.03 * H * (1 - abs(ph)) - 0.02 * H))
        actions.append("Run")

        new_action("Jump")
        reset(1)
        move(1, (0, 0, 0))
        move(10, (0, 0, crouch(10, 40)))
        key("LowerTorso", 10, world_rot("LowerTorso", X, 15))
        for s in ("Left", "Right"):
            key(f"{s}UpperArm", 10, world_rot(f"{s}UpperArm", X, 35))
        crouch(16, 0)
        move(16, (0, 0, 0.06 * H))
        key("LowerTorso", 16, world_rot("LowerTorso", X, 0))
        for s, sx in (("Left", 0.75), ("Right", -0.75)) if LOW else (("Left", 0.55), ("Right", -0.55)):
            key(f"{s}UpperArm", 16, toward(f"{s}UpperArm", (sx, -0.40, 0.72)))
        crouch(23, 30)
        move(23, (0, 0, 0.3 * H))
        for s, sx in (("Left", 0.8), ("Right", -0.8)):
            key(f"{s}UpperArm", 23, toward(f"{s}UpperArm", (sx, -0.3, 0.1 if LOW else 0.45)))
        crouch(30, 0)
        move(30, (0, 0, 0))
        for s in ("Left", "Right"):
            key(f"{s}UpperArm", 30, world_rot(f"{s}UpperArm", X, -15))
        move(34, (0, 0, crouch(34, 28)))
        key("LowerTorso", 34, world_rot("LowerTorso", X, 10))
        reset(40)
        move(40, (0, 0, 0))
        actions.append("Jump")

        new_action("Attack")
        reset(1)
        for f, twist, back in ((8, -18, 1.0), (14, 22, 0.0), (20, 22, 0.0)):
            key("UpperTorso", f, world_rot("UpperTorso", Z, twist))
            key("LeftUpperArm", f, world_rot("LeftUpperArm", X, -35))
            key("LeftLowerArm", f, world_rot("LeftLowerArm", X, -100))
            if back:
                key("RightUpperArm", f, world_rot("RightUpperArm", X, 30))
                key("RightLowerArm", f, world_rot("RightLowerArm", X, -110))
            else:
                key("RightUpperArm", f, toward("RightUpperArm", (0.1, -1, 0.15)))
                key("RightLowerArm", f, world_rot("RightLowerArm", X, 0))
        crouch(8, 12)
        crouch(14, 12, {"Left": 18, "Right": 6})
        reset(30)
        actions.append("Attack")

        new_action("LookAround")
        reset(1)
        for f, head, chest in ((14, ((Z, 55),), 10), (26, ((Z, 55),), 10), (44, ((Z, -55),), -10), (56, ((Z, -55),), -10),
                               (70, ((X, -25),), 0), (80, ((X, 25),), 0), (90, ((X, 0),), 0)):
            key("Head", f, wr("Head", *head))
            key("UpperTorso", f, world_rot("UpperTorso", Z, chest))
        reset(96)
        actions.append("LookAround")

        new_action("Nod")
        reset(1)
        for f, deg in ((7, 20), (13, -5), (19, 20), (25, -5), (31, 0)):
            key("Head", f, world_rot("Head", X, deg))
        reset(36)
        actions.append("Nod")
        new_action("HeadShake")
        reset(1)
        for f, deg in ((6, 32), (12, -32), (18, 32), (24, -32), (31, 0)):
            key("Head", f, world_rot("Head", Z, deg))
        reset(36)
        actions.append("HeadShake")

        new_action("Point")
        reset(1)
        for f in (12, 36):
            key("RightUpperArm", f, toward("RightUpperArm", (-0.12, -1, 0.12)))
            key("RightLowerArm", f, world_rot("RightLowerArm", X, -8))
            key("UpperTorso", f, world_rot("UpperTorso", Z, 10))
            key("Head", f, world_rot("Head", Z, -6))
            key("LeftUpperArm", f, world_rot("LeftUpperArm", X, 8))
        reset(48)
        actions.append("Point")

        new_action("Cheer")
        reset(1)
        move(1, (0, 0, 0))
        for f, hop in ((6, 1), (14, 0), (21, 1), (29, 0), (35, 1)):
            arms_to(f, overhead(0.35 + 0.1 * hop), overhead(-0.35 - 0.1 * hop))
            for s in ("Left", "Right"):
                key(f"{s}LowerArm", f, world_rot(f"{s}LowerArm", X, -25 * (1 - hop)))
            key("UpperTorso", f, world_rot("UpperTorso", X, -5))
            key("Head", f, world_rot("Head", X, -10))
            move(f, (0, 0, crouch(f, 18) if not hop else 0.025 * H))
            if hop:
                crouch(f, 0)
        reset(40)
        move(40, (0, 0, 0))
        actions.append("Cheer")

        new_action("Crouch")
        reset(1)
        move(1, (0, 0, 0))
        for f in (22, 38):
            move(f, (0, 0, crouch(f, 62)))
            key("LowerTorso", f, world_rot("LowerTorso", X, 28))
            key("UpperTorso", f, world_rot("UpperTorso", X, 6))
            key("Head", f, world_rot("Head", X, -22))
            arms_to(f, (0.15, -1, 0.05), (-0.15, -1, 0.05))
        reset(60)
        move(60, (0, 0, 0))
        actions.append("Crouch")

        new_action("Dance")
        for i in range(9):
            f = 1 + i * 8
            sd = 1 if i % 2 == 0 else -1
            key("LowerTorso", f, world_rot("LowerTorso", Y, 7 * sd))
            key("UpperTorso", f, wr("UpperTorso", (Y, -11 * sd), (Z, 6 * sd)))
            key("Head", f, world_rot("Head", Y, 8 * sd))
            hi, lo = ("Left", "Right") if sd > 0 else ("Right", "Left")
            x = 1 if hi == "Left" else -1
            key(f"{hi}UpperArm", f, toward(f"{hi}UpperArm", overhead(0.45 * x)))
            key(f"{hi}LowerArm", f, world_rot(f"{hi}LowerArm", X, -20))
            key(f"{lo}UpperArm", f, world_rot(f"{lo}UpperArm", X, -25))
            key(f"{lo}LowerArm", f, world_rot(f"{lo}LowerArm", X, -85))
            move(f, (0, 0, crouch(f, 14)))
            if i < 8:
                mid = f + 4
                move(mid, (0, 0, crouch(mid, 3)))
        actions.append("Dance")

        new_action("Kick")
        reset(1)
        for f, thigh, knee, lean in ((9, -45, 75, -4), (15, -85, 5, -12), (21, -70, 10, -10), (30, -10, 20, 0)):
            key("RightUpperLeg", f, world_rot("RightUpperLeg", X, thigh))
            key("RightLowerLeg", f, world_rot("RightLowerLeg", X, knee))
            key("LowerTorso", f, world_rot("LowerTorso", X, lean))
            key("UpperTorso", f, world_rot("UpperTorso", X, -lean * 0.5))
            key("LeftUpperArm", f, toward("LeftUpperArm", (0.9, -0.3, -0.3)))
            key("RightUpperArm", f, world_rot("RightUpperArm", X, 25))
        reset(36)
        actions.append("Kick")

        new_action("Hit")
        reset(1)
        move(1, (0, 0, 0))
        for f, k in ((5, 1.0), (12, 0.6), (20, 0.15)):
            key("UpperTorso", f, wr("UpperTorso", (X, -20 * k), (Z, 8 * k)))
            key("LowerTorso", f, world_rot("LowerTorso", X, -6 * k))
            key("Head", f, wr("Head", (X, -18 * k), (Y, 6 * k)))
            arms_to(f, (0.7, 0.2 * k, -0.7), (-0.7, 0.2 * k, -0.7))
            move(f, (0, 0.04 * H * k, 0))
        reset(30)
        move(30, (0, 0, 0))
        actions.append("Hit")

        new_action("Fall")
        reset(1)
        move(1, (0, 0, 0))
        key("UpperTorso", 10, world_rot("UpperTorso", X, -12))
        key("Head", 10, world_rot("Head", X, -10))
        arms_to(10, (0.7, 0.1, -0.7), (-0.7, 0.1, -0.7))
        move(10, (0, 0.03 * H, 0))
        move(22, (0, 0.06 * H, crouch(22, 45)))
        key("Root", 22, world_rot("Root", X, -20))
        key("LowerTorso", 22, world_rot("LowerTorso", X, 10))
        for f in (40, 60):
            crouch(f, 8)
            key("Root", f, world_rot("Root", X, -88))
            key("LowerTorso", f, world_rot("LowerTorso", X, 0))
            key("UpperTorso", f, world_rot("UpperTorso", X, 4))
            key("Head", f, world_rot("Head", X, 12))
            arms_to(f, (0.95, 0, 0.3), (-0.95, 0, 0.3))
            move(f, (0, 0.12 * H, 0.06 * H))
        actions.append("Fall")

        new_action("RangeOfMotion")
        reset(1)
        move(1, (0, 0, 0))
        for f, deg in ((12, 60), (24, -60)):
            key("Head", f, world_rot("Head", Z, deg))
        reset(34)
        for f, deg in ((42, 30), (52, -30)):
            key("Head", f, world_rot("Head", X, deg))
        reset(60)
        arms_to(75, (1, 0, 0), (-1, 0, 0))
        arms_to(90, overhead(0.25), overhead(-0.25))
        reset(100)
        arms_to(115, (0.1, -1, 0.1), (-0.1, -1, 0.1))
        arms_to(124, (0.1, -1, 0.1), (-0.1, -1, 0.1))
        for s in ("Left", "Right"):
            key(f"{s}LowerArm", 115, Quaternion())
            key(f"{s}LowerArm", 124, world_rot(f"{s}LowerArm", X, -100))
        reset(132)
        for s in ("Left", "Right"):
            key(f"{s}LowerArm", 142, world_rot(f"{s}LowerArm", X, -120))
        reset(152)
        key("UpperTorso", 160, world_rot("UpperTorso", Z, 30))
        key("UpperTorso", 168, world_rot("UpperTorso", Z, -30))
        key("UpperTorso", 174, Quaternion())
        key("LowerTorso", 174, Quaternion())
        key("LowerTorso", 182, world_rot("LowerTorso", X, 30))
        reset(190)
        key("LeftUpperLeg", 198, world_rot("LeftUpperLeg", X, -75))
        key("LeftLowerLeg", 198, world_rot("LeftLowerLeg", X, 95))
        reset(206)
        key("RightUpperLeg", 214, world_rot("RightUpperLeg", X, -75))
        key("RightLowerLeg", 214, world_rot("RightLowerLeg", X, 95))
        reset(222)
        key("LeftUpperLeg", 228, world_rot("LeftUpperLeg", Y, -35))
        reset(234)
        key("RightUpperLeg", 238, world_rot("RightUpperLeg", Y, 35))
        reset(244)
        actions.append("RangeOfMotion")
        POSE_FRAMES = [("Wave", 20), ("Cheer", 6), ("Jump", 16), ("Crouch", 22), ("Run", 6), ("Attack", 14)]

    elif RIG_TYPE == "bird":
        leg = max((P["hipL"] - P["ankleL"]).length, 0.08 * H)

        def bird_crouch(frame, deg):
            for s in ("Left", "Right"):
                key(f"{s}UpperLeg", frame, world_rot(f"{s}UpperLeg", X, deg))
                key(f"{s}LowerLeg", frame, world_rot(f"{s}LowerLeg", X, -2 * deg))
                key(f"{s}Foot", frame, world_rot(f"{s}Foot", X, deg))
            return -leg * (1 - math.cos(math.radians(deg)))

        def flap(frame, lift_deg):
            # Wings point backward (+Y): swing tail outward (+-X via Z) and lift upward (+Z via -X)
            key("LeftWing", frame, wr("LeftWing", (Z, -0.8 * lift_deg), (X, -0.55 * lift_deg)))
            key("RightWing", frame, wr("RightWing", (Z, 0.8 * lift_deg), (X, -0.55 * lift_deg)))

        new_action("Idle")
        for f, s in ((1, 0), (15, 1), (30, -0.5), (45, 0.6), (60, 0)):
            key("Chest", f, world_rot("Chest", X, -3 * s))
            key("Head", f, wr("Head", (Z, 12 * s), (X, 4 * s)))
            key("Tail", f, world_rot("Tail", X, -6 * s))
        actions.append("Idle")

        new_action("Walk")
        for i in range(5):
            f = 1 + i * 6
            ph = math.sin(i * math.pi / 2)
            key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -32 * ph))
            key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 32 * ph))
            key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, -25 * max(0.0, -ph)))
            key("RightLowerLeg", f, world_rot("RightLowerLeg", X, -25 * max(0.0, ph)))
            # Classic chicken head bob + tail counter-bob
            bob = abs(ph)
            key("Neck", f, world_rot("Neck", X, 12 * bob))
            key("Head", f, world_rot("Head", X, -10 * bob))
            key("Tail", f, world_rot("Tail", X, 8 * ph))
            key("Pelvis", f, world_rot("Pelvis", Z, 5 * ph))
            move(f, (0, 0, 0.025 * H * bob))
        actions.append("Walk")

        new_action("Run")
        for i in range(5):
            f = 1 + i * 4
            ph = math.sin(i * math.pi / 2)
            key("LeftUpperLeg", f, world_rot("LeftUpperLeg", X, -48 * ph))
            key("RightUpperLeg", f, world_rot("RightUpperLeg", X, 48 * ph))
            key("LeftLowerLeg", f, world_rot("LeftLowerLeg", X, -35 * max(0.0, -ph)))
            key("RightLowerLeg", f, world_rot("RightLowerLeg", X, -35 * max(0.0, ph)))
            key("Pelvis", f, world_rot("Pelvis", X, 12))
            key("Neck", f, world_rot("Neck", X, 16 * abs(ph)))
            flap(f, 22 + 12 * abs(ph))
            move(f, (0, 0, 0.04 * H * abs(ph)))
        actions.append("Run")

        new_action("Jump")
        reset(1)
        move(1, (0, 0, 0))
        move(8, (0, 0, bird_crouch(8, 35)))
        bird_crouch(15, 0)
        move(15, (0, 0, 0.25 * H))
        flap(15, 45)
        key("Tail", 15, world_rot("Tail", X, 15))
        move(22, (0, 0, 0.12 * H))
        flap(22, -15)
        move(28, (0, 0, bird_crouch(28, 25)))
        flap(28, 10)
        reset(36)
        move(36, (0, 0, 0))
        actions.append("Jump")

        new_action("Fly")  # looping mid-air wing flap cycle (playful hover / flutter)
        reset(1)
        for f, up_deg, bob_h, leg_deg in (
            (1, -12, 0.10, -28),
            (10, 52, 0.16, -20),
            (19, -18, 0.08, -32),
            (28, 52, 0.16, -20),
            (37, -12, 0.10, -28),
        ):
            flap(f, up_deg)
            key("Chest", f, world_rot("Chest", X, 14 if up_deg > 0 else 8))
            key("Neck", f, world_rot("Neck", X, -12))
            key("Head", f, world_rot("Head", X, -6))
            key("Tail", f, world_rot("Tail", X, -14 if up_deg > 0 else 4))
            for s in ("Left", "Right"):
                key(f"{s}UpperLeg", f, world_rot(f"{s}UpperLeg", X, leg_deg))
                key(f"{s}LowerLeg", f, world_rot(f"{s}LowerLeg", X, 42))
            move(f, (0, 0, bob_h * H))
        actions.append("Fly")

        new_action("Crouch")
        reset(1)
        move(1, (0, 0, 0))
        for f in (18, 34):
            move(f, (0, 0, bird_crouch(f, 52)))
            key("Tail", f, world_rot("Tail", X, -18))
            key("Neck", f, world_rot("Neck", X, -15))
        reset(50)
        move(50, (0, 0, 0))
        actions.append("Crouch")

        new_action("Attack")  # double peck + wing flare
        reset(1)
        for f in (8, 18):
            key("Chest", f, world_rot("Chest", X, 22))
            key("Neck", f, world_rot("Neck", X, 32))
            key("Head", f, world_rot("Head", X, 25))
            key("Tail", f, world_rot("Tail", X, -20))
            flap(f, 28)
        for f in (13, 24):
            key("Chest", f, Quaternion())
            key("Neck", f, Quaternion())
            key("Head", f, Quaternion())
            flap(f, 8)
        reset(32)
        actions.append("Attack")

        new_action("Cheer")  # wing flap celebration
        reset(1)
        for f, up_w in ((7, 42), (14, -10), (21, 42), (28, -10)):
            flap(f, up_w)
            key("Head", f, world_rot("Head", X, -14 if up_w > 0 else 4))
            key("Tail", f, world_rot("Tail", X, -12 if up_w > 0 else 6))
        reset(36)
        actions.append("Cheer")

        new_action("LookAround")
        reset(1)
        for f, deg in ((12, 45), (28, -45), (42, 0)):
            key("Head", f, world_rot("Head", Z, deg))
            key("Neck", f, world_rot("Neck", Z, deg * 0.4))
        reset(52)
        actions.append("LookAround")

        new_action("Fall")
        reset(1)
        move(1, (0, 0, 0))
        for f in (24, 42):
            key("Root", f, world_rot("Root", Y, 85))
            move(f, (0, 0, 0.08 * H))
            flap(f, 25)
        actions.append("Fall")

        new_action("RangeOfMotion")
        reset(1)
        move(1, (0, 0, 0))
        key("Head", 12, world_rot("Head", Z, 45))
        key("Head", 24, world_rot("Head", X, 30))
        reset(34)
        flap(44, 45)
        reset(54)
        key("Tail", 64, world_rot("Tail", X, -28))
        reset(74)
        key("LeftUpperLeg", 84, world_rot("LeftUpperLeg", X, -45))
        reset(94)
        key("RightUpperLeg", 104, world_rot("RightUpperLeg", X, -45))
        reset(116)
        actions.append("RangeOfMotion")
        POSE_FRAMES = [("Idle", 15), ("Walk", 7), ("Fly", 10), ("Jump", 15), ("Attack", 8), ("Cheer", 7)]

    else:  # quadruped
        leg = max((P["FrontL_hip"] - P["FrontL_ankle"]).length, 0.1 * H)

        def quad_crouch(frame, deg):
            for p in ("BackL", "BackR", "FrontL", "FrontR"):
                key(f"{p}UpperLeg", frame, world_rot(f"{p}UpperLeg", X, -deg))
                key(f"{p}LowerLeg", frame, world_rot(f"{p}LowerLeg", X, 2 * deg))
            return -leg * (1 - math.cos(math.radians(deg)))

        new_action("Idle")
        for f, s in ((1, 0), (15, 1), (30, -1), (45, 1), (60, 0)):
            key("Chest", f, world_rot("Chest", X, -2 * abs(s)))
            key("TailBase", f, world_rot("TailBase", Z, 22 * s))
            key("TailTip", f, world_rot("TailTip", Z, 28 * s))
        actions.append("Idle")

        new_action("Walk")
        for i in range(5):
            f = 1 + i * 7
            ph = math.sin(i * math.pi / 2)
            key("FrontLUpperLeg", f, world_rot("FrontLUpperLeg", X, -28 * ph))
            key("BackRUpperLeg", f, world_rot("BackRUpperLeg", X, -28 * ph))
            key("FrontRUpperLeg", f, world_rot("FrontRUpperLeg", X, 28 * ph))
            key("BackLUpperLeg", f, world_rot("BackLUpperLeg", X, 28 * ph))
            key("TailBase", f, world_rot("TailBase", Z, 12 * ph))
        actions.append("Walk")

        new_action("Run")
        for i in range(5):
            f = 1 + i * 4
            ph = math.sin(i * math.pi / 2)
            key("FrontLUpperLeg", f, world_rot("FrontLUpperLeg", X, -42 * ph))
            key("FrontRUpperLeg", f, world_rot("FrontRUpperLeg", X, -36 * ph))
            key("BackLUpperLeg", f, world_rot("BackLUpperLeg", X, 42 * ph))
            key("BackRUpperLeg", f, world_rot("BackRUpperLeg", X, 36 * ph))
            key("Spine", f, world_rot("Spine", X, 12 * ph))
            move(f, (0, 0, 0.04 * H * max(0.0, ph)))
        actions.append("Run")

        new_action("Jump")
        reset(1)
        move(1, (0, 0, 0))
        move(8, (0, 0, quad_crouch(8, 35)))
        quad_crouch(16, 0)
        move(16, (0, 0, 0.25 * H))
        key("Pelvis", 16, world_rot("Pelvis", X, -15))
        move(28, (0, 0, quad_crouch(28, 25)))
        reset(36)
        move(36, (0, 0, 0))
        actions.append("Jump")

        new_action("Crouch")
        reset(1)
        move(1, (0, 0, 0))
        for f in (18, 34):
            move(f, (0, 0, quad_crouch(f, 48)))
        reset(50)
        move(50, (0, 0, 0))
        actions.append("Crouch")

        new_action("Attack")
        reset(1)
        key("Chest", 10, world_rot("Chest", X, 15))
        key("Head", 10, world_rot("Head", X, -12))
        key("FrontLUpperLeg", 10, world_rot("FrontLUpperLeg", X, -45))
        key("FrontRUpperLeg", 10, world_rot("FrontRUpperLeg", X, -45))
        reset(28)
        actions.append("Attack")

        new_action("LookAround")
        reset(1)
        for f, deg in ((12, 40), (28, -40)):
            key("Head", f, world_rot("Head", Z, deg))
        reset(44)
        actions.append("LookAround")

        new_action("Fall")
        reset(1)
        move(1, (0, 0, 0))
        for f in (24, 42):
            key("Root", f, world_rot("Root", Y, 88))
            move(f, (0, 0, 0.08 * H))
        actions.append("Fall")

        new_action("RangeOfMotion")
        reset(1)
        move(1, (0, 0, 0))
        key("Head", 12, world_rot("Head", Z, 45))
        key("TailBase", 26, world_rot("TailBase", Z, 40))
        key("FrontLUpperLeg", 42, world_rot("FrontLUpperLeg", X, -50))
        key("BackLUpperLeg", 56, world_rot("BackLUpperLeg", X, -50))
        reset(72)
        actions.append("RangeOfMotion")
        POSE_FRAMES = [("Idle", 15), ("Walk", 8), ("Run", 5), ("Jump", 16), ("Crouch", 18), ("Attack", 10)]

    for name in actions:
        for fc in bpy.data.actions[name].fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    bpy.ops.object.mode_set(mode="OBJECT")
    if PARAMS.get("cut_bridges", True):
        try:
            torn_n = cut_bridges(actions)
            if torn_n:
                log(f"bridges cut: {torn_n[0]} triangles torn by the animations removed, "
                    f"{torn_n[1]} loose pieces now follow one bone")
                notes.append("pontes entre membros cortadas")
        except Exception as e:
            log(f"bridge check failed: {e}")

    if CAM and PARAMS.get("poses_png"):
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
            pad = 0.25 * H
            yaw = 0.0 if RIG_TYPE == "humanoid" else 36.0
            span = max(MAP["x1"] - MAP["x0"], Y_SPAN)
            _frame(CAM, cx - span / 2 - pad, cx + span / 2 + pad, MAP["z0"] - 0.05 * H, MAP["z1"] + pad, yaw_deg=yaw)
            tiles = []
            for name, frame in POSE_FRAMES:
                rig.animation_data.action = bpy.data.actions[name]
                scene.frame_set(frame)
                tile = PARAMS["poses_png"] + f".{name}.png"
                render_png(tile, 384)
                tiles.append(tile)
            imgs = [np.array(bpy.data.images.load(t).pixels[:]).reshape(384, 384, 4) for t in tiles]
            strip = bpy.data.images.new("poses", 384 * len(imgs), 384)
            strip.pixels = np.concatenate(imgs, axis=1).ravel()
            strip.filepath_raw = PARAMS["poses_png"]
            strip.file_format = "PNG"
            strip.save()
            for t in tiles:
                os.remove(t)
            scene.frame_set(1)
        except Exception as e:
            log(f"pose pictures failed: {e}")
    rig.animation_data.action = bpy.data.actions["Idle"]
    for name in actions:
        tr = rig.animation_data.nla_tracks.new()
        tr.name = name
        tr.strips.new(name, 1, bpy.data.actions[name])
    rig.animation_data.action = None
    bpy.ops.object.mode_set(mode="OBJECT")

# ------------------------------------------------------------------ export
for o in list(bpy.context.scene.objects):
    if o.type == "CAMERA":
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(
    filepath=OUT,
    export_format="GLB",
    export_yup=True,
    export_skins=True,
    export_animations=True,
    export_animation_mode="NLA_TRACKS",
    export_force_sampling=True,
    export_def_bones=False,
)

print("RIG_RESULT " + json.dumps({
    "rig_type": RIG_TYPE,
    "vision_rig": bool(RIG_INFO.get("vision_used")),
    "bones": len(arm_data.bones),
    "detected": detected,
    "notes": notes,
    "heat_weights": heat_ok,
    "distance_filled": int(len(missing)),
    "vertices": nv,
    "animations": actions,
    "clips": [{"name": n, "group": CLIP_GROUP.get(n, "gesture"), "loop": n not in ONE_SHOT,
               "frames": int(bpy.data.actions[n].frame_range[1])} for n in actions],
    "height": round(float(H), 4),
    "joints": {k: [round(x, 4) for x in v[:]] for k, v in P.items() if isinstance(v, Vector)},
    "body_map": {k: round(v, 5) for k, v in MAP.items()},
    "poses": [n for n, _ in POSE_FRAMES] if actions else [],
    "loose_pieces": int(islands_n[0]),
    "regions": regions_done,
    "arm_lift": PARAMS.get("arm_lift") or "normal",
}), flush=True)
