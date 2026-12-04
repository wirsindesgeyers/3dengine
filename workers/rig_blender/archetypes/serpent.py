"""Limbless body (`serpent`: snakes, worms, eels) skeleton archetype."""

from __future__ import annotations

import math

import numpy as np

from rig_weights import voxel_heat_weights

NAME = "serpent"
ROLL_TYPE = "GLOBAL_POS_Z"


def serpent_frame(ctx) -> dict | None:
    """Centerline of a long limbless body from geodesic level sets (Lazarus & Verroust 1999)."""
    weld, pos, offs, nbr, lens = ctx.surface_graph()
    nw = len(pos)
    d0 = ctx.dijkstra(int(np.argmin(pos[:, 2])), offs, nbr, lens, nw)
    reach = np.isfinite(d0)
    if reach.sum() < 0.6 * nw:
        best = None
        left = np.ones(nw, bool)
        while left.sum() > 0.2 * nw:
            s = int(np.argmax(left))
            d = ctx.dijkstra(s, offs, nbr, lens, nw)
            r = np.isfinite(d)
            if best is None or r.sum() > best[1].sum():
                best = (d, r)
            left &= ~r
        d0, reach = best
    a = int(np.argmax(np.where(reach, d0, -1)))
    da = ctx.dijkstra(a, offs, nbr, lens, nw)
    b = int(np.argmax(np.where(reach, da, -1)))
    db = ctx.dijkstra(b, offs, nbr, lens, nw)
    L_geo = float(da[b])
    if not np.isfinite(L_geo) or L_geo < 1e-6:
        return None
    t = np.full(nw, np.nan)
    t[reach] = np.clip(0.5 * (da[reach] / L_geo + (1.0 - db[reach] / L_geo)), 0.0, 1.0)
    bins = 96
    idx = np.minimum(np.floor(np.nan_to_num(t, nan=-1) * bins), bins - 1).astype(np.int64)
    cen = np.full((bins, 3), np.nan)
    rad = np.full(bins, np.nan)
    for k in range(bins):
        m = idx == k
        if m.sum() < 3:
            continue
        c = pos[m].mean(0)
        cen[k] = c
        rad[k] = float(np.median(np.linalg.norm(pos[m] - c, axis=1)))
    ok = ~np.isnan(rad)
    if ok.sum() < bins * 0.7:
        return None
    ks = np.arange(bins)
    for j in range(3):
        cen[:, j] = np.interp(ks, ks[ok], cen[ok, j])
    rad = np.interp(ks, ks[ok], rad[ok])
    for _ in range(3):
        cen[1:-1] = 0.25 * cen[:-2] + 0.5 * cen[1:-1] + 0.25 * cen[2:]
    cen[0], cen[-1] = pos[a], pos[b]
    seg = np.linalg.norm(np.diff(cen, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    length = float(arc[-1])
    mean_r = float(np.median(rad))
    end_n = max(3, bins // 8)
    if rad[:end_n].mean() < rad[-end_n:].mean():
        cen, rad, t = cen[::-1].copy(), rad[::-1].copy(), 1 - t
        arc = length - arc[::-1]
        a, b = b, a
    slice_spread = np.array([
        float(np.std(np.linalg.norm(pos[idx == k] - cen[k], axis=1)) / max(rad[k], 1e-9))
        for k in range(bins)
        if (idx == k).sum() >= 6
    ])
    fused_ratio = float((slice_spread > 0.55).mean()) if len(slice_spread) else 0.0
    near_c = cen[np.clip(np.floor(np.nan_to_num(t, nan=0) * bins).astype(np.int64), 0, bins - 1)]
    near_r = rad[np.clip(np.floor(np.nan_to_num(t, nan=0) * bins).astype(np.int64), 0, bins - 1)]
    far = (np.linalg.norm(pos - near_c, axis=1) > 2.4 * near_r + 0.02 * length) & reach
    # Side branches (legs, arms, wings): how far a surface point sits off the shortest way between the two ends.
    # Half the tube's girth at most on a limbless body; the length of the limb on anything with limbs.
    off_path = 0.5 * (da[reach] + db[reach] - L_geo)
    tri = ctx.V[ctx.F]
    on = reach[weld[ctx.F[:, 0]]]
    area = 0.5 * np.linalg.norm(np.cross(tri[on, 1] - tri[on, 0], tri[on, 2] - tri[on, 0]), axis=1).sum()
    return {
        "centerline": cen, "radius": rad, "arc": arc, "length": length, "mean_r": mean_r,
        "elongation": length / max(2 * mean_r, 1e-9), "protruding": float(far.sum() / max(reach.sum(), 1)),
        "branch": float(np.percentile(off_path, 99) / L_geo),
        "slender": float(2 * math.pi * L_geo**2 / max(area, 1e-12)),  # length / radius of a tube of equal area
        "fused_ratio": fused_ratio,
        "t_weld": t, "weld": weld, "pos": pos, "reach": reach,
    }


def looks_serpent(ctx, fr: dict | None) -> bool:
    # `branch` and `slender` keep legged animals out: a long trunk with a thin tail passes the other three.
    # Measured on the hard set: snakes and worms branch 0.02-0.04, slender 53-79; four-legged animals
    # branch 0.23-0.32 (a rat, whose legs are short next to its tail: 0.085, slender 21).
    return (
        fr is not None and fr["elongation"] > 7.0 and fr["protruding"] < 0.04 and fr["length"] > 2.2 * ctx.H
        and fr["branch"] < 0.06 and fr["slender"] > 28.0
    )


def detect(ctx) -> dict | None:
    preset = str(ctx.params.get("preset") or "").lower()
    if preset in ("roblox", "character"):
        return None
    try:
        fr = serpent_frame(ctx)
    except Exception as e:  # never let the tube test break the other archetypes
        ctx.log(f"serpent test failed: {e}")
        return None
    if fr is not None:
        ctx.log(f"serpent test: elongation={fr['elongation']:.1f}, protruding={fr['protruding']:.3f}, "
                f"length/H={fr['length'] / ctx.H:.2f}, branch={fr['branch']:.3f}, slender={fr['slender']:.0f}")
    return {"frame": fr} if looks_serpent(ctx, fr) else None


def joints(ctx, detected_info: dict | None = None) -> dict:
    from mathutils import Vector

    H, X_SPAN, Y_SPAN = ctx.H, ctx.X_SPAN, ctx.Y_SPAN
    xmin, xmax, ymin, ymax, zmin, cx = ctx.xmin, ctx.xmax, ctx.ymin, ctx.ymax, ctx.zmin, ctx.cx

    fr = (detected_info or {}).get("frame") if detected_info else None
    if fr is None:
        fr = serpent_frame(ctx)
    if fr is None:
        ax = int(np.argmax([X_SPAN, Y_SPAN]))
        lo, hi = (xmin, xmax) if ax == 0 else (ymin, ymax)
        cen = np.zeros((96, 3))
        cen[:, ax] = np.linspace(lo, hi, 96)
        cen[:, 1 - ax] = cx if ax == 1 else (ymin + ymax) / 2
        cen[:, 2] = zmin + 0.4 * H
        fr = {
            "centerline": cen, "radius": np.full(96, 0.3 * H), "arc": np.linspace(0, hi - lo, 96),
            "length": hi - lo, "mean_r": 0.3 * H, "elongation": 0.0, "protruding": 1.0, "fused_ratio": 0.0,
            "t_weld": None,
        }
        detected, notes = False, ["corpo não é um tubo único: corrente reta ao longo do comprimento"]
    else:
        detected = looks_serpent(ctx, fr)
        notes = [f"corpo sem patas: {fr['length']:.2f} de comprimento, {fr['elongation']:.0f}x mais longo que grosso"]
        if fr.get("fused_ratio", 0.0) > 0.08:
            notes.append("voltas encostadas/fundidas na malha: gere em S aberto sem cruzamentos para deformação mais limpa")
    cen, arc, rad, L = fr["centerline"], fr["arc"], fr["radius"], fr["length"]

    d = np.diff(cen[::4], axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    flat = np.linalg.norm(d[:, :2], axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    dh = np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi) * np.minimum(flat[1:], flat[:-1]) ** 2
    turn = float(np.degrees(dh.sum()))
    segments = int(np.clip(math.ceil(turn / 25.0), 14, 28))
    mid = int(round(segments * 0.43))
    notes.append(f"{segments} ossos no corpo (curvatura total {turn:.0f}°)")

    def at(s):
        return Vector([float(np.interp(s * L, arc, cen[:, j])) for j in range(3)])

    n = len(rad)
    lo, hi = max(2, n // 30), max(4, n // 6)
    k_head = lo + int(np.argmax(rad[lo : hi // 2 + lo]))
    k = k_head + int(np.argmin(rad[k_head:hi]))
    head_s = float(np.clip(arc[k] / L, 0.04, 0.16)) if rad[k_head] > 1.12 * rad[k] else 0.08
    jts = {"head_top": at(0.0), "neck": at(head_s)}
    u = np.linspace(0, 1, segments + 1)
    s = head_s + (1 - head_s) * (0.65 * u + 0.35 * u ** 1.4)
    for i, si in enumerate(s):
        jts[f"body{i:02d}"] = at(float(si))
    c = cen.mean(0)
    jts["root"] = Vector((float(c[0]), float(c[1]), zmin))
    return {
        "rig_type": NAME,
        "detected": bool(detected),
        "notes": notes,
        "joints": jts,
        "frame": fr,
        "head_s": head_s,
        "body_s": s.tolist(),
        "segments": segments,
        "mid": mid,
    }


def bones(ctx, rig_info: dict, add_bone) -> None:
    from mathutils import Vector

    P = rig_info["joints"]
    H = ctx.H
    segments = rig_info["segments"]
    mid = rig_info["mid"]
    add_bone("Root", P["root"], P["root"] + Vector((0, 0, 0.1 * H)), deform=False)
    parent = "Root"
    for i in range(mid, 0, -1):
        name = f"Body{i:02d}"
        add_bone(name, P[f"body{i:02d}"], P[f"body{i - 1:02d}"], parent, connect=parent != "Root")
        parent = name
    add_bone("Head", P["neck"], P["head_top"], "Body01", connect=True)
    parent = "Root"
    for i in range(mid + 1, segments + 1):
        name = f"Body{i:02d}"
        add_bone(name, P[f"body{i - 1:02d}"], P[f"body{i:02d}"], parent, connect=parent != "Root")
        parent = name


def torso_bone(ctx, rig_info: dict, z: float, y: float | None = None) -> str:
    P = rig_info["joints"]
    segments = rig_info["segments"]
    q_y = y is None
    best, best_d = "Body01", 1e18
    for i in range(segments):
        j = P[f"body{i:02d}"]
        d = (j.z - z) ** 2 if q_y else (j.y - y) ** 2 + (j.z - z) ** 2
        if d < best_d:
            best, best_d = f"Body{i + 1:02d}", d
    return best


def _spine_weights(wctx) -> bool:
    """Skin a limbless body by C2 uniform cubic B-spline along geodesic `t_v` (max 4 bones/vert)."""
    from mathutils.kdtree import KDTree

    ctx = wctx.ctx
    rig_info = wctx.rig_info
    V, body = wctx.V, wctx.body
    fr = rig_info["frame"]
    head_s, s = rig_info["head_s"], np.asarray(rig_info["body_s"])
    segments = rig_info["segments"]
    if fr.get("t_weld") is None:
        ax = int(np.argmax([ctx.X_SPAN, ctx.Y_SPAN]))
        c = fr["centerline"]
        t_v = (V[:, ax] - c[0, ax]) / (c[-1, ax] - c[0, ax] + 1e-12)
    else:
        t_v = fr["t_weld"][fr["weld"]]
        bad = np.where(np.isnan(t_v))[0]
        if len(bad):
            good = np.where(~np.isnan(t_v))[0]
            tree = KDTree(len(good))
            for k, vi in enumerate(good):
                tree.insert(V[vi], k)
            tree.balance()
            for vi in bad:
                t_v[vi] = t_v[good[tree.find(V[vi])[1]]]
    t_v = np.clip(t_v, 0, 1)
    names = ["Head"] + [f"Body{i + 1:02d}" for i in range(segments)]
    M = len(names)
    centres = np.concatenate([[0.65 * head_s], (s[:-1] + s[1:]) / 2])
    centres[-1] = s[-1]
    u_v = np.interp(t_v, centres, np.arange(M, dtype=np.float64))
    i0 = np.clip(np.floor(u_v).astype(np.int64), 0, max(0, M - 2))
    x = u_v - i0
    b_m1 = ((1.0 - x) ** 3) / 6.0
    b_0 = (3.0 * x ** 3 - 6.0 * x ** 2 + 4.0) / 6.0
    b_p1 = (-3.0 * x ** 3 + 3.0 * x ** 2 + 3.0 * x + 1.0) / 6.0
    b_p2 = (x ** 3) / 6.0

    vg = {n: body.vertex_groups[n] for n in names}
    for vi in range(len(V)):
        base = int(i0[vi])
        acc = {}
        for off, bw in ((-1, float(b_m1[vi])), (0, float(b_0[vi])), (1, float(b_p1[vi])), (2, float(b_p2[vi]))):
            bk = min(M - 1, max(0, base + off))
            acc[bk] = acc.get(bk, 0.0) + bw
        for bk, bw in acc.items():
            if bw > 1e-4:
                vg[names[bk]].add([vi], bw, "REPLACE")
    ctx.log(f"serpent weights: {len(V)} vertices skinned with C2 B-spline along spine ({M} bones)")
    return True


def weights(wctx, prepare: bool = False):
    if prepare:
        if wctx.ctx.params.get("serpent_skin", "spine") == "spine":
            return _spine_weights(wctx)
        return voxel_heat_weights(wctx)
    return None


def clips(ctx, rig_info: dict, anim) -> tuple[list[str], list[tuple[str, int]]]:
    import bpy
    from mathutils import Quaternion, Vector

    rig, pb = anim.rig, anim.pb
    Y, Z, X = anim.Y, anim.Z, anim.X
    wr, key, reset, new_action, move = anim.wr, anim.key, anim.reset, anim.new_action, anim.move

    segments = rig_info["segments"]
    mid = rig_info["mid"]
    BODY = [f"Body{i:02d}" for i in range(1, segments + 1)]
    NB = len(BODY)
    actions: list[str] = []

    def lift_axis(n):
        b = rig.data.bones[n]
        d = (b.tail_local - b.head_local).normalized()
        a = d.cross(Vector(Z))
        return a.normalized() if a.length > 1e-6 else Vector(X)

    def per_bone(d):
        if not d:
            return d
        out = {}
        for k, deg in d.items():
            if k.startswith("F"):
                i = int(k[1:])
                lo, hi = round((i - 1) * NB / 14), max(round(i * NB / 14), round((i - 1) * NB / 14) + 1)
                span_n = max(1, hi - lo)
                for n in BODY[lo:hi]:
                    out[n] = out.get(n, 0.0) + deg / span_n
            else:
                out[k] = deg
        return out

    def flat_dir(n):
        b = rig.data.bones[n]
        d = b.tail_local - b.head_local
        return math.atan2(d.y, d.x)

    def flatness(n):
        b = rig.data.bones[n]
        d = b.tail_local - b.head_local
        return math.hypot(d.x, d.y) / max(d.length, 1e-9)

    def spose(frame, yaw=None, lift=None):
        yaw, lift = per_bone(yaw), per_bone(lift)
        req_neck_lift = sum(abs(v) for k, v in (lift or {}).items() if k != "Head")
        act_neck_lift = sum(abs(v) * flatness(k) for k, v in (lift or {}).items() if k != "Head")
        head_lift_scale = (act_neck_lift / req_neck_lift) if req_neck_lift > 1e-3 else flatness("Head")
        for n in BODY + ["Head"]:
            rots = []
            if lift and lift.get(n):
                scale = head_lift_scale if n == "Head" else flatness(n)
                rots.append((lift_axis(n), lift[n] * scale))
            if yaw and yaw.get(n):
                rots.append((Z, yaw[n]))
            key(n, frame, wr(n, *rots) if rots else Quaternion())

    def rest_bend():
        out = {}
        for i, n in enumerate(BODY):
            if i == mid - 1:
                continue
            if i == mid:
                ref = flat_dir(BODY[mid - 1]) + math.pi
                a = math.degrees((flat_dir(n) - ref + math.pi) % (2 * math.pi) - math.pi)
                w = min(flatness(n), flatness(BODY[mid - 1])) ** 2
                half = max(-24.0, min(24.0, a)) * w * 0.5
                out[BODY[mid - 1]] = -half
                out[n] = half
                continue
            ref = flat_dir(BODY[i + 1] if i < mid else BODY[i - 1])
            a = math.degrees((flat_dir(n) - ref + math.pi) % (2 * math.pi) - math.pi)
            w = min(flatness(n), flatness(BODY[i + 1] if i < mid - 1 else BODY[max(i - 1, 0)])) ** 2
            out[n] = max(-24.0, min(24.0, a)) * w
        return out

    REST_BEND = rest_bend()

    amp_scale = float(ctx.params.get("serpent_amp_scale", 1.0))

    def wave(phase, amp, periods, taper=0.35, straighten=0.0):
        yaw = {}
        max_net = 30.0
        for i, n in enumerate(BODY):
            a = amp * amp_scale * (1 - taper + taper * min(1.0, 2.5 * i / NB))
            a *= flatness(n)
            if i in (mid - 1, mid):
                a *= 0.5
            sign = 1 if i < mid else -1
            raw = sign * a * math.sin(phase - 2 * math.pi * periods * i / NB) - straighten * REST_BEND.get(n, 0.0)
            yaw[n] = max(-max_net, min(max_net, raw))
        head_yaw = -0.55 * (yaw[BODY[0]] + yaw[BODY[1]] + straighten * (REST_BEND.get(BODY[0], 0) + REST_BEND.get(BODY[1], 0)))
        yaw["Head"] = max(-22.0, min(22.0, head_yaw))
        return yaw

    def _center_root(keyed, keep_floor=False):
        names = BODY + ["Head"]
        rest_heads = [rig.data.bones[n].head_local for n in names]
        rest_c = sum(rest_heads, Vector()) / len(names)
        rest_min_z = min(v.z for v in rest_heads)
        shift = []
        for f in keyed:
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            cur_heads = [pb[n].head for n in names]
            c = sum(cur_heads, Vector()) / len(names)
            dz = max(0.0, rest_min_z - min(v.z for v in cur_heads)) if keep_floor else 0.0
            shift.append(Vector((rest_c.x - c.x, rest_c.y - c.y, dz)))
        for f, d in zip(keyed, shift):
            move(f, d)

    def wave_cycle(name, frames, pose_fn, step=2, keep_floor=False):
        new_action(name)
        keyed = list(range(1, frames + 2, step))
        for f in keyed:
            yaw_d, lift_d = pose_fn(2 * math.pi * (f - 1) / frames)
            spose(f, yaw_d, lift_d)
        _center_root(keyed, keep_floor=keep_floor)
        actions.append(name)

    def cycle(name, frames, amp, periods, lift=None, step=2, straighten=0.0):
        wave_cycle(
            name, frames,
            lambda ph: (wave(ph, amp, periods, straighten=straighten), lift),
            step=step,
        )

    def sidewind_pose(phase):
        yaw = wave(phase, 12.5, 1.25, straighten=1.0)
        lift = {}
        for i, n in enumerate(BODY):
            a_v = 7.5 * amp_scale * flatness(n)
            if i in (mid - 1, mid):
                a_v *= 0.5
            sign = 1 if i < mid else -1
            lift[n] = max(-14.0, min(14.0, sign * a_v * math.sin((phase - math.pi / 2) - 2 * math.pi * 1.25 * i / NB)))
        return yaw, lift

    def concertina_pose(phase):
        yaw = {}
        max_net = 26.0
        for i, n in enumerate(BODY):
            u_i = i / max(1, NB - 1)
            bunch = 0.5 * (1.0 + math.sin(phase - math.pi * u_i))
            a = 16.0 * amp_scale * bunch * flatness(n)
            if i in (mid - 1, mid):
                a *= 0.5
            sign = 1 if i < mid else -1
            s_curv = math.sin(2.0 * math.pi * 2.0 * u_i + 0.35 * math.cos(phase))
            raw = sign * a * s_curv - REST_BEND.get(n, 0.0)
            yaw[n] = max(-max_net, min(max_net, raw))
        head_yaw = -0.45 * (yaw[BODY[0]] + yaw[BODY[1]] + REST_BEND.get(BODY[0], 0) + REST_BEND.get(BODY[1], 0))
        yaw["Head"] = max(-20.0, min(20.0, head_yaw))
        ext = 0.5 * (1.0 - math.sin(phase))
        lift = {"F2": 4.0 * ext * amp_scale, "F1": 5.0 * ext * amp_scale, "Head": -6.0 * ext * amp_scale}
        return yaw, lift

    rear = {"F4": 14, "F3": 18, "F2": 14, "F1": 8, "Head": -34}
    cycle("Idle", 60, 3.5, 0.8, lift={"F3": 6, "F2": 6, "F1": 4, "Head": -10})
    cycle("Walk", 40, 14.0, 1.25, straighten=1.0)
    cycle("Run", 24, 19.0, 1.4, straighten=1.0)
    wave_cycle("Sidewinding", 36, sidewind_pose, keep_floor=True)
    wave_cycle("Concertina", 48, concertina_pose, keep_floor=True)

    new_action("Attack")
    spose(1)
    spose(10, {"F4": 18, "F3": -22, "F2": 20, "F1": -10, "Head": 0}, rear)
    spose(15, {}, {"F4": 8, "F3": 6, "F2": -4, "F1": -10, "Head": -4})
    spose(20, {}, {"F4": 8, "F3": 6, "F2": -4, "F1": -10, "Head": -4})
    spose(34)
    actions.append("Attack")

    new_action("Hit")
    spose(1)
    spose(5, {"F1": -20, "F2": -16, "F3": -10, "Head": 8}, {"F2": 10, "F1": 8, "Head": -12})
    spose(22)
    actions.append("Hit")

    new_action("LookAround")
    spose(1, {}, rear)
    for f, deg in ((12, 32), (28, -32)):
        spose(f, {"F2": deg * 0.25, "F1": deg * 0.35, "Head": deg * 0.40}, rear)
    spose(44, {}, rear)
    actions.append("LookAround")

    new_action("Fall")
    reset(1)
    move(1, (0, 0, 0))
    cen = rig_info["frame"]["centerline"]
    ax = Vector((cen[-1] - cen[0]).tolist())
    ax.z = 0
    ax = ax.normalized() if ax.length > 1e-6 else Vector(Y)
    thick = 2.2 * float(rig_info["frame"]["mean_r"])
    for f, roll, curl in ((14, 70, 18), (30, 175, 8), (40, 175, 4)):
        spose(f, {n: curl * 14 / NB * (1 if i % 2 else -1) for i, n in enumerate(BODY)})
        key("Root", f, wr("Root", (ax, roll)))
        move(f, (0, 0, thick * min(1.0, roll / 175)))
    actions.append("Fall")

    new_action("RangeOfMotion")
    spose(1)
    f = 1
    for n in BODY[::3] + ["Head"]:
        f += 10
        spose(f, {n: 28})
        f += 10
        spose(f, {}, {n: 24})
    spose(f + 12)
    actions.append("RangeOfMotion")
    pose_frames = [("Idle", 15), ("Walk", 11), ("Run", 7), ("Attack", 10), ("Hit", 5), ("LookAround", 12)]
    return actions, pose_frames


def pose_camera_setup(ctx, rig_info: dict, cam, frame_fn) -> float | None:
    from mathutils import Vector

    elev, yaw_r = math.radians(58), math.radians(30)
    view = Vector((-math.sin(yaw_r) * math.cos(elev), math.cos(yaw_r) * math.cos(elev), -math.sin(elev)))
    ctr = Vector(((ctx.xmin + ctx.xmax) / 2, (ctx.ymin + ctx.ymax) / 2, ctx.zmin + 0.3 * ctx.H))
    dist = 10 * max(ctx.H, ctx.X_SPAN, ctx.Y_SPAN)
    cam.location = ctr - dist * view
    cam.rotation_euler = (math.pi / 2 - elev, 0, yaw_r)
    cam.data.ortho_scale = 1.25 * max(ctx.X_SPAN, ctx.Y_SPAN, 0.85 * rig_info["frame"]["length"])
    cam.data.clip_end = 4 * dist
    return None
