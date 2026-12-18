"""Shared skinning, weight clean-up, bridge cutting, and rig quality checks."""

from __future__ import annotations

import numpy as np


def smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tube_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray, rw: float, rd: float, r_end: float = 1.0):
    ab = b - a
    t = ((pts - a) @ ab) / max(ab @ ab, 1e-12)
    off = pts - (a + np.clip(t, 0, 1)[:, None] * ab)
    d = np.sqrt((off[:, 0] / rw) ** 2 + (off[:, 1] / rd) ** 2 + (off[:, 2] / rw) ** 2)
    return np.where(t <= r_end, d, 0.0)


def welded_graph(V: np.ndarray, F: np.ndarray, H: float):
    key = np.round((V - V.min(0)) / (1e-5 * H)).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    a, b, c = weld[F[:, 0]], weld[F[:, 1]], weld[F[:, 2]]
    return weld, np.concatenate([a, b, c]), np.concatenate([b, c, a])


class SkinContext:
    """Holds live vertex weights matrix `W` and mesh topology for clean-up & bridge removal."""

    def __init__(self, ctx, rig, rig_info: dict, archetype) -> None:
        self.ctx = ctx
        self.rig = rig
        self.body = ctx.body
        self.arm_data = rig.data
        self.rig_info = rig_info
        self.archetype = archetype

        self.V = ctx.V
        self.F = ctx.F
        self.FPOLY = ctx.FPOLY
        self.nv = ctx.nv
        self.H = ctx.H

        self.deform = [b for b in self.arm_data.bones if b.use_deform]
        self.groups = {
            b.name: self.body.vertex_groups.get(b.name) or self.body.vertex_groups.new(name=b.name)
            for b in self.deform
        }
        self.NAMES = [b.name for b in self.deform]
        self.IDX = {n: i for i, n in enumerate(self.NAMES)}
        self.ARM_BONES = [n for n in self.NAMES if any(k in n for k in ("Arm", "Hand", "Wing"))]
        self.LEG_BONES = [n for n in self.NAMES if any(k in n for k in ("Leg", "Foot"))]

        self.W = np.zeros((self.nv, len(self.NAMES)))
        self.W_START = self.W.copy()
        self.WELD, self.E0, self.E1 = welded_graph(self.V, self.F, self.H)
        self.NW = int(self.WELD.max()) + 1

    def read_groups(self) -> None:
        self.W.fill(0.0)
        gname = {g.index: g.name for g in self.body.vertex_groups}
        for v in self.body.data.vertices:
            for g in v.groups:
                i = self.IDX.get(gname[g.group])
                if i is not None:
                    self.W[v.index, i] = g.weight
        self.W_START = self.W.copy()

    def fill_missing_by_distance(self) -> int:
        total = np.zeros(self.nv)
        for v in self.body.data.vertices:
            total[v.index] = sum(g.weight for g in v.groups)
        missing = np.where(total < 1e-3)[0]
        if len(missing):
            heads = np.array([b.head_local[:] for b in self.deform])
            tails = np.array([b.tail_local[:] for b in self.deform])
            seg = tails - heads
            seg_len2 = np.maximum((seg ** 2).sum(1), 1e-12)
            pts = self.V[missing]
            t = np.clip(((pts[:, None, :] - heads[None]) * seg[None]).sum(-1) / seg_len2[None], 0, 1)
            closest = heads[None] + t[..., None] * seg[None]
            d = np.linalg.norm(pts[:, None, :] - closest, axis=-1) + 1e-4 * self.H
            order = np.argsort(d, axis=1)[:, :2]
            for row, vi in enumerate(missing):
                w = 1.0 / d[row, order[row]] ** 4
                w /= w.sum()
                for k, bi in enumerate(order[row]):
                    self.body.vertex_groups[self.deform[bi].name].add([int(vi)], float(w[k]), "REPLACE")
        return int(len(missing))

    def torso_bone(self, z: float, y: float | None = None) -> str:
        return self.archetype.torso_bone(self.ctx, self.rig_info, z, y)

    def components(self, e0=None, e1=None) -> np.ndarray:
        lab = np.arange(self.NW)
        if e0 is None:
            e0, e1 = self.E0, self.E1
        for _ in range(200):
            m = np.minimum(lab[e0], lab[e1])
            new = lab.copy()
            np.minimum.at(new, e0, m)
            np.minimum.at(new, e1, m)
            new = new[new]
            if np.array_equal(new, lab):
                break
            lab = new
        return lab[self.WELD]

    def hand_back(self, vs: np.ndarray, frac: np.ndarray, cols: list[int], fallback: int) -> None:
        if not len(vs):
            return
        leak = self.W[np.ix_(vs, cols)] * frac[:, None]
        total = leak.sum(1)
        ok = total > 1e-4
        vs, leak, total = vs[ok], leak[ok], total[ok]
        if not len(vs):
            return
        self.W[np.ix_(vs, cols)] -= leak
        other = self.W[vs].copy()
        other[:, cols] = 0
        best = np.argmax(other, axis=1)
        best[other.max(1) < 1e-6] = fallback
        self.W[vs, best] += total

    def write_weights(self, rows: np.ndarray, before: np.ndarray) -> None:
        if not len(rows):
            return
        self.W[rows] /= np.maximum(self.W[rows].sum(1, keepdims=True), 1e-9)
        # looked up by name every time: the handles made in __init__ go stale once the heat weights were applied
        groups = {n: self.body.vertex_groups[n] for n in self.NAMES}
        for vi in rows:
            for i, n in enumerate(self.NAMES):
                if self.W[vi, i] > 1e-4:
                    groups[n].add([int(vi)], float(self.W[vi, i]), "REPLACE")
                elif before[vi, i] > 0:
                    groups[n].remove([int(vi)])


def voxel_heat_weights(wctx: SkinContext) -> bool:
    """Compute Blender ARMATURE_AUTO heat weights over a scaled voxel proxy mesh."""
    import bpy

    ctx, body, rig = wctx.ctx, wctx.body, wctx.rig
    K = 20.0 / max(ctx.H, 1e-6)
    proxy = body.copy()
    proxy.data = body.data.copy()
    proxy.modifiers.clear()
    proxy.vertex_groups.clear()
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
    # voxel size follows the biggest extent (halved) so lying/flat bodies never stall for minutes
    voxel_div = max(32.0, float(ctx.params.get("voxel_div", 200)))
    proxy.data.remesh_voxel_size = max(ctx.H, 0.5 * max(ctx.X_SPAN, ctx.Y_SPAN)) * K / voxel_div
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
        ctx.log(f"heat weights failed: {e}")
    proxy_weighted = sum(1 for v in proxy.data.vertices if v.groups)
    ctx.log(f"proxy: {len(proxy.data.vertices)} verts, {proxy_weighted} weighted")
    heat_ok = heat_ok and proxy_weighted > 0.5 * len(proxy.data.vertices)
    proxy.parent = None
    proxy.modifiers.clear()
    proxy.scale = (1 / K, 1 / K, 1 / K)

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
    return heat_ok


def connected_limbs(wctx: SkinContext, chains: list[tuple[tuple[str, ...], str, str]]) -> int:
    """Remove leaked limb weights on vertices not topologically connected to that limb's tip."""
    fixed = 0
    W, IDX, V = wctx.W, wctx.IDX, wctx.V
    WELD, NW, E0, E1 = wctx.WELD, wctx.NW, wctx.E0, wctx.E1
    comp = wctx.components()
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
        # a limb modelled as several loose pieces (upper arm, forearm, hand) is not connected by edges: a piece
        # that is mostly this limb's own is the limb, not a leak
        for c in np.unique(comp):
            members = comp == c
            if limb_v[members].mean() > 0.5:
                reached[WELD[members]] = True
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
            fb = wctx.torso_bone(V[vi, 2], V[vi, 1]) if kind == "arm" else ("Pelvis" if "Pelvis" in IDX else "LowerTorso")
            W[vi, IDX[fb]] = 1
        fixed += len(leaked)
    return fixed


def rigid_islands(wctx: SkinContext) -> tuple[int, int]:
    """Loose pieces (a hat, a sword, a bracelet) move rigidly with the one bone that already owns most of them.

    A piece that bends over a joint (an arm or a leg modelled as its own mesh) keeps its weights instead:
    making it rigid would freeze the limb, and copying the nearest body vertex would glue it to the torso."""
    comp = wctx.components()
    ids, counts = np.unique(comp, return_counts=True)
    loose = ids[counts < 0.1 * wctx.nv]
    if len(loose) == 0 or len(loose) == len(ids):
        return 0, 0
    moved = 0
    for isl in loose:
        verts = np.where(comp == isl)[0]
        share = wctx.W[verts].sum(0)
        share = share / max(share.sum(), 1e-9)
        if int((share >= 0.25).sum()) >= 2:
            continue
        wctx.W[verts] = 0.0
        wctx.W[verts, int(share.argmax())] = 1.0
        moved += len(verts)
    return len(loose), moved


def apply_regions(wctx: SkinContext, regions: list[dict]) -> list[str]:
    done = []
    MAP = wctx.ctx.MAP
    V, W, IDX, NAMES = wctx.V, wctx.W, wctx.IDX, wctx.NAMES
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
            drop = [IDX[n] for n in (wctx.ARM_BONES if follow == "not_arms" else wctx.LEG_BONES)]
            target = W[sel].copy()
            if drop:
                target[:, drop] = 0
            for k in np.where(target.sum(1) < 1e-6)[0]:
                target[k, IDX[wctx.torso_bone(V[sel[k], 2], V[sel[k], 1])]] = 1
            target /= target.sum(1, keepdims=True)
        else:
            for k, vi in enumerate(sel):
                target[k, IDX[wctx.torso_bone(V[vi, 2], V[vi, 1])]] = 1
        W[sel] = (1 - f[sel, None]) * W[sel] + f[sel, None] * target
        done.append(f"{follow}:{len(sel)}")
    return done


def _bone_hops(rig, NAMES: list[str], IDX: dict[str, int]) -> np.ndarray:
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


def cut_bridges(wctx: SkinContext, clips: list[str], step: int = 3):
    import bmesh
    import bpy
    from mathutils.kdtree import KDTree

    ctx, rig, body = wctx.ctx, wctx.rig, wctx.body
    V, F, FPOLY, nv, H = wctx.V, wctx.F, wctx.FPOLY, wctx.nv, wctx.H
    NAMES, IDX, W = wctx.NAMES, wctx.IDX, wctx.W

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
        D = _bone_hops(rig, NAMES, IDX)
        a, b = Wn[E[cand, 0]], Wn[E[cand, 1]]
        hops = np.einsum("ei,ij,ej->e", a, D, b)
        torn_e[cand[hops < 2.5]] = False
    torn_t = torn_e[e_of_tri].any(1)
    if not torn_t.any():
        return None
    if torn_t.sum() > 0.02 * len(F):
        ctx.log(f"bridges: {int(torn_t.sum())} torn triangles, too many to cut")
        return None
    keep = ~torn_t
    a, b, c = wctx.WELD[F[keep, 0]], wctx.WELD[F[keep, 1]], wctx.WELD[F[keep, 2]]
    comp = wctx.components(np.concatenate([a, b, c]), np.concatenate([b, c, a]))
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
        wctx.write_weights(np.array(rows), before)

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.unique(FPOLY[drop_t])], context="FACES")
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()
    if floating:
        ctx.log(f"bridges: {floating} floating leftover piece(s) removed")
    return int(torn_t.sum()), len(small) - floating


def smooth_weights_along_edges(
    wctx: SkinContext, passes: int = 2, alpha: float = 0.35, only: np.ndarray | None = None, rings: int = 0,
    write: bool = True,
) -> int:
    """Diffuse skin weights across connected mesh edges only (never across empty space).

    `only` limits the smoothing to those vertices plus `rings` rings of neighbours; the rest keep their weights.
    `write=False` leaves the result in `wctx.W` for the caller to write."""
    if passes <= 0 or wctx.nv == 0 or not len(wctx.E0):
        return 0
    W, weld, nw = wctx.W, wctx.WELD, wctx.NW
    w_weld = np.zeros((nw, W.shape[1]), dtype=np.float64)
    cnt_w = np.zeros(nw, dtype=np.float64)
    np.add.at(w_weld, weld, W)
    np.add.at(cnt_w, weld, 1.0)
    w_weld /= np.maximum(cnt_w, 1.0)[:, None]

    u = np.concatenate([wctx.E0, wctx.E1])
    v = np.concatenate([wctx.E1, wctx.E0])
    keep = u != v
    u, v = u[keep], v[keep]
    deg = np.zeros(nw, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    deg = np.maximum(deg, 1.0)[:, None]
    for _ in range(passes):
        nbr = np.zeros_like(w_weld)
        np.add.at(nbr, u, w_weld[v])
        nbr /= deg
        w_weld = (1.0 - alpha) * w_weld + alpha * nbr
        w_weld /= np.maximum(w_weld.sum(1, keepdims=True), 1e-9)

    before = W.copy()
    if only is not None:
        zone = np.zeros(nw, dtype=bool)
        zone[weld[only]] = True
        for _ in range(rings):
            zone[v[zone[u]]] = True
        new_w = w_weld[weld]
        keep_v = ~zone[weld]
        new_w[keep_v] = W[keep_v]
        W[:] = new_w
        rows = np.where(~keep_v)[0]
    else:
        W[:] = w_weld[weld]
        rows = np.arange(wctx.nv)
    if write:
        wctx.write_weights(rows, before)
    return len(rows)


def evaluate_rig_quality(body, rig, actions: list[str], log_fn) -> dict | None:
    """Measure edge stretch, tearing, and neighbor displacement bleed across all clips."""
    import bpy

    try:
        scene = bpy.context.scene
        me_q = body.data
        nv_q = len(me_q.vertices)
        v_q = np.array([v.co[:] for v in me_q.vertices], dtype=np.float64)
        e_q = np.array([e.vertices[:] for e in me_q.edges], dtype=np.int64)
        if nv_q == 0 or len(e_q) == 0 or not actions:
            return None
        l_rest_q = np.linalg.norm(v_q[e_q[:, 0]] - v_q[e_q[:, 1]], axis=1) + 1e-9
        span_q = max(float(np.linalg.norm(v_q.max(0) - v_q.min(0))), 1e-9)
        nbr_u = np.concatenate([e_q[:, 0], e_q[:, 1]])
        nbr_v = np.concatenate([e_q[:, 1], e_q[:, 0]])
        cnt_q = np.zeros(nv_q, dtype=np.float64)
        np.add.at(cnt_q, nbr_u, 1.0)
        cnt_q = np.maximum(cnt_q, 1.0)[:, None]

        gnames_q = [g.name for g in body.vertex_groups]
        nb_q = len(gnames_q)
        w_q = np.zeros((nv_q, nb_q), dtype=np.float64)
        for vi, vert in enumerate(me_q.vertices):
            for grp in vert.groups:
                w_q[vi, grp.group] = grp.weight
        w_q /= np.maximum(w_q.sum(axis=1, keepdims=True), 1e-9)
        vh_q = np.c_[v_q, np.ones(nv_q)]
        r_m, r_inv = rig.matrix_world, rig.matrix_world.inverted()
        inv_r = {n: rig.data.bones[n].matrix_local.inverted() for n in gnames_q if n in rig.data.bones}
        used_q = [bi for bi, bn in enumerate(gnames_q) if bn in inv_r and w_q[:, bi].any()]
        pb_q = rig.pose.bones
        worst_all = 1.0
        worst_clip = ""
        torn_max = 0.0
        bleed_max = 0.0
        for cname in actions:
            act_q = bpy.data.actions[cname]
            rig.animation_data.action = act_q
            f_end = int(act_q.frame_range[1])
            worst_e = np.ones(len(e_q), dtype=np.float64)
            bleed_v = np.zeros(nv_q, dtype=bool)
            for fr_i in range(1, f_end + 1, 3):
                scene.frame_set(fr_i)
                p_def = np.zeros((nv_q, 3), dtype=np.float64)
                for bi in used_q:
                    bn = gnames_q[bi]
                    m_q = np.array(r_m @ pb_q[bn].matrix @ inv_r[bn] @ r_inv)
                    p_def += w_q[:, bi : bi + 1] * (vh_q @ m_q[:3].T)
                ratio = np.linalg.norm(p_def[e_q[:, 0]] - p_def[e_q[:, 1]], axis=1) / l_rest_q
                worst_e = np.maximum(worst_e, ratio)
                d = p_def - v_q
                nb = np.zeros_like(d)
                np.add.at(nb, nbr_u, d[nbr_v])
                nb /= cnt_q
                bleed_v |= np.linalg.norm(d - nb, axis=1) > 0.05 * span_q
            c_max = float(worst_e.max())
            c_torn = float(100.0 * (worst_e > 1.5).mean())
            c_bleed = float(100.0 * bleed_v.mean())
            if c_max > worst_all:
                worst_all = c_max
                worst_clip = cname
            torn_max = max(torn_max, c_torn)
            bleed_max = max(bleed_max, c_bleed)
        scene.frame_set(1)
        dense = float(np.median(l_rest_q)) < 0.05 * span_q
        q = {
            "stretch_max": round(worst_all, 2),
            "torn_pct": round(torn_max, 2),
            "bleed_pct": round(bleed_max, 2),
            "worst_clip": worst_clip,
            "ok": bool(worst_all < 1.8 and torn_max < 2.0 and (not dense or bleed_max < 2.5)),
        }
        log_fn(f"rig quality: stretch={worst_all:.2f}x torn={torn_max:.2f}% bleed={bleed_max:.2f}% ({worst_clip})")
        return q
    except Exception as e:
        log_fn(f"rig quality check skipped: {e}")
        return None
