"""Remove loose bits that float away from the body of a finished model (shape-model debris, the
middle of a bridge the skeleton cut). Only the triangle lists change: texture, skeleton, weights
and animations stay exactly as they were.

params:
  input       model .glb
  box         [u0, v0, u1, v1] on the front body map (0..1, top-left origin): small pieces whose
              centre is inside go even when they touch the body                     [null]
  max_share   a piece bigger than this share of the surface is never removed          [0.04]
  min_gap     ...and it must float at least this far away (share of the height)       [0.012]
  also        {"name": path}: other meshes of the same model (before the skeleton, before the
              texture style) cleaned the same way, so later edits start from clean meshes too
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env(threads=4)


def _node_matrices(gl: dict):
    import numpy as np

    def local(n: dict):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        t = np.array(n.get("translation", [0, 0, 0]), float)
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        s = np.array(n.get("scale", [1, 1, 1]), float)
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m = np.eye(4)
        m[:3, :3] = r * s
        m[:3, 3] = t
        return m

    nodes = gl.get("nodes", [])
    out: dict[int, object] = {}

    def walk(i: int, parent) -> None:
        out[i] = parent @ local(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, out[i])

    roots = set(range(len(nodes))) - {c for n in nodes for c in n.get("children", [])}
    for r in sorted(roots):
        walk(r, np.eye(4))
    return out


def clean_glb(src: str, dst: str, p: dict) -> dict:
    import numpy as np

    from _sdk.debris import debris_mask
    from glb import Glb

    g = Glb.load(src)
    gl = g.gltf
    world = _node_matrices(gl)
    # every triangle primitive of every mesh instance, in one vertex soup (skinned meshes: bind pose)
    prims, verts, faces, off = [], [], [], 0
    seen = set()
    for ni, node in enumerate(gl.get("nodes", [])):
        mi = node.get("mesh")
        if mi is None or mi in seen:
            continue
        seen.add(mi)
        m = np.eye(4) if "skin" in node else world[ni]
        for pi, prim in enumerate(gl["meshes"][mi]["primitives"]):
            if prim.get("mode", 4) != 4 or "indices" not in prim:
                continue
            v = g.accessor(prim["attributes"]["POSITION"])[:, :3]
            v = v @ m[:3, :3].T + m[:3, 3]
            f = g.accessor(prim["indices"])[:, 0].astype(np.int64).reshape(-1, 3)
            prims.append((mi, pi, len(f)))
            verts.append(v)
            faces.append(f + off)
            off += len(v)
    if not prims:
        raise RuntimeError("o modelo não tem triângulos")
    V, F = np.concatenate(verts), np.concatenate(faces)
    box = p.get("box")
    keep, removed = debris_mask(V, F, max_share=float(p.get("max_share") or 0.04),
                                min_gap=float(p.get("min_gap") or 0.012),
                                box=tuple(box) if box else None)
    if removed:
        start = 0
        for mi, pi, n in prims:
            k = keep[start:start + n]
            start += n
            if k.all():
                continue
            prim = gl["meshes"][mi]["primitives"][pi]
            # the primitive's own vertex indices again (undo the soup offset)
            f = g.accessor(prim["indices"])[:, 0].astype(np.int64).reshape(-1, 3)[k]
            old = gl["accessors"][prim["indices"]]
            ct = old["componentType"] if old["componentType"] in (5123, 5125) else 5125
            data = f.astype(np.uint16 if ct == 5123 else np.uint32).ravel().tobytes()
            gl["bufferViews"].append({"buffer": 0, "byteLength": len(data), "target": 34963})
            g.replaced[len(gl["bufferViews"]) - 1] = data
            gl["accessors"].append({"bufferView": len(gl["bufferViews"]) - 1, "componentType": ct,
                                    "count": int(f.size), "type": "SCALAR"})
            prim["indices"] = len(gl["accessors"]) - 1
        for mesh in gl["meshes"]:  # a primitive with nothing left goes
            mesh["primitives"] = [pr for pr in mesh["primitives"]
                                  if "indices" not in pr or gl["accessors"][pr["indices"]]["count"] > 0]
    g.save(dst)
    print(f"[mesh_clean] {Path(src).name}: {removed[:20]}", flush=True)
    return {"tris": int(keep.sum()), "removed_pieces": len(removed), "removed_tris": int((~keep).sum())}


def main(ctx: StageContext) -> dict:
    p = ctx.params
    t0 = time.perf_counter()
    ctx.progress(10, label="Procurando pedaços soltos", step=1, total=2)
    out = ctx.out("model.glb")
    info = clean_glb(p["input"], str(out), p)
    ctx.artifact(out, "mesh/glb", size_bytes=os.path.getsize(out))
    ctx.progress(60, label="Limpando as versões anteriores", step=2, total=2)
    for name, path in (p.get("also") or {}).items():
        ctx.check_cancel()
        dst = ctx.out(f"{name}.glb")
        try:
            clean_glb(path, str(dst), p)
        except Exception as e:  # noqa: BLE001 - an older mesh that cannot be read is just not carried over
            print(f"[mesh_clean] {name}: {e}", flush=True)
            continue
        ctx.artifact(dst, "mesh/glb", role=name, size_bytes=os.path.getsize(dst))
    info["infer_s"] = round(time.perf_counter() - t0, 2)
    return info


run_stage(main)
