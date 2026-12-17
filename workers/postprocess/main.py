"""Headless mesh post-processing: cleanup, decimation, normalization, export.

params:
  input        mesh file (.glb/.gltf/.obj/.ply/.stl)
  target_tris  decimate to this many triangles (0 = keep)            [20000]
  height_m     scale so the object is this tall in meters (null = keep) [null]
  flat         export without shared normals (faceted / low-poly look)  [false]
  planar       hard-surface simplification: flat faces and straight edges,
               shallow detail (keys, engraving) left to the texture      [= flat]
  preset       character | creature keep their relief when planar         [""]
  keep_curves  with planar: curved parts stay smooth instead of facets      [false]
               (and those that are a cylinder or a sphere are fitted to one)
  symmetry     with planar: average left and right halves (mirror twins)    [false]
  drop_debris  delete small pieces floating away from the body          [true]
  max_hole_share  cap holes whose rim is shorter than this share of the diagonal [0.1]
  image        optional reference image path for silhouette refinement    [null]
  silhouette_refine  fit camera and align outer silhouette contour        [false]

Normalization (always): origin centered on X/Z, pivot at the base (min Y = 0),
consistent outward normals. glTF is Y-up, 1 unit = 1 m. The applied mapping
(out = (in + translate) * scale) is returned as `transform`.
"""

from __future__ import annotations

import os
import time

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()


def main(ctx: StageContext) -> dict:
    p = ctx.params
    import numpy as np
    import trimesh

    t0 = time.perf_counter()
    ctx.progress(5, label="Lendo malha", step=1, total=4)
    mesh = trimesh.load(p["input"], force="mesh")
    tris_in = int(len(mesh.faces))

    ctx.progress(15, label="Limpando", step=2, total=4)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    holes = 0
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if not mesh.is_watertight:
        from holes import cap_small_holes

        v, f, holes = cap_small_holes(mesh.vertices, mesh.faces, float(p.get("max_hole_share", 0.1)))
        if holes:
            mesh = trimesh.Trimesh(v, f, process=False)
    debris = 0
    if p.get("drop_debris", True):  # specks and blobs the shape model left floating around the body
        from _sdk.debris import debris_mask

        keep, removed = debris_mask(mesh.vertices, mesh.faces, max_share=0.02)
        if removed:
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
            debris = len(removed)

    target = int(p.get("target_tris") or 0)
    planar_stats = None
    silhouette_stats = None
    want_sil = bool(p.get("silhouette_refine") and p.get("image"))
    if target and len(mesh.faces) > target:
        ctx.check_cancel()
        ctx.progress(30, label="Decimando", step=3, total=4, msg=f"{len(mesh.faces):,} → {target:,} tris")
        import pymeshlab

        def decimate(v, f, n):
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(v, np.float64), face_matrix=np.asarray(f, np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=n,
                qualitythr=0.5,
                preservenormal=True,
                preservetopology=True,
                optimalplacement=True,
                planarquadric=True,
            )
            m = ms.current_mesh()
            return m.vertex_matrix(), m.face_matrix()

        if p.get("planar", p.get("flat")):
            from planar import denoise, snap_to_planes

            # organic shapes keep their relief (a nose is shallow too); objects lose it to the texture
            organic = p.get("preset") in ("character", "creature")
            relief = 0.0 if organic else 0.025
            curves = bool(p.get("keep_curves"))  # geometric look: a clock rim stays round, not a polygon
            v, f = (mesh.vertices, mesh.faces) if len(mesh.faces) <= 30000 else decimate(mesh.vertices, mesh.faces, 30000)
            ctx.progress(50, label="Achatando as faces planas", step=3, total=4)
            v, f = np.asarray(v, np.float64), np.asarray(f)
            if not organic:  # the shape model's waviness off, edges kept: whole sides become planes
                v = denoise(v, f)
            if want_sil:
                from silhouette import refine_silhouette

                ctx.progress(60, label="Ajustando contorno à imagem", step=3, total=4)
                refined_m, silhouette_stats = refine_silhouette(trimesh.Trimesh(v, f, process=True), p["image"])
                v, f = np.asarray(refined_m.vertices, np.float64), np.asarray(refined_m.faces, np.int64)
                ctx.log(f"silhouette: {silhouette_stats}")
            v, planar_stats = snap_to_planes(v, f, relief=relief, keep_curves=curves and not organic)
            v, f = decimate(v, f, target)
            v, _ = snap_to_planes(np.asarray(v), np.asarray(f), relief=min(relief, 0.01),
                                  keep_curves=curves and not organic)  # straighten the edges left
            if p.get("symmetry"):  # opt-in: measured no gain in bumpiness after denoise, see symmetry.py
                from symmetry import symmetrize

                v, sym = symmetrize(np.asarray(v), np.asarray(f))
                if sym["symmetric"]:
                    v, _ = snap_to_planes(np.asarray(v), np.asarray(f), relief=min(relief, 0.01),
                                          keep_curves=curves and not organic)
                planar_stats["symmetry"] = sym
            ctx.log(f"planar: {planar_stats}")
        else:
            planar_stats = None
            v, f = decimate(mesh.vertices, mesh.faces, target)
        mesh = trimesh.Trimesh(v, f, process=True)
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()
        if want_sil and not p.get("planar", p.get("flat")) and len(mesh.faces) <= 60000:
            from silhouette import refine_silhouette

            ctx.progress(72, label="Ajustando contorno à imagem", step=3, total=4)
            mesh, silhouette_stats = refine_silhouette(mesh, p["image"])
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.remove_unreferenced_vertices()
            ctx.log(f"silhouette: {silhouette_stats}")
    elif want_sil and len(mesh.faces) <= 60000:
        from silhouette import refine_silhouette

        ctx.progress(72, label="Ajustando contorno à imagem", step=3, total=4)
        mesh, silhouette_stats = refine_silhouette(mesh, p["image"])
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()
        ctx.log(f"silhouette: {silhouette_stats}")

    ctx.progress(80, label="Normalizando e exportando", step=4, total=4)
    trimesh.repair.fix_normals(mesh)
    lo, hi = mesh.bounds
    translate = [-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2]
    scale = float(p["height_m"]) / max(hi[1] - lo[1], 1e-9) if p.get("height_m") else 1.0
    mesh.apply_translation(translate)
    if scale != 1.0:
        mesh.apply_scale(scale)
    if p.get("flat"):
        mesh = mesh.copy()
        mesh.unmerge_vertices()

    out = ctx.out("model.glb")
    mesh.export(out, include_normals=True)
    lo, hi = mesh.bounds
    metrics = {
        "tris": int(len(mesh.faces)),
        "verts": int(len(mesh.vertices)),
        "tris_in": tris_in,
        "debris_removed": debris,
        "holes_capped": holes,
        "watertight": bool(mesh.is_watertight),
        "size_bytes": os.path.getsize(out),
        "dimensions_m": [round(float(v), 4) for v in (hi - lo)],
        "infer_s": round(time.perf_counter() - t0, 2),
    }
    if planar_stats:
        metrics["planar"] = planar_stats
    if silhouette_stats:
        metrics["silhouette"] = silhouette_stats
    ctx.artifact(out, "mesh/glb", **metrics)
    # input -> output mapping, so later stages (normal bake) can align the source mesh
    metrics["transform"] = {"translate": [float(v) for v in translate], "scale": scale}
    return metrics


run_stage(main)
