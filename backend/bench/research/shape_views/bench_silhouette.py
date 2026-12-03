"""Benchmark for Idea 3 (Gradient-free silhouette mesh refinement).

Follows the exact validation plan in docs/PESQUISA_PIPELINE.md §3.5:
- Input view: `threequarter.png` ONLY.
- Validation: 3D Chamfer, F@1%, F@2.5% against Poly Haven GT, PLUS silhouette IoU on
  the 4 UNSEEN orthogonal views (`front`, `left`, `back`, `right`).
- Also inspects real cases of interest (`metal_jerrycan`, `korean_public_payphone_01`,
  and the arcade cabinet fixture in `sheet_texture/fixtures/`).

usage:
  python bench_silhouette.py
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [
    str(HERE),
    str(ROOT / "workers"),
    str(ROOT / "workers" / "postprocess"),
    str(ROOT / "workers" / "shape_hy3d"),
]

from candidates import _iou, _render_silhouette, target_mask_from_image  # noqa: E402
from metrics import fscore, load_gt, norm  # noqa: E402
from silhouette import refine_silhouette  # noqa: E402

UNSEEN = [("front", 0, 0), ("left", 90, 0), ("back", 180, 0), ("right", 270, 0)]


def _decimate(mesh: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    if len(mesh.faces) <= target_tris:
        return mesh.copy()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, np.float64),
            face_matrix=np.asarray(mesh.faces, np.int32),
        )
    )
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target_tris,
        qualitythr=0.5,
        preservenormal=True,
        preservetopology=True,
        optimalplacement=True,
        planarquadric=True,
    )
    m = ms.current_mesh()
    out = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
    out.update_faces(out.nondegenerate_faces())
    out.remove_unreferenced_vertices()
    return out


def _eval_vs_gt(gt: trimesh.Trimesh, rec: trimesh.Trimesh, views_dir: Path) -> dict:
    """Align normalized `rec` to normalized `gt` via 4-turn ICP and measure 3D error + 4 unseen-view IoUs."""
    np.random.seed(42)
    rec_n = norm(rec)
    pg = gt.sample(30000, return_index=False)
    pr = rec_n.sample(30000, return_index=False)
    best = None
    for k in range(4):
        c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        init = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])
        mat, moved, cost = trimesh.registration.icp(
            pr, pg, initial=init, threshold=1e-6, max_iterations=60,
            reflection=False, translation=True, scale=True,
        )
        if best is None or cost < best[2]:
            best = (mat, moved, cost)
    mat, moved, _ = best
    da, _ = cKDTree(pg).query(moved)
    db, _ = cKDTree(moved).query(pg)

    aligned = rec_n.copy()
    aligned.apply_transform(mat)
    va = np.asarray(aligned.vertices, dtype=np.float64)
    fa = np.asarray(aligned.faces, dtype=np.int64)

    unseen_ious = {}
    for vname, az, el in UNSEEN:
        tgt = target_mask_from_image(Image.open(views_dir / f"{vname}.png"), size=128)
        rend = _render_silhouette(va, fa, az, el, size=128)
        unseen_ious[vname] = round(_iou(rend, tgt), 4)

    return {
        "chamfer": round(float(100 * (da.mean() + db.mean()) / 2), 3),
        "F@1%": round(float(100 * fscore(da, db, 0.01)), 2),
        "F@2.5%": round(float(100 * fscore(da, db, 0.025)), 2),
        "unseen_iou_mean": round(float(np.mean(list(unseen_ious.values()))), 4),
        "unseen_ious": unseen_ious,
    }


def main() -> None:
    assets = sorted(Path(d).name for d in glob.glob(str(HERE / "views" / "*")))
    rows = {}
    t0 = time.perf_counter()

    for aid in assets:
        src = HERE / "results" / "seeds" / f"{aid}_1234.glb"
        if not src.exists():
            continue
        views_dir = HERE / "views" / aid
        img = Image.open(views_dir / "threequarter.png").convert("RGBA")
        gt = load_gt(aid)
        base = _decimate(trimesh.load(src, force="mesh"), 10000)

        before = _eval_vs_gt(gt, base, views_dir)
        refined, stats = refine_silhouette(base, img)
        after = _eval_vs_gt(gt, refined, views_dir) if stats.get("applied") else before

        d_ch = round(after["chamfer"] - before["chamfer"], 3)
        d_unseen = round(after["unseen_iou_mean"] - before["unseen_iou_mean"], 4)
        rows[aid] = {"before": before, "after": after, "stats": stats, "delta_chamfer": d_ch, "delta_unseen_iou": d_unseen}
        print(
            f"{aid:<28} ch: {before['chamfer']:.3f} -> {after['chamfer']:.3f} ({d_ch:+.3f}) | "
            f"unseen_iou: {before['unseen_iou_mean']:.4f} -> {after['unseen_iou_mean']:.4f} ({d_unseen:+.4f}) | "
            f"train_iou: {stats.get('iou_before')}->{stats.get('iou_after', stats.get('iou_before'))} "
            f"applied={stats.get('applied')} ({stats.get('time_s', 0)}s)",
            flush=True,
        )

    # Also inspect the arcade fixture (painel de controle do fliperama)
    fix_dir = HERE.parent / "sheet_texture" / "fixtures"
    arcade_res = {}
    if (fix_dir / "mesh_clean.glb").exists() and (fix_dir / "reference_rgba.png").exists():
        am = trimesh.load(fix_dir / "mesh_clean.glb", force="mesh")
        aim = Image.open(fix_dir / "reference_rgba.png").convert("RGBA")
        am_ref, astats = refine_silhouette(am, aim)
        arcade_res = {"stats": astats, "tris": int(len(am.faces))}
        print(f"arcade_fixture: {astats}", flush=True)

    mean_before = {k: round(float(np.mean([r["before"][k] for r in rows.values()])), 4) for k in ("chamfer", "F@1%", "F@2.5%", "unseen_iou_mean")}
    mean_after = {k: round(float(np.mean([r["after"][k] for r in rows.values()])), 4) for k in ("chamfer", "F@1%", "F@2.5%", "unseen_iou_mean")}
    report = {
        "assets": rows,
        "mean_before": mean_before,
        "mean_after": mean_after,
        "arcade_fixture": arcade_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("\n=== MEAN BEFORE ===", mean_before)
    print("=== MEAN AFTER  ===", mean_after)
    out_path = HERE / "results" / "silhouette_report.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("Saved", out_path)


if __name__ == "__main__":
    main()
