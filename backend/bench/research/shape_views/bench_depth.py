"""Phase B: MoGe-2 depth fit of every Best-of-N candidate in `results/candidates_gt.json`.

Writes `results/depth_features.json` (scorer rows with depth/normal fit and ground-truth error, for
N = 3, 4 and 8), which `tune_depth.py` reads, so score weights can be compared without the GPU.
The MoGe-2 maps are cached in `results/moge/`.

Setup (code and weights are not part of the app):
  git clone MoGe @ 74fbce054ebed49800de42d0ad0e83495065719a        -> workers/third_party/MoGe
  git clone utils3d-moge @ 62f09d58509485564e24d5d9f6aac9ee9ebc0c37 -> workers/third_party/utils3d-moge
  Ruicheng/moge-2-vitb-normal model.pt (MIT, 0.42 GB)              -> storage/models/moge2_vitb_normal

usage (GPU env, from this folder):  python bench_depth.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "workers"), str(ROOT / "workers" / "shape_hy3d"),
                str(ROOT / "workers" / "third_party" / "MoGe"), str(ROOT / "workers" / "third_party" / "utils3d-moge")]

from candidates import _detect_failures, decimate_for_scoring, score_candidates  # noqa: E402
from depth_fit import prepare_target, search_camera  # noqa: E402
from moge_geometry import estimate_geometry  # noqa: E402

MODEL_DIR = ROOT / "storage" / "models" / "moge2_vitb_normal"


def main() -> None:
    data = json.loads((HERE / "results" / "candidates_gt.json").read_text(encoding="utf-8"))
    cache = HERE / "results" / "moge"
    cache.mkdir(exist_ok=True)
    out: dict = {}
    for split in ("threequarter", "front", "persp", "real"):
        out[split] = {}
        for aid, entry in sorted(data[split].items()):
            img = Image.open(entry["image"]).convert("RGBA")
            t = time.perf_counter()
            geom = estimate_geometry(img, MODEL_DIR)
            moge_s = time.perf_counter() - t
            np.savez_compressed(cache / f"{split}_{aid}.npz", **geom)
            meshes = [(c["seed"], trimesh.load(c["mesh"], force="mesh"), c["gen_s"]) for c in entry["candidates"]]
            meta = {c["seed"]: c for c in entry["candidates"]}
            target = prepare_target(geom, np.asarray(img)[..., 3] > 127)
            fits: dict = {}
            fit_s = []
            by_n: dict = {}
            timing: dict = {}
            for n in sorted({min(n, len(meshes)) for n in (3, 4, 8)}):
                res = score_candidates(meshes[:n], img)
                timing[str(n)] = res["timing_s"]
                for (seed, mesh, _), row in zip(meshes[:n], res["scores"]):
                    if seed not in fits:
                        det = _detect_failures(mesh, decimate_for_scoring(mesh))
                        t = time.perf_counter()
                        fits[seed] = (search_camera(det["_v_norm"], det["_f"], row["cam"], target)
                                      if det["valid"] and target is not None and row["cam"] is not None else {})
                        fit_s.append(time.perf_counter() - t)
                by_n[str(n)] = [{**row, "depth_err": fits[row["seed"]].get("depth_err"),
                                 "normal_deg": fits[row["seed"]].get("normal_deg"),
                                 "persp_iou": fits[row["seed"]].get("iou"), "depth_cam": fits[row["seed"]].get("cam"),
                                 **{k: meta[row["seed"]].get(k) for k in ("chamfer", "F@1%", "F@2.5%")}}
                                for row in res["scores"]]
            out[split][aid] = {"moge_s": round(moge_s, 2), "fit_s_per_candidate": round(float(np.mean(fit_s)), 3),
                               "timing": timing, "rows": by_n}
            print(f"[{split}] {aid} moge={moge_s:.1f}s score={ {n: t['total_s'] for n, t in timing.items()} }", flush=True)
    (HERE / "results" / "depth_features.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
