"""Error of every generated mesh against the real asset (resumable, parallel).

usage: python measure.py [workers]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shape_views"))


def one(job):
    key, aid, mesh = job
    from metrics import compare, norm

    gt = np.load(HERE / "work" / aid / "gt_points.npy").astype(np.float64)
    return key, compare(gt, norm(trimesh.load(mesh, force="mesh")))


def main() -> None:
    runs = json.loads((HERE / "results" / "runs.json").read_text(encoding="utf-8"))
    out = HERE / "results" / "metrics.json"
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    jobs = [(k, k.split("/")[0], v["mesh"]) for k, v in runs.items() if isinstance(v, dict) and v.get("mesh") and k not in done]
    print(len(jobs), "meshes to measure", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            key, m = f.result()
            done[key] = m
            if i % 25 == 0 or i == len(jobs):
                out.write_text(json.dumps(done, indent=1), encoding="utf-8")
                print(f"{i}/{len(jobs)} {key} {m['chamfer']}", flush=True)


if __name__ == "__main__":
    main()
