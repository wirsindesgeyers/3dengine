"""Recompute the ground-truth error of every candidate in `results/candidates_gt.json` with the
current `metrics.compare` (keeps the generated meshes). usage: python remeasure.py [workers]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import trimesh

HERE = Path(__file__).resolve().parent


def one(job):
    split, aid, seed, mesh = job
    from metrics import compare, load_gt, norm

    return split, aid, seed, compare(load_gt(aid), norm(trimesh.load(mesh, force="mesh")))


def main() -> None:
    path = HERE / "results" / "candidates_gt.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    jobs = [(s, a, c["seed"], c["mesh"]) for s in ("threequarter", "front", "persp")
            for a, e in data[s].items() for c in e["candidates"]]
    index = {(s, a, c["seed"]): c for s in ("threequarter", "front", "persp")
             for a, e in data[s].items() for c in e["candidates"]}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        for i, (split, aid, seed, m) in enumerate(pool.map(one, jobs), 1):
            old = index[(split, aid, seed)].get("chamfer")
            index[(split, aid, seed)].update(m)
            print(f"{i}/{len(jobs)} {split} {aid} {seed}: {old} -> {m['chamfer']}", flush=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
