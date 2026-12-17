"""Skeleton choice on what users actually get: every mesh generated from a clean view of every character.

usage: python rig_types.py <label>      writes results/types_<label>.json and prints accuracy
       python rig_types.py <label> <label>   also lists what changed between two runs
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from assets import ASSETS, CHARACTER_CATS

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
BLENDER = os.environ.get("BLENDER_PATH") or r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
TRUTH = {a["id"]: a["rig"] for a in ASSETS}
WORKERS = 3


def meshes() -> list[tuple[str, str]]:
    runs = json.loads((RES / "runs.json").read_text(encoding="utf-8"))
    want = {a["id"] for a in ASSETS if a["cat"] in CHARACTER_CATS or a["rig"]}
    found = [(k, v["mesh"]) for k, v in runs.items()
             if isinstance(v, dict) and v.get("mesh") and k.split("/")[0] in want and k.split("/")[1] in ("persp34", "persp20", "front")]
    return found + [(f"{a}/artist/0", str(HERE / "work" / a / "gt.glb")) for a in sorted(want)]


def chunk(label: str, n: int, jobs: list) -> dict:
    listing, out = RES / f"_list_{label}_{n}.json", RES / f"_types_{label}_{n}.json"
    listing.write_text(json.dumps(jobs), encoding="utf-8")
    subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "-P", str(HERE / "detect_type.py"), "--",
                    str(listing), str(out)], capture_output=True, timeout=3600, check=False)
    result = json.loads(out.read_text(encoding="utf-8"))
    listing.unlink()
    out.unlink()
    return result


def run(label: str) -> dict:
    path = RES / f"types_{label}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    jobs = meshes()
    with ThreadPoolExecutor(WORKERS) as pool:
        parts = pool.map(lambda n: chunk(label, n, jobs[n::WORKERS]), range(WORKERS))
        result = {k: v for p in parts for k, v in p.items()}
    assert len(result) == len(jobs), f"{len(jobs) - len(result)} meshes have no result"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def report(label: str, result: dict) -> None:
    table: dict = {}
    for key, r in result.items():
        aid, view, _ = key.split("/")
        if TRUTH[aid]:
            cell = table.setdefault((TRUTH[aid], view), [0, 0])
            cell[0] += r["type"] == TRUTH[aid]
            cell[1] += 1
    print(f"== {label}: correct / meshes")
    views = ("artist", "persp34", "persp20", "front")
    print(f"  {'truth':<10}" + "".join(f"{v:>12}" for v in views))
    for truth in ("quadruped", "humanoid", "bird", None):
        cells = [table.get((truth, v)) if truth else
                 [sum(c[i] for (t, w), c in table.items() if w == v) for i in (0, 1)] for v in views]
        print(f"  {truth or 'all':<10}" + "".join(f"{f'{c[0]}/{c[1]}' if c else '-':>12}" for c in cells))


if __name__ == "__main__":
    runs = {label: run(label) for label in sys.argv[1:]}
    for label, result in runs.items():
        report(label, result)
    if len(runs) == 2:
        a, b = runs.values()
        for key in sorted(a):
            if a[key]["type"] != b[key]["type"]:
                aid = key.split("/")[0]
                print(f"  {key:<38} {a[key]['type']} -> {b[key]['type']}  (truth {TRUTH[aid]})")
