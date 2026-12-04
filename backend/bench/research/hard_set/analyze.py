"""Tables from the hard set: how far each kind of input and each kind of asset lands from the real mesh,
and what the production seed selector recovers.

usage: python analyze.py        reads results/{runs,metrics}.json, writes results/report.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from assets import ASSETS, CHARACTER_CATS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CAT = {a["id"]: a["cat"] for a in ASSETS}
KEYS = ("chamfer", "F@1%", "F@2.5%", "recall", "precision")


def select(job):
    """Run the production selector over one (asset, view) candidate set."""
    aid, view, rows = job
    sys.path[:0] = [str(ROOT / "workers"), str(ROOT / "workers" / "shape_hy3d")]
    import trimesh
    from candidates import score_candidates
    from PIL import Image

    cands = [(seed, trimesh.load(r["mesh"], force="mesh"), r["gen_s"]) for seed, r in rows]
    res = score_candidates(cands, Image.open(HERE / "work" / aid / "inputs" / f"{view}.png").convert("RGBA"))
    return aid, view, {"best_seed": res["best_seed"], "scores": res["scores"], "seconds": res["timing_s"]["total_s"]}


def mean(rows: list[dict]) -> dict:
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in KEYS} | {"n": len(rows)}


def main() -> None:
    res = HERE / "results"
    runs = json.loads((res / "runs.json").read_text(encoding="utf-8"))
    metrics = json.loads((res / "metrics.json").read_text(encoding="utf-8"))
    sets: dict = {}
    for key, r in runs.items():
        if isinstance(r, dict) and r.get("mesh"):
            aid, view, seed = key.split("/")
            sets.setdefault((aid, view), {})[int(seed)] = r | metrics[key]
    cache = res / "selection.json"
    picked = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    order = [1234, 1, 2, 3]
    todo = [(a, v, [(s, rows[s]) for s in order if s in rows]) for (a, v), rows in sets.items() if f"{a}/{v}" not in picked]
    with ProcessPoolExecutor(4) as pool:
        for aid, view, out in pool.map(select, todo):
            picked[f"{aid}/{view}"] = out
    cache.write_text(json.dumps(picked, indent=1), encoding="utf-8")

    per: dict = {}
    for (aid, view), rows in sets.items():
        best = picked[f"{aid}/{view}"]["best_seed"]
        oracle = min(rows, key=lambda s: rows[s]["chamfer"])
        per.setdefault(view, {})[aid] = {
            "cat": CAT[aid], "fixed": {k: rows[1234][k] for k in KEYS}, "picked": {k: rows[best][k] for k in KEYS},
            "oracle": {k: rows[oracle][k] for k in KEYS}, "best_seed": best, "oracle_seed": oracle,
            "spread": round(max(r["chamfer"] for r in rows.values()) - rows[oracle]["chamfer"], 3),
        }

    report: dict = {"per_asset": per, "by_category": {}, "selector": {}, "front_vs_34": {}, "degraded": {}}
    for view in ("persp34", "front"):
        for cat in sorted({v["cat"] for v in per[view].values()}):
            rows = [v for v in per[view].values() if v["cat"] == cat]
            report["by_category"].setdefault(view, {})[cat] = {m: mean([r[m] for r in rows]) for m in ("fixed", "picked", "oracle")}
        rows = list(per[view].values())
        report["by_category"][view]["all"] = {m: mean([r[m] for r in rows]) for m in ("fixed", "picked", "oracle")}
        f, p, o = (np.mean([r[m]["chamfer"] for r in rows]) for m in ("fixed", "picked", "oracle"))
        report["selector"][view] = {"gap_closed_vs_fixed": round(float((f - p) / max(f - o, 1e-9)), 3),
                                    "worse_than_fixed": sorted(a for a, r in per[view].items()
                                                               if r["picked"]["chamfer"] > 1.15 * r["fixed"]["chamfer"])}
    both = [a for a in per["front"] if CAT[a] in CHARACTER_CATS]
    report["front_vs_34"] = {
        view: mean([per[view][a]["picked"] for a in both]) for view in ("front", "persp34")
    } | {"assets_better_in_front": sorted(a for a in both
                                          if per["front"][a]["picked"]["chamfer"] < per["persp34"][a]["picked"]["chamfer"])}
    # degraded inputs against the clean 3/4 view of the same assets, same three seeds
    ids = sorted(per["harsh"])
    for view in ("persp34", "harsh", "lowres", "occluded", "halo", "cropped", "flat"):
        # seeds that found no surface have no mesh: pair each remaining one with its clean twin
        paired = {a: [s for s in order[:3] if s in sets.get((a, view), {})] for a in ids}
        rows = [sets[(a, view)][s] for a in ids for s in paired[a]]
        ratio = {a: float(np.mean([sets[(a, view)][s]["chamfer"] for s in paired[a]])
                          / np.mean([sets[(a, "persp34")][s]["chamfer"] for s in paired[a]])) for a in ids if paired[a]}
        report["degraded"][view] = mean(rows) | {
            "empty": 3 * len(ids) - len(rows),
            "median_error_ratio": round(float(np.median(list(ratio.values()))), 2),
            "worst": {a: round(r, 2) for a, r in sorted(ratio.items(), key=lambda t: -t[1])[:3]},
        }
    (res / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    for view, cats in report["by_category"].items():
        print(f"\n== {view}")
        for cat, m in cats.items():
            print(f"  {cat:<16} n={m['picked']['n']:<3} chamfer fixed {m['fixed']['chamfer']:<5} picked {m['picked']['chamfer']:<5}"
                  f" oracle {m['oracle']['chamfer']:<5} | F@1 {m['picked']['F@1%']:<5} recall {m['picked']['recall']:<5} precision {m['picked']['precision']}")
        print("  selector", report["selector"][view])
    print("\n== front vs 3/4 (characters)", report["front_vs_34"])
    print("\n== degraded inputs")
    for view, m in report["degraded"].items():
        print(f"  {view:<9} chamfer {m['chamfer']:<5} recall {m['recall']:<5} precision {m['precision']:<5} x{m['median_error_ratio']:<5} empty {m['empty']} worst {m['worst']}")
    worst = sorted(per["persp34"].items(), key=lambda t: -t[1]["picked"]["chamfer"])[:8]
    print("\n== hardest assets (3/4)")
    for a, r in worst:
        print(f"  {a:<28} {r['cat']:<15} chamfer {r['picked']['chamfer']} recall {r['picked']['recall']} precision {r['picked']['precision']}")


if __name__ == "__main__":
    main()
