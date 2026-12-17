"""Phase B: pick the depth weights of the Best-of-N score and check them on data not used to pick them.

Reads `results/depth_features.json` (from `bench_depth.py`). Weights are chosen on the data of
Phase A (3/4 and frontal views, N = 3 and 4, seeds 1234/1/2/3) and then reported on what the choice
never saw: the perspective views, and N = 8 (four new seeds per view). Also leave-one-object-out.

usage: python tune_depth.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "workers"), str(HERE.parents[3] / "workers" / "shape_hy3d")]

from candidates import DEFAULT_WEIGHTS  # noqa: E402
from depth_fit import depth_costs  # noqa: E402

TUNE = [("threequarter", "3"), ("threequarter", "4"), ("front", "3"), ("front", "4")]
HELD_OUT = [("persp", "3"), ("persp", "4"), ("persp", "8"), ("threequarter", "8"), ("front", "8")]
GRID = {"depth": (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0), "normal": (0.0, 0.1, 0.2, 0.4, 1.0),
        "consensus": (0.0, 3.0, 6.0, 12.0)}

data = json.loads((HERE / "results" / "depth_features.json").read_text(encoding="utf-8"))


# ground-truth error comes from the candidates file, so remeasuring does not need the fits redone
_GT = json.loads((HERE / "results" / "candidates_gt.json").read_text(encoding="utf-8"))
for _split, _assets in data.items():
    for _aid, _entry in _assets.items():
        _err = {c["seed"]: c.get("chamfer") for c in _GT.get(_split, {}).get(_aid, {}).get("candidates", [])}
        for _rows in _entry["rows"].values():
            for _r in _rows:
                _r["chamfer"] = _err.get(_r["seed"])


def base_score(r: dict) -> float:
    """The score without any depth term and with consensus at 12 (the selector of Phase A)."""
    if not r["valid"]:
        return -1e6
    s = 100.0 - r["penalty"] + DEFAULT_WEIGHTS["iou"] * (r["silhouette_iou"] or 0.0)
    return s - 12.0 * (r["consensus_chamfer"] or 0.0)


def new_pick(rows: list[dict], w: dict) -> dict:
    fits = [{"depth_err": r["depth_err"], "normal_deg": r["normal_deg"]} for r in rows]
    costs = depth_costs(fits, [r["valid"] for r in rows], w["normal"])
    scores = [
        base_score(r) + (12.0 - w["consensus"]) * (r["consensus_chamfer"] or 0.0) - w["depth"] * (c or 0.0)
        for r, c in zip(rows, costs)
    ]
    return rows[int(np.argmax(scores))]


def rank_fusion(rows: list[dict]) -> dict:
    """No tuned weight: among the candidates the failure detectors accept, the best sum of the
    consensus rank and the depth rank (ties broken by the Phase A score)."""
    best = min(r["penalty"] for r in rows if r["valid"])
    ok = [r for r in rows if r["valid"] and r["penalty"] <= best + 3.0]
    cons = [r["consensus_chamfer"] if r["consensus_chamfer"] is not None else 1e9 for r in ok]
    depth = [1e3 if r["depth_err"] is None else r["depth_err"] + 0.2 * (r["normal_deg"] or 0.0) for r in ok]
    total = rankdata(cons) + rankdata(depth)
    return ok[int(np.lexsort(([-base_score(r) for r in ok], total))[0])]


SELECTORS = {
    "fixed": lambda rows: rows[0],
    "rank_fusion": rank_fusion,
    "consensus": lambda rows: min(rows, key=lambda r: r["consensus_chamfer"] or 1e9),
    "phase_a": lambda rows: max(rows, key=base_score),
    "oracle": lambda rows: min(rows, key=lambda r: r["chamfer"]),
}


def picks(split: str, n: str, select, skip: str | None = None) -> list[float]:
    return [select(e["rows"][n])["chamfer"] for a, e in sorted(data[split].items()) if a != skip]


def pooled(sets, select, skip: str | None = None) -> float:
    return float(np.mean([np.mean(picks(s, n, select, skip)) for s, n in sets]))


def closure(sets, select, skip: str | None = None) -> float:
    """Average share of the consensus->oracle gap closed, capped per set so one set cannot dominate."""
    out = []
    for s, n in sets:
        c, o = np.mean(picks(s, n, SELECTORS["consensus"], skip)), np.mean(picks(s, n, SELECTORS["oracle"], skip))
        if c - o > 0.005:
            out.append(float(np.clip((c - np.mean(picks(s, n, select, skip))) / (c - o), -1, 1)))
    return float(np.mean(out))


def grid():
    for values in itertools.product(*GRID.values()):
        yield dict(zip(GRID, values))


def best_weights(skip: str | None = None) -> tuple[dict, list]:
    scored = sorted(((closure(TUNE, lambda rows, w=w: new_pick(rows, w), skip), w) for w in grid()),
                    key=lambda t: -t[0])
    return scored[0][1], scored


def table(sets, selectors: dict) -> dict:
    out = {}
    for s, n in sets:
        row = {}
        for name, sel in selectors.items():
            ch = picks(s, n, sel)
            row[name] = {"mean": round(float(np.mean(ch)), 3), "max": round(float(np.max(ch)), 2)}
        c, o = row["consensus"]["mean"], row["oracle"]["mean"]
        for name in row:
            row[name]["gap_closed"] = round((c - row[name]["mean"]) / (c - o), 2) if c - o > 0.005 else None
        out[f"{s} N={n}"] = row
        print(f"\n{s} N={n}")
        for name, v in row.items():
            print(f"  {name:<10} mean {v['mean']:.3f}  max {v['max']:5.2f}  gap closed {v['gap_closed']}")
    return out


def main() -> None:
    if "--weights" in sys.argv:
        w = json.loads(sys.argv[sys.argv.index("--weights") + 1])
    else:
        w, scored = best_weights()
        print("best on tuning data:", scored[:12])
    chosen = {**SELECTORS, "depth": lambda rows: new_pick(rows, w)}
    print("\nweights:", w)
    print("\n===== tuning data")
    tune = table(TUNE, chosen)
    print("\n===== held out")
    held = table(HELD_OUT, chosen)
    print("\npooled gap closed  tune", round(closure(TUNE, chosen["depth"]), 3), " held out", round(closure(HELD_OUT, chosen["depth"]), 3))
    pooled_gap = {name: {"tune": round(closure(TUNE, sel), 3), "held_out": round(closure(HELD_OUT, sel), 3)}
                  for name, sel in chosen.items() if name not in ("consensus", "oracle")}
    print("pooled gap closed by selector:", pooled_gap)

    loo: dict = {}
    for aid in sorted(data["threequarter"]):
        lw, _ = best_weights(skip=aid)
        for s, n in TUNE + HELD_OUT:
            loo.setdefault(f"{s} N={n}", []).append(new_pick(data[s][aid]["rows"][n], lw)["chamfer"])
    loo = {k: round(float(np.mean(v)), 3) for k, v in loo.items()}
    print("\nleave-one-object-out means:", loo)
    (HERE / "results" / "depth_report.json").write_text(
        json.dumps({"weights": w, "pooled_gap_closed": pooled_gap, "tune": tune, "held_out": held, "leave_one_out": loo},
                   indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
