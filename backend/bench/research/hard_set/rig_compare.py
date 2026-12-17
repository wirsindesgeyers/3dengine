"""Automatic rig against the artist's rig on the same mesh.

usage: python rig_compare.py [results dir name, default "rig"]

Needs rig_run.py first. Reports the skeleton type chosen, joint distance to the artist's joints (% of the
mesh diagonal) and how much each skin deforms on its own locomotion clips.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "workers"))

from _sdk.blender import find_blender, run_blender  # noqa: E402
from assets import ASSETS  # noqa: E402

# landmark -> (artist bone, end), (our bone with {s} for the side, end); side-agnostic: nearest of both sides
QUAD = {
    "head": (("Head", "head"), ("Head", "head")),
    "neck": (("Neck1", "head"), ("Neck", "head")),
    "front hip": (("FrontUpperLeg.{a}", "head"), ("Front{s}UpperLeg", "head")),
    "front knee": (("FrontLowerLeg.{a}", "head"), ("Front{s}LowerLeg", "head")),
    "front foot": (("FrontLowerLeg.{a}", "tail"), ("Front{s}LowerLeg", "tail")),
    "back hip": (("BackLeg.{a}", "head"), ("Back{s}UpperLeg", "head")),
    "back foot": (("BackLowerLeg.{a}", "tail"), ("Back{s}LowerLeg", "tail")),
}
KAYKIT = {
    "head": (("head", "head"), ("Head", "head")),
    "shoulder": (("upperarm.{a}", "head"), ("{S}UpperArm", "head")),
    "elbow": (("lowerarm.{a}", "head"), ("{S}LowerArm", "head")),
    "wrist": (("wrist.{a}", "head"), ("{S}Hand", "head")),
    "hip": (("upperleg.{a}", "head"), ("{S}UpperLeg", "head")),
    "knee": (("lowerleg.{a}", "head"), ("{S}LowerLeg", "head")),
    "ankle": (("foot.{a}", "head"), ("{S}Foot", "head")),
}
MONSTER = {
    "head": (("Head", "head"), ("Head", "head")),
    "shoulder": (("UpperArm.{a}", "head"), ("{S}UpperArm", "head")),
    "elbow": (("LowerArm.{a}", "head"), ("{S}LowerArm", "head")),
    "hip": (("UpperLeg.{a}", "head"), ("{S}UpperLeg", "head")),
    "knee": (("LowerLeg.{a}", "head"), ("{S}LowerLeg", "head")),
}
MAPS = {"animals": QUAD, "kk_adv": KAYKIT, "kk_skl": KAYKIT, "monsters": MONSTER}


def evaluate(path: Path, drop: str, blender: str) -> dict:
    p = run_blender(blender, HERE / "rig_eval.py", path, drop, timeout=900)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("EVAL ")), None)
    return json.loads(line[5:]) if line else {"error": (p.stdout + p.stderr)[-600:]}


def landmarks(table: dict, artist: dict, ours: dict) -> dict:
    out = {}
    for name, ((a_bone, a_end), (o_bone, o_end)) in table.items():
        dists = []
        for a in ("L", "R") if artist.get(a_bone.format(a="L")) or artist.get(a_bone.format(a="l")) else ("L",):
            key = next((k for k in (a_bone.format(a=a), a_bone.format(a=a.lower())) if k in artist), None)
            if key is None:
                continue
            options = [ours[k][o_end] for k in {o_bone.format(s=s, S=S) for s, S in (("L", "Left"), ("R", "Right"))} if k in ours]
            if options:
                dists.append(min(float(np.linalg.norm(np.subtract(artist[key][a_end], o))) for o in options))
        if dists:
            out[name] = round(100 * float(np.mean(dists)), 1)
    return out


def worst(ev: dict) -> dict | None:
    clips = ev.get("clips") or {}
    if not clips:
        return None
    return {k: max(c[k] for c in clips.values()) for k in ("stretch_max", "stretch_p99", "torn_pct", "motion_pct")}


def one(asset: dict, folder: str, blender: str) -> tuple[str, dict]:
    record = json.loads((HERE / "results" / folder / asset["id"] / "rig.json").read_text(encoding="utf-8"))
    res = record.get("result") or {}
    row: dict = {"truth": asset["rig"], "got": res.get("rig_type"), "quality": res.get("rig_quality"), "cat": asset["cat"]}
    stats = json.loads((HERE / "work" / asset["id"] / "stats.json").read_text(encoding="utf-8"))
    row["artist_bones"] = stats["joints"]
    if record["ok"]:
        ours = evaluate(HERE / "results" / folder / asset["id"] / "rigged.glb", "", blender)
        row["ours"] = worst(ours)
        if stats["joints"]:
            main = json.loads((HERE / "data" / asset["id"] / "asset.json").read_text(encoding="utf-8"))["main"]
            artist = evaluate(HERE / "data" / asset["id"] / main, asset["drop"] or "", blender)
            row["artist"] = worst(artist)
            table = MAPS.get(asset["pack"])
            if table and "joints" in artist and "joints" in ours:
                row["landmarks"] = landmarks(table, artist["joints"], ours["joints"])
    return asset["id"], row


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "rig"
    todo = [a for a in ASSETS if (HERE / "results" / folder / a["id"] / "rig.json").exists()]
    blender = find_blender()
    with ThreadPoolExecutor(4) as pool:
        rows = dict(pool.map(lambda a: one(a, folder, blender), todo))
    (HERE / "results" / f"{folder}_compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for aid, r in rows.items():
        o, a = r.get("ours") or {}, r.get("artist") or {}
        lm = r.get("landmarks") or {}
        print(f"{aid:<26} {str(r['truth']):<9} -> {str(r['got']):<9} "
              f"ours torn {o.get('torn_pct', '-'):<5} p99 {o.get('stretch_p99', '-'):<6} | "
              f"artist torn {a.get('torn_pct', '-'):<5} p99 {a.get('stretch_p99', '-'):<5} | "
              f"joints {round(float(np.mean(list(lm.values()))), 1) if lm else '-'} {lm}")
    known = [r for r in rows.values() if r["truth"]]
    print(f"type correct: {sum(r['truth'] == r['got'] for r in known)}/{len(known)}")


if __name__ == "__main__":
    main()
