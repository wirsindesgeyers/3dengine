"""Auto-rig the artist meshes (armature removed) with the production rig stage script.

usage: python rig_run.py [--vision] [asset ids...]

Writes results/rig/<id>/ (geometry only) or results/rig_vision/<id>/ (with the configured vision model
refining joints, as the app does when one is set up; this spends API credit).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "workers"))

from _sdk.blender import find_blender, run_blender  # noqa: E402
from assets import ASSETS, CHARACTER_CATS  # noqa: E402

RIG = ROOT / "workers" / "rig_blender" / "rig.py"


def one(asset: dict, blender: str, vision: bool) -> tuple[str, dict]:
    out = HERE / "results" / ("rig_vision" if vision else "rig") / asset["id"]
    out.mkdir(parents=True, exist_ok=True)
    params = out / "rig_params.json"
    params.write_text(json.dumps({
        "animations": True, "regions": [], "rigid_islands": True, "arm_lift": "normal", "rig_type": "auto",
        "ai_rig": vision, "ref_images": [], "preset": "creature" if asset["cat"] != "game_humanoid" else "character",
        "body_map_png": str(out / "body_map.png"), "poses_png": str(out / "poses.png"),
    }), encoding="utf-8")
    p = run_blender(blender, RIG, HERE / "work" / asset["id"] / "gt.glb", out / "rigged.glb", params, timeout=900)
    result = next((json.loads(ln[11:]) for ln in p.stdout.splitlines() if ln.startswith("RIG_RESULT ")), None)
    record = {"ok": bool(result and (out / "rigged.glb").exists()), "result": result,
              "log": [ln[8:] for ln in p.stdout.splitlines() if ln.startswith("RIG_LOG ")]}
    if not record["ok"]:
        record["tail"] = (p.stdout + p.stderr).splitlines()[-30:]
    (out / "rig.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return asset["id"], record


def main() -> None:
    vision = "--vision" in sys.argv
    want = set(sys.argv[1:]) - {"--vision"}
    todo = [a for a in ASSETS if (a["id"] in want if want else a["cat"] in CHARACTER_CATS or a["rig"])]
    blender = find_blender()
    with ThreadPoolExecutor(3) as pool:
        for aid, rec in pool.map(lambda a: one(a, blender, vision), todo):
            r = rec["result"] or {}
            truth = next(a["rig"] for a in ASSETS if a["id"] == aid)
            print(f"{aid:<28} ok={rec['ok']} truth={truth} got={r.get('rig_type')} bones={r.get('bones')} "
                  f"quality={r.get('quality') or r.get('rig_quality')}", flush=True)


if __name__ == "__main__":
    main()
