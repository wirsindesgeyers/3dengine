"""Our end-to-end outputs against the real assets they were rendered from.

usage (GPU env python, which has numpy and trimesh):  python compare_e2e.py <e2e scratch dir>

Writes <scratch>/compare/<case>/{ours,artist}/*.png, <scratch>/compare.json and <scratch>/compare.html.
"""
import base64
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shape_views"))
from metrics import compare, norm  # noqa: E402

BLENDER = os.environ.get("BLENDER_PATH") or r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
ROBLOX_TRIS, ROBLOX_INFLUENCES = 20000, 4


def blender(script: str, *args: str) -> str:
    run = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "-P", str(HERE / script), "--", *args],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    return run.stdout


def tagged(stdout: str, tag: str) -> dict:
    line = next((ln for ln in stdout.splitlines() if ln.startswith(tag + " ")), None)
    return json.loads(line[len(tag) + 1:]) if line else {"error": "no output"}


def png(path: Path, size: int = 220) -> str:
    im = Image.open(path).convert("RGBA")
    im.thumbnail((size, size))
    buf = BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    scratch = Path(sys.argv[1]).resolve()
    jobs = json.loads((scratch / "e2e.json").read_text(encoding="utf-8"))
    rows = {}
    for key, job in jobs.items():
        aid, view = key.split("/")
        case = scratch / "compare" / f"{aid}__{view}"
        row = {"asset": aid, "view": view, "status": job["status"], "seconds": job["seconds"]}
        rows[key] = row
        if job["status"] != "done":
            row["error"] = job.get("error")
            continue
        stages = {s["worker"]: s["data"] for s in job["result"]["stages"]}
        final = Path(job["dir"]) / job["result"]["model_url"].split(f"/files/{job['id']}/")[1]
        asset = json.loads((HERE / "data" / aid / "asset.json").read_text(encoding="utf-8"))
        source = HERE / "data" / aid / asset["main"]
        row["ours"] = tagged(blender("render_pair.py", str(final), str(case / "ours")), "PAIR")
        row["artist"] = tagged(blender("render_pair.py", str(source), str(case / "artist"), asset.get("drop") or ""), "PAIR")
        gt = np.load(HERE / "work" / aid / "gt_points.npy").astype(np.float64)
        shaped = Path(job["dir"]) / "02_postprocess" / "model.glb"
        row["shape"] = compare(gt, norm(trimesh.load(shaped, force="mesh")))
        post, tex, rig = stages.get("postprocess", {}), stages.get("texture_hy3d", {}), stages.get("rig_blender", {})
        row["watertight"] = tex.get("watertight", post.get("watertight"))
        ref = tex.get("reference", {})
        row["texture"] = {"fidelity": ref.get("fidelity", {}).get("score"), "applied": ref.get("applied"),
                          "camera": ref.get("camera"), "seen": tex.get("texture_seen")}
        if rig:
            q = rig.get("rig_quality", {})
            row["rig"] = {"type": rig.get("rig_type"), "bones": rig.get("bones"), "torn_pct": q.get("torn_pct"),
                          "stretch_max": q.get("stretch_max")}
            row["artist_motion"] = tagged(blender("rig_eval.py", str(source), asset.get("drop") or ""), "EVAL")
            row["our_motion"] = tagged(blender("rig_eval.py", str(final)), "EVAL")
        row["roblox_ok"] = bool(row["ours"].get("tris", 10**9) <= ROBLOX_TRIS
                                and row["ours"].get("max_influences", 99) <= ROBLOX_INFLUENCES and row["watertight"])
        print(key, "chamfer", row["shape"]["chamfer"], "fidelity", row["texture"]["fidelity"],
              "rig", row.get("rig", {}).get("type"), flush=True)
    (scratch / "compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    cells = []
    for key, r in rows.items():
        aid, view = r["asset"], r["view"]
        if r["status"] != "done":
            cells.append(f"<section><h3>{aid} · {view}</h3><p class=bad>falhou: {r['error']}</p></section>")
            continue
        case = scratch / "compare" / f"{aid}__{view}"
        imgs = [f"<figure><img src='{png(HERE / 'work' / aid / 'inputs' / (view + '.png'))}'><figcaption>entrada</figcaption></figure>"]
        for who, label in (("artist", "artista"), ("ours", "3dengine")):
            for shot, name in (("ref", "3/4"), ("side", "lado"), ("back", "costas")):
                imgs.append(f"<figure class={who}><img src='{png(case / who / (shot + '.png'))}'><figcaption>{label} · {name}</figcaption></figure>")
        a, o = r["artist"], r["ours"]
        facts = [f"erro de forma {r['shape']['chamfer']}%", f"fidelidade {r['texture']['fidelity']}",
                 f"triângulos {a.get('tris')} → {o.get('tris')}"]
        if "rig" in r:
            facts.append(f"rig {r['rig']['type']}, {a.get('joints')} → {o.get('joints')} ossos, rasgo {r['rig']['torn_pct']}%")
        cells.append(f"<section><h3>{aid} · {view}</h3><p>{' · '.join(facts)}</p><div class=row>{''.join(imgs)}</div></section>")
    style = ("<style>body{font-family:var(--font-sans,system-ui);margin:0}section{margin:0 0 20px}h3{margin:0;font-size:14px}"
             "p{margin:2px 0 6px;font-size:12px;color:var(--muted-foreground,#888)}.row{display:grid;"
             "grid-template-columns:repeat(7,1fr);gap:4px}figure{margin:0;background:#8b929a;border-radius:6px;overflow:hidden}"
             "img{width:100%;display:block}figcaption{font-size:10px;text-align:center;padding:2px;background:#0006;color:#fff}"
             "figure.ours{outline:2px solid var(--primary,#4a8);outline-offset:-2px}.bad{color:var(--destructive,#c44)}"
             "@media(max-width:600px){.row{grid-template-columns:repeat(4,1fr)}}</style>")
    (scratch / "compare.html").write_text("<!doctype html><meta charset=utf-8>" + style + "".join(cells), encoding="utf-8")
    print("COMPARE_DONE", len(rows))


if __name__ == "__main__":
    main()
