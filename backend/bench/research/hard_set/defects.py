"""Injected defects: does anything in the pipeline notice when a good mesh is damaged?

usage: python defects.py            builds the cases and scores them with the deterministic checks
       python defects.py --vlm N    also asks the configured vision model about N assets (uses its API credit)

For each asset the best generated candidate (by true error) is the "good" mesh; each defect is applied
to a copy. Deterministic check: the production selector gets [damaged, good seed A, good seed B] with the
damaged one in the default slot; the undamaged mesh in that slot is the control.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent / "shape_views"), str(ROOT / "workers"), str(ROOT / "workers" / "shape_hy3d")]

IDS = ["animal_fox", "animal_stag", "animal_cow", "monster_mushroom", "monster_dino", "pet_chick", "pet_crab",
       "hero_knight", "hero_skeleton", "prop_chair", "ph_carved_wooden_elephant", "ph_horse_statue_01",
       "ph_marble_bust_01", "ph_garden_gnome", "ph_rubber_duck_toy", "khr_barramundifish"]
DEFECTS = ("amputated", "blob", "flattened", "debris", "melted", "noisy")
OUT = HERE / "results" / "defects"


def damage(mesh: trimesh.Trimesh, kind: str, rng) -> trimesh.Trimesh:
    m = mesh.copy()
    v = np.asarray(m.vertices).copy()
    lo, hi = m.bounds
    diag = float(np.linalg.norm(hi - lo))
    c = v.mean(0)
    if kind == "amputated":  # flatten the furthest-reaching part into a stump (stays watertight)
        p = v[np.argmax(np.linalg.norm(v - c, axis=1))]
        n = (p - c) / np.linalg.norm(p - c)
        q = p - n * 0.2 * diag
        near = np.linalg.norm(v - p, axis=1) < 0.3 * diag
        over = np.clip((v - q) @ n, 0, None) * near
        v -= over[:, None] * n
    elif kind == "blob":  # extra mass grown out of the surface
        i = int(rng.integers(len(v)))
        p, n = v[i], m.vertex_normals[i]
        w = np.clip(1 - (np.linalg.norm(v - p, axis=1) / (0.17 * diag)) ** 2, 0, None) ** 2
        v += (0.18 * diag * w)[:, None] * n
    elif kind == "flattened":  # depth collapses along the longer horizontal axis
        ax = 0 if (hi - lo)[0] > (hi - lo)[2] else 2
        v[:, ax] = c[ax] + (v[:, ax] - c[ax]) * 0.55
    elif kind == "debris":  # one small loose ball next to the body
        i = int(np.argmax(v @ np.array([0.6, 0.7, 0.4])))
        ball = trimesh.creation.icosphere(subdivisions=2, radius=0.035 * diag)
        ball.apply_translation(v[i] + m.vertex_normals[i] * 0.12 * diag)
        return trimesh.util.concatenate([m, ball])
    elif kind == "melted":
        trimesh.smoothing.filter_laplacian(m, lamb=0.6, iterations=60)
        return m
    elif kind == "noisy":
        v += m.vertex_normals * rng.normal(0, 0.007 * diag, (len(v), 1))
    m.vertices = v
    return m


def look_at(points: np.ndarray, azim: float, elev: float):
    a, e = np.radians(azim), np.radians(elev)
    eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])  # glTF: +Y up, front +Z
    fwd = -eye
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.stack([points @ right, points @ down, points @ fwd + 8.0], axis=1)


def clay_sheet(mesh: trimesh.Trimesh, size: int = 384) -> Image.Image:
    """Four shaded grey views (front, right, back, three-quarter from above) in one 2x2 picture."""
    from depth_fit import rasterize

    lo, hi = mesh.bounds
    p = (np.asarray(mesh.vertices) - (lo + hi) / 2) / np.linalg.norm(hi - lo) * 2
    f = np.asarray(mesh.faces)
    sheet = Image.new("RGB", (size * 2, size * 2), (235, 235, 238))
    for k, (name, azim, elev) in enumerate((("front", 0, 5), ("right side", 90, 5), ("back", 180, 5), ("3/4 above", 35, 30))):
        cam = look_at(p, azim, elev)
        focal = size * 8.0 / 2.15
        depth, face = rasterize(cam, f, {"size": size, "intrinsics": (focal, focal, size / 2, size / 2)})
        tri = cam[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        light = np.array([-0.35, -0.55, -0.76])
        shade = 55 + 170 * np.abs(n @ light)
        img = np.full((size, size, 3), (235, 235, 238), np.uint8)
        img[face >= 0] = shade[face[face >= 0]][:, None].astype(np.uint8)
        tile = Image.fromarray(img)
        ImageDraw.Draw(tile).text((6, 4), name, fill=(40, 40, 40))
        sheet.paste(tile, (size * (k % 2), size * (k // 2)))
    return sheet


def build(aid: str) -> dict:
    from candidates import decimate_for_scoring, score_candidates
    from metrics import compare, norm

    runs = json.loads((HERE / "results" / "runs.json").read_text(encoding="utf-8"))
    metrics = json.loads((HERE / "results" / "metrics.json").read_text(encoding="utf-8"))
    keys = sorted((k for k in metrics if k.startswith(f"{aid}/persp34/")), key=lambda k: metrics[k]["chamfer"])
    good = decimate_for_scoring(trimesh.load(runs[keys[0]]["mesh"], force="mesh"))
    peers = [decimate_for_scoring(trimesh.load(runs[k]["mesh"], force="mesh")) for k in keys[1:3]]
    image = Image.open(HERE / "work" / aid / "inputs" / "persp34.png").convert("RGBA")
    gt = np.load(HERE / "work" / aid / "gt_points.npy").astype(np.float64)
    out = {}
    for kind in ("good", *DEFECTS):
        mesh = good if kind == "good" else damage(good, kind, np.random.default_rng(0))
        mesh.export(OUT / f"{aid}__{kind}.glb")
        clay_sheet(mesh).save(OUT / f"{aid}__{kind}.png")
        res = score_candidates([(1234, mesh, 0.0), (1, peers[0], 0.0), (2, peers[1], 0.0)], image)
        row = next(r for r in res["scores"] if r["seed"] == 1234)
        out[kind] = {"chamfer": compare(gt, norm(mesh))["chamfer"], "kept": res["best_seed"] == 1234,
                     "iou": row["silhouette_iou"], "penalty": row["penalty"], "score": row["score"]}
    return out


PROMPT_SYSTEM = (
    "You inspect a 3D mesh generated from a single picture. Image 1 is the source picture. Image 2 shows the mesh "
    "as grey clay from four views (front, right side, back, three-quarter from above); it has no colours on purpose. "
    "Hidden sides are guesses, so judge only clear, large faults. Reply with JSON only."
)
PROMPT_USER = (
    'Return {"note": "<one short sentence>", "part_missing": bool (a limb, head, leg or other whole part cut off or '
    'absent), "extra_geometry": bool (a lump or mass that is not in the picture), "flattened": bool (squashed in '
    'depth), "floating_piece": bool (a loose piece not attached to the body), "surface_damaged": bool (melted '
    'away detail, or noisy and bumpy surface), "acceptable": bool (usable as a game asset of the pictured thing)}'
)
FLAG = {"amputated": "part_missing", "blob": "extra_geometry", "flattened": "flattened", "debris": "floating_piece",
        "melted": "surface_damaged", "noisy": "surface_damaged"}


def ask(job):
    import io

    from _sdk import ai

    aid, kind = job
    settings = ai.load_settings()
    cfg = ai.vision_config(settings)
    images = []
    src = Image.open(HERE / "work" / aid / "inputs" / "persp34.png").convert("RGBA").resize((512, 512))
    for im in (Image.alpha_composite(Image.new("RGBA", src.size, (255, 255, 255, 255)), src).convert("RGB"),
               Image.open(OUT / f"{aid}__{kind}.png")):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        images.append(buf.getvalue())
    try:
        return aid, kind, ai.llm_json(cfg, PROMPT_SYSTEM, PROMPT_USER, images=images)
    except Exception as e:
        return aid, kind, {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = HERE / "results" / "defects.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cases": {}, "vlm": {}}
    todo = [a for a in IDS if a not in data["cases"]]
    with ProcessPoolExecutor(4) as pool:
        for aid, res in zip(todo, pool.map(build, todo)):
            data["cases"][aid] = res
            path.write_text(json.dumps(data, indent=1), encoding="utf-8")
            print(aid, {k: (v["chamfer"], v["kept"], v["iou"]) for k, v in res.items()}, flush=True)

    cases = data["cases"]
    print(f"\n{'defect':<10} {'chamfer':>8} {'dIoU':>7} {'penalized':>10} {'selector keeps it':>18}")
    for kind in ("good", *DEFECTS):
        rows = [c[kind] for c in cases.values()]
        d_iou = np.mean([c[kind]["iou"] - c["good"]["iou"] for c in cases.values()])
        penal = np.mean([c[kind]["penalty"] > c["good"]["penalty"] + 0.05 for c in cases.values()])
        print(f"{kind:<10} {np.mean([r['chamfer'] for r in rows]):8.2f} {d_iou:7.3f} {penal:10.2f} "
              f"{sum(r['kept'] for r in rows):>10}/{len(rows)}")

    if "--vlm" in sys.argv:
        n = int(sys.argv[sys.argv.index("--vlm") + 1])
        from _sdk import ai

        model = (ai.vision_config(ai.load_settings()) or {}).get("model")
        if not model:
            raise SystemExit("no vision model configured")
        done = data["vlm"].setdefault(model, {})
        jobs = [(a, k) for a in IDS[:n] for k in ("good", *DEFECTS) if f"{a}/{k}" not in done]
        print(f"\nasking {model}: {len(jobs)} calls", flush=True)
        with ThreadPoolExecutor(4) as pool:
            for aid, kind, answer in pool.map(ask, jobs):
                if "error" not in answer:
                    done[f"{aid}/{kind}"] = answer
                else:
                    print(aid, kind, answer["error"])
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for model, answers in data["vlm"].items():
        print(f"\n== {model}")
        for kind in ("good", *DEFECTS):
            rows = [v for k, v in answers.items() if k.endswith("/" + kind)]
            if not rows:
                continue
            rejected = np.mean([not r.get("acceptable", True) for r in rows])
            flagged = np.mean([bool(r.get(FLAG[kind])) for r in rows]) if kind != "good" else np.mean(
                [any(r.get(x) for x in set(FLAG.values())) for r in rows])
            print(f"  {kind:<10} n={len(rows):<3} right flag {flagged:.2f}   rejected {rejected:.2f}")


if __name__ == "__main__":
    main()
