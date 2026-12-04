"""Generate candidate shapes (Hunyuan3D-2mini turbo, production settings) for every hard-set input.

usage: python run_shapes.py            (resumable: existing meshes are kept)

Clean views get seeds 1234, 1, 2, 3; degraded inputs get the first three, so they pair with `persp34`.
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image

from assets import ASSETS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shape_views"))
from bench_best_of_n import _load_pipeline  # noqa: E402

SEEDS = [1234, 1, 2, 3]
CLEAN = ("persp34", "front", "persp20")


def jobs():
    for a in ASSETS:
        inputs = HERE / "work" / a["id"] / "inputs"
        for img in sorted(inputs.glob("*.png"), key=lambda p: (p.stem not in CLEAN, p.stem)):
            for seed in SEEDS if img.stem in CLEAN else SEEDS[:3]:
                yield a["id"], img.stem, seed, img


def main() -> None:
    runs_path = HERE / "results" / "runs.json"
    runs_path.parent.mkdir(exist_ok=True)
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else {}
    todo = [j for j in jobs() if f"{j[0]}/{j[1]}/{j[2]}" not in runs]
    print(len(todo), "meshes to generate", flush=True)
    if not todo:
        return
    pipe, torch = _load_pipeline()
    torch.cuda.reset_peak_memory_stats()
    for i, (aid, view, seed, img) in enumerate(todo, 1):
        out = HERE / "results" / "mesh" / aid / f"{view}_{seed}.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        key = f"{aid}/{view}/{seed}"
        try:
            mesh = pipe(image=Image.open(img).convert("RGBA"), num_inference_steps=5, guidance_scale=5.0,
                        octree_resolution=256, num_chunks=20000, generator=torch.Generator("cuda").manual_seed(seed),
                        output_type="trimesh", enable_pbar=False)[0]
            torch.cuda.synchronize()
            seconds = round(time.perf_counter() - t, 2)
            mesh.export(out)
            runs[key] = {"mesh": str(out), "gen_s": seconds, "faces": int(len(mesh.faces))}
        except Exception as e:  # a failed generation is a result too
            runs[key] = {"mesh": None, "error": f"{type(e).__name__}: {e}"}
        if i % 10 == 0 or i == len(todo):
            runs_path.write_text(json.dumps(runs, indent=1), encoding="utf-8")
            print(f"{i}/{len(todo)} {key} {runs[key].get('gen_s', runs[key].get('error'))}", flush=True)
    runs["_peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    runs_path.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print("done; peak VRAM GB", runs["_peak_vram_gb"])


if __name__ == "__main__":
    main()
