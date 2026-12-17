"""Benchmark for Idea 2 (Best-of-N shape generation & selection).

Modes:
  --collect   Generate 4 seeds [1234, 1, 2, 3] for Poly Haven 3/4 views, frontal views, and
              real job images, saving candidate .glb meshes and ground-truth metrics so selectors
              can be iterated and compared offline without re-running diffusion.
  --eval      Evaluate Fixed Seed vs Silhouette vs Failure Detectors vs Consensus vs Combined vs Oracle.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "workers"), str(ROOT / "workers" / "third_party" / "Hunyuan3D-2")]
os.environ.setdefault("HARNESS_STORAGE", str(ROOT / "storage"))

SEEDS = [1234, 1, 2, 3]
REAL_JOBS = ["1801fbf4f94a", "37ff1450e781", "78458b145532", "9b4a918e350f"]


def _load_pipeline():
    import torch
    import yaml

    from _sdk.gpu_load import build_on_gpu, stream_weights
    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

    model_dir = ROOT / "storage" / "models" / "hy3d2mini_turbo"
    dit_dir = model_dir / "hunyuan3d-dit-v2-mini-turbo"
    vae_dir = model_dir / "hunyuan3d-vae-v2-mini-turbo"
    dtype = torch.float16

    t0 = time.perf_counter()
    cfg = yaml.safe_load((dit_dir / "config.yaml").read_text(encoding="utf-8"))
    modules = {n: build_on_gpu(lambda n=n: instantiate_from_config(cfg[n]), dtype) for n in ("conditioner", "model")}
    stream_weights(dit_dir / "model.fp16.safetensors", modules, strict_groups=("conditioner", "model"))
    vae_cfg = yaml.safe_load((vae_dir / "config.yaml").read_text(encoding="utf-8"))
    modules["vae"] = build_on_gpu(lambda: instantiate_from_config(vae_cfg), dtype)
    stream_weights(vae_dir / "model.fp16.safetensors", {"": modules["vae"]}, strict_groups=())
    modules["vae"].enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
    pipe = Hunyuan3DDiTFlowMatchingPipeline(
        vae=modules["vae"],
        model=modules["model"],
        conditioner=modules["conditioner"],
        scheduler=instantiate_from_config(cfg["scheduler"]),
        image_processor=instantiate_from_config(cfg["image_processor"]),
        device="cuda",
        dtype=dtype,
    )
    print(f"loaded hy3d2mini_turbo in {time.perf_counter() - t0:.1f}s", flush=True)
    return pipe, torch


def _find_job_rgba(job_id: str) -> Path | None:
    for stage in ("02_bg_remove", "01_bg_remove"):
        d = ROOT / "storage" / "jobs" / job_id / stage
        if d.is_dir():
            pngs = sorted(d.glob("*.png"))
            if pngs:
                return pngs[0]
    return None


def collect() -> None:
    from PIL import Image

    from metrics import compare, load_gt, norm

    pipe, torch = _load_pipeline()
    assets = sorted(os.path.basename(d) for d in glob.glob(str(HERE / "views" / "*")))
    out_34 = HERE / "results" / "seeds"
    out_front = HERE / "results" / "seeds_front"
    out_real = HERE / "results" / "seeds_real"
    for d in (out_34, out_front, out_real):
        d.mkdir(parents=True, exist_ok=True)

    data: dict = {"seeds": SEEDS, "threequarter": {}, "front": {}, "real": {}}

    # 1. Poly Haven 3/4 views (8 objects x 4 seeds)
    for aid in assets:
        img_path = HERE / "views" / aid / "threequarter.png"
        img = Image.open(img_path).convert("RGBA")
        gt = load_gt(aid)
        rows = []
        for seed in SEEDS:
            glb = out_34 / f"{aid}_{seed}.glb"
            t = time.perf_counter()
            mesh = pipe(
                image=img,
                num_inference_steps=5,
                guidance_scale=5.0,
                octree_resolution=256,
                num_chunks=20000,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="trimesh",
                enable_pbar=False,
            )[0]
            torch.cuda.synchronize()
            gen_s = round(time.perf_counter() - t, 2)
            mesh.export(glb)
            m = compare(gt, norm(mesh))
            rows.append({"seed": seed, "mesh": str(glb), "gen_s": gen_s, **m})
        data["threequarter"][aid] = {"image": str(img_path), "candidates": rows}
        print("[3/4]", aid, [(r["seed"], r["chamfer"]) for r in rows], flush=True)

    # 2. Hard views: frontal views on all 8 Poly Haven assets (known depth ambiguity / collapse failures)
    for aid in assets:
        img_path = HERE / "views" / aid / "front.png"
        img = Image.open(img_path).convert("RGBA")
        gt = load_gt(aid)
        rows = []
        for seed in SEEDS:
            glb = out_front / f"{aid}_{seed}.glb"
            t = time.perf_counter()
            mesh = pipe(
                image=img,
                num_inference_steps=5,
                guidance_scale=5.0,
                octree_resolution=256,
                num_chunks=20000,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="trimesh",
                enable_pbar=False,
            )[0]
            torch.cuda.synchronize()
            gen_s = round(time.perf_counter() - t, 2)
            mesh.export(glb)
            m = compare(gt, norm(mesh))
            rows.append({"seed": seed, "mesh": str(glb), "gen_s": gen_s, **m})
        data["front"][aid] = {"image": str(img_path), "candidates": rows}
        print("[front]", aid, [(r["seed"], r["chamfer"]) for r in rows], flush=True)

    # 3. Real storage job cutouts (unseen real user inputs)
    for jid in REAL_JOBS:
        img_path = _find_job_rgba(jid)
        if not img_path:
            continue
        img = Image.open(img_path).convert("RGBA")
        rows = []
        for seed in SEEDS:
            glb = out_real / f"{jid}_{seed}.glb"
            t = time.perf_counter()
            mesh = pipe(
                image=img,
                num_inference_steps=5,
                guidance_scale=5.0,
                octree_resolution=256,
                num_chunks=20000,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="trimesh",
                enable_pbar=False,
            )[0]
            torch.cuda.synchronize()
            gen_s = round(time.perf_counter() - t, 2)
            mesh.export(glb)
            rows.append({"seed": seed, "mesh": str(glb), "gen_s": gen_s, "tris": int(len(mesh.faces))})
        data["real"][jid] = {"image": str(img_path), "candidates": rows}
        print("[real]", jid, [(r["seed"], r["tris"], r["gen_s"]) for r in rows], flush=True)

    out_json = HERE / "results" / "candidates_gt.json"
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("saved", out_json, flush=True)


EXTRA_SEEDS = [4, 5, 6, 7]
VIEW_DIRS = {"threequarter": "seeds", "front": "seeds_front", "persp": "seeds_persp"}


def extend() -> None:
    """Grow every Poly Haven split to 8 seeds and add the held-out perspective split (Phase B)."""
    from PIL import Image

    from metrics import compare, load_gt, norm

    pipe, torch = _load_pipeline()
    out_json = HERE / "results" / "candidates_gt.json"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assets = sorted(os.path.basename(d) for d in glob.glob(str(HERE / "views" / "*")))
    for split, folder in VIEW_DIRS.items():
        out = HERE / "results" / folder
        out.mkdir(parents=True, exist_ok=True)
        for aid in assets:
            img_path = HERE / "views" / aid / f"{split}.png"
            entry = data.setdefault(split, {}).setdefault(aid, {"image": str(img_path), "candidates": []})
            have = {c["seed"] for c in entry["candidates"]}
            img = Image.open(img_path).convert("RGBA")
            gt = load_gt(aid)
            for seed in SEEDS + EXTRA_SEEDS:
                if seed in have:
                    continue
                glb = out / f"{aid}_{seed}.glb"
                t = time.perf_counter()
                mesh = pipe(image=img, num_inference_steps=5, guidance_scale=5.0, octree_resolution=256,
                            num_chunks=20000, generator=torch.Generator("cuda").manual_seed(seed),
                            output_type="trimesh", enable_pbar=False)[0]
                torch.cuda.synchronize()
                gen_s = round(time.perf_counter() - t, 2)
                mesh.export(glb)
                entry["candidates"].append({"seed": seed, "mesh": str(glb), "gen_s": gen_s, **compare(gt, norm(mesh))})
            out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
            print(f"[{split}]", aid, [(r["seed"], r["chamfer"]) for r in entry["candidates"]], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--extend", action="store_true", help="8 seeds per split + the perspective split")
    args = ap.parse_args()
    if args.collect:
        collect()
    if args.extend:
        extend()


if __name__ == "__main__":
    main()
