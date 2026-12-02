"""Shape A/B on the rendered views: Hunyuan3D-2mini turbo (front only, what production uses)
vs Hunyuan3D-2mv turbo (front/left/back/right). Same loader as workers/shape_hy3d.

usage: python run_shape.py mini|mv [asset ...]
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repo root (backend/bench/research/<dir>/<file>)
sys.path[:0] = [str(ROOT / "workers"), str(ROOT / "workers" / "third_party" / "Hunyuan3D-2")]
os.environ.setdefault("HARNESS_STORAGE", str(ROOT / "storage"))

import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from _sdk.gpu_load import build_on_gpu, stream_weights  # noqa: E402
from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config  # noqa: E402

HERE = Path(__file__).parent
VARIANTS = {
    "mini": ("hy3d2mini_turbo", "hunyuan3d-dit-v2-mini-turbo", "hunyuan3d-vae-v2-mini-turbo"),
    "mv": ("hy3d2mv_turbo", "hunyuan3d-dit-v2-mv-turbo", ""),
    "mini34": ("hy3d2mini_turbo", "hunyuan3d-dit-v2-mini-turbo", "hunyuan3d-vae-v2-mini-turbo"),
}
variant = sys.argv[1]
model, dit_sub, vae_sub = VARIANTS[variant]
root = ROOT / "storage" / "models" / model
dit_dir = root / dit_sub
dtype = torch.float16

t = time.perf_counter()
cfg = yaml.safe_load((dit_dir / "config.yaml").read_text(encoding="utf-8"))
modules = {n: build_on_gpu(lambda n=n: instantiate_from_config(cfg[n]), dtype)
           for n in ("conditioner", "model") + (() if vae_sub else ("vae",))}
stream_weights(dit_dir / "model.fp16.safetensors", modules,
               strict_groups=("conditioner", "model"))
if vae_sub:
    vae_cfg = yaml.safe_load((root / vae_sub / "config.yaml").read_text(encoding="utf-8"))
    modules["vae"] = build_on_gpu(lambda: instantiate_from_config(vae_cfg), dtype)
    stream_weights(root / vae_sub / "model.fp16.safetensors", {"": modules["vae"]}, strict_groups=())
    modules["vae"].enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
pipe = Hunyuan3DDiTFlowMatchingPipeline(vae=modules["vae"], model=modules["model"], conditioner=modules["conditioner"],
                                        scheduler=instantiate_from_config(cfg["scheduler"]),
                                        image_processor=instantiate_from_config(cfg["image_processor"]),
                                        device="cuda", dtype=dtype)
print(f"{variant}: loaded in {time.perf_counter() - t:.0f}s, VRAM {torch.cuda.memory_allocated() / 2**20:.0f} MB", flush=True)

out_dir = HERE / "results" / variant
out_dir.mkdir(parents=True, exist_ok=True)
assets = sys.argv[2:] or sorted(os.path.basename(d) for d in glob.glob(str(HERE / "views" / "*")))
timing = {}
for a in assets:
    views = {v: Image.open(HERE / "views" / a / f"{v}.png").convert("RGBA") for v in ("front", "left", "back", "right")}
    image = views if variant == "mv" else (Image.open(HERE / "views" / a / "threequarter.png").convert("RGBA")
                                           if variant == "mini34" else views["front"])
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    mesh = pipe(image=image, num_inference_steps=5, guidance_scale=5.0, octree_resolution=256, num_chunks=20000,
                generator=torch.Generator("cuda").manual_seed(1234), output_type="trimesh", enable_pbar=False)[0]
    dt = time.perf_counter() - t
    mesh.export(out_dir / f"{a}.glb")
    timing[a] = {"s": round(dt, 1), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20), "tris": len(mesh.faces)}
    print(a, timing[a], flush=True)
(out_dir / "timing.json").write_text(json.dumps(timing, indent=1))
