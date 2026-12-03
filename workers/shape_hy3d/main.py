"""Image -> mesh with Hunyuan3D-2 shape models (2mini turbo by default), low-RAM loader.

params:
  input              RGBA image
  model              folder under storage/models                         [hy3d2mini_turbo]
  dit_subfolder      DiT subfolder                                        [hunyuan3d-dit-v2-mini-turbo]
  vae_subfolder      turbo VAE for FlashVDM ("" = use the VAE in the DiT ckpt)  [hunyuan3d-vae-v2-mini-turbo]
  steps              diffusion steps (turbo: 5)                           [5]
  guidance           guidance scale                                       [5.0]
  octree_resolution  volume decoding resolution                           [256]
  num_chunks         query points per decoding chunk (lower = less VRAM)  [20000]
  seed               base random seed                                     [1234]
  candidates         number of seeds to generate and rank best-of-N (1..8) [1]

Why a custom loader: the stock `from_single_file` reads the whole checkpoint into RAM
and instantiates every module in fp32 on the CPU first (~11 GB peak for 2mini). Here
each module is instantiated directly on the GPU, cast to fp16, and weights are copied
one tensor at a time from the mmap'd safetensors file: host RAM stays ~1-2 GB.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024


def main(ctx: StageContext) -> dict:
    p = ctx.params
    root = Path(os.environ["HARNESS_STORAGE"]) / "models" / p.get("model", "hy3d2mini_turbo")
    dit_dir = root / p.get("dit_subfolder", "hunyuan3d-dit-v2-mini-turbo")
    vae_sub = p.get("vae_subfolder", "hunyuan3d-vae-v2-mini-turbo")
    steps = int(p.get("steps", 5))

    ctx.progress(2, label="Carregando Hunyuan3D (low-RAM)", step=1, total=4)
    t = time.perf_counter()
    import torch
    import yaml
    from PIL import Image

    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

    from _sdk.gpu_load import build_on_gpu, stream_weights

    dtype = torch.float16
    cfg = yaml.safe_load((dit_dir / "config.yaml").read_text(encoding="utf-8"))
    modules = {}
    for name in ("conditioner", "model") + (() if vae_sub else ("vae",)):
        modules[name] = build_on_gpu(lambda: instantiate_from_config(cfg[name]), dtype)
        ctx.progress(2 + 6 * len(modules), label=f"Instanciado: {name}", step=1, total=4)
    stream_weights(dit_dir / "model.fp16.safetensors", modules, strict_groups=("conditioner", "model"))

    if vae_sub:  # FlashVDM turbo VAE replaces the one bundled in the DiT checkpoint
        vae_dir = root / vae_sub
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
    load_s = time.perf_counter() - t
    vram_after_load = round(torch.cuda.memory_allocated() / MB)

    ctx.check_cancel()
    image = Image.open(p["input"]).convert("RGBA")
    base_seed = int(p.get("seed", 1234))
    candidates = max(1, min(8, int(p.get("candidates") or 1)))
    seeds = [base_seed if i == 0 else ((base_seed + i * 7919) & 0x7FFFFFFF) for i in range(candidates)]

    cands = []
    t_infer = time.perf_counter()
    for ci, seed in enumerate(seeds):
        ctx.check_cancel()
        label = "Difusão (forma)" if candidates == 1 else f"Difusão (forma {ci + 1}/{candidates})"

        def on_step(i, _t, _out, _ci=ci, _label=label):
            ctx.check_cancel()
            frac = (_ci + (i + 1) / steps) / candidates
            ctx.progress(30 + 48 * frac, label=_label, step=2, total=4, msg=f"passo {i + 1}/{steps}")

        ctx.progress(30 + 48 * ci / candidates, label=label, step=2, total=4)
        t_one = time.perf_counter()
        m = pipe(
            image=image,
            num_inference_steps=steps,
            guidance_scale=float(p.get("guidance", 5.0)),
            octree_resolution=int(p.get("octree_resolution", 256)),
            num_chunks=int(p.get("num_chunks", 20000)),
            generator=torch.Generator("cuda").manual_seed(seed),
            output_type="trimesh",
            enable_pbar=False,
            callback=on_step,
            callback_steps=1,
        )[0]
        torch.cuda.synchronize()
        cands.append((seed, m, time.perf_counter() - t_one))
    infer_s = time.perf_counter() - t_infer

    selection = None
    if candidates == 1:
        mesh = cands[0][1]
        selected_seed = seeds[0]
    else:
        from candidates import score_candidates

        ctx.progress(80, label=f"Avaliando {candidates} candidatas", step=3, total=4)
        selection = score_candidates(cands, image)
        mesh = cands[selection["best_index"]][1]
        selected_seed = selection["best_seed"]

    ctx.progress(90, label="Exportando .glb", step=4, total=4)
    out = ctx.out("mesh.glb")
    mesh.export(out)
    ctx.artifact(out, "mesh/glb", tris=int(len(mesh.faces)), verts=int(len(mesh.vertices)))
    res = {
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "tris": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "candidates": candidates,
        "selected_seed": selected_seed,
        "vram_weights_mb": vram_after_load,
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / MB),
    }
    if selection is not None:
        best_row = selection["scores"][selection["best_index"]]
        res["score_s"] = selection["timing_s"]["total_s"]
        res["shape_selection"] = {
            "candidates": candidates,
            "selected_seed": selected_seed,
            "best_score": best_row["score"],
            "silhouette_iou": best_row["silhouette_iou"],
            "consensus_chamfer": best_row["consensus_chamfer"],
            "debris_share": best_row["debris_share"],
            "thin_share": best_row["thin_share"],
            "watertight": best_row["watertight"],
            "score_s": selection["timing_s"]["total_s"],
            "scores": selection["scores"],
        }
    return res


run_stage(main)
