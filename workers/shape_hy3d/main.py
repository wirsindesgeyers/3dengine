"""Image -> mesh with Hunyuan3D-2 shape models (2mini turbo + optional 2mv for 4 clean views).

params:
  input              RGBA image
  views              optional dict of classified RGBA paths {front, right, back, left, top, threequarter}
  use_mv             also test hy3d2mv_turbo when 4 cardinal views are on disk [true]
  model              folder under storage/models                         [hy3d2mini_turbo]
  dit_subfolder      DiT subfolder                                        [hunyuan3d-dit-v2-mini-turbo]
  vae_subfolder      turbo VAE for FlashVDM ("" = use the VAE in the DiT ckpt)  [hunyuan3d-vae-v2-mini-turbo]
  steps              diffusion steps (turbo: 5)                           [5]
  guidance           guidance scale                                       [5.0]
  octree_resolution  volume decoding resolution                           [256]
  num_chunks         query points per decoding chunk (lower = less VRAM)  [20000]
  seed               base random seed                                     [1234]
  candidates         number of seeds to generate and rank best-of-N (1..8) [1]
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

MB = 1024 * 1024
SLAB_RATIO = 0.08  # thinnest extent / longest extent (principal axes)


def _load_pipeline(root: Path, dit_sub: str, vae_sub: str, ctx: StageContext, step_total: int):
    import torch
    import yaml

    from _sdk.gpu_load import build_on_gpu, stream_weights
    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

    dtype = torch.float16
    dit_dir = root / dit_sub
    cfg = yaml.safe_load((dit_dir / "config.yaml").read_text(encoding="utf-8"))
    modules = {}
    for name in ("conditioner", "model") + (() if vae_sub else ("vae",)):
        modules[name] = build_on_gpu(lambda n=name: instantiate_from_config(cfg[n]), dtype)
        ctx.progress(2 + 6 * len(modules), label=f"Instanciado: {name}", step=1, total=step_total)
    stream_weights(dit_dir / "model.fp16.safetensors", modules, strict_groups=("conditioner", "model"))

    if vae_sub:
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
    return pipe, modules


def is_slab(mesh) -> bool:
    """A cardboard cut-out instead of a volume: flat cartoon art or a tiny picture can come out like this.
    On the hard set every generated mesh below this thickness was wrong; the thinnest real asset is at 0.13."""
    import numpy as np

    v = np.asarray(mesh.vertices, np.float64)
    v = v - v.mean(axis=0)
    extents = np.ptp(v @ np.linalg.eigh(v.T @ v)[1], axis=0)
    return bool(extents.min() < SLAB_RATIO * extents.max())


def surfaces(run, seeds: list[int], spares: list[int], log, slab=lambda mesh: False):
    """`(seed, mesh, seconds)` for every seed whose `run(seed, index)` yields a usable surface, then the seeds
    that found none and the seeds that came out as a flat slab. Flat cartoon art can make the decoder find no
    surface at all; that must cost one candidate, not the job. `spares` are only tried while no seed has given
    a volume. Slabs are returned as candidates only when there is nothing else (the object may really be thin)."""
    got: list[tuple[int, object, float]] = []
    flat: list[tuple[int, object, float]] = []
    failed: list[int] = []
    for index, seed in enumerate([*seeds, *spares]):
        if index >= len(seeds) and got:
            break
        started = time.perf_counter()
        try:
            mesh = run(seed, min(index, len(seeds) - 1))
        except (IndexError, ValueError) as e:  # empty volume inside the decoder (OOM and cancel go through)
            log(f"seed {seed}: sem superfície ({type(e).__name__}: {e})")
            mesh = None
        if mesh is None or not len(mesh.faces):
            failed.append(seed)
            continue
        entry = (seed, mesh, time.perf_counter() - started)
        if slab(mesh):
            log(f"seed {seed}: saiu como uma placa chapada")
            flat.append(entry)
        else:
            got.append(entry)
    if not got and not flat:
        raise RuntimeError(
            "o modelo de forma não encontrou nenhuma superfície nesta imagem (arte chapada com contornos "
            "costuma causar isso). Use uma imagem com volume e sombra, ou gere a referência em 3D."
        )
    return got or flat, failed, [seed for seed, _, _ in flat]


def main(ctx: StageContext) -> dict:
    p = ctx.params
    storage_models = Path(os.environ["HARNESS_STORAGE"]) / "models"
    root = storage_models / p.get("model", "hy3d2mini_turbo")
    dit_sub = p.get("dit_subfolder", "hunyuan3d-dit-v2-mini-turbo")
    vae_sub = p.get("vae_subfolder", "hunyuan3d-vae-v2-mini-turbo")
    steps = int(p.get("steps", 5))

    views_raw = {k: str(v) for k, v in (p.get("views") or {}).items() if v and os.path.exists(str(v))}
    has_4_cardinal = all(k in views_raw for k in ("front", "right", "back", "left"))
    mv_root = storage_models / "hy3d2mv_turbo"
    mv_dit = "hunyuan3d-dit-v2-mv-turbo"
    run_mv = bool(p.get("use_mv", True)) and has_4_cardinal and (mv_root / mv_dit / "model.fp16.safetensors").is_file()

    ctx.progress(2, label="Carregando Hunyuan3D (low-RAM)", step=1, total=4)
    t = time.perf_counter()
    import torch
    from PIL import Image

    pipe, modules = _load_pipeline(root, dit_sub, vae_sub, ctx, 4)
    load_s = time.perf_counter() - t
    vram_after_load = round(torch.cuda.memory_allocated() / MB)

    ctx.check_cancel()
    single_path = views_raw.get("threequarter") or views_raw.get("front") or p["input"]
    image = Image.open(single_path).convert("RGBA")
    view_imgs = {k: Image.open(v).convert("RGBA") for k, v in views_raw.items()}

    base_seed = int(p.get("seed", 1234))
    candidates = max(1, min(8, int(p.get("candidates") or 1)))
    seeds = [base_seed if i == 0 else ((base_seed + i * 7919) & 0x7FFFFFFF) for i in range(candidates)]

    t_infer = time.perf_counter()
    model_label = p.get("model", "hy3d2mini_turbo").replace("hy3d", "")

    def generate(seed: int, ci: int):
        ctx.check_cancel()
        label = "Difusão (forma)" if (candidates == 1 and not run_mv) else f"Difusão (forma {ci + 1}/{candidates})"

        def on_step(i, _t, _out):
            ctx.check_cancel()
            frac = (ci + (i + 1) / steps) / (candidates + (1 if run_mv else 0))
            ctx.progress(30 + 48 * frac, label=label, step=2, total=4, msg=f"passo {i + 1}/{steps}")

        ctx.progress(30 + 48 * ci / (candidates + (1 if run_mv else 0)), label=label, step=2, total=4)
        mesh = pipe(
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
        return mesh

    spares = [(base_seed + (candidates + k) * 7919) & 0x7FFFFFFF for k in range(2)]
    got, failed_seeds, slab_seeds = surfaces(generate, seeds, spares, ctx.log, is_slab)
    cands = [(seed, mesh, seconds, model_label) for seed, mesh, seconds in got]

    models_tested = [model_label]
    if run_mv:
        # Release single-view weights cleanly before loading 2mv on 8 GB GPUs
        del pipe, modules
        gc.collect()
        torch.cuda.empty_cache()

        ctx.progress(56, label="Testando Hunyuan3D-2mv (4 vistas)", step=2, total=4)
        t_mv_load = time.perf_counter()
        mv_pipe, mv_modules = _load_pipeline(mv_root, mv_dit, "", ctx, 4)
        load_s += time.perf_counter() - t_mv_load

        # MVImageProcessorV2 expects object's own left/right (viewer right -> left, viewer left -> right)
        mv_input = {
            "front": view_imgs["front"],
            "left": view_imgs["right"],
            "back": view_imgs["back"],
            "right": view_imgs["left"],
        }

        def on_mv_step(i, _t, _out):
            ctx.check_cancel()
            frac = (candidates + (i + 1) / steps) / (candidates + 1)
            ctx.progress(30 + 48 * frac, label="Difusão 2mv", step=2, total=4, msg=f"passo {i + 1}/{steps}")

        t_mv = time.perf_counter()
        mv_mesh = mv_pipe(
            image=mv_input,
            num_inference_steps=steps,
            guidance_scale=float(p.get("guidance", 5.0)),
            octree_resolution=int(p.get("octree_resolution", 256)),
            num_chunks=int(p.get("num_chunks", 20000)),
            generator=torch.Generator("cuda").manual_seed(base_seed),
            output_type="trimesh",
            enable_pbar=False,
            callback=on_mv_step,
            callback_steps=1,
        )[0]
        torch.cuda.synchronize()
        cands.append((base_seed, mv_mesh, time.perf_counter() - t_mv, "2mv_turbo"))
        models_tested.append("2mv_turbo")
        del mv_pipe, mv_modules

    infer_s = time.perf_counter() - t_infer

    selection = None
    if len(cands) == 1:
        mesh = cands[0][1]
        selected_seed = cands[0][0]
        selected_model = model_label
    else:
        from candidates import score_candidates

        ctx.progress(80, label=f"Avaliando {len(cands)} candidatas", step=3, total=4)
        selection = score_candidates(cands, image, target_views=view_imgs or None)
        mesh = cands[selection["best_index"]][1]
        selected_seed = selection["best_seed"]
        selected_model = selection.get("selected_model") or model_label

    ctx.progress(90, label="Exportando .glb", step=4, total=4)
    out = ctx.out("mesh.glb")
    mesh.export(out)
    ctx.artifact(out, "mesh/glb", tris=int(len(mesh.faces)), verts=int(len(mesh.vertices)))
    res = {
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "tris": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "candidates": len(cands),
        "selected_seed": selected_seed,
        "selected_model": selected_model,
        "models_tested": models_tested,
        "seeds_without_surface": failed_seeds,
        "seeds_flat": slab_seeds,
        "vram_weights_mb": vram_after_load,
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / MB),
    }
    if selected_seed in slab_seeds:
        res["notes"] = [
            "a forma saiu chapada, como uma placa: se o objeto não é fino, use uma imagem com volume e sombra"
        ]
    if selection is not None:
        best_row = selection["scores"][selection["best_index"]]
        res["score_s"] = selection["timing_s"]["total_s"]
        res["shape_selection"] = {
            "candidates": len(cands),
            "selected_seed": selected_seed,
            "selected_model": selected_model,
            "models_tested": models_tested,
            "multiview": bool(view_imgs),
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


if __name__ == "__main__":
    run_stage(main)
