"""Pixal3D, first half: a cut-out picture -> the decoded mesh and its colour volume.

Runs the fork's staged engine (one network at a time on the card), which is what fits an 8 GB card
with 16 GB of RAM. The mesh is saved for pixal3d_export, which runs in a fresh process.

params:
  input       RGBA picture with the background already removed (bg_remove)
  seed        [1234]
  resolution  1024 | 1536; the engine lowers it when a shape does not fit    [1536]
"""

from __future__ import annotations

import contextlib
import math
import shutil
import time
from pathlib import Path

from _sdk.harness import Cancelled, StageContext, configure_env, run_stage

configure_env()

SAMPLERS = {
    "ss": {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
    "shape": {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
    "tex": {"steps": 12, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0},
}
# engine part -> (label, share of the stage's time, measured on an RTX 4060)
PARTS = {
    "cutout": ("Enquadrando a imagem", 1), "camera": ("Estimando a câmera", 2), "features": ("Lendo a imagem", 3),
    "ss": ("Volume geral", 7), "cond_lr": ("Condicionando", 2), "lr": ("Forma em baixa resolução", 6),
    "upsample": ("Refinando a grade", 2), "cond_hr": ("Condicionando em alta", 3),
    "hr": ("Forma em alta resolução", 37), "tex": ("Cores", 25), "finish": ("Fechando a malha", 12),
}


def relax_ram_reserve(ctx: StageContext) -> None:
    """The engine reserves RAM for a heavy export hook; ours only writes the mesh to disk, so with the
    stock reserve a 16 GB machine is silently held at 1024. The floor stays above the harness's own."""
    from pixal3d.staged import parts

    parts.HOOK_RAM_BASE_MIB, parts.RAM_FLOOR_MIB, parts.HOOK_RAM_MIB_PER_MVOXEL = 600, 1400, 120
    original = parts.resolution_fits

    def logged(pctx, occupied, tokens, resolution, voxels=None, req=None):
        reason = original(pctx, occupied, tokens, resolution, voxels, req)
        if reason:
            ctx.log(f"resolution {resolution} does not fit ({reason}): {tokens} tokens, "
                    f"{parts.ram_available_mib()} MiB of RAM free")
        return reason

    parts.resolution_fits = logged


def main(ctx: StageContext) -> dict:
    from PIL import Image

    p = ctx.params
    t0 = time.perf_counter()
    source = Path(p["input"]).resolve()
    with Image.open(source) as im:
        alpha = im.convert("RGBA").getchannel("A")
        if alpha.getextrema()[0] == 255:
            raise RuntimeError("o Pixal3D precisa de uma imagem sem fundo")
    work = ctx.stage_dir.resolve() / "work"
    mesh_path = ctx.stage_dir.resolve() / "mesh.pt"

    ctx.progress(1, label="Carregando o Pixal3D")
    from _sdk.p3d_env import enter
    from _sdk.p3d_front import square_crop

    app = enter()
    import numpy as np
    import torch

    import inference  # the fork's own camera maths
    from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline
    from pixal3d.staged import EngineOptions, Prepared, PropRequest, StagedEngine
    from pixal3d.staged.builders import default_builders, default_paths

    class Hooks:
        front: dict = {}  # the picture and camera, for pixal3d_export to paint the front with

        def prepare(self, req, matte):
            def no_matte(_picture):  # its own background remover has a non-commercial licence: ours already ran
                raise RuntimeError("a imagem chegou sem recorte")

            stub = type("Stub", (), {})()
            stub.low_vram, stub.rembg_model = False, no_matte
            with Image.open(req.payload) as picture:
                image = Pixal3DImageTo3DPipeline.preprocess_image(stub, picture.convert("RGBA"))
                self.front["photo"] = torch.from_numpy(np.array(square_crop(picture)))
            return Prepared(images=[image], meta={})

        def camera(self, req, image, moge):
            rgb = image.convert("RGB")
            width = rgb.size[0]
            tensor = torch.from_numpy(np.array(rgb).astype(np.float32) / 255.0).permute(2, 0, 1).to("cuda")
            with torch.no_grad():
                output = moge.infer(tensor)
            fx = float(output["intrinsics"].squeeze().cpu().numpy()[0, 0]) * width
            angle = 2 * math.atan(width / (2 * fx))
            distance = inference.distance_from_fov(angle, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]),
                                                   1.0, 512)["distance_from_x"]
            ctx.log(f"camera: fov {math.degrees(angle):.1f} deg, distance {float(distance):.3f}")
            self.front.update(fov=float(angle), distance=float(distance))
            return {"camera_angle_x": float(angle), "distance": float(distance), "mesh_scale": 1.0}

        def bundle(self, req, images, meta):
            raise RuntimeError("multivista não é usado aqui")

        @contextlib.contextmanager
        def prop_scope(self, req, part):
            yield {}

        def finish(self, req, mesh, notes):
            torch.save({
                "vertices": mesh.vertices, "faces": mesh.faces, "coords": mesh.coords, "attrs": mesh.attrs,
                "resolution": mesh.resolution,
                "attr_layout": {k: (v.start, v.stop) for k, v in mesh.attr_layout.items()},
                "front": dict(self.front),
            }, mesh_path)
            return {"faces": int(mesh.faces.shape[0]), "resolution": int(mesh.resolution)}

    relax_ram_reserve(ctx)
    snaps = app / "models" / "hub" / "models--TencentARC--Pixal3D" / "snapshots"
    snapshot = next(s for s in sorted(snaps.glob("*")) if (s / "pipeline.json").is_file())
    engine = StagedEngine(EngineOptions(pipeline_dir=snapshot, builders=default_builders(default_paths(app / "models")),
                                        spill=True), Hooks())
    resolution = int(p.get("resolution") or 1536)
    request = PropRequest(id="model", seed=int(p.get("seed", 1234)), resolution=resolution, multi=False,
                          sampler_params=SAMPLERS, payload=str(source))

    names = list(PARTS)
    total = sum(w for _, w in PARTS.values())

    def on_event(event) -> None:
        if event.part not in PARTS or event.kind not in ("part_start", "step"):
            return
        label, weight = PARTS[event.part]
        before = sum(PARTS[n][1] for n in names[: names.index(event.part)])
        inside = event.step / event.total if event.kind == "step" and event.total else 0.0
        ctx.progress(2 + 96 * (before + weight * min(inside, 1.0)) / total, label=label)

    try:
        results = engine.run([request], work, on_event=on_event, cancelled=ctx._cancel_flag.exists)
    finally:
        with contextlib.suppress(Exception):
            engine.close()
        shutil.rmtree(work, ignore_errors=True)  # spilled tensors of this run only

    outcome = results.get("model") or {}
    if outcome.get("state") == "cancelled":
        raise Cancelled()
    if outcome.get("state") != "done":
        error = outcome.get("error") or {}
        if error.get("kind") == "oom":
            raise RuntimeError(f"CUDA out of memory: {error.get('detail')}")
        raise RuntimeError(f"o Pixal3D falhou: {error.get('detail') or outcome}")

    done = outcome["result"]
    data = {"resolution": done["resolution"], "raw_faces": done["faces"], "infer_s": round(time.perf_counter() - t0, 2)}
    if done["resolution"] < resolution:
        data["notes"] = [f"o Pixal3D baixou a resolução para {done['resolution']} (faltou memória para {resolution})"]
    ctx.artifact(mesh_path, "data/voxels")
    return data


run_stage(main)
