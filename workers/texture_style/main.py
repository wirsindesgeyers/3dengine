"""Retro texture style (PSX, pixel art, low-res) on a finished model.

params:
  input    model .glb (textured; may have a skeleton and animations, they are kept as they are)
  preset   "psx" | "pixel" | "lowres" | "none" ("none" = copy the input unchanged)
  pixels   size of the pixel grid on the longest side of the atlas      [preset]
  colors   palette size, 0 = keep all colours                           [preset]
  dither   PS1 4x4 ordered dither                                        [preset]
  bits     bits per channel before the palette (5 = PS1 15-bit colour)   [preset]
  matte    drop normal/roughness maps, fully rough, non-metallic         [preset]
"""

from __future__ import annotations

import io
import os
import shutil
import time

from _sdk.harness import StageContext, configure_env, run_stage

configure_env(threads=4)

NEAREST, NEAREST_MIP = 9728, 9984


def main(ctx: StageContext) -> dict:
    import numpy as np
    from PIL import Image

    from glb import Glb
    from style import resolve, stylize, uv_mask

    p = ctx.params
    t0 = time.perf_counter()
    out = ctx.out("model.glb")
    if (p.get("preset") or "psx") == "none":
        shutil.copyfile(p["input"], out)
        ctx.artifact(out, "mesh/glb", size_bytes=os.path.getsize(out))
        return {"texture_style": None, "size_bytes": os.path.getsize(out)}

    cfg = resolve(p)
    ctx.progress(5, label="Lendo o modelo", step=1, total=3)
    g = Glb.load(p["input"])
    gl = g.gltf
    mats = gl.get("materials") or []
    textures = gl.get("textures") or []

    # base-colour images and the UV triangles that sample each of them
    uses: dict[int, list] = {}
    for mesh in gl.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mi = prim.get("material")
            if mi is None or prim.get("mode", 4) != 4:
                continue
            info = (mats[mi].get("pbrMetallicRoughness") or {}).get("baseColorTexture")
            if not info:
                continue
            src = textures[info["index"]].get("source")
            uv_acc = prim["attributes"].get(f"TEXCOORD_{info.get('texCoord', 0)}")
            if src is None or uv_acc is None:
                continue
            uv = g.accessor(uv_acc)[:, :2]
            idx = g.accessor(prim["indices"])[:, 0].astype(np.int64) if "indices" in prim else np.arange(len(uv))
            uses.setdefault(src, []).append(uv[idx[: len(idx) // 3 * 3].reshape(-1, 3)])
    if not uses:
        raise RuntimeError("este modelo não tem textura de cor para estilizar")

    ctx.progress(25, label="Pixelando a textura", step=2, total=3,
                 msg=f"{cfg['pixels']} px · {cfg['colors'] or 'todas as'} cores")
    albedo_png = None
    for n, (src, tris) in enumerate(uses.items()):
        ctx.check_cancel()
        img = Image.open(io.BytesIO(g.image_bytes(src)))
        img.load()
        mask = uv_mask(img.size, tris)
        styled = stylize(img, mask, cfg)
        buf = io.BytesIO()
        styled.save(buf, "PNG", optimize=True)
        g.set_image(src, buf.getvalue(), "image/png")
        if n == 0:
            albedo_png = ctx.out("albedo.png")
            styled.save(albedo_png)
        ctx.progress(25 + 60 * (n + 1) / len(uses), label="Pixelando a textura", step=2, total=3)

    # hard pixels in viewers that honour the sampler; matte, map-free surfaces for the PS1 look
    gl.setdefault("samplers", []).append({"magFilter": NEAREST, "minFilter": NEAREST_MIP, "wrapS": 10497, "wrapT": 10497})
    sampler = len(gl["samplers"]) - 1
    base_tex = {(m.get("pbrMetallicRoughness") or {}).get("baseColorTexture", {}).get("index") for m in mats} - {None}
    for ti in base_tex:
        textures[ti]["sampler"] = sampler
    dropped: list[str] = []
    if cfg["matte"]:
        for m in mats:
            pbr = m.setdefault("pbrMetallicRoughness", {})
            for key, owner, name in (("normalTexture", m, "normal"), ("occlusionTexture", m, "occlusion"),
                                     ("metallicRoughnessTexture", pbr, "roughness")):
                if owner.pop(key, None) is not None and name not in dropped:
                    dropped.append(name)
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 1.0
        # the unused images stay in the file but shrink to 1x1 so the model gets lighter
        used = {textures[ti].get("source") for ti in base_tex}
        tiny = io.BytesIO()
        Image.new("RGB", (1, 1), (128, 128, 255)).save(tiny, "PNG")
        for i, im in enumerate(gl.get("images", [])):
            if i not in used and "bufferView" in im:
                g.set_image(i, tiny.getvalue(), "image/png")

    ctx.progress(90, label="Salvando", step=3, total=3)
    g.save(out)
    label = {"psx": "PSX", "pixel": "pixel art", "lowres": "baixa resolução"}.get(cfg["preset"], cfg["preset"])
    data = {
        "texture_style": f"{label} · {cfg['pixels']} px" + (f" · {cfg['colors']} cores" if cfg["colors"] else ""),
        "texture_pixels": cfg["pixels"],
        "dropped_maps": dropped,
        "size_bytes": os.path.getsize(out),
        "style_s": round(time.perf_counter() - t0, 2),
    }
    ctx.artifact(out, "mesh/glb", **data)
    if albedo_png:
        ctx.artifact(albedo_png, "image/png", map="baseColor")
    return data


run_stage(main)
