"""Pipelines = ordered worker stages. Each stage turns (job params, previous artifact, history)
into worker params, so a job can enter at any point (image, RGBA image, or an existing mesh).

`hist` maps "input" and every finished stage's worker name to {"path": main artifact,
"data": the worker's result dict}; stages that need more than the previous artifact
(texturing needs the image, the dense mesh and the post-process transform) read it there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import IMAGE_EXTS, MESH_EXTS
from . import pixal3d

BuildParams = Callable[[dict, Path, dict], dict]


@dataclass(frozen=True)
class Stage:
    worker: str
    label: str
    build: BuildParams


@dataclass(frozen=True)
class Pipeline:
    id: str
    label: str
    stages: tuple[Stage, ...]


def _ai_image(p: dict, prev: Path, hist: dict) -> dict:
    return {
        "prompt": p.get("prompt") or "",
        "style": p.get("style") or "",
        "preset": p.get("preset") or "",
        "rig_type": p.get("rig_type") or "",
        "edit_from": p.get("edit_from"),
        "refs": p.get("refs") or [],
        "geometric": p.get("paint") == "faces",
    }


def _bg(p: dict, prev: Path, hist: dict) -> dict:
    # textured jobs project this image onto the model: keep more pixels for the face
    size = 2048 if p.get("texture") else 1024
    out: dict = {"input": str(prev), "model": p.get("bg_model", "birefnet"), "size": size}
    if p.get("views"):
        out["views"] = p["views"]
        out["remove_bg"] = p.get("remove_bg", "auto")
    return out


def _shape(p: dict, prev: Path, hist: dict) -> dict:
    out: dict = {
        "input": str(prev),
        "steps": 5,
        "octree_resolution": int(p.get("octree_resolution", 256)),
        "num_chunks": 20000,
        "seed": int(p.get("seed", 1234)),
        "candidates": max(1, min(8, int(p.get("candidates") or 1))),
    }
    bg_views = ((hist.get("bg_remove") or {}).get("data") or {}).get("views")
    if bg_views:
        out["views"] = bg_views
        out["use_mv"] = True
    return out


def _post(p: dict, prev: Path, hist: dict, *, defer_flat: bool = False) -> dict:
    out = {
        "input": str(prev),
        "target_tris": int(p.get("target_tris", 20000)),
        "height_m": p.get("height_m"),
        # UV unwrapping needs shared vertices: when texturing follows, it applies flat itself
        "flat": False if defer_flat else bool(p.get("flat", False)),
        # the low-poly look is geometric: flat faces, straight edges, small relief left to the texture
        "planar": bool(p.get("planar", p.get("flat", False))),
        # the geometric look paints each side flat but keeps round things round (a clock rim)
        "keep_curves": p.get("paint") == "faces",
        "preset": p.get("preset") or "",
        "silhouette_refine": bool(p.get("silhouette_refine", True)),
    }
    shape = hist.get("shape_hy3d")
    if shape and Path(shape["path"]) == Path(prev):
        # a generated shape is meant to be closed, so larger holes are capped than on an imported mesh
        out["max_hole_share"] = 0.5
    img = hist.get("bg_remove") or hist.get("input")
    if img and Path(img["path"]).suffix.lower() in IMAGE_EXTS:
        out["image"] = str(img["path"])
    return out


def map_box_through_frame(box: list[float] | None, bg_data: dict | None) -> list[float] | None:
    """A box drawn on the uploaded image (0..1) -> the same region in bg_remove's framed square."""
    if not box or not bg_data or not bg_data.get("source_size") or not bg_data.get("bbox"):
        return box
    W, H = bg_data["source_size"]
    bx0, by0, bx1, by1 = bg_data["bbox"]
    size, ratio = float(bg_data.get("size", 1024)), float(bg_data.get("fg_ratio", 0.85))
    scale = ratio * size / max(bx1 - bx0, by1 - by0)
    ox, oy = (size - (bx1 - bx0) * scale) / 2, (size - (by1 - by0) * scale) / 2

    def m(u: float, v: float) -> tuple[float, float]:
        return (min(1.0, max(0.0, ((u * W - bx0) * scale + ox) / size)), min(1.0, max(0.0, ((v * H - by0) * scale + oy) / size)))

    (x0, y0), (x1, y1) = m(box[0], box[1]), m(box[2], box[3])
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _tex(p: dict, prev: Path, hist: dict) -> dict:
    bg = hist.get("bg_remove")
    image = bg or hist["input"]
    shape = hist.get("shape_hy3d")
    post = hist.get("postprocess") or {}
    out = {
        "mesh": str(prev),
        "image": str(image["path"]),
        # a normal map is baked against smooth normals: on a faceted (low-poly) export it shades wrong
        "highpoly": str(shape["path"]) if shape and not p.get("flat") else None,
        "transform": (post.get("data") or {}).get("transform"),
        "texture_size": int(p.get("texture_size", 2048)),
        "flat": bool(p.get("flat", False)),
        "seed": int(p.get("seed", 1234)),
        "description": p.get("description") or "",
        "preset": p.get("preset") or "",
        "delight": bool(p.get("delight", True)),
    }
    if p.get("focus_box"):
        out["focus_box"] = map_box_through_frame(p["focus_box"], bg["data"] if bg else None)
    for k in ("reference_strength", "reference_colors"):
        if p.get(k) is not None:
            out[k] = p[k]
    if p.get("ai_back"):
        out["ai_back"] = True  # image AI draws the back (workers/texture_hy3d/backview.py)
    return out


def _tex_pbr(p: dict, prev: Path, hist: dict) -> dict:
    bg = hist.get("bg_remove")
    image = bg or hist["input"]
    shape = hist.get("shape_hy3d")
    post = hist.get("postprocess") or {}
    out = {
        "mesh": str(prev),
        "image": str(image["path"]),
        "highpoly": str(shape["path"]) if shape and not p.get("flat") else None,
        "transform": (post.get("data") or {}).get("transform"),
        "texture_size": int(p.get("texture_size", 2048)),
        "resolution": int(p.get("pbr_resolution", 1024)),
        "seed": int(p.get("seed", 1234)),
        "flat": bool(p.get("flat", False)),
        "finish_inline": True,
        "reference_projection": bool(p.get("reference_projection", True)),
        "color_match": str(p.get("color_match") or "oklab"),
        "feather": bool(p.get("feather", True)),
        "moge_normal_detail": bool(p.get("moge_normal_detail", True)),
    }
    if p.get("reference_strength") is not None:
        out["reference_strength"] = p["reference_strength"]
    if p.get("pbr_backend"):
        out["backend"] = str(p["pbr_backend"])
    if p.get("save_moge_normal") is not None:
        out["save_moge_normal"] = bool(p["save_moge_normal"])
    if p.get("turnaround_path"):
        out["turnaround_path"] = str(p["turnaround_path"])
    if p.get("extra_views"):
        out["extra_views"] = p["extra_views"]
    if p.get("metallic_max") is not None:
        out["metallic_max"] = float(p["metallic_max"])
    if p.get("face_closeup") is not None:
        out["face_closeup"] = bool(p["face_closeup"])
    if p.get("symmetry_x") is not None:
        out["symmetry_x"] = bool(p["symmetry_x"])
    if p.get("patch_box") is not None:
        out["patch_box"] = p["patch_box"]
    if p.get("style_ref_albedo"):
        out["style_ref_albedo"] = str(p["style_ref_albedo"])
    if p.get("style_ref_mr"):
        out["style_ref_mr"] = str(p["style_ref_mr"])
    if p.get("style_strength") is not None:
        out["style_strength"] = float(p["style_strength"])
    return out


def _tex_pbr_finish(p: dict, prev: Path, hist: dict) -> dict:
    bg = hist.get("bg_remove")
    image = bg or hist["input"]
    shape = hist.get("shape_hy3d")
    post = hist.get("postprocess") or {}
    out = {
        "mesh": str(prev),
        "pbr_dir": str(Path(prev).parent),
        "image": str(image["path"]),
        "highpoly": str(shape["path"]) if shape and not p.get("flat") else None,
        "transform": (post.get("data") or {}).get("transform"),
        "texture_size": int(p.get("texture_size", 2048)),
        "flat": bool(p.get("flat", False)),
        "reference_projection": bool(p.get("reference_projection", True)),
        "color_match": str(p.get("color_match") or "oklab"),
        "feather": bool(p.get("feather", True)),
        "moge_normal_detail": bool(p.get("moge_normal_detail", True)),
    }
    if p.get("reference_strength") is not None:
        out["reference_strength"] = p["reference_strength"]
    if p.get("turnaround_path"):
        out["turnaround_path"] = str(p["turnaround_path"])
    if p.get("extra_views"):
        out["extra_views"] = p["extra_views"]
    if p.get("metallic_max") is not None:
        out["metallic_max"] = float(p["metallic_max"])
    if p.get("face_closeup") is not None:
        out["face_closeup"] = bool(p["face_closeup"])
    if p.get("symmetry_x") is not None:
        out["symmetry_x"] = bool(p["symmetry_x"])
    if p.get("patch_box") is not None:
        out["patch_box"] = p["patch_box"]
    if p.get("style_ref_albedo"):
        out["style_ref_albedo"] = str(p["style_ref_albedo"])
    if p.get("style_ref_mr"):
        out["style_ref_mr"] = str(p["style_ref_mr"])
    if p.get("style_strength") is not None:
        out["style_strength"] = float(p["style_strength"])
    return out


def _retopo(p: dict, prev: Path, hist: dict) -> dict:
    return {
        "input": str(prev),
        "target_faces": int(p.get("target_faces") or 4000),
        "engine": str(p.get("retopo_engine") or "auto"),
        "texture_size": int(p.get("texture_size") or 2048),
        "symmetry": bool(p.get("symmetry", False)),
        "preserve_sharp": bool(p.get("preserve_sharp", True)),
    }


def _faces(p: dict, prev: Path, hist: dict) -> dict:
    """Geometric look or user multi-view: paint/project each side straight-on (workers/texture_faces)."""
    bg = hist.get("bg_remove") or {}
    image = bg or hist["input"]
    turnaround = bool(p.get("ai_back") or p.get("sheet_paint") is True)
    out: dict = {
        "mesh": str(prev),
        "image": str(image["path"]),
        "refs": [r for r in (p.get("refs") or []) if r][:2],  # the user's own pictures, when there are any
        "description": p.get("description") or p.get("prompt") or "",
        "texture_size": int(p.get("texture_size", 1024)),
        "flat": bool(p.get("flat", True)),
        # turnaround sheet paints straight sides directly when IoU >= threshold (falling back per-side)
        "turnaround": turnaround,
        "sheet_paint": p.get("sheet_paint") is not False,
    }
    bg_views = (bg.get("data") or {}).get("views")
    if bg_views:
        out["view_images"] = bg_views
        out["turnaround"] = False
    return out


def _rig(p: dict, prev: Path, hist: dict) -> dict:
    ref_images: list[str] = []
    bg_views = ((hist.get("bg_remove") or {}).get("data") or {}).get("views") or {}
    for vk in ("front", "right", "threequarter"):
        vp = bg_views.get(vk)
        if vp and str(vp) not in ref_images:
            ref_images.append(str(vp))
    if not ref_images:
        for k in ("ai_image", "bg_remove", "input"):
            item = hist.get(k)
            if item and item["path"].suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                ref_images.append(str(item["path"]))
                break
    for r in p.get("refs") or []:
        if r and str(r) not in ref_images:
            ref_images.append(str(r))
    return {"input": str(prev), "animations": bool(p.get("animations", True)),
            "regions": p.get("regions") or [], "rigid_islands": p.get("rigid_islands", True),
            "arm_lift": p.get("arm_lift") or "normal",
            "anim_intensity": float(p.get("anim_intensity", 1.0)),
            "rig_type": p.get("rig_type") or "auto",
            "ai_rig": bool(p.get("ai_rig", True)),
            "ref_images": ref_images[:2],
            "preset": p.get("preset") or ""}


def _p3d_gen(p: dict, prev: Path, hist: dict) -> dict:
    return {"input": str(prev), "seed": int(p.get("seed", 1234)), "resolution": pixal3d.RESOLUTION}


def _p3d_export(p: dict, prev: Path, hist: dict) -> dict:
    return {
        "input": str(prev),
        "target_tris": int(p.get("target_tris", 20000)),
        "texture_size": int(p.get("texture_size", 2048)),
        "height_m": p.get("height_m"),
        "flat": bool(p.get("flat", False)),
    }


def _style(p: dict, prev: Path, hist: dict) -> dict:
    spec = p.get("texture_style") or {"preset": p.get("style_preset") or "none"}
    if "pixal3d_export" in hist and spec.get("preset") in pixal3d.STYLE_PIXELS and not spec.get("pixels"):
        spec = {**spec, "pixels": pixal3d.STYLE_PIXELS[spec["preset"]]}
    return {"input": str(prev), **spec}


def _clean(p: dict, prev: Path, hist: dict) -> dict:
    """Loose bits off the final model; the older meshes of the same model (dense shape, before the
    skeleton, before the texture style) are cleaned too, so later edits do not bring the bits back."""
    also = {k: str(hist[k]["path"]) for k in ("shape_hy3d", "postprocess", "texture_hy3d", "pixal3d_export", "rig_blender", "prestyle", "_last")
            if k in hist and hist[k]["path"].suffix.lower() == ".glb"}
    out = {"input": str(prev), "also": also}
    for k in ("box", "max_share", "min_gap"):
        if p.get(f"clean_{k}") is not None:
            out[k] = p[f"clean_{k}"]
    return out


AI_IMAGE = Stage("ai_image", "Imagem por IA", _ai_image)
BG = Stage("bg_remove", "Remoção de fundo", _bg)
SHAPE = Stage("shape_hy3d", "Forma 3D", _shape)
POST = Stage("postprocess", "Pós-processamento", _post)
POST_FOR_TEX = Stage("postprocess", "Pós-processamento", lambda p, prev, hist: _post(p, prev, hist, defer_flat=True))
TEX = Stage("texture_hy3d", "Textura", _tex)
TEX_PBR = Stage("texture_pbr", "Textura PBR 3D", _tex_pbr)
TEX_PBR_FINISH = Stage("texture_hy3d", "Frente e normal map", _tex_pbr_finish)
RIG = Stage("rig_blender", "Esqueleto e animações", _rig)
RETOPO = Stage("retopo_blender", "Retopologia quad", _retopo)
STYLE = Stage("texture_style", "Estilo da textura", _style)
CLEAN = Stage("mesh_clean", "Pedaços soltos", _clean)
FACES = Stage("texture_faces", "Pintura por face", _faces)
# the optional second engine (core/pixal3d.py): shape and colour come out of one model, then the mesh is baked
P3D_GEN = Stage("pixal3d_gen", "Pixal3D: forma e cor", _p3d_gen)
P3D_EXPORT = Stage("pixal3d_export", "Pixal3D: malha e textura", _p3d_export)

PIPELINES: dict[str, Pipeline] = {
    "image_to_3d": Pipeline("image_to_3d", "Imagem → 3D", (BG, SHAPE, POST)),
    "rgba_to_3d": Pipeline("rgba_to_3d", "Imagem recortada → 3D", (SHAPE, POST)),
    "image_to_3d_tex": Pipeline("image_to_3d_tex", "Imagem → 3D texturizado", (BG, SHAPE, POST_FOR_TEX, TEX)),
    "rgba_to_3d_tex": Pipeline("rgba_to_3d_tex", "Imagem recortada → 3D texturizado", (SHAPE, POST_FOR_TEX, TEX)),
    "mesh_postprocess": Pipeline("mesh_postprocess", "Pós-processar malha", (POST,)),
    # applied to a finished job (params.source_job): reuses its image, dense mesh and decimated mesh
    "text_to_3d": Pipeline("text_to_3d", "Texto → 3D", (AI_IMAGE, BG, SHAPE, POST)),
    "text_to_3d_tex": Pipeline("text_to_3d_tex", "Texto → 3D texturizado", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX)),
    # image + text: the image model draws a clean front view from the user's reference pictures
    # and the description (small local 3D models do much better from a picture than from words)
    "ref_to_3d": Pipeline("ref_to_3d", "Referência + texto → 3D", (AI_IMAGE, BG, SHAPE, POST)),
    "ref_to_3d_tex": Pipeline("ref_to_3d_tex", "Referência + texto → 3D texturizado", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX)),
    # chat edits: the image model changes the reference, then everything is rebuilt from it
    "edit_to_3d_tex": Pipeline("edit_to_3d_tex", "Edição por IA → 3D", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX)),
    # applied to a finished job (params.source_job): reuses its image, dense mesh and decimated mesh
    "texture_existing": Pipeline("texture_existing", "Texturizar modelo pronto", (TEX,)),
    "texture_existing_pbr": Pipeline("texture_existing_pbr", "Texturizar PBR 3D", (TEX_PBR,)),
    "rig_existing": Pipeline("rig_existing", "Criar esqueleto", (RIG,)),
    "retopo_existing": Pipeline("retopo_existing", "Retopologia quad", (RETOPO,)),
    # retro look (PSX, pixel art) on the texture of a finished model (seed_from="unstyled")
    "style_existing": Pipeline("style_existing", "Estilo da textura", (STYLE,)),
    # loose bits off a finished model, keeping texture, skeleton and animations (seed_from="final")
    "clean_existing": Pipeline("clean_existing", "Remover pedaços soltos", (CLEAN,)),
    # new triangle budget / faceted look from the dense mesh (seed_from="shape")
    "reprocess_existing": Pipeline("reprocess_existing", "Refazer malha", (POST,)),
    "reprocess_tex_existing": Pipeline("reprocess_tex_existing", "Refazer malha e textura", (POST_FOR_TEX, TEX)),
    "reprocess_tex_existing_pbr": Pipeline("reprocess_tex_existing_pbr", "Refazer malha e textura PBR 3D",
                                           (POST_FOR_TEX, TEX_PBR)),
    # Hunyuan3D-2 shape + inline TRELLIS.2/Pixal3D 3D PBR texture + front projection/OKLab/normal bake
    "image_to_3d_pbr": Pipeline("image_to_3d_pbr", "Imagem → 3D PBR", (BG, SHAPE, POST_FOR_TEX, TEX_PBR)),
    "rgba_to_3d_pbr": Pipeline("rgba_to_3d_pbr", "Imagem recortada → 3D PBR", (SHAPE, POST_FOR_TEX, TEX_PBR)),
    "text_to_3d_pbr": Pipeline("text_to_3d_pbr", "Texto → 3D PBR", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX_PBR)),
    "ref_to_3d_pbr": Pipeline("ref_to_3d_pbr", "Referência + texto → 3D PBR", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX_PBR)),
    "edit_to_3d_pbr": Pipeline("edit_to_3d_pbr", "Edição por IA → 3D PBR", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, TEX_PBR)),
    # geometric look: a hard-surface picture from the image AI, then every side painted on its own
    "geo_to_3d": Pipeline("geo_to_3d", "Geométrico → 3D", (AI_IMAGE, BG, SHAPE, POST)),
    "geo_to_3d_tex": Pipeline("geo_to_3d_tex", "Geométrico → 3D pintado por face", (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, FACES)),
    "image_to_3d_faces": Pipeline("image_to_3d_faces", "Imagem → 3D pintado por face", (BG, SHAPE, POST_FOR_TEX, FACES)),
    "rgba_to_3d_faces": Pipeline("rgba_to_3d_faces", "Imagem recortada → 3D pintado por face", (SHAPE, POST_FOR_TEX, FACES)),
    "edit_to_3d_faces": Pipeline("edit_to_3d_faces", "Edição por IA → 3D pintado por face",
                                 (AI_IMAGE, BG, SHAPE, POST_FOR_TEX, FACES)),
    "faces_existing": Pipeline("faces_existing", "Pintar por face", (FACES,)),
    "reprocess_faces_existing": Pipeline("reprocess_faces_existing", "Refazer malha e pintura por face", (POST_FOR_TEX, FACES)),
    # user multi-view images: shape (2mini vs 2mv) + direct per-face projection of the user's PNGs
    "mv_to_3d": Pipeline("mv_to_3d", "Vistas → 3D", (BG, SHAPE, POST)),
    "mv_to_3d_faces": Pipeline("mv_to_3d_faces", "Vistas → 3D pintado por face", (BG, SHAPE, POST_FOR_TEX, FACES)),
    # Pixal3D: always textured, from one picture
    "image_to_p3d": Pipeline("image_to_p3d", "Imagem → 3D (Pixal3D)", (BG, P3D_GEN, P3D_EXPORT)),
    "rgba_to_p3d": Pipeline("rgba_to_p3d", "Imagem recortada → 3D (Pixal3D)", (P3D_GEN, P3D_EXPORT)),
    "text_to_p3d": Pipeline("text_to_p3d", "Texto → 3D (Pixal3D)", (AI_IMAGE, BG, P3D_GEN, P3D_EXPORT)),
    "ref_to_p3d": Pipeline("ref_to_p3d", "Referência + texto → 3D (Pixal3D)", (AI_IMAGE, BG, P3D_GEN, P3D_EXPORT)),
    "edit_to_p3d": Pipeline("edit_to_p3d", "Edição por IA → 3D (Pixal3D)", (AI_IMAGE, BG, P3D_GEN, P3D_EXPORT)),
}
# "<id>+rig": the same pipeline with the automatic skeleton at the end
for _id, _pipe in list(PIPELINES.items()):
    if _id not in ("rig_existing", "retopo_existing", "style_existing", "clean_existing"):
        PIPELINES[f"{_id}+rig"] = Pipeline(f"{_id}+rig", f"{_pipe.label} + esqueleto", (*_pipe.stages, RIG))
# "<id>+style": anything that paints or re-rigs a textured model re-applies the project's texture style last
for _id, _pipe in list(PIPELINES.items()):
    if any(k in _id for k in ("_tex", "_pbr", "_faces", "_p3d")) or _id.startswith(("texture_existing", "faces_existing", "rig_existing")):
        PIPELINES[f"{_id}+style"] = Pipeline(f"{_id}+style", f"{_pipe.label} + estilo", (*_pipe.stages, STYLE))


def choose_pipeline(filename: str | None, has_alpha: bool, remove_bg: str = "auto", texture: bool = False, rig: bool = False,
                    style: bool = False, guided: bool = False, paint: str = "", geo_image: bool = False,
                    has_views: bool = False, engine: str = "hunyuan", pbr: bool = False) -> str:
    """guided: the uploaded image is a reference the image AI redraws with the prompt.
    paint="faces": the geometric look, each side painted by the image AI; with `geo_image` the
    image AI first draws a hard-surface picture (from the upload, or from the prompt alone).
    has_views: multi-view images uploaded by the user (projected directly with zero image-AI calls).
    engine: already resolved (core/pixal3d.resolve_engine), so "pixal3d" is only asked for what it can do.
    pbr: when True on the hunyuan engine with texture (and no views/faces), route to the 3D PBR pipeline."""
    if engine == "pixal3d":
        if not filename:
            base = "text_to_p3d"
        elif guided:
            base = "ref_to_p3d"
        else:
            base = _choose(filename, has_alpha, remove_bg, texture=False).replace("_to_3d", "_to_p3d")
        base = f"{base}+rig" if rig else base
        return f"{base}+style" if style else base
    if has_views:
        base = "mv_to_3d_faces" if texture else "mv_to_3d"
        base = f"{base}+rig" if rig else base
        return f"{base}+style" if style and texture else base
    if paint == "faces":
        if filename and Path(filename).suffix.lower() in MESH_EXTS:
            raise ValueError("a pintura por face precisa de uma imagem, não de uma malha")
        if geo_image or not filename:
            base = "geo_to_3d_tex" if texture else "geo_to_3d"
        else:
            base = _choose(filename, has_alpha, remove_bg, texture)
            base = base.replace("_tex", "_faces") if texture else base
        base = f"{base}+rig" if rig else base
        return f"{base}+style" if style and texture else base
    base = ("ref_to_3d_tex" if texture else "ref_to_3d") if guided else _choose(filename, has_alpha, remove_bg, texture)
    if pbr and texture and base.endswith("_tex"):
        base = base.removesuffix("_tex") + "_pbr"
    base = f"{base}+rig" if rig else base
    return f"{base}+style" if style and texture else base


def _choose(filename: str | None, has_alpha: bool, remove_bg: str, texture: bool) -> str:
    if not filename:  # text only: the image comes from the image API
        return "text_to_3d_tex" if texture else "text_to_3d"
    ext = Path(filename).suffix.lower()
    if ext in MESH_EXTS:
        if texture:
            raise ValueError("texturing needs a reference image")
        return "mesh_postprocess"
    if ext not in IMAGE_EXTS:
        raise ValueError(f"unsupported file type: {ext}")
    if remove_bg == "always":
        base = "image_to_3d"
    elif remove_bg == "never" or has_alpha:
        base = "rgba_to_3d"
    else:
        base = "image_to_3d"
    return f"{base}_tex" if texture else base


def image_has_transparency(path: Path) -> bool:
    """True when the image has an alpha channel that actually cuts out a background."""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode not in ("RGBA", "LA", "PA") and not (im.mode == "P" and "transparency" in im.info):
            return False
        alpha = im.convert("RGBA").getchannel("A")
        lo, _ = alpha.getextrema()
        if lo == 255:
            return False
        hist = alpha.histogram()
        transparent = sum(hist[:16]) / max(1, alpha.width * alpha.height)
        return transparent > 0.05
