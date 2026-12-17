"""Per-face painting for geometric (low-poly) models.

The multiview diffusion paints every model with the same soft, smudgy look; on a model made of a
few big flat faces that smudge is all you see. Here the image AI (Ajustes → Gerador de imagem)
paints the object once per side, straight-on, over a line-art template of that exact view, and
each picture is laid onto its faces as a plain planar projection: sharp labels, keys and panel
lines, uniform texel density, one clean UV island per side.

params:
  mesh          geometric mesh to paint (postprocess output, Y-up, front +Z)
  image         reference picture of the object (the one the shape was made from)
  refs          more pictures of the object (the user's photos)                 [[]]
  description   what the object is (helps the AI with the sides it cannot see)  [""]
  texture_size  atlas resolution, 1024 | 2048                                    [1024]
  flat          hard-surface shading: sharp at edges > `crease`, smooth elsewhere  [true]
  crease        angle (degrees) where shading breaks into a hard edge            [35]
  max_views     most sides painted by the AI (the bottom never is)              [6]
  dry_run       templates only, no AI calls (debugging)                         [false]
  turnaround    one extra AI call draws every side on one sheet; each side's   [false]
                panel paints its straight side directly when fit >= threshold
  sheet_paint   paint straight sides directly from the turnaround sheet when    [true]
                the silhouette IoU reaches `sheet_min_iou` (falls back per-side)
  sheet_min_iou minimum IoU to accept a turnaround panel without per-side call  [0.90]
  sheet_pairs   request two 2-panel sheets (front+back, right+left) at higher   [false]
                resolution instead of one 4-panel sheet
  sheet_path    optional local turnaround sheet image (bypass sheet API call)   [""]
  view_images   optional {view_name: path} dict from user multi-view upload     [{}]
  reuse_dir     stage dir of an earlier run: its paint_<view>.png are used     [""]
                instead of new AI calls (same mesh, e.g. to redo the atlas)
  blend         mix the paintings on oblique/curved faces by facing          [true]
  level         level colors where sides meet on a smooth surface (seams)    [true]
  transfer_from textured .glb of an earlier version of this model: its painting  [""]
                is carried onto this mesh instead of asking the AI (e.g. after the
                mesh was cleaned up or reprocessed)

Outputs: model.glb (baseColor, metallic 0, rough), albedo.png, views.png (templates | paintings).
"""

from __future__ import annotations

import io
import os
import time

from _sdk.harness import StageContext, configure_env, run_stage

configure_env(threads=4)

AI_N = 1024  # template / painting size sent to the image AI
MIN_IOU = 0.82  # silhouette agreement below which a painting is redone once


def main(ctx: StageContext) -> dict:
    import numpy as np
    import trimesh
    from PIL import Image

    from views import (assign_faces, blend_views, choose_views, crease_normals, frame, islands, level_seams, pack, project,
                       render_texture, template)

    p = ctx.params
    t0 = time.perf_counter()
    T = int(p.get("texture_size", 1024))
    ctx.progress(2, label="Lendo a malha", step=1, total=3)
    mesh = trimesh.load(p["mesh"], force="mesh")
    mesh.merge_vertices()
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    normals, areas = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)

    views = choose_views(normals, areas, max_views=7)
    cnorm = crease_normals(V, F, float(p.get("crease", 35.0)))  # shading of the export and of the templates
    fr = frame(V, views, AI_N)
    owner, ids = assign_faces(V, F, normals, areas, views, fr)
    views_used = [k for k, vw in enumerate(views) if len(vw.faces)]
    # the side facing the camera first: later sides are painted to match it
    ai_order = sorted((k for k in views_used if not views[k].name.startswith("bottom")),
                      key=lambda k: (-float(views[k].d[2] > 0.3), -views[k].share))[: int(p.get("max_views", 6))]
    ctx.log("vistas: " + ", ".join(f"{views[k].name} {views[k].share:.0%}" for k in views_used))

    refs = [_api_png(path) for path in [p["image"], *(p.get("refs") or [])] if path and os.path.exists(path)][:3]
    desc = str(p.get("description") or "").strip()[:600]
    img_cfg = None
    transfer = p.get("transfer_from")
    sheet_path = str(p.get("sheet_path") or "").strip()
    has_local_sheet = bool(sheet_path and os.path.exists(sheet_path))
    raw_views = p.get("view_images") or {}
    user_view_paths = {
        k: str(v) for k, v in raw_views.items()
        if k in ("front", "right", "back", "left", "top", "bottom") and v and os.path.exists(str(v))
    }
    has_user_views = bool(user_view_paths)
    sheet_paint = bool(p.get("sheet_paint", True))
    sheet_min_iou = float(p.get("sheet_min_iou", 0.90))
    sheet_pairs = bool(p.get("sheet_pairs", False))
    need_ai = not p.get("dry_run") and not transfer and not p.get("reuse_dir") and not has_user_views
    if need_ai:
        from _sdk import ai

        img_cfg = ai.image_config(ai.load_settings())
        if not img_cfg:
            raise RuntimeError("a pintura por face usa o gerador de imagem: configure um em Ajustes")

    paintings: dict[int, np.ndarray] = {}
    templates: dict[int, np.ndarray] = {}
    stats: list[dict] = []
    first = None
    tpl_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {
        k: template(V, F, normals, views[k], fr, k, ids[k], corner_normals=cnorm) for k in views_used
    }
    if transfer:  # the painting of an earlier version, carried onto this (cleaned-up) mesh: no AI calls
        old = trimesh.load(transfer, force="mesh", process=False)
        tex = np.asarray(old.visual.material.baseColorTexture.convert("RGB"))
        oV, oF, oUV = np.asarray(old.vertices), np.asarray(old.faces), np.asarray(old.visual.uv)
        for k in views_used:
            templates[k] = tpl_cache[k][0]
            img, have = render_texture(oV, oF, oUV, tex, views[k], fr, k)
            paintings[k] = _bleed(img, have)
            stats.append({"view": views[k].name, "share": round(views[k].share, 3), "ai": False, "transferred": True})
        ctx.log(f"pintura transferida de {os.path.basename(os.path.dirname(transfer))}")

    # side sheet: user multi-view photos, local sheet, or 1-2 AI turnaround calls
    panels: dict[str, np.ndarray] = {}
    sheet_calls = 0
    if has_user_views and not transfer:
        for vname, vpath in user_view_paths.items():
            panels[vname] = np.asarray(Image.open(vpath).convert("RGBA"))
        ctx.log(f"vistas do usuário: {', '.join(sorted(panels))}")
    elif (has_local_sheet or (img_cfg is not None and p.get("turnaround"))) and not transfer:
        from turnaround import ORDER, PAIR_ORDERS, PROMPT, match_panels, pair_prompt, split_sheet

        ctx.progress(4, label="Desenhando as laterais", step=2, total=3)
        try:
            if has_local_sheet:
                sheet = np.asarray(Image.open(sheet_path).convert("RGB"))
                Image.fromarray(sheet).save(ctx.out("turnaround.png"))
                got = split_sheet(sheet)
                if got:
                    panels = dict(zip(ORDER, got))
                    ctx.log("folha de referência local: 4 lados")
                else:
                    ctx.log("folha local descartada (não veio com 4 vistas separadas)", level="warn")
            elif sheet_pairs:
                suffix = f" The object: {desc}" if desc else ""
                sheet_calls += 1
                raw1 = ai.edit_image(img_cfg, refs, pair_prompt(PAIR_ORDERS[0]) + suffix, size="1536x1024")
                s1 = np.asarray(Image.open(io.BytesIO(raw1)).convert("RGB"))
                Image.fromarray(s1).save(ctx.out("turnaround_fb.png"))
                got1 = split_sheet(s1, expect=2)
                if got1:
                    for side, panel in zip(PAIR_ORDERS[0], got1):
                        panels[side] = panel
                    sheet_calls += 1
                    raw2 = ai.edit_image(img_cfg, [*refs, raw1], pair_prompt(PAIR_ORDERS[1], has_pair1=True) + suffix, size="1536x1024")
                    s2 = np.asarray(Image.open(io.BytesIO(raw2)).convert("RGB"))
                    Image.fromarray(s2).save(ctx.out("turnaround_rl.png"))
                    got2 = split_sheet(s2, expect=2)
                    if got2:
                        for side, panel in zip(PAIR_ORDERS[1], got2):
                            panels[side] = panel
                if len(panels) == 4:
                    ctx.log("folha em pares: 4 lados (2 chamadas)")
                else:
                    panels.clear()
                    ctx.log("folha em pares descartada (vistas insuficientes)", level="warn")
            else:
                sheet_calls = 1
                raw = ai.edit_image(img_cfg, refs, PROMPT + (f" The object: {desc}" if desc else ""), size="1536x1024")
                sheet = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
                Image.fromarray(sheet).save(ctx.out("turnaround.png"))
                got = split_sheet(sheet)
                if got:
                    panels = dict(zip(ORDER, got))
                    ctx.log("folha de referência: 4 lados")
                else:
                    ctx.log("folha de referência descartada (não veio com 4 vistas separadas)", level="warn")
        except Exception as e:  # the painting works without it
            ctx.log(f"folha de referência falhou: {e}", level="warn")

    if panels:
        from turnaround import match_panels

        straight_sils = {
            views[k].name: tpl_cache[k][1]
            for k in views_used
            if " " not in views[k].name and views[k].name in ("front", "right", "back", "left", "top")
        }
        panels, panel_fixes = match_panels(panels, straight_sils)
        for msg in panel_fixes:
            ctx.log(msg, level="warn")

    reuse_dir = str(p.get("reuse_dir") or "")
    for n, k in enumerate([] if transfer else ai_order):
        vw = views[k]
        tpl, sil = tpl_cache[k]
        templates[k] = tpl
        ctx.check_cancel()
        ctx.progress(5 + 80 * n / max(1, len(ai_order)), label="Pintando cada lado", step=2, total=3,
                     msg=f"{_pt(vw.name)} ({n + 1}/{len(ai_order)})")
        if img_cfg is None and not reuse_dir and not has_local_sheet and not has_user_views:
            paintings[k] = np.where(sil[..., None], tpl, 255).astype(np.uint8)
            stats.append({"view": vw.name, "share": round(vw.share, 3), "ai": False})
            continue
        from turnaround import panel_for

        panel = panel_for(vw.name, panels)
        reuse = os.path.join(reuse_dir, _paint_name(vw.name)) if reuse_dir else ""
        if reuse and os.path.exists(reuse) and not has_user_views and (not has_local_sheet or panel is None):
            old = np.asarray(Image.open(reuse).convert("RGB"))
            if old.shape[:2] == sil.shape:
                paintings[k] = old
                first = old if first is None else first
                stats.append({"view": vw.name, "share": round(vw.share, 3), "ai": True, "reused": True})
                continue

        if has_user_views and panel is not None:
            aligned_panel, view_iou = _align(panel, sil)
            paintings[k] = aligned_panel
            Image.fromarray(aligned_panel).save(ctx.out(_paint_name(vw.name)))
            if first is None:
                first = aligned_panel
            stats.append({"view": vw.name, "share": round(vw.share, 3), "ai": False,
                          "from_user_view": True, "iou": round(view_iou, 3), "tries": 0})
            ctx.log(f"{vw.name}: vista do usuário projetada (IoU {view_iou:.3f})")
            continue

        rejected_iou = None
        if panel is not None and sheet_paint:
            aligned_panel, sheet_iou = _align(panel, sil)
            if sheet_iou >= sheet_min_iou:
                paintings[k] = aligned_panel
                Image.fromarray(aligned_panel).save(ctx.out(_paint_name(vw.name)))
                if first is None:
                    first = aligned_panel
                stats.append({"view": vw.name, "share": round(vw.share, 3), "ai": True,
                              "from_sheet": True, "iou": round(sheet_iou, 3), "tries": 0})
                ctx.log(f"{vw.name}: folha aplicada direto (IoU {sheet_iou:.3f})")
                continue
            rejected_iou = round(sheet_iou, 3)
            ctx.log(f"{vw.name}: folha deu IoU {sheet_iou:.2f} (< {sheet_min_iou:.2f}), pintando por lado", level="warn")
            if reuse and os.path.exists(reuse):
                old = np.asarray(Image.open(reuse).convert("RGB"))
                if old.shape[:2] == sil.shape:
                    paintings[k] = old
                    first = old if first is None else first
                    stats.append({"view": vw.name, "share": round(vw.share, 3), "ai": True,
                                  "reused": True, "sheet_rejected_iou": rejected_iou})
                    continue

        if img_cfg is None:
            if has_user_views:
                # Leave uncovered slanted/top views for _base_color palette fill from user PNGs
                continue
            paintings[k] = np.where(sil[..., None], tpl, 255).astype(np.uint8)
            entry = {"view": vw.name, "share": round(vw.share, 3), "ai": False}
            if rejected_iou is not None:
                entry["sheet_rejected_iou"] = rejected_iou
            stats.append(entry)
            continue

        best, best_iou, tries = None, -1.0, 0
        for attempt in range(2):
            tries += 1
            prompt = _prompt(vw, desc, first is not None, retry=attempt > 0, has_panel=panel is not None)
            images = [_png(tpl)] + ([_png(panel)] if panel is not None else []) + [*refs] + ([_png(first)] if first is not None else [])
            raw = ai.edit_image(img_cfg, images, prompt)
            aligned, iou = _align(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")), sil)
            if iou > best_iou:
                best, best_iou = aligned, iou
            if iou >= MIN_IOU:
                break
        paintings[k] = best
        Image.fromarray(best).save(ctx.out(_paint_name(vw.name)))  # kept: re-run without new AI calls
        if first is None:
            first = best
        entry = {"view": vw.name, "share": round(vw.share, 3), "ai": True, "iou": round(best_iou, 3), "tries": tries}
        if rejected_iou is not None:
            entry["sheet_rejected_iou"] = rejected_iou
        stats.append(entry)
        ctx.log(f"{vw.name}: encaixe {best_iou:.2f} em {tries} tentativa(s)")

    # sides nobody painted (the bottom, small leftovers): the dominant dark tone of the paintings
    base = _base_color(paintings, templates)
    for k in views_used:
        if k not in paintings:
            templates[k] = tpl_cache[k][0]
            sil = tpl_cache[k][1]
            paintings[k] = np.where(sil[..., None], base, 255).astype(np.uint8)
            stats.append({"view": views[k].name, "share": round(views[k].share, 3), "ai": False})

    # --- atlas: one island per side, same texel density everywhere ---------------------------------
    ctx.progress(88, label="Montando a textura", step=3, total=3)
    pad = 6
    adjacency = np.asarray(mesh.face_adjacency)
    pix_of = {k: project(V, views[k], fr, k)[0] for k in views_used}
    parts, rects = [], []  # (view, faces, crop box in view pixels)
    for k in views_used:
        for group in islands(views[k].faces, adjacency):
            pts = pix_of[k][F[group]].reshape(-1, 2)
            x0, y0 = np.floor(pts.min(0)).astype(int) - pad
            x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
            box = (max(0, x0), max(0, y0), min(AI_N, max(x1, x0 + 2)), min(AI_N, max(y1, y0 + 2)))
            dens = 1.0 if (k in ai_order and (not has_user_views or views[k].name in user_view_paths or " " not in views[k].name)) else 0.25
            parts.append((k, group, box, dens))
            rects.append(((box[2] - box[0]) * dens, (box[3] - box[1]) * dens))
    s, pos = pack(rects, T, pad=2)
    atlas = np.zeros((T, T, 3), np.uint8)
    atlas[:] = base
    import cv2

    # curved strips seen by several paintings: mix them by facing instead of hard bands
    painted = {k: paintings[k] for k in ai_order if k in paintings}
    if len(painted) > 1 and p.get("blend", True):
        paintings.update(blend_views(normals, V, F, views, fr, ids, painted))
    # sides painted by different calls meeting on a smooth surface: level their colors along the join
    if p.get("level", True):
        paintings.update(level_seams(V, F, normals, owner, views, fr, ids, {k: paintings[k] for k in views_used}))
    bled = {k: _bleed(paintings[k], ids[k] > 0) for k in views_used}
    corner_uv = np.zeros((len(F) * 3, 2))
    for (k, group, (x0, y0, x1, y1), dens), (ax, ay) in zip(parts, pos):
        sk = s * dens
        w, h = max(1, round((x1 - x0) * sk)), max(1, round((y1 - y0) * sk))
        tile = cv2.resize(bled[k][y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
        atlas[ay : ay + h, ax : ax + w] = tile[: T - ay, : T - ax]
        px = pix_of[k][F[group]].reshape(-1, 2)
        ux = ((px[:, 0] - x0) * sk + ax) / T
        uy = 1.0 - ((px[:, 1] - y0) * sk + ay) / T  # glTF: v up
        corner_uv[(group[:, None] * 3 + np.arange(3)).ravel()] = np.stack([ux, uy], 1)

    # every face gets its own corners (seams between sides). Shading: sharp at real edges, smooth
    # across curves and leftover bumps (pure per-triangle shading showed every 1-degree dent)
    corner_v = V[F].reshape(-1, 3)
    out_faces = np.arange(len(F) * 3).reshape(-1, 3)
    low = trimesh.Trimesh(corner_v, out_faces, process=False)
    if p.get("flat", True):
        low.vertex_normals = cnorm
    else:
        low.vertex_normals = np.asarray(mesh.vertex_normals)[F].reshape(-1, 3)

    albedo = Image.fromarray(atlas)
    albedo_png = ctx.out("albedo.png")
    albedo.save(albedo_png)
    buf = io.BytesIO()
    albedo.save(buf, format="PNG")
    material = trimesh.visual.material.PBRMaterial(name="faces", baseColorTexture=Image.open(io.BytesIO(buf.getvalue())),
                                                   metallicFactor=0.0, roughnessFactor=0.9)
    low.visual = trimesh.visual.TextureVisuals(uv=corner_uv, material=material)
    out = ctx.out("model.glb")
    low.export(out, include_normals=True)
    _save_strip(templates, paintings, views, ctx.out("views.png"))

    lo, hi = low.bounds
    sheet_views = sum(1 for st in stats if st.get("from_sheet"))
    sheet_rejected = sum(1 for st in stats if "sheet_rejected_iou" in st)
    metrics = {
        "tris": int(len(F)),
        "verts": int(len(corner_v)),
        "texture_size": T,
        "maps": ["baseColor"],
        "views": stats,
        "ai_calls": sum(st.get("tries", 0) for st in stats) + sheet_calls,
        "turnaround": bool(panels),
        "sheet_paint": bool(panels and sheet_paint),
        "sheet_views": sheet_views,
        "sheet_rejected": sheet_rejected,
        "user_views": sorted(user_view_paths) if has_user_views else [],
        "atlas_scale": round(float(s), 3),
        "size_bytes": os.path.getsize(out),
        "dimensions_m": [round(float(v), 4) for v in (hi - lo)],
        "paint_s": round(time.perf_counter() - t0, 1),
    }
    ctx.artifact(out, "mesh/glb", **{k: metrics[k] for k in ("tris", "verts", "texture_size", "maps")})
    ctx.artifact(albedo_png, "image/png", map="baseColor")
    return metrics


# ------------------------------------------------------------------------------------------------

PT = {"front": "frente", "back": "costas", "right": "lado direito", "left": "lado esquerdo", "top": "topo",
      "bottom": "base"}


def _pt(name: str) -> str:
    base, _, rest = name.partition(" ")
    return PT.get(base, base) + (" (inclinado)" if rest else "")


def _where_front(vw) -> str:
    """Where the object's front ends up in this view's picture (side and top views need it)."""
    import numpy as np

    f = np.array([0.0, 0.0, 1.0])
    x, y = float(f @ vw.u), float(f @ vw.v)
    if max(abs(x), abs(y)) < 0.3:
        return ""
    if abs(x) >= abs(y):
        return f" The object's front is at the {'right' if x > 0 else 'left'} edge of this picture."
    return f" The object's front is at the {'top' if y > 0 else 'bottom'} edge of this picture."


def _prompt(vw, desc: str, has_first: bool, retry: bool, has_panel: bool = False) -> str:
    side = {"front": "front", "back": "back", "right": "right side (on your right when you face its front)",
            "left": "left side (on your left when you face its front)", "top": "top", "bottom": "bottom"}
    base, _, slant = vw.name.partition(" ")
    what = f"the {side.get(base, base)}" + (", looking straight at its sloped face" if slant else "")
    text = (
        f"Image 1 is a blank template: a 3D object drawn as a gray silhouette with dark crease lines, seen from {what} "
        "in an exact orthographic view (no perspective)." + _where_front(vw) +
        (" Image 2 is a drawing of this same side of the object: copy its colors, materials, labels and details "
         "onto the template (its scale and framing may differ; the template's outline wins)." if has_panel else "") +
        " The other images show how the real object looks" +
        (", and the last one is its front, already painted: use the same colors, materials and level of detail" if has_first else "") +
        ". Paint the object into the template. Keep the silhouette and every crease line exactly where they are "
        "(same size, same position, same framing) and keep the background plain white. Fill each flat face with "
        "what that face really shows on this side: its colors, materials, printed details, labels, buttons, keys, "
        "vents and panel lines, painted flat on the surface. Flat, evenly lit color texture: no shading gradients, "
        "no shadows, no highlights or reflections, no black outlines. "
        "Where this side cannot be seen in the pictures, continue the same design and materials plausibly."
    )
    if desc:
        text += f" The object: {desc}"
    if retry:
        text += " IMPORTANT: the previous attempt moved or resized the object; match the template's outline exactly."
    return text


def _png(arr) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _api_png(path: str) -> bytes:
    """A picture the image APIs accept: transparency flattened on white, at most 1024 px."""
    from PIL import Image

    src = Image.open(path)
    if src.mode in ("RGBA", "LA", "P"):
        src = src.convert("RGBA")
        bg = Image.new("RGB", src.size, (255, 255, 255))
        bg.paste(src, mask=src.getchannel("A"))
        src = bg
    src = src.convert("RGB")
    src.thumbnail((1024, 1024))
    buf = io.BytesIO()
    src.save(buf, "PNG")
    return buf.getvalue()


def _align(img, sil, nonrigid: bool = True):
    """Fit a painting/panel onto the template silhouette with affine + smooth TPS/flow warp."""
    from align import align_panel

    return align_panel(img, sil, nonrigid=nonrigid)


def _bleed(img, sil, px: int = 24):
    """Outside the silhouette, repeat the nearest object color: no white lines along UV edges."""
    from align import bleed_outside

    return bleed_outside(img, sil, px=px)


def _base_color(paintings, templates):
    """A plain color for unpainted sides: the median of the paintings' darker half (bases and
    undersides are usually the darker material)."""
    import numpy as np

    px = []
    for k, img in paintings.items():
        sil = templates[k].min(-1) < 250
        if sil.any():
            px.append(img[sil])
    if not px:
        return np.array([128, 128, 128], np.uint8)
    allp = np.concatenate(px)
    luma = allp @ np.array([0.299, 0.587, 0.114])
    dark = allp[luma <= np.median(luma)]
    return np.median(dark, 0).astype(np.uint8)


def _paint_name(view: str) -> str:
    return "paint_" + view.replace(" ", "_") + ".png"


def _save_strip(templates, paintings, views, path) -> None:
    from PIL import Image

    keys = list(paintings)
    w = 256
    strip = Image.new("RGB", (w * len(keys), w * 2), "white")
    for i, k in enumerate(keys):
        strip.paste(Image.fromarray(templates[k]).resize((w, w)), (i * w, 0))
        strip.paste(Image.fromarray(paintings[k]).resize((w, w)), (i * w, w))
    strip.save(path)


if __name__ == "__main__":
    run_stage(main)
