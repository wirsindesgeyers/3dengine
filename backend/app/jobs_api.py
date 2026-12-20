"""Job creation and everything derived from a finished job (texture, rig, variations,
chat edits, export). Registered on the app by create_app()."""

from __future__ import annotations

import io
import json
import random
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from . import asset_verify, chat as chatmod
from . import model_diff, pack_audit, rig_report, view_spec
from . import projects as projectsmod
from . import settings as settingsmod
from .config import IMAGE_EXTS, MAX_UPLOAD_MB, MESH_EXTS, WORKERS_DIR
from .core import pixal3d
from .core.pipeline import choose_pipeline, image_has_transparency
from .core.queue import PRIORITY_BATCH, PRIORITY_INTERACTIVE, new_job_id

PRESETS = ("", "character", "creature", "object", "lowpoly", "roblox", "print3d")
POSE_CHOICES = ("", "auto", "tpose", "apose", "keep")
# `pose` on a picture the user sent: the image AI redraws THIS character, changing only the arms/legs pose.
REPOSE_PROMPT = (
    "the exact same character as in the reference picture: identical face, hair, clothing, colors, materials, "
    "accessories, proportions and art style; change only the body pose"
)
RIG_TYPES = ("auto", "humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid")


def live_rig_types() -> tuple[str, ...]:
    """Rig types accepted now: starts from `RIG_TYPES` and merges any archetypes added to
    `workers/rig_blender/vision_rig.py` without forcing an app restart."""
    vr = WORKERS_DIR / "rig_blender" / "vision_rig.py"
    try:
        m = re.search(r"VALID_RIG_TYPES\s*=\s*\(([^)]+)\)", vr.read_text(encoding="utf-8"))
        if m:
            found = tuple(re.findall(r"""['"]([a-z0-9_]+)['"]""", m.group(1)))
            extra = tuple(t for t in found if t not in RIG_TYPES)
            if extra:
                return (*RIG_TYPES, *extra)
    except OSError:
        pass
    return RIG_TYPES
EXPORT_FORMATS = {  # fmt -> (extension of the download, needs a zip)
    "glb": (".glb", False),
    "gltf": (".zip", True),
    "obj": (".zip", True),
    "fbx": (".fbx", False),
    "stl": (".stl", False),
    "ply": (".ply", False),
    "usdz": (".usdz", False),
    "roblox": (".glb", False),  # studs, <=20k tris, 1024 px textures, R15/custom skeleton (see workers/export_blender)
    "godot": (".glb", False),  # meters, "-convcol" static collision, Godot SkeletonProfileHumanoid
    "fbx_lod": (".fbx", False),  # Unity: _LOD0.._LOD2 + UCX_ convex collider + Unity Humanoid bones
    "unreal": (".fbx", False),  # Unreal Engine: Mannequin bones (root/pelvis/upperarm_l...) + LODs + UCX_
}
ROBLOX_CHARACTER_STUDS = 5.5  # about an R15 avatar


def roblox_height(params: dict) -> str:
    """Height in studs for the Roblox export ("" = the model's meters at 1 stud = 0.28 m)."""
    if params.get("height_m"):
        return f"{float(params['height_m']) / 0.28:.3f}"
    if params.get("preset") in ("character", "creature", "roblox"):
        return str(ROBLOX_CHARACTER_STUDS)
    return ""
_export_lock = threading.Lock()
_render_lock = threading.Lock()


def parse_box(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    try:
        v = [float(x) for x in re.split(r"[,\s]+", raw.strip()) if x]
    except ValueError:
        raise HTTPException(422, "focus_box deve ser x0,y0,x1,y1") from None
    if len(v) != 4 or not all(0 <= x <= 1 for x in v) or v[2] <= v[0] or v[3] <= v[1]:
        raise HTTPException(422, "focus_box deve ser x0,y0,x1,y1 entre 0 e 1")
    return v


def slug(text: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", text, flags=re.U).strip("_")
    return (s or "modelo")[:60]


THUMB_MAX_BYTES = 2 * 1024 * 1024


def register(app: FastAPI, h) -> None:  # h: Harness
    q = h.queue

    # ------------------------------------------------------------------ helpers
    def get_done(job_id: str) -> dict:
        src = h.store.get(job_id)
        if src is None:
            raise HTTPException(404, "job não encontrado")
        if src["status"] != "done":
            raise HTTPException(409, "o job ainda não terminou")
        return src

    def file_of(url: str | None) -> Path | None:
        if not url or not url.startswith("/files/"):
            return None
        p = (q.jobs_dir / url.removeprefix("/files/")).resolve()
        return p if p.is_file() and q.jobs_dir.resolve() in p.parents else None

    def source_image(src: dict) -> Path | None:
        """The image the model was built from: the one the image API drew (text, reference + text,
        or an edit, where the upload is only the starting point), else the upload."""
        for s in (src.get("result") or {}).get("stages", []):
            if s["worker"] == "ai_image":
                p = file_of((s.get("artifacts") or [{}])[0].get("url"))
                if p:
                    return p
        name = src.get("input_name")
        if name and Path(name).suffix.lower() in IMAGE_EXTS:
            p = q.job_dir(src["id"]) / name
            if p.is_file():
                return p
        return None

    def is_rigged(src: dict) -> bool:
        return chatmod.rigged(src)

    def is_textured(src: dict) -> bool:
        return bool((src.get("result") or {}).get("maps"))

    def has_shape(src: dict, depth: int = 0) -> bool:
        if any(s["worker"] == "shape_hy3d" for s in (src.get("result") or {}).get("stages", [])):
            return True
        parent = (src.get("params") or {}).get("source_job")
        if parent and depth < 10:
            pj = h.store.get(parent)
            return bool(pj) and has_shape(pj, depth + 1)
        return False

    INHERIT = ("flat", "seed", "candidates", "silhouette_refine", "texture_size", "preset", "description", "prompt",
               "source_name", "target_tris", "height_m", "octree_resolution", "focus_box", "reference_strength",
               "reference_colors", "delight", "remove_bg", "style", "ai_back", "sheet_paint", "regions", "arm_lift",
               "rig_type", "ai_rig", "guidance", "texture_style", "paint", "refs", "views", "view_labels", "engine", "pose")

    def made_by_pixal3d(src: dict, depth: int = 0) -> bool:
        if any(s["worker"].startswith("pixal3d") for s in (src.get("result") or {}).get("stages", [])):
            return True
        parent = (src.get("params") or {}).get("source_job")
        if parent and depth < 10:
            pj = h.store.get(parent)
            return bool(pj) and made_by_pixal3d(pj, depth + 1)
        return False

    def pick_engine(requested: str | None, **facts) -> str:
        """The engine a new model really uses (core/pixal3d.resolve_engine); 422 when it cannot."""
        st = pixal3d.status(settingsmod.load(h.storage_dir))
        try:
            engine = pixal3d.resolve_engine(requested, available=st["available"], pbr_available=pbr_ready(), **facts)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if engine == "pixal3d" and not st["available"]:
            raise HTTPException(422, pixal3d.unavailable_message(st))
        return engine

    def pbr_ready() -> bool:
        return ("image_to_3d_pbr" in q.pipelines
                and pixal3d.pbr_status(settingsmod.load(h.storage_dir), storage_dir=h.storage_dir)["available"])

    def painted_by_faces(src: dict) -> bool:
        sp = src.get("params") or {}
        return (sp.get("paint") == "faces" or bool(sp.get("views"))) and is_textured(src)

    def need_image_ai() -> None:
        if not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
            raise HTTPException(422, "a pintura por face usa o gerador de imagem: configure um em Ajustes")

    def styled(pipeline: str) -> str:
        """Drops "+style" when that variant is not registered (custom pipeline sets)."""
        return pipeline if pipeline in q.pipelines else pipeline.removesuffix("+style")

    def submit_derived(src: dict, pipeline: str, label: str, extra: dict, *, image: Path | None,
                       seed_from: str | None, drop: tuple = (), batch: bool = False) -> dict:
        """extra values equal to "@input" become the path of the copied image."""
        new_id = new_job_id()
        jdir = q.job_dir(new_id)
        jdir.mkdir(parents=True)
        input_name = None
        if image is not None:  # own copy: thumbnail + survives deleting the source
            input_name = "input" + image.suffix.lower()
            shutil.copy2(image, jdir / input_name)
        sp = src.get("params") or {}
        params = {k: sp[k] for k in INHERIT if k in sp and k not in drop}
        params.update(thread=sp.get("thread") or src["id"], parent_job=src["id"], texture=True)
        if seed_from:
            params.update(source_job=src["id"], seed_from=seed_from)
        params.update({k: v for k, v in extra.items() if v is not None})
        if pipeline in ("style_existing", "clean_existing") and is_rigged(src):
            params["rigged"] = True  # same skeleton and animations as the source
        # a styled model keeps its look through repaints and new skeletons
        if params.get("texture_style") and f"{pipeline}+style" in q.pipelines:
            pipeline = f"{pipeline}+style"
        for k, v in params.items():
            if v == "@input" and input_name:
                params[k] = str(jdir / input_name)
        base = re.sub(r"( · [^·]+)+$", "", src.get("title") or src["id"])  # no "a · b · c · d" chains
        return q.submit(new_id, pipeline, params, input_name=input_name, title=f"{base} · {label}"[:120],
                        priority=PRIORITY_BATCH if batch else PRIORITY_INTERACTIVE, project_id=src.get("project_id"))

    def derive(src: dict, action: str, p: dict) -> dict:
        """One action on a finished job -> a new queued job."""
        rig = "+rig" if is_rigged(src) else ""
        img = source_image(src)
        if action == "rig":  # a rigged model is rigged again from its mesh before the skeleton
            again = is_rigged(src)
            # fixes add up: the regions of earlier rigs stay, new ones go after them
            regions = chatmod.clean_regions((src.get("params") or {}).get("regions")) + chatmod.clean_regions(p.get("regions"))
            arm_lift = p.get("arm_lift") if p.get("arm_lift") in ("normal", "low") else (src.get("params") or {}).get("arm_lift")
            anim_intensity = p.get("anim_intensity")
            if anim_intensity is not None:
                anim_intensity = float(anim_intensity)
                if not (0.4 <= anim_intensity <= 1.8):
                    raise HTTPException(422, "anim_intensity deve estar entre 0.4 e 1.8")
            else:
                anim_intensity = (src.get("params") or {}).get("anim_intensity")
            rig_types = live_rig_types()
            rig_type = p.get("rig_type") if p.get("rig_type") in rig_types else (src.get("params") or {}).get("rig_type", "auto")
            if p.get("rig_type") and p["rig_type"] not in rig_types:
                raise HTTPException(422, f"rig_type deve ser um de {', '.join(rig_types)}")
            ai_rig = p.get("ai_rig", (src.get("params") or {}).get("ai_rig", True)) is not False
            # what the agent said about the skeleton stays for the next rig; {} takes it back
            if "guidance" in p:
                try:
                    guidance = chatmod.clean_guidance(p.get("guidance"), rig_types)
                except ValueError as e:
                    raise HTTPException(422, str(e)) from None
            else:
                guidance = (src.get("params") or {}).get("guidance") or {}
            extra = {"animations": p.get("animations", True), "regions": regions[-12:] or None,
                     "arm_lift": arm_lift, "rig_type": rig_type, "ai_rig": ai_rig, "guidance": guidance or None,
                     "rigid_islands": p.get("rigid_islands", True) is not False}
            if anim_intensity is not None:
                extra["anim_intensity"] = anim_intensity
            label = "ajuste do esqueleto" if (p.get("regions") or p.get("arm_lift") or p.get("rig_type") or p.get("guidance")) and again else (
                "novo esqueleto" if again else "esqueleto")
            return submit_derived(src, "rig_existing", label, extra, image=img, seed_from="unrigged" if again else "final")
        if action in ("texture", "retexture"):
            if made_by_pixal3d(src):
                raise HTTPException(422, "o Pixal3D gera forma e cor juntas, sem repintura: faça uma variação "
                                         "(nova semente) ou uma variação com engine=hunyuan")
            if img is None:
                raise HTTPException(422, "só dá para texturizar modelos gerados a partir de uma imagem")
            if p.get("texture_size") not in (None, 1024, 2048):
                raise HTTPException(422, "texture_size deve ser 1024 ou 2048")
            extra = {
                "texture_size": p.get("texture_size"),
                "description": p.get("description"),
                "focus_box": p.get("focus_box"),
                "reference_colors": p.get("colors") or p.get("reference_colors"),
                "reference_strength": p.get("strength") or p.get("reference_strength"),
                "ai_back": p.get("ai_back"),
            }
            # a new description decides the focus again instead of the old box
            drop = ("focus_box",) if p.get("description") and not p.get("focus_box") else ()
            if painted_by_faces(src):
                sp = src.get("params") or {}
                if not sp.get("views"):
                    need_image_ai()
                return submit_derived(
                    src,
                    "faces_existing" + rig,
                    "pintura por face",
                    {
                        "texture_size": p.get("texture_size"),
                        "description": p.get("description"),
                        "ai_back": p.get("ai_back"),
                        "sheet_paint": p.get("sheet_paint"),
                    },
                    image=img,
                    seed_from="post",
                )
            use_ai_back = bool(p.get("ai_back") if "ai_back" in p else (src.get("params") or {}).get("ai_back"))
            tex_pipe = "texture_existing_pbr" if (pbr_ready() and not use_ai_back) else "texture_existing"
            return submit_derived(src, tex_pipe + rig, "textura", extra, image=img, seed_from="post", drop=drop)
        if action in ("variation", "quality"):
            sp = src.get("params") or {}
            has_views = bool(sp.get("views"))
            if img is None and not has_views:
                raise HTTPException(422, "este modelo não veio de uma imagem")
            alpha = image_has_transparency(img) if img is not None else True
            p3d = made_by_pixal3d(src)
            requested = p.get("engine") or ("pixal3d" if p3d else "hunyuan")
            textured = p3d or requested == "pixal3d" or is_textured(src)  # Pixal3D models always are
            engine = pick_engine(requested, texture=textured, preset=sp.get("preset") or "",
                                 paint=sp.get("paint") or "", has_views=has_views,
                                 cut_out_possible=alpha or sp.get("remove_bg", "auto") != "never")
            if engine == "pixal3d" and p3d and action == "quality":
                raise HTTPException(422, "o Pixal3D já gera no detalhe máximo: use variação ou refaça os triângulos")
            if painted_by_faces(src) and not has_views:
                need_image_ai()
            keep_rig = bool(rig) and p.get("rig") is not False  # several variations: rig only the chosen one
            use_pbr = (engine == "hunyuan" and textured and not has_views and sp.get("paint") != "faces"
                       and not sp.get("ai_back") and pbr_ready()
                       and (alpha or sp.get("remove_bg", "auto") != "never"))
            pipe = choose_pipeline(img.name if img is not None else None, alpha, sp.get("remove_bg", "auto"),
                                   texture=textured, rig=keep_rig,
                                   paint=sp.get("paint") or "", has_views=has_views, engine=engine, pbr=use_pbr)
            octree = p.get("octree_resolution") or 380
            if action == "quality" and octree not in (256, 320, 380):
                raise HTTPException(422, "octree_resolution deve ser 256, 320 ou 380")
            extra = {"seed": random.randint(1, 2**31 - 1)} if action == "variation" else {"octree_resolution": octree}
            if p.get("candidates") is not None:
                c = p["candidates"]
                if not isinstance(c, int) or isinstance(c, bool) or not 1 <= c <= 8:
                    raise HTTPException(422, "candidates deve estar entre 1 e 8")
                extra["candidates"] = c
            extra["engine"] = engine
            return submit_derived(src, pipe, "variação" if action == "variation" else "mais detalhe", extra,
                                  image=img, seed_from=None)
        if action == "reprocess":
            p3d = made_by_pixal3d(src)
            if not p3d and not has_shape(src):
                raise HTTPException(422, "só modelos gerados aqui podem ser refeitos")
            tris = int(p.get("target_tris") or (src.get("params") or {}).get("target_tris") or 20000)
            if not 200 <= tris <= 500_000:
                raise HTTPException(422, "target_tris fora da faixa 200–500000")
            extra = {"target_tris": tris, "flat": bool(p.get("flat", (src.get("params") or {}).get("flat", False)))}
            label = f"{tris // 1000 if tris >= 1000 else tris}{'k' if tris >= 1000 else ''} tris"
            if p3d:  # its decoded mesh is too large to keep: the same picture and seed are generated again
                if img is None:
                    raise HTTPException(422, "este modelo não veio de uma imagem")
                alpha = image_has_transparency(img)
                remove_bg = (src.get("params") or {}).get("remove_bg", "auto")
                pick_engine("pixal3d", texture=True, cut_out_possible=alpha or remove_bg != "never")
                pipe = choose_pipeline(img.name, alpha, remove_bg, rig=bool(rig), engine="pixal3d")
                return submit_derived(src, pipe, label, {**extra, "engine": "pixal3d"}, image=img, seed_from=None)
            use_pbr = (is_textured(src) and not painted_by_faces(src)
                       and not (src.get("params") or {}).get("ai_back") and pbr_ready())
            pipe = ("reprocess_existing" if not is_textured(src) else
                    "reprocess_faces_existing" if painted_by_faces(src) else
                    "reprocess_tex_existing_pbr" if use_pbr else "reprocess_tex_existing") + rig
            if p.get("silhouette_refine") is not None:
                extra["silhouette_refine"] = bool(p["silhouette_refine"])
            return submit_derived(src, pipe, label, extra, image=img, seed_from="shape")
        if action == "retopo":
            target_faces = int(p.get("target_faces") or 4000)
            if not 200 <= target_faces <= 100_000:
                raise HTTPException(422, "target_faces fora da faixa 200–100000")
            retopo_engine = str(p.get("engine") or "auto").lower()
            if retopo_engine not in ("auto", "quadriflow", "instant_meshes"):
                raise HTTPException(422, "engine de retopologia deve ser auto, quadriflow ou instant_meshes")
            if p.get("texture_size") not in (None, 1024, 2048):
                raise HTTPException(422, "texture_size deve ser 1024 ou 2048")
            extra = {
                "target_faces": target_faces,
                "retopo_engine": retopo_engine,
                "texture_size": int(p.get("texture_size") or (src.get("params") or {}).get("texture_size") or 2048),
                "symmetry": bool(p.get("symmetry", False)),
                "preserve_sharp": bool(p.get("preserve_sharp", True)),
            }
            label = f"retopo {target_faces // 1000 if target_faces >= 1000 else target_faces}{'k' if target_faces >= 1000 else ''}q"
            seed_from = "unrigged" if is_rigged(src) else "final"
            return submit_derived(src, "retopo_existing", label, extra, image=img, seed_from=seed_from)
        if action == "stylize":
            if not is_textured(src):
                raise HTTPException(422, "este modelo não tem textura: pinte ele primeiro")
            spec = chatmod.clean_style(p)
            if spec is None:
                if not (src.get("params") or {}).get("texture_style"):
                    raise HTTPException(422, "este modelo não tem estilo para tirar")
                return submit_derived(src, "style_existing", "sem estilo", {"style_preset": "none"}, image=img,
                                      seed_from="unstyled", drop=("texture_style",))
            return submit_derived(src, "style_existing", chatmod.STYLE_LABEL[spec["preset"]], {"texture_style": spec},
                                  image=img, seed_from="unstyled")
        if action == "clean":
            box = chatmod.clean_box(p.get("box")) if p.get("box") else None
            return submit_derived(src, "clean_existing", "sem pedaços soltos", {"clean_box": box}, image=img,
                                  seed_from="final")
        if action == "edit_image":
            if img is None:
                raise HTTPException(422, "este modelo não veio de uma imagem")
            if not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
                raise HTTPException(422, "configure um gerador de imagem em Ajustes para editar o modelo")
            instr = str(p.get("instruction") or "").strip()
            if not instr:
                raise HTTPException(422, "diga o que mudar")
            if made_by_pixal3d(src):
                pick_engine("pixal3d", texture=True)
                pipe = "edit_to_p3d"
            else:
                pipe = "edit_to_3d_faces" if painted_by_faces(src) else "edit_to_3d_tex"
            return submit_derived(src, pipe + rig, "edição", {"prompt": instr, "edit_from": "@input"},
                                  image=img, seed_from=None, drop=("focus_box",))
        raise HTTPException(422, f"ação desconhecida: {action}")

    def rename_thread(thread: str, title: str) -> list[dict]:
        """A model's name lives in the title of each version ("name · what changed"): keep the suffixes."""
        out = []
        for jid in h.store.thread_job_ids(thread):
            job = h.store.get(jid)
            old = job.get("title") or ""
            suffix = old[old.index(" · "):] if " · " in old and (job.get("params") or {}).get("parent_job") else ""
            job = h.store.update(jid, title=(title + suffix)[:120])
            q._publish_job(job)  # noqa: SLF001 — same package; the list updates live
            out.append(job)
        return out

    @app.patch("/api/threads/{thread}")
    def rename_model(thread: str, body: dict = Body(...)) -> dict:
        """Renames a model: its first job and every version made from it."""
        title = str(body.get("title") or "").strip()[:100]
        if not title:
            raise HTTPException(422, "o nome não pode ficar vazio")
        jobs = rename_thread(thread, title)
        if not jobs:
            raise HTTPException(404, "modelo não encontrado")
        return {"thread": thread, "title": title, "jobs": len(jobs)}

    @app.delete("/api/threads/{thread}")
    def delete_model(thread: str) -> dict:
        """Deletes a model with all its versions and its conversation."""
        ids = h.store.thread_job_ids(thread)
        if not ids:
            raise HTTPException(404, "modelo não encontrado")
        if q.running_job in ids:
            raise HTTPException(409, "uma versão deste modelo está sendo criada: cancele antes de apagar")
        for jid in ids:
            q.delete(jid)
        chatmod.forget(thread, h.storage_dir)
        return {"deleted": ids}

    # ------------------------------------------------------------------ create
    @app.post("/api/jobs", status_code=201)
    async def create_job(
        file: UploadFile | None = File(None),
        prompt: str | None = Form(None),
        description: str | None = Form(None),
        preset: str = Form(""),
        focus_box: str | None = Form(None),
        reference_strength: float | None = Form(None),
        reference_colors: str | None = Form(None),
        delight: bool = Form(True),
        octree_resolution: int = Form(256),
        target_tris: int = Form(20000),
        remove_bg: str = Form("auto"),
        seed: int = Form(1234),
        candidates: int | None = Form(None),
        height_m: float | None = Form(None),
        flat: bool = Form(False),
        texture: bool = Form(False),
        texture_size: int = Form(2048),
        rig: bool = Form(False),
        rig_type: str = Form("auto"),
        ai_rig: bool = Form(True),
        ai_back: bool = Form(False),
        sheet_paint: bool | None = Form(None),
        silhouette_refine: bool | None = Form(None),
        style: str | None = Form(None),
        batch: bool = Form(False),
        title: str | None = Form(None),
        project_id: str | None = Form(None),
        note: str | None = Form(None),
        texture_style: str | None = Form(None),
        guide: bool = Form(False),
        paint: str = Form(""),
        engine: str = Form("auto"),
        pose: str = Form(""),
        refs: list[UploadFile] | None = File(None),
        views: list[UploadFile] | None = File(None),
        view_labels: str | None = Form(None),
        turnaround: UploadFile | None = File(None),
        metallic_max: float | None = Form(None),
        face_closeup: bool | None = Form(None),
        symmetry_x: bool | None = Form(None),
        patch_box: str | None = Form(None),
        style_from: str | None = Form(None),
        style_strength: float | None = Form(None),
    ) -> dict:
        """guide=true: `file` (and up to 3 more `refs`) are reference pictures; the image AI draws
        a clean front view from them and `prompt`, and that picture becomes the 3D model.
        views: multiple user pictures from different angles of the same object (classified and projected directly).
        engine: auto (Pixal3D for textured characters/creatures when installed) | hunyuan | pixal3d.
        pose: arm pose of a biped, for a skeleton that does not tear at the shoulder. tpose | apose: a picture you
        send is redrawn by the image AI in that pose first (PAID); text-only and reference routes draw it in
        that pose. ""/auto: humanoids drawn by the image AI come out in a T-pose, a picture you send is kept as it
        is. keep: never change the pose."""
        prompt = (prompt or "").strip()
        refs = [r for r in (refs or []) if r is not None and r.filename]
        views_up = [v for v in (views or []) if v is not None and v.filename]
        if project_id and h.store.get_project(project_id) is None:
            raise HTTPException(404, "projeto não encontrado")
        has_file = file is not None and bool(file.filename)
        if not has_file and not prompt and not views_up:
            raise HTTPException(422, "envie uma imagem/malha, vistas multivista ou descreva o que quer criar")
        name = Path(file.filename or "").name if has_file else ""
        ext = Path(name).suffix.lower()
        if has_file and ext not in IMAGE_EXTS | MESH_EXTS:
            raise HTTPException(415, f"tipo de arquivo não suportado: {ext or '(sem extensão)'}")
        if remove_bg not in ("auto", "always", "never"):
            raise HTTPException(422, "remove_bg deve ser auto, always ou never")
        if octree_resolution not in (256, 320, 380):
            raise HTTPException(422, "octree_resolution deve ser 256, 320 ou 380")
        if candidates is not None and not (1 <= candidates <= 8):
            raise HTTPException(422, "candidates deve estar entre 1 e 8")
        if not (0 <= target_tris <= 500_000):
            raise HTTPException(422, "target_tris fora da faixa 0–500000")
        if height_m is not None and not (0.01 <= height_m <= 1000):
            raise HTTPException(422, "height_m fora da faixa 0.01–1000")
        if texture_size not in (1024, 2048):
            raise HTTPException(422, "texture_size deve ser 1024 ou 2048")
        if views_up:
            if len(views_up) > 16:
                raise HTTPException(422, "no máximo 16 imagens em views")
            if guide or refs:
                raise HTTPException(422, "vistas multivista (views) não combinam com referências/guide")
            if has_file and ext in MESH_EXTS:
                raise HTTPException(422, "vistas multivista usam imagens, não malha")
            for v in views_up:
                if Path(v.filename or "").suffix.lower() not in IMAGE_EXTS:
                    raise HTTPException(415, f"vista não é imagem: {v.filename}")
        parsed_labels: list[str | None] = []
        if view_labels and view_labels.strip():
            raw_lbl = view_labels.strip()
            if raw_lbl.startswith("["):
                try:
                    loaded = json.loads(raw_lbl)
                except ValueError as e:
                    raise HTTPException(422, f"view_labels inválido: {e}") from None
                if not isinstance(loaded, list):
                    raise HTTPException(422, "view_labels JSON deve ser uma lista")
                parsed_labels = [str(x).strip() or None if x is not None else None for x in loaded]
            else:
                parsed_labels = [x.strip() or None for x in raw_lbl.split(",")]
        pose = (pose or "").strip().lower()
        if pose not in POSE_CHOICES:
            raise HTTPException(422, f"pose deve ser um de {', '.join(c for c in POSE_CHOICES if c)}")
        auto_prompt = False
        if pose in ("tpose", "apose") and paint != "faces":
            if has_file and ext in MESH_EXTS:
                raise HTTPException(422, "pose só vale para imagens: uma malha já tem a pose que tem")
            if views_up:
                raise HTTPException(422, "as vistas enviadas por você não são redesenhadas: a pose delas fica como está")
            if has_file and not guide:  # a picture sent as it is: the image AI redraws the same character in that pose
                guide = True
                if not prompt:
                    prompt, auto_prompt = REPOSE_PROMPT, True
        if guide and paint != "faces":
            if not has_file or ext not in IMAGE_EXTS:
                raise HTTPException(422, "o modo referência + texto precisa de uma imagem de referência")
            if not prompt:
                raise HTTPException(422, "o modo referência + texto precisa de uma descrição (prompt)")
            if not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
                raise HTTPException(422, "o modo referência + texto usa o gerador de imagem: configure um em Ajustes")
        if paint not in ("", "faces"):
            raise HTTPException(422, "paint deve ser vazio ou faces")
        if paint == "faces" and not views_up:
            if has_file and ext in MESH_EXTS:
                raise HTTPException(422, "o visual geométrico pinta a partir de uma imagem: envie uma imagem, não uma malha")
            if not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
                raise HTTPException(422, "o visual geométrico usa o gerador de imagem (cada lado é pintado por ele): configure um em Ajustes")
            guide = has_file  # the upload is a reference the image AI redraws as a hard-surface picture
        if len(refs) > 3:
            raise HTTPException(422, "no máximo 3 referências extras")
        if refs and not guide:
            raise HTTPException(422, "referências extras só valem no modo referência + texto (guide)")
        for r in refs:
            if Path(r.filename or "").suffix.lower() not in IMAGE_EXTS:
                raise HTTPException(415, f"referência não é imagem: {r.filename}")
        if texture and ext in MESH_EXTS:
            raise HTTPException(422, "textura precisa de uma imagem de referência (envie uma imagem, não uma malha)")
        if preset not in PRESETS:
            raise HTTPException(422, f"preset deve ser um de {', '.join(p for p in PRESETS if p)}")
        if rig_type not in live_rig_types():
            raise HTTPException(422, f"rig_type deve ser um de {', '.join(live_rig_types())}")
        if reference_strength is not None and not (0 <= reference_strength <= 1):
            raise HTTPException(422, "reference_strength deve estar entre 0 e 1")
        if metallic_max is not None and not (0 <= metallic_max <= 1):
            raise HTTPException(422, "metallic_max deve estar entre 0 e 1")
        if style_strength is not None and not (0 <= style_strength <= 1):
            raise HTTPException(422, "style_strength deve estar entre 0 e 1")
        if reference_colors not in (None, "", "original", "delit"):
            raise HTTPException(422, "reference_colors deve ser original ou delit")
        box = parse_box(focus_box)
        p_box = parse_box(patch_box)
        if not has_file and not views_up and not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
            raise HTTPException(422, "para criar a partir de texto, configure um gerador de imagem (OpenAI ou Gemini) em Ajustes")

        job_id = new_job_id()
        jdir = q.job_dir(job_id)
        jdir.mkdir(parents=True)
        async def save(up: UploadFile, dest: Path) -> None:
            size = 0
            with open(dest, "wb") as out:
                while chunk := await up.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_MB * 1024 * 1024:
                        out.close()
                        shutil.rmtree(jdir, ignore_errors=True)
                        raise HTTPException(413, f"arquivo maior que {MAX_UPLOAD_MB} MB")
                    out.write(chunk)

        input_name = None
        ref_paths: list[str] = []
        view_entries: list[dict] = []
        if has_file:
            input_name = f"input{ext}"
            await save(file, jdir / input_name)
            if guide:
                ref_paths.append(str(jdir / input_name))
            elif views_up:
                view_entries.append({"path": str(jdir / input_name), "name": name, "label": None})
        for k, r in enumerate(refs, 1):
            dest = jdir / f"ref{k}{Path(r.filename or '').suffix.lower()}"
            await save(r, dest)
            ref_paths.append(str(dest))
        for k, v in enumerate(views_up, 1):
            orig = Path(v.filename or f"view_{k}.png").name
            vext = Path(orig).suffix.lower()
            dest = jdir / f"view_{k:02d}{vext}"
            await save(v, dest)
            if input_name is None:
                input_name = dest.name
            lbl = parsed_labels[k - 1] if k - 1 < len(parsed_labels) else None
            view_entries.append({"path": str(dest), "name": orig, **({"label": lbl} if lbl else {})})
        try:
            has_alpha = has_file and ext in IMAGE_EXTS and image_has_transparency(jdir / input_name)
            tex_style = chatmod.clean_style(texture_style) if texture else None
            engine_used = pick_engine(engine, texture=texture, preset=preset, paint=paint, has_views=bool(view_entries),
                                      mesh_input=has_file and ext in MESH_EXTS,
                                      cut_out_possible=not has_file or guide or has_alpha or remove_bg != "never")
            use_pbr = (engine_used == "hunyuan" and texture and not paint and not view_entries
                       and not ai_back and pbr_ready()
                       and (not has_file or guide or has_alpha or remove_bg != "never"))
            pipeline = styled(choose_pipeline(name or None, has_alpha, remove_bg, texture=texture, rig=rig, style=bool(tex_style),
                                              guided=guide, paint=paint, geo_image=True, has_views=bool(view_entries),
                                              engine=engine_used, pbr=use_pbr))
        except HTTPException:
            shutil.rmtree(jdir, ignore_errors=True)
            raise
        except Exception as e:
            shutil.rmtree(jdir, ignore_errors=True)
            raise HTTPException(422, f"não consegui ler o arquivo: {e}") from e

        params = {
            "octree_resolution": octree_resolution,
            "target_tris": target_tris,
            "seed": seed,
            "candidates": candidates if candidates is not None else (3 if paint == "faces" else 1),
            "silhouette_refine": True if silhouette_refine is None else silhouette_refine,
            "height_m": height_m,
            "flat": flat,
            "texture": texture,
            "texture_size": texture_size,
            "source_name": name or None,
            "remove_bg": remove_bg,
            "preset": preset,
            "description": (description or "").strip()[:2000] or None,
            "delight": delight,
            "ai_back": ai_back or None,
            "engine": engine_used,
        }
        if tex_style:
            params["texture_style"] = tex_style
        if metallic_max is not None:
            params["metallic_max"] = float(metallic_max)
        if face_closeup is not None:
            params["face_closeup"] = bool(face_closeup)
        if symmetry_x is not None:
            params["symmetry_x"] = bool(symmetry_x)
        if p_box:
            params["patch_box"] = p_box
        if style_from and style_from.strip():
            anchor = h.store.get(style_from.strip())
            if anchor is None or anchor.get("status") != "done":
                raise HTTPException(422, "style_from precisa ser o ID de um modelo pronto")
            anchor_map = ((anchor.get("result") or {}).get("maps") or {}).get("baseColor")
            anchor_file = file_of(anchor_map) if anchor_map else None
            if anchor_file is None:
                raise HTTPException(422, "o modelo em style_from não tem textura albedo (baseColor)")
            params["style_ref_albedo"] = str(anchor_file)
            anchor_mr = ((anchor.get("result") or {}).get("maps") or {}).get("metallicRoughness")
            anchor_mr_file = file_of(anchor_mr) if anchor_mr else None
            if anchor_mr_file is not None:
                params["style_ref_mr"] = str(anchor_mr_file)
            params["style_from_job"] = anchor["id"]
            if style_strength is not None:
                params["style_strength"] = float(style_strength)
        if prompt:
            params.update(prompt=prompt[:2000], style=(style or "").strip()[:300] or None)
        turnaround_path: str | None = None
        if turnaround is not None and turnaround.filename:
            text = Path(turnaround.filename).suffix.lower()
            if text not in IMAGE_EXTS:
                raise HTTPException(415, f"turnaround não é imagem: {turnaround.filename}")
            dest_t = jdir / f"turnaround{text}"
            await save(turnaround, dest_t)
            turnaround_path = str(dest_t)
        if turnaround_path:
            params["turnaround_path"] = turnaround_path
        if guide:
            params["refs"] = ref_paths
            params["description"] = params.get("description") or prompt[:2000]
        if view_entries:
            params["views"] = view_entries
            if parsed_labels:
                params["view_labels"] = parsed_labels
            if not params.get("description") and prompt:
                params["description"] = prompt[:2000]
        if paint:
            params["paint"] = paint
            if paint == "faces":
                params["sheet_paint"] = True if sheet_paint is None else sheet_paint
        elif sheet_paint is not None:
            params["sheet_paint"] = sheet_paint
        if box:
            params["focus_box"] = box
        if rig_type and rig_type != "auto":
            params["rig_type"] = rig_type
        if pose in ("tpose", "apose", "keep"):
            params["pose"] = pose
        if not ai_rig:
            params["ai_rig"] = False
        if reference_strength is not None:
            params["reference_strength"] = reference_strength
        if reference_colors:
            params["reference_colors"] = reference_colors
        params = {k: v for k, v in params.items() if v is not None or k == "height_m"}
        default_title = (
            prompt[:60]
            if (guide and prompt and not auto_prompt) or (not name and not view_entries)
            else Path(name or view_entries[0]["name"]).stem
        )
        job = q.submit(
            job_id,
            pipeline,
            params,
            input_name=input_name,
            title=(title or default_title)[:120],
            priority=PRIORITY_BATCH if batch else PRIORITY_INTERACTIVE,
            project_id=project_id,
        )
        if note and note.strip():  # made from the chat composer: the conversation starts with the request
            chatmod.append(job_id, [
                {"role": "user", "text": note.strip()[:2000], "job_id": None},
                {"role": "assistant", "text": chatmod.creating_reply(job), "action": "create", "job_id": job_id, "via": "app"},
            ], h.storage_dir)
        return job

    # ------------------------------------------------------------------ derived jobs
    @app.post("/api/jobs/{job_id}/thumb")
    async def upload_thumb(job_id: str, file: UploadFile = File(...)) -> dict:
        """The viewer sends a picture of the model the first time it shows it; the gallery uses it."""
        src = get_done(job_id)
        data = await file.read(THUMB_MAX_BYTES + 1)
        if len(data) > THUMB_MAX_BYTES:
            raise HTTPException(413, "miniatura grande demais")
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ("PNG", "JPEG", "WEBP") or max(im.size) > 4096:
                    raise HTTPException(415, "miniatura deve ser PNG/JPEG/WebP")
                im = im.convert("RGB")
                im.thumbnail((256, 256))
                im.save(q.job_dir(job_id) / "thumb.jpg", "JPEG", quality=85)
        except (UnidentifiedImageError, OSError) as e:
            raise HTTPException(415, "imagem inválida") from e
        result = {**(src.get("result") or {}), "thumb_url": f"/files/{job_id}/thumb.jpg?v={int(time.time())}"}
        job = h.store.update(job_id, result=result)
        q._publish_job(job)  # noqa: SLF001 — same package; the gallery updates live
        return {"thumb_url": result["thumb_url"]}

    @app.post("/api/jobs/{job_id}/actions/{action}", status_code=201)
    def job_action(job_id: str, action: str, body: dict = Body(default_factory=dict)) -> dict:
        """rig | texture | variation | quality | reprocess | edit_image (body = action params)."""
        src = get_done(job_id)
        if "focus_box" in body and isinstance(body["focus_box"], str):
            body["focus_box"] = parse_box(body["focus_box"])
        return derive(src, action, body)

    # ------------------------------------------------------------------ chat
    def png_bytes_of(im) -> bytes:
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    POSE_NAMES = {
        4: ("acenando", "pulando", "correndo", "golpe"),
        6: ("acenando", "braços para cima", "pulando", "agachado", "correndo", "golpe"),
    }

    def render_views(src: dict, part: str = "views") -> Path:
        """Blender render of a finished model in one strip (cached until the model changes): "views" = four
        views of the whole model, "closeup" = two of its top third."""
        job_id = src["id"]
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        out = q.job_dir(job_id) / "render" / f"{part}.png"
        script = WORKERS_DIR / "render_blender" / "render.py"
        with _render_lock:
            fresh = out.is_file() and out.stat().st_mtime >= max(model.stat().st_mtime, script.stat().st_mtime)
            if not fresh:
                blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
                if not blender:
                    raise HTTPException(503, "renderizar precisa do Blender (instale ou informe o caminho em Ajustes)")
                from _sdk.blender import run_blender

                out.parent.mkdir(parents=True, exist_ok=True)
                r = run_blender(blender, script, model, out, "512", *(["closeup"] if part == "closeup" else []), timeout=180)
                if "RENDER_OK" not in (r.stdout or "") or not out.is_file():
                    err = next((ln for ln in reversed(((r.stdout or "") + (r.stderr or "")).splitlines()) if "Error" in ln), "")
                    raise HTTPException(500, f"o Blender não conseguiu renderizar: {err[:300]}")
        return out

    def chat_images(src: dict | None) -> list[tuple[str, bytes]]:
        """What the chat AI sees: the reference picture, and for rigged models the body map with a
        0..1 grid (to answer with boxes) and the test poses (to see stretching)."""
        if src is None:
            return []
        from PIL import Image, ImageDraw

        out: list[tuple[str, bytes]] = []
        img = source_image(src)
        if img is not None:
            with Image.open(img) as im:
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.getchannel("A"))
                bg.thumbnail((768, 768))
                out.append(("imagem de referência", png_bytes_of(bg)))
        if src.get("status") == "done":
            try:  # the 3D itself: floating bits, holes and thin parts show here, not in the picture
                with Image.open(render_views(src)) as im:
                    im = im.convert("RGB")
                    im.thumbnail((1536, 384))
                    out.append(("o modelo 3D renderizado (frente | 3/4 de cima | lado direito | costas)", png_bytes_of(im)))
            except Exception:  # noqa: BLE001 - no Blender / render failed: the AI just sees less
                pass
        views = (src.get("result") or {}).get("rig_views") or {}
        arts = {k: {"url": u} for k, u in views.items()}
        arts.update({a.get("role"): a for s in (src.get("result") or {}).get("stages", []) if s.get("worker") == "rig_blender"
                     for a in s.get("artifacts") or []})
        body_map = file_of((arts.get("body_map") or {}).get("url"))
        if body_map:
            with Image.open(body_map) as im:
                im = im.convert("RGB")
                d = ImageDraw.Draw(im)
                w, hgt = im.size
                for k in range(1, 10):
                    x, y = k * w / 10, k * hgt / 10
                    d.line([(x, 0), (x, hgt)], fill=(255, 200, 60), width=1)
                    d.line([(0, y), (w, y)], fill=(255, 200, 60), width=1)
                    d.text((x + 3, 3), f"{k / 10:.1f}", fill=(255, 220, 120))
                    d.text((3, y + 3), f"{k / 10:.1f}", fill=(255, 220, 120))
                out.append(("mapa do corpo (com grade)", png_bytes_of(im)))
            poses = file_of((arts.get("poses") or {}).get("url"))
            if poses:
                with Image.open(poses) as im:
                    im = im.convert("RGB")
                    d = ImageDraw.Draw(im)
                    # one square tile per pose; use the rig stage's pose list when present
                    rig_data = next((s.get("data") or {} for s in (src.get("result") or {}).get("stages", [])
                                     if s.get("worker") == "rig_blender"), {})
                    names = tuple(rig_data.get("poses") or ()) or POSE_NAMES.get(
                        round(im.size[0] / max(im.size[1], 1)), POSE_NAMES[4]
                    )
                    for k, name in enumerate(names):
                        d.text((k * im.size[1] + 8, 8), name, fill=(255, 255, 255))
                    out.append((f"poses de teste: {', '.join(names)}", png_bytes_of(im)))
        return out

    def submit_text(project: dict, prompt: str, title: str | None, visual: str | None = None) -> dict:
        """A new model from text with the project's defaults (the chat's "create")."""
        from .projects import LOOKS, create_params

        cp = create_params(project.get("settings") or {})
        if visual and visual in LOOKS:
            lk = LOOKS[visual]
            cp.update(
                texture=lk["texture_size"] > 0,
                texture_size=lk["texture_size"] or 2048,
                texture_style=lk["texture_style"] or None,
                target_tris=lk["target_tris"],
                flat=lk["flat"],
                octree_resolution=lk["octree_resolution"],
                paint=lk.get("paint") or "",
                candidates=lk.get("candidates", 1),
            )
        tex_style = chatmod.clean_style(cp.get("texture_style")) if cp["texture"] else None
        if cp.get("paint") == "faces":
            need_image_ai()
        wanted = cp.get("engine") or "auto"
        if wanted == "pixal3d" and (not cp["texture"] or cp.get("paint")):
            wanted = "hunyuan"  # a project default that this visual cannot use
        engine = pick_engine(wanted, texture=cp["texture"], preset=cp["preset"], paint=cp.get("paint") or "")
        use_pbr = engine == "hunyuan" and cp["texture"] and not cp.get("paint") and not cp.get("ai_back") and pbr_ready()
        pipeline = styled(choose_pipeline(None, False, "auto", texture=cp["texture"], rig=cp["rig"], style=bool(tex_style),
                                          paint=cp.get("paint") or "", engine=engine, pbr=use_pbr))
        job_id = new_job_id()
        q.job_dir(job_id).mkdir(parents=True)
        params = {k: v for k, v in {
            "octree_resolution": cp["octree_resolution"], "target_tris": cp["target_tris"], "seed": 1234,
            "candidates": cp.get("candidates", 1),
            "silhouette_refine": cp.get("silhouette_refine", True),
            "height_m": cp["height_m"], "flat": cp["flat"], "texture": cp["texture"], "texture_size": cp["texture_size"],
            "remove_bg": "auto", "preset": cp["preset"], "delight": True, "ai_back": cp["ai_back"] or None,
            "prompt": prompt[:2000], "style": cp["style"], "reference_colors": cp["reference_colors"],
            "texture_style": tex_style, "paint": cp.get("paint") or None,
            "sheet_paint": True if (cp.get("paint") == "faces" and cp["texture"]) else None,
            "engine": engine,
        }.items() if v is not None or k == "height_m"}
        return q.submit(job_id, pipeline, params, input_name=None, title=(title or prompt[:60])[:120],
                        priority=PRIORITY_INTERACTIVE, project_id=project["id"])

    def _exec_chat_step(project: dict | None, src: dict | None, step_act: str, step_par: dict,
                        message: str) -> tuple[dict | None, dict | None, dict | None]:
        """Execute one chat harness step -> (new_job, download, updated_project)."""
        if step_act == "create":
            if project is None:
                raise HTTPException(422, "abra um projeto para criar")
            return submit_text(project, str(step_par.get("prompt") or message).strip(),
                               step_par.get("title"), step_par.get("visual")), None, project
        if step_act == "rename" and src:
            title = str(step_par.get("title") or "").strip()[:120]
            if not title:
                raise HTTPException(422, "faltou o nome")
            rename_thread((src.get("params") or {}).get("thread") or src["id"], title)
            return None, None, project
        if step_act == "export" and src:
            fmt = step_par.get("fmt") if step_par.get("fmt") in chatmod.EXPORT_FMTS else "glb"
            return None, {"url": f"/api/jobs/{src['id']}/export/{fmt}", "fmt": fmt}, project
        if step_act == "project" and project:
            from .projects import clean_settings

            allowed = {k: v for k, v in step_par.items()
                       if k in ("target", "look", "style", "rig", "texture_size", "target_tris", "flat",
                                "kind", "ai_back", "texture_style", "engine")}
            p2 = h.store.update_project(project["id"], settings=clean_settings(allowed, project["settings"]))
            h.bus.publish({"type": "project", "project": p2})
            return None, None, p2
        if step_act not in ("none", "rename", "export", "project"):
            if src is None:
                raise HTTPException(422, "selecione um modelo primeiro")
            if src["status"] != "done":
                raise HTTPException(409, "espere este modelo terminar para eu poder mudar alguma coisa")
            return derive(src, step_act, step_par), None, project
        return None, None, project

    _CHAIN_LABELS = {
        "clean": "limpeza de malha",
        "retexture": "nova pintura",
        "texture": "nova pintura",
        "edit_image": "edição da imagem",
        "variation": "outra versão",
        "reprocess": "ajuste de malha",
        "quality": "mais detalhe",
        "rig": "esqueleto e animações",
        "stylize": "estilo da textura",
        "rename": "renomear",
        "export": "exportação",
    }

    def _run_chat_chain(thread: str, wait_job_id: str, rest: list[dict], project: dict | None) -> None:
        """Background runner for chained multi-step plans (e.g. clean -> rig -> export)."""
        import sqlite3

        cur_id = wait_job_id
        for idx, st in enumerate(rest):
            deadline = time.time() + 1800
            cur = None
            while time.time() < deadline:
                try:
                    cur = h.store.get(cur_id)
                except sqlite3.ProgrammingError:
                    return
                if cur is None or cur["status"] in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.15)
            if not cur or cur["status"] != "done":
                err = (cur or {}).get("error") or "etapa anterior não concluiu"
                chatmod.append(thread, [{"role": "assistant", "text": f"Parei a sequência: {err}", "action": "none"}], h.storage_dir)
                h.bus.publish({"type": "chat", "thread": thread})
                return
            act = st["action"]
            par = st.get("params") or {}
            try:
                nxt_job, dl, project = _exec_chat_step(project, cur, act, par, "")
            except HTTPException as e:
                chatmod.append(thread, [{"role": "assistant", "text": f"Não deu para continuar: {e.detail}", "action": "none"}], h.storage_dir)
                h.bus.publish({"type": "chat", "thread": thread})
                return
            label = _CHAIN_LABELS.get(act, act)
            entry: dict = {
                "role": "assistant",
                "text": f"Próxima etapa: {label}" if nxt_job else ("Pronto para baixar!" if dl else "Feito."),
                "action": act,
                "job_id": nxt_job["id"] if nxt_job else None,
                **({"download": dl} if dl else {}),
            }
            chatmod.append(thread, [entry], h.storage_dir)
            h.bus.publish({"type": "chat", "thread": thread})
            if nxt_job:
                cur_id = nxt_job["id"]
            elif idx + 1 >= len(rest):
                return

    def run_chat(project: dict | None, src: dict | None, message: str, region: list[float] | None) -> dict:
        thread = ((src.get("params") or {}).get("thread") or src["id"]) if src else (project["id"] if project else None)
        hist = chatmod.history(thread, h.storage_dir) if thread else []
        if region and (src is None or not is_rigged(src)):
            region = None  # a body-map box only means something for a rigged model
        decision = chatmod.plan(message, src, hist, settingsmod.load(h.storage_dir), chat_images(src), project, region)
        steps = decision.get("steps") or [{"action": decision["action"], "params": decision.get("params") or {}}]
        action = steps[0]["action"]
        job, reply, download = None, decision["reply"], None
        rest_steps: list[dict] = []
        cur_proj = project
        try:
            cur_src = src
            for i, st in enumerate(steps):
                s_act, s_par = st["action"], st.get("params") or {}
                nxt_job, nxt_dl, cur_proj = _exec_chat_step(cur_proj, cur_src, s_act, s_par, message)
                if nxt_dl:
                    download = nxt_dl
                if nxt_job:
                    job = nxt_job
                    action = s_act
                    rest_steps = steps[i + 1 :]
                    break
                action = s_act
        except HTTPException as e:
            reply, action, job, download, rest_steps = f"Não deu: {e.detail}", "none", None, None, []
        if job and src is None:
            thread = job["id"]  # a new model starts its own conversation
        entries = [{"role": "user", "text": message, "job_id": src["id"] if src else None, **({"region": region} if region else {})},
                   {"role": "assistant", "text": reply, "action": action if (job or download or action in ("rename", "project")) else "none",
                    "job_id": job["id"] if job else None, "via": decision.get("via"), **({"download": download} if download else {})}]
        full = chatmod.append(thread, entries, h.storage_dir) if thread else entries
        if job and rest_steps and thread:
            threading.Thread(target=_run_chat_chain, args=(thread, job["id"], rest_steps, cur_proj), daemon=True).start()
        return {"thread": thread, "reply": reply, "action": entries[1]["action"], "job": job, "via": decision.get("via"),
                "history": full, "download": download, "planned_steps": len(steps)}

    def chat_body(body: dict) -> tuple[str, list[float] | None]:
        message = str(body.get("message") or "").strip()[:4000]
        if not message:
            raise HTTPException(422, "mensagem vazia")
        region = chatmod.clean_box(body["region"]) if body.get("region") else None
        return message, region

    @app.post("/api/projects/{pid}/chat")
    def project_chat(pid: str, body: dict = Body(...)) -> dict:
        project = h.store.get_project(pid)
        if project is None:
            raise HTTPException(404, "projeto não encontrado")
        message, region = chat_body(body)
        src = None
        if body.get("job_id"):
            src = h.store.get(str(body["job_id"]))
            if src is None:
                raise HTTPException(404, "job não encontrado")
        return run_chat(project, src, message, region)

    @app.post("/api/jobs/{job_id}/chat")
    def chat(job_id: str, body: dict = Body(...)) -> dict:
        src = h.store.get(job_id)
        if src is None:
            raise HTTPException(404, "job não encontrado")
        message, region = chat_body(body)
        project = h.store.get_project(src["project_id"]) if src.get("project_id") else None
        return run_chat(project, src, message, region)

    @app.get("/api/chats/{thread}")
    def chat_history(thread: str) -> list[dict]:
        try:
            return chatmod.history(thread, h.storage_dir)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    # ------------------------------------------------------------------ settings
    @app.get("/api/settings")
    def get_settings() -> dict:
        return settingsmod.public(h.storage_dir)

    @app.put("/api/settings")
    def put_settings(body: dict = Body(...)) -> dict:
        try:
            return settingsmod.update(body, h.storage_dir)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/api/settings/test")
    def test_settings(body: dict = Body(...)) -> dict:
        try:
            return settingsmod.test(str(body.get("what")), h.storage_dir, provider=body.get("provider"))
        except settingsmod.ai.AIError as e:
            return {"ok": False, "msg": str(e)}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/settings/models")
    def list_provider_models(provider: str) -> dict:
        try:
            return settingsmod.list_models(provider, h.storage_dir)
        except settingsmod.ai.AIError as e:
            raise HTTPException(502, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    # ------------------------------------------------------------------ export
    @app.get("/api/jobs/{job_id}/render")
    def render(job_id: str, part: str = "views") -> FileResponse:
        """Four views of the finished model (front, 3/4 from above, right side, back) rendered by
        Blender: lets an AI judge the 3D result. part=closeup: the top third (a face) from two angles.
        A model nobody opened in the viewer yet also gets its gallery thumbnail from the 3/4 view."""
        if part not in ("views", "closeup"):
            raise HTTPException(422, "part deve ser views ou closeup")
        src = get_done(job_id)
        out = render_views(src, part)
        if part == "views" and not (src.get("result") or {}).get("thumb_url"):
            from PIL import Image

            with Image.open(out) as im:
                t = im.convert("RGB").crop((im.height, 0, 2 * im.height, im.height))  # the 3/4 view
                t.thumbnail((256, 256))
                t.save(q.job_dir(job_id) / "thumb.jpg", "JPEG", quality=85)
            result = {**(src.get("result") or {}), "thumb_url": f"/files/{job_id}/thumb.jpg?v={int(time.time())}"}
            q._publish_job(h.store.update(job_id, result=result))  # noqa: SLF001 — the gallery updates live
        return FileResponse(out, media_type="image/png", filename=f"{slug(src.get('title') or job_id)}_vistas.png")

    @app.post("/api/jobs/{job_id}/view")
    def view_model(job_id: str, body: dict = Body(default_factory=dict)) -> dict:
        """The agent's camera: the finished model from any angle, in any animation clip or custom pose, with any
        shading (textured, clay, bone-weight heat map, skeleton inside a ghost body). Read-only; Blender renders it
        (about 5-20 s, cached by request). Returns the picture's URL plus the model's bones and clips."""
        src = get_done(job_id)
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        metrics = (src.get("result") or {}).get("metrics") or {}
        ranges = {c["name"]: (1, int(c.get("frames") or 60)) for c in metrics.get("clips") or [] if c.get("name")}
        try:
            spec = view_spec.normalize(body, ranges or None)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        script = WORKERS_DIR / "render_blender" / "view.py"
        key = view_spec.spec_key(model, spec, script)
        out_dir = q.job_dir(job_id) / "view"
        sheet, info_path = out_dir / f"{key}.png", out_dir / f"{key}.json"
        with _render_lock:
            if not (sheet.is_file() and info_path.is_file()):
                blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
                if not blender:
                    raise HTTPException(503, "renderizar precisa do Blender (instale ou informe o caminho em Ajustes)")
                from _sdk.blender import run_blender

                out_dir.mkdir(parents=True, exist_ok=True)
                spec_file = out_dir / f"{key}.spec.json"
                spec_file.write_text(json.dumps(spec), encoding="utf-8")
                prefix = out_dir / f"{key}.t"
                r = run_blender(blender, script, str(model), str(prefix), str(spec_file), timeout=240)
                log = (r.stdout or "") + (r.stderr or "")
                if "VIEW_OK" not in log:
                    err = next((ln for ln in reversed(log.splitlines()) if ln.startswith(("unknown", "this model", "weights", "no mesh")) or "Error" in ln), "")
                    raise HTTPException(422 if err.startswith(("unknown", "this model", "weights")) else 500,
                                        f"o Blender não conseguiu renderizar a vista: {err[:300] or 'veja o log'}")
                info = json.loads(Path(f"{prefix}.info.json").read_text(encoding="utf-8"))
                tiles = [Path(p) for p in info.pop("files")]
                view_spec.compose(tiles, [view_spec.view_label(v) for v in spec["views"]], spec["cols"], sheet)
                for p in (*tiles, Path(f"{prefix}.info.json"), spec_file):
                    p.unlink(missing_ok=True)
                info["views"] = spec["views"]
                info_path.write_text(json.dumps(info), encoding="utf-8")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        return {**info, "image_url": f"/files/{job_id}/view/{key}.png"}

    @app.get("/api/jobs/{job_id}/rig")
    def rig_report_of(job_id: str) -> dict:
        """The skeleton of a finished rigged model, judged: joints in 0..1 body-map coordinates (what `guidance`
        of the rig action takes back), pose, quality, and what looks wrong with how to fix it."""
        src = get_done(job_id)
        if not ((src.get("result") or {}).get("metrics") or {}).get("joints"):
            raise HTTPException(409, "este modelo não tem esqueleto: faça o rig antes")
        report = rig_report.build_report(src)
        report["skeleton_url"] = f"/api/jobs/{job_id}/rig/skeleton"
        return report

    @app.get("/api/jobs/{job_id}/rig/skeleton")
    def rig_skeleton(job_id: str) -> Response:
        """The body map with a 0..1 grid, the bones drawn and every joint named."""
        src = get_done(job_id)
        metrics = (src.get("result") or {}).get("metrics") or {}
        body_map = file_of(rig_report.rig_view_url(src, "body_map"))
        side_map = file_of(rig_report.rig_view_url(src, "side_map"))
        back_map = file_of(rig_report.rig_view_url(src, "back_map"))
        if not metrics.get("joints") or body_map is None:
            raise HTTPException(409, "este modelo não tem esqueleto com mapa do corpo: faça o rig antes")
        png = rig_report.draw_skeleton(
            body_map.read_bytes(),
            rig_report.joints_uv(metrics),
            side_png=side_map.read_bytes() if side_map is not None else None,
            back_png=back_map.read_bytes() if back_map is not None else None,
        )
        return Response(png, media_type="image/png")

    @app.get("/api/projects/{pid}/audit")
    def audit_project(pid: str, target: str = "roblox") -> dict:
        """Audit polygon budgets, estimated texture VRAM, PBR/retopo coverage, sockets, and foot contact across a project."""
        if h.store.get_project(pid) is None:
            raise HTTPException(404, "projeto não encontrado")
        jobs = h.store.list(500, pid)
        return pack_audit.audit_jobs(jobs, target=target)

    @app.post("/api/projects/{pid}/batch", status_code=201)
    def create_batch_jobs(pid: str, body: dict = Body(...)) -> dict:
        """Queue a consistent batch of text-to-3D jobs inside a project sharing visual/style/budget settings."""
        proj = h.store.get_project(pid)
        if proj is None:
            raise HTTPException(404, "projeto não encontrado")
        raw_prompts = body.get("prompts") or []
        prompts = [str(x).strip()[:2000] for x in raw_prompts if str(x).strip()]
        if not prompts:
            raise HTTPException(422, "envie ao menos um item em `prompts`")
        if len(prompts) > 30:
            raise HTTPException(422, "no máximo 30 itens por lote")
        if not settingsmod.ai.image_config(settingsmod.load(h.storage_dir)):
            raise HTTPException(422, "para criar um lote por texto, configure um gerador de imagem (OpenAI ou Gemini) em Ajustes")
        base = projectsmod.create_params(proj.get("settings") or {})
        visual = body.get("visual")
        if visual:
            if visual not in projectsmod.LOOKS:
                raise HTTPException(422, f"visual deve ser um de {', '.join(projectsmod.LOOKS)}")
            lk = projectsmod.LOOKS[visual]
            base.update(
                texture=lk["texture_size"] > 0,
                texture_size=lk["texture_size"] or 2048,
                texture_style=lk["texture_style"] or None,
                target_tris=lk["target_tris"],
                flat=lk["flat"],
                octree_resolution=lk["octree_resolution"],
                paint=lk.get("paint") or "",
                candidates=lk.get("candidates", 1),
            )
        pbr_ok = pbr_ready()
        created: list[dict] = []
        for idx, text in enumerate(prompts):
            params = {
                "octree_resolution": int(base.get("octree_resolution", 256)),
                "target_tris": int(body.get("target_tris") if body.get("target_tris") is not None else base.get("target_tris", 10000)),
                "seed": int(body.get("seed", 1234)) + idx,
                "candidates": int(body.get("candidates") or base.get("candidates", 1)),
                "silhouette_refine": True,
                "height_m": body.get("height_m") if body.get("height_m") is not None else base.get("height_m"),
                "flat": bool(base.get("flat", False)),
                "texture": bool(base.get("texture", True)),
                "texture_size": int(base.get("texture_size", 1024)),
                "remove_bg": "auto",
                "preset": str(body.get("kind") or base.get("preset") or "object"),
                "prompt": text,
                "style": str(body.get("style") if body.get("style") is not None else (base.get("style") or "")).strip()[:300] or None,
                "engine": str(body.get("engine") or base.get("engine") or "auto"),
                "batch": True,
                "pack": h.pack_of(),
            }
            if body.get("metallic_max") is not None:
                mm = float(body["metallic_max"])
                if not (0.0 <= mm <= 1.0):
                    raise HTTPException(422, "metallic_max deve estar entre 0 e 1")
                params["metallic_max"] = mm
            if body.get("rig") is not None:
                rig_flag = bool(body["rig"])
            else:
                rig_flag = bool(base.get("rig", False))
            use_pbr = bool(params["texture"]) and not base.get("paint") and pbr_ok
            pipeline = styled(choose_pipeline(
                None, False, "auto", texture=params["texture"], rig=rig_flag,
                style=bool(base.get("texture_style")), paint=str(base.get("paint") or ""),
                engine="hunyuan", pbr=use_pbr,
            ))
            jid = new_job_id()
            jdir = q.job_dir(jid)
            jdir.mkdir(parents=True, exist_ok=True)
            title = text[:60]
            job = q.submit(
                pipeline, params=params, job_id=jid, title=title, project_id=pid,
                priority=PRIORITY_BATCH,
            )
            created.append({"id": job["id"], "title": job["title"], "pipeline": pipeline, "status": job["status"]})
        return {"project_id": pid, "count": len(created), "jobs": created}

    @app.get("/api/jobs/{job_id}/icon")
    def model_icon(job_id: str, size: int = 256, yaw: float = 35.0, elev: float = 18.0) -> FileResponse:
        """Render a clean transparent RGBA inventory icon for a finished 3D model (cached)."""
        src = get_done(job_id)
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        sz = max(64, min(1024, int(size)))
        key = f"icon_{sz}_{int(round(yaw))}_{int(round(elev))}"
        icon_dir = q.job_dir(job_id) / "export" / "icons"
        icon_png = icon_dir / f"{key}.png"
        script = WORKERS_DIR / "render_blender" / "view.py"
        with _export_lock:
            if not icon_png.is_file() or icon_png.stat().st_mtime < max(script.stat().st_mtime, model.stat().st_mtime):
                blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
                if not blender:
                    raise HTTPException(503, "gerar ícone transparente precisa do Blender")
                from _sdk.blender import run_blender

                icon_dir.mkdir(parents=True, exist_ok=True)
                spec_path = icon_dir / f"{key}.json"
                spec_path.write_text(
                    json.dumps({
                        "tile": sz,
                        "transparent": True,
                        "views": [{"yaw": float(yaw), "elev": float(elev), "zoom": 1.0, "shading": "textured"}],
                    }),
                    encoding="utf-8",
                )
                prefix = icon_dir / key
                r = run_blender(blender, script, model, prefix, spec_path, timeout=180)
                tile_png = icon_dir / f"{key}.0.png"
                if "VIEW_OK" not in (r.stdout or "") or not tile_png.is_file():
                    raise HTTPException(500, "o Blender não conseguiu renderizar o ícone")
                shutil.move(str(tile_png), str(icon_png))
        return FileResponse(icon_png, filename=f"{slug(src.get('title') or job_id)}_icon.png", media_type="image/png")

    @app.post("/api/jobs/{job_id}/retarget")
    async def retarget_animation(
        job_id: str,
        file: UploadFile = File(...),
        name: str = Form(""),
    ) -> dict:
        """Retarget an uploaded BVH or Mixamo FBX animation onto a finished rigged model, writing a new GLB."""
        src = get_done(job_id)
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        if not ((src.get("result") or {}).get("metrics") or {}).get("joints"):
            raise HTTPException(409, "este modelo não tem esqueleto: faça o rig antes")
        ext = Path(file.filename or "").suffix.lower()
        if ext not in (".bvh", ".fbx"):
            raise HTTPException(415, "envie um arquivo .bvh ou .fbx (Mixamo)")
        clip_name = slug(name or Path(file.filename or "anim").stem) or "custom_anim"
        rdir = q.job_dir(job_id) / "retarget"
        rdir.mkdir(parents=True, exist_ok=True)
        in_path = rdir / f"src_{clip_name}{ext}"
        out_glb = rdir / f"{clip_name}.glb"
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"arquivo maior que {MAX_UPLOAD_MB} MB")
        in_path.write_bytes(data)
        blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
        if not blender:
            raise HTTPException(503, "retargeting precisa do Blender (instale ou informe o caminho em Ajustes)")
        script = WORKERS_DIR / "rig_blender" / "retarget.py"
        from _sdk.blender import run_blender

        with _export_lock:
            r = run_blender(blender, script, model, in_path, out_glb, clip_name, timeout=240)
        line = next((ln for ln in (r.stdout or "").splitlines() if ln.startswith("RETARGET_OK ")), None)
        if not line or not out_glb.is_file():
            err = next((ln for ln in reversed((r.stdout or "").splitlines()) if "RETARGET_ERR" in ln or "Error" in ln), "")
            raise HTTPException(422 if "RETARGET_ERR" in err else 500, err[:300] or "falha no retargeting")
        info = json.loads(line[len("RETARGET_OK ") :])
        return {
            **info,
            "job_id": job_id,
            "model_url": f"/files/{job_id}/retarget/{clip_name}.glb",
            "bytes": out_glb.stat().st_size,
        }

    @app.get("/api/diff")
    def diff_models_route(a: str, b: str) -> dict:
        """Quantitative BEFORE vs AFTER comparison between two finished models."""
        ja = get_done(a)
        jb = get_done(b)
        return model_diff.diff_jobs(ja, jb)

    @app.get("/api/jobs/{job_id}/verify")
    def verify_job_route(job_id: str, target: str = "roblox") -> dict:
        """One-call deterministic QA across shape/scale, PBR/ORM, topology, rig/feet, and sockets."""
        src = get_done(job_id)
        proj = h.store.get_project(src.get("project_id")) if src.get("project_id") else None
        rules = ((proj or {}).get("settings") or {}).get("rules") or []
        return asset_verify.verify_job(src, target=target, project_rules=rules)

    @app.post("/api/jobs/{job_id}/compose-animation")
    def compose_animation_route(job_id: str, body: dict = Body(...)) -> dict:
        """Compile an agent-authored keyframe choreography recipe onto a rigged model and render a preview strip."""
        src = get_done(job_id)
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        if not ((src.get("result") or {}).get("metrics") or {}).get("joints"):
            raise HTTPException(409, "este modelo não tem esqueleto: faça o rig antes")
        kfs = body.get("keyframes")
        if not isinstance(kfs, list) or not kfs:
            raise HTTPException(422, "envie uma lista não vazia em `keyframes`")
        clip_name = slug(str(body.get("name") or "custom_clip")) or "custom_clip"
        cdir = q.job_dir(job_id) / "composed"
        cdir.mkdir(parents=True, exist_ok=True)
        recipe_path = cdir / f"{clip_name}.recipe.json"
        out_glb = cdir / f"{clip_name}.glb"
        recipe = {
            "name": str(body.get("name") or clip_name),
            "loop": bool(body.get("loop", False)),
            "fps": int(body.get("fps") or 30),
            "keyframes": kfs,
        }
        recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
        blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
        if not blender:
            raise HTTPException(503, "compor animação precisa do Blender (instale ou informe o caminho em Ajustes)")
        script = WORKERS_DIR / "rig_blender" / "compose.py"
        from _sdk.blender import run_blender

        with _export_lock:
            r = run_blender(blender, script, model, recipe_path, out_glb, timeout=240)
        line = next((ln for ln in (r.stdout or "").splitlines() if ln.startswith("COMPOSE_OK ")), None)
        if not line or not out_glb.is_file():
            err = next((ln for ln in reversed((r.stdout or "").splitlines()) if "COMPOSE_ERR" in ln or "Error" in ln), "")
            raise HTTPException(422 if "COMPOSE_ERR" in err else 500, err[:300] or "falha ao compor animação")
        info = json.loads(line[len("COMPOSE_OK ") :])
        strip_url: str | None = None
        # Render a 6-frame preview strip directly from the newly composed GLB
        try:
            view_script = WORKERS_DIR / "render_blender" / "view.py"
            frames_total = max(2, int(info.get("frames") or 2))
            f0 = int(sorted(kfs, key=lambda x: int(x["frame"]))[0]["frame"])
            f_idxs = [f0 + round(i * (frames_total - 1) / 5) for i in range(6)]
            spec_path = cdir / f"{clip_name}.view.json"
            spec_path.write_text(
                json.dumps({
                    "tile": 256,
                    "views": [
                        {"clip": info["clip"], "frame": fi, "yaw": float(body.get("yaw", 35.0)), "elev": 10.0, "shading": "textured"}
                        for fi in f_idxs
                    ],
                }),
                encoding="utf-8",
            )
            prefix = cdir / f"{clip_name}_frame"
            with _export_lock:
                rv = run_blender(blender, view_script, out_glb, prefix, spec_path, timeout=180)
            if "VIEW_OK" in (rv.stdout or ""):
                from PIL import Image as PILImage

                tiles = [PILImage.open(cdir / f"{clip_name}_frame.{i}.png").convert("RGB") for i in range(6)
                         if (cdir / f"{clip_name}_frame.{i}.png").is_file()]
                if tiles:
                    strip = PILImage.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
                    x = 0
                    for t in tiles:
                        strip.paste(t, (x, 0))
                        x += t.width
                    strip_path = cdir / f"{clip_name}_strip.png"
                    strip.save(strip_path, "PNG")
                    strip_url = f"/files/{job_id}/composed/{clip_name}_strip.png"
        except Exception:  # noqa: BLE001 — optional preview strip
            strip_url = None
        return {
            **info,
            "job_id": job_id,
            "model_url": f"/files/{job_id}/composed/{clip_name}.glb",
            "strip_url": strip_url,
            "bytes": out_glb.stat().st_size,
        }

    @app.post("/api/projects/{pid}/export-pack")
    def export_pack_route(pid: str, body: dict = Body(...)) -> dict:
        """Export every finished model of a project into one ready-to-import folder with `manifest.json` and optional RGBA icons."""
        proj = h.store.get_project(pid)
        if proj is None:
            raise HTTPException(404, "projeto não encontrado")
        fmt = str(body.get("fmt") or (proj.get("settings") or {}).get("export") or "glb")
        if fmt not in EXPORT_FORMATS:
            raise HTTPException(422, f"formato deve ser um de {', '.join(EXPORT_FORMATS)}")
        target = str(body.get("target") or (proj.get("settings") or {}).get("target") or "roblox")
        with_icons = bool(body.get("with_icons", True))
        clips_list = [str(c).strip() for c in (body.get("clips") or []) if str(c).strip()]
        clips_csv = ",".join(dict.fromkeys(clips_list))
        jobs = [j for j in h.store.list(500, pid) if j.get("status") == "done"]
        if not jobs:
            raise HTTPException(422, "este projeto não tem modelos prontos para exportar")

        out_dir_raw = str(body.get("out_dir") or "").strip()
        dest = Path(out_dir_raw).expanduser().resolve() if out_dir_raw else (h.storage_dir / "packs" / f"{slug(proj['name'])}_{fmt}")
        dest.mkdir(parents=True, exist_ok=True)
        icons_dir = dest / "icons"
        if with_icons:
            icons_dir.mkdir(parents=True, exist_ok=True)

        ext, _ = EXPORT_FORMATS[fmt]
        entries: list[dict] = []
        used_names: set[str] = set()
        for j in jobs:
            model = file_of((j.get("result") or {}).get("model_url"))
            if model is None:
                continue
            base = slug(j.get("title") or j["id"]) or j["id"]
            name = base
            k = 2
            while name in used_names:
                name = f"{base}_{k}"
                k += 1
            used_names.add(name)
            asset_file = dest / f"{name}{ext}"
            if fmt == "glb" and not clips_csv:
                shutil.copy2(model, asset_file)
            else:
                res_f = export(j["id"], fmt, clips=clips_csv)
                shutil.copy2(res_f.path, asset_file)
            icon_rel = None
            if with_icons:
                try:
                    ic = model_icon(j["id"], size=int(body.get("icon_size") or 256))
                    ic_dest = icons_dir / f"{name}.png"
                    shutil.copy2(ic.path, ic_dest)
                    icon_rel = f"icons/{name}.png"
                except HTTPException:
                    icon_rel = None
            m = (j.get("result") or {}).get("metrics") or {}
            clips_meta = [
                {"name": c.get("name"), "loop": c.get("loop"), "duration_s": round(float(c.get("frames") or 0) / 30.0, 2)}
                for c in (m.get("clips") or [])
                if not clips_list or c.get("name") in clips_list
            ]
            entries.append({
                "id": j["id"],
                "title": j.get("title") or name,
                "file": asset_file.name,
                "bytes": asset_file.stat().st_size,
                "icon": icon_rel,
                "tris": m.get("tris"),
                "quad_pct": m.get("quad_pct"),
                "dimensions_m": m.get("dimensions_m"),
                "rig_type": m.get("rig_type"),
                "sockets": m.get("sockets") or [],
                "clips": clips_meta,
                "ao_mean": m.get("ao_mean"),
                "metallic_mean": m.get("metallic_mean"),
            })

        audit = pack_audit.audit_jobs(jobs, target=target)
        manifest = {
            "project_id": pid,
            "project_name": proj["name"],
            "format": fmt,
            "target": target,
            "rules": (proj.get("settings") or {}).get("rules") or [],
            "audit_summary": {k: audit[k] for k in ("score", "grade", "total_tris", "estimated_tex_vram_mb", "pbr_ready_pct")},
            "assets": entries,
        }
        manifest_path = dest / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"path": str(dest), "manifest": str(manifest_path), "asset_count": len(entries), "audit": manifest["audit_summary"]}

    @app.get("/api/jobs/{job_id}/export/{fmt}")
    def export(job_id: str, fmt: str, clips: str = "") -> FileResponse:
        src = get_done(job_id)
        if fmt not in EXPORT_FORMATS:
            raise HTTPException(422, f"formato deve ser um de {', '.join(EXPORT_FORMATS)}")
        model = file_of((src.get("result") or {}).get("model_url"))
        if model is None:
            raise HTTPException(410, "o modelo não está mais no disco")
        clip_list = [c.strip() for c in (clips or "").split(",") if c.strip()]
        clips_csv = ",".join(dict.fromkeys(clip_list))
        ext, zipped = EXPORT_FORMATS[fmt]
        name = slug(src.get("title") or job_id) + ({"roblox": "_roblox", "godot": "_godot", "fbx_lod": "_lods", "unreal": "_unreal"}.get(fmt, "")) + ext
        if fmt == "glb" and not clips_csv:
            return FileResponse(model, filename=name, media_type="model/gltf-binary")
        cache_key = f"{fmt}_{slug(clips_csv)[:48]}" if clips_csv else fmt
        out_dir = q.job_dir(job_id) / "export" / cache_key
        final = q.job_dir(job_id) / "export" / f"model_{cache_key}{ext}"
        script = WORKERS_DIR / "export_blender" / "export.py"
        with _export_lock:
            # a cached file made by an older export script is rebuilt (fixes reach old models too)
            if not final.is_file() or final.stat().st_mtime < script.stat().st_mtime:
                blender = settingsmod.find_blender(settingsmod.load(h.storage_dir).get("blender_path") or None)
                if not blender:
                    raise HTTPException(503, "exportar nesse formato precisa do Blender (instale ou informe o caminho em Ajustes)")
                from _sdk.blender import run_blender

                shutil.rmtree(out_dir, ignore_errors=True)
                height_arg = roblox_height(src.get("params") or {}) if fmt == "roblox" else ""
                extra = (height_arg, clips_csv) if clips_csv else ((height_arg,) if fmt == "roblox" else ())
                r = run_blender(blender, script, model, out_dir, fmt, *extra, timeout=300)
                if "EXPORT_OK" not in (r.stdout or ""):
                    err = next((ln for ln in reversed((r.stdout or "").splitlines()) if "Error" in ln), "")
                    raise HTTPException(500, f"o Blender não conseguiu exportar: {err[:300]}")
                if zipped:
                    with zipfile.ZipFile(final, "w", zipfile.ZIP_DEFLATED) as z:
                        for f in sorted(out_dir.iterdir()):
                            z.write(f, f.name)
                else:
                    shutil.copy2(out_dir / f"model{ext}", final)
        return FileResponse(final, filename=name)
