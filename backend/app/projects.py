"""Projects: a named group of creations with its own defaults (where the models go, art style,
texture, weight, skeleton). Every new creation and everything derived from it belongs to one.

Registered on the app by create_app(). Jobs from before projects existed are adopted by a
first project on startup.
"""

from __future__ import annotations

import uuid

from fastapi import Body, FastAPI, HTTPException

from . import chat as chatmod
from .core.pixal3d import ENGINES

# one visual choice sets the fields that only make sense together (frontend/src/lib/presets.ts LOOKS)
_PLAIN = {"texture_style": "", "paint": "", "candidates": 1}
LOOKS: dict[str, dict] = {
    "realista": {**_PLAIN, "texture_size": 2048, "target_tris": 20000, "flat": False, "octree_resolution": 380},
    "jogo": {**_PLAIN, "texture_size": 1024, "target_tris": 10000, "flat": False, "octree_resolution": 256},
    "psx": {**_PLAIN, "texture_size": 1024, "texture_style": "psx", "target_tris": 3000, "flat": False, "octree_resolution": 256},
    "lowpoly": {**_PLAIN, "texture_size": 1024, "target_tris": 3000, "flat": True, "octree_resolution": 256},
    # hard-surface shape + every side painted straight-on by the image AI (needs one in Ajustes)
    "geometrico": {**_PLAIN, "texture_size": 1024, "target_tris": 2000, "flat": True, "octree_resolution": 256,
                   "paint": "faces", "candidates": 3},
    "pixel": {**_PLAIN, "texture_size": 1024, "texture_style": "pixel", "target_tris": 3000, "flat": False, "octree_resolution": 256},
    "forma": {**_PLAIN, "texture_size": 0, "target_tris": 0, "flat": False, "octree_resolution": 380},
}
PAINTS = ("", "faces")  # "" = multiview diffusion + projection of the picture; "faces" = image AI, side by side
# where the models will be used -> the defaults a new project starts with (all editable)
TARGETS: dict[str, dict] = {
    "roblox": {"kind": "", "rig": False, **LOOKS["jogo"]},
    "godot": {"kind": "", "rig": False, **LOOKS["realista"]},
    "unity": {"kind": "", "rig": False, **LOOKS["realista"]},
    "unreal": {"kind": "", "rig": False, **LOOKS["realista"]},
    "print3d": {"kind": "print3d", "rig": False, **LOOKS["forma"]},
    "free": {"kind": "", "rig": False, **LOOKS["realista"]},
}
TEXTURE_STYLES = ("", "psx", "pixel", "lowres")
KINDS = ("", "character", "creature", "object", "lowpoly", "roblox", "print3d")
EXPORT_OF_TARGET = {"roblox": "roblox", "godot": "godot", "unity": "fbx_lod", "unreal": "unreal", "print3d": "stl", "free": "glb"}


def clean_settings(raw: dict, base: dict | None = None) -> dict:
    """Validated project settings; unknown keys are dropped, bad values fall back to `base`."""
    target = raw.get("target", (base or {}).get("target", "free"))
    if target not in TARGETS:
        raise HTTPException(422, f"destino deve ser um de {', '.join(TARGETS)}")
    out = {"target": target, **TARGETS[target], "style": "", "height_m": None, "ai_back": False, "faithful": True,
           "silhouette_refine": True, "texture_style": "", "paint": "", "engine": "auto", "rules": []}
    out.update({k: v for k, v in (base or {}).items() if k in out})
    out["target"] = target
    if "look" in raw:  # first, so a weight given with it still wins
        if raw["look"] not in LOOKS:
            raise HTTPException(422, f"visual deve ser um de {', '.join(LOOKS)}")
        out.update(LOOKS[raw["look"]])
    for k, v in raw.items():
        if k == "style":
            out["style"] = str(v or "").strip()[:300]
        elif k == "kind":
            if v not in KINDS:
                raise HTTPException(422, "tipo de modelo inválido")
            out["kind"] = v
        elif k == "texture_size":
            if v not in (0, 1024, 2048):
                raise HTTPException(422, "textura deve ser 0, 1024 ou 2048")
            out["texture_size"] = v
        elif k == "target_tris":
            if not isinstance(v, int) or not 0 <= v <= 200_000:
                raise HTTPException(422, "triângulos fora da faixa 0–200000")
            out["target_tris"] = v
        elif k == "octree_resolution":
            if v not in (256, 320, 380):
                raise HTTPException(422, "detalhe deve ser 256, 320 ou 380")
            out["octree_resolution"] = v
        elif k == "height_m":
            if v in (None, ""):
                out["height_m"] = None
            elif isinstance(v, (int, float)) and 0.01 <= v <= 1000:
                out["height_m"] = float(v)
            else:
                raise HTTPException(422, "altura fora da faixa 0.01–1000 m")
        elif k == "texture_style":
            if v not in TEXTURE_STYLES:
                raise HTTPException(422, "estilo de textura deve ser vazio, psx, pixel ou lowres")
            out["texture_style"] = v
        elif k == "paint":
            if v not in PAINTS:
                raise HTTPException(422, "pintura deve ser vazia ou faces")
            out["paint"] = v
        elif k == "engine":
            if v not in ENGINES:
                raise HTTPException(422, f"motor deve ser um de {', '.join(ENGINES)}")
            out["engine"] = v
        elif k == "candidates":
            if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 8:
                raise HTTPException(422, "candidatas de forma deve estar entre 1 e 8")
            out["candidates"] = v
        elif k == "rules":
            if v is None:
                out["rules"] = []
            elif isinstance(v, list):
                out["rules"] = [str(r).strip()[:160] for r in v if str(r).strip()][:20]
            else:
                raise HTTPException(422, "rules deve ser uma lista de textos")
        elif k in ("rig", "flat", "ai_back", "faithful", "silhouette_refine"):
            out[k] = bool(v)
    out["export"] = EXPORT_OF_TARGET[target]
    out["look"] = look_of(out)
    return out


def look_of(settings: dict) -> str:
    """The look these settings match (the weight may differ); "" = a mix no look makes."""
    for name, f in LOOKS.items():
        if all((settings.get(k) or "" if k == "paint" else settings.get(k)) == f[k]
               for k in ("texture_size", "texture_style", "flat", "paint")):
            return name
    return ""


def create_params(settings: dict) -> dict:
    """Project settings -> the creation options of POST /api/jobs (and of chat-made models)."""
    tex = int(settings.get("texture_size") or 0)
    return {
        "preset": settings.get("kind") or "",
        "octree_resolution": settings.get("octree_resolution", 256),
        "target_tris": settings.get("target_tris", 20000),
        "flat": bool(settings.get("flat")),
        "texture": tex > 0,
        "texture_size": tex or 2048,
        "rig": bool(settings.get("rig")),
        "height_m": settings.get("height_m"),
        "ai_back": bool(settings.get("ai_back")) and tex > 0,
        "style": settings.get("style") or None,
        "reference_colors": None if settings.get("faithful", True) else "delit",
        "texture_style": settings.get("texture_style") or None,
        "paint": settings.get("paint") or "",
        "candidates": int(settings.get("candidates") or 1),
        "silhouette_refine": bool(settings.get("silhouette_refine", True)),
        "engine": settings.get("engine") or "auto",
    }


def new_project_id() -> str:
    return "p" + uuid.uuid4().hex[:11]


def adopt_orphans(h) -> None:
    """Creations from before projects existed go into a first project."""
    orphans = h.store.orphan_job_ids()
    if not orphans:
        return
    projects = h.store.list_projects()
    pid = projects[-1]["id"] if projects else h.store.create_project(
        new_project_id(), "Meu primeiro projeto", clean_settings({"target": "free"}))["id"]
    h.store.assign_project(orphans, pid)


def register(app: FastAPI, h) -> None:  # h: Harness
    def get(pid: str) -> dict:
        p = h.store.get_project(pid)
        if p is None:
            raise HTTPException(404, "projeto não encontrado")
        return p

    def publish(p: dict) -> dict:
        h.bus.publish({"type": "project", "project": p})
        return p

    @app.get("/api/projects")
    def list_projects() -> list[dict]:
        return h.store.list_projects()

    @app.get("/api/projects/{pid}")
    def get_project(pid: str) -> dict:
        return get(pid)

    @app.post("/api/projects", status_code=201)
    def create_project(body: dict = Body(...)) -> dict:
        name = str(body.get("name") or "").strip()[:80]
        if not name:
            raise HTTPException(422, "dê um nome ao projeto")
        settings = clean_settings(body.get("settings") or {})
        return publish(h.store.create_project(new_project_id(), name, settings))

    @app.patch("/api/projects/{pid}")
    def update_project(pid: str, body: dict = Body(...)) -> dict:
        p = get(pid)
        name = None
        if "name" in body:
            name = str(body.get("name") or "").strip()[:80]
            if not name:
                raise HTTPException(422, "o nome não pode ficar vazio")
        settings = clean_settings(body["settings"], p["settings"]) if isinstance(body.get("settings"), dict) else None
        return publish(h.store.update_project(pid, name=name, settings=settings))  # type: ignore[arg-type]

    @app.delete("/api/projects/{pid}")
    def delete_project(pid: str) -> dict:
        get(pid)
        ids = h.store.project_job_ids(pid)
        if h.queue.running_job in ids:
            raise HTTPException(409, "uma criação deste projeto está rodando: cancele antes de apagar o projeto")
        threads = set()
        for jid in ids:
            job = h.queue.delete(jid)
            if job:
                threads.add((job.get("params") or {}).get("thread") or jid)
        for t in threads:
            if not h.store.thread_in_use(t):
                chatmod.forget(t, h.storage_dir)
        h.store.delete_project(pid)
        h.bus.publish({"type": "project_deleted", "project_id": pid})
        return {"deleted": pid, "jobs": len(ids)}
