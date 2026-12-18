"""Conversational edits ("deixa o rosto mais fiel", "faz uma versão com chifres").

A message about a model (or, with no model selected, about the project) becomes ONE action:

    create      a new model from text (needs an image generator)
    clean       delete loose bits floating off the body (keeps texture, skeleton, animations)
    retexture   new texture on the same mesh (focus region, colors, fidelity)
    edit_image  the image model changes the reference, then everything is rebuilt
    variation   same image, new seed
    reprocess   new triangle budget / faceted look from the dense mesh (texture redone)
    quality     regenerate the shape at a higher resolution
    rig         automatic skeleton + test animations (again, when the model already has one), with
                regions of the front body map that must follow one bone
    rename / export / project (change the project's defaults)
    none        just an answer

With an LLM configured (Ajustes) the model reads the message, the history and the
reference image and picks the action. Without one, Portuguese keywords do it.
Every thread (the first job and everything derived from it) keeps its history in
storage/chats/<thread>.json.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from .config import STORAGE_DIR
from .settings import ai

_lock = threading.Lock()


def chats_dir(storage: Path | None = None) -> Path:
    d = (storage or STORAGE_DIR) / "chats"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(thread: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", thread):
        raise ValueError("thread inválida")
    return thread


def history(thread: str, storage: Path | None = None) -> list[dict]:
    p = chats_dir(storage) / f"{_safe(thread)}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def forget(thread: str, storage: Path | None = None) -> None:
    """Drop a thread's history (its last job was deleted)."""
    with _lock:
        try:
            (chats_dir(storage) / f"{_safe(thread)}.json").unlink(missing_ok=True)
        except (OSError, ValueError):
            pass


def append(thread: str, entries: list[dict], storage: Path | None = None) -> list[dict]:
    with _lock:
        h = history(thread, storage) + [{**e, "ts": time.time()} for e in entries]
        (chats_dir(storage) / f"{_safe(thread)}.json").write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")
    return h


# ------------------------------------------------------------------ planning
SYSTEM = """Você é o copiloto inteligente (arnês agêntico) de um estúdio local que transforma imagens e textos em modelos 3D com textura, esqueleto e animações.
Você enxerga o contexto técnico completo, a imagem de referência, as VISTAS 3D (frente, 3/4, lado, costas) e, quando há esqueleto, o MAPA DO CORPO (com grade 0..1) e as POSES de teste.

Ações disponíveis (tools do estúdio):
- create: criar modelo NOVO por texto (quando não há modelo ou usuário pede outro). params: {"prompt": descrição rica de forma/silhueta/materiais em português, "title": curto, "visual": opcional ("geometrico" para caixas/fliperama/baús/móveis/objetos retos com botões/texto, ou "jogo"|"realista"|"psx"|"lowpoly"|"pixel"|"forma")}
- retexture: repintar só a textura mantendo a malha. params: {"description": o que importa na textura, "focus_box": [x0,y0,x1,y1] ou null, "colors": "original" | "delit", "strength": 0.5..1.0, "sheet_paint": bool}
- edit_image: mudar geometria/partes/roupa/acessórios (a IA edita a imagem base e reconstrói o 3D). params: {"instruction": instrução precisa em inglês para o editor de imagem}
- variation: tentar outra semente na mesma imagem (opcional `"candidates": 1..8` para escolher a melhor forma). params: {"candidates": 1..8, "engine": opcional "pixal3d"|"hunyuan" para refazer no outro motor}
- reprocess: refazer contagem de triângulos / visual facetado. params: {"target_tris": 500..200000, "flat": bool, "silhouette_refine": bool}
- quality: regenerar forma com malha mais detalhada. params: {"octree_resolution": 380, "candidates": 1..8}
- rig: criar ou REFAZER esqueleto + animações (inclui clipe `Fly` para aves). params: {
    "rig_type": "auto" | "humanoid" | "bird" | "quadruped" | "serpent" (cobra, minhoca, enguia: sem patas),
    "ai_rig": true (usa IA de visão para juntas, asas e bonés/acessórios),
    "regions": [{"box": [x0,y0,x1,y1] no MAPA DO CORPO, "follow": "torso"|"not_arms"|"not_legs"|"Head"|"UpperTorso"|"LowerTorso"|"Chest"|"Pelvis"|"LeftWing"|"RightWing"|...}],
    "arm_lift": "normal" | "low",
    "rigid_islands": true}
- stylize: aplicar ou remover estilo retrô na textura atual (sem refazer malha/rig): {"preset": "psx"|"pixel"|"lowres"|"none", "pixels": 32..512, "colors": 0|8..256, "dither": bool, "matte": bool}
- clean: apagar pedaços flutuantes/soltos ou sobras dentro de `box`. params: {"box": [x0,y0,x1,y1] ou null}
- rename: renomear o modelo. params: {"title": novo nome}
- export: exportar para engine/arquivo. params: {"fmt": "glb"|"roblox"|"godot"|"fbx_lod"|"unreal"|"fbx"|"obj"|"stl"|"usdz"}
- project: mudar padrões do projeto. params: subconjunto de {"target": "roblox"|"godot"|"unity"|"unreal"|"print3d"|"free", "look": "realista"|"jogo"|"psx"|"lowpoly"|"geometrico"|"pixel"|"forma", "style": texto, "rig": bool, "kind": "character"|"creature"|"object"|"", "target_tris": int, "ai_back": bool, "engine": "auto"|"hunyuan"|"pixal3d"}
- none: responder, diagnosticar problemas visuais que você vê nas imagens, ou explicar.

MOTORES: "hunyuan" é o padrão; "pixal3d" (segundo motor, opcional) é melhor em rostos, cabelo, lados e costas de personagens e criaturas, e pior em objetos chapados, embalagens, texto e rótulos. Num modelo feito com pixal3d não existem retexture nem quality: use variation (com "engine": "hunyuan" se for o caso), reprocess ou edit_image.

PLANEJAMENTO EM CADEIA (arnês multi-etapas):
- Para pedidos simples, devolva `{"action": "...", "params": {...}, "reply": "..."}`.
- Para pedidos compostos (ex.: "limpa os pedaços soltos e coloca esqueleto de galinha", "otimiza para 5k e deixa estilo PSX", "refaz o rig de ave e exporta pro Roblox"), devolva até 3 passos em ordem:
  `{"steps": [{"action": "...", "params": {...}}, ...], "reply": "..."}`.
- Se o pedido envolver um erro visual óbvio (pedaços soltos, membro esticando, boné grudado no braço, excesso de triângulos), diagnostique diretamente nas suas palavras e execute o ajuste certo.
- `"reply"`: 1 a 3 frases objetivas e humanas em português do Brasil explicando exatamente o que você analisou e vai executar."""

ACTIONS = ("create", "retexture", "edit_image", "variation", "reprocess", "quality", "rig", "stylize", "clean",
           "rename", "export", "project", "none")
TEX_STYLES = ("psx", "pixel", "lowres")
STYLE_PIXELS = {"psx": 128, "pixel": 96, "lowres": 256}  # the worker's defaults (workers/texture_style/style.py)
STYLE_LABEL = {"psx": "PSX", "pixel": "pixel art", "lowres": "baixa resolução"}
EXPORT_FMTS = ("glb", "roblox", "godot", "fbx", "fbx_lod", "unreal", "obj", "gltf", "stl", "usdz", "ply")
FOLLOW = {"torso", "not_arms", "not_legs", "Head", "UpperTorso", "LowerTorso", "LeftUpperArm", "LeftLowerArm",
          "LeftHand", "RightUpperArm", "RightLowerArm", "RightHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
          "RightUpperLeg", "RightLowerLeg", "RightFoot", "Pelvis", "Spine", "Chest", "Neck", "Tail", "TailBase",
          "TailTip", "LeftWing", "RightWing", "BackLUpperLeg", "BackLLowerLeg", "BackLFoot", "BackRUpperLeg",
          "BackRLowerLeg", "BackRFoot", "FrontLUpperLeg", "FrontLLowerLeg", "FrontLFoot", "FrontRUpperLeg",
          "FrontRLowerLeg", "FrontRFoot"}


def rigged(job: dict) -> bool:
    """The model has a skeleton: built by this job, or kept from its source (style, cleanup)."""
    pipe = job.get("pipeline") or ""
    return pipe.endswith("+rig") or "+rig+" in pipe or pipe == "rig_existing" or bool((job.get("params") or {}).get("rigged"))


def clean_box(b) -> list[float] | None:
    try:
        v = [min(1.0, max(0.0, float(x))) for x in b]
    except (TypeError, ValueError):
        return None
    if len(v) != 4 or v[2] - v[0] < 0.005 or v[3] - v[1] < 0.005:
        return None
    return [round(x, 4) for x in v]


def clean_style(raw) -> dict | None:
    """A texture style request -> {"preset", optional "pixels"/"colors"/"dither"/"matte"}; None = no style."""
    if isinstance(raw, str):
        raw = {"preset": raw}
    if not isinstance(raw, dict) or raw.get("preset") in ("none", "", None) and not raw.get("pixels"):
        return None
    out: dict = {"preset": raw.get("preset") if raw.get("preset") in TEX_STYLES else "psx"}
    try:
        if raw.get("pixels") is not None:
            out["pixels"] = int(min(1024, max(16, int(raw["pixels"]))))
        if raw.get("colors") is not None:
            c = int(raw["colors"])
            out["colors"] = 0 if c <= 0 else int(min(256, max(2, c)))
    except (TypeError, ValueError):
        pass
    for k in ("dither", "matte"):
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    return out


def clean_regions(raw) -> list[dict]:
    out = []
    for r in (raw if isinstance(raw, list) else [])[:12]:
        if not isinstance(r, dict):
            continue
        box = clean_box(r.get("box"))
        follow = r.get("follow") if r.get("follow") in FOLLOW else "not_arms"
        if box:
            out.append({"box": box, "follow": follow})
    return out


def clean_guidance(raw, rig_types: tuple[str, ...]) -> dict:
    """What an agent that looked at the model says about its skeleton, in the schema of the vision AI's answer:
    {rig_type, notes, joints: {name: {u, uy?, v}}, wing_boxes: {L|R: {u, uy?, v}}, extra_regions: [{box, follow}]}
    (u/uy/v in 0..1 over the body map). Raises ValueError with what is wrong; returns {} for nothing."""
    if raw in (None, {}, ""):
        return {}
    if not isinstance(raw, dict):
        raise ValueError("guidance must be an object")
    out: dict = {}
    rt = raw.get("rig_type")
    if rt not in (None, ""):
        if rt not in rig_types or rt == "auto":
            raise ValueError(f"guidance.rig_type must be one of {', '.join(t for t in rig_types if t != 'auto')}")
        out["rig_type"] = rt
    if raw.get("notes"):
        out["notes"] = str(raw["notes"])[:140]

    def num(v, where: str) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{where} must be a number from 0 to 1") from None
        if not 0.0 <= f <= 1.0:
            raise ValueError(f"{where} must be from 0 to 1 (got {f})")
        return round(f, 4)

    joints = raw.get("joints")
    if joints not in (None, {}):
        if not isinstance(joints, dict) or len(joints) > 48:
            raise ValueError("guidance.joints must be an object with up to 48 joints")
        out["joints"] = {}
        for name, spec in joints.items():
            if not isinstance(spec, dict) or "u" not in spec or "v" not in spec:
                raise ValueError(f"guidance.joints.{name} needs u and v (and optionally uy)")
            j = {"u": num(spec["u"], f"joints.{name}.u"), "v": num(spec["v"], f"joints.{name}.v")}
            if spec.get("uy") is not None:
                j["uy"] = num(spec["uy"], f"joints.{name}.uy")
            out["joints"][str(name)[:32]] = j
    boxes = raw.get("wing_boxes")
    if boxes not in (None, {}):
        if not isinstance(boxes, dict):
            raise ValueError("guidance.wing_boxes must be an object with L and/or R")
        out["wing_boxes"] = {}
        for side in ("L", "R"):
            b = boxes.get(side)
            if b is None:
                continue
            if not isinstance(b, dict) or len(b.get("u") or []) != 2 or len(b.get("v") or []) != 2:
                raise ValueError(f"guidance.wing_boxes.{side} needs u:[a,b] and v:[a,b] (and optionally uy:[a,b])")
            out["wing_boxes"][side] = {k: [num(x, f"wing_boxes.{side}.{k}") for x in b[k]] for k in ("u", "uy", "v") if b.get(k)}
    regs = raw.get("extra_regions")
    if regs not in (None, []):
        if not isinstance(regs, list):
            raise ValueError("guidance.extra_regions must be a list of {box, follow}")
        out["extra_regions"] = []
        for r in regs[:8]:
            box = clean_box(r.get("box")) if isinstance(r, dict) else None
            if not box or r.get("follow") not in FOLLOW:
                raise ValueError("each guidance.extra_regions item needs box [x0,y0,x1,y1] in 0..1 and a valid follow")
            out["extra_regions"].append({"box": box, "follow": r["follow"]})
    return out


def plan(message: str, job: dict | None, hist: list[dict], settings: dict, images: list[tuple[str, bytes]],
         project: dict | None = None, region: list[float] | None = None) -> dict:
    """-> {"action", "params", "reply", "via": "ia" | "palavras-chave"}. `images`: (label, png) pairs:
    the reference picture, and for rigged models the body map and the pose pictures."""
    llm = ai.llm_config(settings)
    can_image = bool(ai.image_config(settings))
    if llm:
        try:
            out = _plan_llm(llm, message, job, hist, images, can_image, project, region)
            out["via"] = "ia"
            return out
        except ai.AIError as e:
            fallback = _plan_keywords(message, job, can_image, region)
            fallback["reply"] = f"(a IA falhou: {e}) " + fallback["reply"]
            fallback["via"] = "palavras-chave"
            return fallback
    out = _plan_keywords(message, job, can_image, region)
    out["via"] = "palavras-chave"
    return out


def creating_reply(job: dict) -> str:
    p = job.get("params") or {}
    bits = []
    if p.get("texture"):
        bits.append("textura")
    if rigged(job):
        bits.append("esqueleto com animações")
    extra = f" com {' e '.join(bits)}" if bits else ""
    n = len(p.get("refs") or [])
    src = (f": primeiro a IA de imagem redesenha {'a referência' if n == 1 else f'as {n} referências'} "
           "com a sua descrição numa vista de frente limpa, depois vira 3D") if n else ""
    return f"Criando o modelo{extra}{src}. Acompanhe aqui; quando ficar pronto, é só pedir as mudanças."


def _summary(job: dict | None, project: dict | None) -> str:
    proj = None
    if project:
        s = project.get("settings") or {}
        proj = {"nome": project.get("name"), "destino": s.get("target"), "estilo": s.get("style") or "",
                "esqueleto automático": s.get("rig"), "textura": s.get("texture_size"),
                "estilo da textura": s.get("texture_style") or "normal"}
    if not job:
        return json.dumps({"projeto": proj, "modelo selecionado": None}, ensure_ascii=False)
    p = job.get("params") or {}
    res = job.get("result") or {}
    m = res.get("metrics") or {}
    rig = next((s.get("data") or {} for s in res.get("stages", []) if s.get("worker") == "rig_blender"), None)
    if rig is None and rigged(job):
        rig = m  # kept from the source: its metrics carry the rig notes
    bits = {
        "projeto": proj,
        "título": job.get("title"),
        "status": job.get("status"),
        "tipo": p.get("preset") or "não informado",
        "descrição": p.get("description") or p.get("prompt") or "",
        "triângulos": m.get("tris"),
        "facetado": p.get("flat"),
        "com textura": bool(res.get("maps")),
        "com esqueleto": rigged(job),
        "estilo da textura": p.get("texture_style"),
        "motor": p.get("engine") or "hunyuan",
        "fidelidade à imagem (%)": ((m.get("reference") or {}).get("fidelity") or {}).get("score"),
    }
    if rig:
        bits["esqueleto"] = {
            "rig_type": rig.get("rig_type"),
            "ossos": rig.get("bones"),
            "detectou braços e pernas": rig.get("detected"),
            "visão": rig.get("vision_rig"),
            "notas": rig.get("notes"),
            "qualidade": rig.get("rig_quality"),
            "pedaços soltos presos ao corpo": rig.get("loose_pieces"),
            "regiões já corrigidas": p.get("regions") or [],
            "braços nas animações": rig.get("arm_lift"),
            "animações": m.get("animations"),
        }
    return json.dumps(bits, ensure_ascii=False)


def _sanitize_step(action: str, params: dict, job: dict | None, can_image: bool, region: list[float] | None) -> tuple[str, dict] | None:
    if action not in ACTIONS or action == "none":
        return None
    if action in ("edit_image", "create") and not can_image:
        return None
    if action not in ("create", "project") and job is None:
        return None
    p = dict(params or {}) if isinstance(params, dict) else {}
    if action == "create":
        from .projects import LOOKS

        vis = str(p.get("visual") or "").strip().lower()
        if vis in LOOKS:
            p["visual"] = vis
        else:
            p.pop("visual", None)
    elif action == "clean":
        p = {"box": clean_box(p.get("box")) if p.get("box") else region}
    elif action == "rig":
        p["regions"] = clean_regions(p.get("regions"))
        if region and not p["regions"]:
            p["regions"] = [{"box": region, "follow": "not_arms"}]
        rt = str(p.get("rig_type") or "").strip().lower()
        if rt in ("auto", "humanoid", "bird", "quadruped", "serpent"):
            p["rig_type"] = rt
        else:
            p.pop("rig_type", None)
        al = str(p.get("arm_lift") or "").strip().lower()
        if al in ("normal", "low"):
            p["arm_lift"] = al
        else:
            p.pop("arm_lift", None)
        for k in ("ai_rig", "rigid_islands", "animations"):
            if k in p and not isinstance(p[k], bool):
                p[k] = bool(p[k])
    elif action == "retexture":
        if p.get("focus_box"):
            box = clean_box(p.get("focus_box"))
            if box:
                p["focus_box"] = box
            else:
                p.pop("focus_box", None)
        if p.get("colors") not in ("original", "delit"):
            p.pop("colors", None)
        if p.get("strength") is not None:
            try:
                p["strength"] = round(min(1.0, max(0.3, float(p["strength"]))), 2)
            except (TypeError, ValueError):
                p.pop("strength", None)
    elif action == "reprocess":
        if p.get("target_tris") is not None:
            try:
                p["target_tris"] = max(200, min(500_000, int(p["target_tris"])))
            except (TypeError, ValueError):
                p.pop("target_tris", None)
        for k in ("flat", "silhouette_refine"):
            if k in p and not isinstance(p[k], bool):
                p[k] = bool(p[k])
    elif action == "stylize":
        if str(p.get("preset") or "").strip().lower() in ("none", ""):
            p = {"preset": "none"}
        else:
            p = clean_style(p) or {"preset": "psx"}
    elif action == "export":
        fmt = str(p.get("fmt") or "glb").strip().lower()
        p["fmt"] = fmt if fmt in EXPORT_FMTS else "glb"
    if action in ("variation", "quality") and p.get("engine") not in ("hunyuan", "pixal3d"):
        p.pop("engine", None)
    if action in ("variation", "quality") and p.get("candidates") is not None:
        try:
            p["candidates"] = max(1, min(8, int(p["candidates"])))
        except (TypeError, ValueError):
            p.pop("candidates", None)
    return action, p


def _plan_llm(llm: dict, message: str, job: dict | None, hist: list[dict], images: list[tuple[str, bytes]], can_image: bool,
              project: dict | None, region: list[float] | None) -> dict:
    convo = "\n".join(f"{h['role']}: {h['text']}" for h in hist[-12:] if h.get("text"))
    pics = [label for label, _ in images]
    user = (
        f"Contexto: {_summary(job, project)}\n"
        f"Gerador de imagem disponível: {'sim' if can_image else 'não'}\n"
        f"Imagens anexadas, nesta ordem: {', '.join(pics) or 'nenhuma'}\n"
        + (f"O usuário MARCOU esta região no mapa do corpo: {region}\n" if region else "")
        + f"Conversa até aqui:\n{convo or '(início)'}\n\n"
        f'Nova mensagem do usuário: "{message}"\n'
        'Responda {"action": "...", "params": {...}, "reply": "..."} OU {"steps": [{"action": "...", "params": {...}}], "reply": "..."}'
    )
    out = ai.llm_json(llm, SYSTEM, user, images=[b for _, b in images] or None, timeout=120)
    raw_steps = out.get("steps")
    steps: list[dict] = []
    if isinstance(raw_steps, list) and raw_steps:
        for item in raw_steps[:3]:
            if isinstance(item, dict):
                san = _sanitize_step(str(item.get("action") or ""), item.get("params") or {}, job, can_image, region)
                if san:
                    steps.append({"action": san[0], "params": san[1]})
    if not steps:
        raw_act = str(out.get("action") or "none")
        raw_par = out.get("params") if isinstance(out.get("params"), dict) else {}
        san = _sanitize_step(raw_act, raw_par, job, can_image, region)
        if san:
            steps.append({"action": san[0], "params": san[1]})
    action = steps[0]["action"] if steps else "none"
    params = steps[0]["params"] if steps else {}
    res = {"action": action, "params": params, "reply": str(out.get("reply") or "Certo.")[:800]}
    if len(steps) > 1:
        res["steps"] = steps
    return res


CLEAN_RX = r"peda[çc]o|solt[oa]s?\b|flutua|boiand|lasca|sobra|sujeir|bolinha|fragment|destro[çc]o|lixo"
CLEAN_REPLY = ("Vou apagar os pedaços soltos que flutuam longe do corpo. Textura, esqueleto e animações "
               "continuam iguais.")

KW = [  # (regex, action, params, reply)
    (r"sem (o )?estilo|tira (o )?(estilo|pixel)|volta.*(textura|cor(es)?) (normal|original)", "stylize", {"preset": "none"},
     "Vou tirar o estilo retrô e voltar à textura original."),
    (r"pixel ?art|8 ?bits?\b", "stylize", {"preset": "pixel"},
     "Vou deixar a textura em pixel art: pixels grandes e cores chapadas. Malha e animações continuam iguais."),
    (r"psx|ps1|playstation|low ?res|baixa resolu|pixelad|retr[oô]|menos cores", "stylize", {"preset": "psx"},
     "Vou dar cara de PSX à textura: pequena e pixelada, poucas cores com pontilhado e sem brilho. "
     "Malha e animações continuam iguais."),
    (r"estica|puxa|repuxa|deform|rasga|fiapo|trequinho|acess[oó]rio|cabelo.*(braço|anim)|bugad",
     "rig", {"animations": True, "arm_lift": "low"},
     "Vou refazer o esqueleto: pedaços soltos passam a se mover inteiros, nada que não é do braço segue o braço, "
     "e as animações levantam menos os braços."),
    (r"esquelet|rig\b|rigg|anima[çc]|ossos|andar|caminhar|correr|pular|golpe|soco", "rig", {"animations": True},
     "Vou criar o esqueleto e as animações de teste: andar, correr, pular, agachar, acenar, apontar, "
     "mexer a cabeça, dançar, golpes, cair e um teste de todas as articulações."),
    (r"renome|chama(r)? (ele|ela|isso) de|nome (dele|dela) (é|de)", "rename", {}, "Pronto, renomeei."),
    (r"baix(ar|a)|export|download", "export", {"fmt": "glb"}, "Aqui está o arquivo para baixar."),
    (r"low ?poly|menos pol[ií]gon|mais leve|leve|otimiz|simplific", "reprocess", {"target_tris": 5000},
     "Vou refazer a malha com ~5 mil triângulos e repintar a textura."),
    (r"mais pol[ií]gon|mais detalh|alta resolu|mais qualidade|mais defini", "quality", {"octree_resolution": 380},
     "Vou gerar a forma de novo em resolução maior (mais detalhe, demora mais)."),
    (r"facetad|flat|chapad", "reprocess", {"flat": True}, "Vou deixar o visual facetado (low poly)."),
    (r"outra vers|varia[çc]|de novo|tenta outra|outra forma|refaz", "variation", {},
     "Vou gerar outra versão com a mesma imagem."),
    (r"rosto|cara|face|olho|boca|express|fiel|parecid|igual|nitid|textura|cor(es)?\b|pintur", "retexture", {},
     "Vou refazer a textura dando prioridade ao que você pediu."),
    (r"adicion|coloc|tira|remov|troc|mud|chifre|asa|roupa|chap[eé]u|cabelo", "edit_image", {},
     "Vou editar a imagem de referência e refazer o modelo."),
]

HELP = ("Eu crio modelos a partir de texto ou imagem e mudo o que já existe: repinto a textura, edito o conteúdo "
        "(com gerador de imagem), faço outra versão, deixo mais leve ou mais detalhado, crio ou conserto o esqueleto "
        "(inclusive partes que esticam nas animações: marque a região no corpo), apago pedaços soltos, dou cara de PSX/pixel art à "
        "textura, renomeio e exporto. "
        "Com uma chave de IA em Ajustes eu entendo pedidos livres e olho as animações.")


def _plan_keywords(message: str, job: dict | None, can_image: bool, region: list[float] | None = None) -> dict:
    low = message.lower()
    if re.search(r"o que (voc[eê]|vc) (consegue|sabe|faz)|ajuda|como funciona", low):
        return {"action": "none", "params": {}, "reply": HELP}
    if job is None:
        if not can_image:
            return {"action": "none", "params": {}, "reply": (
                "Para criar a partir de texto eu preciso de um gerador de imagem (OpenAI ou Gemini) em Ajustes. "
                "Ou arraste uma imagem aqui que eu transformo em 3D.")}
        return {"action": "create", "params": {"prompt": message.strip()}, "reply": "Vou desenhar e modelar isso."}
    if re.search(CLEAN_RX, low):
        return {"action": "clean", "params": {"box": region}, "reply": CLEAN_REPLY if not region else (
            "Vou apagar os pedaços soltos dentro da área que você marcou. Textura, esqueleto e animações continuam iguais.")}
    if region:
        return {"action": "rig", "params": {"animations": True, "regions": [{"box": region, "follow": "not_arms"}]},
                "reply": "Vou refazer o esqueleto com a área que você marcou presa ao corpo, sem seguir os braços."}
    for rx, action, params, reply in KW:
        if re.search(rx, low):
            params = dict(params)
            if action == "retexture":
                params["description"] = message
            if action == "edit_image":
                if not can_image:
                    return {"action": "none", "params": {}, "reply": (
                        "Para mudar o conteúdo do modelo eu preciso editar a imagem, e para isso é preciso "
                        "configurar um gerador de imagem (OpenAI ou Gemini) em Ajustes. Sem isso, posso "
                        "refazer a textura, gerar outra versão, mudar os polígonos ou criar o esqueleto.")}
                params["instruction"] = message
            if action == "rename":
                m = re.search(r"(?:de|para|pra)\s+[\"“]?([^\"”]{2,60})[\"”]?\s*$", message.strip())
                if not m:
                    return {"action": "none", "params": {}, "reply": "Qual nome você quer? Ex.: \"renomeia para Vigia\"."}
                params["title"] = m.group(1).strip()
            if action == "export":
                if "unreal" in low:
                    params["fmt"] = "unreal"
                elif "unity" in low or "lod" in low:
                    params["fmt"] = "fbx_lod"
                else:
                    for fmt in ("roblox", "godot", "fbx", "obj", "stl", "usdz"):
                        if fmt in low:
                            params["fmt"] = fmt
            if action == "rig":
                if re.search(r"galinh|ave\b|p[aá]ssar|pato|coruja|pinguim|frango|asa", low):
                    params["rig_type"] = "bird"
                elif re.search(r"quadr[uú]ped|4 pata|quatro pata|cachorr|gato|lobo|caval", low):
                    params["rig_type"] = "quadruped"
                elif re.search(r"cobra|serpente|minhoc|engui|sem patas|rasteja", low):
                    params["rig_type"] = "serpent"
                elif re.search(r"human|r15|pessoa|bonec", low):
                    params["rig_type"] = "humanoid"
                if rigged(job) and "arm_lift" not in params:
                    reply = "Vou refazer o esqueleto do zero (juntas e pesos novos) e as animações de teste."
            if action == "reprocess" and "target_tris" not in params:
                params["target_tris"] = ((job.get("result") or {}).get("metrics") or {}).get("tris") or 20000
            if action == "reprocess" and "flat" not in params:
                params["flat"] = bool((job.get("params") or {}).get("flat"))
            m = re.search(r"(\d+)\s*(mil|k)?\s*(tri|pol)", low)
            if action == "reprocess" and m:
                params["target_tris"] = int(m.group(1)) * (1000 if m.group(2) else 1)
            if action == "stylize" and params.get("preset") != "none":
                cur = clean_style((job.get("params") or {}).get("texture_style"))
                if cur and re.search(r"mais|ainda|bem|muito|forte", low):  # already styled: go coarser
                    now = cur.get("pixels") or STYLE_PIXELS[cur["preset"]]
                    params = {**cur, "pixels": max(32, now // 2)}
                    reply = f"Vou pixelar mais: grade de {params['pixels']} px (antes {now})."
                elif cur and re.search(r"menos", low):
                    now = cur.get("pixels") or STYLE_PIXELS[cur["preset"]]
                    params = {**cur, "pixels": min(512, now * 2)}
                    reply = f"Vou suavizar: grade de {params['pixels']} px (antes {now})."
            return {"action": action, "params": params, "reply": reply}
    return {"action": "none", "params": {}, "reply": (
        "Não entendi o que mudar. Exemplos: \"deixa o rosto mais parecido com a imagem\", \"faz outra versão\", "
        "\"menos polígonos\", \"o cabelo estica quando ele levanta o braço\". Com uma chave de IA em Ajustes eu "
        "entendo pedidos livres.")}
