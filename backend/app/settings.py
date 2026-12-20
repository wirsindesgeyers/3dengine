"""User settings (storage/settings.json): AI keys, Blender path, creation defaults.

Workers read the same file through workers/_sdk/ai.py, which is stdlib-only and is
imported here too (no HTTP client dependency in the backend). Keys never leave this
machine except in the requests to the provider the user picked; GET masks them.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

from .config import STORAGE_DIR, WORKERS_DIR
from .core import pixal3d

if str(WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR))

from _sdk import ai  # noqa: E402
from _sdk.blender import find_blender  # noqa: E402

MASK = "••••"
KEY_PROVIDERS = ("gemini", "openai", "anthropic", "openai_compat")
LLM_PROVIDERS = ("none", "anthropic", "openai", "gemini", "openai_compat")
VISION_PROVIDERS = ("same", "none", "anthropic", "openai", "gemini", "openai_compat")
IMAGE_PROVIDERS = ("none", "openai", "gemini", "openai_compat")

DEFAULTS: dict = {
    "providers": {
        "gemini": {"api_key": "", "base_url": ""},
        "openai": {"api_key": "", "base_url": ""},
        "anthropic": {"api_key": "", "base_url": ""},
        "openai_compat": {"api_key": "", "base_url": ai.DEFAULT_BASE_URLS["openai_compat"]},
    },
    "llm": {"provider": "none", "api_key": "", "model": "", "base_url": ""},
    "vision": {"provider": "same", "api_key": "", "model": "", "base_url": ""},
    "image": {"provider": "none", "api_key": "", "model": "", "base_url": "", "use_llm_key": True,
              "quality": "medium"},  # OpenAI: low | medium | high (cost per image grows ~4x per step)
    "blender_path": "",
    "pixal3d_path": "",  # folder of the optional second engine (app/ + venv/, docs/PIXAL3D.md); "" = storage/pixal3d
    "pack": "",  # model pack (app/core/packs.py); "" = not chosen yet -> the tested "standard"
    "setup_done": False,  # first-run setup finished or skipped
    "defaults": {"quality": "standard", "texture": True, "rig": False, "preset": "", "fidelity": "high",
                 "project_style": ""},
}

_lock = threading.Lock()


def _path(storage: Path | None) -> Path:
    return ai.settings_path(storage or STORAGE_DIR)


def load(storage: Path | None = None) -> dict:
    raw = ai.load_settings(storage or STORAGE_DIR)
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in raw.items():
        if k == "providers" and isinstance(v, dict):
            for pk, pv in v.items():
                if pk in out["providers"] and isinstance(pv, dict):
                    out["providers"][pk].update(pv)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    # Auto-migrate keys stored in legacy llm/image sections into the provider vault
    for sec in ("llm", "vision", "image"):
        prov = out[sec].get("provider") or ""
        if prov in out["providers"]:
            if out[sec].get("api_key") and not out["providers"][prov].get("api_key"):
                out["providers"][prov]["api_key"] = out[sec]["api_key"]
            if out[sec].get("base_url") and not out["providers"][prov].get("base_url"):
                out["providers"][prov]["base_url"] = out[sec]["base_url"]
    return out


def _mask(key: str) -> str:
    return f"{MASK}{key[-4:]}" if key else ""


def _effective_key(s: dict, sec: str) -> str:
    prov = s[sec].get("provider") or ""
    if sec == "vision" and prov in ("same", ""):
        prov = s["llm"].get("provider") or ""
        return s["llm"].get("api_key") or (s["providers"].get(prov) or {}).get("api_key", "")
    return s[sec].get("api_key") or (s["providers"].get(prov) or {}).get("api_key", "")


def public(storage: Path | None = None) -> dict:
    """What the UI sees: keys masked, plus what is actually usable right now."""
    raw = load(storage)
    s = json.loads(json.dumps(raw))
    for pk, pv in s["providers"].items():
        key = pv.get("api_key", "")
        s["providers"][pk] = {**pv, "api_key": _mask(key), "has_key": bool(key)}
    for sec in ("llm", "vision", "image"):
        ekey = _effective_key(raw, sec)
        s[sec] = {**s[sec], "api_key": _mask(s[sec].get("api_key", "")), "has_key": bool(ekey)}
    blender = find_blender(s.get("blender_path") or None)
    s["status"] = {
        "llm": bool(ai.llm_config(raw)),
        "vision": bool(ai.vision_config(raw)),
        "image": bool(ai.image_config(raw)),
        "blender": blender,
        "pbr": pixal3d.pbr_status(s),
        "pixal3d": pixal3d.status(s),
    }
    s["catalog"] = {
        "key_providers": list(KEY_PROVIDERS),
        "llm_providers": list(LLM_PROVIDERS),
        "vision_providers": list(VISION_PROVIDERS),
        "image_providers": list(IMAGE_PROVIDERS),
        "llm_models": ai.LLM_DEFAULT_MODELS,
        "vision_models": ai.LLM_DEFAULT_MODELS,
        "image_models": ai.IMAGE_DEFAULT_MODELS,
        "base_urls": ai.DEFAULT_BASE_URLS,
    }
    return s


def update(patch: dict, storage: Path | None = None) -> dict:
    with _lock:
        cur = load(storage)
        if isinstance(patch.get("providers"), dict):
            for pk, pv in patch["providers"].items():
                if pk not in cur["providers"] or not isinstance(pv, dict):
                    continue
                for k, v in pv.items():
                    if k == "has_key":
                        continue
                    if k == "api_key" and isinstance(v, str) and v.startswith(MASK):
                        continue
                    cur["providers"][pk][k] = v.strip() if isinstance(v, str) else v
        for sec in ("llm", "vision", "image", "defaults"):
            if isinstance(patch.get(sec), dict):
                for k, v in patch[sec].items():
                    if k in ("has_key",):
                        continue
                    if k == "api_key" and isinstance(v, str) and v.startswith(MASK):
                        continue  # the masked value came back unchanged
                    cur[sec][k] = v.strip() if isinstance(v, str) else v
                if sec in ("llm", "vision", "image"):
                    prov = cur[sec].get("provider") or ""
                    if prov in cur["providers"] and patch[sec].get("api_key") and not str(patch[sec]["api_key"]).startswith(MASK):
                        cur["providers"][prov]["api_key"] = cur[sec]["api_key"]
                    if prov in cur["providers"] and patch[sec].get("base_url"):
                        cur["providers"][prov]["base_url"] = cur[sec]["base_url"]
        cur["defaults"]["project_style"] = str(cur["defaults"].get("project_style") or "")[:300]
        if "pack" in patch:
            from .core.packs import PACKS

            if patch["pack"] not in PACKS:
                raise ValueError(f"pacote deve ser um de {', '.join(PACKS)}")
            cur["pack"] = patch["pack"]
        if "setup_done" in patch:
            cur["setup_done"] = bool(patch["setup_done"])
        for key in ("blender_path", "pixal3d_path"):
            if key in patch:
                cur[key] = str(patch[key] or "").strip().strip('"')
        if cur["llm"].get("provider") not in LLM_PROVIDERS:
            raise ValueError("provedor de LLM inválido")
        if cur["vision"].get("provider") not in VISION_PROVIDERS:
            raise ValueError("provedor de visão inválido")
        if cur["image"].get("provider") not in IMAGE_PROVIDERS:
            raise ValueError("provedor de imagem inválido")
        if cur["image"].get("quality") not in ai.IMAGE_QUALITIES:
            raise ValueError("qualidade de imagem deve ser low, medium ou high")
        p = _path(storage)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    return public(storage)


def list_models(provider: str, storage: Path | None = None) -> dict:
    """List model IDs accessible with the saved key for `provider`."""
    if provider not in KEY_PROVIDERS:
        raise ValueError(f"provedor deve ser um de {', '.join(KEY_PROVIDERS)}")
    s = load(storage)
    cfg = ai.provider_config(s, provider)
    if not cfg:
        raise ValueError(f"salve a chave de API do provedor '{provider}' primeiro")
    ids = sorted(set(ai.model_ids(cfg)))
    img_hints = ("image", "banana", "imagen", "dall")
    util_hints = ("embedding", "embed-", "tts", "whisper", "moderation", "aqa", "veo", "transcribe", "realtime")
    image_models = [m for m in ids if any(h in m.lower() for h in img_hints)]
    text_models = [m for m in ids if m not in image_models and not any(u in m.lower() for u in util_hints)] or ids
    return {"provider": provider, "models": ids, "text_models": text_models, "image_models": image_models or ids}


def test(what: str, storage: Path | None = None, *, provider: str | None = None) -> dict:
    """Cheap round trip: a tiny LLM answer, or a provider's model list (no image is billed)."""
    s = load(storage)
    if what == "provider":
        if not provider or provider not in KEY_PROVIDERS:
            raise ValueError("informe um provedor válido")
        cfg = ai.provider_config(s, provider)
        if not cfg:
            return {"ok": False, "msg": "informe a chave de API primeiro"}
        ids = ai.model_ids(cfg)
        return {"ok": True, "msg": f"{provider}: chave aceita · {len(ids)} modelo(s) disponíveis", "models": ids[:50]}
    if what == "llm":
        cfg = ai.llm_config(s)
        if not cfg:
            return {"ok": False, "msg": "escolha um provedor e informe a chave"}
        txt = ai.llm_text(cfg, "Responda apenas com a palavra: ok", "teste de conexão", timeout=60)
        return {"ok": True, "msg": f"{cfg['provider']} · {cfg['model']} respondeu: {txt.strip()[:60]}"}
    if what == "vision":
        cfg = ai.vision_config(s)
        if not cfg:
            return {"ok": False, "msg": "escolha um provedor de visão (ou configure o assistente)"}
        txt = ai.llm_text(cfg, "Responda apenas com a palavra: ok", "teste de visão", timeout=60)
        return {"ok": True, "msg": f"{cfg['provider']} · {cfg['model']} respondeu: {txt.strip()[:60]}"}
    if what == "image":
        cfg = ai.image_config(s)
        if not cfg:
            return {"ok": False, "msg": "escolha um provedor de imagem e informe a chave"}
        ids = ai.model_ids(cfg)
        return model_check(cfg, ids)
    if what == "blender":
        b = find_blender(s.get("blender_path") or None)
        return {"ok": bool(b), "msg": b or "Blender não encontrado"}
    raise ValueError("teste desconhecido")


def model_check(cfg: dict, ids: list[str]) -> dict:
    """The key works; does the chosen model exist for it? A typo here only failed later, in the
    middle of a generation ("model not found"), so name it now and suggest the closest ids."""
    import difflib

    model = cfg["model"]
    if not ids or model in ids:
        return {"ok": True, "msg": f"{cfg['provider']}: chave aceita · modelo {model} disponível"}
    imagey = [i for i in ids if any(w in i for w in ("image", "banana", "imagen", "dall"))] or ids
    near = difflib.get_close_matches(model, imagey, n=3, cutoff=0.4) or imagey[:3]
    return {"ok": False, "msg": f"a chave funciona, mas o modelo \"{model}\" não existe para ela. "
                                f"Parecidos: {', '.join(near)}"}
