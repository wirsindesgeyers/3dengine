"""Optional cloud/local AI helpers: an LLM that answers in JSON and an image generator.

Stdlib only (urllib) so both the orchestrator and any worker env can import it.
Configured from storage/settings.json (see backend/app/settings.py):

    {"llm":   {"provider": "anthropic|openai|gemini|openai_compat|none", "api_key": "...", "model": "...", "base_url": "..."},
     "image": {"provider": "openai|gemini|openai_compat|none", "api_key": "", "model": "...", "base_url": "...", "use_llm_key": true}}

Nothing here runs unless the user configured a provider: the harness stays fully
offline by default.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from pathlib import Path

LLM_DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-2.5-flash",
    "openai_compat": "llama3.2-vision",
}
IMAGE_DEFAULT_MODELS = {
    "openai": "gpt-image-2",
    "gemini": "gemini-2.5-flash-image",
    "openai_compat": "gpt-image-1",
}
DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai_compat": "http://127.0.0.1:11434/v1",  # Ollama
}


class AIError(RuntimeError):
    """User-facing failure (bad key, quota, refusal, unreachable server...)."""


# ------------------------------------------------------------------ settings
def settings_path(storage_dir: str | Path | None = None) -> Path:
    base = Path(storage_dir or os.environ.get("HARNESS_STORAGE") or Path(__file__).resolve().parents[2] / "storage")
    return base / "settings.json"


def load_settings(storage_dir: str | Path | None = None) -> dict:
    p = settings_path(storage_dir)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _provider_entry(settings: dict, prov: str) -> dict:
    return dict((settings.get("providers") or {}).get(prov) or {})


def _resolve_key(settings: dict, sec: dict, prov: str) -> str:
    if sec.get("api_key"):
        return str(sec["api_key"])
    pkey = _provider_entry(settings, prov).get("api_key")
    if pkey:
        return str(pkey)
    if sec.get("use_llm_key", True):
        llm = settings.get("llm") or {}
        if llm.get("provider") == prov and llm.get("api_key"):
            return str(llm["api_key"])
    return ""


def _resolve_base_url(settings: dict, sec: dict, prov: str) -> str:
    url = sec.get("base_url") or _provider_entry(settings, prov).get("base_url") or DEFAULT_BASE_URLS.get(prov, "")
    return str(url).rstrip("/")


def llm_config(settings: dict) -> dict | None:
    c = dict(settings.get("llm") or {})
    prov = c.get("provider") or "none"
    if prov in ("none", ""):
        return None
    c["api_key"] = _resolve_key(settings, c, prov)
    if prov != "openai_compat" and not c["api_key"]:
        return None
    c["model"] = c.get("model") or LLM_DEFAULT_MODELS.get(prov, "")
    c["base_url"] = _resolve_base_url(settings, c, prov)
    return c


def vision_config(settings: dict) -> dict | None:
    """Multimodal vision model (rigging, inspection). Uses dedicated `vision` role or falls back to `llm`."""
    v = dict(settings.get("vision") or {})
    prov = v.get("provider") or "same"
    if prov == "none":
        return None
    if prov in ("same", ""):
        return llm_config(settings)
    v["api_key"] = _resolve_key(settings, v, prov)
    if prov != "openai_compat" and not v["api_key"]:
        return None
    v["model"] = v.get("model") or LLM_DEFAULT_MODELS.get(prov, "")
    v["base_url"] = _resolve_base_url(settings, v, prov)
    return v


def image_config(settings: dict) -> dict | None:
    c = dict(settings.get("image") or {})
    prov = c.get("provider") or "none"
    if prov in ("none", ""):
        return None
    c["api_key"] = _resolve_key(settings, c, prov)
    if prov != "openai_compat" and not c["api_key"]:
        return None
    c["model"] = c.get("model") or IMAGE_DEFAULT_MODELS.get(prov, "")
    c["base_url"] = _resolve_base_url(settings, c, prov)
    return c


def provider_config(settings: dict, prov: str) -> dict | None:
    """Config to query models/health for a saved provider key without tying it to a single role."""
    if not prov or prov == "none":
        return None
    c = _provider_entry(settings, prov)
    key = _resolve_key(settings, c, prov)
    if prov != "openai_compat" and not key:
        return None
    return {
        "provider": prov,
        "api_key": key,
        "model": LLM_DEFAULT_MODELS.get(prov, ""),
        "base_url": _resolve_base_url(settings, c, prov),
    }


# ------------------------------------------------------------------ HTTP
def _post(url: str, body: dict | bytes, headers: dict, timeout: float, content_type: str = "application/json") -> dict:
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": content_type, **headers})
    return _send(req, url, timeout)


def _get(url: str, headers: dict, timeout: float) -> dict:
    return _send(urllib.request.Request(url, method="GET", headers=headers), url, timeout)


def _send(req: urllib.request.Request, url: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:600]
        try:
            j = json.loads(detail)
            detail = (j.get("error") or {}).get("message") or j.get("message") or detail
        except ValueError:
            pass
        human = {401: "chave de API inválida", 403: "acesso negado pela API", 404: "modelo ou endpoint não encontrado",
                 429: "limite de uso/cota da API atingido"}.get(e.code, f"erro HTTP {e.code}")
        raise AIError(f"{human}: {detail}") from None
    except urllib.error.URLError as e:
        raise AIError(f"não consegui falar com {url.split('/')[2]}: {e.reason}") from None
    except TimeoutError:
        raise AIError("a API demorou demais para responder") from None


def _png_b64(img: bytes) -> tuple[str, str]:
    mime = "image/jpeg" if img[:3] == b"\xff\xd8\xff" else "image/webp" if img[8:12] == b"WEBP" else "image/png"
    return mime, base64.b64encode(img).decode("ascii")


# ------------------------------------------------------------------ LLM
def llm_text(cfg: dict, system: str, user: str, images: list[bytes] | None = None, timeout: float = 120, json_mode: bool = False) -> str:
    prov = cfg["provider"]
    images = images or []
    if prov == "anthropic":
        content = [{"type": "image", "source": {"type": "base64", "media_type": m, "data": d}} for m, d in map(_png_b64, images)]
        content.append({"type": "text", "text": user})
        body = {
            "model": cfg["model"],
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": "low"},  # short structured answers: keep it snappy
        }
        headers = {"x-api-key": cfg["api_key"], "anthropic-version": "2026-10-21"}
        if cfg["model"].startswith(("claude-opus-5", "claude-fable-5", "claude-sonnet-5-5")):
            body["fallbacks"] = "default"  # server-side fallback if a safety classifier declines
            headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
        r = _post(cfg["base_url"] + "/v1/messages", body, headers, timeout)
        if r.get("stop_reason") == "refusal":
            raise AIError("o modelo recusou o pedido")
        return "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    if prov in ("openai", "openai_compat"):
        content: list = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for m, d in map(_png_b64, images)]
        body = {"model": cfg["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
        try:
            r = _post(cfg["base_url"] + "/chat/completions", body, headers, timeout)
        except AIError:
            # Local OpenAI-compatible servers (older LM Studio, llama.cpp, some Ollama models) often
            # reject `response_format={"type": "json_object"}` with HTTP 400; retry plain prompt once.
            if prov == "openai_compat" and body.pop("response_format", None) is not None:
                r = _post(cfg["base_url"] + "/chat/completions", body, headers, timeout)
            else:
                raise
        return ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if prov == "gemini":
        parts = [{"inline_data": {"mime_type": m, "data": d}} for m, d in map(_png_b64, images)] + [{"text": user}]
        body = {"system_instruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": parts}]}
        if json_mode:
            body["generationConfig"] = {"responseMimeType": "application/json"}
        r = _post(f"{cfg['base_url']}/models/{cfg['model']}:generateContent", body, {"x-goog-api-key": cfg["api_key"]}, timeout)
        cands = r.get("candidates") or []
        if not cands:
            raise AIError(f"o Gemini não respondeu ({(r.get('promptFeedback') or {}).get('blockReason', 'sem candidatos')})")
        return "".join(p.get("text", "") for p in (cands[0].get("content") or {}).get("parts", []))
    raise AIError(f"provedor de LLM desconhecido: {prov}")


def llm_json(cfg: dict, system: str, user: str, images: list[bytes] | None = None, timeout: float = 120) -> dict:
    text = llm_text(cfg, system + "\n\nResponda SOMENTE com um objeto JSON válido, sem texto fora dele.", user, images, timeout, json_mode=True)
    return parse_json(text)


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        raise AIError("a IA não devolveu JSON")
    snippet = text[i : j + 1]
    try:
        return json.loads(snippet)
    except ValueError as e:
        # Small/local models occasionally emit trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
        try:
            return json.loads(cleaned)
        except ValueError:
            raise AIError(f"JSON inválido da IA: {e}") from None


# ------------------------------------------------------------------ images
def model_ids(cfg: dict, timeout: float = 30) -> list[str]:
    """Validates a key without generating anything: ids of the models the key can see."""
    prov = cfg["provider"]
    if prov == "gemini":
        r = _get(f"{cfg['base_url']}/models?pageSize=1000", {"x-goog-api-key": cfg["api_key"]}, timeout)
        return [str(m.get("name", "")).split("/")[-1] for m in r.get("models") or []]
    if prov == "anthropic":
        r = _get(cfg["base_url"] + "/v1/models", {"x-api-key": cfg["api_key"], "anthropic-version": "2026-10-21"}, timeout)
        return [str(m.get("id", "")) for m in r.get("data") or []]
    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
    r = _get(cfg["base_url"] + "/models", headers, timeout)
    return [str(m.get("id", "")) for m in r.get("data") or []]


def _close_model_retry(cfg: dict, call):
    """Run `call(cfg)`; if the API says the model does not exist and the key sees one whose name
    is almost identical (a typo or a cut-off paste: "gemini-x-2." for "gemini-x-2.1"), use that one.
    The id actually used goes to cfg["model_used"] so the caller can tell the user."""
    import difflib

    try:
        return call(cfg)
    except AIError as e:
        if not str(e).startswith("modelo ou endpoint não encontrado"):
            raise
        try:
            ids = model_ids(cfg)
        except AIError:
            raise e from None
        near = difflib.get_close_matches(cfg["model"], ids, n=1, cutoff=0.9)
        if not near or near[0] == cfg["model"]:
            raise
        cfg["model_used"] = near[0]
        return call({**cfg, "model": near[0]})


def generate_image(cfg: dict, prompt: str, timeout: float = 240) -> bytes:
    return _close_model_retry(cfg, lambda c: _generate_image(c, prompt, timeout))


def edit_image(cfg: dict, image: bytes | list[bytes], instruction: str, timeout: float = 240, size: str = "1024x1024") -> bytes:
    """An image from one or more input pictures and an instruction (edit, or draw from references)."""
    images = [image] if isinstance(image, bytes) else list(image)
    return _close_model_retry(cfg, lambda c: _edit_image(c, images, instruction, timeout, size))


def _generate_image(cfg: dict, prompt: str, timeout: float = 240) -> bytes:
    prov = cfg["provider"]
    if prov in ("openai", "openai_compat"):
        body = {"model": cfg["model"], "prompt": prompt, "size": "1024x1024", "n": 1}
        if prov == "openai":
            body["quality"] = _openai_quality(cfg)
        headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
        r = _post(cfg["base_url"] + "/images/generations", body, headers, timeout)
        return _image_from_openai(r, timeout)
    if prov == "gemini":
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
        r = _post(f"{cfg['base_url']}/models/{cfg['model']}:generateContent", body, {"x-goog-api-key": cfg["api_key"]}, timeout)
        return _image_from_gemini(r)
    raise AIError(f"provedor de imagem desconhecido: {prov}")


def _edit_image(cfg: dict, images: list[bytes], instruction: str, timeout: float = 240, size: str = "1024x1024") -> bytes:
    prov = cfg["provider"]
    if prov in ("openai", "openai_compat"):
        boundary = uuid.uuid4().hex
        parts = []
        img_size = size if (prov == "openai" and not str(cfg.get("model", "")).startswith("dall-e")) else "1024x1024"
        fields = [("model", cfg["model"]), ("prompt", instruction), ("size", img_size)]
        if prov == "openai":
            fields.append(("quality", _openai_quality(cfg)))
        for k, v in fields:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        field = "image" if len(images) == 1 else "image[]"  # several pictures: the array form
        for n, image in enumerate(images):
            mime, _ = _png_b64(image)
            ext = mime.split("/")[1]
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="ref{n}.{ext}"\r\n'
                         f'Content-Type: {mime}\r\n\r\n'.encode() + image + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
        r = _post(cfg["base_url"] + "/images/edits", b"".join(parts), headers, timeout, content_type=f"multipart/form-data; boundary={boundary}")
        return _image_from_openai(r, timeout)
    if prov == "gemini":
        inline = []
        for image in images:
            mime, data = _png_b64(image)
            inline.append({"inline_data": {"mime_type": mime, "data": data}})
        body = {
            "contents": [{"parts": [*inline, {"text": instruction}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
        }
        r = _post(f"{cfg['base_url']}/models/{cfg['model']}:generateContent", body, {"x-goog-api-key": cfg["api_key"]}, timeout)
        return _image_from_gemini(r)
    raise AIError(f"provedor de imagem desconhecido: {prov}")


IMAGE_QUALITIES = ("low", "medium", "high")


def _openai_quality(cfg: dict) -> str:
    """OpenAI bills images by quality: without it gpt-image-1 picks "auto" (often high, ~4x medium).
    Medium keeps printed text legible at a fraction of the cost; dall-e models have no such field."""
    q = str(cfg.get("quality") or "medium")
    if str(cfg.get("model", "")).startswith("dall-e"):
        return "standard" if q != "high" else "hd"
    return q if q in IMAGE_QUALITIES else "medium"


def _image_from_openai(r: dict, timeout: float) -> bytes:
    item = (r.get("data") or [{}])[0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=timeout) as resp:
            return resp.read()
    raise AIError("a API de imagem não devolveu imagem")


def _image_from_gemini(r: dict) -> bytes:
    for c in r.get("candidates") or []:
        for part in (c.get("content") or {}).get("parts", []):
            blob = part.get("inline_data") or part.get("inlineData")
            if blob and blob.get("data"):
                return base64.b64decode(blob["data"])
    raise AIError("o Gemini não devolveu imagem (o modelo escolhido gera imagens?)")


# ------------------------------------------------------------------ prompts
OBJECT_PROMPT_SUFFIX = (
    "Single subject, full body, centered, straight front view facing the camera (a 3/4 view from "
    "slightly above for flat things lying down), neutral pose, plain pure white background, soft even "
    "studio lighting, no cast shadows, no text, no frame, entire object visible with margin around it. "
    # the picture becomes the texture: a glint or a reflection would be painted on as a white smear
    "Diffuse, low-gloss look: glass, chrome, metal and glossy plastic show their own color with no "
    "glare, bright specular highlights or mirrored reflections. "
    # what a small image-to-3D model cannot build: it fuses or drops thin parts and melts clutter
    "Solid, chunky, clearly readable silhouette: no thin dangling wires, cords, cables, strings or "
    "chains, no loose hair strands, thin parts drawn with visible thickness, no tiny loose items."
)


# geometric look: the picture becomes a hard-surface shape, then each side is painted on its own
GEOMETRIC_PROMPT_SUFFIX = (
    "Single subject, entire object visible with margin around it, three-quarter view from slightly above "
    "showing its front, one side and the top, plain pure white background, soft even studio lighting, no cast "
    "shadows, no text outside the object, no frame. Simplified into a clean hard-surface game asset made of a few "
    "large flat faces and crisp straight edges: boxy, chunky forms, no rounded blobs, no thin parts sticking out. "
    "Small details (buttons, keys, labels, text, vents, panel lines) are printed flat on the faces instead of "
    "protruding. Diffuse, low-gloss look with no glare or reflections."
)

KEEP_OWN_STYLE = "keep the idea's own style"


def image_prompt_for_3d(cfg_llm: dict | None, idea: str, style: str = "", suffix: str = OBJECT_PROMPT_SUFFIX) -> str:
    """Turn a short idea (any language) into a text-to-image prompt that suits image-to-3D."""
    base = f"{idea.strip()}. {style.strip() + '. ' if style else ''}{suffix}"
    if not cfg_llm:
        return base
    try:
        out = llm_json(
            cfg_llm,
            "You write prompts for a text-to-image model whose output will be converted to a 3D model by a "
            "SMALL image-to-3D model. The image must show ONE subject, whole, in a straight front view on a "
            "plain white background, with even lighting and clear silhouette. Keep the user's intent, characters "
            "and colors. That 3D model fails on thin and cluttered things, so adapt the subject:\n"
            "- leave out thin hanging parts (a pendant lamp's cord or chain, cables, strings, wires): show only "
            "the solid part, e.g. the lamp shade with a short stub;\n"
            "- give thin parts real thickness (blades, handles, legs, paper, cloth, straps);\n"
            "- a group, set or 'clutter' becomes ONE main object, or a few large items touching as one compact "
            "piece; never many small loose items;\n"
            "- flat things lying down (a tray, a book, a rug) are seen in 3/4 from slightly above.\n"
            "English prompt.",
            f'Idea: "{idea}"\nStyle: "{style or KEEP_OWN_STYLE}"\n'
            'Return {"prompt": "...", "title": "short title in Brazilian Portuguese (max 5 words)"}',
            timeout=60,
        )
        p = str(out.get("prompt") or "").strip()
        return f"{p} {suffix}" if p else base
    except AIError:
        return base


# ------------------------------------------------------------------ texture planning
PLAN_SYSTEM = (
    "Você ajuda um sistema que transforma UMA imagem em um modelo 3D texturizado. A textura vem de "
    "duas fontes: uma projeção nítida da própria imagem na frente do modelo e um gerador por IA que "
    "inventa o resto. Uma 'região de foco' recebe muito mais resolução de textura. Leia o pedido do "
    "usuário e a imagem e decida:\n"
    "- focus_box: [x0, y0, x1, y1] em coordenadas normalizadas 0..1 da imagem (origem no canto superior "
    "esquerdo) da parte que o usuário quer mais fiel/nítida (ex.: o rosto). Se o pedido não fala de uma "
    "parte específica mas a imagem é um personagem/criatura, use a cabeça/rosto. Se for um objeto sem "
    "parte importante, null. A caixa deve abranger a parte inteira com pouca folga.\n"
    "- colors: 'original' para manter as cores e sombras desenhadas (desenhos, pinturas, estilo cartoon, "
    "ou quando o usuário pede fidelidade) ou 'delit' para remover a iluminação (fotos reais com luz forte).\n"
    "- strength: 0.5 a 1.0, o quanto a imagem manda na frente do modelo (1.0 = máximo de fidelidade).\n"
    "- note: uma frase curta em português do Brasil explicando o que você fez."
)


def plan_texture(cfg_llm: dict, image: bytes, description: str, preset: str = "") -> dict:
    """LLM (vision) reads the user's description + image and returns texture-worker params."""
    out = llm_json(
        cfg_llm,
        PLAN_SYSTEM,
        f'Pedido do usuário: "{description or "(nenhum)"}"\nTipo escolhido: "{preset or "não informado"}"\n'
        'Responda {"focus_box": [x0,y0,x1,y1] ou null, "colors": "original"|"delit", "strength": número, "note": "..."}',
        images=[image],
        timeout=90,
    )
    plan: dict = {"note": str(out.get("note") or "")[:300]}
    box = out.get("focus_box")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
            if max(x0, x1) <= 1.0 and x1 - x0 > 0.01 and y1 - y0 > 0.01:
                plan["focus_box"] = [x0, y0, x1, y1]
        except (TypeError, ValueError):
            pass
    if out.get("colors") in ("original", "delit"):
        plan["colors"] = out["colors"]
    try:
        plan["strength"] = min(1.0, max(0.3, float(out.get("strength", 1.0))))
    except (TypeError, ValueError):
        pass
    return plan
