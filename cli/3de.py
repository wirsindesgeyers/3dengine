"""3de: drive the local 3dengine server from a terminal (and from Claude Code).

Only the Python standard library, so it runs from any folder with any Python 3.10+.
The server must be running (`3de up` starts it); set ENGINE3D_URL to use another address.

    3de status                         server, queue, what is running, AI settings
    3de setup [--pack lite|standard|high] [--download]
                                       machine checks and the model pack (downloads what is missing)
    3de projects                       list projects
    3de project-new "Nome" --target roblox --visual geometrico
    3de project-update <proj> --visual geometrico --rig
    3de create --ref a.png --ref <url> --prompt "golem de pedra musgoso" -p <projeto>
                                       reference pictures + text: the image AI redraws them as a clean
                                       front view, then 3D (the default way to create)
    3de create --visual geometrico --prompt "retro arcade cabinet" -p <projeto>
                                       hard-surface objects: planar shape + per-face AI painting (no diffusion blur)
    3de create foto.png -p <projeto>   the picture itself becomes the model (already a clean cut-out)
    3de create --prompt "..." --text-only   only text (weak with small local 3D models)
    3de wait <job>                     follow a job until it ends
    3de job <job>                      details of one model
    3de jobs [-p <projeto>]            recent models
    3de look <job> [--out pasta]       save the pictures of a model: a render of the 3D in 4 views,
                                       a face close-up (characters), the base picture, references, rig poses
    3de variation <job> --count 3 --no-rig --wait
                                       several seeds from the same picture, renders saved to pick from
    3de compare <job> <job> [...]      save the 4-view renders of several models side by side to choose
    3de clean / retexture / edit / rig / stylize / reprocess / quality / variation <job>
                                       direct structured edits (no LLM chat indirection)
    3de chat <job> "deixa o braço mais grosso"   ask the app's AI to change a model
    3de get <job> --fmt roblox --out pasta       download the model
    3de fetch <url> [--out pasta]      download a picture from the web (inspiration/reference)
    3de mcp-config                     print MCP server config for Claude/Cursor/Codex/etc.
    3de install-skill                  install/update the agent skill set (cli/SKILL.md + cli/skills/*) in ~/.claude/skills
    3de cancel <job> / 3de delete <job> --yes

Add --json to any command to get the raw server answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("ENGINE3D_URL", "http://127.0.0.1:8000").rstrip("/")
UA = "3de-cli/1.0"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MESH_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx"}
FORMATS = ("glb", "gltf", "obj", "fbx", "stl", "ply", "usdz", "roblox", "godot", "fbx_lod", "unreal")
TARGETS = ("roblox", "godot", "unity", "unreal", "print3d", "free")
TEX_STYLES = ("none", "psx", "pixel", "lowres")
KINDS = ("character", "creature", "object", "lowpoly", "roblox", "print3d")
RIG_TYPES = ("auto", "humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid")
MAX_FETCH_MB = 25
ENGINES = ("auto", "hunyuan", "pixal3d")
POSES = ("auto", "tpose", "apose", "keep")
ENGINE_HELP = ("motor 3D: auto (padrão híbrido Hunyuan3D-2 + TRELLIS.2 PBR quando instalado; senão Pixal3D em personagem/criatura), "
               "hunyuan (híbrido PBR / padrão), pixal3d (opcional manual: forma+cor juntas em 3D)")
DETAIL = {"normal": 256, "medio": 320, "alto": 380}  # octree resolution of the shape model
# one visual choice sets texture, retro style, weight, faceting and shape detail together
# (mirrors backend/app/projects.py LOOKS)
LOOKS = {
    "realista": {"texture_size": 2048, "texture_style": "", "target_tris": 20000, "flat": False, "octree_resolution": 380, "candidates": 1},
    "jogo": {"texture_size": 1024, "texture_style": "", "target_tris": 10000, "flat": False, "octree_resolution": 256, "candidates": 1},
    "psx": {"texture_size": 1024, "texture_style": "psx", "target_tris": 3000, "flat": False, "octree_resolution": 256, "candidates": 1},
    "lowpoly": {"texture_size": 1024, "texture_style": "", "target_tris": 3000, "flat": True, "octree_resolution": 256, "candidates": 1},
    "geometrico": {"texture_size": 1024, "texture_style": "", "target_tris": 2000, "flat": True, "octree_resolution": 256,
                   "paint": "faces", "candidates": 3},
    "pixel": {"texture_size": 1024, "texture_style": "pixel", "target_tris": 3000, "flat": False, "octree_resolution": 256, "candidates": 1},
    "forma": {"texture_size": 0, "texture_style": "", "target_tris": 0, "flat": False, "octree_resolution": 380, "candidates": 1},
}

if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252: keep the accents
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class CliError(Exception):
    pass


# ---------------------------------------------------------------------------- HTTP
def request(method: str, path: str, body: bytes | None = None, ctype: str | None = None, timeout: float = 120):
    headers = {"User-Agent": UA, "Accept": "application/json"}
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(BASE + path, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(), r.headers
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            detail = json.loads(raw).get("detail")
        except Exception:
            detail = raw[:300].decode("utf-8", "replace")
        raise CliError(f"servidor respondeu {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise CliError(f"não achei o servidor em {BASE} ({e.reason}). Rode `3de up` para iniciar.") from None


def api(method: str, path: str, payload: dict | None = None, timeout: float = 120):
    body = json.dumps(payload).encode() if payload is not None else None
    raw, _ = request(method, path, body, "application/json" if body is not None else None, timeout)
    return json.loads(raw) if raw else None


def multipart(fields: dict, files: list[tuple[str, Path]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        if v is None or v == "":
            continue
        v = ("true" if v else "false") if isinstance(v, bool) else str(v)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for field, file in files:
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{file.name}"\r\n'
                     f"Content-Type: {mime}\r\n\r\n".encode() + file.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def download(url: str, dest: Path, timeout: float = 600) -> Path:
    """GET a server path (or an absolute URL) into dest; a directory dest keeps the server's file name."""
    full = url if url.startswith("http") else BASE + url
    req = urllib.request.Request(full, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if dest.is_dir():
                m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', r.headers.get("Content-Disposition") or "")
                name = urllib.parse.unquote(m.group(1)) if m else Path(urllib.parse.urlparse(full).path).name
                dest = dest / safe_name(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except Exception:
            detail = e.reason
        raise CliError(f"falhou ao baixar ({e.code}): {detail}") from None
    except urllib.error.URLError as e:
        raise CliError(f"falhou ao baixar {full}: {e.reason}") from None
    return dest


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "arquivo"


# ---------------------------------------------------------------------------- helpers
def out(args, data, text: str) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else text)


def project_of(ref: str | None) -> dict:
    """A project by id or (part of its) name; the most recently used one when ref is None."""
    projects = api("GET", "/api/projects") or []
    if not projects:
        raise CliError("não há projetos. Crie um com `3de project-new \"Nome\" --target roblox`.")
    if not ref:
        return max(projects, key=lambda p: p.get("updated_at") or 0)
    for p in projects:
        if p["id"] == ref:
            return p
    hits = [p for p in projects if ref.lower() in p["name"].lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(f'{p["name"]} ({p["id"]})' for p in (hits or projects))
    raise CliError(f'{"mais de um" if hits else "nenhum"} projeto bate com "{ref}": {names}')


def create_params(settings: dict) -> dict:
    """Project settings -> creation options (mirrors backend/app/projects.py create_params)."""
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
        "paint": settings.get("paint") or None,
        "candidates": int(settings.get("candidates") or 1),
        "silhouette_refine": bool(settings.get("silhouette_refine", True)),
    }


def ago(ts: float | None) -> str:
    if not ts:
        return ""
    s = time.time() - ts
    return f"{int(s)}s" if s < 90 else f"{int(s / 60)}min" if s < 5400 else f"{s / 3600:.0f}h" if s < 172800 else f"{s / 86400:.0f}d"


def progress_text(job: dict) -> str:
    p = job.get("progress") or {}
    if job["status"] != "running" or not p:
        return job["status"]
    msg = f' — {p["msg"]}' if p.get("msg") else ""
    return f'{round(p.get("overall") or 0)}% · etapa {p.get("stage_index", 0) + 1}/{p.get("stage_count", "?")} {p.get("stage_label") or p.get("label") or ""}{msg}'


def job_line(j: dict) -> str:
    return f'{j["id"]}  {progress_text(j):<10}  {(j.get("title") or j.get("input_name") or "")[:60]}  ({ago(j.get("created_at"))})'


def code_fingerprint() -> str:
    """Hash of the backend source on disk (mirrors backend/app/config.py): the running server reports
    the one it started with."""
    digest = hashlib.sha1()
    root = ROOT / "backend" / "app"
    for f in sorted(root.rglob("*.py")):
        digest.update(f.relative_to(root).as_posix().encode())
        digest.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def paid_ai(job: dict) -> list[str]:
    """What this job asked an external (paid) AI for (mirrors _paid_ai in backend/app/mcp_server.py)."""
    spent: list[str] = []
    for s in (job.get("result") or {}).get("stages") or []:
        worker, data = s.get("worker"), s.get("data") or {}
        if worker == "ai_image" and s.get("outcome", "ok") == "ok":
            spent.append("IA de imagem: desenhou ou editou a imagem base")
        elif worker == "texture_faces" and data.get("ai_calls"):
            spent.append(f"IA de imagem: {data['ai_calls']} chamada(s) pintando lados")
        elif worker == "texture_hy3d" and (data.get("reference") or {}).get("back"):
            spent.append("IA de imagem: desenhou as costas")
        elif worker == "rig_blender" and (data.get("vision_calls") or data.get("vision_rig")):
            spent.append("IA de visão: refinou o esqueleto")
    return spent


def job_summary(j: dict) -> str:
    lines = [f'{j["id"]}  {j.get("title") or ""}', f"  estado: {progress_text(j)}", f'  pipeline: {j.get("pipeline")}']
    if j.get("project_id"):
        lines.append(f'  projeto: {j["project_id"]}')
    p = j.get("params") or {}
    if p.get("engine") == "pixal3d":
        lines.append("  motor: Pixal3D")
    if p.get("parent_job") or p.get("source_job"):
        lines.append(f'  veio de: {p.get("parent_job") or p.get("source_job")}')
    if j.get("error"):
        lines.append(f'  erro: {j["error"]}')
    r = j.get("result") or {}
    m = r.get("metrics") or {}
    if m:
        dims = m.get("dimensions_m")
        lines.append(f'  malha: {m.get("tris", "?")} triângulos'
                     + (f', {dims[0]:.2f} × {dims[1]:.2f} × {dims[2]:.2f} m' if dims else "")
                     + (f', textura {m["texture_size"]} px' if m.get("texture_size") else ", sem textura")
                     + (f', estilo {m["texture_style"]}' if m.get("texture_style") else ""))
        clips = [c["name"] for c in m.get("clips") or []] or m.get("animations") or []
        if m.get("shape_selection") and (m["shape_selection"].get("candidates") or 1) > 1:
            sel = m["shape_selection"]
            lines.append(f'  seleção forma: melhor de {sel["candidates"]} (seed {sel["selected_seed"]}, score {sel.get("best_score")})')
        if isinstance(m.get("silhouette"), dict) and m["silhouette"].get("applied"):
            sil = m["silhouette"]
            lines.append(f'  silhueta: IoU {sil.get("iou_before")} → {sil.get("iou_after")} ({sil.get("azim")}°/{sil.get("elev")}°)')
        if m.get("bones"):
            lines.append(f'  esqueleto: {m["bones"]} ossos; animações: {", ".join(clips)}')
        for n in m.get("notes") or []:
            lines.append(f"  nota: {n}")
    if paid_ai(j):
        lines.append(f'  IA paga usada: {"; ".join(paid_ai(j))}')
    if r.get("model_url"):
        lines.append(f'  modelo: {BASE}{r["model_url"]}')
    if j.get("status") == "done":
        lines.append(f'  baixar: 3de get {j["id"]} --fmt glb|roblox|godot|fbx_lod|stl --out <pasta>')
    return "\n".join(lines)


def wait_job(job_id: str, timeout: float, quiet: bool = False) -> dict:
    """Polls until the job ends; progress changes go to stderr."""
    t0, last = time.time(), ""
    while True:
        j = api("GET", f"/api/jobs/{job_id}")
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        text = progress_text(j)
        if text != last and not quiet:
            print(f"  [{int(time.time() - t0):>4}s] {text}", file=sys.stderr, flush=True)
            last = text
        if time.time() - t0 > timeout:
            raise CliError(f"tempo esgotado ({int(timeout)}s); o job {job_id} continua: `3de wait {job_id}`")
        time.sleep(2)


def finish(args, job: dict) -> int:
    if getattr(args, "wait", False):
        job = wait_job(job["id"], args.timeout)
        out(args, job, job_summary(job))
        return 0 if job["status"] == "done" else 1
    out(args, job, f'{job_summary(job)}\n  acompanhe: 3de wait {job["id"]}')
    return 0


def fetch_image(url: str, dest_dir: Path) -> Path:
    """Downloads one picture from the web, checking that it really is an image and not too big."""
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise CliError("só baixo endereços http(s)")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (3de-cli)", "Accept": "image/*"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            data = r.read(MAX_FETCH_MB * 1024 * 1024 + 1)
    except urllib.error.HTTPError as e:
        raise CliError(f"o site respondeu {e.code} ao baixar a imagem") from None
    except urllib.error.URLError as e:
        raise CliError(f"não consegui baixar a imagem: {e.reason}") from None
    if len(data) > MAX_FETCH_MB * 1024 * 1024:
        raise CliError(f"imagem maior que {MAX_FETCH_MB} MB")
    kind = sniff(data)
    if not kind:
        raise CliError(f"o endereço não devolveu uma imagem (veio {ctype or 'sem tipo'}); use o link direto do arquivo")
    stem = safe_name(Path(urllib.parse.urlparse(url).path).stem)[:60] or "imagem"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{stem}{kind}"
    n = 2
    while dest.exists():
        dest, n = dest_dir / f"{stem}_{n}{kind}", n + 1
    dest.write_bytes(data)
    return dest


def sniff(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return None


# ---------------------------------------------------------------------------- commands
def cmd_status(args) -> int:
    s = api("GET", "/api/system")
    st = (api("GET", "/api/settings") or {}).get("status") or {}
    jobs = api("GET", "/api/jobs") or []
    running = [j for j in jobs if j["status"] == "running"]
    queued = [j for j in jobs if j["status"] == "queued"]
    lines = [f"servidor: {BASE} (no ar)",
             f'GPU: {s.get("gpu") or "?"}' + (f' · VRAM {s["vram_used_mb"]}/{s["vram_total_mb"]} MB' if s.get("vram_total_mb") else ""),
             f'IA de conversa: {"ok" if st.get("llm") else "não configurada"} · IA de imagem: {"ok" if st.get("image") else "não configurada (criar por texto não funciona)"} · Blender: {"ok" if st.get("blender") else "não achado"}']
    p3d = st.get("pixal3d") or {}
    lines.append("Pixal3D (segundo motor): " + ("instalado em " + p3d["path"] if p3d.get("available") else
                 "não instalado. RECOMENDADO para personagem e criatura (costas e lados nítidos; o motor padrão borra o que a imagem "
                 f"não mostra). Falta: {', '.join(p3d.get('missing') or ['tudo'])}; ~40 GB, passo a passo em docs/PIXAL3D.md"))
    lines += [f"rodando: {job_line(j)}" for j in running] or ["rodando: nada"]
    if queued:
        lines.append(f"na fila: {len(queued)}")
    if s.get("code") != code_fingerprint():
        lines.append("AVISO: o servidor no ar foi iniciado com um código diferente do que está no disco. "
                     "Reinicie (feche a janela do servidor e rode `3de up`).")
    out(args, {"system": s, "settings": st, "running": running, "queued": len(queued)}, "\n".join(lines))
    return 0


def cmd_setup(args) -> int:
    """Machine checks and the model pack; --pack switches it, --download fetches what is missing."""
    if args.pack:
        api("PUT", "/api/setup", {"pack": args.pack})
    s = api("GET", "/api/setup")
    if args.download:
        api("POST", "/api/setup/download", {"pack": s["pack"]})
        last = ""
        while True:
            time.sleep(1)
            s = api("GET", "/api/setup")
            d = s["download"]
            if d["status"] != "running":
                break
            line = f'baixando {d.get("index", 0)}/{d.get("count", "?")} · {(d.get("done_bytes") or 0) / 1e9:.2f}/{(d.get("total_bytes") or 0) / 1e9:.2f} GB'
            if line != last and not args.json:
                print("\r" + line, end="", flush=True)
                last = line
        if not args.json:
            print(f'\r{d.get("msg") or d["status"]}' + " " * 20)
        if d["status"] != "done":
            raise CliError(d.get("msg") or "o download não terminou")
    pack = next(p for p in s["packs"] if p["id"] == s["pack"])
    lines = [f'pacote: {pack["label"]} ({pack["id"]}){" · testado" if pack["tested"] else ""} · '
             + ("baixado" if pack["installed"] else f'faltam {pack["missing_gb"]} GB (3de setup --download)')
             + (f' · recomendado para esta máquina: {s["recommended"]}' if s["recommended"] != s["pack"] else "")]
    for c in s["checks"]:
        mark = "ok " if c["ok"] else ("FALTA" if c["required"] else " -  ")
        lines.append(f'  [{mark}] {c["label"]}: {c["detail"]}')
        if c["fix"]:
            lines.append(f'          {c["fix"]}')
    lines.append("pronto para criar" if s["ready"] else "ainda não dá para criar: resolva os itens FALTA")
    out(args, s, "\n".join(lines))
    return 0 if s["ready"] else 1


def cmd_update(args) -> int:
    """Is there a newer version on GitHub? --apply updates (the server restarts by itself)."""
    u = api("GET", "/api/update?refresh=1", timeout=90)
    if not u.get("supported"):
        out(args, u, f'atualização automática indisponível: {u.get("reason")}')
        return 1
    if args.apply:
        if u.get("blockers"):
            raise CliError("; ".join(u["blockers"]))
        r = api("POST", "/api/update/apply", {})
        out(args, r, f'atualizando {r["from"]} -> {r["to"]} ({r["behind"]} mudanças): o servidor reinicia sozinho '
                     "(acompanhe na janela do PowerShell; detalhes em storage/update.log)")
        return 0
    lines = [f'versão {u["current"]}' + (f' · {u["behind"]} mudanças novas no GitHub ({u.get("latest")})' if u["behind"]
                                         else " · já é a mais nova")]
    lines += [f'  {c["date"][:10]}  {c["title"]}' for c in u.get("commits", [])]
    if u.get("error"):
        lines.append(u["error"])
    if u["behind"]:
        lines.append("  para atualizar: 3de update --apply" + (f' (agora não dá: {"; ".join(u["blockers"])})' if u["blockers"] else ""))
    out(args, u, "\n".join(lines))
    return 0


def cmd_up(args) -> int:
    try:
        api("GET", "/api/system", timeout=3)
        print(f"o servidor já está no ar em {BASE}")
        return 0
    except CliError:
        pass
    log = ROOT / "storage" / "server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    port = str(urllib.parse.urlparse(BASE).port or 8000)
    backend_py = ROOT / "backend" / ".venv" / "Scripts" / "python.exe"
    if backend_py.is_file():
        cmd = [str(backend_py), "-m", "uvicorn", "app.main:create_app", "--factory",
               "--app-dir", "backend", "--host", "127.0.0.1", "--port", port]
    else:
        cmd = ["uv", "run", "--project", "backend", "uvicorn", "app.main:create_app", "--factory",
               "--app-dir", "backend", "--host", "127.0.0.1", "--port", port]
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0
    with open(log, "ab") as f:
        subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=flags, start_new_session=os.name != "nt")
    for _ in range(60):
        time.sleep(1)
        try:
            api("GET", "/api/system", timeout=3)
            print(f"servidor no ar em {BASE} (log: {log})")
            return 0
        except CliError:
            pass
    raise CliError(f"o servidor não respondeu em 60 s; veja {log}")


def cmd_projects(args) -> int:
    ps = api("GET", "/api/projects") or []
    lines = [f'{p["id"]}  {p["name"]}  · {p["settings"]["target"]} · {p["count"]} modelo(s)'
             + (f' · estilo: {p["settings"]["style"]}' if p["settings"].get("style") else "")
             + (f' · visual {p["settings"]["texture_style"]}' if p["settings"].get("texture_style") else "")
             + (" · esqueleto" if p["settings"].get("rig") else "") for p in ps]
    out(args, ps, "\n".join(lines) or "nenhum projeto")
    return 0


def cmd_project_new(args) -> int:
    settings: dict = {"target": args.target}
    if args.style:
        settings["style"] = args.style
    if args.rig is not None:
        settings["rig"] = args.rig
    if args.visual:
        settings["look"] = args.visual
    if args.texture_style:
        settings["texture_style"] = "" if args.texture_style == "none" else args.texture_style
    if args.engine:
        settings["engine"] = args.engine
    p = api("POST", "/api/projects", {"name": args.name, "settings": settings})
    out(args, p, f'projeto criado: {p["id"]}  {p["name"]} ({p["settings"]["target"]})')
    return 0


def cmd_project_update(args) -> int:
    proj = project_of(args.project)
    body: dict = {}
    settings: dict = {}
    if args.name:
        body["name"] = args.name
    if args.target:
        settings["target"] = args.target
    if args.visual:
        settings["look"] = args.visual
    if args.style is not None:
        settings["style"] = args.style
    if args.rig is not None:
        settings["rig"] = args.rig
    if args.kind is not None:
        settings["kind"] = args.kind
    if args.texture_style:
        settings["texture_style"] = "" if args.texture_style == "none" else args.texture_style
    if args.tris is not None:
        settings["target_tris"] = args.tris
    if args.height is not None:
        settings["height_m"] = args.height
    if args.ai_back is not None:
        settings["ai_back"] = args.ai_back
    if args.candidates is not None:
        settings["candidates"] = args.candidates
    if args.silhouette_refine is not None:
        settings["silhouette_refine"] = args.silhouette_refine
    if args.engine:
        settings["engine"] = args.engine
    if settings:
        body["settings"] = settings
    if not body:
        raise CliError("passe pelo menos uma opção para atualizar o projeto")
    p = api("PATCH", f'/api/projects/{proj["id"]}', body)
    out(args, p, f'projeto atualizado: {p["id"]}  {p["name"]} (visual: {p["settings"].get("look") or "personalizado"})')
    return 0


def cmd_jobs(args) -> int:
    jobs = api("GET", "/api/jobs") or []
    if args.project:
        pid = project_of(args.project)["id"]
        jobs = [j for j in jobs if j.get("project_id") == pid]
    jobs = jobs[: args.limit]
    out(args, jobs, "\n".join(job_line(j) for j in jobs) or "nenhum modelo")
    return 0


def cmd_job(args) -> int:
    j = api("GET", f"/api/jobs/{args.job}")
    out(args, j, job_summary(j))
    return 0


def local_file(src: str, save_to: str | None) -> Path:
    """A path, or an http(s) image URL downloaded first."""
    if re.match(r"https?://", src):
        f = fetch_image(src, Path(save_to) if save_to else ROOT / "storage" / "inspiracao")
        print(f"imagem baixada: {f}", file=sys.stderr)
        return f
    f = Path(src).expanduser().resolve()
    if not f.is_file():
        raise CliError(f"arquivo não encontrado: {f}")
    return f


_VIEW_PREFIX_RX = re.compile(
    r"^(front|frente|frontal|back|costas|tr[aá]s|traseir[ao]|rear|right|direit[ao]|"
    r"left|esquerd[ao]|top|topo|cima|bottom|baixo|base|threequarter|34|3_4|3-4|iso)[:=](.+)$",
    re.I,
)


def _split_view_spec(spec: str) -> tuple[str | None, str]:
    m = _VIEW_PREFIX_RX.match(spec.strip())
    return (m.group(1).lower(), m.group(2).strip()) if m else (None, spec.strip())


def cmd_create(args) -> int:
    """Four ways in:
    - reference + text (default): --ref pictures (or the positional one) + --prompt; the image AI
      redraws them as one clean front view, which becomes the 3D model;
    - multi-view (`--view`): 2..16 photos/renders from different angles projected directly onto the 3D model;
    - direct: only a picture (or --direct): it becomes the model as it is;
    - text only: --prompt with --text-only (small local 3D models do poorly from words alone)."""
    refs = list(args.ref or [])
    raw_views = list(args.view or [])
    direct = bool(args.source) and (args.direct or not args.prompt)
    if args.source and not direct and not raw_views:
        refs.insert(0, args.source)
    is_geo_arg = args.visual == "geometrico"
    if raw_views:
        if len(raw_views) > 16:
            raise CliError("no máximo 16 imagens em --view")
        if refs or args.direct:
            raise CliError("--view multivista não combina com --ref ou --direct")
    else:
        if refs and not args.prompt and not is_geo_arg:
            raise CliError("referências precisam de --prompt dizendo o que criar a partir delas")
        if not args.source and not refs:
            if not args.prompt:
                raise CliError("passe --ref <imagem/url> --prompt \"o que criar\", --view <imagem>, ou uma imagem pronta para usar direto")
            # geometrico generates a hard-surface reference and paints each face orthogonally
            proj_preview = project_of(args.project)
            is_geo = is_geo_arg or (
                args.visual is None and (proj_preview.get("settings") or {}).get("paint") == "faces"
            )
            if not args.text_only and not is_geo:
                raise CliError("sem imagem de referência o modelo sai fraco. Ache 1-3 referências e use "
                               "--ref <arquivo|url> (repetível) com o --prompt, passe --view para multivista, "
                               "use --visual geometrico para objetos duros, ou acrescente --text-only")
        if len(refs) > 4:
            raise CliError("no máximo 4 referências")
    project = project_of(args.project)
    fields = create_params(project.get("settings") or {})
    fields["project_id"] = project["id"]
    files: list[tuple[str, Path]] = []
    if raw_views:
        vlabels: list[str | None] = []
        if args.source:
            raw_views.insert(0, args.source)
        for spec in raw_views:
            lbl, path_or_url = _split_view_spec(spec)
            f = local_file(path_or_url, args.save_to)
            if f.suffix.lower() not in IMAGE_EXTS:
                raise CliError(f"vista não é imagem: {f.name}")
            files.append(("views", f))
            vlabels.append(lbl)
        if any(vlabels):
            fields["view_labels"] = json.dumps(vlabels)
        if args.prompt:
            fields["description"] = args.prompt
    elif direct:
        file = local_file(args.source, args.save_to)
        ext = file.suffix.lower()
        if ext not in IMAGE_EXTS | MESH_EXTS:
            raise CliError(f"tipo não suportado: {ext}")
        if ext in MESH_EXTS:
            fields["texture"] = False  # a mesh has no picture to paint from
            fields["paint"] = ""
        elif fields.get("paint") == "faces":  # "as it is" must not turn into a paid redraw by a project default
            if args.visual == "geometrico":
                raise CliError("--visual geometrico redesenha a imagem com a IA de imagem (paga): passe-a como "
                               "--ref com --prompt, ou escolha outro visual")
            fields["paint"] = ""
            print("aviso: o visual geometrico do projeto não foi aplicado (ele redesenharia a imagem com IA paga)",
                  file=sys.stderr)
        if not getattr(args, "ai_back", None):
            fields["ai_back"] = False
        if args.prompt:
            fields["description"] = args.prompt  # with the picture used as is, the text only describes it
        fields.pop("style", None)
        files.append(("file", file))
    elif refs:
        for k, r in enumerate(refs):
            f = local_file(r, args.save_to)
            if f.suffix.lower() not in IMAGE_EXTS:
                raise CliError(f"referência não é imagem: {f.name}")
            files.append(("file" if k == 0 else "refs", f))
        fields["guide"] = True
        if args.prompt:
            fields["prompt"] = args.prompt
    else:
        fields["prompt"] = args.prompt
    # explicit overrides win over the project's defaults
    if args.visual:
        lk = LOOKS[args.visual]
        fields.update(texture=lk["texture_size"] > 0, texture_size=lk["texture_size"] or 2048,
                      texture_style=lk["texture_style"] or None, target_tris=lk["target_tris"], flat=lk["flat"],
                      octree_resolution=lk["octree_resolution"], paint=lk.get("paint") or None,
                      candidates=lk.get("candidates", 1))
    if args.title:
        fields["title"] = args.title
    if args.rig is not None:
        fields["rig"] = args.rig
    if args.no_texture:
        fields["texture"] = False
    if args.texture_style:
        fields["texture_style"] = None if args.texture_style == "none" else args.texture_style
    if args.tris is not None:
        fields["target_tris"] = args.tris
    if args.detail:
        fields["octree_resolution"] = DETAIL[args.detail]
    if args.height is not None:
        fields["height_m"] = args.height
    if args.flat is not None:
        fields["flat"] = args.flat
    if args.kind:
        fields["preset"] = args.kind
    if args.rig_type:
        fields["rig_type"] = args.rig_type
    if args.ai_rig is not None:
        fields["ai_rig"] = args.ai_rig
    if args.style is not None:
        fields["style"] = args.style
    if getattr(args, "ai_back", None) is not None:
        fields["ai_back"] = args.ai_back
    if args.sheet_paint is not None:
        fields["sheet_paint"] = args.sheet_paint
    if args.candidates is not None:
        fields["candidates"] = args.candidates
    if args.silhouette_refine is not None:
        fields["silhouette_refine"] = args.silhouette_refine
    if getattr(args, "metallic_max", None) is not None:
        fields["metallic_max"] = args.metallic_max
    if getattr(args, "face_closeup", None) is not None:
        fields["face_closeup"] = args.face_closeup
    if getattr(args, "symmetry_x", None) is not None:
        fields["symmetry_x"] = args.symmetry_x
    if getattr(args, "patch_box", None):
        fields["patch_box"] = args.patch_box
    if getattr(args, "style_from", None):
        fields["style_from"] = args.style_from
    if getattr(args, "style_strength", None) is not None:
        fields["style_strength"] = args.style_strength
    if getattr(args, "pose", None):
        fields["pose"] = args.pose
        if args.pose in ("tpose", "apose") and direct:
            print(f"aviso: --pose {args.pose}: a IA de imagem (paga) redesenha a imagem nessa pose antes do 3D; "
                  "compare o resultado com a sua imagem", file=sys.stderr)
    if getattr(args, "engine", None):
        fields["engine"] = args.engine
    elif fields.get("engine") == "pixal3d" and (
        not fields["texture"] or fields.get("paint") or raw_views or any(f.suffix.lower() in MESH_EXTS for _, f in files)
    ):
        fields["engine"] = "auto"  # a project default that this creation cannot use
    if not fields["texture"]:
        fields.pop("texture_style", None)
        fields["ai_back"] = False
        fields.pop("sheet_paint", None)
    how = (
        f" · {len(files)} vista(s)" if raw_views
        else (f" · {len(files)} referência(s)" if fields.get("guide") else "")
    )
    fields["note"] = args.note or (f"(via 3de{how}) {args.prompt}" if args.prompt else f"(via 3de) {files[0][1].name}")
    body, ctype = multipart(fields, files)
    raw, _ = request("POST", "/api/jobs", body, ctype, timeout=300)
    return finish(args, json.loads(raw))


def cmd_wait(args) -> int:
    j = wait_job(args.job, args.timeout)
    out(args, j, job_summary(j))
    return 0 if j["status"] == "done" else 1


def cmd_chat(args) -> int:
    if args.job:
        res = api("POST", f"/api/jobs/{args.job}/chat", {"message": args.message}, timeout=300)
    else:
        project = project_of(args.project)
        res = api("POST", f"/api/projects/{project['id']}/chat", {"message": args.message}, timeout=300)
    job = res.get("job")
    text = f'IA: {res["reply"]}'
    if res.get("download"):
        text += f'\narquivo: {BASE}{res["download"]["url"]}'
    if job:
        text += f'\nnovo job: {job["id"]} ({res["action"]}) — acompanhe com `3de wait {job["id"]}`'
    if job and args.wait:
        print(text)
        j = wait_job(job["id"], args.timeout)
        out(args, j, job_summary(j))
        return 0 if j["status"] == "done" else 1
    out(args, res, text)
    return 0


def cmd_look(args) -> int:
    j = api("GET", f"/api/jobs/{args.job}")
    r = j.get("result") or {}
    dest = Path(args.out or ROOT / "storage" / "look" / args.job)
    dest.mkdir(parents=True, exist_ok=True)
    urls: list[tuple[str, str]] = []
    for key, label in (("image_url", "imagem_base_do_3d"), ("thumb_url", "miniatura")):
        if r.get(key):
            urls.append((label, r[key]))
    for k, ref in enumerate((j.get("params") or {}).get("refs") or [], 1):  # what was sent, before the redraw
        urls.append((f"referencia_enviada_{k}", f'/files/{j["id"]}/{Path(ref).name}'))
    for s in r.get("stages") or []:
        for a in s.get("artifacts") or []:
            u = a.get("url") or ""
            if re.search(r"\.(png|jpe?g|webp)(\?|$)", u, re.I):
                what = a.get("role") or (f'textura_{a["map"]}' if a.get("map") else Path(u.split("?")[0]).stem)
                urls.append((f'{s.get("worker")}_{what}', u))
    if not urls and j.get("input_name") and Path(j["input_name"]).suffix.lower() in IMAGE_EXTS:
        urls.append(("entrada", f'/files/{j["id"]}/{j["input_name"]}'))
    saved, seen = [], set()
    warn = ""
    if j["status"] == "done" and not args.no_render:  # the 3D itself, the thing to judge
        try:
            f = download(f'/api/jobs/{j["id"]}/render', dest / "render_3d_frente_34_lado_costas.png", timeout=240)
            saved.append({"label": "RENDER DO 3D (frente | 3/4 de cima | lado direito | costas)", "path": str(f)})
        except CliError as e:
            warn = f"(sem render do 3D: {e})"
        close = args.closeup
        if close is None:  # a face is a few pixels in the full views
            close = (j.get("params") or {}).get("preset") in ("character", "creature") or bool((r.get("metrics") or {}).get("rig_type"))
        if close and not warn:
            try:
                f = download(f'/api/jobs/{j["id"]}/render?part=closeup', dest / "render_rosto_frente_34.png", timeout=240)
                saved.append({"label": "CLOSE do terço de cima (rosto): frente | 3/4", "path": str(f)})
            except CliError as e:
                warn = f"(sem close-up: {e})"
    for label, u in urls:
        path = u.split("?")[0]
        if path in seen:
            continue
        seen.add(path)
        f = download(u, dest / f"{safe_name(label)}{Path(path).suffix or '.png'}")
        saved.append({"label": label, "path": str(f)})
    lines = [f"{s['label']}: {s['path']}" for s in saved] or ["este modelo ainda não tem imagens"]
    if warn:
        lines.append(warn)
    out(args, saved, "\n".join(lines))
    return 0


def cmd_get(args) -> int:
    dest = Path(args.out or ".").expanduser().resolve()
    if not dest.suffix:
        dest.mkdir(parents=True, exist_ok=True)
    print(f"exportando ({args.fmt})… formatos além de glb (ou com --clips) passam pelo Blender e levam alguns segundos", file=sys.stderr)
    url = f"/api/jobs/{args.job}/export/{args.fmt}"
    if args.clips:
        url += "?clips=" + urllib.parse.quote(",".join(c.strip() for c in args.clips.split(",") if c.strip()))
    f = download(url, dest)
    out(args, {"path": str(f)}, f"salvo: {f}")
    return 0


def cmd_verify(args) -> int:
    r = api("GET", f"/api/jobs/{args.job}/verify?target={urllib.parse.quote(args.target)}")
    lines = [f"verify {r['job_id']} ({r['target']}): {r['verdict'].upper()} · nota {r['score']}/100"]
    for k, ax in r["axes"].items():
        if ax["status"] != "skip":
            lines.append(f"  {k:<12} {ax['status'].upper():<4} {'; '.join(ax.get('notes') or [])}")
    for c in r["suggested_calls"]:
        lines.append(f"  -> {c['tool']}({c['args']}): {c['why']}")
    out(args, r, "\n".join(lines))
    return 0


def cmd_diff(args) -> int:
    r = api("GET", f"/api/diff?a={urllib.parse.quote(args.before)}&b={urllib.parse.quote(args.after)}")
    lines = [f"diff {args.before} -> {args.after}"]
    for s in r["improved"]:
        lines.append(f"  + {s}")
    for s in r["regressed"]:
        lines.append(f"  - {s}")
    out(args, r, "\n".join(lines))
    return 0


def cmd_anim_compose(args) -> int:
    src = Path(args.file).expanduser().resolve()
    if not src.is_file():
        raise CliError(f"arquivo não encontrado: {src}")
    recipe = json.loads(src.read_text(encoding="utf-8"))
    body = {
        "name": args.name or recipe.get("name") or src.stem,
        "keyframes": recipe["keyframes"] if isinstance(recipe, dict) else recipe,
        "loop": args.loop or (recipe.get("loop", False) if isinstance(recipe, dict) else False),
        "fps": int(recipe.get("fps", 30)) if isinstance(recipe, dict) else 30,
    }
    r = api("POST", f"/api/jobs/{args.job}/compose-animation", body, timeout=300)
    out(args, r, f"compose ok: clip={r['clip']} ({r['frames']} frames) -> {r['model_url']}"
        + (f" | strip: {r['strip_url']}" if r.get("strip_url") else ""))
    return 0


def cmd_export_pack(args) -> int:
    pid = project_of(args.project)["id"]
    body: dict = {"fmt": args.fmt, "target": args.target, "with_icons": not args.no_icons}
    if args.out:
        body["out_dir"] = str(Path(args.out).expanduser().resolve())
    if args.clips:
        body["clips"] = [c.strip() for c in args.clips.split(",") if c.strip()]
    r = api("POST", f"/api/projects/{pid}/export-pack", body, timeout=600)
    out(args, r, f"pack exportado: {r['asset_count']} asset(s) -> {r['path']} (manifest: {r['manifest']})")
    return 0


def cmd_batch(args) -> int:
    pid = project_of(args.project)["id"]
    src = Path(args.file).expanduser().resolve()
    if not src.is_file():
        raise CliError(f"arquivo não encontrado: {src}")
    lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise CliError("nenhum prompt encontrado no arquivo")
    body: dict = {"prompts": lines}
    for key, val in (
        ("visual", args.visual),
        ("kind", args.kind),
        ("target_tris", args.tris),
        ("height_m", args.height),
        ("metallic_max", args.metallic_max),
        ("style", args.style),
    ):
        if val is not None:
            body[key] = val
    r = api("POST", f"/api/projects/{pid}/batch", body)
    out(args, r, f"lote enfileirado: {r['count']} asset(s) no projeto {pid}")
    return 0


def cmd_audit(args) -> int:
    pid = project_of(args.project)["id"]
    r = api("GET", f"/api/projects/{pid}/audit?target={urllib.parse.quote(args.target)}")
    lines = [
        f"auditoria ({r['target']}): nota {r['score']}/100 ({r['grade']}) · {r['asset_count']} asset(s)",
        f"  triângulos: {r['total_tris']:,} · VRAM texturas est.: {r['estimated_tex_vram_mb']:.1f} MB · PBR: {r['pbr_ready_pct']:.0f}%",
        f"  retopo: {r['retopo_count']} · rigados: {r['rigged_count']} · sockets: {r['sockets_total']} · alertas: {len(r['warnings'])}",
    ]
    for w in r["warnings"][:12]:
        lines.append(f"  - [{w['job_id']}] {w['title']}: {w['warning']}")
    out(args, r, "\n".join(lines))
    return 0


def cmd_icon(args) -> int:
    dest = Path(args.out or f"{args.job}_icon.png").expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"/api/jobs/{args.job}/icon?size={args.size}&yaw={args.yaw}&elev={args.elev}"
    f = download(url, dest)
    out(args, {"path": str(f)}, f"ícone salvo: {f}")
    return 0


def cmd_anim_import(args) -> int:
    src = Path(args.file).expanduser().resolve()
    if not src.is_file():
        raise CliError(f"arquivo não encontrado: {src}")
    body, ctype = multipart({"name": args.name or ""}, [("file", src)])
    r = json.loads(request("POST", f"/api/jobs/{args.job}/retarget", body, ctype, timeout=240))
    out(args, r, f"retarget ok: clip={r['clip']} ({r['frames']} frames, {r['mapped_bones']} ossos) -> {r['model_url']}")
    return 0


def cmd_fetch(args) -> int:
    f = fetch_image(args.url, Path(args.out or ROOT / "storage" / "inspiracao"))
    out(args, {"path": str(f)}, f"salvo: {f}")
    return 0


def _parse_box(raw: str) -> list[float]:
    try:
        vals = [float(x) for x in re.split(r"[,\s]+", raw.strip()) if x]
    except ValueError:
        raise CliError("caixa deve ser x0,y0,x1,y1 entre 0 e 1") from None
    if len(vals) != 4 or not all(0 <= x <= 1 for x in vals) or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise CliError("caixa deve ser x0,y0,x1,y1 entre 0 e 1")
    return vals


def _run_action(args, action: str, body: dict) -> int:
    job = api("POST", f"/api/jobs/{args.job}/actions/{action}", body, timeout=300)
    return finish(args, job)


def cmd_clean(args) -> int:
    body = {"box": _parse_box(args.box)} if args.box else {}
    return _run_action(args, "clean", body)


def cmd_retexture(args) -> int:
    body: dict = {}
    if args.description:
        body["description"] = args.description
    if args.focus:
        body["focus_box"] = _parse_box(args.focus)
    if args.colors:
        body["colors"] = args.colors
    if args.strength is not None:
        body["strength"] = args.strength
    if args.ai_back is not None:
        body["ai_back"] = args.ai_back
    if args.sheet_paint is not None:
        body["sheet_paint"] = args.sheet_paint
    if args.size is not None:
        body["texture_size"] = args.size
    return _run_action(args, "retexture", body)


def cmd_edit(args) -> int:
    return _run_action(args, "edit_image", {"instruction": args.instruction})


def cmd_rig(args) -> int:
    body: dict = {"animations": not args.no_animations, "rigid_islands": not args.no_rigid_islands, "ai_rig": not args.no_ai_rig}
    if args.rig_type:
        body["rig_type"] = args.rig_type
    if args.arm_lift:
        body["arm_lift"] = args.arm_lift
    if getattr(args, "anim_intensity", None) is not None:
        body["anim_intensity"] = args.anim_intensity
    if args.guidance is not None:
        raw = args.guidance.strip()
        try:
            path = Path(raw).expanduser()
            text = path.read_text(encoding="utf-8") if raw and not raw.startswith("{") and path.is_file() else raw
            body["guidance"] = json.loads(text) if text else {}
        except (OSError, ValueError) as e:
            raise CliError(f"--guidance: arquivo .json ou JSON direto ({e})") from None
    if args.region:
        regions = []
        for spec in args.region:
            if ":" not in spec:
                raise CliError("--region deve ser x0,y0,x1,y1:follow (ex.: 0.1,0.2,0.4,0.6:not_arms)")
            box_raw, follow = spec.rsplit(":", 1)
            regions.append({"box": _parse_box(box_raw), "follow": follow})
        body["regions"] = regions
    return _run_action(args, "rig", body)


def cmd_rig_inspect(args) -> int:
    rep = api("GET", f"/api/jobs/{args.job}/rig")
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out:
        dest = Path(args.out).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        pic = download(rep["skeleton_url"], dest / f"{args.job}_esqueleto.png")
        text += f"\nimagem do esqueleto (grade 0..1, juntas com nome): {pic}"
    out(args, rep, text)
    return 0


def cmd_view(args) -> int:
    body: dict = {"size": args.size}
    if args.views:
        raw = args.views.strip()
        body["views"] = json.loads(Path(raw).read_text(encoding="utf-8") if not raw.startswith(("[", "{")) else raw)
    for key in ("preset", "clip", "frames", "yaw", "elev", "zoom", "shading", "bone", "cols"):
        if getattr(args, key) is not None:
            body[key] = getattr(args, key)
    if args.box:
        body["box"] = [float(x) for x in args.box.split(",")]
    if args.pose:
        pose: dict = {}
        for item in args.pose:
            name, _, deg = item.partition("=")
            pose[name] = [float(x) for x in deg.split(",")]
        body["pose"] = pose
    res = api("POST", f"/api/jobs/{args.job}/view", body)
    dest = Path(args.out).expanduser().resolve() if args.out else Path.cwd() / f"{args.job}_vista.png"
    if dest.is_dir():
        dest = dest / f"{args.job}_vista.png"
    pic = download(res["image_url"], dest)
    res["saved"] = str(pic)
    bones = ", ".join(b["name"] for b in res.get("bones") or []) or "(sem esqueleto)"
    clips = ", ".join(c["name"] for c in res.get("clips") or []) or "(sem animações)"
    out(args, res, f"vista salva: {pic}\n  ossos: {bones}\n  animações: {clips}")
    return 0


def cmd_stylize(args) -> int:
    body: dict = {"preset": args.preset}
    if args.pixels is not None:
        body["pixels"] = args.pixels
    if args.colors is not None:
        body["colors"] = args.colors
    if args.dither is not None:
        body["dither"] = args.dither
    if args.matte is not None:
        body["matte"] = args.matte
    return _run_action(args, "stylize", body)


def cmd_reprocess(args) -> int:
    body: dict = {"target_tris": args.tris}
    if args.flat is not None:
        body["flat"] = args.flat
    if args.silhouette_refine is not None:
        body["silhouette_refine"] = args.silhouette_refine
    return _run_action(args, "reprocess", body)


def cmd_retopo(args) -> int:
    body: dict = {
        "target_faces": args.faces,
        "engine": args.engine,
        "symmetry": bool(args.symmetry),
        "preserve_sharp": not bool(args.no_preserve_sharp),
    }
    if args.texture_size is not None:
        body["texture_size"] = args.texture_size
    return _run_action(args, "retopo", body)


def cmd_quality(args) -> int:
    body: dict = {"octree_resolution": DETAIL[args.detail]}
    if args.candidates is not None:
        body["candidates"] = args.candidates
    return _run_action(args, "quality", body)


def cmd_variation(args) -> int:
    body: dict = {}
    if args.candidates is not None:
        body["candidates"] = args.candidates
    if args.engine:
        body["engine"] = args.engine
    if args.rig is not None:
        body["rig"] = args.rig
    if args.count == 1:
        return _run_action(args, "variation", body)
    ids = [api("POST", f"/api/jobs/{args.job}/actions/variation", body, timeout=300)["id"] for _ in range(args.count)]
    if not args.wait:
        out(args, {"job_ids": ids}, f'{len(ids)} variações na fila: {" ".join(ids)}\n  quando terminarem: 3de compare {" ".join(ids)}')
        return 0
    return compare(args, ids, None)


def compare(args, ids: list[str], dest_dir: str | None) -> int:
    """Waits for the jobs and saves the 4-view render of each one, lettered, in one folder."""
    deadline = time.time() + args.timeout
    dest = Path(dest_dir or ROOT / "storage" / "look" / ("comparar_" + "_".join(i[:6] for i in ids)))
    dest.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []
    for letter, job_id in zip("ABCDEF", ids):
        j = wait_job(job_id, max(1.0, deadline - time.time()))
        metrics = (j.get("result") or {}).get("metrics") or {}
        row = {"row": letter, "id": job_id, "status": j["status"], "seed": (j.get("params") or {}).get("seed"),
               "tris": metrics.get("tris"), "paid_ai": paid_ai(j), "render": None}
        text = f'{letter}  {job_id}  {j["status"]}  seed {row["seed"]}  {row["tris"] or "?"} tris'
        if j["status"] == "done":
            try:
                row["render"] = str(download(f"/api/jobs/{job_id}/render", dest / f"{letter}_{job_id}.png", timeout=240))
                text += f'\n     {row["render"]}'
            except CliError as e:
                text += f"\n     sem render: {e}"
        elif j.get("error"):
            text += f'\n     {j["error"]}'
        rows.append(row)
        lines.append(text)
    lines.append("abra os renders (frente | 3/4 de cima | lado direito | costas), compare lados e costas e fique com o melhor")
    out(args, rows, "\n".join(lines))
    return 0 if all(r["status"] == "done" for r in rows) else 1


def cmd_compare(args) -> int:
    if not 2 <= len(args.jobs) <= 6:
        raise CliError("passe de 2 a 6 modelos")
    return compare(args, args.jobs, args.out)


def cmd_mcp_config(args) -> int:
    launcher = str(ROOT / "3de-mcp.cmd")
    entry = {"command": launcher, "args": [], "env": {"ENGINE3D_URL": BASE}}
    payload = {"mcpServers": {"3dengine": entry}}
    if args.client == "claude-code":
        text = f'claude mcp add 3dengine -- "{launcher}"'
    elif args.client == "codex":
        toml = f'[mcp_servers.3dengine]\ncommand = "{launcher.replace(chr(92), "/")}"\nargs = []\n'
        text = toml
    else:
        text = json.dumps(payload, indent=2, ensure_ascii=False)
    out(args, payload, text)
    return 0


def cmd_install_skill(args) -> int:
    """Copies the skill set (cli/SKILL.md and cli/skills/*/SKILL.md) where the agent looks for skills; a different
    previous version is kept as .bak."""
    base = Path(args.dir).expanduser() if args.dir else Path.home() / ".claude" / "skills"
    sources = {"3dengine": ROOT / "cli" / "SKILL.md"}
    for f in sorted((ROOT / "cli" / "skills").glob("*/SKILL.md")):
        sources[f.parent.name] = f
    done: list[dict] = []
    lines: list[str] = []
    for name, src in sources.items():
        dest = base / name / "SKILL.md"
        text = src.read_text(encoding="utf-8").replace("<pasta-do-3dengine>", str(ROOT))
        # Installed layout puts every skill as a sibling directory under <base>/<name>/SKILL.md.
        if name == "3dengine":
            text = text.replace("](skills/", "](../")
        else:
            text = text.replace("](../../SKILL.md)", "](../3dengine/SKILL.md)")
        backup = None
        if dest.is_file() and dest.read_text(encoding="utf-8") != text:
            backup = dest.with_name(f'SKILL.{time.strftime("%Y%m%d-%H%M%S")}.bak')
            backup.write_bytes(dest.read_bytes())
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
        done.append({"name": name, "path": str(dest), "backup": str(backup) if backup else None})
        lines.append(f"  {name}: {dest}" + (f" (anterior guardada em {backup})" if backup else ""))
    out(args, {"skills": done}, "skills instaladas:\n" + "\n".join(lines) + "\n  abra uma conversa nova na IA para elas valerem")
    return 0


def cmd_cancel(args) -> int:
    j = api("POST", f"/api/jobs/{args.job}/cancel")
    out(args, j, f'{j["id"]}: ' + ("cancelamento pedido (para em alguns segundos)" if j["status"] == "running" else j["status"]))
    return 0


def cmd_delete(args) -> int:
    if not args.yes:
        raise CliError("apagar não tem volta: repita com --yes")
    r = api("DELETE", f"/api/jobs/{args.job}")
    out(args, r, f'apagado: {r["deleted"]}')
    return 0


# ---------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="resposta crua do servidor")
    ap = argparse.ArgumentParser(prog="3de", description="Controla o 3dengine local (gerar, ajustar e baixar modelos 3D).",
                                 parents=[common])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help_: str):
        p = sub.add_parser(name, help=help_, parents=[common])
        p.set_defaults(fn=fn)
        return p

    def waiting(p):
        p.add_argument("--wait", action="store_true", help="espera terminar")
        p.add_argument("--timeout", type=float, default=1800, help="segundos (padrão 1800)")

    def tristate(p, name: str, help_: str):
        g = p.add_mutually_exclusive_group()
        g.add_argument(f"--{name}", dest=name.replace("-", "_"), action="store_true", default=None, help=help_)
        g.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false")

    add("status", cmd_status, "servidor, fila e configuração das IAs")
    add("up", cmd_up, "inicia o servidor se estiver parado")
    p = add("setup", cmd_setup, "verifica a máquina e o pacote de modelos (leve, padrão, alto)")
    p.add_argument("--pack", choices=["lite", "standard", "high"], help="troca o pacote de modelos")
    p.add_argument("--download", action="store_true", help="baixa os modelos que faltam no pacote")
    p = add("update", cmd_update, "procura uma versão nova no GitHub (--apply atualiza e reinicia o servidor)")
    p.add_argument("--apply", action="store_true", help="atualiza agora")
    add("projects", cmd_projects, "lista os projetos")

    p = add("project-new", cmd_project_new, "cria um projeto")
    p.add_argument("name")
    p.add_argument("--target", choices=TARGETS, default="roblox")
    p.add_argument("--style", help="estilo visual para o que a IA desenhar a partir de texto")
    p.add_argument("--visual", choices=tuple(LOOKS),
                   help="visual padrão: realista, jogo, psx, lowpoly, geometrico (objetos duros, pintado por face), pixel, forma")
    p.add_argument("--texture-style", choices=TEX_STYLES)
    tristate(p, "rig", "esqueleto para animar")
    p.add_argument("--engine", choices=ENGINES, help=ENGINE_HELP)

    p = add("project-update", cmd_project_update, "atualiza ajustes padrão de um projeto")
    p.add_argument("project", nargs="?", help="id ou nome do projeto (padrão: o usado por último)")
    p.add_argument("--name", help="novo nome")
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--style")
    p.add_argument("--visual", choices=tuple(LOOKS))
    p.add_argument("--kind", choices=tuple(k for k in KINDS) + ("",))
    p.add_argument("--texture-style", choices=TEX_STYLES)
    p.add_argument("--tris", type=int)
    p.add_argument("--height", type=float)
    p.add_argument("--candidates", type=int, help="sementes best-of-N na geração da forma (1..8)")
    tristate(p, "silhouette-refine", "ajustar contorno da malha à silhueta da imagem (padrão: ligada)")
    tristate(p, "rig", "esqueleto para animar")
    tristate(p, "ai-back", "costas desenhadas por IA")
    p.add_argument("--engine", choices=ENGINES, help=ENGINE_HELP)

    p = add("jobs", cmd_jobs, "lista os modelos recentes")
    p.add_argument("-p", "--project")
    p.add_argument("-n", "--limit", type=int, default=15)

    p = add("job", cmd_job, "detalhes de um modelo")
    p.add_argument("job")

    p = add("create", cmd_create, "cria um modelo: referências + texto (padrão), uma imagem direto, ou só texto")
    p.add_argument("source", nargs="?",
                   help="imagem/URL: com --prompt vira referência (como --ref); sozinha (ou com --direct) vira o modelo "
                        "como está; também aceita malha (glb/obj/…)")
    p.add_argument("--ref", action="append", metavar="IMAGEM|URL",
                   help="imagem de referência (repita até 4); a IA de imagem redesenha a partir delas + --prompt")
    p.add_argument("--view", action="append", metavar="[LADO:]IMAGEM|URL",
                   help="vista multivista do usuário (repita até 16; ex.: --view front:a.png --view right:b.png). "
                        "Classifica ângulos, compara 2mini × 2mv e projeta os PNGs direto nas faces sem IA de imagem")
    p.add_argument("--prompt", help="o que criar (com referências: o que tirar delas e o que mudar)")
    p.add_argument("--direct", action="store_true", help="usar a imagem como está; o --prompt só descreve")
    p.add_argument("--text-only", action="store_true", help="aceitar criar só por texto, sem referência")
    p.add_argument("-p", "--project", help="id ou nome do projeto (padrão: o usado por último)")
    p.add_argument("--title")
    p.add_argument("--note", help="primeira mensagem da conversa do modelo no app")
    p.add_argument("--kind", choices=KINDS, help="tipo do modelo")
    p.add_argument("--visual", choices=tuple(LOOKS),
                   help="visual de uma vez: realista, jogo, psx, lowpoly, geometrico (objetos duros com quinas retas, "
                        "pintado por face pela IA), pixel, forma; --tris/--detail depois ajustam")
    p.add_argument("--texture-style", choices=TEX_STYLES, help="visual retrô da textura")
    p.add_argument("--no-texture", action="store_true", help="só a forma")
    p.add_argument("--tris", type=int, help="limite de triângulos (0 = sem limite)")
    p.add_argument("--detail", choices=tuple(DETAIL), help="detalhe da forma 3D: normal (rápido), medio, alto "
                   "(objetos pequenos e cheios de detalhe; mais lento)")
    p.add_argument("--height", type=float, help="altura real em metros")
    p.add_argument("--style", help="sobrescreve o estilo do projeto (só para texto)")
    p.add_argument("--save-to", help="pasta para salvar a imagem baixada de uma URL")
    p.add_argument("--rig-type", choices=RIG_TYPES, help="tipo de esqueleto: auto, humanoid, bird (ave/galinha), quadruped, serpent (cobra/minhoca, sem patas)")
    p.add_argument("--candidates", type=int, help="candidatas de forma best-of-N (1..8; padrão 3 no geometrico, 1 nos outros)")
    p.add_argument("--metallic-max", type=float, help="teto opcional para o canal metálico PBR (0..1, ex.: 0.25 para criaturas orgânicas escuras/úmidas)")
    p.add_argument("--patch-box", help="reprojeção localizada x0,y0,x1,y1 (0..1) na foto frontal")
    p.add_argument("--style-from", help="ID de um modelo âncora para casar paleta/contraste OKLab (Style DNA grátis)")
    p.add_argument("--style-strength", type=float, help="força do blend de Style DNA (0..1, padrão 0.75)")
    tristate(p, "face-closeup", "reforça projeção frontal no rosto/cabeça (personagens/criaturas)")
    tristate(p, "symmetry-x", "aplica simetria suave esquerda/direita na textura PBR")
    tristate(p, "ai-rig", "camada de IA de visão no rigging (padrão: ligada quando configurada)")
    tristate(p, "ai-back", "costas desenhadas pela IA de imagem (paga)")
    tristate(p, "sheet-paint", "folha única como textura no modo geometrico (padrão: ligada)")
    tristate(p, "silhouette-refine", "ajustar contorno da malha à silhueta da imagem (padrão: ligada)")
    tristate(p, "rig", "esqueleto para animar")
    tristate(p, "flat", "visual facetado")
    p.add_argument("--engine", choices=ENGINES, help=ENGINE_HELP)
    p.add_argument("--pose", choices=POSES, help="pose dos braços de um personagem que vai ganhar esqueleto: tpose "
                   "(braços na horizontal, o melhor) ou apose. Com uma imagem, a IA de imagem (PAGA) redesenha o "
                   "mesmo personagem nessa pose antes do 3D; com texto, ele já sai em T-pose; keep = não mexer")
    waiting(p)

    p = add("wait", cmd_wait, "acompanha um job até terminar")
    p.add_argument("job")
    p.add_argument("--timeout", type=float, default=1800)

    p = add("chat", cmd_chat, "pede à IA do app para mudar um modelo (ou criar um, com -p)")
    p.add_argument("target", nargs="?", help="id do modelo; omita e use -p para falar com o projeto")
    p.add_argument("message")
    p.add_argument("-p", "--project")
    waiting(p)

    p = add("look", cmd_look, "salva as imagens de um modelo: render do 3D em 4 vistas, desenho base, referências, poses")
    p.add_argument("job")
    p.add_argument("--out")
    p.add_argument("--no-render", action="store_true", help="não renderizar o 3D (mais rápido)")
    tristate(p, "closeup", "render ampliado do rosto (padrão: ligado em personagem, criatura e modelo com esqueleto)")

    p = add("get", cmd_get, "baixa o modelo")
    p.add_argument("job")
    p.add_argument("--fmt", choices=FORMATS, default="glb")
    p.add_argument("--clips", help="lista separada por vírgula dos clips a manter no export (ex.: Idle,Walk,Run)")
    p.add_argument("--out", help="pasta ou caminho do arquivo (padrão: pasta atual)")

    p = add("audit", cmd_audit, "audita triângulos, VRAM estimada, PBR, retopo, sockets e alertas de um projeto")
    p.add_argument("-p", "--project", help="id ou nome do projeto (padrão: o mais recente)")
    p.add_argument("--target", choices=TARGETS, default="roblox")

    p = add("batch", cmd_batch, "enfileira um lote consistente de prompts texto->3D a partir de um arquivo .txt (1 por linha)")
    p.add_argument("file", help="arquivo texto com 1 descrição por linha")
    p.add_argument("-p", "--project", help="id ou nome do projeto (padrão: o mais recente)")
    p.add_argument("--visual", choices=LOOKS)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--tris", type=int)
    p.add_argument("--height", type=float)
    p.add_argument("--metallic-max", type=float)
    p.add_argument("--style")

    p = add("icon", cmd_icon, "renderiza ícone 2D RGBA transparente do modelo (inventário/UI)")
    p.add_argument("job")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--yaw", type=float, default=35.0)
    p.add_argument("--elev", type=float, default=18.0)
    p.add_argument("--out", help="caminho do PNG")

    p = add("anim-import", cmd_anim_import, "retarget de animação .bvh ou Mixamo .fbx para um modelo com esqueleto")
    p.add_argument("job")
    p.add_argument("file")
    p.add_argument("--name", help="nome do novo clip")

    p = add("verify", cmd_verify, "QA técnico completo em 1 chamada com verdict e ações sugeridas")
    p.add_argument("job")
    p.add_argument("--target", choices=TARGETS, default="roblox")

    p = add("diff", cmd_diff, "compara deltas numéricos (antes vs depois) entre dois modelos")
    p.add_argument("before")
    p.add_argument("after")

    p = add("anim-compose", cmd_anim_compose, "compila receita JSON de keyframes em uma nova animação no Blender")
    p.add_argument("job")
    p.add_argument("file", help="arquivo JSON com keyframes")
    p.add_argument("--name", help="nome do clip")
    p.add_argument("--loop", action="store_true")

    p = add("export-pack", cmd_export_pack, "exporta projeto inteiro com manifest.json e ícones RGBA")
    p.add_argument("-p", "--project", help="id ou nome do projeto (padrão: o mais recente)")
    p.add_argument("--fmt", choices=FORMATS, default="glb")
    p.add_argument("--target", choices=TARGETS, default="roblox")
    p.add_argument("--clips", help="filtro CSV de clips")
    p.add_argument("--out", help="pasta de destino")
    p.add_argument("--no-icons", action="store_true")

    p = add("fetch", cmd_fetch, "baixa uma imagem da web (referência/inspiração)")
    p.add_argument("url")
    p.add_argument("--out", help="pasta (padrão: storage/inspiracao)")

    p = add("clean", cmd_clean, "apaga pedaços soltos/flutuantes mantendo textura e esqueleto")
    p.add_argument("job")
    p.add_argument("--box", help="caixa x0,y0,x1,y1 (0..1) no mapa do corpo para limpar também pedaços encostados")
    waiting(p)

    p = add("retexture", cmd_retexture, "repinta a textura na mesma malha")
    p.add_argument("job")
    p.add_argument("--description", help="o que importa na textura")
    p.add_argument("--focus", help="caixa x0,y0,x1,y1 (0..1) na imagem de referência")
    p.add_argument("--colors", choices=("original", "delit"))
    p.add_argument("--strength", type=float)
    p.add_argument("--size", type=int, choices=(1024, 2048))
    tristate(p, "ai-back", "pintar costas com IA")
    tristate(p, "sheet-paint", "aplicar folha única diretamente nos lados retos (geometrico)")
    waiting(p)

    p = add("edit", cmd_edit, "edita o conteúdo via IA de imagem e refaz o 3D")
    p.add_argument("job")
    p.add_argument("instruction", help="instrução em inglês para o editor de imagem")
    waiting(p)

    p = add("rig", cmd_rig, "cria ou refaz esqueleto automático (humanoide, ave/galinha ou quadrúpede) e animações")
    p.add_argument("job")
    p.add_argument("--rig-type", choices=RIG_TYPES, help="auto (detecta), humanoid, bird (ave/galinha), quadruped, serpent (cobra/minhoca, sem patas)")
    p.add_argument("--arm-lift", choices=("normal", "low"))
    p.add_argument("--anim-intensity", type=float, help="energia das animações (0.4 sutil .. 1.0 padrão .. 1.8 enérgico)")
    p.add_argument("--region", action="append", help="x0,y0,x1,y1:follow (ex.: 0.1,0.2,0.4,0.6:not_arms)")
    p.add_argument("--no-rigid-islands", action="store_true")
    p.add_argument("--no-animations", action="store_true")
    p.add_argument("--no-ai-rig", action="store_true", help="desliga análise multimodal por visão e usa só detecção geométrica")
    p.add_argument("--guidance", help="sua leitura das juntas, de graça (sem IA de visão): arquivo .json ou JSON direto, "
                   "ex.: '{\"joints\": {\"elbowL\": {\"u\": 0.8, \"v\": 0.4}}}' (pegue as juntas em `rig-inspect`; {} remove)")
    waiting(p)

    p = add("rig-inspect", cmd_rig_inspect, "julga o esqueleto: juntas em coordenadas 0..1, achados e como corrigir")
    p.add_argument("job")
    p.add_argument("--out", help="pasta onde salvar a imagem do esqueleto desenhado sobre o modelo")

    p = add("view", cmd_view, "câmera do agente: ângulo, quadro de uma animação, pose de ossos, argila, pesos ou esqueleto (PNG)")
    p.add_argument("job")
    p.add_argument("--preset", choices=("turntable", "turntable8", "front_back", "clip", "weights"), help="conjunto de câmeras (padrão turntable)")
    p.add_argument("--views", help="suas câmeras: arquivo .json ou JSON direto, lista de {yaw, elev, zoom, box, clip, frame, pose, shading, bone, label}")
    p.add_argument("--clip", help="animação para --preset clip (Walk, Idle, Cheer...)")
    p.add_argument("--frames", type=int, help="imagens ao longo da animação (preset clip; padrão 6)")
    p.add_argument("--yaw", type=float, help="giro da câmera: 0 frente, 90 lado direito do modelo, 180 costas")
    p.add_argument("--elev", type=float, help="elevação da câmera em graus")
    p.add_argument("--zoom", type=float)
    p.add_argument("--box", help="recorte x0,y0,x1,y1 (0..1) da caixa do modelo, para aproximar rosto, ombro, mão")
    p.add_argument("--shading", choices=("textured", "clay", "weights", "skeleton"))
    p.add_argument("--bone", help="osso para shading weights (ex.: LeftUpperArm)")
    p.add_argument("--pose", action="append", help="osso=rx,ry,rz em graus, repetível (ex.: LeftUpperArm=0,0,80)")
    p.add_argument("--size", type=int, default=384, help="pixels por quadro (128-768)")
    p.add_argument("--cols", type=int)
    p.add_argument("--out", help="arquivo ou pasta do PNG (padrão: ./<job>_vista.png)")

    p = add("stylize", cmd_stylize, "aplica ou remove estilo retrô na textura (psx, pixel, lowres, none)")
    p.add_argument("job")
    p.add_argument("preset", choices=TEX_STYLES)
    p.add_argument("--pixels", type=int)
    p.add_argument("--colors", type=int)
    tristate(p, "dither", "pontilhado PSX")
    tristate(p, "matte", "acabamento fosco")
    waiting(p)

    p = add("reprocess", cmd_reprocess, "redecima triângulos / modo facetado a partir da malha densa")
    p.add_argument("job")
    p.add_argument("tris", type=int)
    tristate(p, "flat", "faces planas / facetado")
    tristate(p, "silhouette-refine", "ajustar contorno da malha à silhueta da imagem")
    waiting(p)

    p = add("retopo", cmd_retopo, "retopologia quad (Blender QuadriFlow / Instant Meshes) + rebake PBR automático")
    p.add_argument("job")
    p.add_argument("--faces", type=int, default=4000, help="quantidade alvo de faces quad (200..100000)")
    p.add_argument("--engine", choices=("auto", "quadriflow", "instant_meshes"), default="auto")
    p.add_argument("--texture-size", type=int, choices=(1024, 2048))
    p.add_argument("--symmetry", action="store_true", help="simetria em X no QuadriFlow")
    p.add_argument("--no-preserve-sharp", action="store_true", help="não travar arestas vivas")
    waiting(p)

    p = add("quality", cmd_quality, "refaz a forma 3D com mais detalhe")
    p.add_argument("job")
    p.add_argument("--detail", choices=tuple(DETAIL), default="alto")
    p.add_argument("--candidates", type=int, help="candidatas de forma best-of-N (1..8)")
    waiting(p)

    p = add("variation", cmd_variation, "gera outra semente a partir da mesma imagem")
    p.add_argument("job")
    p.add_argument("--candidates", type=int, help="candidatas de forma best-of-N (1..8)")
    p.add_argument("--engine", choices=ENGINES[1:], help="refazer no outro motor (padrão: o do modelo)")
    p.add_argument("--count", type=int, choices=(1, 2, 3, 4), default=1,
                   help="várias sementes de uma vez; com --wait salva os renders para escolher")
    p.add_argument("--no-rig", dest="rig", action="store_false", default=None,
                   help="variações sem esqueleto (faça o rig só na escolhida)")
    waiting(p)

    p = add("compare", cmd_compare, "salva os renders de 2 a 6 modelos para comparar e escolher")
    p.add_argument("jobs", nargs="+")
    p.add_argument("--out", help="pasta (padrão: storage/look/comparar_...)")
    p.add_argument("--timeout", type=float, default=1800, help="segundos esperando os que faltam")

    p = add("mcp-config", cmd_mcp_config, "mostra a configuração pronta para ligar o MCP em IAs")
    p.add_argument("--client", choices=("generic", "claude-code", "codex"), default="generic")

    p = add("install-skill", cmd_install_skill, "instala/atualiza o conjunto de skills do agente (cli/SKILL.md e cli/skills/*) em ~/.claude/skills")
    p.add_argument("--dir", help="outra pasta de skills")

    p = add("cancel", cmd_cancel, "cancela um job")
    p.add_argument("job")
    p = add("delete", cmd_delete, "apaga um modelo")
    p.add_argument("job")
    p.add_argument("--yes", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "chat":
        args.job = args.target
        if not args.job and not args.project:
            args.project = None  # the most recent project
    try:
        return args.fn(args)
    except CliError as e:
        print(f"erro: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
