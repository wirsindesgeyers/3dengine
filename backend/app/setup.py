"""First-run setup: what this machine has, which model pack fits it, and downloading the weights.

    GET  /api/setup                   checks, hardware, packs (with what is installed), download state
    PUT  /api/setup                   {"pack": "...", "done": true}
    POST /api/setup/download          {"pack": "..."} -> downloads what that pack is missing
    POST /api/setup/download/cancel
    GET  /api/storage                 disk used by models, creations and caches
    POST /api/storage/clean           deletes what can be rebuilt (export/render caches, leftovers)

The download runs `python -m app.fetch_models --json` as a child process, so it can be cancelled
at any moment and the same code serves the terminal. A finished file is never downloaded again.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
from fastapi import Body, FastAPI, HTTPException

from . import settings as settingsmod
from .config import ENVS_DIR, FRONTEND_DIST, REPO_ROOT, STORAGE_DIR, WORKERS_DIR
from .core import packs, pixal3d
from .workers.manager import python_of_venv

MODELS_DIR = STORAGE_DIR / "models"
BACKEND_DIR = REPO_ROOT / "backend"


class Downloader:
    """One download at a time; its state is polled by the setup screen."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.state: dict = {"status": "idle"}

    @property
    def running(self) -> bool:
        return self.state.get("status") == "running"

    def start(self, pack_id: str) -> dict:
        with self._lock:
            if self.running:
                raise RuntimeError("já existe um download em andamento")
            cmd = [sys.executable, "-m", "app.fetch_models", "--json", "--pack", pack_id,
                   "--models-dir", str(self.models_dir)]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self._proc = subprocess.Popen(cmd, cwd=BACKEND_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          text=True, encoding="utf-8", errors="replace", creationflags=flags)
            self.state = {"status": "running", "pack": pack_id, "started_at": time.time(), "done_bytes": 0,
                          "total_bytes": 0, "file": None, "index": 0, "count": 0, "msg": "Consultando o Hugging Face…"}
            threading.Thread(target=self._read, args=(self._proc,), daemon=True).start()
            return dict(self.state)

    def cancel(self) -> dict:
        with self._lock:
            if self._proc and self.running:
                self._proc.kill()
                self.state = {**self.state, "status": "cancelled", "msg": "Cancelado. O que já terminou fica salvo."}
            return dict(self.state)

    def _read(self, proc: subprocess.Popen) -> None:
        err_tail: list[str] = []

        def drain_stderr() -> None:
            for line in proc.stderr:  # type: ignore[union-attr]
                err_tail.append(line.rstrip())
                del err_tail[:-20]

        threading.Thread(target=drain_stderr, daemon=True).start()
        final: dict | None = None
        for line in proc.stdout:  # type: ignore[union-attr]
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            with self._lock:
                if self.state.get("status") != "running":
                    continue
                if ev["type"] == "plan":
                    self.state.update(total_bytes=ev["total_bytes"], count=ev["files"], msg=ev["msg"])
                elif ev["type"] == "progress":
                    self.state.update({k: ev[k] for k in ("done_bytes", "total_bytes", "file", "index", "count", "model")})
                    self.state["msg"] = None
                elif ev["type"] in ("done", "error"):
                    final = ev
        code = proc.wait()
        with self._lock:
            if self.state.get("status") != "running":
                return  # cancelled
            if final and final["type"] == "done" and code == 0:
                self.state.update(status="done", msg=final["msg"], finished_at=time.time())
            else:
                msg = (final or {}).get("msg") or next((ln for ln in reversed(err_tail) if ln.strip()), "") or f"saiu com código {code}"
                self.state.update(status="error", msg=msg[:500], finished_at=time.time())


def hardware(h) -> dict:
    snap = h.gpu.snapshot()
    vm = psutil.virtual_memory()
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "gpu": snap.get("gpu"),
        "vram_total_mb": snap.get("vram_total_mb"),
        "ram_total_mb": round(vm.total / 2**20),
        "disk_free_gb": round(shutil.disk_usage(STORAGE_DIR).free / 1e9, 1),
        "cpu": f"{psutil.cpu_count(logical=False) or '?'} núcleos / {psutil.cpu_count() or '?'} threads",
        "os": sys.platform,
    }


def checks(h, settings: dict, hw: dict, pack_id: str) -> list[dict]:
    """Each check: id, label, ok, required (blocks creating models) and how to fix it."""
    out: list[dict] = []

    def add(id_: str, label: str, ok: bool, detail: str, fix: str = "", required: bool = True) -> None:
        out.append({"id": id_, "label": label, "ok": ok, "detail": detail, "fix": "" if ok else fix, "required": required})

    gb = lambda mb: f"{(mb or 0) / 1024:.0f} GB"  # noqa: E731
    pack = packs.get(pack_id)
    add("gpu", "Placa de vídeo NVIDIA", bool(hw["gpu"]),
        f"{hw['gpu']} · {gb(hw['vram_total_mb'])} de VRAM" if hw["gpu"] else "nenhuma placa NVIDIA encontrada",
        "A geração 3D precisa de uma GPU NVIDIA com driver recente (CUDA 12.8+).")
    if hw["gpu"]:
        enough = (hw["vram_total_mb"] or 0) >= pack.min_vram_mb
        add("vram", f"VRAM para o pacote {pack.label}", enough,
            f"{gb(hw['vram_total_mb'])} na placa, o pacote pede {round(pack.min_vram_mb / 1024 + 0.4)} GB",
            "Escolha um pacote menor ou feche apps que usam a GPU.", required=False)
    add("ram", "Memória RAM", hw["ram_total_mb"] >= 15000, f"{gb(hw['ram_total_mb'])}",
        "Com menos de 16 GB a forma e a textura podem ser interrompidas por falta de memória.", required=False)
    env_py = python_of_venv(ENVS_DIR / "gpu" / ".venv")
    add("env", "Ambiente Python da GPU", env_py.exists(),
        "workers/envs/gpu/.venv" if env_py.exists() else "não instalado",
        "Rode setup.ps1 na pasta do projeto (ou: uv sync --project workers/envs/gpu).")
    hy = WORKERS_DIR / "third_party" / "Hunyuan3D-2" / "hy3dgen"
    add("hunyuan", "Código do Hunyuan3D-2", hy.is_dir(),
        "workers/third_party/Hunyuan3D-2" if hy.is_dir() else "não encontrado",
        "Rode setup.ps1 (ele clona o repositório na versão testada).")
    missing = packs.missing_models(pack_id, MODELS_DIR)
    add("models", f"Modelos do pacote {pack.label}", not missing,
        "todos baixados" if not missing else "faltam: " + ", ".join(packs.MODELS[m].label for m in missing),
        "Baixe na etapa Pacote de modelos (precisa de internet).")
    blender = settingsmod.find_blender(settings.get("blender_path") or None)
    add("blender", "Blender 4.x", bool(blender), blender or "não encontrado",
        "Opcional: necessário para esqueleto, animações e exportar FBX/OBJ/Roblox/Godot. "
        "Instale o Blender 4.5 LTS ou informe o caminho em Ajustes.", required=False)
    p3d = pixal3d.status(settings)
    add("pixal3d", "Pixal3D (segundo motor)", p3d["available"],
        p3d["path"] if p3d["available"] else "não instalado",
        "Opcional: personagens e criaturas com cor também nos lados e nas costas. Veja docs/PIXAL3D.md.",
        required=False)
    llm = settingsmod.ai.llm_config(settings)
    add("llm", "Assistente de IA", bool(llm), f"{llm['provider']} · {llm['model']}" if llm else "desligado",
        "Opcional: entende pedidos como \"foca no rosto\" e conversa para editar. Configure em Ajustes.", required=False)
    img = settingsmod.ai.image_config(settings)
    add("image", "Gerador de imagem", bool(img), f"{img['provider']} · {img['model']}" if img else "desligado",
        "Opcional: necessário para criar a partir de texto. Configure em Ajustes.", required=False)
    add("ui", "Interface compilada", (FRONTEND_DIST / "index.html").is_file(), "frontend/dist",
        "Rode: npm ci && npm run build em frontend/.", required=False)
    return out


def status(h, downloader: Downloader) -> dict:
    s = settingsmod.load(h.storage_dir)
    hw = hardware(h)
    recommended = packs.recommend(hw["vram_total_mb"], hw["ram_total_mb"])
    pack_id = s.get("pack") or ""
    # installs from before the setup screen: the tested pack is on disk, so nothing to ask
    legacy = not pack_id and not packs.missing_models(packs.DEFAULT_PACK, MODELS_DIR)
    selected = pack_id or (packs.DEFAULT_PACK if legacy else recommended)
    items = checks(h, s, hw, selected)
    return {
        "done": bool(s.get("setup_done")) or legacy,
        "ready": all(c["ok"] for c in items if c["required"]),
        "pack": selected,
        "pack_chosen": bool(pack_id) or legacy,
        "recommended": recommended,
        "hardware": hw,
        "checks": items,
        "packs": packs.public(MODELS_DIR),
        "download": dict(downloader.state),
    }


ORPHAN_MIN_AGE_S = 3600  # a job folder is created a moment before its database row


def _size(path: Path) -> int:
    total = 0
    if path.is_file():
        return path.stat().st_size
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _cleanable(h) -> list[Path]:
    """Things the app rebuilds on demand, and folders of jobs that are no longer in the database."""
    jobs_dir = h.queue.jobs_dir
    out: list[Path] = []
    if jobs_dir.is_dir():
        now = time.time()
        for d in jobs_dir.iterdir():
            if not d.is_dir():
                continue
            if h.store.get(d.name) is None:
                if now - d.stat().st_mtime > ORPHAN_MIN_AGE_S:
                    out.append(d)  # deleted job whose files were in use at the time
                continue
            out += [d / sub for sub in ("export", "render") if (d / sub).is_dir()]
    look = h.storage_dir / "look"  # pictures saved by `3de look`
    if look.is_dir():
        out.append(look)
    return out


def storage_usage(h) -> dict:
    jobs_dir = h.queue.jobs_dir
    cache = sum(_size(p) for p in _cleanable(h))
    return {
        "models_bytes": _size(MODELS_DIR) if MODELS_DIR.is_dir() else 0,
        "jobs_bytes": max(0, (_size(jobs_dir) if jobs_dir.is_dir() else 0) - cache),
        "cache_bytes": cache,
        "free_bytes": shutil.disk_usage(STORAGE_DIR if STORAGE_DIR.exists() else REPO_ROOT).free,
    }


def clean_storage(h) -> dict:
    freed, failed = 0, 0
    for p in _cleanable(h):
        size = _size(p)
        shutil.rmtree(p, ignore_errors=True)
        if p.exists():
            failed += 1
        else:
            freed += size
    return {"freed_bytes": freed, "failed": failed, **storage_usage(h)}


def register(app: FastAPI, h) -> None:  # h: Harness
    downloader = Downloader()
    h.downloader = downloader

    @app.get("/api/setup")
    def get_setup() -> dict:
        return status(h, downloader)

    @app.put("/api/setup")
    def put_setup(body: dict = Body(...)) -> dict:
        patch: dict = {}
        if "pack" in body:
            patch["pack"] = body["pack"]
        if "done" in body:
            patch["setup_done"] = bool(body["done"])
        try:
            settingsmod.update(patch, h.storage_dir)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return status(h, downloader)

    @app.post("/api/setup/download")
    def start_download(body: dict = Body(default_factory=dict)) -> dict:
        pack_id = body.get("pack") or settingsmod.load(h.storage_dir).get("pack") or packs.DEFAULT_PACK
        if pack_id not in packs.PACKS:
            raise HTTPException(422, f"pacote deve ser um de {', '.join(packs.PACKS)}")
        try:
            return downloader.start(pack_id)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e

    @app.post("/api/setup/download/cancel")
    def cancel_download() -> dict:
        return downloader.cancel()

    @app.get("/api/storage")
    def get_storage() -> dict:
        return storage_usage(h)

    @app.post("/api/storage/clean")
    def post_clean() -> dict:
        return clean_storage(h)
