"""In-app updates from GitHub: is this copy behind the published branch, and one click to update.

    GET  /api/update          {"supported", "behind", "commits": [...], "dirty", "current", ...}
                              ?refresh=1 asks GitHub now instead of the 15-minute cache
    POST /api/update/apply    hands over to update.ps1 and stops this server; the script pulls,
                              reinstalls only what changed and starts the app again

The check is `git fetch` + `git rev-list HEAD..origin/<branch>` on the clone the user installed
from, so it needs no token and works for any fork. Updating refuses when:
  - this is not a git clone, or it has no remote (a zip download: update by hand);
  - tracked files were edited here (a pull could fail or overwrite someone's work);
  - a model is being generated (the restart would kill it).
User data lives in storage/ (gitignored) and is never touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from .config import REPO_ROOT, STORAGE_DIR

CHECK_EVERY_S = 15 * 60
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _git(args: list[str], root: Path, timeout: float = 30) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"git {args[0]} falhou")
    return r.stdout.strip()


class Updater:
    def __init__(self, root: Path = REPO_ROOT, storage: Path = STORAGE_DIR) -> None:
        self.root = root
        self.storage = storage
        self._lock = threading.Lock()
        self._cache: dict | None = None
        self._checked_at = 0.0

    def local(self) -> dict:
        if not (self.root / ".git").exists():
            return {"supported": False, "reason": "esta cópia não veio do git (baixe a versão nova pelo GitHub)"}
        try:
            head = _git(["rev-parse", "HEAD"], self.root)
            branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], self.root)
            date = _git(["log", "-1", "--format=%cI", "HEAD"], self.root)
            remote = _git(["config", "--get", f"branch.{branch}.remote"], self.root) if branch != "HEAD" else ""
            dirty = _git(["diff", "--name-only", "HEAD"], self.root)  # tracked files edited (staged or not)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            return {"supported": False, "reason": f"git indisponível: {e}"}
        out = {"supported": bool(remote), "current": head[:7], "current_date": date, "branch": branch,
               "remote": remote or None, "dirty": [ln for ln in dirty.splitlines() if ln.strip()]}
        if not remote:
            out["reason"] = "o branch atual não acompanha um repositório remoto"
        return out

    def check(self, refresh: bool = False) -> dict:
        with self._lock:
            if self._cache and not refresh and time.time() - self._checked_at < CHECK_EVERY_S:
                return {**self._cache, **self.local(), "behind": self._cache["behind"]}
            info = self.local()
            info.update(behind=0, commits=[], checked_at=time.time(), error=None)
            if info["supported"]:
                upstream = f"{info['remote']}/{info['branch']}"
                try:
                    _git(["fetch", "--quiet", info["remote"], info["branch"]], self.root, timeout=60)
                    info["behind"] = int(_git(["rev-list", "--count", f"HEAD..{upstream}"], self.root) or 0)
                    log = _git(["log", "--format=%h%x09%cI%x09%s", "-n", "30", f"HEAD..{upstream}"], self.root)
                    info["commits"] = [dict(zip(("id", "date", "title"), ln.split("\t", 2))) for ln in log.splitlines() if ln]
                    info["latest"] = _git(["rev-parse", "--short", upstream], self.root)
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                    info["error"] = f"não deu para consultar o GitHub: {e}"
            info["last_update"] = self.last_result()
            self._cache, self._checked_at = info, time.time()
            return info

    def last_result(self) -> str | None:
        """The last line update.ps1 wrote (shown once in the UI after a restart)."""
        log = self.storage / "update.log"
        try:
            lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except OSError:
            return None
        return lines[-1] if lines else None

    def blockers(self, info: dict, running_job: str | None) -> list[str]:
        why = []
        if not info.get("supported"):
            why.append(info.get("reason") or "atualização automática indisponível")
        elif not info.get("behind"):
            why.append("já está na versão mais nova")
        if info.get("dirty"):
            why.append("arquivos do projeto foram editados aqui: " + ", ".join(info["dirty"][:5]))
        if running_job:
            why.append("um modelo está sendo gerado: espere terminar")
        return why

    def launch(self, port: int) -> None:
        """Start update.ps1 detached; it waits for this process to exit before touching anything."""
        script = self.root / "update.ps1"
        args = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                "-Restart", "-Port", str(port), "-WaitPid", str(os.getpid())]
        flags = (subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        subprocess.Popen(args, cwd=self.root, creationflags=flags, close_fds=True)


def register(app: FastAPI, h) -> None:  # h: Harness
    updater = Updater(storage=h.storage_dir if hasattr(h, "storage_dir") else STORAGE_DIR)
    h.updater = updater

    @app.get("/api/update")
    def get_update(refresh: bool = False) -> dict:
        info = updater.check(refresh)
        return {**info, "blockers": updater.blockers(info, h.queue.running_job)}

    @app.post("/api/update/apply")
    def apply_update(request: Request) -> dict:
        info = updater.check(refresh=True)
        why = updater.blockers(info, h.queue.running_job)
        if why:
            raise HTTPException(409, "; ".join(why))
        updater.launch(request.url.port or 8000)
        # answer first, then leave: the script waits for this process to end
        threading.Timer(1.0, lambda: os._exit(0)).start()
        return {"started": True, "from": info["current"], "to": info.get("latest"), "behind": info["behind"]}


if __name__ == "__main__":  # `python -m app.updates`: what the app would say, from a terminal
    import json

    print(json.dumps(Updater().check(refresh=True), ensure_ascii=False, indent=2))
    sys.exit(0)
