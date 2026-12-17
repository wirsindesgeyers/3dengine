"""FastAPI orchestrator: REST for commands, one WebSocket for progress/telemetry.

    uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000   (from backend/)

Serves the built frontend (frontend/dist) at / and job artifacts at /files/.
Never imports torch: this process holds no model and no CUDA context.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import chat as chatmod
from . import projects as projectsmod
from . import settings as settingsmod
from . import setup as setupmod
from . import updates as updatesmod
from .config import DB_PATH, FRONTEND_DIST, JOBS_DIR, STORAGE_DIR, code_fingerprint
from .core.db import JobStore
from .core.events import EventBus
from .core.pipeline import PIPELINES
from .core.queue import JobQueue
from .jobs_api import live_rig_types, register as register_job_routes
from .localonly import LocalOnlyMiddleware
from .telemetry import GpuProbe, system_snapshot
from .workers.manager import ManagerConfig, WorkerManager

log = logging.getLogger("harness")


class Harness:
    def __init__(self, db_path: Path | str = DB_PATH, jobs_dir: Path = JOBS_DIR, storage_dir: Path | None = None,
                 **queue_kwargs) -> None:
        jobs_dir.mkdir(parents=True, exist_ok=True)
        # settings.json and chats/ live here; tests point it at a temp dir
        self.storage_dir = Path(storage_dir) if storage_dir else (STORAGE_DIR if jobs_dir == JOBS_DIR else Path(jobs_dir).parent)
        self.code = code_fingerprint()  # of the source this process started with
        self.store = JobStore(db_path)
        self.gpu = GpuProbe()
        self.manager = WorkerManager(ManagerConfig(), self.gpu)
        self.bus = EventBus()
        # real workers read their weights from storage/models; test doubles (resolve_spec) need none
        if "resolve_spec" not in queue_kwargs:
            queue_kwargs.setdefault("models_dir", STORAGE_DIR / "models")
        queue_kwargs.setdefault("pack_of", lambda: settingsmod.load(self.storage_dir).get("pack"))
        self.queue = JobQueue(self.store, self.manager, self.bus, jobs_dir, **queue_kwargs)
        projectsmod.adopt_orphans(self)

    def system(self) -> dict:
        return {
            **system_snapshot(),
            **self.gpu.snapshot(),
            "worker": self.manager.current_worker,
            "running_job": self.queue.running_job,
            "queued": self.store.count("queued"),
            "rig_types": list(live_rig_types()),
            "code": self.code,
        }


def create_app(harness: Harness | None = None, *, serve_frontend: bool = True) -> FastAPI:
    h = harness or Harness()

    async def telemetry_loop() -> None:
        while True:
            if h.bus.subscribers:
                h.bus.publish({"type": "telemetry", **h.system()})
            await asyncio.sleep(1.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        tasks = [asyncio.create_task(h.queue.run_forever()), asyncio.create_task(telemetry_loop())]
        try:
            yield
        finally:
            if h.manager.busy:
                await h.manager.cancel()  # never leave an orphan GPU worker behind
            if getattr(h, "downloader", None) is not None:
                h.downloader.cancel()  # nor a half-finished model download
            for t in tasks:
                t.cancel()
            for t in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await t
            h.store.close()

    app = FastAPI(title="3dengine harness", lifespan=lifespan)
    app.state.harness = h
    app.add_middleware(LocalOnlyMiddleware)  # no auth by design: refuse other sites and DNS rebinding

    # ------------------------------------------------------------------ REST
    @app.get("/api/pipelines")
    def pipelines() -> list[dict]:
        return [
            {"id": p.id, "label": p.label, "stages": [{"worker": s.worker, "label": s.label} for s in p.stages]}
            for p in PIPELINES.values()
        ]

    @app.get("/api/system")
    def system() -> dict:
        return h.system()

    @app.get("/api/jobs")
    def list_jobs(limit: int = 200, project: str | None = None) -> list[dict]:
        return h.store.list(min(max(limit, 1), 1000), project)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = h.store.get(job_id)
        if job is None:
            raise HTTPException(404, "job não encontrado")
        return job

    register_job_routes(app, h)
    projectsmod.register(app, h)
    setupmod.register(app, h)
    updatesmod.register(app, h)

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict:
        job = await h.queue.cancel(job_id)
        if job is None:
            raise HTTPException(404, "job não encontrado")
        return job

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict:
        job = h.queue.retry(job_id)
        if job is None:
            raise HTTPException(404, "job não encontrado")
        return job

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        try:
            job = h.queue.delete(job_id)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e
        if job is None:
            raise HTTPException(404, "job não encontrado")
        thread = (job.get("params") or {}).get("thread") or job_id
        if not h.store.thread_in_use(thread):
            chatmod.forget(thread, h.storage_dir)
        return {"deleted": job_id}

    # ------------------------------------------------------------------ WebSocket
    @app.websocket("/api/events")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        q = h.bus.subscribe()
        try:
            await ws.send_text(json.dumps({"type": "hello", "jobs": h.store.list(1000), "projects": h.store.list_projects(),
                                           "system": h.system()}))
            while True:
                ev = await q.get()
                await ws.send_text(json.dumps(ev, default=str))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            h.bus.unsubscribe(q)

    # ------------------------------------------------------------------ static
    app.mount("/files", StaticFiles(directory=h.queue.jobs_dir), name="files")
    if serve_frontend and (FRONTEND_DIST / "index.html").exists():

        @app.middleware("http")
        async def frontend_cache(request, call_next):
            """index.html must always be revalidated (it names the current hashed bundles), or a
            rebuilt UI only shows up after a hard refresh; the hashed bundles never change."""
            resp = await call_next(request)
            path = request.url.path
            if path.startswith("/assets/"):
                resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            elif not path.startswith(("/api", "/files", "/ws")):
                resp.headers["Cache-Control"] = "no-cache"
            return resp

        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    else:

        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse({"msg": "frontend não compilado: rode `npm run build` em frontend/ ou use o Vite dev server"})

    return app
