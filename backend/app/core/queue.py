"""Sequential job queue: one consumer, one job at a time, one worker process at a time.

Priority: interactive (1) jobs are picked before batch (0) jobs. Preemption happens only
between jobs, never inside a running stage. Jobs left 'running' by a crash are re-queued
on startup, so an overnight batch survives a reboot.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import stat
import sys
import time
import uuid
from pathlib import Path
from typing import Callable

from ..workers.manager import Outcome, WorkerManager, WorkerSpec
from .db import JobStore
from . import packs, pixal3d
from .events import EventBus
from .pipeline import PIPELINES, Pipeline

log = logging.getLogger("harness.queue")

PRIORITY_INTERACTIVE = 1
PRIORITY_BATCH = 0
MIN_FREE_DISK_GB = 1.5  # meshes, textures and Blender temp files; below this a job fails before starting
GPU_WORKERS = ("bg_remove", "shape_hy3d", "texture_hy3d", "texture_pbr", "texture_faces", "pixal3d_gen", "pixal3d_export")


def default_resolve_spec(worker: str) -> WorkerSpec:
    from ..workers.registry import load_worker

    return load_worker(worker).spec


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


class JobQueue:
    def __init__(
        self,
        store: JobStore,
        manager: WorkerManager,
        bus: EventBus,
        jobs_dir: Path,
        pipelines: dict[str, Pipeline] | None = None,
        resolve_spec: Callable[[str], WorkerSpec] = default_resolve_spec,
        pack_of: Callable[[], str | None] | None = None,
        models_dir: Path | None = None,
    ) -> None:
        """pack_of: the model pack chosen in the settings, recorded on every new job.
        models_dir: when given, a job whose models are not downloaded fails at once with a clear message."""
        self.store = store
        self.manager = manager
        self.bus = bus
        self.jobs_dir = Path(jobs_dir)
        self.pipelines = pipelines or PIPELINES
        self.resolve_spec = resolve_spec
        self.pack_of = pack_of
        self.models_dir = Path(models_dir) if models_dir else None
        self._wake = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running_id: str | None = None
        self._cancelled: set[str] = set()

    # ------------------------------------------------------------------ public
    @property
    def running_job(self) -> str | None:
        return self._running_id

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def submit(
        self,
        job_id: str,
        pipeline: str,
        params: dict,
        *,
        input_name: str | None,
        title: str | None = None,
        priority: int = PRIORITY_INTERACTIVE,
        project_id: str | None = None,
    ) -> dict:
        pipe = self.pipelines[pipeline]
        if self.pack_of and "pack" not in params:
            params = {**params, "pack": packs.get(self.pack_of()).id}
        job = self.store.create(
            job_id, pipeline, len(pipe.stages), params, title=title, input_name=input_name, priority=priority,
            project_id=project_id,
        )
        self._publish_job(job)
        self._wake_up()
        return job

    async def cancel(self, job_id: str) -> dict | None:
        job = self.store.get(job_id)
        if job is None:
            return None
        if job["status"] == "queued":
            job = self.store.update(job_id, status="cancelled", finished_at=time.time())
            self._publish_job(job)
        elif job["status"] == "running" and job_id == self._running_id:
            self._cancelled.add(job_id)
            await self.manager.cancel()
        return self.store.get(job_id)

    def retry(self, job_id: str) -> dict | None:
        job = self.store.get(job_id)
        if job is None or job["status"] not in ("failed", "cancelled"):
            return job
        job = self.store.update(
            job_id, status="queued", error=None, result=None, progress=None,
            stage_index=None, started_at=None, finished_at=None,
        )
        self._publish_job(job)
        self._wake_up()
        return job

    def delete(self, job_id: str) -> dict | None:
        """Remove a job and its files. A running job must be cancelled first (raises RuntimeError).
        Jobs derived from it keep their own files; a queued derived job will fail to find its source."""
        job = self.store.get(job_id)
        if job is None:
            return None
        if job["status"] == "running" or job_id == self._running_id:
            raise RuntimeError("cancele a criação antes de apagar")
        self.store.delete(job_id)
        d = self.job_dir(job_id).resolve()
        if d.parent == self.jobs_dir.resolve() and d.is_dir():
            if sys.version_info >= (3, 12):
                shutil.rmtree(d, onexc=_force_remove)
            else:
                shutil.rmtree(d, onerror=_force_remove)
            if d.exists():
                log.warning("could not fully remove %s (file in use?)", d)
        self.bus.publish({"type": "deleted", "job_id": job_id})
        return job

    def _settings(self) -> dict:
        from .. import settings as settingsmod
        from ..config import JOBS_DIR, STORAGE_DIR

        return settingsmod.load(STORAGE_DIR if self.jobs_dir == JOBS_DIR else self.jobs_dir.parent)

    def _release_local_vram(self) -> None:
        """Unload local Ollama LLM/VLM weights before launching a CUDA 3D stage."""
        try:
            from .. import settings as settingsmod

            unloaded = settingsmod.ai.unload_local_models(self._settings())
            if unloaded:
                log.info("released local LLM VRAM before GPU stage: %s", ", ".join(unloaded))
        except Exception:  # noqa: BLE001 — fail-open
            pass

    def _wake_up(self) -> None:
        """submit/retry also run in the threadpool (sync routes); asyncio.Event is loop-only."""
        loop = self._loop
        try:
            in_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            in_loop = False
        if loop is not None and not in_loop and not loop.is_closed():
            loop.call_soon_threadsafe(self._wake.set)
        else:
            self._wake.set()

    async def run_forever(self) -> None:
        self._loop = asyncio.get_running_loop()
        for job_id in self.store.requeue_interrupted():
            log.warning("re-queued interrupted job %s", job_id)
        while True:
            job = self.store.next_queued()
            if job is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            try:
                await self._run_job(job)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # never let one bad job kill the consumer
                log.exception("job %s crashed the runner", job["id"])
                self._running_id = None
                self._finish(job["id"], "failed", error=f"Erro interno do servidor: {type(e).__name__}: {e}"[:500])

    # ------------------------------------------------------------------ internals
    async def _run_job(self, job: dict) -> None:
        job_id = job["id"]
        pipe = self.pipelines[job["pipeline"]]
        jdir = self.job_dir(job_id)
        self._running_id = job_id
        t0 = time.time()
        self._publish_job(self.store.update(job_id, status="running", started_at=t0, error=None))

        prev = jdir / job["input_name"] if job.get("input_name") else jdir
        hist: dict[str, dict] = {"input": {"path": prev, "data": {}}}
        stages_out: list[dict] = []
        status, error = "done", None
        pack = job["params"].get("pack")
        problem = self._preflight(job, pipe, pack)
        if problem is None and job["params"].get("source_job"):  # re-run late stages on a finished job's outputs
            try:
                prev = self._seed_from_source(job["params"]["source_job"], hist, job["params"].get("seed_from", "post"))
            except RuntimeError as e:
                problem = f"A versão de origem foi apagada ou está incompleta ({e}). Refaça a partir de outra versão."
        if problem:
            self._running_id = None
            self._finish(job_id, "failed", error=problem, result={"stages": [], "total_s": 0.0})
            return
        try:
            for i, stage in enumerate(pipe.stages):
                if job_id in self._cancelled:
                    status = "cancelled"
                    break
                try:
                    spec = self.resolve_spec(stage.worker)
                except FileNotFoundError as e:
                    status, error = "failed", (f"{stage.label}: o ambiente Python da GPU não está instalado. "
                                               f"Rode setup.ps1 na pasta do projeto. ({e})")
                    break
                stage_dir = jdir / f"{i + 1:02d}_{stage.worker}"
                self._progress(job_id, i, len(pipe.stages), stage.label, {"pct": 0, "label": "Iniciando"})

                def on_event(ev: dict, _i=i, _label=stage.label) -> None:
                    if ev.get("type") == "progress":
                        self._progress(job_id, _i, len(pipe.stages), _label, ev)

                if stage.worker in GPU_WORKERS:
                    await asyncio.to_thread(self._release_local_vram)
                params = packs.stage_params(pack, stage.worker, stage.build(job["params"], prev, hist))
                res = await self.manager.run_stage(spec, stage_dir, params, on_event)
                stages_out.append(
                    {
                        "worker": stage.worker,
                        "label": stage.label,
                        "outcome": res.outcome.value,
                        "duration_s": res.duration_s,
                        "peak_ram_mb": res.peak_ram_mb,
                        "data": res.data,
                        "artifacts": [self._artifact_view(a) for a in res.artifacts],
                    }
                )
                if not res.ok:
                    status = "cancelled" if res.outcome is Outcome.CANCELLED else "failed"
                    error = None if status == "cancelled" else _explain(res.outcome, res.error, stage.label)
                    break
                if not res.artifacts:
                    status, error = "failed", f"{stage.label}: o worker não produziu artefato"
                    break
                prev = Path(res.artifacts[0]["path"])
                hist[stage.worker] = {"path": prev, "data": res.data or {}}
        finally:
            self._running_id = None
            self._cancelled.discard(job_id)

        result = {"stages": stages_out, "total_s": round(time.time() - t0, 2)}
        if status == "done":
            final = stages_out[-1]
            result["model_url"] = final["artifacts"][0]["url"]
            # later stages refine earlier numbers (tris after decimation, size after texturing)
            # derived jobs start from what their source already knew (tris, texture maps...)
            src_result = self._source_result(job["params"].get("source_job"))
            metrics: dict = dict(src_result.get("metrics") or {})
            for s in stages_out:
                metrics.update(s["data"] or {})
            metrics.pop("transform", None)
            # warnings add up: the shape stage's must survive the rig stage's own notes
            notes = [n for s in stages_out for n in (s["data"] or {}).get("notes") or []]
            if notes:
                metrics["notes"] = list(dict.fromkeys(notes))
            result["metrics"] = metrics
            keep = job["params"].get("seed_from", "post") in ("final", "unrigged", "unstyled")
            maps: dict = dict(src_result.get("maps") or {}) if keep else {}
            for s in stages_out:  # a rig stage keeps the texture maps of the stage before it
                maps.update({a["map"]: a["url"] for a in s["artifacts"] if a.get("map")})
                for name in (s["data"] or {}).get("dropped_maps") or []:  # a matte style removes relief maps
                    maps.pop(name, None)
            result["maps"] = maps
            # the skeleton's front picture and test poses: a job that keeps the skeleton keeps them too
            views = dict(src_result.get("rig_views") or {}) if keep else {}
            for s in stages_out:
                if s["worker"] == "rig_blender":
                    views = {a["role"]: a["url"] for a in s["artifacts"] if a.get("role") in ("body_map", "poses")}
            if views:
                result["rig_views"] = views
            images = [a["url"] for s in stages_out for a in s["artifacts"]
                      if str(a.get("kind", "")).startswith("image/") and not a.get("map") and not a.get("preview")]
            if images:
                result["image_url"] = images[0]  # reference image (generated / background removed)
        self._finish(job_id, status, error=error, result=result)

    def _preflight(self, job: dict, pipe: Pipeline, pack: str | None) -> str | None:
        """Problems that would make the job fail halfway: say so before any worker starts."""
        if self.models_dir:
            missing = packs.missing_for_workers(pack, [s.worker for s in pipe.stages], self.models_dir)
            if missing:
                names = ", ".join(packs.MODELS[m].label for m in missing)
                return (f"Faltam modelos do pacote {packs.get(pack).label}: {names}. "
                        "Abra Ajustes → Instalação e modelos para baixar.")
        need_gb = MIN_FREE_DISK_GB
        if any(s.worker.startswith("pixal3d") for s in pipe.stages):
            need_gb = pixal3d.MIN_FREE_DISK_GB
            if self.models_dir:
                st = pixal3d.status(self._settings())
                if not st["available"]:
                    return f"Pixal3D: {pixal3d.unavailable_message(st)}"
        free_gb = shutil.disk_usage(self.jobs_dir).free / 1e9
        if free_gb < need_gb:
            return (f"Disco quase cheio: {free_gb:.1f} GB livres. Libere espaço (Ajustes → Instalação e modelos → "
                    "Limpar arquivos temporários) e tente de novo.")
        return None

    def _source_result(self, source_id: str | None) -> dict:
        src = self.store.get(source_id) if source_id else None
        return (src or {}).get("result") or {}

    def _seed_from_source(self, source_id: str, hist: dict, seed_from: str = "post") -> Path:
        """Fill `hist` with a finished job's stage outputs (and its own sources', for chains like
        texture -> rig -> retexture); return the mesh to continue from:
        "post" = decimated mesh, "shape" = dense mesh, "final" = the source's final model,
        "unrigged" = the newest mesh before any skeleton (to rig a rigged model again),
        "unstyled" = the newest model before a texture style (to style it again from the clean paint)."""
        src = self._collect_history(source_id, hist)
        own = [s for s in src["result"]["stages"] if (s.get("artifacts") or [{}])[0].get("url")]
        final = hist.get(own[-1]["worker"]) if own else None
        unrigged = (hist.get("texture_hy3d") or hist.get("texture_faces") or hist.get("pixal3d_export")
                    or hist.get("postprocess") or final)
        base = {"post": hist.get("postprocess") or hist.get("pixal3d_export") or final, "shape": hist.get("shape_hy3d"), "final": final,
                "unrigged": unrigged, "unstyled": hist.get("prestyle") or final}.get(seed_from)
        if not base or not base["path"].exists():
            raise RuntimeError(f"malha do job {source_id} não encontrada no disco")
        return base["path"]

    def _collect_history(self, source_id: str, hist: dict, depth: int = 0) -> dict:
        src = self.store.get(source_id)
        if not src or src["status"] != "done" or not src.get("result"):
            raise RuntimeError(f"job de origem {source_id} não está pronto")
        parent = (src.get("params") or {}).get("source_job")
        if parent and depth < 10:
            try:
                self._collect_history(parent, hist, depth + 1)
            except RuntimeError:
                pass  # the ancestor was deleted: this job's own outputs may still be enough
        for s in src["result"]["stages"]:
            url = (s.get("artifacts") or [{}])[0].get("url")
            if url and url.startswith("/files/"):
                entry = {"path": self.jobs_dir / url.removeprefix("/files/"), "data": s.get("data") or {}}
                if s["worker"] == "mesh_clean":  # the cleaned copies take the place of the older meshes
                    for a in (s.get("artifacts") or [])[1:]:
                        role, aurl = a.get("role"), a.get("url") or ""
                        if role in hist and aurl.startswith("/files/"):
                            hist[role] = {"path": self.jobs_dir / aurl.removeprefix("/files/"), "data": hist[role]["data"]}
                    hist["mesh_clean"] = entry
                    continue
                if s["worker"] == "texture_style":
                    if "_last" in hist:
                        hist["prestyle"] = hist["_last"]
                else:
                    hist["_last"] = entry
                hist[s["worker"]] = entry
        return src

    def _finish(self, job_id: str, status: str, *, error: str | None = None, result: dict | None = None) -> None:
        job = self.store.update(job_id, status=status, error=error, result=result, finished_at=time.time())
        self._publish_job(job)

    def _progress(self, job_id: str, index: int, count: int, stage_label: str, ev: dict) -> None:
        pct = max(0.0, min(100.0, float(ev.get("pct", 0))))
        progress = {
            "stage_index": index,
            "stage_count": count,
            "stage_label": stage_label,
            "label": ev.get("label") or stage_label,
            "msg": ev.get("msg"),
            "pct": round(pct, 1),
            "overall": round((index + pct / 100) / count * 100, 1),
        }
        self.store.update(job_id, stage_index=index, progress=progress)
        self.bus.publish({"type": "progress", "job_id": job_id, **progress})

    def _artifact_view(self, art: dict) -> dict:
        path = Path(art["path"]).resolve()
        view = {k: v for k, v in art.items() if k != "path"}
        try:
            view["url"] = "/files/" + path.relative_to(self.jobs_dir.resolve()).as_posix()
        except ValueError:
            view["url"] = None
        return view

    def _publish_job(self, job: dict) -> None:
        self.bus.publish({"type": "job", "job": job})


def _force_remove(func, path, _exc) -> None:
    """rmtree helper: Windows refuses to delete read-only files; clear the flag and retry once."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _explain(outcome: Outcome, detail: str | None, stage: str) -> str:
    human = {
        Outcome.OOM_RAM: "RAM insuficiente",
        Outcome.OOM_VRAM: "VRAM insuficiente — tente a qualidade Draft ou feche apps que usam a GPU",
        Outcome.SYSTEM_RAM_LOW: "o sistema ficou sem RAM livre — feche outros programas",
        Outcome.TIMEOUT: "tempo limite excedido",
        Outcome.STALLED: "o worker parou de responder",
        Outcome.FAILED: "falhou",
    }.get(outcome, outcome.value)
    return f"{stage}: {human}" + (f" ({detail})" if detail else "")
