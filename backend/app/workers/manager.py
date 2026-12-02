"""Ephemeral worker manager: spawn -> monitor -> kill, one GPU worker at a time.

Invariants:
- At most one worker process tree is alive at any moment (``_gpu_lock``).
- No model ever lives in this process: each stage is a fresh subprocess that loads,
  computes, writes artifacts to disk and exits, so the OS reclaims 100% of RAM/VRAM.
- Every exit path (ok, crash, cancel, timeout, RAM guard) ends with the whole process
  tree dead and, when a GPU probe is available, a "VRAM fence" before returning.

Worker protocol (see workers/_sdk/harness.py): one JSON object per stdout line.
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

import psutil

from ..telemetry import GpuProbe, system_snapshot
from .winjob import IS_WINDOWS, WorkerJob

MB = 1024 * 1024

# Exit codes shared with workers/_sdk/harness.py
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_OOM_RAM = 3
EXIT_OOM_VRAM = 4
EXIT_CANCELLED = 5
EXIT_KILLED = 0xDEAD  # used by TerminateJobObject

_CREATE_NO_WINDOW = 0x08000000

EventSink = Callable[[dict], Awaitable[None] | None]


class Outcome(str, enum.Enum):
    OK = "ok"
    FAILED = "failed"
    CANCELLED = "cancelled"
    OOM_RAM = "oom_ram"
    OOM_VRAM = "oom_vram"
    TIMEOUT = "timeout"
    STALLED = "stalled"
    SYSTEM_RAM_LOW = "system_ram_low"


_EXIT_TO_OUTCOME = {
    EXIT_OK: Outcome.OK,
    EXIT_OOM_RAM: Outcome.OOM_RAM,
    EXIT_OOM_VRAM: Outcome.OOM_VRAM,
    EXIT_CANCELLED: Outcome.CANCELLED,
}


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    python: Path  # interpreter of the worker's isolated venv
    entry: Path  # worker main.py
    ram_soft_limit_mb: int = 9000  # watchdog: USS (physical, process-private RAM) of the whole tree
    ram_hard_limit_mb: int | None = 11000  # host part of the Job Object commit ceiling (see ManagerConfig)
    timeout_s: float = 3600.0
    stall_timeout_s: float | None = None  # kill if no output line for this long
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: Path | None = None


@dataclass
class ManagerConfig:
    # kill the worker before the OS starts thrashing (HARNESS_MIN_FREE_MB overrides; 0 = off)
    min_system_free_mb: int = field(default_factory=lambda: int(os.environ.get("HARNESS_MIN_FREE_MB", "1200")))
    poll_interval_s: float = 0.5
    telemetry_interval_s: float = 2.0
    cancel_grace_s: float = 5.0
    vram_fence_timeout_s: float = 15.0
    vram_fence_tolerance_mb: float = 256.0
    log_tail_lines: int = 200
    max_line_bytes: int = 1 << 20
    # On Windows/WDDM every MB of VRAM a process allocates is ALSO charged 1:1 to its host
    # commit (private bytes), while physical RAM does not move. The Job Object limits commit,
    # so its ceiling is ram_hard_limit_mb + this allowance. None => total VRAM of the GPU.
    vram_commit_allowance_mb: int | None = None


@dataclass
class StageResult:
    worker: str
    outcome: Outcome
    exit_code: int | None
    duration_s: float
    peak_ram_mb: float  # USS: physical RAM private to the worker tree (what causes swapping)
    peak_commit_mb: float  # private bytes: host RAM + (on WDDM) VRAM allocations
    artifacts: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    error: str | None = None
    log_tail: list[str] = field(default_factory=list)
    vram_leak_mb: float | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.OK


@dataclass
class _Run:
    spec: WorkerSpec
    proc: asyncio.subprocess.Process
    job: WorkerJob
    stage_dir: Path
    cancel_flag: Path
    events_file: Any
    on_event: EventSink | None
    started: float = field(default_factory=time.monotonic)
    last_output: float = field(default_factory=time.monotonic)
    kill_reason: Outcome | None = None
    hard_limit_mb: int | None = None
    peak_ram_mb: float = 0.0
    peak_commit_mb: float = 0.0
    artifacts: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    error: str | None = None
    exited: asyncio.Event = field(default_factory=asyncio.Event)
    seen: dict = field(default_factory=dict)  # pid -> psutil.Process, for the no-job fallback
    log_tail: deque = field(default_factory=lambda: deque(maxlen=200))


class WorkerManager:
    def __init__(self, config: ManagerConfig | None = None, gpu: GpuProbe | None = None) -> None:
        self.cfg = config or ManagerConfig()
        self.gpu = gpu
        self._gpu_lock = asyncio.Lock()
        self._current: _Run | None = None

    # ------------------------------------------------------------------ public API

    @property
    def busy(self) -> bool:
        return self._current is not None

    @property
    def current_worker(self) -> str | None:
        return self._current.spec.name if self._current else None

    async def run_stage(
        self,
        spec: WorkerSpec,
        stage_dir: Path,
        params: Mapping[str, Any],
        on_event: EventSink | None = None,
    ) -> StageResult:
        async with self._gpu_lock:
            return await self._run_locked(spec, Path(stage_dir), dict(params), on_event)

    async def cancel(self) -> bool:
        """Graceful cancel (cancel.flag), then hard kill of the whole tree after the grace period."""
        run = self._current
        if run is None:
            return False
        if run.kill_reason is None:
            run.kill_reason = Outcome.CANCELLED
        try:
            run.cancel_flag.touch()
        except OSError:
            pass
        try:
            await asyncio.wait_for(run.exited.wait(), self.cfg.cancel_grace_s)
        except asyncio.TimeoutError:
            self._kill(run, Outcome.CANCELLED)
        return True

    # ------------------------------------------------------------------ internals

    async def _run_locked(
        self, spec: WorkerSpec, stage_dir: Path, params: dict, on_event: EventSink | None
    ) -> StageResult:
        stage_dir.mkdir(parents=True, exist_ok=True)
        cancel_flag = stage_dir / "cancel.flag"
        cancel_flag.unlink(missing_ok=True)
        input_path = stage_dir / "input.json"
        input_path.write_text(
            json.dumps({"stage_dir": str(stage_dir), "cancel_flag": str(cancel_flag), "params": params}),
            encoding="utf-8",
        )
        vram_baseline = self.gpu.used_mb() if self.gpu else None

        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **spec.env}
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True

        hard_limit = self._commit_ceiling(spec)
        job = WorkerJob(hard_limit)
        proc = await asyncio.create_subprocess_exec(
            str(spec.python),
            "-u",
            str(spec.entry),
            str(input_path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(spec.cwd or spec.entry.parent),
            env=env,
            limit=self.cfg.max_line_bytes,
            **kwargs,
        )
        try:
            job.assign(proc.pid)
        except OSError:
            # No job (non-Windows, or a restrictive parent job): fall back to psutil tree tracking.
            job.close()
            job = _NullJob()

        events_file = open(stage_dir / "events.jsonl", "a", encoding="utf-8")
        run = _Run(spec, proc, job, stage_dir, cancel_flag, events_file, on_event)
        run.hard_limit_mb = hard_limit
        run.log_tail = deque(maxlen=self.cfg.log_tail_lines)
        self._current = run
        await self._emit(run, {"type": "stage_started", "pid": proc.pid, "params": params})

        readers = [
            asyncio.create_task(self._read_stdout(run)),
            asyncio.create_task(self._read_stderr(run)),
        ]
        watchdog = asyncio.create_task(self._watchdog(run))
        try:
            try:
                returncode = await asyncio.wait_for(proc.wait(), spec.timeout_s)
            except asyncio.TimeoutError:
                self._kill(run, Outcome.TIMEOUT)
                returncode = await proc.wait()
            run.exited.set()
            await asyncio.wait(readers, timeout=5)
        except BaseException:
            # Orchestrator task cancelled/crashed: never leave an orphan worker behind.
            self._kill(run, Outcome.CANCELLED)
            raise
        finally:
            watchdog.cancel()
            for t in readers:
                t.cancel()
            job_peak = job.peak_memory_mb()
            had_job = job.active
            job.close()  # KILL_ON_JOB_CLOSE: any surviving grandchild dies here
            if not had_job:
                # Root is gone, so its orphans are no longer its children: kill what the watchdog saw.
                _kill_procs([p for p in run.seen.values() if p.pid != proc.pid])
            self._current = None

        outcome = self._classify(run, returncode, job_peak)
        if job_peak:
            run.peak_commit_mb = max(run.peak_commit_mb, job_peak)

        leak = await self._vram_fence(vram_baseline)
        result = StageResult(
            worker=spec.name,
            outcome=outcome,
            exit_code=returncode,
            duration_s=round(time.monotonic() - run.started, 3),
            peak_ram_mb=round(run.peak_ram_mb, 1),
            peak_commit_mb=round(run.peak_commit_mb, 1),
            artifacts=run.artifacts,
            data=run.data,
            error=run.error,
            log_tail=list(run.log_tail),
            vram_leak_mb=leak,
        )
        await self._emit(
            run,
            {
                "type": "stage_finished",
                "outcome": outcome.value,
                "exit_code": returncode,
                "duration_s": result.duration_s,
                "peak_ram_mb": result.peak_ram_mb,
                "peak_commit_mb": result.peak_commit_mb,
                "vram_leak_mb": leak,
            },
        )
        events_file.close()
        return result

    def _classify(self, run: _Run, returncode: int | None, job_peak: float | None) -> Outcome:
        if run.kill_reason is not None:
            return run.kill_reason
        if returncode in _EXIT_TO_OUTCOME:
            return _EXIT_TO_OUTCOME[returncode]
        # Hit the Job Object ceiling but died before reporting MemoryError (e.g. native crash).
        limit = run.hard_limit_mb
        if limit and job_peak and job_peak >= limit * 0.97:
            return Outcome.OOM_RAM
        return Outcome.FAILED

    def _commit_ceiling(self, spec: WorkerSpec) -> int | None:
        if not spec.ram_hard_limit_mb:
            return None
        allowance = self.cfg.vram_commit_allowance_mb
        if allowance is None:
            total = self.gpu.snapshot().get("vram_total_mb") if self.gpu else None
            allowance = int(total) if total else 8192
        return spec.ram_hard_limit_mb + allowance

    def _kill(self, run: _Run, reason: Outcome) -> None:
        if run.kill_reason is None:
            run.kill_reason = reason
        if run.job.active:
            run.job.terminate(EXIT_KILLED)
        else:
            _kill_tree(run.proc.pid)

    async def _emit(self, run: _Run, event: dict) -> None:
        event = {"worker": run.spec.name, "t": round(time.time(), 3), **event}
        try:
            run.events_file.write(json.dumps(event, default=str) + "\n")
            run.events_file.flush()
        except (OSError, ValueError):
            pass
        if run.on_event is not None:
            try:
                res = run.on_event(event)
                if inspect.isawaitable(res):
                    await res
            except Exception:  # a broken UI sink must never kill a GPU job
                pass

    async def _read_stdout(self, run: _Run) -> None:
        assert run.proc.stdout is not None
        while True:
            try:
                raw = await run.proc.stdout.readline()
            except ValueError:  # line longer than max_line_bytes
                continue
            if not raw:
                return
            run.last_output = time.monotonic()
            line = raw.decode("utf-8", "replace").rstrip()
            if not line:
                continue
            event: dict | None = None
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict) and isinstance(parsed.get("type"), str):
                        event = parsed
                except json.JSONDecodeError:
                    pass
            if event is None:
                event = {"type": "log", "level": "info", "msg": line}
            kind = event["type"]
            if kind == "artifact":
                run.artifacts.append({k: v for k, v in event.items() if k != "type"})
            elif kind == "result":
                data = event.get("data")
                run.data = data if isinstance(data, dict) else {"value": data}
            elif kind == "error":
                run.error = str(event.get("msg", ""))
            await self._emit(run, event)

    async def _read_stderr(self, run: _Run) -> None:
        assert run.proc.stderr is not None
        while True:
            try:
                raw = await run.proc.stderr.readline()
            except ValueError:
                continue
            if not raw:
                return
            run.last_output = time.monotonic()
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                run.log_tail.append(line)
                await self._emit(run, {"type": "log", "level": "stderr", "msg": line})

    async def _watchdog(self, run: _Run) -> None:
        spec, cfg = run.spec, self.cfg
        last_telemetry = 0.0
        while run.proc.returncode is None:
            await asyncio.sleep(cfg.poll_interval_s)
            procs = _tree(run.proc.pid)
            for p in procs:
                run.seen.setdefault(p.pid, p)
            ram, commit = _tree_memory_mb(procs)
            run.peak_ram_mb = max(run.peak_ram_mb, ram)
            run.peak_commit_mb = max(run.peak_commit_mb, commit)
            avail = psutil.virtual_memory().available / MB
            now = time.monotonic()

            if ram > spec.ram_soft_limit_mb:
                run.error = f"worker tree used {ram:.0f} MB RAM > soft limit {spec.ram_soft_limit_mb} MB"
                self._kill(run, Outcome.OOM_RAM)
            elif avail < cfg.min_system_free_mb:
                run.error = f"system free RAM {avail:.0f} MB < floor {cfg.min_system_free_mb} MB"
                self._kill(run, Outcome.SYSTEM_RAM_LOW)
            elif spec.stall_timeout_s and now - run.last_output > spec.stall_timeout_s:
                run.error = f"no output for {spec.stall_timeout_s:.0f}s"
                self._kill(run, Outcome.STALLED)

            if now - last_telemetry >= cfg.telemetry_interval_s:
                last_telemetry = now
                snap = {
                    "type": "telemetry",
                    "worker_ram_mb": round(ram),
                    "worker_commit_mb": round(commit),
                    **system_snapshot(),
                }
                if self.gpu:
                    snap.update(self.gpu.snapshot())
                await self._emit(run, snap)

    async def _vram_fence(self, baseline: float | None) -> float | None:
        """Wait until device VRAM is back to the pre-stage baseline. Returns leaked MB, or None."""
        if self.gpu is None or baseline is None:
            return None
        deadline = time.monotonic() + self.cfg.vram_fence_timeout_s
        used = self.gpu.used_mb()
        while used is not None and used > baseline + self.cfg.vram_fence_tolerance_mb:
            if time.monotonic() > deadline:
                return round(used - baseline, 1)
            await asyncio.sleep(0.25)
            used = self.gpu.used_mb()
        return None


class _NullJob:
    """Placeholder when AssignProcessToJobObject failed (e.g. restrictive parent job)."""

    active = False

    def terminate(self, exit_code: int) -> None: ...
    def peak_memory_mb(self) -> None:
        return None

    def close(self) -> None: ...


def _tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _tree_memory_mb(procs: list[psutil.Process]) -> tuple[float, float]:
    """(ram, commit) for the tree.

    ram    = USS: physical pages private to the process. Excludes mmap'd (file-backed,
             evictable) weights and the WDDM commit charge for VRAM. This is what actually
             pushes the machine into swap, so the soft limit uses it. ~25 ms per 3 GB.
    commit = private bytes: host allocations + VRAM allocations on WDDM.
    """
    ram = commit = 0
    for p in procs:
        try:
            mi = p.memory_full_info()
            ram += getattr(mi, "uss", mi.rss)
            commit += getattr(mi, "private", mi.rss)
        except psutil.AccessDenied:
            try:
                mi = p.memory_info()
                ram += mi.rss
                commit += getattr(mi, "private", mi.rss)
            except psutil.Error:
                pass
        except psutil.Error:
            pass
    return ram / MB, commit / MB


def _kill_procs(procs: list[psutil.Process]) -> None:
    alive = []
    for p in reversed(procs):
        try:
            if p.is_running():  # is_running() also guards against PID reuse
                p.kill()
                alive.append(p)
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5)


def _kill_tree(pid: int) -> None:
    _kill_procs(_tree(pid))


def python_of_venv(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
