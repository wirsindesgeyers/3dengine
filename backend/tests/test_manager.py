"""Isolation tests for WorkerManager using the synthetic worker (no GPU needed)."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import psutil
import pytest

from app.workers.manager import ManagerConfig, Outcome, WorkerManager, WorkerSpec

ROOT = Path(__file__).resolve().parents[2]
DUMMY = ROOT / "workers" / "dummy" / "main.py"


def spec(**kw) -> WorkerSpec:
    base = dict(name="dummy", python=Path(sys.executable), entry=DUMMY, timeout_s=60)
    base.update(kw)
    return WorkerSpec(**base)


def manager(**kw) -> WorkerManager:
    return WorkerManager(ManagerConfig(poll_interval_s=0.1, cancel_grace_s=kw.pop("grace", 3.0), **kw))


def run(coro):
    return asyncio.run(coro)


def test_ok_run_streams_progress_and_artifacts(tmp_path):
    events: list[dict] = []
    res = run(manager().run_stage(spec(), tmp_path, {"steps": 5, "noisy": True}, events.append))
    assert res.outcome is Outcome.OK, res
    assert res.exit_code == 0
    progress = [e for e in events if e["type"] == "progress"]
    assert [e["step"] for e in progress] == [1, 2, 3, 4, 5]
    assert progress[-1]["pct"] == 100.0
    assert res.artifacts and Path(res.artifacts[0]["path"]).read_text() == "ok"
    assert res.data["steps"] == 5
    # library prints went to stderr, not into the protocol
    assert any("library noise" in line for line in res.log_tail)
    assert (tmp_path / "events.jsonl").exists()


def test_crash_reports_error_and_traceback(tmp_path):
    res = run(manager().run_stage(spec(), tmp_path, {"steps": 5, "crash_at": 2}))
    assert res.outcome is Outcome.FAILED
    assert res.exit_code == 1
    assert "synthetic crash" in (res.error or "")
    assert any("Traceback" in line for line in res.log_tail)


def test_graceful_cancel(tmp_path):
    async def go():
        m = manager()
        task = asyncio.create_task(m.run_stage(spec(), tmp_path, {"steps": 200, "step_s": 0.05}))
        await asyncio.sleep(1.0)
        assert m.busy
        t0 = time.monotonic()
        assert await m.cancel()
        res = await task
        return res, time.monotonic() - t0

    res, took = run(go())
    assert res.outcome is Outcome.CANCELLED
    assert res.exit_code == 5  # worker exited by itself via the cancel flag
    assert took < 2.0


def test_hard_cancel_kills_whole_tree(tmp_path):
    async def go():
        m = manager(grace=1.0)
        task = asyncio.create_task(
            m.run_stage(spec(), tmp_path, {"steps": 400, "step_s": 0.05, "ignore_cancel": True, "spawn_child": True})
        )
        await asyncio.sleep(1.5)
        await m.cancel()
        return await task

    res = run(go())
    assert res.outcome is Outcome.CANCELLED
    assert res.exit_code != 5  # it ignored the flag, so it was killed
    child_pid = int((tmp_path / "child.pid").read_text())
    time.sleep(0.3)
    assert not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE


def test_soft_ram_limit(tmp_path):
    s = spec(ram_soft_limit_mb=400, ram_hard_limit_mb=None)
    res = run(manager().run_stage(s, tmp_path, {"steps": 40, "step_s": 0.1, "alloc_mb": 50}))
    assert res.outcome is Outcome.OOM_RAM
    assert "soft limit" in (res.error or "")
    # killed near the limit; the ceiling is loose because reading USS slows down a lot when the
    # test machine itself is short of RAM (the dummy keeps allocating 500 MB/s meanwhile)
    assert 380 < res.peak_ram_mb < 2000


@pytest.mark.skipif(sys.platform != "win32", reason="Job Object is Windows-only")
def test_hard_ram_limit_job_object(tmp_path):
    s = spec(ram_soft_limit_mb=100_000, ram_hard_limit_mb=300)
    m = manager(vram_commit_allowance_mb=0)
    res = run(m.run_stage(s, tmp_path, {"steps": 40, "step_s": 0.02, "alloc_mb": 50}))
    assert res.outcome is Outcome.OOM_RAM, (res.outcome, res.error, res.log_tail[-5:])
    assert res.exit_code == 3  # worker caught MemoryError itself
    assert res.peak_commit_mb <= 320


def test_commit_ceiling_includes_vram_allowance():
    m = manager(vram_commit_allowance_mb=8192)
    assert m._commit_ceiling(spec(ram_hard_limit_mb=11000)) == 19192
    assert m._commit_ceiling(spec(ram_hard_limit_mb=None)) is None


def test_timeout(tmp_path):
    res = run(manager().run_stage(spec(timeout_s=1.0), tmp_path, {"steps": 400, "step_s": 0.05}))
    assert res.outcome is Outcome.TIMEOUT
    assert res.duration_s < 4


def test_stall_detection(tmp_path):
    res = run(manager().run_stage(spec(stall_timeout_s=1.0), tmp_path, {"steps": 2, "step_s": 10}))
    assert res.outcome is Outcome.STALLED


def test_only_one_worker_alive_at_a_time(tmp_path):
    windows: list[tuple[float, float]] = []

    async def one(m, i):
        t0 = time.monotonic()
        res = await m.run_stage(spec(), tmp_path / str(i), {"steps": 4, "step_s": 0.1})
        windows.append((t0, time.monotonic(), res.duration_s))
        return res

    async def go():
        m = manager()
        return await asyncio.gather(*(one(m, i) for i in range(3)))

    results = run(go())
    assert all(r.ok for r in results)
    # Serialized: total wall time ~ sum of the stage durations, not the max.
    total = max(w[1] for w in windows) - min(w[0] for w in windows)
    assert total >= sum(w[2] for w in windows) * 0.95
