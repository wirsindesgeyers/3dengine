"""SQLite job store (WAL). Calls are sub-ms.

One connection is shared by the event loop and FastAPI's threadpool (sync routes), so every
public method holds a lock: sqlite3 connections must not be used by two threads at once.
"""

from __future__ import annotations

import json
import functools
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

STATUSES = ("queued", "running", "done", "failed", "cancelled")
_JSON_FIELDS = ("params", "progress", "result")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    created_at   REAL NOT NULL,
    status       TEXT NOT NULL,
    priority     INTEGER NOT NULL DEFAULT 0,
    pipeline     TEXT NOT NULL,
    title        TEXT,
    input_name   TEXT,
    params       TEXT NOT NULL DEFAULT '{}',
    stage_index  INTEGER,
    stage_count  INTEGER NOT NULL DEFAULT 0,
    progress     TEXT,
    error        TEXT,
    result       TEXT,
    started_at   REAL,
    finished_at  REAL
);
CREATE INDEX IF NOT EXISTS jobs_pick ON jobs (status, priority DESC, created_at);
CREATE TABLE IF NOT EXISTS projects (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    settings     TEXT NOT NULL DEFAULT '{}'
);
"""
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)

    return wrapper


class JobStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(jobs)")}
        if "project_id" not in cols:  # databases from before projects existed
            self._db.execute("ALTER TABLE jobs ADD COLUMN project_id TEXT")
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_project ON jobs (project_id, created_at)")

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ queries
    @_locked
    def create(
        self,
        job_id: str,
        pipeline: str,
        stage_count: int,
        params: dict,
        *,
        title: str | None = None,
        input_name: str | None = None,
        priority: int = 0,
        project_id: str | None = None,
    ) -> dict:
        now = time.time()
        self._db.execute(
            "INSERT INTO jobs (id, created_at, status, priority, pipeline, title, input_name, params, stage_count, project_id)"
            " VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?)",
            (job_id, now, priority, pipeline, title, input_name, json.dumps(params), stage_count, project_id),
        )
        if project_id:
            self._db.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return self.get(job_id)  # type: ignore[return-value]

    @_locked
    def get(self, job_id: str) -> dict | None:
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _decode(row) if row else None

    @_locked
    def list(self, limit: int = 200, project_id: str | None = None) -> list[dict]:
        if project_id:
            rows = self._db.execute("SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
                                    (project_id, limit)).fetchall()
        else:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [_decode(r) for r in rows]

    @_locked
    def next_queued(self) -> dict | None:
        row = self._db.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY priority DESC, created_at ASC LIMIT 1"
        ).fetchone()
        return _decode(row) if row else None

    @_locked
    def count(self, status: str) -> int:
        return self._db.execute("SELECT COUNT(*) FROM jobs WHERE status = ?", (status,)).fetchone()[0]

    @_locked
    def update(self, job_id: str, **fields: Any) -> dict:
        if not fields:
            return self.get(job_id)  # type: ignore[return-value]
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"bad status {fields['status']!r}")
        cols, vals = [], []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            vals.append(json.dumps(v) if k in _JSON_FIELDS and v is not None else v)
        self._db.execute(f"UPDATE jobs SET {', '.join(cols)} WHERE id = ?", (*vals, job_id))
        return self.get(job_id)  # type: ignore[return-value]

    @_locked
    def delete(self, job_id: str) -> bool:
        return self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,)).rowcount > 0

    @_locked
    def thread_job_ids(self, thread: str) -> list[str]:
        """The first job of a conversation thread and every version derived from it, newest first."""
        return [r[0] for r in self._db.execute(
            "SELECT id FROM jobs WHERE id = ? OR json_extract(params, '$.thread') = ? ORDER BY created_at DESC",
            (thread, thread))]

    @_locked
    def thread_in_use(self, thread: str) -> bool:
        """Any job left in this conversation thread (the first job or one derived from it)?"""
        row = self._db.execute(
            "SELECT 1 FROM jobs WHERE id = ? OR json_extract(params, '$.thread') = ? LIMIT 1", (thread, thread)
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------ projects
    @_locked
    def create_project(self, project_id: str, name: str, settings: dict) -> dict:
        now = time.time()
        self._db.execute("INSERT INTO projects (id, name, created_at, updated_at, settings) VALUES (?, ?, ?, ?, ?)",
                         (project_id, name, now, now, json.dumps(settings)))
        return self.get_project(project_id)  # type: ignore[return-value]

    @_locked
    def get_project(self, project_id: str) -> dict | None:
        row = self._db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._project_view(row) if row else None

    @_locked
    def list_projects(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [self._project_view(r) for r in rows]

    @_locked
    def update_project(self, project_id: str, *, name: str | None = None, settings: dict | None = None) -> dict | None:
        if name is not None:
            self._db.execute("UPDATE projects SET name = ? WHERE id = ?", (name, project_id))
        if settings is not None:
            self._db.execute("UPDATE projects SET settings = ? WHERE id = ?", (json.dumps(settings), project_id))
        self._db.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (time.time(), project_id))
        return self.get_project(project_id)

    @_locked
    def delete_project(self, project_id: str) -> bool:
        return self._db.execute("DELETE FROM projects WHERE id = ?", (project_id,)).rowcount > 0

    @_locked
    def project_job_ids(self, project_id: str) -> list[str]:
        return [r[0] for r in self._db.execute("SELECT id FROM jobs WHERE project_id = ?", (project_id,))]

    @_locked
    def orphan_job_ids(self) -> list[str]:
        return [r[0] for r in self._db.execute("SELECT id FROM jobs WHERE project_id IS NULL")]

    @_locked
    def assign_project(self, job_ids: list[str], project_id: str) -> None:
        self._db.executemany("UPDATE jobs SET project_id = ? WHERE id = ?", [(project_id, j) for j in job_ids])

    def _project_view(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["settings"] = json.loads(d["settings"] or "{}")
        pid = d["id"]
        d["count"] = self._db.execute("SELECT COUNT(*) FROM jobs WHERE project_id = ?", (pid,)).fetchone()[0]
        covers = []
        for r in self._db.execute(
            "SELECT id, input_name, result FROM jobs WHERE project_id = ? AND status = 'done'"
            " ORDER BY created_at DESC LIMIT 12", (pid,)
        ):
            res = json.loads(r["result"] or "{}")
            url = res.get("thumb_url")
            if not url and r["input_name"] and r["input_name"].lower().endswith(IMAGE_SUFFIXES):
                url = f"/files/{r['id']}/{r['input_name']}"
            url = url or res.get("image_url")
            if url and url not in covers:
                covers.append(url)
            if len(covers) == 4:
                break
        d["covers"] = covers
        return d

    @_locked
    def requeue_interrupted(self) -> list[str]:
        """Jobs left 'running' by a crash/reboot go back to the queue (batch survives restarts)."""
        ids = [r[0] for r in self._db.execute("SELECT id FROM jobs WHERE status = 'running'").fetchall()]
        self._db.execute(
            "UPDATE jobs SET status = 'queued', progress = NULL, stage_index = NULL, started_at = NULL"
            " WHERE status = 'running'"
        )
        return ids


def _decode(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k in _JSON_FIELDS:
        if d.get(k) is not None:
            d[k] = json.loads(d[k])
    return d
