"""Paths and limits shared by the orchestrator."""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKERS_DIR = REPO_ROOT / "workers"
ENVS_DIR = WORKERS_DIR / "envs"
STORAGE_DIR = REPO_ROOT / "storage"
JOBS_DIR = STORAGE_DIR / "jobs"
DB_PATH = STORAGE_DIR / "db" / "harness.sqlite"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

MAX_UPLOAD_MB = 50
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MESH_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}


def code_fingerprint() -> str:
    """Short hash of the backend's source as it is on disk. A server that started before an update still
    reports the old one, which is how the MCP server and CLI can tell it needs a restart."""
    digest = hashlib.sha1()
    root = Path(__file__).resolve().parent
    for f in sorted(root.rglob("*.py")):
        digest.update(f.relative_to(root).as_posix().encode())
        digest.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]
