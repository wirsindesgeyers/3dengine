"""Paths and limits shared by the orchestrator."""

from __future__ import annotations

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
