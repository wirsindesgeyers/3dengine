"""Loads worker definitions from workers/<name>/worker.toml.

worker.toml keys (paths relative to the worker folder unless absolute):
    name, entry, env                # env = name of a venv under workers/envs/
    external = "pixal3d"            # instead of env: the venv of an install outside the repo (core/pixal3d.py)
    inputs, outputs                 # type tags used by the pipeline planner
    ram_soft_limit_mb, ram_hard_limit_mb, timeout_s, stall_timeout_s
    [env_vars]                      # extra environment variables
    pythonpath = ["../third_party/Hunyuan3D-2"]
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .. import settings as settingsmod
from ..config import ENVS_DIR, REPO_ROOT, STORAGE_DIR, WORKERS_DIR  # noqa: F401 (re-exported)
from ..core import pixal3d
from .manager import WorkerSpec, python_of_venv


@dataclass(frozen=True)
class WorkerDef:
    spec: WorkerSpec
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    folder: Path


def load_worker(name: str) -> WorkerDef:
    folder = WORKERS_DIR / name
    cfg = tomllib.loads((folder / "worker.toml").read_text(encoding="utf-8"))
    extra: dict[str, str] = {}
    if cfg.get("external") == "pixal3d":
        if name == "texture_pbr":
            raw_t2 = os.environ.get(pixal3d.TRELLIS2_HOME_ENV) or str(settingsmod.load().get("trellis2_path") or "").strip().strip('"')
            root = Path(raw_t2) if raw_t2 else pixal3d.home(settingsmod.load())
        else:
            root = pixal3d.home(settingsmod.load())
        python = python_of_venv(root / "venv")
        hint = "see docs/PIXAL3D.md"
        extra["PIXAL3D_HOME"] = str(root)
    else:
        env_name = cfg.get("env", name)
        python = python_of_venv(ENVS_DIR / env_name / ".venv")
        hint = f"run: uv sync in workers/envs/{env_name}"
    if not python.exists():
        raise FileNotFoundError(f"venv for worker '{name}' not found: {python} ({hint})")

    pythonpath = [str(WORKERS_DIR)] + [str((folder / p).resolve()) for p in cfg.get("pythonpath", [])]
    env = {
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "HARNESS_STORAGE": str(STORAGE_DIR),
        "HF_HOME": str(STORAGE_DIR / "hf_cache"),
        **extra,
        **{k: str(v) for k, v in cfg.get("env_vars", {}).items()},
    }
    spec = WorkerSpec(
        name=cfg.get("name", name),
        python=python,
        entry=folder / cfg.get("entry", "main.py"),
        ram_soft_limit_mb=int(cfg.get("ram_soft_limit_mb", 9000)),
        ram_hard_limit_mb=cfg.get("ram_hard_limit_mb", 11000),
        timeout_s=float(cfg.get("timeout_s", 3600)),
        stall_timeout_s=cfg.get("stall_timeout_s"),
        env=env,
        cwd=folder,
    )
    return WorkerDef(spec, tuple(cfg.get("inputs", [])), tuple(cfg.get("outputs", [])), folder)

