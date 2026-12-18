"""Pixal3D: the optional second engine (image -> textured 3D with colour on every side).

It is installed by hand, outside this repository's environments (docs/PIXAL3D.md), as a folder with

    <home>/app    the Windows fork with the staged engine, its weights in app/models
    <home>/venv   its own Python environment

`<home>` comes from the env var HARNESS_PIXAL3D_HOME, else the `pixal3d_path` setting, else
storage/pixal3d. Nothing here imports torch.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import STORAGE_DIR
from ..workers.manager import python_of_venv

HOME_ENV = "HARNESS_PIXAL3D_HOME"
ENGINES = ("auto", "hunyuan", "pixal3d")
# what "auto" sends to Pixal3D: where it measured better (faces, hair, sides and back). Flat objects,
# packaging, text and labels were measured better on the default engine.
AUTO_KINDS = ("character", "creature")
RESOLUTION = 1536  # the staged engine lowers it by itself when the card or the RAM cannot take a shape
MIN_FREE_DISK_GB = 3.0  # the decoded mesh waits on disk between the two stages
# "retro look" grids for its texture atlas (many small islands): the defaults of texture_style erase eyes there
STYLE_PIXELS = {"psx": 384, "pixel": 256, "lowres": 512}


def home(settings: dict | None = None) -> Path:
    raw = os.environ.get(HOME_ENV) or str((settings or {}).get("pixal3d_path") or "").strip().strip('"')
    return Path(raw) if raw else STORAGE_DIR / "pixal3d"


def snapshot(root: Path) -> Path | None:
    """The downloaded model folder (the one with pipeline.json)."""
    snaps = root / "app" / "models" / "hub" / "models--TencentARC--Pixal3D" / "snapshots"
    return next((s for s in sorted(snaps.glob("*")) if (s / "pipeline.json").is_file()), None)


def status(settings: dict | None = None) -> dict:
    root = home(settings)
    missing = []
    if not python_of_venv(root / "venv").is_file():
        missing.append("ambiente Python (venv)")
    if not (root / "app" / "pixal3d" / "staged" / "engine.py").is_file():
        missing.append("código com o motor em partes (app/pixal3d/staged)")
    if snapshot(root) is None:
        missing.append("pesos (app/models)")
    return {"available": not missing, "path": str(root), "missing": missing}


def unavailable_message(st: dict) -> str:
    return (f"o Pixal3D não está instalado em {st['path']} (falta: {', '.join(st['missing'])}). "
            "Veja docs/PIXAL3D.md ou informe a pasta em Ajustes.")


def resolve_engine(requested: str | None, *, available: bool, texture: bool, preset: str = "", paint: str = "",
                   has_views: bool = False, mesh_input: bool = False, cut_out_possible: bool = True) -> str:
    """-> "hunyuan" or "pixal3d". An explicit "pixal3d" that cannot work raises ValueError; "auto" falls
    back to the default engine instead."""
    requested = requested or "auto"
    if requested not in ENGINES:
        raise ValueError(f"engine deve ser um de {', '.join(ENGINES)}")
    if requested == "hunyuan":
        return "hunyuan"
    blocker = None
    if mesh_input:
        blocker = "o Pixal3D parte de uma imagem, não de uma malha"
    elif has_views:
        blocker = "o Pixal3D usa uma imagem só: as vistas multivista ficam no motor padrão"
    elif paint == "faces":
        blocker = "a pintura por face é do motor padrão"
    elif not texture:
        blocker = "o Pixal3D sempre gera com textura"
    elif not cut_out_possible:
        blocker = "o Pixal3D precisa do fundo removido (use remove_bg=auto)"
    if requested == "pixal3d":
        if blocker:
            raise ValueError(blocker)
        return "pixal3d"
    return "pixal3d" if available and not blocker and preset in AUTO_KINDS else "hunyuan"


# ---------------------------------------------------------------- advice: tell the agent when the other engine is better
INSTALL_STEPS = (
    "git clone https://github.com/IgorAherne/Pixal3D <home>/app; git -C <home>/app checkout e325e0c; "
    "py -3.11 -m venv <home>/venv; <home>/venv/Scripts/python.exe <home>/app/install.py"
)
# share of the texture atlas some camera saw; under it the default engine's back is mostly an average. Measured on 5 photos
# (2026-12-18): firewood 0.44 and gas nozzle 0.55 were better in Pixal3D; pump 0.60, VCR 0.78, VHS 0.75 better in the default.
SMEARED_BELOW = 0.58


def install_info(st: dict | None = None) -> dict:
    """What to download and where, for an agent (or person) that sees Pixal3D is not installed."""
    st = st or status()
    return {
        "recommended_for": list(AUTO_KINDS),
        "why": "Characters and creatures come out with clean faces, hair, sides and back; the default engine paints "
               "what the picture does not show as a blurred average of colours.",
        "needs": "Windows, NVIDIA GPU with 8 GB (CUDA 12.8), 16 GB RAM, ~40 GB disk (26 GB of weights), Python 3.11",
        "steps": INSTALL_STEPS.replace("<home>", st["path"]),
        "missing": st["missing"],
        "doc": "docs/PIXAL3D.md",
    }


def advice_for_job(job: dict) -> dict | None:
    """Should this finished model have been made by Pixal3D? None when it was or when there is no reason to think so.
    Reasons: a character/creature on the default engine, or a default-engine texture whose unseen part (the sides and
    back) was mostly filled by averaging. `how` is what to call; whether it is installed is `get_status().pixal3d`."""
    res = job.get("result") or {}
    if job.get("status") != "done" or any(s.get("worker", "").startswith("pixal3d") for s in res.get("stages", [])):
        return None
    params = job.get("params") or {}
    metrics = res.get("metrics") or {}
    seen = metrics.get("texture_seen")
    reasons = []
    if params.get("preset") in AUTO_KINDS and params.get("texture") is not False:
        reasons.append(f"it is a {params['preset']}: Pixal3D gives clean sides and back")
    if isinstance(seen, (int, float)) and seen < SMEARED_BELOW and params.get("paint") != "faces":
        reasons.append(f"only {seen:.0%} of its texture was seen by a camera, the rest is a blurred colour average")
    if not reasons:
        return None
    return {
        "engine": "pixal3d",
        "why": "; ".join(reasons),
        "how": "Worth a try, not a certainty (boxy or flat hard-surface things are often better in the default engine): "
               "regenerate_model(job_id, engine='pixal3d') and compare with compare_models. If get_status().pixal3d.available "
               "is false it is not installed: tell the user and give get_status().pixal3d.install (steps, size, needs).",
    }
