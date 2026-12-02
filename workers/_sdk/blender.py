"""Locate and run a headless Blender (stdlib only; used by workers and the backend)."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path


def find_blender(configured: str | None = None) -> str | None:
    """Explicit setting > $BLENDER_PATH > newest install under Program Files > blender.exe on PATH."""
    for cand in (configured, os.environ.get("BLENDER_PATH")):
        if cand and Path(cand).is_file():
            return str(Path(cand))
    roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", "")]
    found: list[str] = []
    for root in filter(None, roots):
        found += glob.glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe"))
    found += glob.glob(os.path.expanduser(r"~\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Steam\steamapps\common\Blender\blender.exe"))
    if not found:
        # last resort: PATH, but only a real executable (npm and other tools install
        # "blender.cmd" shims that are not Blender)
        on_path = shutil.which("blender")
        return on_path if on_path and on_path.lower().endswith("blender.exe") else None

    def version(p: str) -> tuple:
        name = Path(p).parent.name.replace("Blender", "").strip()
        try:
            return tuple(int(x) for x in name.split("."))
        except ValueError:
            return (0,)

    return max(found, key=version)


def blender_cmd(blender: str, script: str | Path, *args: str) -> list[str]:
    return [blender, "-b", "--factory-startup", "--python", str(script), "--", *map(str, args)]


def run_blender(blender: str, script: str | Path, *args: str, timeout: float = 600) -> subprocess.CompletedProcess:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(blender_cmd(blender, script, *args), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, creationflags=flags)
