"""Quad retopology + automatic Cycles PBR rebake, done by a headless Blender.

params:
  input                mesh (.glb), textured or untextured
  target_faces         target quad count                               [4000]
  engine               "auto" | "quadriflow" | "instant_meshes"        ["auto"]
  texture_size         rebaked atlas resolution, 1024 | 2048           [2048]
  symmetry             enable X symmetry in QuadriFlow                 [false]
  preserve_sharp       preserve sharp creases in QuadriFlow            [true]
  blender_path         explicit blender.exe (else auto-detect)         [null]
  instant_meshes_path  explicit Instant Meshes binary (optional)       [null]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from _sdk.blender import blender_cmd, find_blender
from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

HERE = Path(__file__).resolve().parent

STEPS = [
    ("remesh:", 20, "Gerando malha quad"),
    ("uv:", 52, "Criando UVs limpos"),
    ("bake:", 64, "Reassando texturas PBR"),
    ("export:", 92, "Exportando .glb"),
]


def _find_instant_meshes(explicit: str | None = None) -> str | None:
    import shutil

    if explicit and Path(explicit).is_file():
        return str(Path(explicit))
    for name in ("Instant Meshes", "instant-meshes", "instant_meshes"):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def main(ctx: StageContext) -> dict:
    p = ctx.params
    from _sdk.ai import load_settings

    settings = load_settings()
    blender = find_blender(p.get("blender_path") or settings.get("blender_path"))
    if not blender:
        raise RuntimeError("Blender não encontrado. Instale o Blender 4.x ou informe o caminho em Ajustes.")

    out = ctx.out("model.glb")
    params_file = ctx.out("retopo_params.json")
    im_bin = _find_instant_meshes(p.get("instant_meshes_path") or settings.get("instant_meshes_path"))
    params_file.write_text(json.dumps({
        "target_faces": int(p.get("target_faces") or 4000),
        "engine": str(p.get("engine") or "auto"),
        "texture_size": int(p.get("texture_size") or 2048),
        "symmetry": bool(p.get("symmetry", False)),
        "preserve_sharp": bool(p.get("preserve_sharp", True)),
        "instant_meshes_path": im_bin,
        "out_dir": str(ctx.out_dir),
    }), encoding="utf-8")

    ctx.progress(5, label="Preparando malha", step=1, total=4)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        blender_cmd(blender, HERE / "retopo.py", p["input"], out, params_file),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", creationflags=flags,
    )
    result: dict = {}
    tail: list[str] = []

    def pump() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.rstrip()
            tail.append(line)
            del tail[:-50]
            if line.startswith("RETOPO_RESULT "):
                result.update(json.loads(line[len("RETOPO_RESULT "):]))
            elif line.startswith("RETOPO_LOG "):
                msg = line[len("RETOPO_LOG "):]
                ctx.log(msg)
                for marker, pct, label in STEPS:
                    if msg.startswith(marker):
                        step = 1 if pct < 50 else 2 if pct < 60 else 3 if pct < 90 else 4
                        ctx.progress(pct, label=label, step=step, total=4)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while proc.poll() is None:
        try:
            ctx.check_cancel()
        except BaseException:
            proc.kill()
            raise
        time.sleep(0.5)
    t.join(5)
    if proc.returncode != 0 or not result or not out.exists():
        print("\n".join(tail), file=sys.stderr)
        err = next((ln for ln in reversed(tail) if "Error" in ln or "RuntimeError" in ln), tail[-1] if tail else "")
        raise RuntimeError(f"o Blender falhou na retopologia: {err[:300]}")

    ctx.artifact(
        out, "mesh/glb",
        role="retopo",
        tris=result.get("tris", 0),
        verts=result.get("verts", 0),
        quads=result.get("quads", 0),
        quad_pct=result.get("quad_pct", 0.0),
        texture_size=result.get("texture_size", int(p.get("texture_size") or 2048)),
        maps=result.get("maps", []),
    )
    for fname, map_name in (
        ("albedo.png", "baseColor"),
        ("metallic_roughness.png", "metallicRoughness"),
        ("normal.png", "normal"),
    ):
        fp = ctx.out(fname)
        if fp.is_file():
            ctx.artifact(fp, "image/png", map=map_name)
    ctx.progress(100, label="Pronto", step=4, total=4)
    result["blender"] = blender
    return result


if __name__ == "__main__":
    run_stage(main)
