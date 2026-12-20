"""Automatic skeleton + skinning + test animations, done by a headless Blender.

params:
  input         mesh (.glb), ideally textured, standing upright
  animations    add the test clips  [true]: Idle Walk Run Jump Crouch (move), Wave Point Cheer
                Nod HeadShake LookAround Dance (gesture), Attack Kick Hit Fall (action),
                RangeOfMotion (every joint in turn); the result's `clips` lists them with
                group, loop and length
  regions       [{"box": [u0,v0,u1,v1], "follow": bone|"torso"|"not_arms"|"not_legs"}]: parts
                of the front body map that must follow one bone (0..1, top-left origin)
  rigid_islands loose pieces (wisps, props, hats) follow where they attach  [true]
  arm_lift      "normal" | "low": how high the test animations raise the arms
  rig_type      "auto" | "humanoid" | "bird" | "quadruped" | "serpent"  ["auto"]
  ai_rig        use the configured `vision` LLM to refine rig type, joints, wings, and hats [true]
  ref_images    optional 2D reference image paths passed to Vision rigging  [[]]
  preset        model kind hint ("character"|"creature"|...)    [""]
  blender_path  explicit blender.exe (else auto-detect)             [null]

By default (`rig_type="auto"`), the script analyses the 3D ground footprint, front X-Z
silhouette, and side Y-Z profile to pick a humanoid (R15-like), bird (2 legs, horizontal
body, wings, tail, neck/head), quadruped (4 legs, spine, neck/head, tail), or serpent (a long
limbless tube: head + 14-28 body bones along its geodesic centerline) skeleton.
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

STEPS = [  # (log marker, pct, label)
    ("proxy:", 45, "Calculando pesos"),
    ("weights:", 70, "Criando animações"),
]


def main(ctx: StageContext) -> dict:
    p = ctx.params
    from _sdk.ai import load_settings

    blender = find_blender(p.get("blender_path") or load_settings().get("blender_path"))
    if not blender:
        raise RuntimeError("Blender não encontrado. Instale o Blender 4.x ou informe o caminho em Ajustes.")
    out = ctx.out("rigged.glb")
    params_file = ctx.out("rig_params.json")
    params_file.write_text(json.dumps({
        "animations": p.get("animations", True),
        "regions": p.get("regions") or [],
        "rigid_islands": p.get("rigid_islands", True),
        "arm_lift": p.get("arm_lift") or "normal",
        "rig_type": p.get("rig_type") or "auto",
        "ai_rig": p.get("ai_rig", True),
        "guidance": p.get("guidance") or None,
        "ref_images": p.get("ref_images") or [],
        "preset": p.get("preset") or "",
        "body_map_png": str(ctx.out("body_map.png")),
        "side_map_png": str(ctx.out("side_map.png")),
        "back_map_png": str(ctx.out("back_map.png")),
        "poses_png": str(ctx.out("poses.png")),
        "anim_intensity": float(p.get("anim_intensity", 1.0)),
    }), encoding="utf-8")

    ctx.progress(5, label="Analisando o corpo", step=1, total=3)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(blender_cmd(blender, HERE / "rig.py", p["input"], out, params_file),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=flags)
    result: dict = {}
    tail: list[str] = []

    def pump() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.rstrip()
            tail.append(line)
            del tail[:-40]
            if line.startswith("RIG_RESULT "):
                result.update(json.loads(line[len("RIG_RESULT "):]))
            elif line.startswith("RIG_LOG "):
                msg = line[len("RIG_LOG "):]
                ctx.log(msg)
                for marker, pct, label in STEPS:
                    if msg.startswith(marker):
                        ctx.progress(pct, label=label, step=2 if pct < 60 else 3, total=3)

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
        err = next((ln for ln in reversed(tail) if "Error" in ln), tail[-1] if tail else "")
        raise RuntimeError(f"o Blender falhou ao criar o esqueleto: {err[:300]}")
    ctx.artifact(out, "mesh/glb", role="rigged")  # first: the next stage / the viewer use it
    for name, role in (("body_map.png", "body_map"), ("side_map.png", "side_map"), ("back_map.png", "back_map"), ("poses.png", "poses")):
        if ctx.out(name).exists():  # pictures for the chat AI (and the "mark on the body" picker)
            ctx.artifact(ctx.out(name), "image/png", role=role, preview=True)
    ctx.progress(100, label="Pronto", step=3, total=3)
    result["blender"] = blender
    return result


if __name__ == "__main__":
    run_stage(main)
