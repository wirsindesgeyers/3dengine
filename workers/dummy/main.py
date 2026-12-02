"""Synthetic worker used to test the manager (no GPU, stdlib only).

params:
  steps (int)            number of progress steps          [10]
  step_s (float)         seconds per step                  [0.05]
  alloc_mb (int)         MB allocated and touched per step [0]
  crash_at (int|None)    raise at this step                [None]
  ignore_cancel (bool)   never check the cancel flag       [False]
  spawn_child (bool)     spawn a long-lived grandchild     [False]
  noisy (bool)           print junk to stdout like a library would [False]
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `_sdk` importable

from _sdk.harness import StageContext, configure_env, run_stage  # noqa: E402

configure_env()


def main(ctx: StageContext) -> dict:
    p = ctx.params
    steps = int(p.get("steps", 10))
    hoard: list[bytearray] = []
    child_pid = None

    if p.get("spawn_child"):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        child_pid = child.pid
        ctx.log(f"child pid {child_pid}")
        (ctx.out("child.pid")).write_text(str(child_pid))

    for i in range(steps):
        if not p.get("ignore_cancel"):
            ctx.check_cancel()
        if p.get("crash_at") is not None and i == int(p["crash_at"]):
            raise RuntimeError(f"synthetic crash at step {i}")
        if p.get("alloc_mb"):
            hoard.append(bytearray(int(p["alloc_mb"]) * 1024 * 1024))  # zero-filled => committed
        if p.get("noisy"):
            print(f"library noise {i}")  # must NOT break the protocol
        time.sleep(float(p.get("step_s", 0.05)))
        ctx.progress(100 * (i + 1) / steps, label="Synthetic work", step=i + 1, total=steps)

    out = ctx.out("result.txt")
    out.write_text("ok", encoding="utf-8")
    ctx.artifact(out, "text/plain")
    return {"steps": steps, "child_pid": child_pid}


run_stage(main)
