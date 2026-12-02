"""Worker-side contract. Stdlib only — import this BEFORE torch/diffusers.

    from _sdk.harness import configure_env, run_stage
    configure_env()

    def main(ctx):
        import torch
        ctx.progress(10, label="Carregando pesos", step=1, total=4)
        ctx.check_cancel()
        ctx.artifact(ctx.out("mesh.glb"), "mesh/glb")
        return {"seed": 42}

    run_stage(main)

Protocol: one JSON object per line on the *original* stdout. Everything else that
libraries print (Python or C level) is redirected to stderr so it cannot corrupt it.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_OOM_RAM = 3
EXIT_OOM_VRAM = 4
EXIT_CANCELLED = 5


class Cancelled(Exception):
    pass


def configure_env(threads: int = 6, offline: bool = True) -> None:
    """Process-wide defaults for low-RAM inference. Must run before importing torch."""
    d = os.environ.setdefault
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        d(var, str(threads))
    d("TOKENIZERS_PARALLELISM", "false")
    d("CUDA_MODULE_LOADING", "LAZY")
    d("HF_HUB_DISABLE_TELEMETRY", "1")
    if offline:  # weights come from storage/models, never downloaded mid-job
        d("HF_HUB_OFFLINE", "1")
    if sys.platform != "win32":  # not supported by the Windows CUDA allocator
        d("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class StageContext:
    def __init__(self, input_path: str) -> None:
        spec = json.loads(Path(input_path).read_text(encoding="utf-8"))
        self.params: dict[str, Any] = spec.get("params", {})
        self.stage_dir = Path(spec["stage_dir"])
        self._cancel_flag = Path(spec["cancel_flag"])
        self._t0 = time.monotonic()
        # Keep a private handle on the real stdout for the protocol, then point fd 1 at stderr.
        sys.stdout.flush()
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        self._proto = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr

    # -- protocol ---------------------------------------------------------------
    def _emit(self, obj: dict) -> None:
        self._proto.write(json.dumps(obj, default=str) + "\n")
        self._proto.flush()

    def progress(
        self,
        pct: float,
        msg: str = "",
        *,
        label: str | None = None,
        step: int | None = None,
        total: int | None = None,
    ) -> None:
        ev: dict[str, Any] = {"type": "progress", "pct": round(float(pct), 2), "elapsed_s": self.elapsed}
        if msg:
            ev["msg"] = msg
        if label:
            ev["label"] = label
        if step is not None:
            ev["step"] = step
        if total is not None:
            ev["total"] = total
        self._emit(ev)

    def log(self, msg: str, level: str = "info") -> None:
        self._emit({"type": "log", "level": level, "msg": msg})

    def artifact(self, path: Path | str, kind: str, **meta: Any) -> None:
        self._emit({"type": "artifact", "path": str(path), "kind": kind, **meta})

    # -- helpers ----------------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 2)

    def out(self, name: str) -> Path:
        return self.stage_dir / name

    def check_cancel(self) -> None:
        if self._cancel_flag.exists():
            raise Cancelled()


def _is_cuda_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc)


def run_stage(fn: Callable[[StageContext], dict | None]) -> None:
    ctx = StageContext(sys.argv[1])
    code = EXIT_OK
    try:
        result = fn(ctx)
        ctx._emit({"type": "result", "data": result or {}})
    except Cancelled:
        ctx._emit({"type": "error", "kind": "cancelled", "msg": "cancelled by user"})
        code = EXIT_CANCELLED
    except MemoryError as e:  # Job Object commit ceiling hit
        ctx._emit({"type": "error", "kind": "oom_ram", "msg": f"host RAM limit reached: {e!r}"})
        code = EXIT_OOM_RAM
    except BaseException as e:  # noqa: BLE001 — report everything, then exit
        traceback.print_exc()
        if _is_cuda_oom(e):
            ctx._emit({"type": "error", "kind": "oom_vram", "msg": str(e)[:2000]})
            code = EXIT_OOM_VRAM
        else:
            ctx._emit({"type": "error", "kind": "exception", "msg": f"{type(e).__name__}: {e}"[:2000]})
            code = EXIT_ERROR
    finally:
        try:
            sys.stderr.flush()
            ctx._proto.flush()
        except Exception:
            pass
        # Skip interpreter/CUDA teardown (can hang on Windows); the OS reclaims RAM and VRAM.
        os._exit(code)
