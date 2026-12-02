"""Run one worker standalone into a scratch folder (no DB, no library changes).

usage: python run_stage.py <worker> <out_dir> <params.json>
"""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repo root (backend/bench/research/<dir>/<file>)
W = ROOT / "workers"
worker, out, params = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
cfg = tomllib.loads((W / worker / "worker.toml").read_text(encoding="utf-8"))
out.mkdir(parents=True, exist_ok=True)
spec = {"params": params, "stage_dir": str(out), "cancel_flag": str(out / "cancel.flag")}
(out / "input.json").write_text(json.dumps(spec), encoding="utf-8")
pp = [str(W)] + [str((W / worker / p).resolve()) for p in cfg.get("pythonpath", [])]
env = {**os.environ, "PYTHONPATH": os.pathsep.join(pp), "HARNESS_STORAGE": str(ROOT / "storage"),
       "HF_HOME": str(ROOT / "storage" / "hf_cache")}
py = W / "envs" / cfg.get("env", worker) / ".venv" / "Scripts" / "python.exe"
r = subprocess.run([str(py), str(W / worker / cfg["entry"]), str(out / "input.json")], env=env, cwd=str(out),
                   stdout=subprocess.PIPE, stderr=open(out / "stderr.log", "w", encoding="utf-8"), text=True, encoding="utf-8")
result = {}
for line in r.stdout.splitlines():
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "error" or (ev.get("type") == "log" and ev.get("level") != "info") or "planar" in str(ev.get("msg", "")) \
            or "câmera" in str(ev.get("msg", "")):
        print(ev.get("level", ev.get("kind")), str(ev.get("msg"))[:500])
    elif ev.get("type") == "result":
        result = ev["data"]
(out / "result.json").write_text(json.dumps(result), encoding="utf-8")
print("exit", r.returncode, {k: result.get(k) for k in ("tris", "planar", "maps", "transform")})
