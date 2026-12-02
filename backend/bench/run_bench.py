"""Phase 0 benchmark: run each candidate model in an isolated worker and measure it.

    cd backend
    uv run python -m bench.run_bench                 # all candidates
    uv run python -m bench.run_bench --only birefnet gpu_probe --repeat 3
    uv run python -m bench.run_bench --list

Per run it records: outcome, wall time, worker-reported load/inference time, peak
physical RAM (USS) and commit of the worker tree, peak device VRAM sampled every 200 ms
(NVML, device-wide because WDDM has no per-process numbers) and torch's own peak.
Results are appended to storage/bench/results.csv (+ full JSON in results.jsonl).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

import psutil

from app.telemetry import GpuProbe, system_snapshot
from app.workers.manager import ManagerConfig, Outcome, WorkerManager
from app.workers.registry import STORAGE_DIR, load_worker

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = STORAGE_DIR / "bench"
MB = 1024 * 1024

CSV_FIELDS = [
    "timestamp", "candidate", "worker", "repeat", "outcome", "wall_s", "load_s", "infer_s",
    "peak_ram_mb", "peak_commit_mb", "peak_vram_mb", "vram_delta_mb", "torch_peak_reserved_mb",
    "sys_free_ram_before_mb", "vram_used_before_mb", "error",
]


def load_candidates() -> list[dict]:
    return tomllib.loads((BENCH_DIR / "candidates.toml").read_text(encoding="utf-8"))["candidate"]


def resolve_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("fixtures/"):
            v = str(BENCH_DIR / v)
        out[k] = v
    return out


async def sample_vram(gpu: GpuProbe, stop: asyncio.Event, peak: list[float]) -> None:
    while not stop.is_set():
        used = gpu.used_mb()
        if used is not None and used > peak[0]:
            peak[0] = used
        try:
            await asyncio.wait_for(stop.wait(), 0.2)
        except asyncio.TimeoutError:
            pass


async def run_one(mgr: WorkerManager, gpu: GpuProbe, cand: dict, repeat: int, session_dir: Path, verbose: bool) -> tuple[dict, dict]:
    wdef = load_worker(cand["worker"])
    sys_before = system_snapshot()
    vram_before = gpu.used_mb() or 0.0
    peak = [vram_before]
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_vram(gpu, stop, peak))

    last_label = [""]

    def on_event(ev: dict) -> None:
        if ev["type"] == "progress":
            label = ev.get("label", "")
            step = f"[{ev['step']}/{ev['total']}] " if "step" in ev and "total" in ev else ""
            line = f"    {step}{label} — {ev['pct']:.0f}%"
            if verbose or label != last_label[0]:
                print(line, flush=True)
                last_label[0] = label
        elif ev["type"] == "log" and verbose:
            print(f"    | {ev.get('msg', '')}", flush=True)

    stage_dir = session_dir / f"{cand['id']}-{repeat}"
    res = await mgr.run_stage(wdef.spec, stage_dir, resolve_params(cand.get("params", {})), on_event)
    stop.set()
    await sampler

    d = res.data or {}
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "candidate": cand["id"],
        "worker": cand["worker"],
        "repeat": repeat,
        "outcome": res.outcome.value,
        "wall_s": res.duration_s,
        "load_s": d.get("load_s"),
        "infer_s": d.get("infer_s"),
        "peak_ram_mb": res.peak_ram_mb,
        "peak_commit_mb": res.peak_commit_mb,
        "peak_vram_mb": round(peak[0]),
        "vram_delta_mb": round(peak[0] - vram_before),
        "torch_peak_reserved_mb": d.get("torch_peak_reserved_mb"),
        "sys_free_ram_before_mb": sys_before["ram_available_mb"],
        "vram_used_before_mb": round(vram_before),
        "error": (res.error or "")[:300],
    }
    detail = {**row, "data": d, "artifacts": res.artifacts, "log_tail": res.log_tail[-30:] if not res.ok else []}
    return row, detail


def skip_row(cand: dict, reason: str) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "candidate": cand["id"], "worker": cand["worker"], "repeat": 0, "outcome": reason,
        "sys_free_ram_before_mb": system_snapshot()["ram_available_mb"],
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="ignore min_free_ram_mb preflight")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    cands = load_candidates()
    if args.only:
        cands = [c for c in cands if c["id"] in args.only]
    if args.list:
        for c in cands:
            missing = [r for r in c.get("requires", []) if not (STORAGE_DIR / r).exists()]
            print(f"{c['id']:<22} worker={c['worker']:<14} {'MISSING: ' + ', '.join(missing) if missing else 'ready'}")
        return 0

    gpu = GpuProbe()
    if not gpu.ok:
        print("NVML unavailable — VRAM will not be measured", file=sys.stderr)
    mgr = WorkerManager(ManagerConfig(), gpu)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session_dir = OUT_DIR / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir.mkdir(parents=True)
    (session_dir / "environment.json").write_text(
        json.dumps({**system_snapshot(), **gpu.snapshot(), "top_processes_mb": top_processes()}, indent=2)
    )

    csv_path = OUT_DIR / "results.csv"
    new_file = not csv_path.exists()
    rows = []
    with open(csv_path, "a", newline="", encoding="utf-8") as fcsv, open(OUT_DIR / "results.jsonl", "a", encoding="utf-8") as fj:
        w = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for cand in cands:
            missing = [r for r in cand.get("requires", []) if not (STORAGE_DIR / r).exists()]
            free = system_snapshot()["ram_available_mb"]
            if missing:
                print(f"- {cand['id']}: SKIP (pesos ausentes: {', '.join(missing)})")
                continue
            if free < cand.get("min_free_ram_mb", 6000) and not args.force:
                print(f"- {cand['id']}: SKIP (RAM livre {free} MB < {cand.get('min_free_ram_mb', 6000)} MB; feche apps ou use --force)")
                r = skip_row(cand, "skipped_low_ram")
                w.writerow(r)
                rows.append(r)
                continue
            for i in range(1, args.repeat + 1):
                print(f"- {cand['id']} (#{i}) ...", flush=True)
                row, detail = await run_one(mgr, gpu, cand, i, session_dir, args.verbose)
                w.writerow(row)
                fcsv.flush()
                fj.write(json.dumps(detail, default=str) + "\n")
                fj.flush()
                rows.append(row)
                print(
                    f"  -> {row['outcome']}  wall {row['wall_s']}s  RAM pico {row['peak_ram_mb']} MB (commit {row['peak_commit_mb']})  "
                    f"VRAM pico {row['peak_vram_mb']} MB (+{row['vram_delta_mb']})"
                    + (f"  erro: {row['error']}" if row["error"] else ""),
                    flush=True,
                )
    print(f"\nresultados: {csv_path}\ndetalhes:   {session_dir}")
    return 0 if all(r["outcome"] in (Outcome.OK.value, "skipped_low_ram") for r in rows) else 1


def top_processes(n: int = 10) -> list[tuple[str, int]]:
    agg: dict[str, int] = {}
    for p in psutil.process_iter(["name", "memory_info"]):
        mi = p.info.get("memory_info")
        if mi is not None:
            agg[p.info["name"]] = agg.get(p.info["name"], 0) + getattr(mi, "private", mi.rss)
    return [(k, round(v / MB)) for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:n]]


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
