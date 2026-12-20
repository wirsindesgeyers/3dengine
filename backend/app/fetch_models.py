"""Download model weights from Hugging Face into storage/models.

    uv run python -m app.fetch_models --pack standard             # what the pack is missing
    uv run python -m app.fetch_models --pack lite --dry-run       # list files and sizes only
    uv run python -m app.fetch_models hy3d2mini_turbo birefnet    # specific models
    uv run python -m app.fetch_models --list                      # catalog and packs

Only the files each model needs are fetched (Hunyuan3D-2mini is 25 GB as a repo, the turbo shape
model ~4 GB). Files already on disk with the right size are skipped, so an interrupted download
resumes. --json prints one JSON object per line (used by the setup screen of the app).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from .config import STORAGE_DIR  # noqa: E402
from .core.packs import MODELS, PACKS  # noqa: E402

MODELS_DIR = STORAGE_DIR / "models"
DISK_MARGIN_GB = 3.0


def plan(model_ids: list[str], models_dir: Path = MODELS_DIR) -> list[dict]:
    """[{model, repo, file, size, dest}] of the files still to download."""
    from huggingface_hub import HfApi

    api, infos, out = HfApi(), {}, []
    for mid in model_ids:
        m = MODELS[mid]
        if m.repo not in infos:
            infos[m.repo] = api.model_info(m.repo, files_metadata=True)
        for s in infos[m.repo].siblings:
            if not any(fnmatch.fnmatch(s.rfilename, pat) for pat in m.allow):
                continue
            rel = s.rfilename
            if m.strip_prefix and rel.startswith(m.strip_prefix):
                rel = rel[len(m.strip_prefix):]
            dest = models_dir / m.dir / rel
            size = s.size or 0
            if dest.is_file() and (not size or dest.stat().st_size == size):
                continue
            out.append({"model": mid, "repo": m.repo, "file": s.rfilename, "size": size, "dest": str(dest)})
    return out


def _partial_bytes(local_dir: Path) -> int:
    cache = local_dir / ".cache" / "huggingface"
    if not cache.is_dir():
        return 0
    total = 0
    for p in cache.rglob("*.incomplete"):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def download(files: list[dict], models_dir: Path, emit) -> None:
    from huggingface_hub import hf_hub_download

    total = sum(f["size"] for f in files)
    done = 0
    for i, f in enumerate(files, 1):
        local_dir = models_dir / MODELS[f["model"]].dir
        err: list[BaseException] = []

        def run(f=f, local_dir=local_dir, err=err) -> None:
            try:
                got = Path(hf_hub_download(f["repo"], f["file"], local_dir=local_dir))
                target = Path(f["dest"])
                if got.resolve() != target.resolve():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(got), str(target))
                    parent = got.parent
                    while parent != local_dir and parent.is_dir() and not any(parent.iterdir()):
                        parent.rmdir()
                        parent = parent.parent
            except BaseException as e:  # noqa: BLE001 - reported to the caller
                err.append(e)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        shown = done  # the partial file disappears just before hf_hub_download returns: never go back
        while t.is_alive():
            t.join(0.5)
            shown = max(shown, min(done + f["size"], done + _partial_bytes(local_dir)))
            emit({"type": "progress", "model": f["model"], "file": f["file"], "index": i, "count": len(files),
                  "done_bytes": shown, "total_bytes": total})
        if err:
            raise err[0]
        done += f["size"]
        emit({"type": "progress", "model": f["model"], "file": f["file"], "index": i, "count": len(files),
              "done_bytes": done, "total_bytes": total})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.fetch_models", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help=f"ids: {', '.join(MODELS)}")
    ap.add_argument("--pack", choices=list(PACKS), help="download every model of this pack")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    ap.add_argument("--list", action="store_true", help="show the catalog and the packs")
    ap.add_argument("--json", action="store_true", help="machine-readable progress, one JSON per line")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = ap.parse_args(argv)

    def emit(ev: dict) -> None:
        if args.json:
            print(json.dumps(ev), flush=True)
        elif ev["type"] == "progress":
            pct = 100 * ev["done_bytes"] / max(1, ev["total_bytes"])
            print(f"\r[{ev['index']}/{ev['count']}] {pct:5.1f}%  {ev['file'][-60:]:<60}", end="", flush=True)
        elif ev["type"] in ("error", "done", "plan"):
            print(("\n" if ev["type"] != "plan" else "") + ev.get("msg", ""), flush=True)

    if args.list:
        for m in MODELS.values():
            print(f"{m.id:<16} {m.size_gb:5.2f} GB  {m.repo:<26} {m.role}  [{m.license}]")
        print()
        for p in PACKS.values():
            print(f"{p.id:<9} {p.label:<7} {'testado' if p.tested else 'não testado':<12} {p.hardware}")
            print(f"          modelos: {', '.join(p.models)}")
        return 0

    ids = list(dict.fromkeys(args.models + (list(PACKS[args.pack].models) if args.pack else [])))
    unknown = [i for i in ids if i not in MODELS]
    if unknown or not ids:
        emit({"type": "error", "msg": f"modelo desconhecido: {', '.join(unknown)}" if unknown else
              "diga quais modelos baixar (ou --pack lite|standard|high)"})
        return 2

    try:
        files = plan(ids, args.models_dir)
    except Exception as e:  # noqa: BLE001 - offline, repo moved, rate limit...
        emit({"type": "error", "msg": f"não consegui falar com o Hugging Face: {e}"})
        return 1
    total = sum(f["size"] for f in files)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.models_dir).free
    emit({"type": "plan", "files": len(files), "total_bytes": total, "free_bytes": free,
          "msg": f"{len(files)} arquivo(s), {total / 1e9:.2f} GB · livre no disco: {free / 1e9:.1f} GB"})
    if not args.json:
        for f in files:
            print(f"    {f['size'] / 1e9:6.2f} GB  {f['model']:<16} {f['file']}")
    if args.dry_run or not files:
        emit({"type": "done", "msg": "nada para baixar" if not files else "dry-run: nada foi baixado"})
        return 0
    if total > free - DISK_MARGIN_GB * 1e9:
        emit({"type": "error", "msg": f"espaço insuficiente: precisa de {total / 1e9:.1f} GB "
                                      f"+ {DISK_MARGIN_GB:.0f} GB de folga, há {free / 1e9:.1f} GB livres"})
        return 1
    t0 = time.time()
    try:
        download(files, args.models_dir, emit)
    except KeyboardInterrupt:
        emit({"type": "error", "msg": "interrompido (rode de novo para continuar de onde parou)"})
        return 130
    except Exception as e:  # noqa: BLE001
        emit({"type": "error", "msg": f"falha no download: {type(e).__name__}: {e}"[:500]})
        return 1
    emit({"type": "done", "msg": f"pronto: {total / 1e9:.2f} GB em {time.time() - t0:.0f} s"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
