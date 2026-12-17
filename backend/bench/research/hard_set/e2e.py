"""End to end through the real app, on a scratch library (the user's jobs and database are not touched).

usage (from backend/):  uv run python bench/research/hard_set/e2e.py <scratch dir> [asset/view ...]

Submits renders of real game assets to `POST /api/jobs` (texture + rig, no descriptions and vision
rigging off, so no paid AI call), waits, and records what came out.
"""
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from app.main import Harness, create_app  # noqa: E402

# (asset, input view, rig, preset, target triangles)
CASES = [
    ("animal_fox", "front", True, "creature", 6000), ("animal_fox", "persp34", True, "creature", 6000),
    ("animal_stag", "persp34", True, "creature", 6000), ("monster_frog", "front", True, "creature", 6000),
    ("monster_frog", "persp34", True, "creature", 6000), ("hero_knight", "front", True, "character", 8000),
    ("hero_knight", "persp34", True, "character", 8000), ("pet_chick", "persp34", True, "creature", 3000),
    ("ph_painted_wooden_chair_01", "persp34", False, "object", 6000), ("ph_marble_bust_01", "flat", False, "object", 6000),
]


def main() -> None:
    scratch = Path(sys.argv[1]).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    h = Harness(db_path=scratch / "harness.sqlite", jobs_dir=scratch / "jobs", storage_dir=scratch)
    out_path = scratch / "e2e.json"
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    with TestClient(create_app(h, serve_frontend=False)) as client:
        for aid, view, rig, preset, tris in CASES:
            key = f"{aid}/{view}"
            if sys.argv[2:] and key not in sys.argv[2:]:
                continue
            if done.get(key, {}).get("status") == "done":
                continue
            image = HERE / "work" / aid / "inputs" / f"{view}.png"
            with open(image, "rb") as f:
                r = client.post("/api/jobs", files={"file": (f"{aid}.png", f, "image/png")}, data={
                    "texture": "true", "rig": str(rig).lower(), "ai_rig": "false", "preset": preset,
                    "target_tris": str(tris), "texture_size": "1024", "title": key})
            r.raise_for_status()
            body = r.json()
            job = body["jobs"][0] if "jobs" in body else body
            t0 = time.time()
            while job["status"] not in ("done", "failed", "cancelled"):
                time.sleep(3)
                job = client.get(f"/api/jobs/{job['id']}").json()
            done[key] = {"status": job["status"], "seconds": round(time.time() - t0, 1), "id": job["id"],
                         "pipeline": job["pipeline"], "error": job.get("error"), "result": job.get("result"),
                         "dir": str(scratch / "jobs" / job["id"])}
            out_path.write_text(json.dumps(done, indent=1), encoding="utf-8")
            print(key, job["status"], done[key]["seconds"], "s", job.get("error") or "", flush=True)


if __name__ == "__main__":
    main()
