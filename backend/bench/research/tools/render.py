"""usage: python render.py <model.glb> <out.png>  (Blender strip of four views)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repo root (backend/bench/research/<dir>/<file>)
sys.path.insert(0, str(ROOT / "workers"))
from _sdk.blender import find_blender, run_blender  # noqa: E402

r = run_blender(find_blender(), ROOT / "workers" / "render_blender" / "render.py", Path(sys.argv[1]), Path(sys.argv[2]), "400", timeout=240)
print("ok" if "RENDER_OK" in (r.stdout or "") else (r.stdout or "")[-800:] + (r.stderr or "")[-800:])
