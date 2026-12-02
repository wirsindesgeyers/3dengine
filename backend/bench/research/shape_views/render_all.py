"""Render the 4 views of every ground-truth asset with Blender (via the project's helper)."""
import glob
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))  # repo root
sys.path.insert(0, os.path.join(ROOT, "workers"))
from _sdk.blender import find_blender  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
bl = find_blender()
for d in sorted(glob.glob(os.path.join(HERE, "gt", "*"))):
    g = glob.glob(os.path.join(d, "*.gltf"))[0]
    out = os.path.join(HERE, "views", os.path.basename(d))
    r = subprocess.run([str(bl), "-b", "-P", os.path.join(HERE, "render_views.py"), "--", g, out, "768"],
                       capture_output=True, text=True, timeout=600)
    print(os.path.basename(d), "ok" if "VIEWS_OK" in r.stdout else (r.stdout[-500:] + r.stderr[-500:]), flush=True)
