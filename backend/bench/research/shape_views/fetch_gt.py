"""Download CC0 ground-truth props from Poly Haven (glTF, 1k textures) into ./gt/<id>/."""
import json
import os
import sys
import urllib.request

IDS = ["Television_01", "boombox", "metal_jerrycan", "korean_public_payphone_01", "fire_hydrant",
       "mantel_clock_01", "Drill_01", "korean_fire_extinguisher_01"]
HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "3dengine-bench"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


for aid in sys.argv[1:] or IDS:
    files = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))
    g = files["gltf"]["1k"]["gltf"]
    out = os.path.join(HERE, "gt", aid)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, os.path.basename(g["url"])), "wb") as f:
        f.write(get(g["url"]))
    for rel, inc in g.get("include", {}).items():
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(get(inc["url"]))
    print(aid, "ok", len(g.get("include", {})), "files", flush=True)
