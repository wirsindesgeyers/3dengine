"""Download the hard set into ./data/<asset id>/ (one new directory per asset, gitignored).

usage: python fetch_assets.py [ids...]

Only data is downloaded (glTF/GLB, buffers, textures, license text). Every GitHub pack must state CC0 in
its license file; Khronos models must list CC0 in their metadata; Poly Haven is CC0 by site policy.
"""
import json
import os
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

from assets import ASSETS, JAR, KHR, PACKS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
UA = {"User-Agent": "3dengine-bench"}
MAX_BYTES = 80 * 1024 * 1024


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RuntimeError(f"too big: {url}")
    return data


def raw_url(repo: tuple[str, str], path: str) -> str:
    """Binary-safe URL: the curated mirror keeps binaries in Git LFS, served by the media host."""
    name, sha = repo
    host = "media.githubusercontent.com/media" if repo == JAR else "raw.githubusercontent.com"
    return f"https://{host}/{name}/{sha}/{urllib.parse.quote(path)}"


def fetch(repo: tuple[str, str], path: str) -> bytes:
    try:
        data = get(raw_url(repo, path))
    except urllib.error.HTTPError:  # small text files of the mirror are not in LFS
        name, sha = repo
        data = get(f"https://raw.githubusercontent.com/{name}/{sha}/{urllib.parse.quote(path)}")
    if data.startswith(b"version https://git-lfs"):
        raise RuntimeError(f"got an LFS pointer for {path}")
    return data


def safe_join(base: str, rel: str) -> str:
    dst = os.path.normpath(os.path.join(base, rel))
    if os.path.isabs(rel) or not dst.startswith(os.path.normpath(base) + os.sep):
        raise RuntimeError(f"unsafe relative path in asset: {rel}")
    return dst


def uris(name: str, blob: bytes) -> list[str]:
    """External buffers and images a glTF/GLB points to."""
    if name.endswith(".glb"):
        magic, _, _ = struct.unpack_from("<4sII", blob, 0)
        if magic != b"glTF":
            raise RuntimeError(f"not a GLB: {name}")
        length, _ = struct.unpack_from("<I4s", blob, 12)
        doc = json.loads(blob[20:20 + length])
    else:
        doc = json.loads(blob)
    refs = [e.get("uri") for key in ("buffers", "images") for e in doc.get(key, [])]
    return [u for u in refs if u and not u.startswith("data:")]


def write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


_checked: dict[str, str] = {}


def pack_license(pack: str) -> str:
    if pack not in _checked:
        repo, path = PACKS[pack]
        text = fetch(repo, path).decode("utf-8", "replace")
        if not ("CC0" in text or "Creative Commons Zero" in text or "publicdomain/zero" in text):
            raise RuntimeError(f"{pack}: license file does not state CC0")
        _checked[pack] = text
    return _checked[pack]


def one(asset: dict) -> dict:
    out = os.path.join(DATA, asset["id"])
    info = os.path.join(out, "asset.json")
    if os.path.exists(info):
        with open(info, encoding="utf-8") as f:
            return json.load(f)
    files: dict[str, bytes] = {}
    if asset["pack"] == "polyhaven":
        listing = json.loads(get(f"https://api.polyhaven.com/files/{asset['path']}"))
        g = listing["gltf"]["1k"]["gltf"]
        main = os.path.basename(urllib.parse.urlparse(g["url"]).path)
        files[main] = get(g["url"])
        for rel, inc in g.get("include", {}).items():
            files[rel] = get(inc["url"])
        lic, source = "CC0 (Poly Haven)", f"https://polyhaven.com/a/{asset['path']}"
    else:
        if asset["pack"] == "khronos":
            repo = KHR
            meta = fetch(repo, asset["path"].split("/glTF")[0] + "/metadata.json").decode("utf-8")
            if "CC0" not in meta:
                raise RuntimeError(f"{asset['id']}: metadata does not list CC0")
            lic = "CC0 (Khronos glTF-Sample-Assets, see metadata.json)"
        else:
            repo = PACKS[asset["pack"]][0]
            lic = "CC0: " + " ".join(pack_license(asset["pack"]).split())[:200]
        main = asset["path"].rsplit("/", 1)[1]
        files[main] = fetch(repo, asset["path"])
        folder = asset["path"].rsplit("/", 1)[0]
        for uri in uris(main, files[main]):
            rel = urllib.parse.unquote(uri)
            files[rel] = fetch(repo, f"{folder}/{rel}")
        source = f"https://github.com/{repo[0]}/blob/{repo[1]}/{urllib.parse.quote(asset['path'])}"
    src = os.path.join(out, "src")
    for rel, blob in files.items():
        write(safe_join(src, rel), blob)
    record = {**asset, "main": f"src/{main}", "license": lic, "source": source,
              "bytes": sum(len(b) for b in files.values())}
    write(info, json.dumps(record, indent=1).encode("utf-8"))
    return record


def main() -> None:
    want = set(sys.argv[1:])
    failed = []
    for asset in ASSETS:
        if want and asset["id"] not in want:
            continue
        try:
            rec = one(asset)
            print(f"ok   {asset['id']:<28} {rec['bytes'] / 1e6:6.2f} MB", flush=True)
        except Exception as e:
            failed.append(asset["id"])
            print(f"FAIL {asset['id']:<28} {type(e).__name__}: {e}", flush=True)
    print(f"failed: {failed}" if failed else "all assets present")


if __name__ == "__main__":
    main()
