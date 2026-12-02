"""Minimal GLB (binary glTF 2.0) reader/writer: enough to swap images inside a model while keeping
everything else byte-for-byte (meshes, skin, animations). No dependencies beyond numpy."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class Glb:
    def __init__(self, gltf: dict, bin_chunk: bytes) -> None:
        self.gltf = gltf
        self.bin = bin_chunk
        self.replaced: dict[int, bytes] = {}  # bufferView index -> new bytes

    @classmethod
    def load(cls, path: str | Path) -> "Glb":
        data = Path(path).read_bytes()
        magic, version, length = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF" or version != 2:
            raise ValueError("não é um arquivo GLB 2.0")
        off, gltf, binc = 12, None, b""
        while off < length:
            clen, ctype = struct.unpack_from("<I4s", data, off)
            off += 8
            chunk = data[off:off + clen]
            off += clen
            if ctype == b"JSON":
                gltf = json.loads(chunk)
            elif ctype == b"BIN\x00":
                binc = chunk
        if gltf is None:
            raise ValueError("GLB sem JSON")
        return cls(gltf, binc)

    def view(self, i: int) -> bytes:
        if i in self.replaced:
            return self.replaced[i]
        bv = self.gltf["bufferViews"][i]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    def image_bytes(self, image_index: int) -> bytes:
        img = self.gltf["images"][image_index]
        if "bufferView" not in img:
            raise ValueError("imagem externa (uri) não suportada")
        return self.view(img["bufferView"])

    def set_image(self, image_index: int, data: bytes, mime: str = "image/png") -> None:
        img = self.gltf["images"][image_index]
        self.replaced[img["bufferView"]] = data
        img["mimeType"] = mime

    def accessor(self, i: int) -> np.ndarray:
        """Accessor data as float64 (count, ncomp); normalized integers mapped to 0..1 / -1..1."""
        a = self.gltf["accessors"][i]
        n = _NCOMP[a["type"]]
        dt = np.dtype(_COMP[a["componentType"]]).newbyteorder("<")
        if "bufferView" not in a:
            return np.zeros((a["count"], n))
        bv = self.gltf["bufferViews"][a["bufferView"]]
        raw = self.view(a["bufferView"])
        stride = bv.get("byteStride") or dt.itemsize * n
        arr = np.ndarray((a["count"], n), dtype=dt, buffer=raw, offset=a.get("byteOffset", 0),
                         strides=(stride, dt.itemsize)).astype(np.float64)
        if a.get("normalized") and dt.kind in "ui":
            arr /= float(np.iinfo(dt).max)
        return arr

    def save(self, path: str | Path) -> None:
        out = bytearray()
        for i, bv in enumerate(self.gltf.get("bufferViews", [])):
            raw = self.view(i)
            out += b"\0" * (-len(out) % 4)
            bv["byteOffset"] = len(out)
            bv["byteLength"] = len(raw)
            out += raw
        out += b"\0" * (-len(out) % 4)
        if self.gltf.get("buffers"):
            self.gltf["buffers"][0]["byteLength"] = len(out)
        js = json.dumps(self.gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + (8 + len(out) if out else 0)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON"))
            f.write(js)
            if out:
                f.write(struct.pack("<I4s", len(out), b"BIN\x00"))
                f.write(out)
