"""Low-RAM weight streaming for Windows.

Why not mmap (safe_open / torch.load(mmap=True))? On Windows, mapped file pages a
process touches join its working set and stop counting as "available" memory, even
though they are clean and free to evict. On a 16 GB machine, mapping a 4 GB checkpoint
trips the orchestrator's free-RAM floor. Plain sequential reads go through the file
cache's *standby* list instead, which Windows still reports as available.

    with torch.no_grad():
        for key, tensor in iter_safetensors(path):     # one CPU tensor at a time
            params[key].copy_(tensor)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Iterator

_DTYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
}


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def iter_safetensors(path: str | Path, keys: set[str] | None = None) -> Iterator[tuple[str, "object"]]:
    """Yield (name, cpu_tensor) in file order, reading each tensor with a regular read()."""
    import torch

    path = Path(path)
    header, base = read_header(path)
    items = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
    with open(path, "rb", buffering=0) as f:
        for name, meta in items:
            if keys is not None and name not in keys:
                continue
            start, end = meta["data_offsets"]
            f.seek(base + start)
            buf = bytearray(end - start)
            f.readinto(buf)
            dtype = getattr(torch, _DTYPES[meta["dtype"]])
            t = torch.frombuffer(buf, dtype=dtype) if buf else torch.empty(0, dtype=dtype)
            yield name, t.reshape(meta["shape"])
