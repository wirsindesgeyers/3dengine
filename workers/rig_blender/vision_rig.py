"""Multimodal Vision-AI layer for 3D auto-rigging (pure stdlib + numpy, safe inside Blender).

Renders lightweight coordinate-gridded Front (X-Z) and Side (Y-Z) orthographic views,
sends them (plus optional reference images) to the configured `vision` LLM, and returns
validated rig type selection, joint refinements, 3D wing isolation boxes, and extra
accessory/part binding regions (e.g. a cap on a bird's head -> `Head`).

Falls back silently (`None`) whenever no Vision provider is configured or if the call fails,
preserving 100% deterministic offline auto-rigging by default.
"""

from __future__ import annotations

import logging
import math
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

log_py = logging.getLogger(__name__)

VALID_RIG_TYPES = ("humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid")

# Compact 3x5 bitmap glyphs (rows top->bottom, 3 bits per row) for crisp numpy axis labels.
_FONT_3X5: dict[str, tuple[int, ...]] = {
    "0": (0b111, 0b101, 0b101, 0b101, 0b111),
    "1": (0b010, 0b110, 0b010, 0b010, 0b111),
    "2": (0b111, 0b001, 0b111, 0b100, 0b111),
    "3": (0b111, 0b001, 0b111, 0b001, 0b111),
    "4": (0b101, 0b101, 0b111, 0b001, 0b001),
    "5": (0b111, 0b100, 0b111, 0b001, 0b111),
    "6": (0b111, 0b100, 0b111, 0b101, 0b111),
    "7": (0b111, 0b001, 0b010, 0b010, 0b010),
    "8": (0b111, 0b101, 0b111, 0b101, 0b111),
    "9": (0b111, 0b101, 0b111, 0b001, 0b111),
    ".": (0b000, 0b000, 0b000, 0b000, 0b010),
    "-": (0b000, 0b000, 0b111, 0b000, 0b000),
    "+": (0b000, 0b010, 0b111, 0b010, 0b000),
    "=": (0b000, 0b111, 0b000, 0b111, 0b000),
    ":": (0b000, 0b010, 0b000, 0b010, 0b000),
    "/": (0b001, 0b001, 0b010, 0b100, 0b100),
    "A": (0b010, 0b101, 0b111, 0b101, 0b101),
    "B": (0b110, 0b101, 0b110, 0b101, 0b110),
    "C": (0b111, 0b100, 0b100, 0b100, 0b111),
    "D": (0b110, 0b101, 0b101, 0b101, 0b110),
    "E": (0b111, 0b100, 0b110, 0b100, 0b111),
    "F": (0b111, 0b100, 0b110, 0b100, 0b100),
    "I": (0b111, 0b010, 0b010, 0b010, 0b111),
    "K": (0b101, 0b101, 0b110, 0b101, 0b101),
    "L": (0b100, 0b100, 0b100, 0b100, 0b111),
    "N": (0b101, 0b111, 0b111, 0b111, 0b101),
    "O": (0b111, 0b101, 0b101, 0b101, 0b111),
    "R": (0b110, 0b101, 0b110, 0b101, 0b101),
    "S": (0b111, 0b100, 0b111, 0b001, 0b111),
    "T": (0b111, 0b010, 0b010, 0b010, 0b010),
    "U": (0b101, 0b101, 0b101, 0b101, 0b111),
    "V": (0b101, 0b101, 0b101, 0b101, 0b010),
    "X": (0b101, 0b101, 0b010, 0b101, 0b101),
    "Y": (0b101, 0b101, 0b010, 0b010, 0b010),
    "Z": (0b111, 0b001, 0b010, 0b100, 0b111),
    " ": (0b000, 0b000, 0b000, 0b000, 0b000),
}

VISION_RIG_SYSTEM = """Você é um especialista técnico em rigging 3D de personagens e criaturas low-poly/stylized.
Você recebe duas imagens ortográficas com grade de coordenadas normalizadas 0.0..1.0:
  1) FRONT (vista frontal): u = eixo X (0=direita do modelo/-X, 1=esquerda do modelo/+X), v = altura Z (0=topo, 1=base).
  2) SIDE (vista lateral):   u = eixo Y (0=frente/-Y como rosto/bico/peito, 1=trás/+Y como costas/cauda), v = altura Z (0=topo, 1=base).
Se houver imagens de referência extras depois dessas duas, use-as para entender melhor acessórios (ex.: boné, chapéu, mochila) e asas/braços.

Seu objetivo é analisar a silhueta 3D e devolver JSON ESTRITO com:
{
  "rig_type": "humanoid" | "bird" | "quadruped" | "serpent",
  "notes": "frase curta em português explicando o que identificou",
  "joints": {
    "nome_junta": {"u": 0.50, "uy": 0.45, "v": 0.62}
  },
  "wing_boxes": {
    "L": {"u": [0.60, 0.85], "uy": [0.35, 0.72], "v": [0.35, 0.68]},
    "R": {"u": [0.15, 0.40], "uy": [0.35, 0.72], "v": [0.35, 0.68]}
  },
  "extra_regions": [
    {"box": [u0, v0, u1, v1], "follow": "Head"}
  ]
}

Regras importantes:
- Escolha "bird" para galinhas, patos, pássaros, corujas ou criaturas bípedes com asas/bico e corpo horizontal; "quadruped" para animais de 4 patas; "humanoid" para bípedes sem asas (humanos, robôs, bonecos); "serpent" para corpos longos sem patas (cobras, minhocas, enguias, lagartas), mesmo enrolados.
- Em `joints`, informe apenas as juntas principais que você enxerga com clareza (ex. para bird: `pelvis`, `chest`, `neck`, `head_base`, `head_top`, `tail`, `hipL`, `hipR`, `ankleL`, `ankleR`, `wing_hL`, `wing_tL`, `wing_hR`, `wing_tR`; para humanoid: `hips`, `waist`, `neck`, `head_top`, `shoulderL`, `shoulderR`, `elbowL`, `elbowR`, `handL`, `handR`, `hipL`, `hipR`, `ankleL`, `ankleR`; para quadruped: `pelvis`, `chest`, `neck`, `head_base`, `head_top`, `tail_base`, `tail_tip`). Lembre que Left(+X) está em u > 0.5 na vista FRONT e Right(-X) está em u < 0.5.
- Para ombros humanos (`shoulderL`/`shoulderR`), coloque a junta bem encaixada na articulação esférica superior do braço (não muito baixa na axila nem muito para dentro do peito).
- Para aves (`bird`), preencha `wing_boxes` com as caixas 3D aproximadas da asa esquerda (`L`, u>0.5) e direita (`R`, u<0.5) para que bater asas não puxe a barriga; `wing_hL`/`wing_hR` é a raiz da asa no ombro e `wing_tL`/`wing_tR` a ponta traseira/lateral da asa.
- Se houver acessórios sólidos presos ao corpo/cabeça (como boné/chapéu -> `Head`, mochila/capa -> `UpperTorso` ou `Chest`), inclua-os em `extra_regions` usando coordenadas FRONT `[u0, v0, u1, v1]`."""


def _draw_text(arr: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int, int], scale: int = 2) -> None:
    h, w, _ = arr.shape
    cx = x
    for ch in text.upper():
        rows = _FONT_3X5.get(ch)
        if rows is None:
            cx += 3 * scale
            continue
        for ry, bits in enumerate(rows):
            for rx in range(3):
                if (bits >> (2 - rx)) & 1:
                    py0, py1 = y + ry * scale, y + (ry + 1) * scale
                    px0, px1 = cx + rx * scale, cx + (rx + 1) * scale
                    if py1 > 0 and py0 < h and px1 > 0 and px0 < w:
                        arr[max(0, py0) : min(h, py1), max(0, px0) : min(w, px1)] = color
        cx += 4 * scale


def draw_grid_rgba(rgba_top_down: np.ndarray, title: str) -> np.ndarray:
    """Overlay a 0.1/0.2 normalized coordinate grid + labels onto an RGBA uint8 top-down array."""
    import numpy as np

    arr = rgba_top_down.copy()
    h, w, _ = arr.shape

    def blend_rect(y0: int, y1: int, x0: int, x1: int, col: tuple[int, int, int], alpha: float) -> None:
        y0, y1 = max(0, y0), min(h, y1)
        x0, x1 = max(0, x0), min(w, x1)
        if y1 <= y0 or x1 <= x0:
            return
        patch = arr[y0:y1, x0:x1, :3].astype(np.float32)
        arr[y0:y1, x0:x1, :3] = np.clip((1.0 - alpha) * patch + alpha * np.array(col, dtype=np.float32), 0, 255).astype(np.uint8)

    for i in range(1, 10):
        major = i % 2 == 0
        alpha = 0.55 if major else 0.28
        col = (255, 220, 90) if i == 5 else ((210, 235, 255) if major else (160, 180, 200))
        px = int(round(i / 10.0 * (w - 1)))
        py = int(round(i / 10.0 * (h - 1)))
        thick = 2 if i == 5 else 1
        blend_rect(0, h, px, px + thick, col, alpha)
        blend_rect(py, py + thick, 0, w, col, alpha)
        if major:
            lbl = f"0.{i}"
            _draw_text(arr, max(2, px - 10), 6, lbl, (255, 240, 170, 255), scale=2)
            _draw_text(arr, 6, max(20, py - 5), lbl, (255, 240, 170, 255), scale=2)

    blend_rect(0, 24, 0, min(w, 12 + len(title) * 8), (15, 18, 24), 0.72)
    _draw_text(arr, 8, 7, title, (255, 255, 255, 255), scale=2)
    return arr


def encode_png_rgba(rgba_top_down: np.ndarray) -> bytes:
    """Encode an (H, W, 4) uint8 array as a valid RGBA PNG using only stdlib zlib/struct."""
    import numpy as np

    arr = np.ascontiguousarray(rgba_top_down, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 4:
        raise ValueError("expected (H, W, 4) RGBA uint8 array")
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")


def _clamp01(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return max(0.0, min(1.0, v))


def uv_to_world(
    u_front: float,
    u_side: float,
    v: float,
    front_bounds: dict[str, float],
    side_bounds: dict[str, float],
    mesh_bounds: dict[str, float],
) -> tuple[float, float, float]:
    """Convert normalized (u_front, u_side, v) in 0..1 to clamped world (x, y, z)."""
    x = front_bounds["x0"] + u_front * (front_bounds["x1"] - front_bounds["x0"])
    y = side_bounds["y0"] + u_side * (side_bounds["y1"] - side_bounds["y0"])
    z = front_bounds["z1"] - v * (front_bounds["z1"] - front_bounds["z0"])
    return (
        max(mesh_bounds["xmin"], min(mesh_bounds["xmax"], float(x))),
        max(mesh_bounds["ymin"], min(mesh_bounds["ymax"], float(y))),
        max(mesh_bounds["zmin"], min(mesh_bounds["zmax"], float(z))),
    )


def analyze_rig_with_vision(
    front_png: bytes,
    side_png: bytes,
    requested_rig_type: str = "auto",
    preset: str = "",
    ref_images: list[str] | None = None,
    settings: dict | None = None,
) -> dict | None:
    """Query the configured `vision` LLM with gridded views + optional reference images."""
    from _sdk import ai

    cfg = ai.vision_config(settings if settings is not None else ai.load_settings())
    if not cfg:
        return None

    imgs: list[bytes] = [front_png, side_png]
    ref_count = 0
    for p in ref_images or []:
        if not p or ref_count >= 2:
            continue
        try:
            path = Path(p)
            if path.is_file() and path.stat().st_size <= 4 * 1024 * 1024:
                imgs.append(path.read_bytes())
                ref_count += 1
        except OSError:
            continue

    user_prompt = (
        f"Pedido do usuário para rig_type: {requested_rig_type!r} (preset: {preset or 'nenhum'}). "
        f"Imagens anexadas: 1=FRONT (u=X, v=Z), 2=SIDE (u=Y frente->trás, v=Z)"
        + (f", mais {ref_count} imagem(ns) de referência do personagem." if ref_count else ".")
        + "\nAnalise a morfologia 3D, refine o rig_type (quando 'auto'), juntas-chave, caixas 3D de asas (se ave) e acessórios em extra_regions."
    )
    try:
        res = ai.llm_json(cfg, VISION_RIG_SYSTEM, user_prompt, images=imgs, timeout=90)
        return res if isinstance(res, dict) else None
    except Exception as exc:  # vision is an optional enhancement; never break deterministic rigging
        log_py.warning("vision_rig fallback: %s", exc)
        return None


def pick_vision_rig_type(requested_rig_type: str, vision_data: dict | None) -> str | None:
    """Return the Vision-suggested rig_type when `requested_rig_type == 'auto'`."""
    if str(requested_rig_type or "auto").lower() != "auto" or not isinstance(vision_data, dict):
        return None
    rt = str(vision_data.get("rig_type") or "").strip().lower()
    return rt if rt in VALID_RIG_TYPES else None


def extract_vision_adjustments(
    rig_type: str,
    vision_data: dict | None,
    front_bounds: dict[str, float],
    side_bounds: dict[str, float],
    mesh_bounds: dict[str, float],
) -> dict:
    """Parse and clamp Vision joints, 3D wing_boxes, and extra_regions without requiring bpy."""
    out: dict[str, Any] = {"joints": {}, "wing_boxes": {}, "extra_regions": [], "notes": []}
    if not isinstance(vision_data, dict):
        return out

    note = str(vision_data.get("notes") or "").strip()
    if note:
        out["notes"].append(note[:140])

    raw_joints = vision_data.get("joints")
    if isinstance(raw_joints, dict):
        for name, spec in raw_joints.items():
            if not isinstance(name, str) or not isinstance(spec, dict):
                continue
            u = _clamp01(spec.get("u"))
            uy = _clamp01(spec.get("uy"))
            v = _clamp01(spec.get("v"))
            if u is None or v is None:
                continue
            # Preserve existing depth later if `uy` was omitted by storing None sentinel.
            x, y, z = uv_to_world(u, 0.5 if uy is None else uy, v, front_bounds, side_bounds, mesh_bounds)
            out["joints"][name] = (x, None if uy is None else y, z)

    if rig_type == "bird" and isinstance(vision_data.get("wing_boxes"), dict):
        for side in ("L", "R"):
            box = vision_data["wing_boxes"].get(side)
            if not isinstance(box, dict):
                continue
            us = box.get("u") or []
            uys = box.get("uy") or []
            vs = box.get("v") or []
            if len(us) != 2 or len(vs) != 2:
                continue
            u0, u1 = _clamp01(us[0]), _clamp01(us[1])
            v0, v1 = _clamp01(vs[0]), _clamp01(vs[1])
            if None in (u0, u1, v0, v1) or abs(u1 - u0) < 0.02 or abs(v1 - v0) < 0.02:  # type: ignore[operator]
                continue
            uy0 = _clamp01(uys[0]) if len(uys) == 2 else 0.0
            uy1 = _clamp01(uys[1]) if len(uys) == 2 else 1.0
            if uy0 is None or uy1 is None or abs(uy1 - uy0) < 0.02:
                uy0, uy1 = 0.0, 1.0
            p0 = uv_to_world(min(u0, u1), min(uy0, uy1), max(v0, v1), front_bounds, side_bounds, mesh_bounds)  # type: ignore[arg-type]
            p1 = uv_to_world(max(u0, u1), max(uy0, uy1), min(v0, v1), front_bounds, side_bounds, mesh_bounds)  # type: ignore[arg-type]
            out["wing_boxes"][side] = {
                "x0": min(p0[0], p1[0]), "x1": max(p0[0], p1[0]),
                "y0": min(p0[1], p1[1]), "y1": max(p0[1], p1[1]),
                "z0": min(p0[2], p1[2]), "z1": max(p0[2], p1[2]),
            }

    raw_regs = vision_data.get("extra_regions")
    if isinstance(raw_regs, list):
        for reg in raw_regs[:8]:
            if not isinstance(reg, dict):
                continue
            box = reg.get("box")
            follow = str(reg.get("follow") or "").strip()
            if not follow or not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            vals = [_clamp01(t) for t in box]
            if any(t is None for t in vals):
                continue
            u0, v0, u1, v1 = min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])  # type: ignore[type-var]
            if (u1 - u0) < 0.02 or (v1 - v0) < 0.02:
                continue
            out["extra_regions"].append({"box": [u0, v0, u1, v1], "follow": follow})

    return out
