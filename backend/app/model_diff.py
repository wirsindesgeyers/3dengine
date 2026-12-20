"""Quantitative BEFORE vs AFTER comparison between two finished 3dengine jobs (pure Python)."""

from __future__ import annotations

from typing import Any


def _extract(job: dict[str, Any]) -> dict[str, Any]:
    res = job.get("result") or {}
    m = res.get("metrics") or {}
    stages = res.get("stages") or []
    pbr = next((s.get("data") or {} for s in stages if s.get("worker") == "texture_pbr"), None) or {}
    retopo = next((s.get("data") or {} for s in stages if s.get("worker") == "retopo_blender"), None) or {}
    rq = m.get("rig_quality") or {}
    fc = m.get("foot_contact") or {}
    clips = [c["name"] if isinstance(c, dict) else str(c) for c in (m.get("clips") or m.get("animations") or [])]
    tex = int(m.get("texture_size") or pbr.get("texture_size") or 0)
    maps = list(m.get("maps") or pbr.get("maps") or [])
    vram_est = (tex * tex * 4 * 1.33 * max(1, len(maps or ["baseColor"]))) / (1024 * 1024) if tex else 0.0
    fid = ((m.get("reference") or {}).get("fidelity") or {}).get("score", res.get("fidelity"))
    return {
        "id": job.get("id"),
        "title": job.get("title"),
        "tris": int(m.get("tris") or pbr.get("tris") or 0),
        "verts": int(m.get("verts") or pbr.get("verts") or 0),
        "size_bytes": int(m.get("size_bytes") or 0),
        "vram_est_mb": round(vram_est, 2),
        "quad_pct": retopo.get("quad_pct", m.get("quad_pct")),
        "non_manifold_edges": int(retopo.get("non_manifold_edges") or m.get("non_manifold_edges") or 0),
        "ao_mean": pbr.get("ao_mean", m.get("ao_mean")),
        "metallic_mean": pbr.get("metallic_mean", m.get("metallic_mean")),
        "roughness_mean": pbr.get("roughness_mean", m.get("roughness_mean")),
        "fidelity": fid,
        "bones": int(m.get("bones") or 0),
        "sockets": len(m.get("sockets") or []),
        "clips": clips,
        "stretch_max": rq.get("stretch_max"),
        "torn_pct": rq.get("torn_pct"),
        "foot_slide_h": fc.get("foot_slide_h"),
    }


def diff_jobs(job_a: dict[str, Any], job_b: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline `job_a` against candidate `job_b`."""
    a, b = _extract(job_a), _extract(job_b)
    deltas: dict[str, Any] = {}
    improved: list[str] = []
    regressed: list[str] = []

    def num_delta(key: str, *, lower_is_better: bool | None = None, tol: float = 1e-4) -> None:
        va, vb = a.get(key), b.get(key)
        if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
            return
        d = round(float(vb) - float(va), 4)
        deltas[key] = {"before": va, "after": vb, "delta": d}
        if abs(d) <= tol or lower_is_better is None:
            return
        is_better = d < 0 if lower_is_better else d > 0
        (improved if is_better else regressed).append(f"{key}: {va} -> {vb} ({d:+g})")

    num_delta("tris", lower_is_better=True)
    num_delta("verts", lower_is_better=None)
    num_delta("size_bytes", lower_is_better=True)
    num_delta("vram_est_mb", lower_is_better=True)
    num_delta("quad_pct", lower_is_better=False, tol=0.1)
    num_delta("non_manifold_edges", lower_is_better=True, tol=0)
    num_delta("ao_mean", lower_is_better=None)
    num_delta("metallic_mean", lower_is_better=None)
    num_delta("roughness_mean", lower_is_better=None)
    num_delta("fidelity", lower_is_better=False, tol=0.5)
    num_delta("bones", lower_is_better=None, tol=0)
    num_delta("sockets", lower_is_better=False, tol=0)
    num_delta("stretch_max", lower_is_better=True, tol=0.05)
    num_delta("torn_pct", lower_is_better=True, tol=0.05)
    num_delta("foot_slide_h", lower_is_better=True, tol=0.005)

    set_a, set_b = set(a["clips"]), set(b["clips"])
    clips_added = sorted(set_b - set_a)
    clips_removed = sorted(set_a - set_b)
    if clips_added:
        improved.append(f"clips added: {', '.join(clips_added[:8])}" + ("..." if len(clips_added) > 8 else ""))
    if clips_removed:
        regressed.append(f"clips removed: {', '.join(clips_removed[:8])}" + ("..." if len(clips_removed) > 8 else ""))

    return {
        "before": {"id": a["id"], "title": a["title"]},
        "after": {"id": b["id"], "title": b["title"]},
        "deltas": deltas,
        "clips_added": clips_added,
        "clips_removed": clips_removed,
        "improved": improved,
        "regressed": regressed,
    }
