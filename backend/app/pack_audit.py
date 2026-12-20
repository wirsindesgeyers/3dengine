"""Game-pack / project technical auditor (pure Python, zero torch, zero Blender).

Summarizes polygon budgets, estimated texture VRAM, PBR/ORM health, quad retopology
coverage, rigging/socket/foot-contact readiness, and actionable warnings across a set
of finished 3dengine jobs.
"""

from __future__ import annotations

from typing import Any

# Target triangle budgets per single asset for common game engines.
TARGET_TRIS_WARN: dict[str, int] = {
    "roblox": 20_000,
    "mobile": 12_000,
    "godot": 35_000,
    "unity": 35_000,
    "unreal": 60_000,
    "free": 80_000,
    "print3d": 500_000,
}


def _estimate_tex_vram_mb(tex_size: int, maps: list[str] | None) -> float:
    """Rough uncompressed GPU memory (RGBA8 + ~33% mipmaps) for the baked maps of one asset."""
    if not tex_size or tex_size <= 0:
        return 0.0
    n_maps = max(1, len(maps or ["baseColor"]))
    bytes_per_map = tex_size * tex_size * 4 * 1.33
    return (bytes_per_map * n_maps) / (1024 * 1024)


def audit_jobs(jobs: list[dict[str, Any]], *, target: str = "roblox") -> dict[str, Any]:
    """Return a structured performance and quality report for finished jobs."""
    done = [j for j in jobs if j.get("status") == "done"]
    per_asset_cap = TARGET_TRIS_WARN.get(target, TARGET_TRIS_WARN["roblox"])

    total_tris = 0
    total_verts = 0
    total_vram_mb = 0.0
    pbr_count = 0
    retopo_count = 0
    quad_pcts: list[float] = []
    non_manifold_total = 0
    rigged_count = 0
    sockets_total = 0
    foot_issues = 0
    warnings: list[dict[str, str]] = []
    assets: list[dict[str, Any]] = []
    penalty = 0

    for job in done:
        jid = str(job.get("id") or "")
        title = str(job.get("title") or jid)
        params = job.get("params") or {}
        res = job.get("result") or {}
        metrics = res.get("metrics") or {}
        stages = res.get("stages") or []

        pbr_stage = next((s.get("data") or {} for s in stages if s.get("worker") == "texture_pbr"), None)
        retopo_stage = next((s.get("data") or {} for s in stages if s.get("worker") == "retopo_blender"), None)

        tris = int(metrics.get("tris") or (pbr_stage or {}).get("tris") or 0)
        verts = int(metrics.get("verts") or (pbr_stage or {}).get("verts") or 0)
        tex_size = int(metrics.get("texture_size") or (pbr_stage or {}).get("texture_size") or 0)
        maps = list(metrics.get("maps") or (pbr_stage or {}).get("maps") or [])
        vram_mb = _estimate_tex_vram_mb(tex_size, maps)

        has_pbr = bool(pbr_stage) or bool(metrics.get("pbr"))
        is_pixal3d = params.get("engine") == "pixal3d" or any(
            str(s.get("worker") or "").startswith("pixal3d") for s in stages
        )
        if has_pbr:
            pbr_count += 1
        if retopo_stage:
            retopo_count += 1
            if retopo_stage.get("quad_pct") is not None:
                quad_pcts.append(float(retopo_stage["quad_pct"]))
            non_manifold_total += int(retopo_stage.get("non_manifold_edges") or 0)

        is_rigged = bool(metrics.get("rig_type") or metrics.get("joints"))
        sockets = list(metrics.get("sockets") or [])
        if is_rigged:
            rigged_count += 1
            sockets_total += len(sockets)

        ao_mean = (pbr_stage or {}).get("ao_mean", metrics.get("ao_mean"))
        met_mean = (pbr_stage or {}).get("metallic_mean", metrics.get("metallic_mean"))
        rq = metrics.get("rig_quality") or {}
        fc = metrics.get("foot_contact") or {}

        asset_warns: list[str] = []
        if tris > per_asset_cap:
            asset_warns.append(f"tris={tris:,} exceeds {target} budget ({per_asset_cap:,})")
            penalty += 8
        if not has_pbr and not is_pixal3d and params.get("texture") is not False and params.get("paint") != "faces":
            asset_warns.append("legacy multiview texture (no hybrid 3D PBR/ORM)")
            penalty += 4
        if params.get("preset") in ("character", "creature") and isinstance(met_mean, (int, float)) and met_mean > 0.65:
            asset_warns.append(f"high metallic_mean={met_mean:.2f} on organic {params.get('preset')} (try metallic_max=0.25)")
            penalty += 6
        if isinstance(ao_mean, (int, float)) and ao_mean < 0.70:
            asset_warns.append(f"dark ao_mean={ao_mean:.2f} (check crevices)")
            penalty += 3
        if retopo_stage and int(retopo_stage.get("non_manifold_edges") or 0) > 0:
            nm = int(retopo_stage["non_manifold_edges"])
            asset_warns.append(f"{nm} non-manifold edge(s) after retopo")
            penalty += 5
        if is_rigged and rq and not rq.get("ok", True):
            asset_warns.append(f"rig_quality failed in {rq.get('worst_clip') or '?'} (torn={rq.get('torn_pct')}%)")
            penalty += 10
        if is_rigged and fc and not fc.get("ok", True):
            foot_issues += 1
            asset_warns.append(f"foot_contact issue (pen={fc.get('floor_penetration_h')}H, slide={fc.get('foot_slide_h')}H)")
            penalty += 6
        dims = metrics.get("dimensions_m")
        if target in ("roblox", "godot", "unity", "unreal") and isinstance(dims, (list, tuple)) and len(dims) == 3:
            tall = max(float(d) for d in dims if isinstance(d, (int, float)))
            if tall < 0.05 or tall > 30.0:
                asset_warns.append(f"unusual scale max_dim={tall:.2f}m for {target} (expected ~0.05m..30m)")
                penalty += 3
        bm = metrics.get("body_map") or {}
        if is_rigged and isinstance(bm.get("z0"), (int, float)) and isinstance(metrics.get("height"), (int, float)):
            h_val = float(metrics["height"])
            z0 = float(bm["z0"])
            if h_val > 1e-4 and abs(z0) > 0.08 * h_val:
                asset_warns.append(f"rig base offset z0={z0:.3f} (check grounding at Y=0)")
                penalty += 3

        for w in asset_warns:
            warnings.append({"job_id": jid, "title": title, "warning": w})

        total_tris += tris
        total_verts += verts
        total_vram_mb += vram_mb
        assets.append({
            "id": jid,
            "title": title,
            "tris": tris,
            "verts": verts,
            "texture_size": tex_size,
            "vram_est_mb": round(vram_mb, 2),
            "pbr": has_pbr,
            "retopo": bool(retopo_stage),
            "quad_pct": (retopo_stage or {}).get("quad_pct"),
            "rigged": is_rigged,
            "sockets": len(sockets),
            "ao_mean": ao_mean,
            "metallic_mean": met_mean,
            "warnings": asset_warns,
        })

    n = len(done)
    score = max(0, min(100, 100 - (round(penalty / max(1, n)) if n else 0))) if n else 0
    grade = "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D"

    return {
        "target": target,
        "asset_count": n,
        "skipped_count": len(jobs) - n,
        "total_tris": total_tris,
        "total_verts": total_verts,
        "estimated_tex_vram_mb": round(total_vram_mb, 2),
        "pbr_ready_pct": round(100.0 * pbr_count / n, 1) if n else 0.0,
        "retopo_count": retopo_count,
        "avg_quad_pct": round(sum(quad_pcts) / len(quad_pcts), 1) if quad_pcts else None,
        "non_manifold_total": non_manifold_total,
        "rigged_count": rigged_count,
        "sockets_total": sockets_total,
        "foot_contact_issues": foot_issues,
        "score": score,
        "grade": grade,
        "warnings": warnings,
        "assets": assets,
    }
