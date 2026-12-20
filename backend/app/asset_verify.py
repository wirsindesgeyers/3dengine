"""One-call technical QA verifier for a single 3dengine asset (pure Python, zero torch).

Evaluates 5 axes — shape/scale, PBR/ORM, topology, rig/weights/feet, and sockets — returning
a structured `pass | warn | fail` verdict plus exact `suggested_calls` the agent can execute
immediately to fix any detected issue.
"""

from __future__ import annotations

from typing import Any

from . import pack_audit, rig_report


def verify_job(
    job: dict[str, Any],
    *,
    target: str = "roblox",
    project_rules: list[str] | None = None,
) -> dict[str, Any]:
    """Run all deterministic QA checks on one finished job."""
    jid = str(job.get("id") or "")
    title = str(job.get("title") or jid)
    params = job.get("params") or {}
    res = job.get("result") or {}
    metrics = res.get("metrics") or {}
    stages = res.get("stages") or []

    pbr_stage = next((s.get("data") or {} for s in stages if s.get("worker") == "texture_pbr"), None)
    retopo_stage = next((s.get("data") or {} for s in stages if s.get("worker") == "retopo_blender"), None)
    is_pixal3d = params.get("engine") == "pixal3d" or any(
        str(s.get("worker") or "").startswith("pixal3d") for s in stages
    )

    axes: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    score = 100

    # 1. Shape & canonical scale
    tris = int(metrics.get("tris") or (pbr_stage or {}).get("tris") or 0)
    cap = pack_audit.TARGET_TRIS_WARN.get(target, pack_audit.TARGET_TRIS_WARN["roblox"])
    dims = metrics.get("dimensions_m")
    shape_notes: list[str] = []
    shape_status = "pass"
    if tris > cap:
        shape_status = "warn"
        shape_notes.append(f"tris={tris:,} exceeds {target} budget ({cap:,})")
        score -= 12
        calls.append({
            "tool": "reprocess_model",
            "args": {"job_id": jid, "target_tris": cap},
            "why": f"Bring triangle count under {target} budget ({cap:,}).",
        })
    if target in ("roblox", "godot", "unity", "unreal") and isinstance(dims, (list, tuple)) and len(dims) == 3:
        tall = max(float(d) for d in dims if isinstance(d, (int, float)))
        if tall < 0.05 or tall > 30.0:
            shape_status = "warn"
            shape_notes.append(f"unusual scale max_dim={tall:.2f}m for {target}")
            score -= 8
    axes["shape_scale"] = {"status": shape_status, "tris": tris, "budget": cap, "dimensions_m": dims, "notes": shape_notes}

    # 2. PBR / ORM
    has_pbr = bool(pbr_stage) or bool(metrics.get("pbr"))
    ao_mean = (pbr_stage or {}).get("ao_mean", metrics.get("ao_mean"))
    met_mean = (pbr_stage or {}).get("metallic_mean", metrics.get("metallic_mean"))
    rgh_mean = (pbr_stage or {}).get("roughness_mean", metrics.get("roughness_mean"))
    pbr_notes: list[str] = []
    pbr_status = "pass"
    if not has_pbr and not is_pixal3d and params.get("texture") is not False and params.get("paint") != "faces":
        pbr_status = "warn"
        pbr_notes.append("legacy multiview texture (no hybrid 3D PBR/ORM)")
        score -= 10
    if params.get("preset") in ("character", "creature") and isinstance(met_mean, (int, float)) and met_mean > 0.65:
        pbr_status = "warn"
        pbr_notes.append(f"high metallic_mean={met_mean:.2f} on organic {params.get('preset')}")
        score -= 15
        calls.append({
            "tool": "create_model",
            "args": {"metallic_max": 0.25},
            "why": "Cap metallic channel on dark/wet organic creatures to remove plastic/metal sheen.",
        })
    if isinstance(ao_mean, (int, float)) and ao_mean < 0.70:
        pbr_status = "warn" if pbr_status == "pass" else pbr_status
        pbr_notes.append(f"dark ao_mean={ao_mean:.2f}")
        score -= 6
    axes["pbr"] = {
        "status": pbr_status,
        "hybrid_pbr": has_pbr,
        "ao_mean": ao_mean,
        "metallic_mean": met_mean,
        "roughness_mean": rgh_mean,
        "notes": pbr_notes,
    }

    # 3. Topology
    quad_pct = (retopo_stage or {}).get("quad_pct", metrics.get("quad_pct"))
    nm = int((retopo_stage or {}).get("non_manifold_edges") or metrics.get("non_manifold_edges") or 0)
    topo_notes: list[str] = []
    topo_status = "pass"
    if nm > 0:
        topo_status = "warn"
        topo_notes.append(f"{nm} non-manifold edge(s)")
        score -= 10
        calls.append({
            "tool": "retopo_model",
            "args": {"job_id": jid, "target_faces": min(4000, max(1500, cap // 3))},
            "why": "Clean non-manifold edges into quad topology.",
        })
    if quad_pct is not None and float(quad_pct) < 85.0:
        topo_status = "warn"
        topo_notes.append(f"quad_pct={float(quad_pct):.1f}% (<85%)")
        score -= 6
    axes["topology"] = {
        "status": topo_status,
        "retopo": bool(retopo_stage) or quad_pct is not None,
        "quad_pct": quad_pct,
        "non_manifold_edges": nm,
        "notes": topo_notes,
    }

    # 4. Rig, skinning & foot contact
    is_rigged = bool(metrics.get("rig_type") or metrics.get("joints"))
    rig_status = "pass"
    rig_notes: list[str] = []
    findings: list[dict[str, str]] = []
    sockets: list[dict[str, Any]] = list(metrics.get("sockets") or [])
    if is_rigged:
        findings = rig_report.rig_findings(metrics)
        highs = [f for f in findings if f.get("severity") == "high"]
        meds = [f for f in findings if f.get("severity") == "medium"]
        if highs:
            rig_status = "fail"
            score -= 25
            calls.append({
                "tool": "inspect_rig",
                "args": {"job_id": jid},
                "why": highs[0]["what"],
            })
        elif meds:
            rig_status = "warn"
            score -= 10
            calls.append({
                "tool": "inspect_rig",
                "args": {"job_id": jid},
                "why": meds[0]["what"],
            })
        rig_notes.extend(f["what"] for f in findings[:4])
        axes["rig"] = {
            "status": rig_status,
            "rig_type": metrics.get("rig_type"),
            "rig_quality": metrics.get("rig_quality"),
            "foot_contact": metrics.get("foot_contact"),
            "findings": findings,
            "notes": rig_notes,
        }
        axes["sockets"] = {
            "status": "pass" if sockets else "warn",
            "count": len(sockets),
            "names": [s.get("name") for s in sockets],
            "notes": [] if sockets else ["older rig without engine attachment sockets"],
        }
        if not sockets:
            score -= 4
            calls.append({
                "tool": "rig_model",
                "args": {"job_id": jid},
                "why": "Re-rig to add 3-view inspection maps, 26 clips, foot-contact QA, and sockets.",
            })
    else:
        axes["rig"] = {"status": "skip", "notes": ["static asset (not rigged)"]}
        axes["sockets"] = {"status": "skip", "count": 0, "notes": []}

    score = max(0, min(100, score))
    statuses = [a["status"] for a in axes.values() if a["status"] != "skip"]
    verdict = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {
        "job_id": jid,
        "title": title,
        "target": target,
        "verdict": verdict,
        "score": score,
        "axes": axes,
        "suggested_calls": calls,
        "project_rules": list(project_rules or []),
    }
