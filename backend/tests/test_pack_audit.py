"""Tests for Wave 3 game-pack auditing (`pack_audit`)."""

from __future__ import annotations

from app.pack_audit import audit_jobs


def test_audit_jobs_scores_healthy_and_flags_issues():
    healthy = {
        "id": "ok1",
        "title": "Knight",
        "status": "done",
        "params": {"preset": "character", "texture": True},
        "result": {
            "metrics": {
                "tris": 8000,
                "verts": 4200,
                "texture_size": 1024,
                "maps": ["baseColor", "metallicRoughness", "normal"],
                "rig_type": "humanoid",
                "sockets": [{"name": "HandR_Grip", "bone": "RightHand"}],
                "rig_quality": {"ok": True},
                "foot_contact": {"ok": True, "floor_penetration_h": 0.01, "foot_slide_h": 0.05},
            },
            "stages": [
                {"worker": "texture_pbr", "data": {"ao_mean": 0.9, "metallic_mean": 0.2}},
                {"worker": "retopo_blender", "data": {"quad_pct": 100.0, "non_manifold_edges": 0}},
            ],
        },
    }
    bad = {
        "id": "bad1",
        "title": "Slime",
        "status": "done",
        "params": {"preset": "creature", "texture": True},
        "result": {
            "metrics": {
                "tris": 28000,
                "verts": 15000,
                "texture_size": 2048,
                "maps": ["baseColor", "metallicRoughness"],
                "rig_type": "humanoid",
                "foot_contact": {"ok": False, "floor_penetration_h": 0.08, "foot_slide_h": 0.22},
            },
            "stages": [
                {"worker": "texture_pbr", "data": {"ao_mean": 0.85, "metallic_mean": 0.82}},
            ],
        },
    }

    r_ok = audit_jobs([healthy], target="roblox")
    assert r_ok["score"] == 100 and r_ok["grade"] == "A"
    assert r_ok["pbr_ready_pct"] == 100.0 and r_ok["sockets_total"] == 1 and r_ok["warnings"] == []

    r_mix = audit_jobs([healthy, bad], target="roblox")
    assert r_mix["asset_count"] == 2 and r_mix["total_tris"] == 36000
    assert r_mix["foot_contact_issues"] == 1 and r_mix["score"] < 100
    texts = [w["warning"] for w in r_mix["warnings"]]
    assert any("exceeds roblox budget" in t for t in texts)
    assert any("high metallic_mean" in t for t in texts)
    assert any("foot_contact issue" in t for t in texts)


def test_audit_jobs_flags_unusual_scale_and_floating_rig():
    weird = {
        "id": "w1",
        "title": "TinyFloat",
        "status": "done",
        "params": {"preset": "character", "texture": True},
        "result": {
            "metrics": {
                "tris": 2000,
                "verts": 1100,
                "dimensions_m": [0.01, 0.02, 0.01],
                "height": 1.0,
                "body_map": {"z0": 0.25},
                "rig_type": "humanoid",
            },
            "stages": [{"worker": "texture_pbr", "data": {"ao_mean": 0.9, "metallic_mean": 0.1}}],
        },
    }
    r = audit_jobs([weird], target="roblox")
    texts = [w["warning"] for w in r["warnings"]]
    assert any("unusual scale" in t for t in texts)
    assert any("rig base offset" in t for t in texts)
