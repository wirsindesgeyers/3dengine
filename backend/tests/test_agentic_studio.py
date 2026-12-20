"""Unit tests for the agentic studio tools: `asset_verify`, `model_diff`, and `project.rules`."""

from __future__ import annotations

from app.asset_verify import verify_job
from app.model_diff import diff_jobs
from app.projects import clean_settings


def test_verify_job_flags_issues_and_suggests_calls():
    bad = {
        "id": "b1",
        "title": "WetMonster",
        "status": "done",
        "params": {"preset": "creature", "texture": True},
        "result": {
            "metrics": {
                "tris": 25000,
                "dimensions_m": [1.0, 1.0, 1.0],
                "rig_type": "humanoid",
                "rig_quality": {"ok": False, "stretch_max": 4.2, "torn_pct": 6.0, "worst_clip": "Cheer"},
                "foot_contact": {"ok": False, "floor_penetration_h": 0.05, "foot_slide_h": 0.2},
            },
            "stages": [{"worker": "texture_pbr", "data": {"ao_mean": 0.85, "metallic_mean": 0.8}}],
        },
    }
    r = verify_job(bad, target="roblox", project_rules=["metallic_max=0.25 em criaturas"])
    assert r["verdict"] == "fail" and r["score"] < 70
    assert r["project_rules"] == ["metallic_max=0.25 em criaturas"]
    tools = {c["tool"] for c in r["suggested_calls"]}
    assert {"reprocess_model", "create_model", "inspect_rig", "rig_model"} <= tools


def test_verify_job_passes_clean_asset():
    good = {
        "id": "g1",
        "title": "Hero",
        "status": "done",
        "params": {"preset": "character", "texture": True},
        "result": {
            "metrics": {
                "tris": 8000,
                "dimensions_m": [1.0, 1.7, 0.6],
                "rig_type": "humanoid",
                "sockets": [{"name": "HandR_Grip", "bone": "RightHand"}],
                "rig_quality": {"ok": True},
                "foot_contact": {"ok": True, "floor_penetration_h": 0.0, "foot_slide_h": 0.02},
            },
            "stages": [
                {"worker": "texture_pbr", "data": {"ao_mean": 0.92, "metallic_mean": 0.1}},
                {"worker": "retopo_blender", "data": {"quad_pct": 99.0, "non_manifold_edges": 0}},
            ],
        },
    }
    r = verify_job(good, target="roblox")
    assert r["verdict"] == "pass" and r["score"] == 100 and r["suggested_calls"] == []


def test_diff_jobs_reports_numeric_and_clip_deltas():
    a = {
        "id": "a1",
        "title": "Old",
        "result": {
            "metrics": {
                "tris": 18000,
                "size_bytes": 2_000_000,
                "texture_size": 1024,
                "maps": ["baseColor"],
                "clips": [{"name": "Idle"}, {"name": "Walk"}],
                "sockets": [],
            },
            "stages": [{"worker": "texture_pbr", "data": {"metallic_mean": 0.80, "ao_mean": 0.90}}],
        },
    }
    b = {
        "id": "b1",
        "title": "New",
        "result": {
            "metrics": {
                "tris": 8000,
                "size_bytes": 1_200_000,
                "texture_size": 1024,
                "maps": ["baseColor", "metallicRoughness"],
                "clips": [{"name": "Idle"}, {"name": "Walk"}, {"name": "Die"}],
                "sockets": [{"name": "HandR_Grip"}],
            },
            "stages": [{"worker": "texture_pbr", "data": {"metallic_mean": 0.25, "ao_mean": 0.91}}],
        },
    }
    d = diff_jobs(a, b)
    assert d["deltas"]["tris"]["delta"] == -10000
    assert d["deltas"]["metallic_mean"]["delta"] == -0.55
    assert d["clips_added"] == ["Die"] and d["clips_removed"] == []
    assert any("tris:" in s for s in d["improved"])
    assert any("sockets:" in s for s in d["improved"])


def test_project_rules_cleaned_and_capped():
    s = clean_settings({"target": "roblox", "rules": ["  r1  ", "", *([f"x{i}" for i in range(25)])]})
    assert len(s["rules"]) == 20 and s["rules"][0] == "r1"
