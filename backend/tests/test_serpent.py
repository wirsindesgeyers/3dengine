"""Limbless bodies (snakes, worms, eels): the `serpent` rig type end to end."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _d in (ROOT / "workers", ROOT / "workers" / "rig_blender", ROOT / "workers" / "export_blender"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


def test_serpent_is_a_rig_type_everywhere():
    import rig_profiles
    import vision_rig

    from app import chat as chatmod
    from app.jobs_api import RIG_TYPES

    assert "serpent" in RIG_TYPES and "serpent" in vision_rig.VALID_RIG_TYPES
    assert vision_rig.pick_vision_rig_type("auto", {"rig_type": "serpent"}) == "serpent"
    act, par = chatmod._sanitize_step("rig", {"rig_type": "serpent"}, {"id": "j1"}, True, None)
    assert act == "rig" and par["rig_type"] == "serpent"
    # Unreal: the spine bones keep their order, the head keeps its name
    names = ["Root", "Head", "Body01", "Body02", "Body14"]
    ue = rig_profiles.remap_skeleton(names, "unreal")
    assert ue["Body01"] == "spine_01" and ue["Body14"] == "spine_14" and ue["Head"] == "head"
    assert rig_profiles.is_humanoid_skeleton(names) is False


def test_chat_keywords_pick_the_serpent_rig():
    from app import chat as chatmod

    job = {"id": "j1", "status": "done", "pipeline": "image_to_3d_tex", "params": {}, "result": {"metrics": {}}}
    r = chatmod.plan("faz o esqueleto dessa cobra pra ela rastejar", job, [], {}, [])
    assert r["action"] == "rig" and r["params"]["rig_type"] == "serpent"


@pytest.mark.skipif(not __import__("_sdk.blender", fromlist=["find_blender"]).find_blender(), reason="needs Blender")
def test_serpent_rig_on_a_coiled_snake(tmp_path):
    """Builds a snake whose coils touch, rigs it on `auto` and checks the skeleton and the skin."""
    from _sdk.blender import find_blender, run_blender

    blender = find_blender()
    bench = ROOT / "backend" / "bench" / "research" / "serpent"
    r = run_blender(blender, bench / "make_snakes.py", tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    params = tmp_path / "p.json"
    params.write_text(json.dumps({"ai_rig": False, "preset": "creature"}), encoding="utf-8")
    out = tmp_path / "coil.rigged.glb"
    r = run_blender(blender, ROOT / "workers" / "rig_blender" / "rig.py", tmp_path / "snake_coil.glb", out, params)
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("RIG_RESULT "))
    res = json.loads(line[len("RIG_RESULT "):])
    assert res["rig_type"] == "serpent" and res["detected"]
    assert res["bones"] >= 16  # Root + Head + 14..28 body bones (a coil gets more)
    assert {"Idle", "Walk", "Run", "Sidewinding", "Concertina", "Attack", "Hit", "Fall"} <= set(res["animations"])
    by_name = {c["name"]: c for c in res["clips"]}
    assert by_name["Sidewinding"]["group"] == "move" and by_name["Sidewinding"]["loop"] is True
    assert by_name["Concertina"]["group"] == "move" and by_name["Concertina"]["loop"] is True
    assert res["rig_quality"]["ok"] is True
    assert res["rig_quality"]["torn_pct"] == 0.0
    assert res["rig_quality"]["bleed_pct"] < 1.0
    r = run_blender(blender, bench / "eval_rig.py", out)
    ev = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("EVAL "))[5:])
    # B-spline spine skinning + fixed Root hinge: touching coils keep <1% bleed and 0% tearing across all clips
    assert max(c["bleed_pct"] for c in ev["clips"].values()) < 1.0
    assert max(c["stretch_max"] for c in ev["clips"].values()) < 1.5
    assert max(c["torn_pct"] for c in ev["clips"].values()) == 0.0


@pytest.mark.skipif(not __import__("_sdk.blender", fromlist=["find_blender"]).find_blender(), reason="needs Blender")
def test_rig_auto_retry_recovers_from_bad_coil_skinning(tmp_path):
    """When first skinning fails rig_quality (`ok == False`), auto-retry recovers and keeps the better GLB."""
    from _sdk.blender import find_blender, run_blender

    blender = find_blender()
    bench = ROOT / "backend" / "bench" / "research" / "serpent"
    assert run_blender(blender, bench / "make_snakes.py", tmp_path).returncode == 0
    params = tmp_path / "bad.json"
    params.write_text(json.dumps({
        "ai_rig": False,
        "preset": "creature",
        "rig_type": "serpent",
        "serpent_skin": "heat",
        "voxel_div": 64,
    }), encoding="utf-8")
    out = tmp_path / "coil_retry.rigged.glb"
    r = run_blender(blender, ROOT / "workers" / "rig_blender" / "rig.py", tmp_path / "snake_coil.glb", out, params)
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RIG_RESULT "))[len("RIG_RESULT "):])
    q = res["rig_quality"]
    assert q["retried"] is True and q["retry_improved"] is True
    assert q["first_attempt"]["stretch_max"] > 5.0
    assert q["ok"] is True and q["stretch_max"] < 1.8 and q["torn_pct"] == 0.0 and q["bleed_pct"] < 1.0


_LOW_POLY_FOX = """
import sys, bpy
from mathutils import Vector
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
parts = [((0, 0, 0.62), (0.30, 1.00, 0.30)), ((0, -0.62, 0.84), (0.22, 0.34, 0.24)),  # trunk, head
         ((0, -0.50, 0.72), (0.16, 0.22, 0.26)), ((0, 0.92, 0.66), (0.09, 0.95, 0.09))]  # neck, long tail
parts += [((x, y, 0.25), (0.09, 0.10, 0.52)) for x in (-0.10, 0.10) for y in (-0.38, 0.38)]  # legs
for at, size in parts:
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    bpy.context.object.scale = size
    bpy.ops.object.transform_apply(scale=True)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.join()
o = bpy.context.object
o.data.remesh_voxel_size = 0.03
bpy.ops.object.voxel_remesh()
m = o.modifiers.new("d", "DECIMATE")
m.ratio = 900 / sum(len(p.vertices) - 2 for p in o.data.polygons)
bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB")
"""


@pytest.mark.skipif(not __import__("_sdk.blender", fromlist=["find_blender"]).find_blender(), reason="needs Blender")
def test_a_low_poly_four_legged_animal_is_not_a_serpent(tmp_path):
    """A long trunk with a long thin tail on a few hundred triangles used to come out as a snake."""
    from _sdk.blender import find_blender, run_blender

    blender = find_blender()
    (tmp_path / "fox.py").write_text(_LOW_POLY_FOX, encoding="utf-8")
    assert run_blender(blender, tmp_path / "fox.py", tmp_path / "fox.glb").returncode == 0
    params = tmp_path / "p.json"
    params.write_text(json.dumps({"ai_rig": False, "preset": "creature", "animations": False}), encoding="utf-8")
    r = run_blender(blender, ROOT / "workers" / "rig_blender" / "rig.py", tmp_path / "fox.glb", tmp_path / "o.glb", params)
    res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RIG_RESULT "))[len("RIG_RESULT "):])
    assert res["rig_type"] == "quadruped" and res["detected"]


def test_splitting_long_edges_keeps_the_surface_closed():
    np = pytest.importorskip("numpy")
    from rig_geom import split_long_edges

    # a box 1 x 1 x 8 with its 12 triangles
    p = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 8)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    t = np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])
    q, s = split_long_edges(p, t, target=2000)
    assert np.allclose(q[:8], p) and len(q) > 500

    def area(v, f):
        return np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2

    assert area(q, s) == pytest.approx(area(p, t))
    edges = np.sort(s[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1].tolist()) == {2}  # every edge shared by two faces


def test_body_pose_hints_and_live_rig_types():
    from _sdk import ai as sdk_ai
    from app.jobs_api import RIG_TYPES, live_rig_types

    # Live rig types cover all archetypes including serpent
    assert set(RIG_TYPES) <= set(live_rig_types())

    # Serpent pose prevents crossing coils and uses overhead 3/4 framing
    pose, cam = sdk_ai.body_pose_hint("cobra verde venenosa", preset="creature", rig_type="auto")
    assert "S-curve" in pose and "NEVER touch, overlap, cross" in pose and "overhead" in cam

    # Bird pose separates wings from torso
    pose_b, _ = sdk_ai.body_pose_hint("galinha low poly", preset="creature", rig_type="auto")
    assert "wings" in pose_b and "gap" in pose_b

    # Explicit serpent override wins regardless of text
    pose_exp, _ = sdk_ai.body_pose_hint("criatura estranha", rig_type="serpent")
    assert "S-curve" in pose_exp

    # Standalone objects default to 3/4 view instead of flat front view
    prompt = sdk_ai.image_prompt_for_3d(None, "wooden treasure chest", suffix=sdk_ai.PROP_PROMPT_SUFFIX)
    assert "three-quarter view" in prompt


def test_humanoids_are_drawn_in_a_t_pose_and_animals_ignore_the_pose():
    from _sdk import ai as sdk_ai

    pose, cam = sdk_ai.body_pose_hint("a knight", preset="character")
    assert "T-pose" in pose and "horizontal" in pose and "front view" in cam
    a_pose, _ = sdk_ai.body_pose_hint("a knight", preset="character", pose="apose")
    assert "A-pose" in a_pose and "45 degrees" in a_pose
    assert "T-pose" in sdk_ai.body_pose_hint("goblin", preset="creature", pose="tpose")[0]  # a biped creature
    for idea, rig in (("cobra verde", ""), ("galinha", ""), ("a wolf", ""), ("thing", "serpent"), ("thing", "bird")):
        assert "pose" not in sdk_ai.body_pose_hint(idea, preset="creature", rig_type=rig, pose="tpose")[0].split(":")[0]
        assert "T-pose" not in sdk_ai.body_pose_hint(idea, preset="creature", rig_type=rig, pose="tpose")[0]
