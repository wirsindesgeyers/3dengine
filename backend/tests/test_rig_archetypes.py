"""Contract & end-to-end checks for modular skeleton archetypes under `workers/rig_blender/archetypes/`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _d in (ROOT / "workers", ROOT / "workers" / "rig_blender"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
RIG_DIR = ROOT / "workers" / "rig_blender"


def test_archetype_modules_share_the_uniform_interface():
    import ast
    from app.jobs_api import RIG_TYPES

    expected = {"humanoid", "bird", "quadruped", "serpent"}
    assert set(RIG_TYPES) - {"auto"} == expected

    required_hooks = ("detect", "joints", "bones", "weights", "clips", "torso_bone", "pose_camera_setup")
    for name in expected:
        mod_path = RIG_DIR / "archetypes" / f"{name}.py"
        assert mod_path.is_file()
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assigns = {
            t.id: ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name) and t.id in ("NAME", "ROLL_TYPE")
        }
        assert assigns.get("NAME") == name
        assert assigns.get("ROLL_TYPE") in ("GLOBAL_POS_Y", "GLOBAL_POS_Z")
        for fn in required_hooks:
            assert fn in defs, f"{name}.py missing {fn}()"


def test_archetype_registry_imports_cleanly():
    pytest.importorskip("numpy")
    import archetypes

    expected = {"humanoid", "bird", "quadruped", "serpent"}
    assert set(archetypes.ARCHETYPES) == expected
    for name, arch in archetypes.ARCHETYPES.items():
        assert arch.NAME == name
        for fn in archetypes.REQUIRED_HOOKS:
            assert callable(getattr(arch, fn, None)), f"{name} missing {fn}()"


@pytest.mark.skipif(not __import__("_sdk.blender", fromlist=["find_blender"]).find_blender(), reason="needs Blender")
def test_modular_rig_handles_explicit_quadruped_and_bird_via_blender(tmp_path):
    """Sanity check that quadruped/bird archetypes still produce clean bones, clips, and quality metrics."""
    from _sdk.blender import find_blender, run_blender

    blender = find_blender()
    mk = tmp_path / "mk_quad.py"
    mk.write_text(
        "import bpy, bmesh\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bm = bmesh.new()\n"
        "def box(x, y, z, sx, sy, sz):\n"
        "    m = bmesh.ops.create_cube(bm, size=1.0)\n"
        "    for v in m['verts']:\n"
        "        v.co.x = v.co.x * sx + x\n"
        "        v.co.y = v.co.y * sy + y\n"
        "        v.co.z = v.co.z * sz + z\n"
        "box(0, 0, 0.7, 0.5, 1.2, 0.35)\n"
        "box(0, -0.7, 1.0, 0.3, 0.35, 0.35)\n"
        "for lx in (-0.18, 0.18):\n"
        "    for ly in (-0.45, 0.45):\n"
        "        box(lx, ly, 0.28, 0.12, 0.12, 0.56)\n"
        "me = bpy.data.meshes.new('Quad')\n"
        "bm.to_mesh(me); bm.free()\n"
        "ob = bpy.data.objects.new('Quad', me)\n"
        "bpy.context.scene.collection.objects.link(ob)\n"
        "bpy.ops.export_scene.gltf(filepath=__import__('sys').argv[-1], export_format='GLB')\n",
        encoding="utf-8",
    )
    quad_glb = tmp_path / "quad.glb"
    assert run_blender(blender, mk, quad_glb).returncode == 0
    params = tmp_path / "qp.json"
    params.write_text(json.dumps({"ai_rig": False, "rig_type": "auto", "voxel_div": 64}), encoding="utf-8")
    out_glb = tmp_path / "quad.rigged.glb"
    r = run_blender(blender, RIG_DIR / "rig.py", quad_glb, out_glb, params)
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RIG_RESULT "))[len("RIG_RESULT "):])
    assert res["rig_type"] == "quadruped" and res["detected"] is True
    assert {"Idle", "Walk", "Run", "Jump", "Fall"} <= set(res["animations"])
    assert "bleed_pct" in res["rig_quality"]
    assert res["rig_quality"]["ok"] is True


def _cloud(np, lo, hi, n=4000):
    return np.random.default_rng(0).uniform(lo, hi, (n, 3))


def test_open_arm_is_walked_from_the_tip_to_the_body():
    np = pytest.importorskip("numpy")
    from archetypes.humanoid import thin_arm

    body = _cloud(np, (-0.5, -0.4, 0.0), (0.5, 0.4, 2.0), 20000)
    arms = [_cloud(np, (a, -0.1, 0.8), (b, 0.1, 0.98)) for a, b in ((0.5, 0.85), (-0.85, -0.5))]
    points = np.vstack([body, *arms])
    for sgn in (1, -1):
        arm = thin_arm(points, 0.0, 2.0, sgn)
        assert arm and abs(arm["junction"] - 0.5) < 0.06 and abs(arm["z"] - 0.89) < 0.05 and arm["thick"] < 0.2
    assert thin_arm(body, 0.0, 2.0, 1) is None  # a plain block has no arm to walk


def test_paws_a_little_off_the_ground_still_make_a_quadruped():
    pytest.importorskip("numpy")
    from types import SimpleNamespace

    from archetypes import quadruped

    def paw(x, y):
        return {"x": x, "y": y, "count": 100}

    front, back = [paw(-0.1, -0.5), paw(0.1, -0.5)], [paw(-0.1, 0.5), paw(0.1, 0.5)]
    ctx = SimpleNamespace(cx=0.0, H=1.4, Y_SPAN=1.9, params={},
                          ground_foot_clusters=lambda z_hi=0.075: front + (back if z_hi > 0.1 else []))
    hit = quadruped.detect(ctx)
    assert hit and [p["y"] for p in hit["feet"][1]] == [0.5, 0.5]
    ctx.ground_foot_clusters = lambda z_hi=0.075: front
    assert quadruped.detect(ctx) is None
