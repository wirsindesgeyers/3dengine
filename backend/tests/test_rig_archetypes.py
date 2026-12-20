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

    expected = {"humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid"}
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

    expected = {"humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid"}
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


def _box(np, x, y, z, n=6000, seed=1):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(*x, n), r.uniform(*y, n), r.uniform(*z, n)]


def _t_pose_cloud(np, tilt=0.0):
    """A figure in a T-pose with a hat brim wider than its arms (a flat disc, as deep as it is wide)."""
    parts = [_box(np, (-0.25, 0.25), (-0.15, 0.15), (0.9, 1.6), 20000), _box(np, (-0.12, 0.12), (-0.12, 0.12), (1.6, 1.9)),
             _box(np, (-0.2, -0.04), (-0.08, 0.08), (0.0, 0.9)), _box(np, (0.04, 0.2), (-0.08, 0.08), (0.0, 0.9)),
             _box(np, (-0.8, 0.8), (-0.8, 0.8), (1.72, 1.77), 20000)]
    for sgn in (1, -1):
        xs = np.random.default_rng(5).uniform(0.25, 0.85, 8000)
        z0 = 1.27 - tilt * (xs - 0.25)  # tilt > 0: the arm slopes down towards the hand
        r = np.random.default_rng(6)
        parts.append(np.c_[sgn * xs, r.uniform(-0.07, 0.07, 8000), z0 + r.uniform(-0.07, 0.07, 8000)])
    return np.vstack(parts)


def test_open_arm_tube_is_found_and_the_hat_brim_is_not_an_arm():
    np = pytest.importorskip("numpy")
    from archetypes.humanoid import track_open_arm

    pts = _t_pose_cloud(np)
    H = float(pts[:, 2].max() - pts[:, 2].min())
    for sgn in (1, -1):
        arm = track_open_arm(pts, 0.0, H, sgn)
        assert arm is not None
        assert abs(arm["tip"] - 0.85) < 0.06 and abs(arm["junction"] - 0.27) < 0.08
        assert abs(arm["z0"] + arm["slope"] * 0.5 - 1.27) < 0.05  # the height line runs through the arm
        assert 0.1 < arm["thick"] < 0.2
    brim_only = np.vstack([_box(np, (-0.25, 0.25), (-0.15, 0.15), (0.0, 1.6), 20000), _box(np, (-0.8, 0.8), (-0.8, 0.8), (1.72, 1.77), 20000)])
    assert track_open_arm(brim_only, 0.0, 1.77, 1) is None


def test_arms_sloping_down_are_followed_and_called_an_a_pose():
    np = pytest.importorskip("numpy")
    from archetypes.humanoid import arm_elevation, classify_arm_pose, track_open_arm

    pts = _t_pose_cloud(np, tilt=0.9)
    arm = track_open_arm(pts, 0.0, float(pts[:, 2].max() - pts[:, 2].min()), 1)
    assert arm is not None and -1.1 < arm["slope"] < -0.7  # about 42 degrees below horizontal
    assert abs(arm_elevation((0, 0, 1), (1, 0, 1)) - 90) < 1e-6  # held out flat
    assert abs(arm_elevation((0, 0, 1), (0, 0, 0))) < 1e-6  # hanging
    assert classify_arm_pose({"L": 89, "R": 91}) == "t_pose"
    assert classify_arm_pose({"L": 45, "R": 50}) == "a_pose"
    assert classify_arm_pose({"L": 8, "R": 12}) == "arms_down"
    assert classify_arm_pose({"L": 150, "R": 160}) == "arms_up"


def test_pose_report_and_neutral_pose():
    pytest.importorskip("numpy")
    from archetypes.humanoid import neutral_pose, pose_report

    class V(tuple):
        def __getitem__(self, i):
            return tuple.__getitem__(self, i)

    P = {"shoulderL": V((0.2, 0, 1.4)), "wristL": V((0.8, 0, 1.4)), "shoulderR": V((-0.2, 0, 1.4)), "wristR": V((-0.8, 0, 1.4))}
    rep = pose_report(P, True)
    assert rep["arms"] == "t_pose" and rep["arms_apart"] and rep["neutral_pose"]
    assert set(neutral_pose(None, {"pose": rep})) == {"LeftUpperArm", "RightUpperArm"}
    down = pose_report({**P, "wristL": V((0.25, 0, 0.8)), "wristR": V((-0.25, 0, 0.8))}, True)
    assert down["arms"] == "arms_down" and not down["arms_apart"] and neutral_pose(None, {"pose": down}) == {}
    lost = pose_report(P, False)  # the arms were not found: nothing is claimed, nothing is moved
    assert lost["arms"] == "unknown" and not lost["neutral_pose"]


_MAKE_T_POSE = """
import bpy, bmesh, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
def box(x, y, z, sx, sy, sz):
    m = bmesh.ops.create_cube(bm, size=1.0)
    for v in m['verts']:
        v.co.x = v.co.x * sx + x
        v.co.y = v.co.y * sy + y
        v.co.z = v.co.z * sz + z
box(0, 0, 1.2, 0.5, 0.28, 0.7)            # torso
box(0, 0, 1.78, 0.3, 0.3, 0.3)            # head
box(0, 0, 2.05, 1.5, 1.5, 0.05)           # a hat brim wider than the arms
for s in (-1, 1):
    box(s * 0.13, 0, 0.45, 0.2, 0.2, 0.9)  # legs
    box(s * 0.6, 0, 1.38, 0.7, 0.16, 0.16)  # arms held straight out
me = bpy.data.meshes.new('T')
bm.to_mesh(me); bm.free()
bpy.context.scene.collection.objects.link(bpy.data.objects.new('T', me))
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format='GLB')
"""

_READ_ARMS = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30  # the clips are 30 fps: the importer converts the time by the scene's rate
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
rig = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
rig.animation_data_create()
for clip, frame in (('Idle', 1), ('Walk', 1), ('RangeOfMotion', 75)):
    rig.animation_data.action = bpy.data.actions[clip]
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for name in ('LeftUpperArm', 'RightUpperArm'):
        pb = rig.pose.bones[name]
        d = (pb.tail - pb.head).normalized()
        print('ARM_DIR', clip, name, round(d.x, 3), round(d.y, 3), round(d.z, 3))
"""


@pytest.mark.skipif(not __import__("_sdk.blender", fromlist=["find_blender"]).find_blender(), reason="needs Blender")
def test_a_figure_in_a_t_pose_is_rigged_and_its_clips_start_from_the_arms_hanging(tmp_path):
    """The arms are held out in the mesh (and a wider hat brim must not be taken for them), yet Idle and Walk have
    them at the sides, and the range-of-motion clip still holds them out flat."""
    from _sdk.blender import find_blender, run_blender

    blender = find_blender()
    mk = tmp_path / "mk.py"
    mk.write_text(_MAKE_T_POSE, encoding="utf-8")
    src = tmp_path / "t.glb"
    assert run_blender(blender, mk, src).returncode == 0
    params = tmp_path / "p.json"
    params.write_text(json.dumps({"ai_rig": False, "rig_type": "auto", "voxel_div": 64}), encoding="utf-8")
    out = tmp_path / "t.rigged.glb"
    r = run_blender(blender, RIG_DIR / "rig.py", src, out, params)
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RIG_RESULT "))[len("RIG_RESULT "):])
    assert res["rig_type"] == "humanoid" and res["detected"] is True
    assert res["body_pose"]["arms"] == "t_pose" and res["body_pose"]["arms_apart"] is True
    assert all(80 < a < 100 for a in res["body_pose"]["arm_angle_deg"].values())
    clips = {c["name"]: c for c in res["clips"]}
    assert {"Walk", "Sit", "Land"} <= set(clips)
    assert clips["Walk"]["loop"] and clips["Sit"]["loop"]
    assert not any(clips[n]["loop"] for n in ("Jump", "Land", "Attack", "Kick", "Hit", "Fall"))  # they happen once
    assert res["guided"] is False and res["side_map"] and res["vision_calls"] == 0

    # the agent's own reading of a joint moves it, for free, and says so
    wrist = res["joints"]["wristL"]
    params.write_text(json.dumps({"ai_rig": False, "rig_type": "auto", "voxel_div": 64, "auto_retry": False, "animations": False,
                                  "guidance": {"joints": {"wristL": {"u": 0.9, "v": 0.45}}}}), encoding="utf-8")
    g = run_blender(blender, RIG_DIR / "rig.py", src, tmp_path / "g.glb", params)
    assert g.returncode == 0, g.stderr[-800:]
    gres = json.loads(next(ln for ln in g.stdout.splitlines() if ln.startswith("RIG_RESULT "))[len("RIG_RESULT "):])
    assert gres["guided"] is True and gres["vision_calls"] == 0
    assert gres["joints"]["wristL"][0] != wrist[0]
    params.write_text(json.dumps({"ai_rig": False, "rig_type": "auto", "voxel_div": 64}), encoding="utf-8")

    read = tmp_path / "read.py"
    read.write_text(_READ_ARMS, encoding="utf-8")
    p = run_blender(blender, read, out)
    dirs = {(c, n): (float(x), float(y), float(z)) for c, n, x, y, z in
            (ln.split()[1:] for ln in p.stdout.splitlines() if ln.startswith("ARM_DIR"))}
    for side in ("Left", "Right"):
        assert dirs[("Idle", f"{side}UpperArm")][2] < -0.85  # hanging at the side
        assert dirs[("Walk", f"{side}UpperArm")][2] < -0.6
        assert abs(dirs[("RangeOfMotion", f"{side}UpperArm")][0]) > 0.95  # held out again

    # the agent's camera (workers/render_blender/view.py): any clip frame, a custom bone pose, weights and skeleton shading
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"tile": 160, "views": [
        {"yaw": 0, "clip": "Walk", "frame": 10},
        {"yaw": 90, "shading": "clay", "pose": {"LeftUpperArm": [0, 0, 70]}},
        {"yaw": 180, "shading": "weights", "bone": "LeftUpperArm"},
        {"yaw": 0, "shading": "skeleton", "box": [0.2, 0.0, 0.8, 0.5]},
    ]}), encoding="utf-8")
    v = run_blender(blender, RIG_DIR.parent / "render_blender" / "view.py", out, tmp_path / "vw", spec)
    assert "VIEW_OK" in v.stdout, (v.stdout + v.stderr)[-800:]
    vinfo = json.loads((tmp_path / "vw.info.json").read_text(encoding="utf-8"))
    assert len(vinfo["files"]) == 4 and all(Path(f).is_file() for f in vinfo["files"])
    assert "LeftUpperArm" in [b["name"] for b in vinfo["bones"]] and "Walk" in [c["name"] for c in vinfo["clips"]]
    spec.write_text(json.dumps({"tile": 128, "views": [{"pose": {"NoSuchBone": [0, 0, 1]}}]}), encoding="utf-8")
    bad = run_blender(blender, RIG_DIR.parent / "render_blender" / "view.py", out, tmp_path / "vb", spec)
    assert "VIEW_OK" not in bad.stdout and "unknown bone" in (bad.stdout + bad.stderr)


def _skin_stub(np, pieces, names, weights):
    """A SkinContext without Blender: `pieces` are (offset, size) boxes of 12 triangles each, `weights` one row per piece."""
    from rig_weights import SkinContext, welded_graph

    V, F, W = [], [], []
    for (off, size), w in zip(pieces, weights, strict=True):
        base = len(V)
        for i in range(8):
            V.append([off[0] + size[0] * (i & 1), off[1] + size[1] * ((i >> 1) & 1), off[2] + size[2] * ((i >> 2) & 1)])
        F += [[base + a, base + b, base + c] for a, b, c in
              ((0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 3, 7), (1, 7, 5))]
        W += [list(w)] * 8
    w = SkinContext.__new__(SkinContext)
    w.V, w.F, w.nv, w.H = np.array(V, float), np.array(F), len(V), 2.0
    w.NAMES, w.IDX = names, {n: i for i, n in enumerate(names)}
    w.W = np.array(W, float)
    w.WELD, w.E0, w.E1 = welded_graph(w.V, w.F, w.H)
    w.NW = int(w.WELD.max()) + 1
    return w


def test_a_limb_made_of_loose_pieces_is_not_a_leak_and_keeps_its_own_weights():
    np = pytest.importorskip("numpy")
    from rig_weights import connected_limbs, rigid_islands

    names = ["UpperTorso", "LeftUpperArm", "LeftLowerArm", "LeftHand"]
    body, fore, hand, hat = ((0, 0, 0), (1, 1, 1.5)), ((2, 0, 1), (1, 0.4, 0.4)), ((3.5, 0, 1), (0.4, 0.4, 0.4)), ((0, 0, 3), (0.5, 0.5, 0.2))
    # the forearm sits between the upper-arm and hand weights, as a loose mesh does
    rest = [((-k, 0, 0), (1, 1, 1.5)) for k in range(1, 11)]  # the rest of the body, welded to the first box
    w = _skin_stub(np, [body, *rest, fore, hand, hat], names,
                   [(1, 0, 0, 0)] * 11 + [(0, 0.5, 0.5, 0), (0, 0, 0.1, 0.9), (0.6, 0.2, 0, 0.2)])
    fore_v, hat_v = slice(88, 96), slice(104, 112)
    connected_limbs(w, [(("LeftUpperArm", "LeftLowerArm", "LeftHand"), "LeftHand", "arm")])
    assert w.W[fore_v, 1].min() > 0.4 and w.W[fore_v, 2].min() > 0.4  # the forearm piece stayed the arm
    assert w.W[hat_v, 1].max() == 0 and w.W[hat_v, 3].max() == 0  # but the hat's stray arm weight is gone
    rigid_islands(w)
    assert w.W[fore_v, 1].min() > 0.4  # a piece that bends over a joint is not frozen
    assert (w.W[hat_v, 0] == 1).all()  # a rigid accessory follows its one bone


def test_seam_smoothing_only_touches_what_the_clean_ups_changed():
    np = pytest.importorskip("numpy")
    from rig_weights import smooth_weights_along_edges

    w = _skin_stub(np, [((0, 0, 0), (1, 1, 1)), ((5, 0, 0), (1, 1, 1))], ["A", "B"], [(1, 0), (0, 1)])
    w.W[:4] = [0.5, 0.5]
    before = w.W.copy()
    n = smooth_weights_along_edges(w, passes=3, only=np.array([0]), rings=1, write=False)
    assert 0 < n <= 8 and np.allclose(w.W[8:], before[8:])  # the other piece is untouched, and nothing was written
    assert np.allclose(w.W.sum(1), 1.0)
