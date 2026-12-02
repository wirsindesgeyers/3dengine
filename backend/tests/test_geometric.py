"""Low-poly look = geometric mesh (flat faces, shallow detail left to the texture)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.core.pipeline import PIPELINES

WORKERS = Path(__file__).resolve().parents[2] / "workers"


def _params(pipe: str, stage: str, p: dict) -> dict:
    st = next(s for s in PIPELINES[pipe].stages if s.worker == stage)
    hist = {"input": {"path": Path("in.png")}, "shape_hy3d": {"path": Path("dense.glb")}, "bg_remove": None}
    return st.build(p, Path("prev.glb"), {k: v for k, v in hist.items() if v})


def test_low_poly_look_turns_on_the_geometric_mode():
    assert _params("image_to_3d", "postprocess", {"flat": True})["planar"] is True
    assert _params("image_to_3d", "postprocess", {"flat": False})["planar"] is False
    # texturing follows: the faceted normals are applied after the UV unwrap, the planes before it
    post = _params("image_to_3d_tex", "postprocess", {"flat": True, "preset": "character"})
    assert post["flat"] is False and post["planar"] is True and post["preset"] == "character"


def test_faceted_models_get_no_normal_map():
    assert _params("image_to_3d_tex", "texture_hy3d", {"flat": True})["highpoly"] is None
    assert _params("image_to_3d_tex", "texture_hy3d", {"flat": False})["highpoly"] == "dense.glb"


def test_snap_flattens_a_wavy_box_and_its_shallow_keys():
    trimesh = pytest.importorskip("trimesh")  # lives in the GPU env, not the backend's
    import numpy as np

    sys.path.insert(0, str(WORKERS / "postprocess"))
    from planar import snap_to_planes

    box = trimesh.creation.box(extents=(1.0, 0.4, 1.0)).subdivide().subdivide().subdivide().subdivide()
    v = np.asarray(box.vertices).copy()
    v += 0.004 * np.sin(v[:, [2, 0, 1]] * 7.0)  # the shape model's smooth waviness
    top = v[:, 1] > 0.19
    key = top & (np.abs(v[:, 0]) < 0.15) & (np.abs(v[:, 2]) < 0.15)
    v[key, 1] += 0.01  # a shallow key on top
    out, stats = snap_to_planes(v, np.asarray(box.faces))

    def off_plane(pts):
        c = pts - pts.mean(0)
        n = np.linalg.svd(c, full_matrices=False)[2][-1]
        return float(np.abs(c @ n).max())

    assert stats["planes"] == 6 and stats["detail_flattened"] >= 1
    inner = top & (np.abs(v[:, 0]) < 0.45) & (np.abs(v[:, 2]) < 0.45)  # edges sit between two planes
    assert off_plane(v[inner]) > 0.01  # wavy, with a key sticking out...
    assert off_plane(out[inner]) < 0.001  # ...now one flat face (what is left is the small pull to the start)


def test_geometric_look_keeps_curves_low_poly_does_not():
    assert _params("image_to_3d_faces", "postprocess", {"flat": True, "paint": "faces"})["keep_curves"] is True
    assert _params("image_to_3d_tex", "postprocess", {"flat": True})["keep_curves"] is False


def test_denoise_then_snap_keeps_a_rim_round_and_flattens_the_caps():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    import numpy as np

    sys.path.insert(0, str(WORKERS / "postprocess"))
    from planar import denoise, snap_to_planes

    # a wall clock: a short wide cylinder, with the shape model's noise on it
    clock = trimesh.creation.cylinder(radius=0.5, height=0.12, sections=96).subdivide().subdivide()
    v = np.asarray(clock.vertices).copy()
    f = np.asarray(clock.faces)
    rng = np.random.default_rng(0)
    v += rng.normal(0, 0.0015, v.shape)
    clean = denoise(v, f)
    out, stats = snap_to_planes(clean, f, relief=0.025, keep_curves=True)
    side = np.abs(np.asarray(clock.vertices)[:, 2]) < 0.05  # rim vertices, away from the cap edges
    r = np.linalg.norm(out[side][:, :2], axis=1)
    assert stats["planes"] == 2 and stats["curved_kept"] > 0  # the two caps; the rim is not cut into facets
    assert r.std() < 0.004  # still a circle (a 12-degree polygon would swing by ~0.0028 * 2 plus the noise)
    caps = np.abs(np.asarray(clock.vertices)[:, 2]) > 0.059
    top = caps & (np.asarray(clock.vertices)[:, 2] > 0)
    assert np.ptp(out[top][:, 2]) < 0.002  # the dial is flat again
    assert np.ptp(v[top][:, 2]) > 0.006  # it was not


def test_crease_shading_keeps_edges_sharp_and_curves_smooth():
    trimesh = pytest.importorskip("trimesh")
    import numpy as np

    sys.path.insert(0, str(WORKERS / "texture_faces"))
    from views import crease_normals

    box = trimesh.creation.box(extents=(1, 1, 1))
    n = crease_normals(np.asarray(box.vertices), np.asarray(box.faces))
    fn = np.repeat(np.asarray(box.face_normals), 3, axis=0)
    assert np.allclose(n, fn, atol=1e-6)  # 90-degree edges: every corner keeps its face's normal

    cyl = trimesh.creation.cylinder(radius=0.5, height=1.0, sections=24)
    n = crease_normals(np.asarray(cyl.vertices), np.asarray(cyl.faces))
    fn = np.repeat(np.asarray(cyl.face_normals), 3, axis=0)
    side = np.abs(fn[:, 2]) < 0.1
    assert (np.abs((n[side] * fn[side]).sum(1)) < 0.999).mean() > 0.9  # side corners averaged: smooth
    caps = np.abs(fn[:, 2]) > 0.99
    assert np.allclose(n[caps], fn[caps], atol=1e-6)  # the cap edge stays sharp


def test_curved_patches_are_fitted_to_a_true_cylinder():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    import numpy as np

    sys.path.insert(0, str(WORKERS / "postprocess"))
    import planar

    clock = trimesh.creation.cylinder(radius=0.5, height=0.12, sections=96).subdivide().subdivide()
    v0 = np.asarray(clock.vertices).copy()
    f = np.asarray(clock.faces)
    v = planar.denoise(v0 + np.random.default_rng(1).normal(0, 0.0015, v0.shape), f)
    rim = np.abs(v0[:, 2]) < 0.05

    def roundness(fit):
        real = planar.fit_primitives
        if not fit:
            planar.fit_primitives = lambda v, *a, **k: (v.copy(), 0)
        try:
            out, st = planar.snap_to_planes(v, f, relief=0.025, keep_curves=True)
        finally:
            planar.fit_primitives = real
        r = np.linalg.norm(out[rim][:, :2], axis=1)
        return r.std() / r.mean(), st

    loose, _ = roundness(False)
    tight, st = roundness(True)
    assert st["primitives_fitted"] >= 1
    assert tight < 0.8 * loose  # closer to a true circle (1.6x here; 3x on a real clock: 0.13% -> 0.04%)


def test_symmetry_averages_twins_and_leaves_one_sided_parts():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    import numpy as np

    sys.path.insert(0, str(WORKERS / "postprocess"))
    from symmetry import symmetrize

    box = trimesh.creation.box(extents=(1.0, 1.0, 0.5)).subdivide().subdivide().subdivide()
    v0 = np.asarray(box.vertices).copy()
    f = np.asarray(box.faces)
    noisy = v0 + np.random.default_rng(2).normal(0, 0.003, v0.shape)
    out, st = symmetrize(noisy, f)
    assert st["symmetric"] and abs(st["plane_x"]) < 0.01
    xside = np.abs(np.abs(v0[:, 0]) - 0.5) < 1e-9  # on the left/right faces the noise along x is off-surface
    err = lambda v: np.abs(v[xside, 0] - v0[xside, 0]).mean()  # noqa: E731
    assert err(out) < 0.85 * err(noisy)  # two noisy copies averaged (along the normal, where noise shows)

    lump = noisy.copy()
    side = (v0[:, 0] > 0.49) & (np.abs(v0[:, 1]) < 0.2) & (np.abs(v0[:, 2]) < 0.1)
    lump[side, 0] += 0.06  # a knob on the right side only
    out2, st2 = symmetrize(lump, f)
    assert abs(st2["plane_x"]) < 0.01  # the knob does not drag the mirror plane
    assert (out2[side, 0] - noisy[side, 0]).mean() > 0.045  # no twin on the left: the knob stays
