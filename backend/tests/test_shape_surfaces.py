"""A seed that yields no surface costs one candidate, not the job."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "workers") not in sys.path:
    sys.path.insert(0, str(ROOT / "workers"))


def _surfaces():
    spec = importlib.util.spec_from_file_location("shape_hy3d_main", ROOT / "workers" / "shape_hy3d" / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # torch is only imported inside main()
    return module.surfaces


class _Mesh:
    faces = [(0, 1, 2)]


def _runner(outcomes: dict):
    calls = []

    def run(seed, index):
        calls.append(seed)
        out = outcomes.get(seed, _Mesh())
        if isinstance(out, Exception):
            raise out
        return out

    return run, calls


def test_empty_seeds_are_skipped_and_spares_stay_unused():
    run, calls = _runner({1: IndexError("empty volume"), 2: None})
    got, failed, _ = _surfaces()(run, [1, 2, 3], [8, 9], lambda m: None)
    assert [g[0] for g in got] == [3] and failed == [1, 2] and calls == [1, 2, 3]


def test_spare_seeds_are_tried_only_while_nothing_worked():
    run, calls = _runner({1: ValueError("no surface")})
    got, failed, _ = _surfaces()(run, [1], [8, 9], lambda m: None)
    assert [g[0] for g in got] == [8] and failed == [1] and calls == [1, 8]


def test_nothing_at_all_is_a_readable_error_and_real_failures_pass_through():
    surfaces = _surfaces()
    run, _ = _runner({s: IndexError("x") for s in (1, 8, 9)})
    with pytest.raises(RuntimeError, match="nenhuma superfície"):
        surfaces(run, [1], [8, 9], lambda m: None)
    run, _ = _runner({1: RuntimeError("CUDA out of memory")})
    with pytest.raises(RuntimeError, match="out of memory"):
        surfaces(run, [1], [8, 9], lambda m: None)


def test_a_flat_slab_costs_a_retry_but_is_kept_when_nothing_else_comes_out():
    surfaces = _surfaces()
    card, volume = _Mesh(), _Mesh()
    run, calls = _runner({1: card, 8: volume})
    got, failed, flat = surfaces(run, [1], [8, 9], lambda m: None, lambda m: m is card)
    assert [g[0] for g in got] == [8] and flat == [1] and failed == [] and calls == [1, 8]
    run, calls = _runner({1: card, 8: card, 9: IndexError("x")})
    got, failed, flat = surfaces(run, [1], [8, 9], lambda m: None, lambda m: m is card)
    assert [g[0] for g in got] == [1, 8] and flat == [1, 8] and failed == [9]


def test_slab_test_tells_a_card_from_a_thin_fence_at_any_angle():
    np = pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("shape_hy3d_slab", ROOT / "workers" / "shape_hy3d" / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    a = np.radians(37)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    for size, flat in (((2.0, 1.8, 0.07), True), ((2.0, 1.1, 0.26), False)):
        mesh = type("M", (), {"vertices": corners * size @ turn.T})()
        assert module.is_slab(mesh) is flat


def test_small_holes_are_capped_and_real_openings_are_left_alone():
    np = pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("postprocess_holes", ROOT / "workers" / "postprocess" / "holes.py")
    holes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holes)

    n = 192  # a closed torus grid with one small patch of quads missing
    u, w = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a, b = 2 * np.pi * u.ravel() / n, 2 * np.pi * w.ravel() / n
    v = np.stack([(2 + np.cos(b)) * np.cos(a), np.sin(b), (2 + np.cos(b)) * np.sin(a)], 1)
    faces = []
    for i in range(n):
        for j in range(n):
            if i < 2 and j < 2:
                continue
            p, q, r, s = i * n + j, (i + 1) % n * n + j, (i + 1) % n * n + (j + 1) % n, i * n + (j + 1) % n
            faces += [(p, q, r), (p, r, s)]
    faces = np.array(faces)
    v2, f2, capped = holes.cap_small_holes(v, faces)
    edges = f2[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    assert capped == 1 and len(v2) == len(v) + 1
    assert len(np.unique(edges, axis=0)) == len(edges)  # winding agrees: no directed edge twice
    assert {tuple(e) for e in edges.tolist()} == {tuple(e[::-1]) for e in edges.tolist()}  # closed

    card = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float)
    _, kept, capped = holes.cap_small_holes(card, np.array([(0, 1, 2), (0, 2, 3)]), max_share=0.5)
    assert capped == 0 and len(kept) == 2
