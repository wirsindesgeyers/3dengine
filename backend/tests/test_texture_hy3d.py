"""Unit tests for texture_hy3d multiview baking and 4-view turnaround projection helpers."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKERS = ROOT / "workers"


def _add_paths() -> None:
    for p in (str(WORKERS), str(WORKERS / "texture_hy3d")):
        if p not in sys.path:
            sys.path.insert(0, p)


def test_bake_multiview_balances_views_and_restores_renderer_state():
    torch = pytest.importorskip("torch")
    _add_paths()
    from bake import bake_multiview

    calls = []

    class FakeRender:
        default_resolution = (2048, 2048)
        texture_size = (4, 4)
        device = "cpu"
        bake_unreliable_kernel_size = 8
        bake_angle_thres = 75.0

        def back_project(self, view, elev, azim):
            calls.append((elev, azim, self.bake_unreliable_kernel_size, self.bake_angle_thres))
            tex = torch.full((4, 4, 3), float(view))
            cos = torch.full((4, 4, 1), 0.5)
            return tex, cos, None

    r = FakeRender()
    views = [0.0, 1.0, 0.5, 1.0, 0.5, 0.5]
    elevs = [0, 0, 0, 0, 90, -90]
    azims = [0, 90, 180, 270, 0, 180]
    tex, mask = bake_multiview(r, views, elevs, azims)

    assert len(calls) == 6
    assert all(k == 2 and a == 80.0 for _, _, k, a in calls)
    assert r.bake_unreliable_kernel_size == 8 and r.bake_angle_thres == 75.0
    assert mask.all()
    # Balanced weights give sides strong influence instead of being drowned out by front=0.0
    assert float(tex.mean()) > 0.5


def test_blend_projected_views_uses_squared_weights_and_probabilistic_alpha():
    torch = pytest.importorskip("torch")
    _add_paths()
    from bake import blend_projected_views

    assert blend_projected_views([]) is None
    red = torch.tensor([[[1.0, 0.0, 0.0]]])
    blue = torch.tensor([[[0.0, 0.0, 1.0]]])
    w1 = torch.tensor([[[0.6]]])
    w2 = torch.tensor([[[0.2]]])
    rgb, w = blend_projected_views([(red, w1), (blue, w2)])
    # w^2 ratio: 0.36 vs 0.04 -> 90% red, 10% blue
    assert float(rgb[0, 0, 0]) == pytest.approx(0.9, abs=1e-5)
    assert float(rgb[0, 0, 2]) == pytest.approx(0.1, abs=1e-5)
    # Probabilistic union: 1 - (1 - 0.6) * (1 - 0.2) = 0.68
    assert float(w[0, 0, 0]) == pytest.approx(0.68, abs=1e-5)


def test_generate_turnaround_uses_one_call_and_falls_back(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    _add_paths()
    import backview
    from _sdk import ai

    class FakeCtx:
        def __init__(self) -> None:
            self.logs = []

        def out(self, name: str) -> Path:
            return tmp_path / name

        def log(self, msg: str, level: str = "info") -> None:
            self.logs.append((level, msg))

    def make_sheet(count: int) -> bytes:
        arr = np.full((300, 1200, 3), 255, np.uint8)
        boxes = ((60, 220), (320, 440), (540, 700), (800, 920))[:count]
        for i, (x0, x1) in enumerate(boxes):
            arr[60:260, x0:x1] = (40 + 40 * i, 100, 150)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "PNG")
        return buf.getvalue()

    calls = []

    def fake_edit(cfg, image, instruction, timeout=240, size="1024x1024"):
        calls.append(size)
        return make_sheet(4)

    monkeypatch.setattr(ai, "load_settings", lambda: {})
    monkeypatch.setattr(ai, "image_config", lambda s: {"provider": "fake", "model": "m"})
    monkeypatch.setattr(ai, "edit_image", fake_edit)
    monkeypatch.setattr(backview, "matte_many", lambda imgs: [im.convert("RGBA") for im in imgs])

    front = Image.new("RGBA", (256, 256), (200, 50, 50, 255))
    ctx = FakeCtx()
    res = backview.generate_turnaround(ctx, front, description="lata enferrujada")
    assert set(res) == {"right", "back", "left"}
    assert calls == ["1536x1024"]
    assert (tmp_path / "turnaround_ai.png").is_file()
    assert (tmp_path / "side_right_rgba.png").is_file()
    assert (tmp_path / "back_rgba.png").is_file()
    assert (tmp_path / "side_left_rgba.png").is_file()

    # Fallback: 3-panel sheet drops back to single generate_back call
    calls.clear()
    monkeypatch.setattr(ai, "edit_image", lambda cfg, image, instruction, timeout=240, size="1024x1024": (calls.append(size), make_sheet(3))[1])
    res2 = backview.generate_turnaround(FakeCtx(), front)
    assert set(res2) == {"back"}
    assert calls == ["1536x1024", "1024x1024"]


def test_pick_side_order_fixes_swapped_and_mirrored_panels():
    np = pytest.importorskip("numpy")
    _add_paths()
    from backview import pick_side_order

    # Use distinct pixel markers to detect swap/flip
    right_panel = np.zeros((4, 4, 4), np.float32)
    right_panel[:, 0, 0] = 1.0  # left edge bright
    left_panel = np.zeros((4, 4, 4), np.float32)
    left_panel[:, 0, 0] = 2.0

    def fake_mask(render, size, azim, elev):
        return azim % 360  # 90 = right, 270 = left

    def fake_align(arr, mask):
        val = float(arr[0, 0, 0])
        # Expected: right target (90) matches left_panel unflipped (val=2.0); left target (270) matches right_panel flipped (val=0.0)
        if mask == 90 and val == 2.0:
            return [[1, 0, 0], [0, 1, 0]], {"iou": 0.95}
        if mask == 270 and val == 0.0:
            return [[1, 0, 0], [0, 1, 0]], {"iou": 0.95}
        return [[1, 0, 0], [0, 1, 0]], {"iou": 0.50}

    aligned, notes = pick_side_order(fake_align, fake_mask, None, {"right": right_panel, "left": left_panel}, base_azim=0)
    assert float(aligned["right"][0][0, 0, 0]) == 2.0
    assert float(aligned["left"][0][0, 0, 0]) == 0.0
    assert len(notes) == 2  # swapped + mirrored


def test_match_oklab_and_feather_mask():
    torch = pytest.importorskip("torch")
    _add_paths()
    from reference import feather_mask, match_oklab, oklab_to_srgb, srgb_to_oklab

    # Round-trip sanity
    rgb = torch.rand(16, 16, 3)
    rt = oklab_to_srgb(srgb_to_oklab(rgb))
    assert float((rgb - rt).abs().max()) < 1e-4

    # Color transfer pulls mean closer to reference over overlap
    pbr = torch.full((40, 40, 3), 0.35)
    pbr[..., 2] = 0.25
    ref = torch.full((40, 40, 3), 0.65)
    ref[..., 0] = 0.72
    mask = torch.ones((40, 40), dtype=torch.bool)
    out, stats = match_oklab(pbr, ref, mask, bands=3)
    assert stats["space"] == "oklab"
    assert float((out.mean((0, 1)) - ref.mean((0, 1))).abs().max()) < float((pbr.mean((0, 1)) - ref.mean((0, 1))).abs().max())

    # Feather mask keeps center crisp and softens border
    w = torch.zeros((64, 64, 1))
    w[16:48, 16:48] = 1.0
    wf = feather_mask(w, radius=4)
    assert float(wf[32, 32, 0]) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < float(wf[16, 32, 0]) < 1.0


def test_blend_highfreq_normal_preserves_flat_and_adds_detail():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    _add_paths()
    from bake import blend_highfreq_normal

    flat = np.full((32, 32, 3), [128, 128, 255], dtype=np.uint8)
    det = torch.full((32, 32, 3), 0.5)
    det[:, 16:, 0] = 0.8  # vertical micro-edge
    w = torch.ones((32, 32, 1))
    out, stats = blend_highfreq_normal(flat, det, w, strength=0.4, blur_sigma=2.0)
    assert out.shape == flat.shape
    assert stats["applied_px"] == 32 * 32
    # High-pass adds perturbation along the edge while keeping unit normal Z dominant
    assert int(out[:, 16, 0].mean()) != int(out[:, 4, 0].mean())
    assert int(out[..., 2].min()) > 200
