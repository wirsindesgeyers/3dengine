"""The optional second engine: which creations go to it and what can be derived from them (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core import pixal3d
from app.core.pipeline import PIPELINES, Pipeline, Stage, choose_pipeline
from app.main import Harness, create_app
from app.workers.manager import python_of_venv
from app.workers.registry import load_worker
from test_queue_api import dummy_spec, png_bytes, wait_status

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))


def fake_install(root: Path) -> Path:
    for f in (python_of_venv(root / "venv"), root / "app" / "pixal3d" / "staged" / "engine.py",
              root / "app" / "models" / "hub" / "models--TencentARC--Pixal3D" / "snapshots" / "abc" / "pipeline.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("", encoding="utf-8")
    return root


def dummies(pid: str, *workers: str) -> Pipeline:
    return Pipeline(pid, pid, tuple(Stage(w, w, lambda p, prev, hist: {"steps": 1, "step_s": 0.01}) for w in workers))


PIPES = {p.id: p for p in (
    dummies("image_to_p3d", "bg_remove", "pixal3d_gen", "pixal3d_export"),
    dummies("image_to_p3d+rig", "bg_remove", "pixal3d_gen", "pixal3d_export", "rig_blender"),
    dummies("image_to_3d", "bg_remove", "shape_hy3d"),
    dummies("image_to_3d_tex", "bg_remove", "shape_hy3d", "texture_hy3d"),
    dummies("rig_existing", "rig_blender"),
    dummies("mesh_postprocess", "postprocess"),
)}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(pixal3d.HOME_ENV, str(tmp_path / "p3d"))
    monkeypatch.setattr(pixal3d, "MIN_FREE_DISK_GB", 0.0)
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", pipelines=PIPES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.root = tmp_path / "p3d"
        yield c


def create(c, name="elfa.png", expect=201, **data):
    r = c.post("/api/jobs", files={"file": (name, png_bytes(False), "image/png")}, data=data)
    assert r.status_code == expect, r.text
    return r.json()


def test_auto_sends_only_textured_characters_to_pixal3d():
    pick = pixal3d.resolve_engine
    assert pick("auto", available=True, texture=True, preset="character") == "pixal3d"
    assert pick(None, available=True, texture=True, preset="creature") == "pixal3d"
    assert pick("auto", available=True, texture=True, preset="object") == "hunyuan"
    assert pick("auto", available=True, texture=True) == "hunyuan"
    assert pick("auto", available=False, texture=True, preset="character") == "hunyuan"
    for blocked in ({"texture": False}, {"texture": True, "paint": "faces"}, {"texture": True, "has_views": True},
                    {"texture": True, "mesh_input": True}, {"texture": True, "cut_out_possible": False}):
        assert pick("auto", available=True, preset="character", **blocked) == "hunyuan"
        with pytest.raises(ValueError):
            pick("pixal3d", available=True, **blocked)
    with pytest.raises(ValueError):
        pick("outro", available=True, texture=True)


def test_every_pixal3d_pipeline_exists():
    for filename, has_alpha, guided in (("a.png", False, False), ("a.png", True, False), (None, False, False), ("a.png", False, True)):
        for rig in (False, True):
            for style in (False, True):
                pid = choose_pipeline(filename, has_alpha, texture=True, rig=rig, style=style, guided=guided, engine="pixal3d")
                assert pid in PIPELINES and "p3d" in pid
                workers = [s.worker for s in PIPELINES[pid].stages]
                assert workers.index("pixal3d_export") == workers.index("pixal3d_gen") + 1
    assert choose_pipeline("a.png", True, engine="pixal3d") == "rgba_to_p3d"
    assert "edit_to_p3d+rig+style" in PIPELINES


def test_retro_styles_use_a_finer_grid_on_pixal3d_models():
    style = next(s for s in PIPELINES["image_to_p3d+style"].stages if s.worker == "texture_style")
    params = {"texture_style": {"preset": "psx"}}
    assert style.build(params, Path("m.glb"), {"pixal3d_export": {}})["pixels"] == 384
    assert "pixels" not in style.build(params, Path("m.glb"), {"texture_hy3d": {}})
    asked = {"texture_style": {"preset": "psx", "pixels": 200}}
    assert style.build(asked, Path("m.glb"), {"pixal3d_export": {}})["pixels"] == 200


def test_without_the_install_auto_falls_back_and_explicit_says_why(client):
    job = create(client, preset="character", texture="true")
    assert job["pipeline"] == "image_to_3d_tex" and job["params"]["engine"] == "hunyuan"
    r = create(client, engine="pixal3d", texture="true", expect=422)
    assert "não está instalado" in r["detail"]
    st = client.get("/api/settings").json()["status"]["pixal3d"]
    assert st["available"] is False and st["missing"]


def test_installed_engine_is_chosen_and_worker_runs_in_its_venv(client):
    fake_install(client.root)
    assert client.get("/api/settings").json()["status"]["pixal3d"]["available"] is True
    job = create(client, preset="character", texture="true")
    assert job["pipeline"] == "image_to_p3d" and job["params"]["engine"] == "pixal3d"
    assert create(client, preset="object", texture="true")["params"]["engine"] == "hunyuan"
    assert create(client, preset="character", texture="true", engine="hunyuan")["params"]["engine"] == "hunyuan"
    create(client, engine="pixal3d", expect=422)  # no texture
    create(client, engine="pixal3d", texture="true", remove_bg="never", expect=422)
    create(client, engine="nope", expect=422)
    for worker in ("pixal3d_gen", "pixal3d_export"):
        spec = load_worker(worker).spec
        assert spec.python == python_of_venv(client.root / "venv")
        assert spec.env["PIXAL3D_HOME"] == str(client.root)


def test_project_default_engine(client):
    fake_install(client.root)
    p = client.post("/api/projects", json={"name": "Heróis", "settings": {"engine": "pixal3d"}}).json()
    assert p["settings"]["engine"] == "pixal3d"
    assert client.patch(f"/api/projects/{p['id']}", json={"settings": {"engine": "x"}}).status_code == 422


def test_derived_models_stay_on_their_engine(client):
    fake_install(client.root)
    src = create(client, engine="pixal3d", texture="true", seed="77", target_tris="10000")
    src = wait_status(client, src["id"], {"done", "failed"})
    assert src["status"] == "done", src

    def act(action, expect=201, **body):
        r = client.post(f"/api/jobs/{src['id']}/actions/{action}", json=body)
        assert r.status_code == expect, r.text
        return r.json()

    act("retexture", expect=422)
    act("quality", expect=422)
    again = act("variation")
    assert again["pipeline"] == "image_to_p3d" and again["params"]["seed"] != 77
    other = act("variation", engine="hunyuan")
    assert other["pipeline"] == "image_to_3d_tex" and other["params"]["engine"] == "hunyuan"
    lighter = act("reprocess", target_tris=3000)
    assert lighter["pipeline"] == "image_to_p3d" and lighter["params"]["seed"] == 77
    assert lighter["params"]["target_tris"] == 3000
    rig = act("rig")
    done = wait_status(client, rig["id"], {"done", "failed"})
    assert done["status"] == "done", done
    again = client.post(f"/api/jobs/{rig['id']}/actions/retexture", json={})  # found through the source chain
    assert again.status_code == 422
    rigged_again = client.post(f"/api/jobs/{rig['id']}/actions/variation", json={}).json()
    assert rigged_again["pipeline"] == "image_to_p3d+rig"


def test_front_photo_uses_pixal3d_framing_at_full_resolution():
    np = pytest.importorskip("numpy")  # the backend itself runs without it
    from _sdk.p3d_front import square_crop

    picture = Image.new("RGBA", (2048, 1024), (0, 0, 0, 0))
    picture.paste((200, 10, 10, 255), (800, 112, 1200, 912))  # 400 x 800, centred
    crop = square_crop(picture)
    alpha = np.asarray(crop)[:, :, 3] > 128
    ys, xs = np.nonzero(alpha)
    assert crop.width == crop.height and abs(crop.width - 880) <= 4  # longest side * 1.1, original pixels
    assert abs((ys.max() - ys.min() + 1) / crop.height - 1 / 1.1) < 0.01
    assert abs((xs.max() + xs.min()) / 2 - crop.width / 2) <= 2
    with pytest.raises(ValueError):
        square_crop(Image.new("RGBA", (64, 64), (0, 0, 0, 0)))


def test_colour_correction_learns_the_pictures_palette_within_limits():
    np = pytest.importorskip("numpy")
    from _sdk.p3d_front import MAX_SHIFT, apply_color, fit_color

    rng = np.random.default_rng(1)
    source = rng.uniform(0.1, 0.8, (5000, 3))
    target = source * [1.1, 0.95, 0.9] + [0.02, 0.0, 0.05]
    assert np.abs(apply_color(source, fit_color(source, target)) - target).mean() < 0.01
    assert np.abs(apply_color(source, fit_color(source, source)) - source).max() < 1e-6
    wild = fit_color(source, 1 - source)
    assert np.abs(apply_color(source, wild) - source).max() <= MAX_SHIFT + 1e-9
