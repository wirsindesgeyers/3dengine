"""Tests for the optional 3D PBR texture pipeline (texture_pbr + texture_hy3d pbr_dir finish)."""

from __future__ import annotations

import ast
from pathlib import Path

from app.core import pixal3d
from app.core.pipeline import PIPELINES, choose_pipeline

ROOT = Path(__file__).resolve().parents[2]


def test_pbr_status_requires_pixal3d_and_shape_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(pixal3d, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(pixal3d, "status", lambda s=None: {"available": True, "path": str(tmp_path / "p3d"), "missing": []})
    st_missing = pixal3d.pbr_status()
    assert not st_missing["available"]
    assert any("shape encoder" in m for m in st_missing["missing"])

    enc = tmp_path / pixal3d.SHAPE_ENC_REL
    enc.parent.mkdir(parents=True)
    enc.write_bytes(b"ok")
    assert pixal3d.pbr_status()["available"]

    monkeypatch.setattr(pixal3d, "status", lambda s=None: {"available": False, "path": str(tmp_path / "p3d"), "missing": ["venv"]})
    st_no_p3d = pixal3d.pbr_status()
    assert not st_no_p3d["available"] and "venv" in st_no_p3d["missing"]


def test_choose_pipeline_routes_hunyuan_to_pbr_when_enabled():
    assert choose_pipeline("a.jpg", False, texture=True, pbr=True) == "image_to_3d_pbr"
    assert choose_pipeline("a.png", True, texture=True, pbr=True) == "rgba_to_3d_pbr"
    assert choose_pipeline(None, False, texture=True, pbr=True) == "text_to_3d_pbr"
    assert choose_pipeline("a.jpg", False, texture=True, guided=True, pbr=True) == "ref_to_3d_pbr"
    assert choose_pipeline("a.jpg", False, texture=True, rig=True, style=True, pbr=True) == "image_to_3d_pbr+rig+style"

    # Untextured, views, geometric faces, and pixal3d engine stay unaffected
    assert choose_pipeline("a.jpg", False, texture=False, pbr=True) == "image_to_3d"
    assert choose_pipeline("a.jpg", False, texture=True, has_views=True, pbr=True) == "mv_to_3d_faces"
    assert choose_pipeline("a.jpg", False, texture=True, paint="faces", pbr=True) == "image_to_3d_faces"
    assert choose_pipeline("a.jpg", False, texture=True, engine="pixal3d", pbr=True) == "image_to_p3d"

    for pid in ("image_to_3d_pbr", "rgba_to_3d_pbr", "text_to_3d_pbr", "ref_to_3d_pbr", "texture_existing_pbr", "reprocess_tex_existing_pbr"):
        assert pid in PIPELINES
        assert [s.worker for s in PIPELINES[pid].stages][-2:] == ["texture_pbr", "texture_hy3d"]
        assert f"{pid}+rig" in PIPELINES and f"{pid}+style" in PIPELINES


def test_pbr_stage_builders_pass_mesh_dir_and_transform(tmp_path):
    bg = tmp_path / "rgba.png"
    shape = tmp_path / "mesh.glb"
    pbr_dir = tmp_path / "04_texture_pbr"
    pbr_glb = pbr_dir / "model.glb"
    hist = {
        "bg_remove": {"path": bg, "data": {}},
        "shape_hy3d": {"path": shape, "data": {}},
        "postprocess": {"path": tmp_path / "post.glb", "data": {"transform": {"translate": [0, 1, 0], "scale": 1.0}}},
    }
    pbr_stage, fin_stage = PIPELINES["image_to_3d_pbr"].stages[-2:]
    p1 = pbr_stage.build({"texture_size": 2048, "seed": 7}, tmp_path / "post.glb", hist)
    assert p1["mesh"] == str(tmp_path / "post.glb") and p1["image"] == str(bg) and p1["seed"] == 7

    p2 = fin_stage.build({"texture_size": 2048, "reference_strength": 0.9}, pbr_glb, hist)
    assert p2["mesh"] == str(pbr_glb) and p2["pbr_dir"] == str(pbr_dir)
    assert p2["highpoly"] == str(shape) and p2["transform"] == {"translate": [0, 1, 0], "scale": 1.0}
    assert p2["reference_strength"] == 0.9


def test_advice_skips_pbr_textured_models():
    job = {
        "status": "done",
        "params": {"preset": "object", "texture": True},
        "result": {"stages": [{"worker": "texture_pbr"}, {"worker": "texture_hy3d"}], "metrics": {"texture_seen": 0.4}},
    }
    assert pixal3d.advice_for_job(job) is None


def test_choose_resolution_steps_down_until_under_token_cap():
    src = (ROOT / "workers" / "texture_pbr" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "RESOLUTION_LADDER" for t in n.targets)]
    wanted += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "choose_resolution"]
    ns: dict = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "<texture_pbr>", "exec"), ns)
    fn = ns["choose_resolution"]

    counts = {1024: (4_200_000, 16_500), 896: (3_200_000, 12_800), 768: (2_300_000, 9_200), 640: (1_600_000, 6_400), 512: (1_000_000, 4_000)}
    assert fn(1024, lambda r: counts[r], 13_500) == (896, 3_200_000, 12_800)
    assert fn(1024, lambda r: counts[r], 20_000) == (1024, 4_200_000, 16_500)
    assert fn(1024, lambda r: counts[r], 1_000) == (512, 1_000_000, 4_000)
