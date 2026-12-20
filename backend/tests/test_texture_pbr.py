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


def test_pbr_status_honors_trellis2_home_override(tmp_path, monkeypatch):
    monkeypatch.setattr(pixal3d, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(pixal3d, "status", lambda s=None: {"available": False, "path": str(tmp_path / "p3d"), "missing": ["venv"]})
    t2_home = tmp_path / "standalone_t2"
    (t2_home / "venv" / "Scripts").mkdir(parents=True)
    (t2_home / "venv" / "Scripts" / "python.exe").write_bytes(b"")
    (t2_home / "venv" / "bin").mkdir(parents=True)
    (t2_home / "venv" / "bin" / "python").write_bytes(b"")
    (t2_home / "app" / "pixal3d" / "staged").mkdir(parents=True)
    for rel in (pixal3d.SHAPE_ENC_REL, pixal3d.TRELLIS2_TEX_FLOW_REL, pixal3d.TRELLIS2_TEX_DEC_REL):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
    monkeypatch.setenv(pixal3d.TRELLIS2_HOME_ENV, str(t2_home))
    st = pixal3d.pbr_status()
    assert st["available"] and st["backend"] == "trellis2" and st["path"] == str(t2_home)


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
        assert [s.worker for s in PIPELINES[pid].stages][-1] == "texture_pbr"
        assert f"{pid}+rig" in PIPELINES and f"{pid}+style" in PIPELINES


def test_pbr_stage_builder_inlines_finish_params(tmp_path):
    bg = tmp_path / "rgba.png"
    shape = tmp_path / "mesh.glb"
    sheet = tmp_path / "sheet.png"
    hist = {
        "bg_remove": {"path": bg, "data": {}},
        "shape_hy3d": {"path": shape, "data": {}},
        "postprocess": {"path": tmp_path / "post.glb", "data": {"transform": {"translate": [0, 1, 0], "scale": 1.0}}},
    }
    pbr_stage = PIPELINES["image_to_3d_pbr"].stages[-1]
    p1 = pbr_stage.build(
        {"texture_size": 2048, "seed": 7, "reference_strength": 0.9, "turnaround_path": str(sheet)},
        tmp_path / "post.glb",
        hist,
    )
    assert p1["mesh"] == str(tmp_path / "post.glb") and p1["image"] == str(bg) and p1["seed"] == 7
    assert p1["finish_inline"] is True
    assert p1["highpoly"] == str(shape) and p1["transform"] == {"translate": [0, 1, 0], "scale": 1.0}
    assert p1["reference_strength"] == 0.9
    assert p1["color_match"] == "oklab" and p1["feather"] is True
    assert p1["turnaround_path"] == str(sheet)


def test_auto_engine_prefers_unified_hybrid_when_pbr_ready():
    pick = pixal3d.resolve_engine
    assert pick("auto", available=True, texture=True, preset="character", pbr_available=True) == "hunyuan"
    assert pick("auto", available=True, texture=True, preset="creature", pbr_available=True) == "hunyuan"
    assert pick("auto", available=True, texture=True, preset="object", pbr_available=True) == "hunyuan"
    # Manual override still works
    assert pick("pixal3d", available=True, texture=True, preset="character", pbr_available=True) == "pixal3d"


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
