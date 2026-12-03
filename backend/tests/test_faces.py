"""Geometric look: a hard-surface picture, then every side painted on its own by the image AI."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.pipeline import PIPELINES, choose_pipeline
from app.main import Harness, create_app

WORKERS = Path(__file__).resolve().parents[2] / "workers"


def test_faces_routing():
    assert choose_pipeline(None, False, paint="faces", texture=True) == "geo_to_3d_tex"
    assert choose_pipeline(None, False, paint="faces") == "geo_to_3d"
    # an upload is redrawn as a hard-surface picture first...
    assert choose_pipeline("a.png", False, paint="faces", texture=True, geo_image=True, rig=True, style=True) == "geo_to_3d_tex+rig+style"
    # ...unless the caller wants that exact picture modelled (variations, quality passes)
    assert choose_pipeline("a.png", True, paint="faces", texture=True) == "rgba_to_3d_faces"
    assert choose_pipeline("a.png", False, paint="faces", texture=True) == "image_to_3d_faces"
    with pytest.raises(ValueError):
        choose_pipeline("a.glb", False, paint="faces", texture=True)
    for name in ("geo_to_3d_tex", "image_to_3d_faces", "faces_existing", "reprocess_faces_existing", "geo_to_3d_tex+rig+style"):
        assert name in PIPELINES
    assert PIPELINES["geo_to_3d_tex"].stages[-1].worker == "texture_faces"


def test_faces_stage_params():
    hist = {"input": {"path": Path("in.png")}, "bg_remove": {"path": Path("cut.png")}}
    ai = next(s for s in PIPELINES["geo_to_3d_tex"].stages if s.worker == "ai_image")
    assert ai.build({"paint": "faces"}, Path("x"), hist)["geometric"] is True
    assert ai.build({}, Path("x"), hist)["geometric"] is False
    st = PIPELINES["faces_existing"].stages[0]
    p = st.build({"prompt": "caixa registradora", "refs": ["a.png", "", "b.png", "c.png"]}, Path("post.glb"), hist)
    assert p["image"] == "cut.png" and p["mesh"] == "post.glb" and p["description"] == "caixa registradora"
    assert p["refs"] == ["a.png", "b.png"] and p["flat"] is True and p["texture_size"] == 1024


def test_geometric_look():
    from app.projects import clean_settings, create_params

    geo = clean_settings({"look": "geometrico"})
    assert geo["paint"] == "faces" and geo["flat"] and geo["look"] == "geometrico"
    assert create_params(geo)["paint"] == "faces"
    back = clean_settings({"look": "lowpoly"}, geo)  # switching looks drops the per-face painting
    assert back["paint"] == "" and back["look"] == "lowpoly"
    assert clean_settings({})["paint"] == ""
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        clean_settings({"paint": "aquarela"})


@pytest.fixture
def client(tmp_path):
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs")
    with TestClient(create_app(h, serve_frontend=False)) as c:
        yield c


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 100, 50)).save(buf, "PNG")
    return buf.getvalue()


def test_create_refuses_faces_without_an_image_ai(client):
    r = client.post("/api/jobs", files={"file": ("a.png", _png(), "image/png")}, data={"paint": "faces", "texture": "true"})
    assert r.status_code == 422 and "gerador de imagem" in r.json()["detail"]
    r = client.post("/api/jobs", files={"file": ("a.png", _png(), "image/png")}, data={"paint": "aquarela"})
    assert r.status_code == 422


# ---- the worker's geometry (numpy + OpenCV live in the GPU env, not the backend's) ----

def _views():
    sys.path.insert(0, str(WORKERS / "texture_faces"))
    import views

    return views


def test_box_gets_one_straight_view_per_side():
    np = pytest.importorskip("numpy")
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("cv2")
    views = _views()

    box = trimesh.creation.box(extents=(1.0, 0.5, 0.6)).subdivide()
    v, f = np.asarray(box.vertices), np.asarray(box.faces)
    normals, areas = np.asarray(box.face_normals), np.asarray(box.area_faces)
    vws = views.choose_views(normals, areas)
    assert sorted(vw.name for vw in vws) == ["back", "bottom", "front", "left", "right", "top"]
    fr = views.frame(v, vws, N=256)
    owner, ids = views.assign_faces(v, f, normals, areas, vws, fr)
    # every face is painted by the view that looks straight at it
    assert np.allclose((normals * np.stack([vws[k].d for k in owner])).sum(1), 1.0)
    assert abs(sum(vw.share for vw in vws) - 1.0) < 1e-9
    front = next(k for k, vw in enumerate(vws) if vw.name == "front")
    img, sil = views.template(v, f, normals, vws[front], fr, front, ids[front])
    h, w = np.nonzero(sil)
    # the front (1 x 0.5) fills the frame's width at the shared scale; no mirroring: +X is image right
    assert abs((w.max() - w.min()) / (h.max() - h.min()) - 2.0) < 0.1
    assert vws[front].u @ np.array([1.0, 0, 0]) > 0.99


def test_pack_and_islands():
    np = pytest.importorskip("numpy")
    views = _views()

    scale, pos = views.pack([(400, 200), (400, 200), (200, 100), (100, 100)], 512, pad=2)
    assert 0.5 < scale <= 4.0
    boxes = [(x, y, x + int(np.ceil(w * scale)), y + int(np.ceil(h * scale)))
             for (x, y), (w, h) in zip(pos, [(400, 200), (400, 200), (200, 100), (100, 100)])]
    for i, a in enumerate(boxes):
        assert a[2] <= 512 and a[3] <= 512
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]  # no overlap
    groups = views.islands(np.array([0, 1, 2, 5, 6]), np.array([[0, 1], [1, 2], [5, 6], [2, 3], [3, 5]]))
    assert sorted(map(list, groups)) == [[0, 1, 2], [5, 6]]


def test_barycentric_and_texture_transfer_round_trip():
    np = pytest.importorskip("numpy")
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("cv2")
    views = _views()

    tri = np.array([[[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]])
    assert np.allclose(views.barycentric(np.array([0.0]), np.array([0.0]), tri), [[1, 0, 0]])
    assert np.allclose(views.barycentric(np.array([5.0]), np.array([5.0]), tri), [[0, 0.5, 0.5]])
    # a box whose texture is a left-to-right ramp in u: seen from the front, the ramp comes back
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    v, f = np.asarray(box.vertices), np.asarray(box.faces)
    uv = np.stack([(v[:, 0] + 0.5), (v[:, 1] + 0.5)], 1)
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :, 0] = np.linspace(0, 255, 64)[None, :].astype(np.uint8)
    vws = views.choose_views(np.asarray(box.face_normals), np.asarray(box.area_faces))
    fr = views.frame(v, vws, N=128)
    k = next(i for i, vw in enumerate(vws) if vw.name == "front")
    img, have = views.render_texture(v, f, uv, tex, vws[k], fr, k)
    ys, xs = np.nonzero(have)
    row = img[int(ys.mean()), xs.min() + 2 : xs.max() - 2, 0].astype(int)
    assert row[0] < 40 and row[-1] > 215 and (np.diff(row) >= -2).all()  # left dark -> right bright


def test_ai_back_asks_for_the_side_sheet_in_the_geometric_look():
    hist = {"input": {"path": Path("in.png")}}
    st = PIPELINES["faces_existing"].stages[0]
    assert st.build({"ai_back": True}, Path("m.glb"), hist)["turnaround"] is True
    assert st.build({}, Path("m.glb"), hist)["turnaround"] is False


def test_turnaround_sheet_is_split_into_four_sides_or_dropped():
    np = pytest.importorskip("numpy")
    sys.path.insert(0, str(WORKERS / "texture_faces"))
    from turnaround import panel_for, split_sheet

    sheet = np.full((300, 1200, 3), 255, np.uint8)
    for i, (x0, x1) in enumerate(((60, 230), (330, 420), (520, 690), (790, 880))):
        sheet[60:260, x0:x1] = (40 + 40 * i, 90, 160)
    sheet[60:260, 140:150] = 255  # a white stripe inside the front drawing is not a gap between drawings
    panels = split_sheet(sheet)
    assert panels is not None and [p.shape[1] for p in panels][0] > 150 and panels[1].shape[1] < 110
    three = sheet.copy()
    three[:, 760:] = 255
    assert split_sheet(three) is None  # three drawings: not a turnaround, dropped
    named = dict(zip(("front", "right", "back", "left"), panels))
    assert panel_for("right", named) is panels[1] and panel_for("front slanted", named) is None
    assert panel_for("top", named) is None

    # 2-panel landscape sheet support (expect=2)
    pair = np.full((300, 900, 3), 255, np.uint8)
    pair[50:250, 60:340] = (30, 80, 180)
    pair[50:250, 520:800] = (180, 80, 30)
    pair_panels = split_sheet(pair, expect=2)
    assert pair_panels is not None and len(pair_panels) == 2


def test_sheet_paint_stage_params_and_api_defaults(tmp_path):
    hist = {"input": {"path": Path("in.png")}, "bg_remove": {"path": Path("cut.png")}}
    st = PIPELINES["faces_existing"].stages[0]
    p_sheet = st.build({"sheet_paint": True}, Path("m.glb"), hist)
    assert p_sheet["turnaround"] is True and p_sheet["sheet_paint"] is True
    p_ref_only = st.build({"ai_back": True, "sheet_paint": False}, Path("m.glb"), hist)
    assert p_ref_only["turnaround"] is True and p_ref_only["sheet_paint"] is False

    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path / "storage")
    (tmp_path / "storage").mkdir()
    (tmp_path / "storage" / "settings.json").write_text(
        '{"image": {"provider": "openai", "api_key": "sk-test", "model": "gpt-image-2"}}',
        encoding="utf-8",
    )
    with TestClient(create_app(h, serve_frontend=False)) as c:
        r = c.post(
            "/api/jobs",
            files={"file": ("cabinet.png", _png(), "image/png")},
            data={"paint": "faces", "texture": "true", "flat": "true", "prompt": "arcade"},
        )
        assert r.status_code == 201, r.text
        assert r.json()["params"]["sheet_paint"] is True
        r2 = c.post(
            "/api/jobs",
            files={"file": ("cabinet.png", _png(), "image/png")},
            data={"paint": "faces", "texture": "true", "flat": "true", "sheet_paint": "false"},
        )
        assert r2.status_code == 201, r2.text
        assert r2.json()["params"]["sheet_paint"] is False


def test_nonrigid_align_and_panel_matching():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    sys.path.insert(0, str(WORKERS / "texture_faces"))
    from align import align_panel, foreground_mask
    from turnaround import match_panels

    # Asymmetric silhouette (bulge on left-middle) vs slanted/bulged drawing
    sil = np.zeros((256, 256), dtype=bool)
    pts_sil = np.array([[70, 30], [180, 50], [180, 220], [70, 220], [70, 150], [45, 130], [70, 100]], np.int32)
    sil_u8 = np.zeros((256, 256), np.uint8)
    cv2.fillPoly(sil_u8, [pts_sil], 1)
    sil = sil_u8 > 0

    panel = np.full((220, 180, 3), 255, np.uint8)
    pts_pan = np.array([[45, 15], [160, 18], [160, 200], [45, 200], [45, 135], [15, 120], [45, 95]], np.int32)
    cv2.fillPoly(panel, [pts_pan], (40, 80, 190))
    panel[60:80, 80:120] = (254, 254, 254)  # white logo inside foreground

    aligned, iou = align_panel(panel, sil)
    fg = foreground_mask(aligned)
    assert iou > 0.96
    assert fg[70:180, 90:150].all()  # white interior label preserved (no hole)

    # Swapped + mirrored left/right detection
    sR = sil
    sL = sil[:, ::-1]
    panels = {"front": panel, "back": panel, "right": panel[:, ::-1], "left": panel}
    fixed, notes = match_panels(panels, {"right": sR, "left": sL})
    assert notes and any("trocados" in n or "espelhado" in n for n in notes)
    _, iou_r = align_panel(fixed["right"], sR)
    _, iou_l = align_panel(fixed["left"], sL)
    assert iou_r > 0.95 and iou_l > 0.95
