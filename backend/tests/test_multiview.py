"""Multi-view user input (`views`): API, pipeline, MCP, CLI, classifier, 2mini/2mv scoring, and face projection."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.core.pipeline import PIPELINES, Pipeline, Stage, choose_pipeline
from app.main import Harness, create_app
from app.mcp_server import _split_view_spec, create_mcp_server
from test_queue_api import TEST_PIPELINES, dummy_spec, png_bytes

ROOT = Path(__file__).resolve().parents[2]
WORKERS = ROOT / "workers"


def _png(color=(200, 100, 50), size=(64, 64), *, alpha: bool = True) -> bytes:
    im = Image.new("RGBA" if alpha else "RGB", size, (*color, 255) if alpha else color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path):
    pipes = dict(TEST_PIPELINES)
    for name in (
        "mv_to_3d",
        "mv_to_3d+rig",
        "mv_to_3d_faces",
        "mv_to_3d_faces+rig",
        "mv_to_3d_faces+style",
        "mv_to_3d_faces+rig+style",
        "faces_existing",
        "reprocess_faces_existing",
    ):
        pipes[name] = Pipeline(name, name, (Stage("dummy", "MV", lambda p, prev, hist: {"steps": 1}),))
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=pipes, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def test_multiview_pipeline_routing_and_stage_builders():
    assert choose_pipeline(None, True, texture=True, has_views=True) == "mv_to_3d_faces"
    assert choose_pipeline(None, True, texture=False, rig=True, has_views=True) == "mv_to_3d+rig"
    assert choose_pipeline(None, True, texture=True, rig=True, style=True, has_views=True) == "mv_to_3d_faces+rig+style"

    views_list = [{"path": "v1.png", "name": "front.png"}, {"path": "v2.png", "name": "right.png"}]
    bg = PIPELINES["mv_to_3d_faces"].stages[0].build({"views": views_list, "texture": True, "remove_bg": "auto"}, Path("x"), {})
    assert bg["views"] == views_list and bg["remove_bg"] == "auto"

    hist = {
        "input": {"path": Path("v1.png"), "data": {}},
        "bg_remove": {"path": Path("cut.png"), "data": {"views": {"front": "vf.png", "right": "vr.png"}}},
    }
    sh = PIPELINES["mv_to_3d_faces"].stages[1].build({"octree_resolution": 256}, Path("cut.png"), hist)
    assert sh["views"] == {"front": "vf.png", "right": "vr.png"} and sh["use_mv"] is True

    fc = PIPELINES["mv_to_3d_faces"].stages[3].build({"flat": True, "texture_size": 1024}, Path("post.glb"), hist)
    assert fc["view_images"] == {"front": "vf.png", "right": "vr.png"}
    assert fc["turnaround"] is False


def test_create_job_with_views_and_derived_actions_need_no_image_ai(client):
    files = [("views", (f"chick_{i}.png", _png((20 * i, 120, 80)), "image/png")) for i in range(1, 6)]
    labels = json.dumps(["front", "right", "back", "left", "top"])
    r = client.post(
        "/api/jobs",
        files=files,
        data={"texture": "true", "flat": "true", "target_tris": "3000", "view_labels": labels},
    )
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "mv_to_3d_faces"
    assert len(job["params"]["views"]) == 5
    assert job["params"]["views"][0]["name"] == "chick_1.png"
    assert job["params"]["views"][0]["label"] == "front"

    # paint="faces" with views also succeeds WITHOUT an image generator configured
    r2 = client.post("/api/jobs", files=files[:2], data={"paint": "faces", "texture": "true", "flat": "true"})
    assert r2.status_code == 201, r2.text
    assert r2.json()["pipeline"] == "mv_to_3d_faces"

    # Reject > 16 views, guide+views, and non-image uploads
    too_many = [("views", (f"v{i}.png", _png(), "image/png")) for i in range(17)]
    assert client.post("/api/jobs", files=too_many).status_code == 422
    assert client.post("/api/jobs", files=files[:2], data={"guide": "true", "prompt": "chicken"}).status_code == 422
    assert client.post("/api/jobs", files=[("views", ("bad.txt", b"hi", "text/plain"))]).status_code == 415

    # Derived reprocess & retexture keep using face projection without requiring Image AI
    h = client.harness
    h.store.update(job["id"], status="done", result={"maps": {"baseColor": "/files/x/a.png"}, "stages": [{"worker": "shape_hy3d"}]})
    rp = client.post(f"/api/jobs/{job['id']}/actions/reprocess", json={"target_tris": 1500, "flat": True})
    assert rp.status_code == 201 and rp.json()["pipeline"] == "reprocess_faces_existing"
    rt = client.post(f"/api/jobs/{job['id']}/actions/retexture", json={})
    assert rt.status_code == 201 and rt.json()["pipeline"] == "faces_existing"


@pytest.mark.anyio
async def test_mcp_and_cli_multiview_create(tmp_path):
    pipes = dict(TEST_PIPELINES)
    for name in ("mv_to_3d_faces", "mv_to_3d_faces+rig", "mv_to_3d", "mv_to_3d+rig"):
        pipes[name] = Pipeline(name, name, (Stage("X", "X", lambda p, prev, hist: {"steps": 1, "step_s": 0.01}),))
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=pipes, resolve_spec=dummy_spec)
    app = create_app(h, serve_frontend=False)
    mcp = create_mcp_server(
        base_url="http://testserver",
        auto_start=False,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver"),
        storage_dir=tmp_path,
    )

    # Windows drive letter is never misparsed as a view tag
    assert _split_view_spec(r"C:\tmp\chick.png") == (None, r"C:\tmp\chick.png")
    assert _split_view_spec(r"front:C:\tmp\chick.png") == ("front", r"C:\tmp\chick.png")

    paths = {}
    for side in ("front", "right", "back", "left"):
        p = tmp_path / f"{side}.png"
        p.write_bytes(_png())
        paths[side] = str(p)

    async with app.router.lifespan_context(app):
        proj = json.loads((await mcp.call_tool("create_project", {"name": "Chicken", "target": "roblox", "visual": "lowpoly"})).content[0].text)
        res = json.loads((await mcp.call_tool("create_model", {
            "views": paths,
            "project": proj["id"],
            "rig": True,
            "rig_type": "bird",
            "wait": False,
        })).content[0].text)
        jid = res["job"]["id"]
        saved = h.store.get(jid)
        assert saved["pipeline"] in ("mv_to_3d_faces", "mv_to_3d_faces+rig")
        assert [v["label"] for v in saved["params"]["views"]] == ["front", "right", "back", "left"]

    # CLI create --view works cleanly against the same FastAPI app
    import importlib.util

    spec = importlib.util.spec_from_file_location("cli_3de_mv_test", ROOT / "cli" / "3de.py")
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    sys.modules["cli_3de_mv_test"] = cli
    spec.loader.exec_module(cli)

    called = {}
    orig_request = cli.request
    orig_project_of = cli.project_of
    try:
        cli.project_of = lambda ref=None: proj
        def fake_request(method, path, body=None, ctype=None, timeout=120):
            called["method"], called["path"], called["body"], called["ctype"] = method, path, body, ctype
            return b'{"id": "cli123", "pipeline": "mv_to_3d_faces", "status": "queued"}', {}
        cli.request = fake_request
        args = SimpleNamespace(
            source=None, ref=[], direct=False, text_only=False, prompt=None, visual="lowpoly",
            project=proj["id"], title=None, note=None, kind=None, texture_style=None, no_texture=False,
            tris=None, detail=None, height=None, flat=None, style=None, save_to=None,
            rig_type=None, ai_rig=None, rig=None, sheet_paint=None, candidates=None, silhouette_refine=None,
            wait=False, json=True,
            view=[f"front:{paths['front']}", f"back={paths['back']}"],
        )
        assert cli.cmd_create(args) == 0
        assert called["method"] == "POST" and called["path"] == "/api/jobs"
        assert b'name="views"' in called["body"] and b'name="view_labels"' in called["body"]
    finally:
        cli.request = orig_request
        cli.project_of = orig_project_of


def test_classify_views_filenames_and_silhouette_geometry():
    pytest.importorskip("numpy")
    sys.path.insert(0, str(WORKERS))
    sys.path.insert(0, str(WORKERS / "bg_remove"))
    from classify_views import classify_views, infer_label_from_filename

    assert infer_label_from_filename("galinha_frente_01.png") == "front"
    assert infer_label_from_filename("Chicken_Left_Side.png") == "left"
    assert infer_label_from_filename("vista_3_4.png") == "threequarter"
    assert infer_label_from_filename("img_004.png") is None

    def make_sprite(draw_fn) -> Image.Image:
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        draw_fn(d)
        return im

    # Symmetric front vs back silhouettes + asymmetric mirrored L profiles (head at left for viewer's right)
    front_im = make_sprite(lambda d: (d.rectangle([42, 24, 86, 110], fill=(220, 220, 220, 255)),
                                      d.rectangle([56, 36, 72, 48], fill=(230, 80, 30, 255))))
    back_im = make_sprite(lambda d: d.rectangle([42, 24, 86, 110], fill=(210, 210, 210, 255)))
    right_im = make_sprite(lambda d: (d.rectangle([38, 45, 96, 108], fill=(220, 220, 220, 255)),
                                      d.rectangle([28, 22, 62, 65], fill=(220, 220, 220, 255))))
    left_im = right_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    extra_im = make_sprite(lambda d: (d.rectangle([38, 40, 88, 108], fill=(200, 200, 200, 255)),
                                      d.rectangle([34, 22, 68, 52], fill=(220, 90, 40, 255))))

    items = [
        {"image": left_im, "name": "a.png"},
        {"image": front_im, "name": "b.png"},
        {"image": right_im, "name": "c.png"},
        {"image": back_im, "name": "d.png"},
        {"image": extra_im, "name": "e.png"},
    ]
    assigned = classify_views(items, use_vision=False)
    assert assigned["right"] == 2 and assigned["left"] == 0
    assert {assigned["front"], assigned["back"]} == {1, 3}
    assert assigned["threequarter"] == 4


def test_multiview_candidate_scoring_and_zero_ai_face_projection(tmp_path):
    np = pytest.importorskip("numpy")
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")

    sys.path.insert(0, str(WORKERS))
    sys.path.insert(0, str(WORKERS / "shape_hy3d"))
    from candidates import score_candidates

    # Asymmetric L-shaped stepped mesh vs wrong cube candidate
    base = trimesh.creation.box(extents=(1.0, 0.5, 1.0)).subdivide().subdivide()
    head = trimesh.creation.box(extents=(0.45, 0.5, 0.45)).subdivide().apply_translation([0.0, 0.45, 0.25])
    good = trimesh.util.concatenate([base, head])
    wrong = trimesh.creation.box(extents=(1.0, 1.0, 1.0)).subdivide().subdivide()

    # Render synthetic orthogonal masks of `good`: front(+Z), right(+X), back(-Z), left(-X)
    from candidates import _render_silhouette

    vg = np.asarray(good.vertices, np.float64)
    vg = (vg - (vg.min(0) + vg.max(0)) * 0.5) / float(np.linalg.norm(vg.max(0) - vg.min(0)))
    fg = np.asarray(good.faces, np.int64)
    masks = {
        name: _render_silhouette(vg, fg, az, 0, size=128)
        for name, az in (("front", 0), ("right", 90), ("back", 180), ("left", 270))
    }

    ranked = score_candidates(
        [(1234, wrong, 3.0, "2mini"), (1234, good, 33.0, "2mv_turbo")],
        target_views=masks,
    )
    assert ranked["selected_model"] == "2mv_turbo"
    assert ranked["scores"][1]["silhouette_iou"] > ranked["scores"][0]["silhouette_iou"]

    # Zero-AI user view projection in texture_faces/main.py
    tf_dir = str(WORKERS / "texture_faces")
    sys.path.insert(0, tf_dir)
    from _sdk.harness import StageContext

    # Load texture_faces/main.py directly to avoid colliding with another stage's `main`
    import importlib.util

    spec = importlib.util.spec_from_file_location("tf_main_mv_test", WORKERS / "texture_faces" / "main.py")
    tf_main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf_main)

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    mesh_path = tmp_path / "box.glb"
    box.export(mesh_path)
    colors = {
        "front": (220, 40, 40),
        "right": (40, 200, 40),
        "back": (40, 80, 220),
        "left": (220, 200, 40),
    }
    view_paths = {}
    for k, col in colors.items():
        p = tmp_path / f"{k}.png"
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(im).rectangle([20, 20, 108, 108], fill=(*col, 255))
        im.save(p)
        view_paths[k] = str(p)

    stage_dir = tmp_path / "faces_stage"
    stage_dir.mkdir()
    spec_path = tmp_path / "faces.json"
    spec_path.write_text(json.dumps({"stage_dir": str(stage_dir), "cancel_flag": str(tmp_path / "cancel"), "params": {
        "mesh": str(mesh_path),
        "image": view_paths["front"],
        "view_images": view_paths,
        "texture_size": 512,
        "flat": True,
    }}), encoding="utf-8")
    # the stage context takes over stdout for its protocol: hand it back to pytest afterwards
    saved_stdout, saved_fd = sys.stdout, os.dup(1)
    try:
        ctx = StageContext(str(spec_path))
        res = tf_main.main(ctx)
    finally:
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
        sys.stdout = saved_stdout
    assert res["ai_calls"] == 0
    assert res["user_views"] == ["back", "front", "left", "right"]
    assert all(st.get("from_user_view") for st in res["views"] if st["view"] in colors)
    assert (stage_dir / "model.glb").is_file() and (stage_dir / "albedo.png").is_file()
