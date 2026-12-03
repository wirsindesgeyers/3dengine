"""Silhouette mesh refinement wiring (backend/API/MCP) and geometry tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from app import projects
from app.core.pipeline import PIPELINES, Pipeline, Stage
from app.main import Harness, create_app
from app.mcp_server import create_mcp_server
from test_shape_candidates import PIPES, client  # noqa: F401
from test_queue_api import TEST_PIPELINES, dummy_spec, png_bytes

WORKERS = Path(__file__).resolve().parents[2] / "workers"


def test_silhouette_refine_project_pipeline_and_api(client):
    p = client.post("/api/projects", json={"name": "SilProj", "settings": {"target": "free"}})
    assert p.status_code == 201 and p.json()["settings"]["silhouette_refine"] is True
    p_off = client.patch(f"/api/projects/{p.json()['id']}", json={"settings": {"silhouette_refine": False}})
    assert p_off.status_code == 200 and p_off.json()["settings"]["silhouette_refine"] is False
    assert projects.create_params(p_off.json()["settings"])["silhouette_refine"] is False

    post_stage = next(s for s in PIPELINES["image_to_3d"].stages if s.worker == "postprocess")
    img_hist = {"input": {"path": Path("in.png")}, "bg_remove": {"path": Path("fg.png")}}
    built_on = post_stage.build({"silhouette_refine": True}, Path("shape.glb"), img_hist)
    assert built_on["silhouette_refine"] is True and built_on["image"] == "fg.png"

    built_mesh = post_stage.build({"silhouette_refine": True}, Path("in.glb"), {"input": {"path": Path("in.glb")}})
    assert "image" not in built_mesh

    r_on = client.post("/api/jobs", files={"file": ("obj.png", png_bytes(False))}, data={})
    assert r_on.status_code == 201 and r_on.json()["params"]["silhouette_refine"] is True

    r_off = client.post("/api/jobs", files={"file": ("obj.png", png_bytes(False))}, data={"silhouette_refine": "false"})
    assert r_off.status_code == 201 and r_off.json()["params"]["silhouette_refine"] is False


@pytest.mark.anyio
async def test_mcp_create_and_reprocess_forward_silhouette_refine(tmp_path):
    pipes = dict(TEST_PIPELINES)
    for name in ("image_to_3d_tex", "reprocess_existing"):
        pipes[name] = Pipeline(name, name, (Stage("X", "X", lambda p, prev, hist: {"steps": 1, "step_s": 0.01}),))
    h = Harness(
        db_path=tmp_path / "db.sqlite",
        jobs_dir=tmp_path / "jobs",
        storage_dir=tmp_path,
        pipelines=pipes,
        resolve_spec=dummy_spec,
    )
    app = create_app(h, serve_frontend=False)
    mcp = create_mcp_server(
        base_url="http://testserver",
        auto_start=False,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver"),
        storage_dir=tmp_path,
    )
    async with app.router.lifespan_context(app):
        proj = json.loads((await mcp.call_tool("create_project", {"name": "SilMCP", "silhouette_refine": False})).content[0].text)
        assert proj["settings"]["silhouette_refine"] is False

        ref = tmp_path / "prop.png"
        ref.write_bytes(png_bytes(False))
        created = json.loads(
            (
                await mcp.call_tool(
                    "create_model",
                    {
                        "reference_images": [str(ref)],
                        "direct": True,
                        "silhouette_refine": True,
                        "project": proj["id"],
                        "wait": True,
                        "wait_timeout_s": 30,
                    },
                )
            ).content[0].text
        )
        assert h.store.get(created["id"])["params"]["silhouette_refine"] is True

        # Seed dense shape history so reprocess works
        jdir = h.queue.job_dir(created["id"])
        shape_glb = jdir / "shape.glb"
        shape_glb.write_bytes(b"glTF")
        job = h.store.get(created["id"])
        res = dict(job["result"])
        res["stages"] = [{"worker": "shape_hy3d", "label": "shape", "outcome": "ok", "duration_s": 0.1,
                          "peak_ram_mb": 100, "data": {}, "artifacts": [{"url": f"/files/{created['id']}/shape.glb", "kind": "mesh/glb"}]}]
        h.store.update(created["id"], result=res)

        reproc = json.loads(
            (
                await mcp.call_tool(
                    "reprocess_model",
                    {"job_id": created["id"], "target_tris": 4000, "silhouette_refine": False, "wait": False},
                )
            ).content[0].text
        )
        assert h.store.get(reproc["job"]["id"])["params"]["silhouette_refine"] is False


def test_refine_silhouette_improves_iou_and_preserves_depth():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    pytest.importorskip("cv2")
    import numpy as np

    sys.path.insert(0, str(WORKERS / "postprocess"))
    from silhouette import _camera_basis, refine_silhouette

    # L-shaped stepped target silhouette (a plain box cannot match the upper step by rotation alone)
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d_im = ImageDraw.Draw(im)
    d_im.rectangle([56, 48, 176, 208], fill=(220, 180, 120, 255))
    d_im.rectangle([156, 128, 216, 208], fill=(220, 180, 120, 255))

    box = trimesh.creation.box(extents=(1.0, 1.2, 0.7)).subdivide().subdivide().subdivide()
    v_before = np.asarray(box.vertices).copy()
    refined, stats = refine_silhouette(box, im)

    assert stats["applied"] is True
    assert stats["iou_after"] > stats["iou_before"] + 0.015
    d_vec, _, _ = _camera_basis(stats["azim"], stats["elev"])
    v_after = np.asarray(refined.vertices)
    # Depth along fitted camera look ray stays zero (within 0.1 deg rounding of reported azim/elev)
    assert float(np.abs((v_after - v_before) @ d_vec).max()) < 1e-3
