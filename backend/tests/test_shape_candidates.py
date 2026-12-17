"""Best-of-N shape candidate wiring (backend/API/MCP) and geometry scoring tests."""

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
from test_features import PIPES as BASE_PIPES  # noqa: E401
from test_features import done_job
from test_queue_api import TEST_PIPELINES, dummy_spec, png_bytes

WORKERS = Path(__file__).resolve().parents[2] / "workers"

PIPES = dict(BASE_PIPES)
PIPES["geo_to_3d_tex"] = Pipeline("geo_to_3d_tex", "geo", (Stage("dummy", "G", lambda p, prev, h: {"steps": 1}),))


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=PIPES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def test_project_candidates_defaults_and_validation(client):
    p = client.post("/api/projects", json={"name": "Props", "settings": {"target": "roblox", "look": "geometrico"}})
    assert p.status_code == 201, p.text
    s = p.json()["settings"]
    assert s["look"] == "geometrico" and s["candidates"] == 3

    p2 = client.post("/api/projects", json={"name": "Org", "settings": {"target": "free", "look": "jogo"}})
    assert p2.status_code == 201
    assert p2.json()["settings"]["candidates"] == 1

    # Validation bounds 1..8
    assert client.patch(f"/api/projects/{p.json()['id']}", json={"settings": {"candidates": 0}}).status_code == 422
    assert client.patch(f"/api/projects/{p.json()['id']}", json={"settings": {"candidates": 9}}).status_code == 422
    assert client.patch(f"/api/projects/{p.json()['id']}", json={"settings": {"candidates": True}}).status_code == 422

    upd = client.patch(f"/api/projects/{p.json()['id']}", json={"settings": {"candidates": 4}})
    assert upd.status_code == 200 and upd.json()["settings"]["candidates"] == 4
    assert projects.create_params(upd.json()["settings"])["candidates"] == 4


def test_shape_stage_and_jobs_api_candidates_flow(client):
    client.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test"}})
    shape_st = next(s for s in PIPELINES["image_to_3d"].stages if s.worker == "shape_hy3d")
    assert shape_st.build({}, Path("in.png"), {})["candidates"] == 1
    assert shape_st.build({"candidates": 4}, Path("in.png"), {})["candidates"] == 4

    # paint="faces" defaults to candidates=3 unless overridden
    geo = client.post("/api/jobs", data={"prompt": "retro arcade", "paint": "faces", "flat": "true", "texture": "true"})
    assert geo.status_code == 201, geo.text
    assert geo.json()["params"]["candidates"] == 3

    geo_ov = client.post(
        "/api/jobs",
        data={"prompt": "retro clock", "paint": "faces", "flat": "true", "texture": "true", "candidates": "5"},
    )
    assert geo_ov.status_code == 201 and geo_ov.json()["params"]["candidates"] == 5

    bad = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"candidates": "0"})
    assert bad.status_code == 422
    bad2 = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"candidates": "9"})
    assert bad2.status_code == 422

    # Variation & quality actions accept optional candidates
    src = done_job(client)
    var = client.post(f"/api/jobs/{src['id']}/actions/variation", json={"candidates": 4})
    assert var.status_code == 201 and var.json()["params"]["candidates"] == 4
    qual = client.post(f"/api/jobs/{src['id']}/actions/quality", json={"candidates": 3})
    assert qual.status_code == 201 and qual.json()["params"]["candidates"] == 3
    assert client.post(f"/api/jobs/{src['id']}/actions/variation", json={"candidates": 10}).status_code == 422


@pytest.mark.anyio
async def test_mcp_create_and_regenerate_pass_candidates(tmp_path):
    pipes = dict(TEST_PIPELINES)
    for name in ("geo_to_3d_tex", "image_to_3d_tex", "image_to_3d"):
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
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test"}})
        proj = json.loads((await mcp.call_tool("create_project", {"name": "BestN", "visual": "geometrico"})).content[0].text)
        assert proj["settings"]["candidates"] == 3

        created = json.loads(
            (
                await mcp.call_tool(
                    "create_model",
                    {"prompt": "arcade", "visual": "geometrico", "candidates": 4, "project": proj["id"], "wait": False},
                )
            ).content[0].text
        )
        jid = created["job"]["id"]
        assert h.store.get(jid)["params"]["candidates"] == 4

        # Direct image job has a source image so regenerate_model works
        ref_file = tmp_path / "prop.png"
        ref_file.write_bytes(png_bytes(False))
        img_job = json.loads(
            (
                await mcp.call_tool(
                    "create_model",
                    {"reference_images": [str(ref_file)], "direct": True, "project": proj["id"], "wait": True, "wait_timeout_s": 30},
                )
            ).content[0].text
        )
        regen = json.loads(
            (
                await mcp.call_tool(
                    "regenerate_model",
                    {"job_id": img_job["id"], "mode": "variation", "candidates": 5, "wait": False},
                )
            ).content[0].text
        )
        assert h.store.get(regen["job"]["id"])["params"]["candidates"] == 5


def test_score_candidates_rejects_debris_thin_pancake_and_outliers():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    pytest.importorskip("cv2")
    import numpy as np

    sys.path.insert(0, str(WORKERS))
    sys.path.insert(0, str(WORKERS / "shape_hy3d"))
    from candidates import score_candidates

    # Target RGBA image: front silhouette of a box
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle([28, 28, 100, 100], fill=(200, 200, 200, 255))

    clean_a = trimesh.creation.box(extents=(1.0, 1.0, 1.0)).subdivide().subdivide()
    clean_b = trimesh.creation.box(extents=(1.02, 0.99, 1.0)).subdivide().subdivide()

    # Broken 1: floating debris blobs far from main box
    floater = trimesh.creation.icosphere(subdivisions=1, radius=0.14).apply_translation([1.3, 0.9, 0.0])
    with_debris = trimesh.util.concatenate([clean_a, floater])

    # Broken 2: flattened pancake / paper-thin sheet
    pancake = trimesh.creation.box(extents=(1.0, 1.0, 0.01)).subdivide().subdivide()

    # Broken 3: open non-watertight half-box missing back faces
    v_open = np.asarray(clean_a.vertices).copy()
    f_open = np.asarray(clean_a.faces).copy()
    keep_f = clean_a.triangles_center[:, 2] > -0.2
    open_mesh = trimesh.Trimesh(vertices=v_open, faces=f_open[keep_f], process=False)

    res = score_candidates(
        [
            (101, with_debris, 3.4),
            (102, pancake, 3.3),
            (103, clean_a, 3.4),
            (104, open_mesh, 3.3),
            (105, clean_b, 3.4),
        ],
        im,
    )
    by_seed = {r["seed"]: r for r in res["scores"]}
    assert res["best_seed"] in (103, 105)
    assert by_seed[101]["debris_share"] > 0.03  # the blob is 0.037 of the total area
    assert by_seed[102]["thin_share"] > 0.5 and by_seed[102]["aspect_min"] < 0.02
    assert by_seed[104]["watertight"] is False
    assert by_seed[103]["score"] > by_seed[101]["score"]
    assert by_seed[103]["score"] > by_seed[102]["score"]
    assert by_seed[103]["score"] > by_seed[104]["score"]
    assert res["timing_s"]["total_s"] < 5.0
