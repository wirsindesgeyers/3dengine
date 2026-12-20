"""Tests for quad retopology pipeline wiring and API validation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.pipeline import PIPELINES
from app.main import Harness, create_app
from test_queue_api import TEST_PIPELINES, dummy_spec


def test_retopo_pipeline_registered():
    assert "retopo_existing" in PIPELINES
    pipe = PIPELINES["retopo_existing"]
    assert [s.worker for s in pipe.stages] == ["retopo_blender"]
    out = pipe.stages[0].build(
        {"target_faces": 3500, "retopo_engine": "quadriflow", "texture_size": 1024, "symmetry": True, "preserve_sharp": False},
        Path("model.glb"),
        {},
    )
    assert out == {
        "input": "model.glb",
        "target_faces": 3500,
        "engine": "quadriflow",
        "texture_size": 1024,
        "symmetry": True,
        "preserve_sharp": False,
    }


def test_retopo_action_validation(tmp_path):
    pipes = {**TEST_PIPELINES, "retopo_existing": PIPELINES["retopo_existing"]}
    h = Harness(
        db_path=tmp_path / "db.sqlite",
        jobs_dir=tmp_path / "jobs",
        storage_dir=tmp_path,
        pipelines=pipes,
        resolve_spec=dummy_spec,
    )
    # Seed a finished dummy job
    jdir = h.queue.job_dir("job1")
    jdir.mkdir(parents=True)
    glb = jdir / "model.glb"
    glb.write_bytes(b"glTF")
    h.store.create("job1", "image_to_3d", 1, {"target_tris": 10000, "texture_size": 2048}, title="Test", input_name=None)
    h.store.update("job1", status="done", result={"model_url": "/files/job1/model.glb", "maps": ["baseColor"], "stages": []})

    client = TestClient(create_app(h, serve_frontend=False))
    r_bad_faces = client.post("/api/jobs/job1/actions/retopo", json={"target_faces": 50})
    assert r_bad_faces.status_code == 422

    r_bad_engine = client.post("/api/jobs/job1/actions/retopo", json={"engine": "magic"})
    assert r_bad_engine.status_code == 422

    r_ok = client.post("/api/jobs/job1/actions/retopo", json={"target_faces": 3000, "engine": "quadriflow", "symmetry": True})
    assert r_ok.status_code == 201
    created = r_ok.json()
    assert created["pipeline"] == "retopo_existing"
    assert created["params"]["target_faces"] == 3000
    assert created["params"]["retopo_engine"] == "quadriflow"
    assert created["params"]["symmetry"] is True
