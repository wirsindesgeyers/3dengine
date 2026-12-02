"""Queue + API tests with a synthetic 2-stage pipeline built on the dummy worker."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.db import JobStore
from app.core.pipeline import Pipeline, Stage, choose_pipeline, image_has_transparency
from app.main import Harness, create_app
from app.workers.manager import WorkerSpec

ROOT = Path(__file__).resolve().parents[2]
DUMMY = ROOT / "workers" / "dummy" / "main.py"


def dummy_spec(_worker: str) -> WorkerSpec:
    return WorkerSpec(name="dummy", python=Path(sys.executable), entry=DUMMY, timeout_s=60)


def stage(label: str, **extra) -> Stage:
    # The API has no "steps" field, so tests drive the dummy's length through height_m (None -> 3 steps).
    return Stage("dummy", label, lambda p, prev, hist: {"steps": int(p.get("height_m") or 3), "step_s": 0.05, **extra})


def _needs_history(p: dict, prev: Path, hist: dict) -> dict:
    # like the texture stage: reads the original input and an earlier stage's result
    assert hist["input"]["path"].name.startswith("input")
    assert hist["dummy"]["data"]["steps"] == 3 and hist["dummy"]["path"] == prev
    return {"steps": 2, "step_s": 0.01}


TEST_PIPELINES = {
    name: Pipeline(name, name, (stage("A"), stage("B")))
    for name in ("image_to_3d", "rgba_to_3d", "mesh_postprocess")
}
TEST_PIPELINES["image_to_3d_tex"] = Pipeline("image_to_3d_tex", "tex", (stage("A"), Stage("dummy", "T", _needs_history)))
TEST_PIPELINES["texture_existing"] = Pipeline("texture_existing", "retex", (Stage("dummy", "T", _needs_history),))


@pytest.fixture
def client(tmp_path):
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", pipelines=TEST_PIPELINES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def png_bytes(alpha: bool) -> bytes:
    im = Image.new("RGBA" if alpha else "RGB", (64, 64), (200, 100, 50, 0) if alpha else (200, 100, 50))
    if alpha:
        for x in range(16, 48):
            for y in range(16, 48):
                im.putpixel((x, y), (200, 100, 50, 255))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def wait_status(c, job_id, statuses, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} stuck in {job['status']}")


def test_job_runs_all_stages_and_exposes_artifact(client):
    r = client.post("/api/jobs", files={"file": ("robot.png", png_bytes(False), "image/png")})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "image_to_3d" and job["status"] == "queued" and job["stage_count"] == 2
    done = wait_status(client, job["id"], {"done", "failed"})
    assert done["status"] == "done", done
    res = done["result"]
    assert [s["label"] for s in res["stages"]] == ["A", "B"]
    assert res["model_url"].startswith(f"/files/{job['id']}/02_dummy/")
    assert client.get(res["model_url"]).text == "ok"
    assert done["progress"]["overall"] == 100.0


def test_websocket_streams_hello_progress_and_job_updates(client):
    with client.websocket_connect("/api/events") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and "system" in hello
        job = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False), "image/png")}).json()
        kinds = set()
        for _ in range(200):
            ev = ws.receive_json()
            kinds.add(ev["type"])
            if ev["type"] == "job" and ev["job"]["id"] == job["id"] and ev["job"]["status"] == "done":
                break
        assert {"job", "progress"} <= kinds


def test_cancel_queued_and_running(client):
    slow = {"height_m": "400"}  # 400 steps x 50 ms = 20 s per stage
    j1 = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data=slow).json()
    j2 = client.post("/api/jobs", files={"file": ("b.png", png_bytes(False))}).json()
    wait_status(client, j1["id"], {"running"})
    time.sleep(0.5)
    assert client.post(f"/api/jobs/{j2['id']}/cancel").json()["status"] == "cancelled"  # still queued
    t0 = time.time()
    client.post(f"/api/jobs/{j1['id']}/cancel")
    final = wait_status(client, j1["id"], {"cancelled", "failed", "done"})
    assert final["status"] == "cancelled" and final["error"] is None
    assert time.time() - t0 < 5
    assert len(final["result"]["stages"]) == 1  # second stage never started
    # retry puts it back in the queue
    assert client.post(f"/api/jobs/{j2['id']}/retry").json()["status"] == "queued"


def test_delete_job_removes_row_and_files(client):
    slow = {"height_m": "400"}
    j1 = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data=slow).json()
    wait_status(client, j1["id"], {"running"})
    assert client.delete(f"/api/jobs/{j1['id']}").status_code == 409  # running: cancel first
    client.post(f"/api/jobs/{j1['id']}/cancel")
    wait_status(client, j1["id"], {"cancelled", "failed", "done"})
    job_dir = client.harness.queue.job_dir(j1["id"])
    assert job_dir.is_dir()
    chat = client.harness.storage_dir / "chats" / f"{j1['id']}.json"
    chat.parent.mkdir(parents=True, exist_ok=True)
    chat.write_text("[]", encoding="utf-8")
    with client.websocket_connect("/api/events") as ws:
        ws.receive_json()  # hello
        assert client.delete(f"/api/jobs/{j1['id']}").json() == {"deleted": j1["id"]}
        ev = ws.receive_json()
        while ev["type"] != "deleted":
            ev = ws.receive_json()
        assert ev["job_id"] == j1["id"]
    assert client.get(f"/api/jobs/{j1['id']}").status_code == 404
    assert not job_dir.exists() and not chat.exists()
    assert client.delete(f"/api/jobs/{j1['id']}").status_code == 404


def test_validation_errors(client):
    assert client.post("/api/jobs", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"octree_resolution": "999"}).status_code == 422
    assert client.post("/api/jobs", files={"file": ("a.png", b"not an image")}).status_code == 422
    assert client.get("/api/jobs/nope").status_code == 404


def test_interrupted_jobs_are_requeued(tmp_path):
    store = JobStore(tmp_path / "db.sqlite")
    store.create("j1", "image_to_3d", 2, {})
    store.update("j1", status="running")
    assert store.requeue_interrupted() == ["j1"]
    assert store.get("j1")["status"] == "queued"


def test_interactive_jobs_jump_ahead_of_batch(tmp_path):
    store = JobStore(tmp_path / "db.sqlite")
    store.create("batch1", "p", 1, {}, priority=0)
    store.create("inter1", "p", 1, {}, priority=1)
    assert store.next_queued()["id"] == "inter1"


def test_pipeline_choice(tmp_path):
    rgba, rgb = tmp_path / "a.png", tmp_path / "b.png"
    rgba.write_bytes(png_bytes(True))
    rgb.write_bytes(png_bytes(False))
    assert image_has_transparency(rgba) and not image_has_transparency(rgb)
    assert choose_pipeline("x.png", True) == "rgba_to_3d"
    assert choose_pipeline("x.png", False) == "image_to_3d"
    assert choose_pipeline("x.png", True, "always") == "image_to_3d"
    assert choose_pipeline("x.glb", False) == "mesh_postprocess"
    assert choose_pipeline("x.png", True, texture=True) == "rgba_to_3d_tex"
    assert choose_pipeline("x.png", False, texture=True) == "image_to_3d_tex"
    with pytest.raises(ValueError):
        choose_pipeline("x.glb", False, texture=True)


def test_textured_job_sees_history_and_merges_metrics(client):
    r = client.post("/api/jobs", files={"file": ("robot.png", png_bytes(False))}, data={"texture": "true", "texture_size": "1024"})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "image_to_3d_tex" and job["params"]["texture_size"] == 1024
    done = wait_status(client, job["id"], {"done", "failed"})
    assert done["status"] == "done", done
    assert done["result"]["metrics"]["steps"] == 2  # last stage wins on shared keys
    assert done["result"]["maps"] == {}


def test_texture_existing_job_reuses_source_outputs(client):
    src = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}).json()
    assert client.post(f"/api/jobs/{src['id']}/actions/texture", json={}).status_code == 409  # not done yet
    wait_status(client, src["id"], {"done"})
    assert client.post(f"/api/jobs/{src['id']}/actions/texture", json={"texture_size": 4096}).status_code == 422
    r = client.post(f"/api/jobs/{src['id']}/actions/texture", json={"texture_size": 1024})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "texture_existing" and job["params"]["source_job"] == src["id"]
    assert job["title"] == "bicho · textura" and job["input_name"] == src["input_name"]
    done = wait_status(client, job["id"], {"done", "failed"})
    assert done["status"] == "done", done  # _needs_history saw the source's input + dummy output
    assert client.get(f"/files/{job['id']}/{job['input_name']}").status_code == 200
    assert client.post("/api/jobs/nope/actions/texture", json={}).status_code == 404


def test_texture_validation(client):
    assert client.post("/api/jobs", files={"file": ("a.glb", b"glTF")}, data={"texture": "true"}).status_code == 422
    assert client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"texture_size": "4096"}).status_code == 422


def test_rename_and_delete_a_model_with_its_versions(client):
    src = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}).json()
    wait_status(client, src["id"], {"done"})
    v2 = client.post(f"/api/jobs/{src['id']}/actions/texture", json={}).json()
    wait_status(client, v2["id"], {"done"})
    assert v2["title"] == "bicho · textura"
    r = client.patch(f"/api/threads/{src['id']}", json={"title": "Golem"})
    assert r.status_code == 200 and r.json()["jobs"] == 2
    assert client.get(f"/api/jobs/{src['id']}").json()["title"] == "Golem"
    assert client.get(f"/api/jobs/{v2['id']}").json()["title"] == "Golem · textura"  # what changed stays
    assert client.patch(f"/api/threads/{src['id']}", json={"title": " "}).status_code == 422
    assert client.patch("/api/threads/nope", json={"title": "x"}).status_code == 404
    r = client.delete(f"/api/threads/{src['id']}")
    assert r.status_code == 200 and set(r.json()["deleted"]) == {src["id"], v2["id"]}
    assert client.get(f"/api/jobs/{v2['id']}").status_code == 404
    assert client.delete(f"/api/threads/{src['id']}").status_code == 404
