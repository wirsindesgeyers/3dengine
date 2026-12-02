"""Retro texture styles (PSX, pixel art): chat planning, derived jobs, inheritance, seeding (no GPU)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import chat as chatmod
from app.core.pipeline import PIPELINES, Pipeline, choose_pipeline
from app.main import Harness, create_app
from test_features import PIPES as BASE
from test_queue_api import dummy_spec, png_bytes, stage, wait_status

PIPES = dict(BASE)
for name in ("style_existing", "rig_existing+style", "image_to_3d_tex+style", "texture_existing+rig+style"):
    PIPES[name] = Pipeline(name, name, (stage("S"),))


@pytest.fixture
def client(tmp_path):
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=PIPES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def textured_job(client, **data):
    """A finished job that looks textured (the dummy worker makes no texture maps)."""
    job = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}, data=data).json()
    job = wait_status(client, job["id"], {"done"})
    result = dict(job["result"], maps={"baseColor": "/files/x/albedo.png"})
    client.harness.store.update(job["id"], result=result)
    return client.get(f"/api/jobs/{job['id']}").json()


def chat(client, job, message):
    r = client.post(f"/api/jobs/{job['id']}/chat", json={"message": message})
    assert r.status_code == 200, r.text
    return r.json()


def test_style_pipelines_end_with_the_style_stage():
    assert PIPELINES["style_existing"].stages[-1].worker == "texture_style"
    assert PIPELINES["image_to_3d_tex+rig+style"].stages[-1].worker == "texture_style"
    assert PIPELINES["rig_existing+style"].stages[0].worker == "rig_blender"
    assert "image_to_3d+style" not in PIPELINES  # nothing to style without a texture
    assert choose_pipeline("a.png", False, texture=True, rig=True, style=True) == "image_to_3d_tex+rig+style"
    assert choose_pipeline("a.png", False, texture=False, style=True) == "image_to_3d"


def test_clean_style():
    assert chatmod.clean_style("psx") == {"preset": "psx"}
    assert chatmod.clean_style({"preset": "pixel", "pixels": 4, "colors": 999, "dither": "x"}) == {
        "preset": "pixel", "pixels": 16, "colors": 256}
    assert chatmod.clean_style({"preset": "none"}) is None and chatmod.clean_style("") is None
    assert chatmod.clean_style({"preset": "weird"}) == {"preset": "psx"}


def test_chat_psx_styles_the_texture_and_more_goes_coarser(client):
    src = textured_job(client)
    out = chat(client, src, "deixe a textura dele com mais cara de PSX, um pouco mais low res")
    assert out["action"] == "stylize", out
    job = out["job"]
    assert job["pipeline"] == "style_existing" and job["params"]["seed_from"] == "unstyled"
    assert job["params"]["texture_style"] == {"preset": "psx"} and job["title"].endswith("· PSX")
    styled = wait_status(client, job["id"], {"done"})
    client.harness.store.update(styled["id"], result=dict(styled["result"], maps={"baseColor": "/files/y/a.png"}))
    out = chat(client, client.get(f"/api/jobs/{styled['id']}").json(), "deixa ainda mais pixelado")
    assert out["action"] == "stylize" and out["job"]["params"]["texture_style"]["pixels"] == 64


def test_style_survives_a_new_skeleton_and_can_be_removed(client):
    src = textured_job(client)
    styled = wait_status(client, client.post(f"/api/jobs/{src['id']}/chat", json={"message": "estilo psx"}).json()["job"]["id"], {"done"})
    client.harness.store.update(styled["id"], result=dict(styled["result"], maps={"baseColor": "/files/y/a.png"}))
    rig = client.post(f"/api/jobs/{styled['id']}/actions/rig", json={}).json()
    assert rig["pipeline"] == "rig_existing+style" and rig["params"]["texture_style"] == {"preset": "psx"}
    out = chat(client, client.get(f"/api/jobs/{styled['id']}").json(), "tira o estilo, volta a textura normal")
    assert out["action"] == "stylize" and out["job"]["pipeline"] == "style_existing"
    assert "texture_style" not in out["job"]["params"] and out["job"]["params"]["style_preset"] == "none"


def test_untextured_model_cannot_be_styled(client):
    job = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}).json()
    job = wait_status(client, job["id"], {"done"})
    out = chat(client, job, "cara de psx")
    assert out["action"] == "none" and "textura" in out["reply"]


def test_project_texture_style_applies_to_new_creations(client):
    p = client.post("/api/projects", json={"name": "Terror", "settings": {"target": "roblox", "texture_style": "psx"}}).json()
    assert p["settings"]["texture_style"] == "psx"
    assert client.post("/api/projects", json={"name": "x", "settings": {"texture_style": "vhs"}}).status_code == 422
    job = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))},
                      data={"project_id": p["id"], "texture": "true", "texture_size": "1024", "texture_style": "psx"}).json()
    assert job["pipeline"] == "image_to_3d_tex+style" and job["params"]["texture_style"] == {"preset": "psx"}


def test_unstyled_seed_skips_the_style_stage(client, tmp_path):
    """Styling again starts from the clean paint, not from the already pixelated texture."""
    h = client.harness
    jd = h.queue.jobs_dir

    def fake(job_id, stages, source=None):
        h.store.create(job_id, "x", 1, {"source_job": source} if source else {})
        out = []
        for worker in stages:
            f = jd / job_id / worker / "m.glb"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"glb")
            out.append({"worker": worker, "data": {}, "artifacts": [{"url": f"/files/{job_id}/{worker}/m.glb"}]})
        h.store.update(job_id, status="done", result={"stages": out, "total_s": 1})

    fake("aaa", ["texture_hy3d", "rig_blender"])
    fake("bbb", ["texture_style"], source="aaa")
    fake("ccc", ["texture_style"], source="bbb")
    hist: dict = {}
    assert h.queue._seed_from_source("ccc", hist, "unstyled") == jd / "aaa" / "rig_blender" / "m.glb"
    assert h.queue._seed_from_source("aaa", {}, "unstyled") == jd / "aaa" / "rig_blender" / "m.glb"
    assert h.queue._seed_from_source("ccc", {}, "final") == jd / "ccc" / "texture_style" / "m.glb"
