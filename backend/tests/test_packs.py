"""Model packs (stage overrides, recommendation, missing weights) and the setup API (no GPU, no network)."""

from __future__ import annotations

from pathlib import Path

from app.core import packs
from app.core.pipeline import Pipeline, Stage
from test_features import client  # noqa: F401  (fixture)
from test_queue_api import dummy_spec, png_bytes, wait_status


def test_standard_pack_changes_nothing():
    params = {"model": "birefnet", "size": 2048, "octree_resolution": 380}
    for worker in ("bg_remove", "shape_hy3d", "texture_hy3d", "rig_blender"):
        assert packs.stage_params("standard", worker, params) == params
    # jobs from before packs existed run as the tested pack
    assert packs.stage_params(None, "shape_hy3d", params) == params


def test_lite_pack_caps_and_sets():
    assert packs.stage_params("lite", "bg_remove", {"model": "birefnet", "size": 2048}) == {"model": "birefnet_lite", "size": 1024}
    shape = packs.stage_params("lite", "shape_hy3d", {"octree_resolution": 380, "num_chunks": 20000})
    assert shape == {"octree_resolution": 256, "num_chunks": 8000}
    tex = packs.stage_params("lite", "texture_hy3d", {"texture_size": 2048, "delight": True})
    assert tex["texture_size"] == 1024 and tex["delight"] is False and tex["render_size"] == 1024


def test_high_pack_uses_the_bigger_shape_model():
    shape = packs.stage_params("high", "shape_hy3d", {"octree_resolution": 256})
    assert shape["model"] == "hy3d2_turbo" and shape["dit_subfolder"] == "hunyuan3d-dit-v2-0-turbo"


def test_recommend_by_hardware():
    assert packs.recommend(None, None) == "standard"
    assert packs.recommend(6144, 16000) == "lite"
    assert packs.recommend(8188, 16254) == "standard"  # RTX 4060 8 GB, the tested machine
    assert packs.recommend(12288, 16000) == "standard"  # a 12 GB card with 16 GB of RAM
    assert packs.recommend(12288, 32768) == "high"


def test_installed_and_missing(tmp_path):
    assert packs.missing_models("lite", tmp_path) == ["birefnet_lite", "hy3d2mini_turbo", "hy3d2_paint"]
    f = tmp_path / "birefnet_lite" / "model.safetensors"
    f.parent.mkdir()
    f.write_bytes(b"x")
    assert packs.is_installed("birefnet_lite", tmp_path)
    # the lite pack never delights, so its texture stage only needs the paint model
    assert packs.missing_for_workers("lite", ["bg_remove", "texture_hy3d"], tmp_path) == ["hy3d2_paint"]
    assert packs.missing_for_workers("standard", ["texture_hy3d"], tmp_path) == ["hy3d2_paint", "hy3d2_delight"]
    assert packs.missing_for_workers("standard", ["rig_blender"], tmp_path) == []


def test_job_records_pack_and_missing_models_fail_fast(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import Harness, create_app

    seen: list[dict] = []
    pipes = {"image_to_3d": Pipeline("image_to_3d", "x", (Stage("shape_hy3d", "Forma", lambda p, prev, h: {"steps": 1}),))}

    def spec(worker):
        seen.append(worker)
        return dummy_spec(worker)

    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=pipes, resolve_spec=spec, models_dir=tmp_path / "models", pack_of=lambda: "lite")
    with TestClient(create_app(h, serve_frontend=False)) as c:
        job = c.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}).json()
        assert job["params"]["pack"] == "lite"
        final = wait_status(c, job["id"], {"failed", "done"})
        assert final["status"] == "failed" and "Hunyuan3D-2mini" in final["error"] and "Leve" in final["error"]
        assert seen == []  # no worker was started


def test_setup_api(client):  # noqa: F811
    s = client.get("/api/setup").json()
    assert {c["id"] for c in s["checks"]} >= {"gpu", "env", "hunyuan", "models", "blender", "llm", "image"}
    assert [p["id"] for p in s["packs"]] == ["lite", "standard", "high"]
    assert next(p for p in s["packs"] if p["id"] == "standard")["tested"] is True
    assert client.put("/api/setup", json={"pack": "turbo"}).status_code == 422
    s = client.put("/api/setup", json={"pack": "lite", "done": True}).json()
    assert s["pack"] == "lite" and s["pack_chosen"] and s["done"]
    assert client.get("/api/settings").json()["pack"] == "lite"
    assert client.post("/api/setup/download", json={"pack": "nope"}).status_code == 422


def test_local_only_requests(client):  # noqa: F811
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/system", headers={"origin": "http://localhost:5173"}).status_code == 200
    # another site open in the browser, or a DNS-rebinding domain, is refused
    assert client.post("/api/jobs", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/api/system", headers={"origin": "null"}).status_code == 403
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/events", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/api/events", headers={"origin": "http://127.0.0.1:8000"}) as ws:
        assert ws.receive_json()["type"] == "hello"


def test_storage_clean_keeps_models_and_jobs(client):  # noqa: F811
    import os
    import time

    job = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}).json()
    wait_status(client, job["id"], {"done"})
    jobs_dir = client.harness.queue.jobs_dir
    cache = jobs_dir / job["id"] / "export" / "model_fbx.fbx"
    cache.parent.mkdir()
    cache.write_bytes(b"x" * 1000)
    orphan = jobs_dir / "deadbeef0000"
    orphan.mkdir()
    (orphan / "mesh.glb").write_bytes(b"x" * 500)
    fresh = jobs_dir / "justcreated0"  # a job being created right now: never touched
    fresh.mkdir()
    old = time.time() - 7200
    os.utime(orphan, (old, old))

    u = client.get("/api/storage").json()
    assert u["cache_bytes"] == 1500 and u["jobs_bytes"] > 0
    r = client.post("/api/storage/clean").json()
    assert r["freed_bytes"] == 1500 and r["cache_bytes"] == 0
    assert not cache.exists() and not orphan.exists() and fresh.exists()
    assert (jobs_dir / job["id"] / job["input_name"]).exists()


def test_fetch_models_plan_strips_ckpts_prefix(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app import fetch_models

    class FakeApi:
        def model_info(self, repo, files_metadata=True):
            return SimpleNamespace(siblings=[
                SimpleNamespace(rfilename="ckpts/shape_enc_next_dc_f16c32_fp16.safetensors", size=123),
                SimpleNamespace(rfilename="ckpts/shape_enc_next_dc_f16c32_fp16.json", size=45),
                SimpleNamespace(rfilename="other/ignored.bin", size=999),
            ])

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    files = fetch_models.plan(["trellis2_shape_enc"], tmp_path)
    assert [f["file"] for f in files] == [
        "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors",
        "ckpts/shape_enc_next_dc_f16c32_fp16.json",
    ]
    assert [Path(f["dest"]).relative_to(tmp_path).as_posix() for f in files] == [
        "trellis2_shape_enc/shape_enc_next_dc_f16c32_fp16.safetensors",
        "trellis2_shape_enc/shape_enc_next_dc_f16c32_fp16.json",
    ]
