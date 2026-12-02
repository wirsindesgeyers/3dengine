"""Loose bits off a finished model: chat planning, derived job, history replacement (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.pipeline import PIPELINES, Pipeline
from app.core.queue import JobQueue
from app.main import Harness, create_app
from test_features import PIPES as BASE
from test_queue_api import dummy_spec, png_bytes, stage, wait_status

PIPES = dict(BASE)
PIPES["clean_existing"] = Pipeline("clean_existing", "clean_existing", (stage("C"),))


@pytest.fixture
def client(tmp_path):
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=PIPES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def test_clean_pipeline_keeps_everything_but_the_bits():
    pipe = PIPELINES["clean_existing"]
    assert [s.worker for s in pipe.stages] == ["mesh_clean"]
    assert "clean_existing+rig" not in PIPELINES and "clean_existing+style" not in PIPELINES
    hist = {"postprocess": {"path": Path("a/model.glb")}, "texture_hy3d": {"path": Path("b/model.glb")},
            "shape_hy3d": {"path": Path("c/mesh.obj")}}
    spec = pipe.stages[0].build({"clean_box": [0.1, 0.2, 0.3, 0.4]}, Path("d/model.glb"), hist)
    assert spec["input"].endswith("model.glb") and spec["box"] == [0.1, 0.2, 0.3, 0.4]
    assert set(spec["also"]) == {"postprocess", "texture_hy3d"}  # only GLB meshes are rewritten


def test_chat_cleans_loose_pieces(client):
    job = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}, data={"rig": "true"}).json()  # a body map
    src = wait_status(client, job["id"], {"done"})
    out = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "apaga esses pedaços soltos perto da mão"}).json()
    assert out["action"] == "clean", out
    assert out["job"]["pipeline"] == "clean_existing" and out["job"]["params"]["seed_from"] == "final"
    assert "clean_box" not in out["job"]["params"]
    assert out["job"]["title"] == "bicho · sem pedaços soltos"
    # a marked region limits (and widens) what goes
    out = client.post(f"/api/jobs/{src['id']}/chat",
                      json={"message": "tira essa sobra flutuando", "region": [0.1, 0.4, 0.3, 0.6]}).json()
    assert out["action"] == "clean" and out["job"]["params"]["clean_box"] == [0.1, 0.4, 0.3, 0.6]
    # a region without loose-piece words is still a skeleton fix
    out = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "isso estica", "region": [0.1, 0.4, 0.3, 0.6]}).json()
    assert out["action"] == "rig"


def test_cleaned_meshes_replace_the_older_ones_in_history(tmp_path):
    jobs = {
        "a": {"status": "done", "params": {}, "result": {"stages": [
            {"worker": "postprocess", "artifacts": [{"url": "/files/a/post.glb"}]},
            {"worker": "texture_hy3d", "artifacts": [{"url": "/files/a/tex.glb"}]},
            {"worker": "texture_style", "artifacts": [{"url": "/files/a/style.glb"}]}]}},
        "b": {"status": "done", "params": {"source_job": "a"}, "result": {"stages": [
            {"worker": "mesh_clean", "artifacts": [{"url": "/files/b/model.glb"},
                                                   {"url": "/files/b/postprocess.glb", "role": "postprocess"},
                                                   {"url": "/files/b/texture_hy3d.glb", "role": "texture_hy3d"},
                                                   {"url": "/files/b/prestyle.glb", "role": "prestyle"}]}]}},
    }
    for j in ("a", "b"):
        (tmp_path / j).mkdir()
    for name in ("a/post.glb", "a/tex.glb", "a/style.glb", "b/model.glb", "b/postprocess.glb", "b/texture_hy3d.glb", "b/prestyle.glb"):
        (tmp_path / name).write_bytes(b"x")
    q = SimpleNamespace(store=SimpleNamespace(get=jobs.get), jobs_dir=tmp_path)
    q._collect_history = lambda *a, **k: JobQueue._collect_history(q, *a, **k)
    seed = lambda how: JobQueue._seed_from_source(q, "b", {}, how).relative_to(tmp_path).as_posix()  # noqa: E731
    assert seed("final") == "b/model.glb"
    assert seed("post") == "b/postprocess.glb"
    assert seed("unrigged") == "b/texture_hy3d.glb"
    assert seed("unstyled") == "b/prestyle.glb"


def test_debris_finder_drops_only_floating_bits():
    np = pytest.importorskip("numpy")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))
    from _sdk.debris import debris_mask

    def box(c, s):
        v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * s + c
        f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return v, f

    parts = [box((0, 0, 0), 1.0), box((1.5, 0.5, 0.5), 0.05), box((1.0, 1.0, 1.001), 0.05)]  # body, floating, touching a corner
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    keep, removed = debris_mask(np.concatenate(verts), np.concatenate(faces))
    assert keep[:12].all() and not keep[12:24].any() and keep[24:].all() and len(removed) == 1
    # a box on the front view takes the touching bit too
    keep, removed = debris_mask(np.concatenate(verts), np.concatenate(faces), box=(0.6, 0.1, 0.7, 0.3))
    assert not keep[24:].any()


def test_one_look_sets_the_fields_that_go_together():
    from fastapi import HTTPException

    from app.projects import LOOKS, clean_settings

    psx = clean_settings({"target": "roblox", "look": "psx"})
    assert psx["texture_style"] == "psx" and psx["texture_size"] == 1024 and psx["target_tris"] == 3000
    assert psx["look"] == "psx" and not psx["flat"]
    low = clean_settings({"look": "lowpoly", "target_tris": 1500}, psx)  # a weight given with it still wins
    assert low["flat"] and low["texture_style"] == "" and low["target_tris"] == 1500 and low["look"] == "lowpoly"
    assert clean_settings({"target": "print3d"})["look"] == "forma"
    assert clean_settings({"target": "roblox"})["look"] == "jogo"
    mix = clean_settings({"texture_size": 2048, "texture_style": "psx"}, psx)
    assert mix["look"] == ""  # a combination no look makes
    with pytest.raises(HTTPException):
        clean_settings({"look": "neon"})
    assert set(LOOKS) == {"realista", "jogo", "psx", "lowpoly", "geometrico", "pixel", "forma"}
