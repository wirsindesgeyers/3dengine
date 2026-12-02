"""Projects (CRUD, defaults, adoption of old jobs) and the project chat (no GPU, no network)."""

from __future__ import annotations

from app.core.db import JobStore
from app.main import Harness
from test_features import PIPES, client, done_job  # noqa: F401  (fixture)
from test_queue_api import dummy_spec, png_bytes, wait_status


def new_project(client, name="Jogo de terror", **settings):
    r = client.post("/api/projects", json={"name": name, "settings": settings})
    assert r.status_code == 201, r.text
    return r.json()


def test_project_crud_and_defaults(client):
    p = new_project(client, target="roblox", style="PSX, texturas baixas")
    s = p["settings"]
    assert s["target"] == "roblox" and s["texture_size"] == 1024 and s["target_tris"] == 10000 and s["export"] == "roblox"
    assert s["style"] == "PSX, texturas baixas" and p["count"] == 0 and p["covers"] == []
    assert client.post("/api/projects", json={"name": "  "}).status_code == 422
    assert client.post("/api/projects", json={"name": "x", "settings": {"target": "nave"}}).status_code == 422
    r = client.patch(f"/api/projects/{p['id']}", json={"name": "Terror PSX", "settings": {"rig": True, "texture_size": 2048}})
    assert r.status_code == 200, r.text
    p2 = r.json()
    assert p2["name"] == "Terror PSX" and p2["settings"]["rig"] and p2["settings"]["texture_size"] == 2048
    assert p2["settings"]["style"] == "PSX, texturas baixas"  # untouched keys survive a patch
    assert client.patch(f"/api/projects/{p['id']}", json={"settings": {"target_tris": -5}}).status_code == 422
    assert [x["id"] for x in client.get("/api/projects").json()] == [p["id"]]
    assert client.get("/api/projects/nope").status_code == 404


def test_jobs_belong_to_a_project_and_derived_jobs_follow(client):
    p = new_project(client)
    src = done_job(client, project_id=p["id"])
    assert src["project_id"] == p["id"]
    rig = client.post(f"/api/jobs/{src['id']}/actions/rig", json={}).json()
    assert rig["project_id"] == p["id"]
    wait_status(client, rig["id"], {"done"})
    listed = client.get(f"/api/jobs?project={p['id']}").json()
    assert {j["id"] for j in listed} == {src["id"], rig["id"]}
    view = client.get(f"/api/projects/{p['id']}").json()
    assert view["count"] == 2 and view["covers"]  # the uploaded picture is the cover until a thumbnail exists
    assert client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"project_id": "nope"}).status_code == 404


def test_note_starts_the_conversation(client):
    p = new_project(client)
    job = client.post("/api/jobs", files={"file": ("vigia.png", png_bytes(False))},
                      data={"project_id": p["id"], "note": "quero ele bem fiel ao desenho"}).json()
    hist = client.get(f"/api/chats/{job['id']}").json()
    assert hist[0]["text"] == "quero ele bem fiel ao desenho" and hist[1]["action"] == "create"


def test_delete_project_removes_its_jobs(client):
    p = new_project(client)
    other = new_project(client, "outro")
    a = done_job(client, project_id=p["id"])
    b = done_job(client, project_id=other["id"])
    r = client.delete(f"/api/projects/{p['id']}")
    assert r.status_code == 200 and r.json()["jobs"] == 1
    assert client.get(f"/api/jobs/{a['id']}").status_code == 404
    assert not client.harness.queue.job_dir(a["id"]).exists()
    assert client.get(f"/api/jobs/{b['id']}").status_code == 200
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_old_jobs_are_adopted_by_a_first_project(tmp_path):
    store = JobStore(tmp_path / "db.sqlite")
    store.create("old1", "image_to_3d", 2, {})
    store.close()
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=PIPES, resolve_spec=dummy_spec)
    projects = h.store.list_projects()
    assert len(projects) == 1 and h.store.get("old1")["project_id"] == projects[0]["id"]
    h.store.close()


def test_project_chat_without_llm(client):
    p = new_project(client)
    # nothing selected, no image generator: explains instead of failing
    out = client.post(f"/api/projects/{p['id']}/chat", json={"message": "um baú de madeira"}).json()
    assert out["action"] == "none" and "Ajustes" in out["reply"] and out["thread"] == p["id"]
    src = done_job(client, project_id=p["id"])
    # rename and export happen right away
    out = client.post(f"/api/projects/{p['id']}/chat", json={"message": "renomeia para Vigia", "job_id": src["id"]}).json()
    assert out["action"] == "rename" and client.get(f"/api/jobs/{src['id']}").json()["title"] == "Vigia"
    out = client.post(f"/api/projects/{p['id']}/chat", json={"message": "quero baixar pro roblox", "job_id": src["id"]}).json()
    assert out["download"] == {"url": f"/api/jobs/{src['id']}/export/roblox", "fmt": "roblox"}
    # a stretching complaint re-rigs with the arms lower
    out = client.post(f"/api/projects/{p['id']}/chat",
                      json={"message": "o fiapo estica quando ele levanta o braço", "job_id": src["id"]}).json()
    assert out["action"] == "rig" and out["job"]["params"]["arm_lift"] == "low"
    rig = wait_status(client, out["job"]["id"], {"done"})
    # a region marked on the body map goes to the rig, and the fixes add up
    out = client.post(f"/api/projects/{p['id']}/chat",
                      json={"message": "isso aqui", "job_id": rig["id"], "region": [0.1, 0.4, 0.3, 0.6]}).json()
    assert out["action"] == "rig", out
    params = out["job"]["params"]
    assert params["regions"] == [{"box": [0.1, 0.4, 0.3, 0.6], "follow": "not_arms"}] and params["arm_lift"] == "low"
    assert out["job"]["title"].endswith("ajuste do esqueleto")
    hist = client.get(f"/api/chats/{src['id']}").json()
    assert hist[-2]["region"] == [0.1, 0.4, 0.3, 0.6]
