"""In-app update check against a real (local) git remote: behind count, change list, refusals."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import Harness, create_app
from app.updates import Updater

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "init.defaultBranch=main",
                        *args], cwd=cwd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """origin.git (stands for GitHub), dev/ (where the author pushes) and app/ (the friend's copy)."""
    origin, dev, app = tmp_path / "origin.git", tmp_path / "dev", tmp_path / "app"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(dev))
    (dev / "README.md").write_text("v1\n")
    git(dev, "add", ".")
    git(dev, "commit", "-q", "-m", "primeira versão")
    git(dev, "push", "-q", "origin", "HEAD:main")
    git(tmp_path, "clone", "-q", "-b", "main", str(origin), str(app))
    return dev, app, tmp_path / "storage"


def push(dev: Path, title: str) -> None:
    (dev / "README.md").write_text((dev / "README.md").read_text() + title + "\n")
    git(dev, "commit", "-q", "-am", title)
    git(dev, "push", "-q", "origin", "HEAD:main")


def test_reports_new_versions_and_what_changed(repos):
    dev, app, storage = repos
    up = Updater(root=app, storage=storage)
    info = up.check(refresh=True)
    assert info["supported"] and info["behind"] == 0 and info["commits"] == [] and not info["dirty"]
    push(dev, "visual geométrico com cilindros")
    push(dev, "botão de atualizar")
    info = up.check()  # cached for 15 minutes...
    assert info["behind"] == 0
    info = up.check(refresh=True)  # ...unless asked
    assert info["behind"] == 2 and info["latest"] != info["current"]
    assert [c["title"] for c in info["commits"]] == ["botão de atualizar", "visual geométrico com cilindros"]
    assert up.blockers(info, running_job=None) == []


def test_refuses_with_local_edits_or_a_running_job(repos):
    dev, app, storage = repos
    push(dev, "nova")
    up = Updater(root=app, storage=storage)
    (app / "README.md").write_text("mexi aqui\n")
    info = up.check(refresh=True)
    assert info["dirty"] == ["README.md"]
    why = up.blockers(info, running_job="abc123")
    assert any("editados" in w for w in why) and any("sendo gerado" in w for w in why)


def test_not_a_clone_or_up_to_date(tmp_path, repos):
    _, app, storage = repos
    zip_copy = tmp_path / "zip"
    zip_copy.mkdir()
    info = Updater(root=zip_copy, storage=storage).check(refresh=True)
    assert not info["supported"] and "git" in info["reason"]
    up = Updater(root=app, storage=storage)
    assert up.blockers(up.check(refresh=True), None) == ["já está na versão mais nova"]


def test_last_result_comes_from_the_update_log(repos):
    _, app, storage = repos
    storage.mkdir()
    (storage / "update.log").write_text("2026-12-02 10:00:00 ok: atualizado de aaaaaaa para bbbbbbb\n", encoding="utf-8")
    assert Updater(root=app, storage=storage).check(refresh=True)["last_update"].endswith("para bbbbbbb")


def test_api_refuses_to_apply_when_blocked(tmp_path, repos):
    _, app, storage = repos
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs")
    with TestClient(create_app(h, serve_frontend=False)) as c:
        h.updater.root = app  # the friend's clone, already on the newest version
        r = c.get("/api/update?refresh=1").json()
        assert r["supported"] and r["behind"] == 0 and r["blockers"] == ["já está na versão mais nova"]
        res = c.post("/api/update/apply")
        assert res.status_code == 409 and "mais nova" in res.json()["detail"]
