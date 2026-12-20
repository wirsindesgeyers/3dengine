"""End-to-end tests for the 3dengine MCP server and upgraded CLI (no GPU, no network)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image as PILImage

from app.config import code_fingerprint
from app.core.pipeline import Pipeline, Stage
from app.main import Harness, create_app
from app.mcp_server import INSTRUCTIONS_LIMIT, _paid_ai, create_mcp_server
from test_queue_api import TEST_PIPELINES, dummy_spec, png_bytes, stage

MCP_PIPES = dict(TEST_PIPELINES)
for name in (
    "geo_to_3d",
    "geo_to_3d_tex",
    "geo_to_3d_tex+rig",
    "ref_to_3d_tex",
    "ref_to_3d_tex+rig",
    "text_to_3d_tex",
    "edit_to_3d_tex",
    "edit_to_3d_faces",
    "clean_existing",
    "texture_existing",
    "faces_existing",
    "rig_existing",
    "style_existing",
    "reprocess_existing",
    "reprocess_tex_existing",
    "reprocess_faces_existing",
    "mesh_postprocess",
):
    MCP_PIPES[name] = Pipeline(name, name, (stage("X"),))
MCP_PIPES["image_to_3d_tex"] = Pipeline(
    "image_to_3d_tex",
    "tex",
    (Stage("shape_hy3d", "shape", lambda p, prev, hist: {"steps": 1, "step_s": 0.01}),),
)


def _rgb_png(color: tuple[int, int, int] = (40, 120, 220), size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def mcp_env(tmp_path):
    h = Harness(
        db_path=tmp_path / "db.sqlite",
        jobs_dir=tmp_path / "jobs",
        storage_dir=tmp_path,
        pipelines=MCP_PIPES,
        resolve_spec=dummy_spec,
    )
    app = create_app(h, serve_frontend=False)
    # never ask the real GitHub from a test: the update check is whatever the test says
    h.updater.update_for_test = {"supported": False, "reason": "test", "behind": 0}
    h.updater.check = lambda refresh=False: {**h.updater.update_for_test, "dirty": []}
    mcp = create_mcp_server(
        base_url="http://testserver",
        auto_start=False,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver"),
        storage_dir=tmp_path,
    )
    return mcp, h, app, tmp_path


@pytest.mark.anyio
async def test_mcp_catalog_has_documented_tools_resources_and_prompts(mcp_env):
    mcp, _, _, _ = mcp_env
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    expected = {
        "get_status",
        "manage_storage",
        "list_projects",
        "get_project",
        "create_project",
        "update_project",
        "delete_project",
        "fetch_reference_image",
        "create_model",
        "list_models",
        "get_model",
        "wait_job",
        "inspect_model",
        "clean_model",
        "retexture_model",
        "edit_model_image",
        "rig_model",
        "stylize_model",
        "reprocess_model",
        "regenerate_model",
        "compare_models",
        "export_model",
        "rename_model",
        "retry_job",
        "cancel_job",
        "delete_model",
    }
    assert expected <= names
    for t in tools:
        assert t.description and len(t.description) > 20, f"Tool {t.name} missing description"

    resources = await mcp.list_resources()
    assert {str(r.uri) for r in resources} >= {
        "3dengine://guide/workflow",
        "3dengine://guide/visuals",
        "3dengine://guide/pipelines",
        "3dengine://guide/troubleshooting",
    }
    prompts = await mcp.list_prompts()
    assert {"create_game_asset", "fix_3d_model"} <= {p.name for p in prompts}
    assert "geometrico" in (mcp.instructions or "")
    assert "inspect_model" in (mcp.instructions or "")
    # Claude Code cuts server instructions at 4096 characters: whatever comes after is never read
    assert len(mcp.instructions or "") <= INSTRUCTIONS_LIMIT


def test_paid_ai_is_read_from_the_stages_that_ran():
    def job(*stages):
        return {"result": {"stages": [{"worker": w, "outcome": "ok", "data": d} for w, d in stages]}}

    assert _paid_ai(job(("bg_remove", {}), ("pixal3d_gen", {}), ("rig_blender", {"vision_calls": 0}))) == []
    assert len(_paid_ai(job(("ai_image", {}), ("texture_faces", {"ai_calls": 3})))) == 2
    assert _paid_ai(job(("rig_blender", {"vision_calls": 1}))) == ["vision AI: refined the skeleton"]
    assert _paid_ai({}) == []


@pytest.mark.anyio
async def test_mcp_picture_as_is_variations_and_comparison(mcp_env, monkeypatch):
    mcp, h, app, tmp_path = mcp_env
    monkeypatch.setenv("HARNESS_PIXAL3D_HOME", str(tmp_path / "no-pixal3d"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            # when neither hybrid PBR nor Pixal3D is installed, get_status says so with how to fetch the standard pack
            assert len(status["warnings"]) == 1 and "TRELLIS.2" in status["warnings"][0]
            assert status["pbr"]["available"] is False
            install = status["pixal3d"]["install"]
            assert "git clone" in install["steps"] and str(tmp_path / "no-pixal3d") in install["steps"] and install["missing"]
            # a new version on GitHub reaches the agent too, with how the user updates
            h.updater.update_for_test = {"supported": True, "behind": 2, "current": "abc1234", "latest": "def5678",
                                         "commits": [{"title": "Rig melhor"}, {"title": "Skills"}]}
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            assert any("2 new change" in w and "3de update --apply" in w and "Rig melhor" in w for w in status["warnings"])
            assert status["update"]["behind"] == 2
            h.updater.update_for_test = {"supported": False, "reason": "test", "behind": 0}
            # an MCP process that started before the files changed says so
            from app import mcp_server as mcpmod
            was = mcpmod._BOOT_CODE
            mcpmod._BOOT_CODE = "older-process"
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            assert any("restart this" in w and "MCP server process" in w for w in status["warnings"])
            mcpmod._BOOT_CODE = was
            running = h.code
            h.code = "an-older-server"
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            assert any("restart" in w for w in status["warnings"])
            h.code = running

            proj = json.loads((await mcp.call_tool("create_project", {"name": "Hard", "target": "free"})).content[0].text)
            await mcp.call_tool("update_project", {"project": proj["id"], "visual": "geometrico"})
            picture = tmp_path / "rabbit.png"
            picture.write_bytes(_rgb_png())

            # `image` is the picture as it is: even a geometrico project must not turn it into a paid redraw
            made = await mcp.call_tool("create_model", {"image": str(picture), "project": proj["id"],
                                                        "wait": True, "wait_timeout_s": 30})
            summary = json.loads(made.content[0].text)
            assert summary["status"] == "done" and "paid_ai" not in summary
            job = h.store.get(summary["id"])
            assert not job["pipeline"].startswith(("geo_", "ref_", "edit_"))
            assert not job["params"].get("paint") and not job["params"].get("ai_back")
            assert "geometrico" in made.content[-1].text

            for bad in ({"reference_images": [str(picture)]}, {"visual": "geometrico"}):
                with pytest.raises(Exception, match="image"):
                    await mcp.call_tool("create_model", {"image": str(picture), "project": proj["id"], **bad})

            # several seeds at once, one sheet
            several = await mcp.call_tool("regenerate_model", {"job_id": job["id"], "count": 2, "rig": False,
                                                               "wait": True, "wait_timeout_s": 60})
            rows = json.loads(several.content[0].text)["models"]
            assert len(rows) == 2 and len({r["id"] for r in rows}) == 2 and len({r["seed"] for r in rows}) == 2
            assert all(r["status"] == "done" for r in rows)
            with pytest.raises(Exception, match="variation"):
                await mcp.call_tool("regenerate_model", {"job_id": job["id"], "mode": "quality", "count": 2})

            # with renders on disk (no Blender needed) the sheet has one row per model
            for k, row in enumerate(rows):
                jdir = h.queue.job_dir(row["id"])
                (jdir / "model.glb").write_bytes(b"glTF-binary-content")
                (jdir / "render").mkdir(parents=True, exist_ok=True)
                (jdir / "render" / "views.png").write_bytes(_rgb_png((40 * k, 90, 90), (512, 128)))
                (jdir / "render" / "closeup.png").write_bytes(_rgb_png((90, 40 * k, 90), (256, 128)))
                record = h.store.get(row["id"])
                h.store.update(row["id"], result={**record["result"], "model_url": f"/files/{row['id']}/model.glb",
                                                  "thumb_url": f"/files/{row['id']}/thumb.jpg"})
            compared = await mcp.call_tool("compare_models", {"job_ids": [r["id"] for r in rows]})
            sheets = [b for b in compared.content if b.type == "image"]
            assert len(sheets) == 1
            import base64

            with PILImage.open(io.BytesIO(base64.b64decode(sheets[0].data))) as im:
                assert im.width == 512 and im.height == 2 * (128 + 26)

            close = await mcp.call_tool("inspect_model", {"job_id": rows[0]["id"], "include_closeup": True,
                                                          "include_base_image": False})
            assert sum(b.type == "image" for b in close.content) == 2  # four views + close-up
            r = await c.get(f"/api/jobs/{rows[0]['id']}/render?part=everything")
            assert r.status_code == 422


@pytest.mark.anyio
async def test_mcp_status_projects_and_creation_flows(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    async with app.router.lifespan_context(app):
        # Configure a dummy image AI so geometrico and ref_to_3d_tex pass validation
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            r = await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
            assert r.status_code == 200

        status_res = await mcp.call_tool("get_status", {"auto_start": False})
        status = json.loads(status_res.content[0].text)
        assert status["ai_configured"]["image_generator"] is True

        proj_res = await mcp.call_tool("create_project", {"name": "Arcade", "target": "roblox", "visual": "jogo"})
        proj = json.loads(proj_res.content[0].text)
        assert proj["settings"]["target"] == "roblox"

        upd_res = await mcp.call_tool("update_project", {"project": "Arc", "visual": "geometrico", "rig": False})
        upd = json.loads(upd_res.content[0].text)
        assert upd["settings"]["look"] == "geometrico"
        assert upd["settings"]["paint"] == "faces"

        # Organic visual without references requires text_only=True
        with pytest.raises(Exception, match="reference_images"):
            await mcp.call_tool("create_model", {"prompt": "forest golem", "visual": "jogo", "project": proj["id"]})

        # Geometric visual works directly from prompt alone (generates hard-surface ref + paints each face)
        geo_res = await mcp.call_tool(
            "create_model",
            {"prompt": "retro arcade cabinet", "visual": "geometrico", "project": proj["id"], "wait": False},
        )
        geo_payload = json.loads(geo_res.content[0].text)
        assert geo_payload["still_running"] is True
        assert geo_payload["job"]["pipeline"] == "geo_to_3d_tex"
        assert h.store.get(geo_payload["job"]["id"])["params"].get("sheet_paint") is True

        # Wait for it via wait_job
        waited = await mcp.call_tool("wait_job", {"job_id": geo_payload["job"]["id"], "timeout_s": 30})
        waited_summary = json.loads(waited.content[0].text)
        assert waited_summary["status"] == "done"

        # Explicit ai_back=True / sheet_paint=False are preserved cleanly on geometrico
        geo_custom = json.loads(
            (
                await mcp.call_tool(
                    "create_model",
                    {
                        "prompt": "retro clock",
                        "visual": "geometrico",
                        "ai_back": True,
                        "sheet_paint": False,
                        "project": proj["id"],
                        "wait": False,
                    },
                )
            ).content[0].text
        )
        geo_params = h.store.get(geo_custom["job"]["id"])["params"]
        assert geo_params.get("ai_back") is True and geo_params.get("sheet_paint") is False

        # Reference image + prompt flow
        ref_file = tmp_path / "golem.png"
        ref_file.write_bytes(png_bytes(False))
        ref_res = await mcp.call_tool(
            "create_model",
            {
                "prompt": "mossy stone golem",
                "reference_images": [str(ref_file)],
                "visual": "jogo",
                "project": proj["id"],
                "wait": True,
                "wait_timeout_s": 30,
            },
        )
        ref_summary = json.loads(ref_res.content[0].text)
        assert ref_summary["status"] == "done"
        assert ref_summary["pipeline"] == "ref_to_3d_tex"
        assert any(block.type == "image" for block in ref_res.content)

        # Direct .glb mesh on a geometrico project clears paint/texture cleanly
        mesh_file = tmp_path / "box.glb"
        mesh_file.write_bytes(b"glTF-dummy")
        mesh_res = await mcp.call_tool(
            "create_model",
            {
                "reference_images": [str(mesh_file)],
                "direct": True,
                "project": proj["id"],
                "wait": False,
            },
        )
        mesh_payload = json.loads(mesh_res.content[0].text)
        assert mesh_payload["job"]["pipeline"] == "mesh_postprocess"


@pytest.mark.anyio
async def test_mcp_inspect_returns_annotated_images_and_direct_actions_work(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
        proj = json.loads((await mcp.call_tool("create_project", {"name": "Test", "target": "free"})).content[0].text)
        ref_file = tmp_path / "hero.png"
        ref_file.write_bytes(_rgb_png())
        created = await mcp.call_tool(
            "create_model",
            {
                "reference_images": [str(ref_file)],
                "direct": True,
                "project": proj["id"],
                "wait": True,
                "wait_timeout_s": 30,
            },
        )
        job_id = json.loads(created.content[0].text)["id"]

        # Seed cached render, body_map, poses, and model file on disk so inspect_model & export_model work without Blender
        jdir = h.queue.job_dir(job_id)
        model_file = jdir / "model.glb"
        model_file.write_bytes(b"glTF-binary-content")
        (jdir / "render").mkdir(parents=True, exist_ok=True)
        (jdir / "render" / "views.png").write_bytes(_rgb_png((10, 20, 30), (512, 128)))
        (jdir / "body_map.png").write_bytes(_rgb_png((80, 80, 80), (200, 200)))
        (jdir / "poses.png").write_bytes(_rgb_png((90, 90, 90), (512, 128)))
        job = h.store.get(job_id)
        res = dict(job.get("result") or {})
        res["model_url"] = f"/files/{job_id}/model.glb"
        res["maps"] = {"albedo": f"/files/{job_id}/albedo.png"}
        res["rig_views"] = {"body_map": f"/files/{job_id}/body_map.png", "poses": f"/files/{job_id}/poses.png"}
        h.store.update(job_id, result=res)

        save_dir = tmp_path / "inspected"
        inspected = await mcp.call_tool("inspect_model", {"job_id": job_id, "save_dir": str(save_dir)})
        info = json.loads(inspected.content[0].text)
        img_blocks = [b for b in inspected.content if b.type == "image"]
        assert len(img_blocks) == 4  # render_3d + base image + body_map + poses
        assert len(info["saved_images"]) == 4
        assert (save_dir / "body_map_grid.png").is_file()

        # Direct structured actions
        cleaned = json.loads((await mcp.call_tool("clean_model", {"job_id": job_id, "wait": False})).content[0].text)
        assert cleaned["job"]["pipeline"] == "clean_existing"

        retex = json.loads(
            (await mcp.call_tool("retexture_model", {"job_id": job_id, "description": "shiny armor", "wait": False})).content[0].text
        )
        assert retex["job"]["pipeline"] == "texture_existing"

        edited = json.loads(
            (await mcp.call_tool("edit_model_image", {"job_id": job_id, "instruction": "add horns", "wait": False})).content[0].text
        )
        assert edited["job"]["pipeline"] == "edit_to_3d_tex"

        rigged = json.loads(
            (await mcp.call_tool("rig_model", {"job_id": job_id, "rig_type": "bird", "ai_rig": False, "wait": False})).content[0].text
        )
        assert rigged["job"]["pipeline"] == "rig_existing"
        assert h.store.get(rigged["job"]["id"])["params"].get("ai_rig") is False

        status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
        assert "vision" in status["ai_configured"] and "saved_providers" in status["ai_configured"]

        reproc = json.loads(
            (await mcp.call_tool("reprocess_model", {"job_id": job_id, "target_tris": 5000, "flat": True, "wait": False})).content[0].text
        )
        assert reproc["job"]["pipeline"] == "reprocess_tex_existing"

        # Export & delete guard
        out_glb = tmp_path / "out" / "hero.glb"
        exported = json.loads(
            (await mcp.call_tool("export_model", {"job_id": job_id, "output_path": str(out_glb), "fmt": "glb"})).content[0].text
        )
        assert Path(exported["path"]).read_bytes() == b"glTF-binary-content"

        # Fast job inspection, rename, storage check, retry, and project lifecycle
        meta = json.loads((await mcp.call_tool("get_model", {"job_id": job_id})).content[0].text)
        assert meta["id"] == job_id and "params" in meta and "stages" in meta

        renamed = json.loads((await mcp.call_tool("rename_model", {"job_id": job_id, "title": "Hero v2"})).content[0].text)
        assert renamed["title"] == "Hero v2"

        storage = json.loads((await mcp.call_tool("manage_storage", {"clean_cache": False})).content[0].text)
        assert "cache_bytes" in storage

        proj_info = json.loads((await mcp.call_tool("get_project", {"project": proj["id"]})).content[0].text)
        assert proj_info["id"] == proj["id"] and len(proj_info["recent_models"]) >= 1

        with pytest.raises(Exception, match="confirm=True"):
            await mcp.call_tool("delete_model", {"job_id": job_id})
        deleted = json.loads((await mcp.call_tool("delete_model", {"job_id": job_id, "confirm": True})).content[0].text)
        assert deleted["deleted"] == job_id

        # Cancel & retry a queued job, then delete an idle project
        queued_job_id = reproc["job"]["id"]
        cancelled = json.loads((await mcp.call_tool("cancel_job", {"job_id": queued_job_id})).content[0].text)
        assert cancelled["status"] in ("cancelled", "running", "done")
        if cancelled["status"] == "cancelled":
            retried = json.loads(
                (await mcp.call_tool("retry_job", {"job_id": queued_job_id, "wait": False})).content[0].text
            )
            assert retried["job"]["id"] == queued_job_id

        idle_proj = json.loads((await mcp.call_tool("create_project", {"name": "ToDelete", "target": "free"})).content[0].text)
        with pytest.raises(Exception, match="confirm=True"):
            await mcp.call_tool("delete_project", {"project": idle_proj["id"]})
        del_proj = json.loads(
            (await mcp.call_tool("delete_project", {"project": idle_proj["id"], "confirm": True})).content[0].text
        )
        assert del_proj["deleted"] == idle_proj["id"]


def _load_cli():
    cli_path = Path(__file__).resolve().parents[2] / "cli" / "3de.py"
    spec = importlib.util.spec_from_file_location("cli_3de", cli_path)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    sys.modules["cli_3de"] = cli
    spec.loader.exec_module(cli)
    return cli


def test_cli_picture_as_is_variations_and_skill_install(monkeypatch, capsys, tmp_path):
    cli = _load_cli()
    assert cli.code_fingerprint() == code_fingerprint()  # `3de status` compares it with the running server's

    # the skill is installed with this folder's path, and a different earlier copy is kept
    skill = tmp_path / "3dengine" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("old skill", encoding="utf-8")
    assert cli.main(["install-skill", "--dir", str(tmp_path)]) == 0
    text = skill.read_text(encoding="utf-8")
    assert "create_model(image=" in text and str(cli.ROOT) in text and "<pasta-do-3dengine>" not in text
    assert [f.read_text(encoding="utf-8") for f in skill.parent.glob("*.bak")] == ["old skill"]
    for name in ("3dengine-rigging", "3dengine-workbench", "3dengine-animation", "3dengine-texture", "3dengine-retopo"):
        installed = (tmp_path / name / "SKILL.md").read_text(encoding="utf-8")
        assert installed.startswith("---")
        assert "](../3dengine/SKILL.md)" in installed
    assert "](../3dengine-texture/SKILL.md)" in text
    assert "](../3dengine-retopo/SKILL.md)" in text

    # a picture used as it is never becomes a paid redraw because the project is "geometrico"
    sent: list[bytes] = []

    def fake_api(method: str, path: str, payload: dict | None = None, timeout: float = 120):
        if path == "/api/projects":
            return [{"id": "p1", "name": "Hard", "updated_at": 1, "settings": {"paint": "faces", "ai_back": True, "texture_size": 1024}}]
        if method == "POST":
            sent.append(json.dumps(payload).encode())
            return {"id": f"v{len(sent)}", "status": "queued"}
        return {"id": path.rsplit("/", 1)[-1], "status": "done", "params": {"seed": 7}, "result": {}}

    def fake_request(method: str, path: str, body: bytes | None = None, ctype: str | None = None, timeout: float = 120):
        sent.append(body or b"")
        return json.dumps({"id": "j1", "status": "queued"}).encode(), {}

    monkeypatch.setattr(cli, "api", fake_api)
    monkeypatch.setattr(cli, "request", fake_request)
    monkeypatch.setattr(cli, "download", lambda url, dest, timeout=600: dest)
    picture = tmp_path / "hero.png"
    picture.write_bytes(_rgb_png())
    assert cli.main(["create", str(picture)]) == 0
    assert b'name="paint"' not in sent[-1] and b'name="ai_back"\r\n\r\nfalse' in sent[-1]
    assert cli.main(["create", str(picture), "--visual", "geometrico"]) == 2

    sent.clear()
    capsys.readouterr()
    assert cli.main(["variation", "j1", "--count", "2", "--no-rig", "--wait"]) == 0
    assert [json.loads(b) for b in sent] == [{"rig": False}] * 2
    assert "A  v1" in capsys.readouterr().out
    assert cli.main(["compare", "v1", "v2", "--out", str(tmp_path / "cmp")]) == 0


def test_cli_direct_actions_and_mcp_config(monkeypatch, capsys, tmp_path):
    cli = _load_cli()

    # mcp-config prints valid JSON pointing to 3de-mcp.cmd
    assert cli.main(["mcp-config"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["mcpServers"]["3dengine"]["command"].endswith("3de-mcp.cmd")

    # Mock API calls for project-update, geometrico without --text-only, and direct action commands
    calls: list[tuple[str, str, dict | None]] = []

    def fake_api(method: str, path: str, payload: dict | None = None, timeout: float = 120):
        calls.append((method, path, payload))
        if path == "/api/projects":
            return [{"id": "p1", "name": "Props", "updated_at": 1, "settings": {"target": "roblox"}}]
        if path == "/api/projects/p1" and method == "PATCH":
            return {"id": "p1", "name": "Props", "settings": {"target": "roblox", "look": "geometrico"}}
        return {"id": "j2", "status": "queued", "pipeline": "clean_existing"}

    def fake_request(method: str, path: str, body: bytes | None = None, ctype: str | None = None, timeout: float = 120):
        calls.append((method, path, {"ctype": ctype}))
        return json.dumps({"id": "j3", "status": "queued", "pipeline": "geo_to_3d_tex"}).encode(), {}

    monkeypatch.setattr(cli, "api", fake_api)
    monkeypatch.setattr(cli, "request", fake_request)

    assert cli.main(["project-update", "Props", "--visual", "geometrico", "--no-rig"]) == 0
    assert calls[-1] == ("PATCH", "/api/projects/p1", {"settings": {"look": "geometrico", "rig": False}})

    assert cli.main(["create", "--visual", "geometrico", "--prompt", "arcade cabinet"]) == 0
    assert any(m == "POST" and p == "/api/jobs" for m, p, _ in calls)

    assert cli.main(["clean", "j1", "--box", "0.1,0.1,0.3,0.3"]) == 0
    assert calls[-1] == ("POST", "/api/jobs/j1/actions/clean", {"box": [0.1, 0.1, 0.3, 0.3]})

    assert cli.main(["stylize", "j1", "psx", "--pixels", "96", "--dither"]) == 0
    assert calls[-1] == ("POST", "/api/jobs/j1/actions/stylize", {"preset": "psx", "pixels": 96, "dither": True})


@pytest.mark.anyio
async def test_pose_redraws_a_picture_only_when_asked_and_warns_about_arms_at_the_sides(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    from app.jobs_api import REPOSE_PROMPT
    from app.mcp_server import pose_warnings

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
            await mcp.call_tool("create_project", {"name": "Pose", "target": "free"})
            picture = tmp_path / "knight.png"
            picture.write_bytes(_rgb_png())

            # a picture as it is stays as it is, also when the arms are never looked at
            kept = await mcp.call_tool("create_model", {"image": str(picture), "kind": "character",
                                                        "wait": True, "wait_timeout_s": 30})
            job = h.store.get(json.loads(kept.content[0].text)["id"])
            assert not job["pipeline"].startswith("ref_") and "pose" not in job["params"]

            # pose="tpose": the same picture is redrawn (paid) with the fixed "same character" prompt
            made = await mcp.call_tool("create_model", {"image": str(picture), "kind": "character",
                                                        "pose": "tpose", "wait": True, "wait_timeout_s": 30})
            job = h.store.get(json.loads(made.content[0].text)["id"])
            assert job["pipeline"].startswith("ref_") and job["params"]["pose"] == "tpose"
            assert job["params"]["prompt"] == REPOSE_PROMPT and job["params"]["refs"]
            assert job["title"] == "knight"  # not the long automatic prompt
            assert "paid" in made.content[-1].text and "tpose" in made.content[-1].text

            # keep never redraws; the pose does not apply to your own views or a mesh
            kept = await mcp.call_tool("create_model", {"image": str(picture), "pose": "keep",
                                                        "wait": True, "wait_timeout_s": 30})
            job = h.store.get(json.loads(kept.content[0].text)["id"])
            assert not job["pipeline"].startswith("ref_") and job["params"]["pose"] == "keep"
            with pytest.raises(Exception, match="pose"):
                await mcp.call_tool("create_model", {"views": [str(picture), str(picture)], "pose": "tpose"})
            mesh = tmp_path / "x.glb"
            mesh.write_bytes(b"glTF")
            with pytest.raises(Exception, match="pose"):
                await mcp.call_tool("create_model", {"image": str(mesh), "pose": "tpose"})
            r = await c.post("/api/jobs", files={"file": ("a.png", _rgb_png())}, data={"pose": "sideways"})
            assert r.status_code == 422

    assert pose_warnings({"arms": "t_pose"}) == [] and pose_warnings({"arms": "a_pose"}) == []
    assert "tpose" in pose_warnings({"arms": "arms_down"})[0] and "PAID" in pose_warnings({"arms": "arms_down"})[0]
    assert pose_warnings({"arms": "unknown"}) and pose_warnings({"arms": "arms_up"})
    from app.mcp_server import _summarize_job

    done = {"id": "j", "status": "done", "result": {"metrics": {"body_pose": {"arms": "arms_down"}}}, "params": {}}
    assert _summarize_job(done)["warnings"] and _summarize_job(done)["body_pose"]["arms"] == "arms_down"


_RIG_METRICS = {
    "rig_type": "humanoid", "detected": True, "height": 2.0, "bones": 16, "poses": ["Idle", "Walk", "Wave", "Jump"],
    "body_map": {"x0": -1.0, "x1": 1.0, "z0": 0.0, "z1": 2.0}, "side_map": {"y0": -0.5, "y1": 0.5, "z0": 0.0, "z1": 2.0},
    "body_pose": {"arms": "t_pose", "arm_angle_deg": {"L": 90, "R": 90}},
    "rig_quality": {"stretch_max": 9.0, "torn_pct": 6.0, "bleed_pct": 0.0, "worst_clip": "Cheer", "ok": False},
    # the left arm is far shorter than the right one: the measurement was fooled
    "joints": {"neck": [0, 0, 1.6], "head_top": [0, 0, 2.0], "shoulderL": [0.2, 0, 1.5], "elbowL": [0.3, 0, 1.5],
               "wristL": [0.4, 0, 1.5], "handL": [0.45, 0, 1.5], "shoulderR": [-0.2, 0, 1.5], "elbowR": [-0.6, 0, 1.5],
               "wristR": [-0.9, 0, 1.5], "handR": [-0.95, 0, 1.5]},
}


@pytest.mark.anyio
async def test_the_agent_can_judge_a_skeleton_and_correct_joints_for_free(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
            await mcp.call_tool("create_project", {"name": "Rig", "target": "free"})
            picture = tmp_path / "hero.png"
            picture.write_bytes(_rgb_png())
            made = await mcp.call_tool("create_model", {"reference_images": [str(picture)], "direct": True,
                                                        "wait": True, "wait_timeout_s": 30})
            job_id = json.loads(made.content[0].text)["id"]
            jdir = h.queue.job_dir(job_id)

            # no skeleton yet: a clear answer, not a crash
            assert (await c.get(f"/api/jobs/{job_id}/rig")).status_code == 409
            with pytest.raises(Exception, match="skeleton|esqueleto|rig"):
                await mcp.call_tool("inspect_rig", {"job_id": job_id})

            (jdir / "body_map.png").write_bytes(_rgb_png((80, 80, 80), (200, 200)))
            (jdir / "poses.png").write_bytes(_rgb_png((90, 90, 90), (512, 128)))
            res = dict(h.store.get(job_id).get("result") or {})
            res["metrics"] = dict(_RIG_METRICS)
            res["rig_views"] = {"body_map": f"/files/{job_id}/body_map.png", "poses": f"/files/{job_id}/poses.png"}
            h.store.update(job_id, result=res)

            rep = (await c.get(f"/api/jobs/{job_id}/rig")).json()
            assert rep["joints"]["neck"] == {"u": 0.5, "uy": 0.5, "v": 0.2}  # the coordinates guidance takes back
            assert rep["joints"]["shoulderL"]["u"] == 0.6
            assert any("arms were measured" in f["what"] for f in rep["findings"])  # the shield-like short arm
            assert any("Skin deforms" in f["what"] for f in rep["findings"])
            png = (await c.get(rep["skeleton_url"])).content
            assert png.startswith(b"\x89PNG")

            seen = await mcp.call_tool("inspect_rig", {"job_id": job_id})
            assert json.loads(seen.content[0].text)["joints"]["neck"]["v"] == 0.2
            assert len([b for b in seen.content if b.type == "image"]) == 2  # skeleton + poses

            # the finished job's summary already carries the findings
            from app.mcp_server import _summarize_job
            assert _summarize_job(h.store.get(job_id))["rig_findings"]

            # the agent's own reading: validated, kept for the next rig, and no paid vision call
            bad = await c.post(f"/api/jobs/{job_id}/actions/rig", json={"guidance": {"joints": {"elbowL": {"u": 1.7, "v": 0.4}}}})
            assert bad.status_code == 422
            assert (await c.post(f"/api/jobs/{job_id}/actions/rig", json={"guidance": {"rig_type": "dragon"}})).status_code == 422
            good = {"joints": {"elbowL": {"u": 0.8, "v": 0.4}}, "extra_regions": [{"box": [0.1, 0.1, 0.4, 0.3], "follow": "Head"}]}
            fixed = await mcp.call_tool("rig_model", {"job_id": job_id, "guidance": good, "wait": False})
            new_job = h.store.get(json.loads(fixed.content[0].text)["job"]["id"])
            assert new_job["params"]["guidance"]["joints"]["elbowL"] == {"u": 0.8, "v": 0.4}
            assert new_job["params"]["guidance"]["extra_regions"][0]["follow"] == "Head"
            cleared = await mcp.call_tool("rig_model", {"job_id": job_id, "guidance": {}, "wait": False})
            assert not h.store.get(json.loads(cleared.content[0].text)["job"]["id"])["params"].get("guidance")


def test_engine_advice_points_at_pixal3d_only_where_it_would_have_been_better():
    from app.core.pixal3d import advice_for_job

    def job(engine_worker, preset, seen=None, **params):
        return {"status": "done", "params": {"preset": preset, "texture": True, **params},
                "result": {"stages": [{"worker": engine_worker}], "metrics": {} if seen is None else {"texture_seen": seen}}}

    assert advice_for_job(job("pixal3d_gen", "character")) is None  # already made by it
    assert "character" in advice_for_job(job("shape_hy3d", "character"))["why"]
    smeared = advice_for_job(job("shape_hy3d", "object", seen=0.55))
    assert smeared and "55%" in smeared["why"] and "regenerate_model" in smeared["how"] and "get_status" in smeared["how"]
    assert advice_for_job(job("shape_hy3d", "object", seen=0.7)) is None
    assert advice_for_job(job("shape_hy3d", "object")) is None
    assert advice_for_job(job("shape_hy3d", "object", seen=0.3, paint="faces")) is None  # painted face by face, not smeared
    assert advice_for_job({**job("shape_hy3d", "character"), "status": "running"}) is None


def test_view_requests_are_checked_before_blender_starts():
    from app.view_spec import normalize

    four = normalize({})  # the default: a turntable of 4
    assert [v["yaw"] for v in four["views"]] == [0, 90, 180, 270] and four["cols"] == 4
    assert len(normalize({"preset": "turntable8"})["views"]) == 8

    # a clip preset spreads its frames over one cycle of that clip (names match by prefix)
    walk = normalize({"preset": "clip", "clip": "walk", "frames": 4, "yaw": 35}, {"Walk": (1, 33), "Idle": (1, 60)})
    assert [v["frame"] for v in walk["views"]] == [1, 9, 17, 25] and {v["yaw"] for v in walk["views"]} == {35.0}
    assert all(v["clip"] == "walk" for v in walk["views"])

    # the agent's own cameras take the default shading and pose of the request
    mixed = normalize({"views": [{"yaw": 90}, {"yaw": 0, "shading": "clay"}], "shading": "weights", "bone": "Head",
                       "pose": {"LeftUpperArm": [0, 0, 80]}})
    assert [v["shading"] for v in mixed["views"]] == ["weights", "clay"]
    assert mixed["views"][0]["pose"]["LeftUpperArm"] == [0.0, 0.0, 80.0]

    for bad, why in (
        ({"shading": "weights"}, "bone"),
        ({"preset": "weights"}, "bone"),
        ({"preset": "clip"}, "clip"),
        ({"preset": "clip", "clip": "Moonwalk"}, "desconhecida"),  # only when the model's clips are known
        ({"views": [{"yaw": 0, "boo": 1}]}, "desconhecidos"),
        ({"views": [{"box": [0.5, 0.5, 0.5, 0.9]}]}, "pequena"),
        ({"views": [{"pose": {"Head": [1, 2]}}]}, "rx, ry, rz"),
        ({"views": [{"elev": 120}]}, "elev"),
        ({"views": [{}] * 17}, "16"),
        ({"preset": "spin"}, "preset"),
    ):
        with pytest.raises(ValueError, match=why):
            normalize(bad, {"Walk": (1, 33)})


@pytest.mark.anyio
async def test_the_viewer_endpoint_rejects_a_bad_request_and_the_skills_are_served(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await mcp.call_tool("create_project", {"name": "View", "target": "free"})
            picture = tmp_path / "hero.png"
            picture.write_bytes(_rgb_png())
            made = await mcp.call_tool("create_model", {"reference_images": [str(picture)], "direct": True,
                                                        "wait": True, "wait_timeout_s": 30})
            job_id = json.loads(made.content[0].text)["id"]
            model = h.queue.job_dir(job_id) / "model.glb"
            model.write_bytes(b"glTF")
            res = dict(h.store.get(job_id).get("result") or {})
            res["model_url"] = f"/files/{job_id}/model.glb"
            h.store.update(job_id, result=res)
            r = await c.post(f"/api/jobs/{job_id}/view", json={"shading": "weights"})
            assert r.status_code == 422 and "bone" in r.json()["detail"]
            with pytest.raises(Exception, match="not finished|bone|422"):
                await mcp.call_tool("view_model", {"job_id": job_id, "shading": "weights"})

    # the playbooks reach harnesses without skills: as a tool and as resources
    listing = (await mcp.call_tool("read_skill", {})).content[0].text
    for name in ("3dengine", "3dengine-rigging", "3dengine-workbench", "3dengine-animation", "3dengine-texture"):
        assert f"- {name}:" in listing
        assert f"3dengine://skill/{name}" in {str(r.uri) for r in await mcp.list_resources()}
    rigging = (await mcp.call_tool("read_skill", {"name": "3dengine-rigging"})).content[0].text
    assert "guidance" in rigging and "shoulderL" in rigging and rigging.startswith("---")
    with pytest.raises(Exception, match="No skill named"):
        await mcp.call_tool("read_skill", {"name": "nope"})


def test_rig_findings_read_what_a_program_can_see_and_stay_quiet_on_a_good_rig():
    from app.rig_report import rig_findings

    good = {**_RIG_METRICS, "rig_quality": {"ok": True, "stretch_max": 1.2, "torn_pct": 0.1, "bleed_pct": 0.0}}
    good["joints"] = {**good["joints"], "elbowL": [0.6, 0, 1.5], "wristL": [0.9, 0, 1.5], "handL": [0.95, 0, 1.5]}
    assert rig_findings(good) == []
    assert rig_findings({**good, "detected": False})[0]["severity"] == "high"
    down = rig_findings({**good, "body_pose": {"arms": "arms_down"}})
    assert "tpose" in down[0]["fix"] and "guidance" in down[0]["fix"]
    raised = {**good, "joints": {**good["joints"], "handL": [0.45, 0, 2.2]}}
    assert any("above the head" in f["what"] for f in rig_findings(raised))
