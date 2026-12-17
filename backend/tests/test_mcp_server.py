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
async def test_mcp_picture_as_is_variations_and_comparison(mcp_env):
    mcp, h, app, tmp_path = mcp_env
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
            await c.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-test-1234"}})
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            assert status["warnings"] == []
            running = h.code
            h.code = "an-older-server"
            status = json.loads((await mcp.call_tool("get_status", {"auto_start": False})).content[0].text)
            assert "restart" in status["warnings"][0]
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
