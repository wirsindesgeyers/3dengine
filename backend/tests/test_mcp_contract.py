"""Automated parity & documentation contract tests between the FastAPI backend, MCP server, CLI, and docs.

If a new route, derived job action, visual look, export format, or creation parameter is added to the
backend, this test fails until `backend/app/mcp_server.py`, `cli/3de.py`, and `docs/MCP.md` are updated
(or the route/parameter is explicitly recorded here as UI-only/internal).
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import get_args

import pytest
from fastapi.routing import APIRoute, APIWebSocketRoute

from app import jobs_api, projects
from app import mcp_server as mcpmod
from app.core import pixal3d
from app.main import Harness, create_app
from test_queue_api import TEST_PIPELINES, dummy_spec

ROOT = Path(__file__).resolve().parents[2]

# Every /api/* route exposed by FastAPI must appear in one of these two dicts.
MCP_COVERED_ROUTES: dict[tuple[str, str], tuple[str, ...]] = {
    ("GET", "/api/system"): ("get_status",),
    ("GET", "/api/setup"): ("get_status",),
    ("GET", "/api/update"): ("get_status",),
    ("GET", "/api/settings"): ("get_status",),
    ("GET", "/api/storage"): ("manage_storage",),
    ("POST", "/api/storage/clean"): ("manage_storage",),
    ("GET", "/api/projects"): ("list_projects",),
    ("GET", "/api/projects/{pid}"): ("get_project",),
    ("GET", "/api/projects/{pid}/audit"): ("audit_pack",),
    ("POST", "/api/projects/{pid}/batch"): ("create_batch",),
    ("POST", "/api/projects/{pid}/export-pack"): ("export_pack",),
    ("POST", "/api/projects"): ("create_project",),
    ("PATCH", "/api/projects/{pid}"): ("update_project",),
    ("DELETE", "/api/projects/{pid}"): ("delete_project",),
    ("GET", "/api/jobs"): ("list_models",),
    ("GET", "/api/jobs/{job_id}"): ("get_model", "wait_job", "inspect_model", "rename_model", "delete_model"),
    ("POST", "/api/jobs"): ("create_model",),
    ("POST", "/api/jobs/{job_id}/cancel"): ("cancel_job",),
    ("POST", "/api/jobs/{job_id}/retry"): ("retry_job",),
    ("DELETE", "/api/jobs/{job_id}"): ("delete_model",),
    ("POST", "/api/jobs/{job_id}/actions/{action}"): (
        "clean_model",
        "retexture_model",
        "edit_model_image",
        "rig_model",
        "stylize_model",
        "reprocess_model",
        "retopo_model",
        "regenerate_model",
    ),
    ("GET", "/api/jobs/{job_id}/render"): ("inspect_model", "create_model", "wait_job"),
    ("GET", "/api/jobs/{job_id}/verify"): ("verify_asset",),
    ("GET", "/api/diff"): ("diff_models",),
    ("POST", "/api/jobs/{job_id}/compose-animation"): ("compose_animation",),
    ("GET", "/api/jobs/{job_id}/icon"): ("render_icon",),
    ("POST", "/api/jobs/{job_id}/retarget"): ("import_animation",),
    ("POST", "/api/jobs/{job_id}/view"): ("view_model",),
    ("GET", "/api/jobs/{job_id}/rig"): ("inspect_rig",),
    ("GET", "/api/jobs/{job_id}/rig/skeleton"): ("inspect_rig",),
    ("GET", "/api/jobs/{job_id}/export/{fmt}"): ("export_model",),
    ("PATCH", "/api/threads/{thread}"): ("rename_model",),
    ("DELETE", "/api/threads/{thread}"): ("delete_model",),
}

INTENTIONALLY_EXCLUDED_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/api/pipelines"): "Exposed as MCP resource 3dengine://guide/pipelines rather than a tool.",
    ("WS", "/api/events"): "Web UI live WebSocket stream; MCP polls /api/jobs/{id} with progress reporting.",
    ("POST", "/api/jobs/{job_id}/thumb"): "Web UI 3D canvas thumbnail upload.",
    ("POST", "/api/jobs/{job_id}/chat"): "Natural-language UI chat fallback; MCP calls /actions/{action} directly.",
    ("POST", "/api/projects/{pid}/chat"): "Natural-language UI chat fallback; MCP calls create_model/update_project directly.",
    ("GET", "/api/chats/{thread}"): "Web UI conversation history.",
    ("PUT", "/api/settings"): "Writes user API keys/paths; kept in UI settings for secret safety.",
    ("POST", "/api/settings/test"): "Interactive UI button to test API keys.",
    ("GET", "/api/settings/models"): "Interactive UI helper to populate saved-provider model picker.",
    ("PUT", "/api/setup"): "First-run setup pack selection wizard in UI/CLI (`3de setup`).",
    ("POST", "/api/setup/download"): "Interactive multi-GB weight download wizard in UI/CLI (`3de setup --download`).",
    ("POST", "/api/setup/download/cancel"): "Cancels UI/CLI model pack download.",
    ("POST", "/api/update/apply"): "Restarts the server to update the app itself: never something an agent should trigger.",
}

# Every action supported inside jobs_api.derive() must be covered by an MCP tool and a CLI subcommand.
MCP_ACTION_TOOLS: dict[str, str] = {
    "rig": "rig_model",
    "texture": "retexture_model",
    "retexture": "retexture_model",
    "variation": "regenerate_model",
    "quality": "regenerate_model",
    "reprocess": "reprocess_model",
    "retopo": "retopo_model",
    "stylize": "stylize_model",
    "clean": "clean_model",
    "edit_image": "edit_model_image",
}

CLI_ACTION_COMMANDS: dict[str, str] = {
    "rig": "rig",
    "texture": "retexture",
    "retexture": "retexture",
    "variation": "variation",
    "quality": "quality",
    "reprocess": "reprocess",
    "retopo": "retopo",
    "stylize": "stylize",
    "clean": "clean",
    "edit_image": "edit",
}

# Mapping from POST /api/jobs FastAPI parameter -> MCP `create_model` parameter.
CREATE_JOB_PARAM_TO_MCP: dict[str, str] = {
    "file": "reference_images",
    "refs": "reference_images",
    "views": "views",
    "view_labels": "views",
    "turnaround": "turnaround",
    "engine": "engine",
    "pose": "pose",
    "prompt": "prompt",
    "preset": "kind",
    "focus_box": "focus_box",
    "octree_resolution": "detail",
    "target_tris": "target_tris",
    "remove_bg": "remove_bg",
    "seed": "seed",
    "candidates": "candidates",
    "height_m": "height_m",
    "flat": "flat",
    "texture": "no_texture",
    "texture_size": "texture_size",
    "rig": "rig",
    "rig_type": "rig_type",
    "ai_rig": "ai_rig",
    "ai_back": "ai_back",
    "sheet_paint": "sheet_paint",
    "silhouette_refine": "silhouette_refine",
    "style": "style",
    "batch": "batch",
    "title": "title",
    "project_id": "project",
    "texture_style": "texture_style",
    "paint": "visual",
    "metallic_max": "metallic_max",
    "face_closeup": "face_closeup",
    "symmetry_x": "symmetry_x",
    "patch_box": "patch_box",
    "style_from": "style_from",
    "style_strength": "style_strength",
}

EXCLUDED_CREATE_JOB_PARAMS: dict[str, str] = {
    "guide": "Automatically derived in `create_model` from `reference_images` and `direct`.",
    "description": "Automatically populated from `prompt` when `direct=True` or `guide=True`.",
    "note": "Automatically stamped as '(via MCP ...)' by `create_model`.",
    "delight": "Internal lighting normalization flag managed by pipeline/pack defaults.",
    "reference_strength": "Tuned on `retexture_model(strength=...)` when adjusting projection strength.",
    "reference_colors": "Tuned on `retexture_model(colors=...)` when adjusting color fidelity.",
}


def _load_cli():
    cli_path = ROOT / "cli" / "3de.py"
    spec = importlib.util.spec_from_file_location("cli_3de_contract", cli_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cli_3de_contract"] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_derive_actions() -> set[str]:
    tree = ast.parse(Path(jobs_api.__file__).read_text(encoding="utf-8"))
    found: set[str] = set()

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node.name != "derive":
                return self.generic_visit(node)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Name) and sub.left.id == "action":
                    for comp in sub.comparators:
                        if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                            found.add(comp.value)
                        elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                            for elt in comp.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    found.add(elt.value)

    Visitor().visit(tree)
    return found


@pytest.fixture
def app_and_mcp(tmp_path):
    h = Harness(
        db_path=tmp_path / "db.sqlite",
        jobs_dir=tmp_path / "jobs",
        storage_dir=tmp_path,
        pipelines=TEST_PIPELINES,
        resolve_spec=dummy_spec,
    )
    app = create_app(h, serve_frontend=False)
    mcp = mcpmod.create_mcp_server(base_url="http://testserver", auto_start=False, storage_dir=tmp_path)
    return app, mcp


@pytest.mark.anyio
async def test_every_backend_api_route_is_covered_or_explicitly_excluded(app_and_mcp):
    app, mcp = app_and_mcp
    tool_names = {t.name for t in await mcp.list_tools()}

    discovered: set[tuple[str, str]] = set()
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            for m in route.methods - {"HEAD", "OPTIONS"}:
                discovered.add((m, route.path))
        elif isinstance(route, APIWebSocketRoute) and route.path.startswith("/api/"):
            discovered.add(("WS", route.path))

    accounted = set(MCP_COVERED_ROUTES) | set(INTENTIONALLY_EXCLUDED_ROUTES)
    unmapped = sorted(discovered - accounted)
    assert not unmapped, (
        f"Unmapped backend API route(s): {unmapped}. "
        "Expose them in backend/app/mcp_server.py (+ cli/3de.py + docs/MCP.md) "
        "or document why they are excluded in test_mcp_contract.py."
    )
    stale = sorted(accounted - discovered)
    assert not stale, f"Stale route(s) in contract registry no longer exist in FastAPI: {stale}"

    for route_key, required_tools in MCP_COVERED_ROUTES.items():
        missing = [t for t in required_tools if t not in tool_names]
        assert not missing, f"Route {route_key} references missing MCP tool(s): {missing}"


@pytest.mark.anyio
async def test_every_derive_action_is_exposed_in_mcp_and_cli(app_and_mcp):
    _, mcp = app_and_mcp
    tool_names = {t.name for t in await mcp.list_tools()}
    actions = _extract_derive_actions()
    assert actions, "Failed to extract actions from jobs_api.derive()"

    missing_mcp = sorted(actions - set(MCP_ACTION_TOOLS))
    assert not missing_mcp, (
        f"New derive() action(s) missing in MCP: {missing_mcp}. "
        "Add direct MCP tool(s) in backend/app/mcp_server.py and register in MCP_ACTION_TOOLS."
    )
    for act, tool_name in MCP_ACTION_TOOLS.items():
        assert tool_name in tool_names, f"Action '{act}' mapped to missing MCP tool '{tool_name}'"

    cli = _load_cli()
    cli_source = Path(cli.__file__).read_text(encoding="utf-8")
    missing_cli = sorted(actions - set(CLI_ACTION_COMMANDS))
    assert not missing_cli, f"New derive() action(s) missing in CLI: {missing_cli}"
    for act, cmd in CLI_ACTION_COMMANDS.items():
        assert f'add("{cmd}"' in cli_source, f"Action '{act}' mapped to missing CLI subcommand '{cmd}'"


def test_backend_mcp_and_cli_domain_enums_are_in_sync():
    cli = _load_cli()
    assert set(get_args(mcpmod.VisualName)) == set(projects.LOOKS) == set(cli.LOOKS)
    assert set(get_args(mcpmod.TargetName)) == set(projects.TARGETS) == set(cli.TARGETS)
    assert set(get_args(mcpmod.KindName)) == {k for k in projects.KINDS if k} == set(cli.KINDS)
    assert set(get_args(mcpmod.TextureStyleName)) == {s or "none" for s in projects.TEXTURE_STYLES} == set(cli.TEX_STYLES)
    assert set(get_args(mcpmod.ExportFormatName)) == set(jobs_api.EXPORT_FORMATS) == set(cli.FORMATS)
    assert set(get_args(mcpmod.RigTypeName)) == set(jobs_api.RIG_TYPES) == set(cli.RIG_TYPES)
    assert set(get_args(mcpmod.EngineName)) == set(pixal3d.ENGINES) == set(cli.ENGINES)
    assert mcpmod.DETAIL_RESOLUTIONS == cli.DETAIL


@pytest.mark.anyio
async def test_create_job_form_params_are_accounted_for_in_mcp(app_and_mcp):
    app, mcp = app_and_mcp
    create_route = next(
        r for r in app.routes if isinstance(r, APIRoute) and r.path == "/api/jobs" and "POST" in r.methods
    )
    form_params = set(inspect.signature(create_route.endpoint).parameters)
    accounted = set(CREATE_JOB_PARAM_TO_MCP) | set(EXCLUDED_CREATE_JOB_PARAMS)

    unmapped = sorted(form_params - accounted)
    assert not unmapped, (
        f"Unmapped POST /api/jobs parameter(s): {unmapped}. "
        "Add them to create_model in mcp_server.py or document in EXCLUDED_CREATE_JOB_PARAMS."
    )
    stale = sorted(accounted - form_params)
    assert not stale, f"Stale POST /api/jobs parameter(s) in contract registry: {stale}"

    create_tool = next(t for t in await mcp.list_tools() if t.name == "create_model")
    props = set((create_tool.input_schema or {}).get("properties") or {})
    for api_param, mcp_param in CREATE_JOB_PARAM_TO_MCP.items():
        assert mcp_param in props, f"POST /api/jobs '{api_param}' mapped to missing create_model arg '{mcp_param}'"


@pytest.mark.anyio
async def test_all_mcp_tools_resources_prompts_and_docs_are_documented(app_and_mcp):
    _, mcp = app_and_mcp
    docs_text = (ROOT / "docs" / "MCP.md").read_text(encoding="utf-8")

    tools = await mcp.list_tools()
    for tool in tools:
        assert tool.description and len(tool.description.strip()) >= 40, (
            f"MCP tool '{tool.name}' needs a clear description (>= 40 chars)"
        )
        props = (tool.input_schema or {}).get("properties") or {}
        for pname, schema in props.items():
            desc = (schema or {}).get("description") or ""
            assert len(desc.strip()) >= 12, (
                f"MCP tool '{tool.name}' parameter '{pname}' must declare Field(description=...) (>= 12 chars)"
            )
        assert f"`{tool.name}`" in docs_text, f"MCP tool '{tool.name}' is missing from docs/MCP.md"

    for res in await mcp.list_resources():
        assert res.description and len(res.description.strip()) >= 20
        assert str(res.uri) in docs_text, f"MCP resource '{res.uri}' is missing from docs/MCP.md"

    for pr in await mcp.list_prompts():
        assert pr.description and len(pr.description.strip()) >= 20
        assert f"`{pr.name}`" in docs_text, f"MCP prompt '{pr.name}' is missing from docs/MCP.md"


def test_server_instructions_fit_within_limit():
    length = len(mcpmod.SERVER_INSTRUCTIONS)
    assert length <= mcpmod.INSTRUCTIONS_LIMIT, (
        f"SERVER_INSTRUCTIONS is {length} chars (limit {mcpmod.INSTRUCTIONS_LIMIT}); trim it so MCP clients don't truncate it."
    )


def test_skill_markdown_links_and_mcp_uris_resolve():
    import re

    skill_files = {"3dengine": ROOT / "cli" / "SKILL.md"}
    for f in sorted((ROOT / "cli" / "skills").glob("*/SKILL.md")):
        skill_files[f.parent.name] = f

    link_rx = re.compile(r"\]\(([^)]+SKILL\.md)\)")
    uri_rx = re.compile(r"3dengine://skill/([a-z0-9-]+)")
    for name, path in skill_files.items():
        text = path.read_text(encoding="utf-8")
        for rel in link_rx.findall(text):
            target = (path.parent / rel).resolve()
            assert target.is_file(), f"Broken skill link in {name} ({path}): {rel} -> {target}"
        for skill_id in uri_rx.findall(text):
            assert skill_id in skill_files, f"Unknown MCP skill URI in {name}: 3dengine://skill/{skill_id}"
