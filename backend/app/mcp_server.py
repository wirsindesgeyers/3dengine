"""MCP server for the local 3dengine studio.

Exposes the FastAPI orchestrator (http://127.0.0.1:8000 by default) over the
Model Context Protocol (stdio or streamable-http), returning native ImageContent
for 3D renders, reference pictures, and rig body maps so any MCP-capable AI
can create, inspect, refine, rig, stylize, and export game-ready 3D assets.

Run via:
    3de-mcp.cmd
    uv run --quiet --no-sync --project backend python -m app.mcp_server
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import mimetypes
import os
import re
import subprocess
import sys
import time
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

import httpx
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from PIL import Image as PILImage
from PIL import ImageDraw
from pydantic import Field

from . import chat as chatmod
from . import rig_report
from .config import IMAGE_EXTS, MESH_EXTS, REPO_ROOT, STORAGE_DIR, code_fingerprint
from .core import pixal3d
from .core.pipeline import PIPELINES
from .jobs_api import EXPORT_FORMATS
from .projects import LOOKS, TARGETS, create_params

log = logging.getLogger("3dengine.mcp")

DEFAULT_URL = os.environ.get("ENGINE3D_URL", "http://127.0.0.1:8000").rstrip("/")
UA = "3dengine-mcp/1.0"
DETAIL_RESOLUTIONS = {"normal": 256, "medio": 320, "alto": 380}
MAX_FETCH_MB = 25
MAX_IMAGE_SIDE = 1536
POSE_NAMES = {
    4: ("waving", "jumping", "running", "attack"),
    6: ("waving", "arms_up", "jumping", "crouching", "running", "attack"),
}

VisualName = Literal["realista", "jogo", "psx", "lowpoly", "geometrico", "pixel", "forma"]
TargetName = Literal["roblox", "godot", "unity", "unreal", "print3d", "free"]
KindName = Literal["character", "creature", "object", "lowpoly", "roblox", "print3d"]
DetailName = Literal["normal", "medio", "alto"]
TextureStyleName = Literal["none", "psx", "pixel", "lowres"]
RemoveBgMode = Literal["auto", "always", "never"]
RigTypeName = Literal["auto", "humanoid", "bird", "quadruped", "serpent", "floating", "winged_humanoid", "arachnid"]
_BOOT_CODE = code_fingerprint()  # what this MCP process loaded: a later `git pull` makes it differ
EngineName = Literal["auto", "hunyuan", "pixal3d"]
PoseName = Literal["auto", "tpose", "apose", "keep"]
ExportFormatName = Literal["glb", "roblox", "godot", "fbx_lod", "unreal", "fbx", "obj", "gltf", "stl", "ply", "usdz"]

# MCP clients cut long server instructions (Claude Code at 4096 characters): keep this under
# INSTRUCTIONS_LIMIT, most important first. Details belong in tool and parameter descriptions.
INSTRUCTIONS_LIMIT = 4000
SERVER_INSTRUCTIONS = """3dengine turns a picture or description into a game-ready 3D model on the user's GPU (live in the web app).
Playbooks (follow links): call `read_skill` or read `3dengine://skill/3dengine` (+ `3dengine-texture`, `3dengine-retopo`, `3dengine-rigging`, `3dengine-animation`, `3dengine-workbench`, `3dengine-game-pack`).

1. FIRST call `get_status`. Report any `warnings` (stale code, missing PBR weights, updates).

2. CREATE (`create_model`, or `create_batch` for consistent text-to-3D kits up to 30 items):
A) Picture as-is (path/URL): `create_model(image=...)` (free, background removed locally).
B) Multiple angles of SAME object: `views=[...]` (free).
C) Free 4-panel turnaround on hybrid PBR: `create_model(image=..., turnaround=...)`.
D) Redraw (other pose, mix refs) or text only: `reference_images` + `prompt` (PAID; ask first).
No path for an attached picture? Ask for it; never replace it with text.

3. PARAMETERS (save project defaults + persistent `rules` via `create_project`/`update_project`):
- `kind`: `character`/`creature` (living) or `object`. `rig_type`: `auto|humanoid|bird|quadruped|serpent|floating|winged_humanoid|arachnid`.
- `rig=True` only for standing bodies with arms clear of torso (T-pose best). Arms touching torso tear shoulders: warn and offer `pose='tpose'` (PAID; ask first).
- `visual`: `jogo` (default, 10k, 1K), `realista` (20k, 2K), `psx`/`pixel`/`lowpoly`, `forma` (print3d), `geometrico` (boxy props/text; PAID).
- `engine`: leave unset (`auto`) = hybrid Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR (360° ORM+AO). `pixal3d` only if sculpted 3D back is needed.
- Free PBR tuning: `metallic_max=0.25` (organic creatures), `symmetry_x=True`, `face_closeup=True`, `style_from=<anchor_job_id>` + `style_strength` (OKLab palette DNA, zero LoRA).

4. QUALITY LOOP (always close the loop):
- Run `verify_asset(job_id, target)` (deterministic QA across scale, PBR, topology, rig/feet, sockets + `project_rules` + `suggested_calls`) AND check `inspect_model`/`view_model` (front, side, back).
- Fix targeted issues: `clean_model` (floaters), `retexture_model` (back/ORM), `retopo_model` (quads), `regenerate_model(count=3, rig=False)` (bad shape), `stylize_model` (retro), `reprocess_model` (polycount).
- Skeleton/motion: `inspect_rig` (3 views + 0..1 grid) -> `rig_model(guidance=..., regions=..., anim_intensity=...)` -> `view_model(preset='clip', clip='Walk')` / `shading='weights'`.
- Custom motion (free): `compose_animation(job_id, name, keyframes)` (keyframe recipe -> NLA + 6-frame strip) or `import_animation` (`.bvh`/Mixamo `.fbx`).
- After ANY fix, call `diff_models(before_job_id, after_job_id)` to verify quantitative deltas + side-by-side sheet.

5. COST & DELIVERY:
- Free: shape, PBR, turnaround, `style_from`, retopo, rig, `compose_animation`, `import_animation`, clean, style, reprocess, `verify_asset`, `diff_models`, `audit_pack`, `render_icon`. Paid: new/edited images, `pose='tpose'`, `geometrico`, `ai_back`, `create_batch`, optional vision AI (`ai_rig=False` skips).
- One GPU job at a time (~1-3 min hybrid PBR; 3-8 min Pixal3D). On `still_running: true` call `wait_job`. On failure check `get_model` -> `retry_job`.
- Deliver: `export_model(job_id, output_path, fmt=..., clips=[...])` or full project `audit_pack` -> `export_pack(project, output_dir, with_icons=True)` (`manifest.json` + RGBA icons).
- Delete/cancel only when the user explicitly asks."""


_VIEW_PREFIX_RX = re.compile(
    r"^(front|frente|frontal|back|costas|tr[aá]s|traseir[ao]|rear|right|direit[ao]|"
    r"left|esquerd[ao]|top|topo|cima|bottom|baixo|base|threequarter|34|3_4|3-4|iso)[:=](.+)$",
    re.I,
)


def _split_view_spec(spec: str) -> tuple[str | None, str]:
    """Split optional `side:path` prefix without mistaking Windows drive letters (`C:\\...`) for a label."""
    m = _VIEW_PREFIX_RX.match(spec.strip())
    return (m.group(1).lower(), m.group(2).strip()) if m else (None, spec.strip())


def _safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "arquivo"


def _sniff_image_ext(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return None


def _to_png_bytes(raw: bytes, *, max_side: int = MAX_IMAGE_SIDE) -> bytes:
    """Normalize any supported image bytes into a size-capped PNG for MCP ImageContent."""
    with PILImage.open(io.BytesIO(raw)) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = PILImage.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        else:
            rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, "PNG")
        return buf.getvalue()


def _annotate_body_map(raw: bytes) -> bytes:
    """Overlay a 0..1 coordinate grid on the rig body map so AIs can specify exact boxes."""
    with PILImage.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        d = ImageDraw.Draw(rgb)
        w, hgt = rgb.size
        for k in range(1, 10):
            x, y = k * w / 10, k * hgt / 10
            d.line([(x, 0), (x, hgt)], fill=(255, 200, 60), width=1)
            d.line([(0, y), (w, y)], fill=(255, 200, 60), width=1)
            d.text((x + 3, 3), f"{k / 10:.1f}", fill=(255, 220, 120))
            d.text((3, y + 3), f"{k / 10:.1f}", fill=(255, 220, 120))
        buf = io.BytesIO()
        rgb.save(buf, "PNG")
        return buf.getvalue()


def _annotate_poses(raw: bytes, pose_names: tuple[str, ...] | list[str] | None = None) -> tuple[bytes, tuple[str, ...]]:
    with PILImage.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        d = ImageDraw.Draw(rgb)
        count = round(rgb.size[0] / max(rgb.size[1], 1))
        names = tuple(pose_names) if pose_names else POSE_NAMES.get(count, POSE_NAMES[4])
        for k, name in enumerate(names):
            d.text((k * rgb.size[1] + 8, 8), name, fill=(255, 255, 255))
        buf = io.BytesIO()
        rgb.save(buf, "PNG")
        return buf.getvalue(), names


def _progress_text(job: dict[str, Any]) -> str:
    p = job.get("progress") or {}
    if job.get("status") != "running" or not p:
        return str(job.get("status") or "unknown")
    msg = f" — {p['msg']}" if p.get("msg") else ""
    label = p.get("stage_label") or p.get("label") or ""
    idx = int(p.get("stage_index") or 0) + 1
    total = p.get("stage_count") or "?"
    pct = round(p.get("overall") or 0)
    return f"{pct}% · stage {idx}/{total} {label}{msg}".strip()


def _paid_ai(job: dict[str, Any]) -> list[str]:
    """What this job asked an external (paid) AI for, read from what the stages report."""
    spent: list[str] = []
    for s in (job.get("result") or {}).get("stages") or []:
        worker, data = s.get("worker"), s.get("data") or {}
        if worker == "ai_image" and s.get("outcome", "ok") == "ok":
            spent.append("image AI: drew or edited the base picture")
        elif worker == "texture_faces" and data.get("ai_calls"):
            spent.append(f"image AI: {data['ai_calls']} call(s) painting sides")
        elif worker == "texture_hy3d" and (data.get("reference") or {}).get("back"):
            spent.append("image AI: drew the back view")
        elif worker == "rig_blender" and (data.get("vision_calls") or data.get("vision_rig")):
            spent.append("vision AI: refined the skeleton")
    return spent


def pose_warnings(pose: dict[str, Any]) -> list[str]:
    """What an agent must tell the user about the pose a rigged humanoid came in (`body_pose` of the skeleton)."""
    arms = pose.get("arms")
    if arms == "arms_down":
        return ["The arms hang against the body: when they lift, skin from the chest follows them (a 'tent' at the "
                "shoulder). Tell the user. Clean fix: create it again with pose='tpose' (the image AI redraws the same "
                "character in a T-pose, then it becomes 3D: PAID, ask first) or from a picture with the arms apart."]
    if arms == "unknown":
        return ["The arms were not found, so the skeleton uses standard proportions and may not fit. Check the pose "
                "strip; a picture with the arms held out (pose='tpose') rigs reliably."]
    if arms == "arms_up":
        return ["The arms are raised in the picture; the clips assume arms at the sides or out. Prefer pose='tpose'."]
    return []


def _summarize_job(job: dict[str, Any]) -> dict[str, Any]:
    res = job.get("result") or {}
    metrics = res.get("metrics") or {}
    params = job.get("params") or {}
    status = job.get("status")
    out: dict[str, Any] = {
        "id": job.get("id"),
        "title": job.get("title") or job.get("input_name") or "",
        "status": status,
        "progress": _progress_text(job),
        "pipeline": job.get("pipeline"),
        "project_id": job.get("project_id"),
        "thread_id": params.get("thread") or job.get("id"),
        "parent_job": params.get("parent_job") or params.get("source_job"),
        "visual_paint": params.get("paint") or "multiview",
        "engine": params.get("engine") or "hunyuan",
    }
    if job.get("error"):
        out["error"] = job["error"]
    if _paid_ai(job):
        out["paid_ai"] = _paid_ai(job)
    if metrics:
        out["metrics"] = metrics
    advice = pixal3d.advice_for_job(job)
    if advice:
        out["engine_advice"] = advice
    if isinstance(metrics.get("shape_selection"), dict):
        sel = metrics["shape_selection"]
        out["shape_selection"] = {
            "candidates": sel.get("candidates"),
            "selected_seed": sel.get("selected_seed"),
            "selected_model": sel.get("selected_model"),
            "models_tested": sel.get("models_tested"),
            "best_score": sel.get("best_score"),
            "silhouette_iou": sel.get("silhouette_iou"),
            "consensus_chamfer": sel.get("consensus_chamfer"),
            "debris_share": sel.get("debris_share"),
            "thin_share": sel.get("thin_share"),
            "watertight": sel.get("watertight"),
        }
    if metrics.get("user_views"):
        out["user_views"] = metrics["user_views"]
    if isinstance(metrics.get("silhouette"), dict):
        sil = metrics["silhouette"]
        out["silhouette_refine"] = {
            "applied": sil.get("applied"),
            "iou_before": sil.get("iou_before"),
            "iou_after": sil.get("iou_after"),
            "iou_gain": sil.get("iou_gain"),
            "azim": sil.get("azim"),
            "elev": sil.get("elev"),
        }
    if res.get("fidelity") is not None:
        out["fidelity"] = res["fidelity"]
    pbr_stage = next((s.get("data") or {} for s in res.get("stages") or [] if s.get("worker") == "texture_pbr"), None)
    if pbr_stage:
        out["pbr"] = {
            k: pbr_stage[k]
            for k in ("backend", "resolution", "tokens", "ao_mean", "metallic_mean", "roughness_mean", "vram_peak_mb", "total_s")
            if k in pbr_stage
        }
    retopo_stage = next((s.get("data") or {} for s in res.get("stages") or [] if s.get("worker") == "retopo_blender"), None)
    if retopo_stage:
        out["retopo"] = {
            k: retopo_stage[k]
            for k in ("engine", "quads", "tris", "quad_pct", "non_manifold_edges", "ao_mean")
            if k in retopo_stage
        }
    if metrics.get("rig_type"):
        out["rig_type"] = metrics["rig_type"]
    if isinstance(metrics.get("rig_quality"), dict):
        out["rig_quality"] = metrics["rig_quality"]
    if isinstance(metrics.get("body_pose"), dict):
        out["body_pose"] = metrics["body_pose"]
        if warns := pose_warnings(metrics["body_pose"]):
            out["warnings"] = warns
    if status == "done" and metrics.get("joints"):
        if metrics.get("guided"):
            out["rig_guided"] = True
        if found := rig_report.rig_findings(metrics):
            out["rig_findings"] = found
            out["rig_next"] = "Look at the skeleton with inspect_rig(job_id); correct joints with rig_model(guidance=...)."
    if res.get("model_url"):
        out["model_url"] = res["model_url"]
    if status == "done":
        out["next_steps"] = (
            "Compare every view with the base image and say what is wrong. Made-up parts: regenerate_model(count=3, "
            "rig=False). Other fixes: clean_model, rig_model, stylize_model, reprocess_model. Then export_model."
        )
    elif status in ("failed", "cancelled"):
        out["next_steps"] = (
            "Call get_model(job_id) to inspect stage details, then retry_job(job_id) or recreate with adjusted inputs."
        )
    elif status in ("running", "queued"):
        out["next_steps"] = f"Call wait_job(job_id='{job.get('id')}') to follow GPU progress and retrieve renders."
    return out


class BackendClient:
    """Thin async HTTP adapter to the 3dengine FastAPI server with optional auto-start."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        auto_start: bool = True,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        storage_dir: Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auto_start = auto_start
        self._client_factory = client_factory
        self.storage_dir = storage_dir or STORAGE_DIR

    @asynccontextmanager
    async def session(self, timeout: float = 120.0):
        if self._client_factory is not None:
            client = self._client_factory()
            async with client:
                yield client
            return
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"User-Agent": UA, "Accept": "application/json"},
        ) as client:
            yield client

    async def ensure_running(self, client: httpx.AsyncClient) -> None:
        try:
            r = await client.get("/api/system", timeout=3.0)
            if r.status_code < 500:
                return
        except httpx.HTTPError:
            pass
        if not self.auto_start or self._client_factory is not None:
            raise ToolError(
                f"3dengine server is not reachable at {self.base_url}. "
                "Start it with `3de up` or `start.ps1`."
            )
        log.info("3dengine server not responding at %s; starting uvicorn in background", self.base_url)
        log_path = self.storage_dir / "server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        port = str(urllib.parse.urlparse(self.base_url).port or 8000)
        backend_py = REPO_ROOT / "backend" / ".venv" / "Scripts" / "python.exe"
        if backend_py.is_file():
            cmd = [
                str(backend_py),
                "-m",
                "uvicorn",
                "app.main:create_app",
                "--factory",
                "--app-dir",
                "backend",
                "--host",
                "127.0.0.1",
                "--port",
                port,
            ]
        else:
            cmd = [
                "uv",
                "run",
                "--project",
                "backend",
                "uvicorn",
                "app.main:create_app",
                "--factory",
                "--app-dir",
                "backend",
                "--host",
                "127.0.0.1",
                "--port",
                port,
            ]
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0
        with open(log_path, "ab") as f:
            subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
                start_new_session=os.name != "nt",
            )
        for _ in range(60):
            await asyncio.sleep(1.0)
            try:
                r = await client.get("/api/system", timeout=3.0)
                if r.status_code < 500:
                    return
            except httpx.HTTPError:
                pass
        raise ToolError(f"3dengine server did not start within 60s. Check {log_path}.")

    async def json_req(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 120.0,
        ensure_up: bool = True,
    ) -> Any:
        async with self.session(timeout=timeout) as client:
            if ensure_up:
                await self.ensure_running(client)
            try:
                r = await client.request(method, path, json=json_body, timeout=timeout)
            except httpx.HTTPError as e:
                raise ToolError(f"Failed talking to 3dengine at {self.base_url}: {e}") from None
        self._raise_for_api(r)
        return r.json() if r.content else None

    async def multipart_req(
        self,
        path: str,
        data: dict[str, Any],
        files: list[tuple[str, tuple[str, bytes, str]]],
        *,
        timeout: float = 300.0,
    ) -> Any:
        form: dict[str, str] = {}
        for k, v in data.items():
            if v is None or v == "":
                continue
            form[k] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        async with self.session(timeout=timeout) as client:
            await self.ensure_running(client)
            try:
                r = await client.post(path, data=form, files=files, timeout=timeout)
            except httpx.HTTPError as e:
                raise ToolError(f"Failed uploading job to 3dengine: {e}") from None
        self._raise_for_api(r)
        return r.json()

    async def bytes_req(self, path: str, *, timeout: float = 240.0) -> tuple[bytes, httpx.Headers]:
        async with self.session(timeout=timeout) as client:
            await self.ensure_running(client)
            try:
                r = await client.get(path, timeout=timeout)
            except httpx.HTTPError as e:
                raise ToolError(f"Failed downloading {path}: {e}") from None
        self._raise_for_api(r)
        return r.content, r.headers

    @staticmethod
    def _raise_for_api(r: httpx.Response) -> None:
        if r.is_success:
            return
        detail: Any = None
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text[:300]
        raise ToolError(f"3dengine server returned {r.status_code}: {detail}")


async def _download_web_image(url: str) -> tuple[bytes, str, str]:
    """Download an image URL from the web, validating format and size."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ToolError(f"Only http(s) URLs are supported: {url}")
    async with httpx.AsyncClient(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (3dengine-mcp)", "Accept": "image/*"},
    ) as web:
        try:
            r = await web.get(url)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ToolError(f"Failed downloading reference image from {url}: {e}") from None
    data = r.content
    if len(data) > MAX_FETCH_MB * 1024 * 1024:
        raise ToolError(f"Image exceeds {MAX_FETCH_MB} MB limit: {url}")
    ext = _sniff_image_ext(data)
    if not ext:
        ctype = (r.headers.get("content-type") or "").split(";")[0].strip() or "unknown"
        raise ToolError(f"URL did not return a valid image (got {ctype}); pass a direct image URL")
    if ext == ".bmp":  # backend upload accepts png/jpg/webp
        data = _to_png_bytes(data, max_side=4096)
        ext = ".png"
    stem = _safe_name(Path(parsed.path).stem)[:60] or "reference"
    return data, ext, stem


def _save_unique(dest_dir: Path, stem: str, ext: str, data: bytes) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{stem}{ext}"
    n = 2
    while dest.exists():
        dest = dest_dir / f"{stem}_{n}{ext}"
        n += 1
    dest.write_bytes(data)
    return dest


async def _resolve_project(backend: BackendClient, ref: str | None) -> dict[str, Any]:
    projects = await backend.json_req("GET", "/api/projects") or []
    if not projects:
        raise ToolError("No projects exist yet. Create one first with `create_project`.")
    if not ref:
        return max(projects, key=lambda p: p.get("updated_at") or 0)
    for p in projects:
        if p["id"] == ref:
            return p
    hits = [p for p in projects if ref.lower() in (p.get("name") or "").lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(f"{p['name']} ({p['id']})" for p in (hits or projects))
    kind = "Multiple projects match" if hits else "No project matches"
    raise ToolError(f"{kind} '{ref}': {names}")


async def _collect_inspection(
    backend: BackendClient,
    job: dict[str, Any],
    *,
    include_render: bool = True,
    include_base_image: bool = True,
    include_rig_views: bool = True,
    include_refs: bool = False,
    include_closeup: bool | None = None,
    save_dir: str | None = None,
) -> list[Any]:
    """Fetch job visual artifacts and return [summary_json, label, Image, ...] blocks."""
    job_id = job["id"]
    res = job.get("result") or {}
    params = job.get("params") or {}
    out_dir = Path(save_dir).expanduser().resolve() if save_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    images: list[tuple[str, str, bytes]] = []  # (filename, caption, png_bytes)
    warnings: list[str] = []

    if include_render and job.get("status") == "done":
        try:
            raw, _ = await backend.bytes_req(f"/api/jobs/{job_id}/render", timeout=240.0)
            png = _to_png_bytes(raw)
            images.append(("render_3d_views.png", "3D Render (front | 3/4 top | right side | back)", png))
        except ToolError as e:
            warnings.append(f"3D render unavailable: {e}")

    if include_closeup is None:  # faces are a few pixels in the full views
        include_closeup = params.get("preset") in ("character", "creature") or bool((res.get("metrics") or {}).get("rig_type"))
    if include_render and include_closeup and job.get("status") == "done":
        try:
            raw, _ = await backend.bytes_req(f"/api/jobs/{job_id}/render?part=closeup", timeout=240.0)
            images.append(("render_3d_closeup.png", "Close-up of the top third (face): front | 3/4", _to_png_bytes(raw)))
        except ToolError as e:
            warnings.append(f"Close-up unavailable: {e}")

    seen_urls: set[str] = set()
    if include_base_image:
        img_url = res.get("image_url")
        if not img_url and job.get("input_name") and Path(job["input_name"]).suffix.lower() in IMAGE_EXTS:
            img_url = f"/files/{job_id}/{job['input_name']}"
        if img_url:
            clean_u = img_url.split("?")[0]
            seen_urls.add(clean_u)
            try:
                raw, _ = await backend.bytes_req(clean_u)
                images.append(("imagem_base_do_3d.png", "Base 2D image used to build the 3D model", _to_png_bytes(raw)))
            except ToolError as e:
                warnings.append(f"Base image unavailable: {e}")

    if include_rig_views:
        views = dict(res.get("rig_views") or {})
        rig_pose_names: list[str] | None = None
        for s in res.get("stages") or []:
            if s.get("worker") == "rig_blender":
                rig_pose_names = (s.get("data") or {}).get("poses") or rig_pose_names
                for a in s.get("artifacts") or []:
                    if a.get("role") and a.get("url"):
                        views[a["role"]] = a["url"]
        if views.get("body_map"):
            u = views["body_map"].split("?")[0]
            seen_urls.add(u)
            try:
                raw, _ = await backend.bytes_req(u)
                images.append((
                    "body_map_grid.png",
                    "Body map with 0..1 coordinate grid (x left->right, y top->bottom; use for rig_model/clean_model)",
                    _annotate_body_map(raw),
                ))
            except ToolError as e:
                warnings.append(f"Body map unavailable: {e}")
        if views.get("poses"):
            u = views["poses"].split("?")[0]
            seen_urls.add(u)
            try:
                raw, _ = await backend.bytes_req(u)
                annotated, names = _annotate_poses(raw, rig_pose_names)
                images.append(("rig_poses.png", f"Test animation poses: {', '.join(names)}", annotated))
            except ToolError as e:
                warnings.append(f"Pose strip unavailable: {e}")

    if include_refs:
        for k, ref in enumerate(params.get("refs") or [], 1):
            u = f"/files/{job_id}/{Path(ref).name}"
            if u in seen_urls:
                continue
            seen_urls.add(u)
            try:
                raw, _ = await backend.bytes_req(u)
                images.append((f"reference_{k}.png", f"Uploaded reference {k}", _to_png_bytes(raw)))
            except ToolError:
                pass

    saved_paths: list[dict[str, str]] = []
    if out_dir:
        for fname, caption, png in images:
            p = out_dir / fname
            p.write_bytes(png)
            saved_paths.append({"caption": caption, "path": str(p)})

    summary = _summarize_job(job)
    if warnings:
        summary["warnings"] = warnings
    if saved_paths:
        summary["saved_images"] = saved_paths
    summary["images_attached"] = [caption for _, caption, _ in images]

    blocks: list[Any] = [json.dumps(summary, ensure_ascii=False, indent=2)]
    for _, caption, png in images:
        blocks.append(caption)
        blocks.append(Image(data=png, format="png"))
    return blocks


async def _comparison_sheet(backend: BackendClient, jobs: list[dict[str, Any]]) -> list[Any]:
    """The 4-view renders of several finished models, one labelled row each (A, B, C...)."""
    rows: list[tuple[str, PILImage.Image]] = []
    table: list[dict[str, Any]] = []
    for letter, job in zip("ABCDEF", jobs):
        entry = {"row": letter, **{k: v for k, v in _summarize_job(job).items()
                                   if k in ("id", "title", "status", "engine", "paid_ai", "error")}}
        entry["seed"] = (job.get("params") or {}).get("seed")
        metrics = (job.get("result") or {}).get("metrics") or {}
        entry["tris"] = metrics.get("tris")
        if job.get("status") == "done":
            try:
                raw, _ = await backend.bytes_req(f"/api/jobs/{job['id']}/render", timeout=240.0)
                with PILImage.open(io.BytesIO(raw)) as im:
                    rows.append((f"{letter}  {job['id']}  seed {entry['seed']}", im.convert("RGB")))
            except ToolError as e:
                entry["warning"] = f"render unavailable: {e}"
        table.append(entry)
    blocks: list[Any] = [json.dumps({"models": table, "next_steps": (
        "Compare the rows view by view (back and side included: made-up parts hide there). Keep the best id; "
        "inspect_model it for a close-up, then rig_model or export_model. The others stay in the library."
    )}, ensure_ascii=False, indent=2)]
    if rows:
        label = 26
        width = max(im.width for _, im in rows)
        sheet = PILImage.new("RGB", (width, sum(im.height + label for _, im in rows)), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        y = 0
        for text, im in rows:
            draw.text((8, y + 7), text, fill=(255, 220, 120))
            sheet.paste(im, (0, y + label))
            y += im.height + label
        buf = io.BytesIO()
        sheet.save(buf, "PNG")
        blocks += ["Comparison: each row is front | 3/4 top | right side | back",
                   Image(data=_to_png_bytes(buf.getvalue(), max_side=2048), format="png")]
    return blocks


async def _report_progress(ctx: Context | None, progress: float, total: float, message: str) -> None:
    if ctx is None:
        return
    try:
        await ctx.report_progress(progress, total, message)
    except Exception:  # noqa: BLE001 - outside an active MCP session/progressToken (e.g. unit tests)
        pass


async def _wait_for_job(
    backend: BackendClient,
    job_id: str,
    *,
    timeout_s: int,
    ctx: Context | None = None,
) -> tuple[dict[str, Any], bool]:
    """Poll a job until terminal state or timeout_s; returns (job, finished)."""
    t0 = time.monotonic()
    last_msg = ""
    delay = 0.25
    while True:
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        status = job.get("status")
        if status in ("done", "failed", "cancelled"):
            await _report_progress(ctx, 100, 100, f"Job {job_id}: {status}")
            return job, True
        msg = _progress_text(job)
        if msg != last_msg:
            pct = float((job.get("progress") or {}).get("overall") or 0)
            await _report_progress(ctx, pct, 100, msg)
            last_msg = msg
        if time.monotonic() - t0 >= timeout_s:
            return job, False
        await asyncio.sleep(delay)
        delay = min(2.0, delay * 2)


async def _finish_job_response(
    backend: BackendClient,
    job: dict[str, Any],
    *,
    wait: bool,
    wait_timeout_s: int,
    include_images: bool = True,
    ctx: Context | None = None,
) -> list[Any]:
    if not wait:
        payload = {
            "still_running": True,
            "job": _summarize_job(job),
            "next_step": f"Call wait_job(job_id='{job['id']}') to monitor progress and receive the 4-view render.",
        }
        return [json.dumps(payload, ensure_ascii=False, indent=2)]

    timeout = max(5, min(int(wait_timeout_s), 1800))
    job, finished = await _wait_for_job(backend, job["id"], timeout_s=timeout, ctx=ctx)
    if not finished:
        payload = {
            "still_running": True,
            "job": _summarize_job(job),
            "next_step": f"Job is still {job.get('status')} on the GPU. Call wait_job(job_id='{job['id']}') to continue waiting.",
        }
        return [json.dumps(payload, ensure_ascii=False, indent=2)]

    if job.get("status") != "done" or not include_images:
        return [json.dumps(_summarize_job(job), ensure_ascii=False, indent=2)]

    return await _collect_inspection(backend, job)


def create_mcp_server(
    *,
    base_url: str = DEFAULT_URL,
    auto_start: bool = True,
    client_factory: Callable[[], httpx.AsyncClient] | None = None,
    storage_dir: Path | None = None,
) -> MCPServer:
    """Build and configure the 3dengine MCPServer instance."""
    backend = BackendClient(
        base_url=base_url,
        auto_start=auto_start,
        client_factory=client_factory,
        storage_dir=storage_dir,
    )

    mcp = MCPServer(
        name="3dengine",
        title="3dengine Local 3D Asset Studio",
        description="Generate, visually inspect, edit, rig, stylize, and export game-ready 3D models locally.",
        instructions=SERVER_INSTRUCTIONS,
        version="0.1.0",
    )

    RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    CREATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
    MUTATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    DELETE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)

    # ------------------------------------------------------------------ resources & prompts
    @mcp.resource(
        "3dengine://guide/workflow",
        name="Workflow & Quality Guide",
        description="How to choose visuals, plan standalone assets, use references, and inspect 3D renders.",
        mime_type="text/markdown",
    )
    def guide_workflow() -> str:
        return SERVER_INSTRUCTIONS

    @mcp.resource(
        "3dengine://guide/visuals",
        name="Visual Presets & Export Targets",
        description="Exact settings behind every visual preset, target engine, detail octree, and export format.",
        mime_type="application/json",
    )
    def guide_visuals() -> str:
        return json.dumps(
            {
                "visuals": LOOKS,
                "targets": TARGETS,
                "export_formats": {k: {"extension": v[0], "zipped": v[1]} for k, v in EXPORT_FORMATS.items()},
                "detail_octree": DETAIL_RESOLUTIONS,
                "rig_follow_targets": sorted(chatmod.FOLLOW),
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.resource(
        "3dengine://guide/pipelines",
        name="Supported 3D Pipelines",
        description="All worker stage sequences available in the 3dengine backend.",
        mime_type="application/json",
    )
    def guide_pipelines() -> str:
        return json.dumps(
            [
                {"id": p.id, "label": p.label, "stages": [{"worker": s.worker, "label": s.label} for s in p.stages]}
                for p in PIPELINES.values()
            ],
            ensure_ascii=False,
            indent=2,
        )

    @mcp.resource(
        "3dengine://guide/troubleshooting",
        name="Troubleshooting & Defect Recovery",
        description="Quick fixes for diffusion blur, floating blobs, rig stretching, timeouts, and missing services.",
        mime_type="text/markdown",
    )
    def guide_troubleshooting() -> str:
        return (
            "# Troubleshooting 3dengine Models\n\n"
            "Follow the linked specialist playbooks (`read_skill('<name>')` or `3dengine://skill/<name>`):\n"
            "- Texture / PBR / turnaround -> `3dengine-texture`\n"
            "- Quad topology / face budgets -> `3dengine-retopo`\n"
            "- Camera / clay / weights QA -> `3dengine-workbench`\n"
            "- Skeleton / joints / skinning -> `3dengine-rigging`\n"
            "- Animation clips / loops -> `3dengine-animation`\n\n"
            "Quick fixes:\n"
            "- **Part never in the picture, or fused/deformed limbs**: `regenerate_model(job_id, count=3, rig=False)`, pick, then rig.\n"
            "- **Result drifted from the user's picture**: pass `image=` (as it is, free) instead of `reference_images`.\n"
            "- **New options ignored / odd 4xx**: check `get_status` warnings (server may need restart).\n"
            "- **Blurry/melted text, decals, or panels on boxy props**: recreate with `visual='geometrico'` (paid AI).\n"
            "- **Floating debris/blobs**: `clean_model(job_id)` (or pass `box` from `body_map_grid`).\n"
            "- **Triangulated mesh needs clean quads (editing/rigging)**: `retopo_model(job_id, target_faces=4000, symmetry=...)` (keeps ORM AO/roughness/metallic).\n"
            "- **Unseen back/sides lack exact details**: pass a free 4-panel `turnaround=...` sheet (or `views=`), or paid `retexture_model(ai_back=True)`.\n"
            "- **Sculpted 3D back geometry missing (e.g. shield handle)**: explicitly try `regenerate_model(job_id, engine='pixal3d')` and `compare_models`.\n"
            "- **Dark/wet creature looks overly glossy/metallic**: check `pbr.metallic_mean` in `inspect_model`; note it to the user or tweak material on export.\n"
            "- **Joint wrong or hair/cape pulls with arms**: `inspect_rig(job_id)` + `view_model(preset='weights', bone=...)` -> `rig_model(guidance=..., regions=..., arm_lift='low')`.\n"
            "- **Too many/too few triangles**: `reprocess_model(job_id, target_tris=..., flat=...)`.\n"
            "- **Job timed out while waiting**: `wait_job(job_id)` again; GPU work continues in background.\n"
            "- **Transient job failure**: read `get_model(job_id)`, then `retry_job(job_id)`.\n"
        )

    def _skill_files() -> dict[str, Path]:
        """The skill set shipped with the app: the general `3dengine` one plus one folder per topic under cli/skills."""
        found = {"3dengine": REPO_ROOT / "cli" / "SKILL.md"}
        for f in sorted((REPO_ROOT / "cli" / "skills").glob("*/SKILL.md")):
            found[f.parent.name] = f
        return {n: f for n, f in found.items() if f.is_file()}

    def _skill_text(name: str) -> str:
        files = _skill_files()
        if name not in files:
            raise ToolError(f"No skill named {name!r}. Available: {', '.join(files)}")
        return files[name].read_text(encoding="utf-8").replace("<pasta-do-3dengine>", str(REPO_ROOT))

    def _skill_reader(skill: str) -> Callable[[], str]:
        return lambda: _skill_text(skill)

    for _skill_name in _skill_files():
        _skill_resource = _skill_reader(_skill_name)
        mcp.resource(
            f"3dengine://skill/{_skill_name}",
            name=f"Skill: {_skill_name}",
            description=f"Agent playbook `{_skill_name}` (same text as the installable Claude skill): when and how to use 3dengine for it.",
            mime_type="text/markdown",
        )(_skill_resource)

    @mcp.prompt(
        name="create_game_asset",
        title="Create a Game-Ready 3D Asset",
        description="Step-by-step guide for generating and verifying a 3D asset for Roblox, Godot, Unity, or 3D printing.",
    )
    def prompt_create_game_asset(
        description: str,
        target: TargetName = "roblox",
        is_hard_surface: bool = False,
        needs_rig: bool = False,
    ) -> str:
        visual = "geometrico" if is_hard_surface else "jogo"
        step2 = (
            'If the user gave a picture, pass it as `image`. With text only, visual="geometrico" paints each flat '
            'face sharply (paid image AI: ask first).'
            if is_hard_surface
            else 'If the user gave a picture, pass it as `image` (free, used as it is). Without one, gather 1-3 '
                 'references with `fetch_reference_image` and use `reference_images` + `prompt` (paid image AI: ask first).'
        )
        return (
            f"Create a standalone 3D game asset for {target}: {description}\n\n"
            f"Recommended workflow (playbook: `3dengine://skill/3dengine`):\n"
            f"1. Call `get_status` and `list_projects` to verify server, hybrid PBR readiness (`pbr`), and target '{target}'.\n"
            f"2. {step2} Optional free 4-panel sheet: `turnaround=...`.\n"
            f'3. Call `create_model` with `visual="{visual}"` and `rig={needs_rig}` (leave `engine` unset for hybrid PBR `auto`).\n'
            f"4. Run `verify_asset(job_id, target='{target}')` (checks scale, PBR, topology, rig, sockets & project `rules`) AND inspect renders with `inspect_model` / `view_model` (`3dengine-workbench`).\n"
            f"5. Execute `suggested_calls` as needed (`clean_model`, `retexture_model`, `retopo_model`, `inspect_rig` + `rig_model`, `compose_animation`/`import_animation`), then confirm with `diff_models(before_id, after_id)`.\n"
            f"6. Deliver with `export_model(clips=[...])` or full project `audit_pack` -> `export_pack(with_icons=True)` (`3dengine-game-pack`)."
        )

    @mcp.prompt(
        name="fix_3d_model",
        title="Inspect and Fix an Existing 3D Model",
        description="Guided visual inspection and targeted refinement workflow for a generated 3D model.",
    )
    def prompt_fix_3d_model(job_id: str, issue_description: str) -> str:
        return (
            f"Inspect and fix 3dengine model `{job_id}` for issue: {issue_description}\n\n"
            "1. Call `verify_asset(job_id)` + `inspect_model(job_id)` (and `view_model` for clay/turntable8/clips/weights; see `3dengine-workbench`).\n"
            "2. Choose the lightest targeted tool (or follow `suggested_calls` from `verify_asset`):\n"
            "   - Floating artifacts -> `clean_model`\n"
            "   - Texture/back/ORM/palette issues -> `retexture_model` (or free `turnaround=`, `style_from=`, `metallic_max=0.25`, `symmetry_x=True`, `face_closeup=True`; see `3dengine-texture`)\n"
            "   - Need clean quad mesh -> `retopo_model(target_faces=4000, symmetry=...)` (see `3dengine-retopo`)\n"
            "   - Made-up or deformed parts -> `regenerate_model(count=3, rig=False)` and `compare_models`\n"
            "   - Sculpted 3D back needed -> `regenerate_model(engine='pixal3d')` and `compare_models`\n"
            "   - Missing parts every seed gets wrong -> `edit_model_image` (paid image AI)\n"
            "   - Joint/skinning issues -> `inspect_rig` + `rig_model(guidance=..., regions=..., arm_lift='low', anim_intensity=...)` (see `3dengine-rigging`)\n"
            "   - Custom clip needed -> `compose_animation` or `import_animation` (see `3dengine-animation`)\n"
            "   - Retro PSX/pixel aesthetic -> `stylize_model`\n"
            "   - Polycount/flatness -> `reprocess_model`\n"
            "3. Call `diff_models(job_id, new_job_id)` and re-run `verify_asset(new_job_id)` to confirm measurable improvement."
        )

    # ------------------------------------------------------------------ status & projects
    @mcp.tool(annotations=RO)
    async def get_status(
        auto_start: Annotated[bool, Field(description="Start the local 3dengine server automatically if it is not running.")] = True,
    ) -> dict[str, Any]:
        """Check 3dengine server health, GPU/VRAM, AI provider availability, Blender, model pack readiness, and queue."""
        prev = backend.auto_start
        backend.auto_start = auto_start
        try:
            sys_info = await backend.json_req("GET", "/api/system")
            settings = await backend.json_req("GET", "/api/settings") or {}
            setup = await backend.json_req("GET", "/api/setup") or {}
            jobs = await backend.json_req("GET", "/api/jobs?limit=50") or []
            try:  # the GitHub check is cached on the server for 15 min; a slow network must not block the status
                update = await backend.json_req("GET", "/api/update", timeout=12.0, ensure_up=False) or {}
            except Exception:  # noqa: BLE001 - no git, no network, old server: just no update line
                update = {}
        finally:
            backend.auto_start = prev
        st = settings.get("status") or {}
        running = [_summarize_job(j) for j in jobs if j.get("status") == "running"]
        queued = [_summarize_job(j) for j in jobs if j.get("status") == "queued"]
        pack = next((p for p in setup.get("packs") or [] if p.get("id") == setup.get("pack")), None)
        warnings: list[str] = []
        pbr = st.get("pbr") or {"available": False, "backend": None, "missing": []}
        p3d = st.get("pixal3d") or {"available": False}
        if not pbr.get("available") and not p3d.get("available"):
            miss = ", ".join(pbr.get("missing") or []) or "trellis2_shape_enc, trellis2_tex"
            warnings.append(
                f"Hybrid 3D PBR texturing (TRELLIS.2-4B INT8, ~4.2 GB MIT) is not ready (missing: {miss}). "
                "Legacy multiview texturing blurs unseen sides/backs. Tell the user to download the `standard` pack "
                "weights (`trellis2_shape_enc` + `trellis2_tex`) via Setup or `python -m app.fetch_models --pack standard`."
            )
        if update.get("supported") and update.get("behind"):
            titles = "; ".join(c.get("title", "") for c in (update.get("commits") or [])[:3])
            warnings.append(
                f"3dengine has {update['behind']} new change(s) on GitHub ({titles}). Tell the user: they update with the "
                "'Atualizar' button in the app or `3de update --apply` (blocked while a model is generating"
                + (f" or while tracked files are edited: {', '.join(update.get('dirty') or [])}" if update.get("dirty") else "")
                + "). After updating, restart this agent session so the MCP server and the skills reload."
            )
        if _BOOT_CODE != code_fingerprint():
            warnings.append(
                "This MCP server process started before the code on disk changed (an update?): ask the user to restart this "
                "agent session (or reconnect the `3dengine` MCP server) so new tools and options are loaded."
            )
        if sys_info.get("code") != code_fingerprint():
            warnings.append(
                "The running 3dengine server was started from different code than what is on disk: ask the user to "
                "restart it (close the server window, then `3de up`). Until then new options may be silently ignored."
            )
        return {
            "warnings": warnings,
            "server_url": backend.base_url,
            "gpu": sys_info.get("gpu"),
            "vram_used_mb": sys_info.get("vram_used_mb"),
            "vram_total_mb": sys_info.get("vram_total_mb"),
            "ai_configured": {
                "llm": bool(st.get("llm")),
                "vision": bool(st.get("vision")),
                "image_generator": bool(st.get("image")),
                "saved_providers": [k for k, v in (settings.get("providers") or {}).items() if isinstance(v, dict) and v.get("has_key")],
                "blender": bool(st.get("blender")),
                "blender_path": st.get("blender"),
            },
            "pbr": pbr,
            "pixal3d": p3d if p3d.get("available") else {**p3d, "install": pixal3d.install_info(p3d if p3d.get("path") else None)},
            "update": {k: update.get(k) for k in ("supported", "current", "latest", "behind", "last_update") if k in update},
            "setup_ready": bool(setup.get("ready")),
            "active_pack": pack,
            "running": running,
            "queued_count": len(queued),
            "queued": queued[:5],
        }

    @mcp.tool(annotations=RO)
    async def list_projects() -> list[dict[str, Any]]:
        """List all 3dengine projects with their IDs, target engine, default visual (`look`), style, rig, and model count."""
        projects = await backend.json_req("GET", "/api/projects") or []
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "count": p.get("count", 0),
                "target": (p.get("settings") or {}).get("target"),
                "visual": (p.get("settings") or {}).get("look") or "custom",
                "settings": p.get("settings") or {},
            }
            for p in projects
        ]

    @mcp.tool(annotations=CREATE)
    async def create_project(
        name: Annotated[str, Field(description="Project name (e.g. 'Arcade Props', 'Roblox Heroes').")],
        target: Annotated[TargetName, Field(description="Target engine preset: roblox | godot | unity | unreal | print3d | free.")] = "roblox",
        visual: Annotated[VisualName | None, Field(description="Default visual look: geometrico (hard-surface props), jogo, realista, psx, lowpoly, pixel, forma.")] = None,
        style: Annotated[str | None, Field(description="Art style appended to AI image prompts in this project (e.g. 'stylized hand-painted').")] = None,
        rig: Annotated[bool | None, Field(description="Enable automatic R15-style skeleton + animations by default.")] = None,
        kind: Annotated[KindName | None, Field(description="Default model kind: character | creature | object | lowpoly | roblox | print3d.")] = None,
        texture_style: Annotated[TextureStyleName | None, Field(description="Optional retro texture post-filter: none | psx | pixel | lowres.")] = None,
        ai_back: Annotated[bool | None, Field(description="Have image AI draw the back view for multiview textures.")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Default best-of-N 3D shape candidate count for new models (1-8).")] = None,
        silhouette_refine: Annotated[bool | None, Field(description="Refine decimated mesh contours against the input image silhouette by default.")] = None,
        target_tris: Annotated[int | None, Field(ge=0, le=200000, description="Default triangle budget (0 = unlimited).")] = None,
        height_m: Annotated[float | None, Field(ge=0.01, le=1000.0, description="Default real-world height in meters.")] = None,
        engine: Annotated[EngineName | None, Field(description="Default 3D engine: auto (unified hybrid Hunyuan3D-2 + TRELLIS.2 PBR when installed, else Pixal3D for characters/creatures) | hunyuan | pixal3d (optional manual override).")] = None,
        rules: Annotated[list[str] | None, Field(max_length=20, description="Persistent project memory rules inherited by agents (e.g. ['metallic_max=0.25 for organic creatures', 'skip RangeOfMotion on export']).")] = None,
    ) -> dict[str, Any]:
        """Create a new 3dengine project with engine-appropriate defaults."""
        settings: dict[str, Any] = {"target": target}
        if visual is not None:
            settings["look"] = visual
        if style is not None:
            settings["style"] = style
        if rig is not None:
            settings["rig"] = rig
        if kind is not None:
            settings["kind"] = kind
        if texture_style is not None:
            settings["texture_style"] = "" if texture_style == "none" else texture_style
        if ai_back is not None:
            settings["ai_back"] = ai_back
        if candidates is not None:
            settings["candidates"] = candidates
        if silhouette_refine is not None:
            settings["silhouette_refine"] = silhouette_refine
        if target_tris is not None:
            settings["target_tris"] = target_tris
        if height_m is not None:
            settings["height_m"] = height_m
        if engine is not None:
            settings["engine"] = engine
        if rules is not None:
            settings["rules"] = rules
        return await backend.json_req("POST", "/api/projects", json_body={"name": name, "settings": settings})

    @mcp.tool(annotations=MUTATE)
    async def update_project(
        project: Annotated[str, Field(description="Project ID or unique partial project name.")],
        name: Annotated[str | None, Field(description="New project name.")] = None,
        target: Annotated[TargetName | None, Field(description="New target engine: roblox | godot | unity | unreal | print3d | free.")] = None,
        visual: Annotated[VisualName | None, Field(description="New default visual: geometrico | jogo | realista | psx | lowpoly | pixel | forma.")] = None,
        style: Annotated[str | None, Field(description="New art style prompt (empty string clears it).")] = None,
        rig: Annotated[bool | None, Field(description="Default auto-rig toggle.")] = None,
        kind: Annotated[KindName | None, Field(description="Default model kind.")] = None,
        texture_style: Annotated[TextureStyleName | None, Field(description="Retro texture style override.")] = None,
        ai_back: Annotated[bool | None, Field(description="Default AI back-view toggle.")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Default best-of-N 3D shape candidate count for new models (1-8).")] = None,
        silhouette_refine: Annotated[bool | None, Field(description="Default silhouette contour refinement toggle for image-based models.")] = None,
        target_tris: Annotated[int | None, Field(ge=0, le=200000, description="Default triangle budget.")] = None,
        height_m: Annotated[float | None, Field(ge=0.01, le=1000.0, description="Default height in meters.")] = None,
        engine: Annotated[EngineName | None, Field(description="Default 3D engine: auto (unified hybrid Hunyuan3D-2 + TRELLIS.2 PBR when installed) | hunyuan | pixal3d (optional manual override).")] = None,
        rules: Annotated[list[str] | None, Field(max_length=20, description="Updated list of persistent project memory rules (empty list clears them).")] = None,
    ) -> dict[str, Any]:
        """Update an existing project's name or default creation settings."""
        proj = await _resolve_project(backend, project)
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        settings: dict[str, Any] = {}
        if target is not None:
            settings["target"] = target
        if visual is not None:
            settings["look"] = visual
        if style is not None:
            settings["style"] = style
        if rig is not None:
            settings["rig"] = rig
        if kind is not None:
            settings["kind"] = kind
        if texture_style is not None:
            settings["texture_style"] = "" if texture_style == "none" else texture_style
        if ai_back is not None:
            settings["ai_back"] = ai_back
        if candidates is not None:
            settings["candidates"] = candidates
        if silhouette_refine is not None:
            settings["silhouette_refine"] = silhouette_refine
        if target_tris is not None:
            settings["target_tris"] = target_tris
        if height_m is not None:
            settings["height_m"] = height_m
        if engine is not None:
            settings["engine"] = engine
        if rules is not None:
            settings["rules"] = rules
        if settings:
            body["settings"] = settings
        if not body:
            raise ToolError("Provide at least one field to update.")
        return await backend.json_req("PATCH", f"/api/projects/{proj['id']}", json_body=body)

    @mcp.tool(annotations=RO)
    async def get_project(
        project: Annotated[str, Field(description="Project ID or unique partial project name.")],
        include_models: Annotated[bool, Field(description="Include the latest models inside this project.")] = True,
    ) -> dict[str, Any]:
        """Read full settings and recent models for a single 3dengine project."""
        proj = await _resolve_project(backend, project)
        full = await backend.json_req("GET", f"/api/projects/{proj['id']}")
        if include_models:
            jobs = await backend.json_req("GET", f"/api/jobs?limit=30&project={urllib.parse.quote(proj['id'])}") or []
            full["recent_models"] = [_summarize_job(j) for j in jobs]
        return full

    @mcp.tool(annotations=DELETE)
    async def delete_project(
        project: Annotated[str, Field(description="Project ID or unique partial project name to permanently delete.")],
        confirm: Annotated[bool, Field(description="Must be True to confirm deleting the project and all its models.")] = False,
    ) -> dict[str, Any]:
        """Permanently delete a project and all models inside it (requires `confirm=True`)."""
        if not confirm:
            raise ToolError("Permanent deletion blocked: pass `confirm=True` only when the user explicitly asked to delete.")
        proj = await _resolve_project(backend, project)
        return await backend.json_req("DELETE", f"/api/projects/{proj['id']}")

    @mcp.tool(annotations=MUTATE)
    async def manage_storage(
        clean_cache: Annotated[bool, Field(description="Delete rebuildable export/render/look caches to free disk space.")] = False,
    ) -> dict[str, Any]:
        """Check disk usage for models, creations, and caches; optionally clear rebuildable caches."""
        if clean_cache:
            return await backend.json_req("POST", "/api/storage/clean")
        return await backend.json_req("GET", "/api/storage")

    # ------------------------------------------------------------------ references & creation
    @mcp.tool(annotations=RO, structured_output=False)
    async def fetch_reference_image(
        url: Annotated[str, Field(description="Direct http(s) URL of an image (PNG, JPEG, WebP, or BMP).")],
        save_dir: Annotated[str | None, Field(description="Optional local folder to save into (defaults to storage/inspiracao).")] = None,
    ) -> list[Any]:
        """Download a web reference image locally and return it inline so you can inspect it before calling `create_model`."""
        data, ext, stem = await _download_web_image(url)
        dest_dir = Path(save_dir).expanduser().resolve() if save_dir else (backend.storage_dir / "inspiracao")
        saved = _save_unique(dest_dir, stem, ext, data)
        png = _to_png_bytes(data, max_side=1024)
        return [
            json.dumps({"path": str(saved), "bytes": len(data)}, ensure_ascii=False),
            f"Reference image saved at {saved}",
            Image(data=png, format="png"),
        ]

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def create_model(
        image: Annotated[str | None, Field(description="THE picture of the thing to model: local path or http(s) URL (or a .glb/.obj/.stl/.fbx mesh). Modelled as it is: background removed locally, nothing redrawn, free. Use this whenever the user hands you the picture they want.")] = None,
        prompt: Annotated[str | None, Field(description="Clear description of the single object/character to create, and how to use the reference_images.")] = None,
        reference_images: Annotated[list[str] | None, Field(description="PAID route: up to 4 pictures an image AI uses to DRAW A NEW picture following `prompt`; that drawing becomes the model. For the picture as it is, use `image` instead.")] = None,
        views: Annotated[list[str] | dict[str, str] | None, Field(description="Multi-view mode (2-16 photos/renders of the same object from different angles, or a dict mapping `front`/`right`/`back`/`left`/`top`/`threequarter` to paths/URLs, or `'front:path'` items). Uses user PNGs directly for shape (2mini vs 2mv) and face textures with zero image-AI calls.")] = None,
        turnaround: Annotated[str | None, Field(description="Optional zero-cost 4-panel turnaround sheet (local path or URL) projected over the hybrid PBR volume (right/back/left) without forcing geometrico mode or paid API calls.")] = None,
        visual: Annotated[VisualName | None, Field(description="Preset controlling mesh + texture pipeline: `geometrico` (HARD-SURFACE: flat planes + crisp per-face AI painting, NO diffusion blur), `jogo` (10k tris, 1K), `realista` (20k tris, 2K), `psx`, `lowpoly`, `pixel`, `forma` (untextured).")] = None,
        project: Annotated[str | None, Field(description="Project ID or unique partial name (defaults to the most recently used project).")] = None,
        title: Annotated[str | None, Field(description="Short display name for the model in the library.")] = None,
        direct: Annotated[bool, Field(description="Older spelling of `image`: use the single entry of `reference_images` as it is.")] = False,
        text_only: Annotated[bool, Field(description="Explicitly allow text-only creation without reference images (not required when `visual='geometrico'`).")] = False,
        kind: Annotated[KindName | None, Field(description="Model category: character | creature | object | lowpoly | roblox | print3d. Use 'character' or 'creature' with `rig=True`.")] = None,
        rig: Annotated[bool | None, Field(description="Generate an automatic skeleton + animations (humanoid R15, bird/chicken, or quadruped).")] = None,
        rig_type: Annotated[RigTypeName | None, Field(description="Skeleton archetype when `rig=True`: auto (detects humanoid/bird/quadruped/serpent), humanoid, bird, quadruped, or serpent (limbless: snakes, worms, eels).")] = None,
        ai_rig: Annotated[bool | None, Field(description="Use the configured Vision AI layer when `rig=True` to refine skeleton type, joints, wings, and accessories (default True).")] = None,
        detail: Annotated[DetailName | None, Field(description="3D shape octree resolution: normal (256, fast), medio (320), alto (380, fine details).")] = None,
        target_tris: Annotated[int | None, Field(ge=0, le=500000, description="Triangle count override (0 = keep dense mesh).")] = None,
        flat: Annotated[bool | None, Field(description="Override planar/flat-shaded geometry mode.")] = None,
        height_m: Annotated[float | None, Field(ge=0.01, le=1000.0, description="Real-world height in meters.")] = None,
        ai_back: Annotated[bool | None, Field(description="Have image AI draw the unseen sides (back view for multiview; in `geometrico`, generates the turnaround sheet).")] = None,
        sheet_paint: Annotated[bool | None, Field(description="In `geometrico`, draw one turnaround sheet and project its panels directly onto straight sides instead of 6 separate calls (default True).")] = None,
        silhouette_refine: Annotated[bool | None, Field(description="Refine decimated mesh silhouette contours toward the input image in the fitted camera plane (default True for image inputs).")] = None,
        style: Annotated[str | None, Field(description="Override the project's art style prompt for this creation.")] = None,
        focus_box: Annotated[list[float] | None, Field(min_length=4, max_length=4, description="Normalized [x0, y0, x1, y1] (0..1) region on the image to prioritize during projection (e.g. face/logo).")] = None,
        texture_style: Annotated[TextureStyleName | None, Field(description="Retro texture filter: none | psx | pixel | lowres.")] = None,
        no_texture: Annotated[bool, Field(description="Generate untextured shape geometry only.")] = False,
        texture_size: Annotated[Literal[1024, 2048] | None, Field(description="Override texture resolution (1024 or 2048).")] = None,
        metallic_max: Annotated[float | None, Field(ge=0.0, le=1.0, description="Optional cap on PBR metallic channel (0..1, e.g. 0.25 for dark/wet organic creatures that look overly metallic).")] = None,
        face_closeup: Annotated[bool | None, Field(description="Reinforce front photo projection on the upper head/face region for sharper eyes on characters/creatures.")] = None,
        symmetry_x: Annotated[bool | None, Field(description="Blend soft left/right X-axis texture symmetry over the PBR result.")] = None,
        patch_box: Annotated[list[float] | None, Field(min_length=4, max_length=4, description="Optional normalized [x0, y0, x1, y1] (0..1) region to reproject selectively instead of the whole front view.")] = None,
        style_from: Annotated[str | None, Field(description="Optional finished anchor job ID whose OKLab color palette & contrast will be matched automatically (Style DNA, free, zero LoRA).")] = None,
        style_strength: Annotated[float | None, Field(ge=0.0, le=1.0, description="Blend strength (0..1) for `style_from` OKLab Style DNA matching (default 0.75).")] = None,
        remove_bg: Annotated[RemoveBgMode | None, Field(description="Background removal mode: auto | always | never (for cutouts).")] = None,
        seed: Annotated[int | None, Field(ge=0, description="Deterministic random seed for shape/texture generation.")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Best-of-N 3D shape seeds to generate and rank by consensus, silhouette IoU, and defect checks (1-8; default 3 in `geometrico`, 1 otherwise).")] = None,
        batch: Annotated[bool, Field(description="Queue at lower batch priority so interactive edits jump ahead.")] = False,
        wait: Annotated[bool, Field(description="Wait for the GPU job to finish (up to `wait_timeout_s`) and return the 4-view render.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true` (default 180s).")] = 180,
        engine: Annotated[EngineName | None, Field(description="3D engine (defaults to the project's): auto = unified hybrid Hunyuan3D-2 + TRELLIS.2 PBR when PBR weights are installed (else Pixal3D for characters/creatures) | hunyuan = hybrid PBR / default | pixal3d = optional manual override (shape+color together, one image, 3-8 min).")] = None,
        pose: Annotated[PoseName | None, Field(description="Arm pose of a character that will be rigged. `tpose` (best: arms horizontal) or `apose` (arms ~45 degrees down) with `image`: the image AI REDRAWS that same character in that pose first, then it becomes 3D (PAID: ask the user before; the redraw can change small details, compare it with the picture). With `prompt`/`reference_images`/text only: the picture is drawn in that pose. auto (default): characters drawn from text/references come out in a T-pose; a picture sent as `image` is kept as it is. keep: never change it. Use it whenever the picture's arms touch the body.")] = None,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Create one 3D model and (with wait=True) return its renders.

        Three routes: `image` = this picture, as it is (free, the normal case); `views` = several pictures of
        the same object (free); `reference_images`/`prompt` = an image AI draws a new picture first (PAID).
        """
        if image:
            if reference_images or direct or views:
                raise ToolError("`image` is the picture used as it is: do not combine it with reference_images, direct or views.")
            if visual == "geometrico":
                raise ToolError("visual='geometrico' redraws the picture with a paid image AI, so it cannot take `image`: "
                                "use `reference_images` + `prompt` (after the user agrees to the cost), or another visual.")
            reference_images, direct = [image], True
        refs = list(reference_images or [])
        view_items: list[tuple[str | None, str]] = []
        if isinstance(views, dict):
            view_items = [(str(k).strip() or None, str(v).strip()) for k, v in views.items() if v]
        elif isinstance(views, list):
            view_items = [_split_view_spec(str(v)) for v in views if v]

        prompt_clean = (prompt or "").strip()
        if view_items:
            if len(view_items) > 16:
                raise ToolError("At most 16 images are allowed in `views`.")
            if refs or direct:
                raise ToolError("`views` multi-view mode cannot be combined with `reference_images` or `direct=True`.")
        if len(refs) > 4:
            raise ToolError("At most 4 reference_images are allowed.")

        proj = await _resolve_project(backend, project)
        fields: dict[str, Any] = create_params(proj.get("settings") or {})
        fields["project_id"] = proj["id"]

        if visual:
            lk = LOOKS[visual]
            fields.update(
                texture=lk["texture_size"] > 0,
                texture_size=lk["texture_size"] or 2048,
                texture_style=lk["texture_style"] or None,
                target_tris=lk["target_tris"],
                flat=lk["flat"],
                octree_resolution=lk["octree_resolution"],
                paint=lk.get("paint") or "",
                candidates=lk.get("candidates", 1),
            )

        adjusted: list[str] = []
        if direct:  # "as it is" must not turn into a paid redraw because of a project default
            if fields.get("paint") == "faces":
                if visual == "geometrico":
                    raise ToolError("visual='geometrico' redraws the picture with a paid image AI: drop `direct`, or pick another visual.")
                fields["paint"] = ""
                adjusted.append("the project's geometrico look was not applied: it would redraw the picture with a paid image AI")
            if ai_back is None and fields.get("ai_back"):
                fields["ai_back"] = False
                adjusted.append("the project's ai_back default was not applied (paid image AI); pass ai_back=True to use it")
        is_geo = (fields.get("paint") == "faces")
        if view_items:
            pass
        elif direct:
            if len(refs) != 1:
                raise ToolError("`direct=True` requires exactly 1 local image/mesh path or URL in `reference_images`.")
        elif refs and not prompt_clean and not is_geo:
            raise ToolError("`reference_images` require a `prompt` explaining what to create and combine from them.")
        elif not refs:
            if not prompt_clean:
                raise ToolError("Provide `image` (the picture of the thing, used as it is), `views`, or `prompt` (with `reference_images`).")
            if not text_only and not is_geo:
                raise ToolError(
                    "Without `reference_images`, organic/character models from the local 3D model tend to look generic. "
                    "If you have the picture itself pass `image`; otherwise pass 1-3 `reference_images`, `views` for multi-angle PNGs, "
                    "use `visual='geometrico'` for hard-surface props, or set `text_only=True` to proceed from text alone."
                )

        # Resolve local files and/or web URLs into multipart upload tuples
        upload_files: list[tuple[str, tuple[str, bytes, str]]] = []
        ref_dir = backend.storage_dir / "inspiracao"
        view_labels_out: list[str | None] = []
        for lbl, src in view_items:
            if re.match(r"^https?://", src, re.I):
                data, ext, stem = await _download_web_image(src)
                _save_unique(ref_dir, stem, ext, data)
                mime = mimetypes.guess_type(f"{stem}{ext}")[0] or "image/png"
                upload_files.append(("views", (f"{stem}{ext}", data, mime)))
            else:
                p = Path(src).expanduser().resolve()
                if not p.is_file():
                    raise ToolError(f"View file not found: {p}")
                ext = p.suffix.lower()
                if ext not in (IMAGE_EXTS | {".bmp"}):
                    raise ToolError(f"Unsupported view file type '{ext}' for {p.name}")
                data = p.read_bytes()
                fname = p.name
                if ext == ".bmp":
                    data = _to_png_bytes(data, max_side=4096)
                    fname = f"{p.stem}.png"
                mime = mimetypes.guess_type(fname)[0] or "application/octet-stream"
                upload_files.append(("views", (fname, data, mime)))
            view_labels_out.append(lbl)

        for idx, src in enumerate(refs):
            field_name = "file" if idx == 0 else "refs"
            if re.match(r"^https?://", src, re.I):
                data, ext, stem = await _download_web_image(src)
                _save_unique(ref_dir, stem, ext, data)
                mime = mimetypes.guess_type(f"{stem}{ext}")[0] or "image/png"
                upload_files.append((field_name, (f"{stem}{ext}", data, mime)))
            else:
                p = Path(src).expanduser().resolve()
                if not p.is_file():
                    raise ToolError(f"File not found: {p}")
                ext = p.suffix.lower()
                allowed = (IMAGE_EXTS | MESH_EXTS | {".bmp"}) if (direct and idx == 0) else (IMAGE_EXTS | {".bmp"})
                if ext not in allowed:
                    raise ToolError(f"Unsupported file type '{ext}' for {p.name}")
                data = p.read_bytes()
                fname = p.name
                if ext == ".bmp":
                    data = _to_png_bytes(data, max_side=4096)
                    fname = f"{p.stem}.png"
                mime = mimetypes.guess_type(fname)[0] or "application/octet-stream"
                upload_files.append((field_name, (fname, data, mime)))
                if direct and ext in MESH_EXTS:
                    fields["texture"] = False
                    fields["paint"] = ""

        if view_items:
            if any(view_labels_out):
                fields["view_labels"] = json.dumps(view_labels_out)
            if prompt_clean:
                fields["description"] = prompt_clean
        elif direct:
            if prompt_clean:
                fields["description"] = prompt_clean
            fields.pop("style", None)
        elif refs:
            fields["guide"] = True
            if prompt_clean:
                fields["prompt"] = prompt_clean
        else:
            fields["prompt"] = prompt_clean

        if title is not None:
            fields["title"] = title
        if rig is not None:
            fields["rig"] = rig
        if rig_type is not None:
            fields["rig_type"] = rig_type
        if ai_rig is not None:
            fields["ai_rig"] = ai_rig
        if no_texture:
            fields["texture"] = False
        if texture_size is not None:
            fields["texture_size"] = texture_size
        if metallic_max is not None:
            fields["metallic_max"] = metallic_max
        if face_closeup is not None:
            fields["face_closeup"] = face_closeup
        if symmetry_x is not None:
            fields["symmetry_x"] = symmetry_x
        if patch_box is not None:
            fields["patch_box"] = ",".join(str(x) for x in patch_box)
        if style_from is not None:
            fields["style_from"] = style_from
        if style_strength is not None:
            fields["style_strength"] = style_strength
        if texture_style is not None:
            fields["texture_style"] = None if texture_style == "none" else texture_style
        if remove_bg is not None:
            fields["remove_bg"] = remove_bg
        if seed is not None:
            fields["seed"] = seed
        if candidates is not None:
            fields["candidates"] = candidates
        if batch:
            fields["batch"] = True
        if target_tris is not None:
            fields["target_tris"] = target_tris
        if detail is not None:
            fields["octree_resolution"] = DETAIL_RESOLUTIONS[detail]
        if height_m is not None:
            fields["height_m"] = height_m
        if flat is not None:
            fields["flat"] = flat
        if kind is not None:
            fields["preset"] = kind
        if style is not None:
            fields["style"] = style
        if ai_back is not None:
            fields["ai_back"] = ai_back
        if sheet_paint is not None:
            fields["sheet_paint"] = sheet_paint
        if silhouette_refine is not None:
            fields["silhouette_refine"] = silhouette_refine
        if focus_box is not None:
            fields["focus_box"] = ",".join(str(x) for x in focus_box)

        if pose is not None:
            if pose in ("tpose", "apose") and (view_items or any(Path(n).suffix.lower() in MESH_EXTS for _, (n, _, _) in upload_files)):
                raise ToolError("`pose` redraws a picture: it does not apply to `views` (your own pictures) or to a mesh file.")
            fields["pose"] = pose
            if pose in ("tpose", "apose") and direct:
                adjusted.append(f"pose='{pose}': the image AI redraws the picture in that pose first (paid); compare the result with your picture")
        if engine is not None:
            fields["engine"] = engine
        elif fields.get("engine") == "pixal3d" and (
            not fields.get("texture") or fields.get("paint") or view_items
            or any(Path(name).suffix.lower() in MESH_EXTS for _, (name, _, _) in upload_files)
        ):
            fields["engine"] = "auto"  # a project default that this creation cannot use

        if not fields.get("texture"):
            fields.pop("texture_style", None)
            fields["ai_back"] = False
            fields.pop("sheet_paint", None)
        if fields.get("paint") == "faces" and fields.get("texture") and not view_items and "sheet_paint" not in fields:
            fields["sheet_paint"] = True

        if turnaround:
            if re.match(r"^https?://", turnaround, re.I):
                tdata, text, tstem = await _download_web_image(turnaround)
                _save_unique(ref_dir, tstem, text, tdata)
                tmime = mimetypes.guess_type(f"{tstem}{text}")[0] or "image/png"
                upload_files.append(("turnaround", (f"{tstem}{text}", tdata, tmime)))
            else:
                tp = Path(turnaround).expanduser().resolve()
                if not tp.is_file():
                    raise ToolError(f"Turnaround file not found: {tp}")
                text = tp.suffix.lower()
                if text not in (IMAGE_EXTS | {".bmp"}):
                    raise ToolError(f"Unsupported turnaround file type '{text}' for {tp.name}")
                tdata = tp.read_bytes()
                tfname = tp.name
                if text == ".bmp":
                    tdata = _to_png_bytes(tdata, max_side=4096)
                    tfname = f"{tp.stem}.png"
                tmime = mimetypes.guess_type(tfname)[0] or "application/octet-stream"
                upload_files.append(("turnaround", (tfname, tdata, tmime)))

        how = (
            f" · {len(view_items)} view(s)" if view_items
            else (f" · {len(upload_files)} ref(s)" if fields.get("guide") else "")
        )
        fields["note"] = f"(via MCP{how}) {prompt_clean}" if prompt_clean else f"(via MCP{how}) {upload_files[0][1][0]}"

        job = await backend.multipart_req("/api/jobs", fields, upload_files, timeout=300.0)
        blocks = await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)
        if adjusted:
            blocks.append("Adjusted: " + "; ".join(adjusted) + ".")
        return blocks

    # ------------------------------------------------------------------ monitoring & inspection
    @mcp.tool(annotations=RO)
    async def list_models(
        project: Annotated[str | None, Field(description="Optional project ID or partial name to filter by.")] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Max number of recent jobs to return.")] = 20,
    ) -> list[dict[str, Any]]:
        """List recent 3dengine models/jobs with status, pipeline, project, and mesh metrics."""
        query = f"/api/jobs?limit={limit}"
        if project:
            proj = await _resolve_project(backend, project)
            query += f"&project={urllib.parse.quote(proj['id'])}"
        jobs = await backend.json_req("GET", query) or []
        return [_summarize_job(j) for j in jobs]

    @mcp.tool(annotations=RO)
    async def get_model(
        job_id: Annotated[str, Field(description="Job ID to inspect without triggering a Blender render.")],
    ) -> dict[str, Any]:
        """Read full metadata, stage-by-stage progress/errors, parameters, metrics, and version history for a job."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        out = _summarize_job(job)
        out["params"] = job.get("params") or {}
        out["stages"] = (job.get("result") or {}).get("stages") or []
        return out

    @mcp.tool(annotations=RO, structured_output=False)
    async def wait_job(
        job_id: Annotated[str, Field(description="Job ID returned by `create_model` or any edit tool.")],
        timeout_s: Annotated[int, Field(ge=5, le=1800, description="Seconds to wait before returning `still_running: true`.")] = 180,
        include_images: Annotated[bool, Field(description="When finished, attach the 4-view 3D render and base image inline.")] = True,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Wait for a queued/running job to finish, streaming progress and returning inspection renders upon completion."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        return await _finish_job_response(
            backend, job, wait=True, wait_timeout_s=timeout_s, include_images=include_images, ctx=ctx
        )

    @mcp.tool(annotations=RO, structured_output=False)
    async def inspect_model(
        job_id: Annotated[str, Field(description="Job ID to inspect.")],
        include_render: Annotated[bool, Field(description="Include Blender 4-view 3D render (front | 3/4 top | right | back).")] = True,
        include_base_image: Annotated[bool, Field(description="Include the 2D base image that was converted into 3D.")] = True,
        include_rig_views: Annotated[bool, Field(description="For rigged models, include gridded body map (0..1) and test pose strip.")] = True,
        include_refs: Annotated[bool, Field(description="Also attach the original uploaded reference images.")] = False,
        include_closeup: Annotated[bool | None, Field(description="Larger render of the top third (face), front and 3/4. Default: on for characters, creatures and rigged models.")] = None,
        save_dir: Annotated[str | None, Field(description="Optional directory to also write all rendered PNGs to disk.")] = None,
    ) -> list[Any]:
        """Inspect a 3D model visually and numerically. Always call this (or use `wait=True`) before exporting."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        return await _collect_inspection(
            backend,
            job,
            include_render=include_render,
            include_base_image=include_base_image,
            include_rig_views=include_rig_views,
            include_refs=include_refs,
            include_closeup=include_closeup,
            save_dir=save_dir,
        )

    @mcp.tool(annotations=RO, structured_output=False)
    async def inspect_rig(
        job_id: Annotated[str, Field(description="ID of a rigged model.")],
    ) -> list[Any]:
        """Judge a skeleton: its joints in 0..1 body-map coordinates (what `rig_model(guidance=...)` takes back), the
        skeleton drawn on the model with every joint named, the test poses, and what looks wrong with how to fix it.
        Free; no Blender run. Look at the pictures: the checks are only what a program can see."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        if job.get("status") != "done":
            raise ToolError("This model is not finished yet: wait_job(job_id) first.")
        report = await backend.json_req("GET", f"/api/jobs/{job_id}/rig")  # 409 + reason when it has no skeleton
        blocks: list[Any] = [json.dumps(report, ensure_ascii=False, indent=2)]
        try:
            raw, _ = await backend.bytes_req(f"/api/jobs/{job_id}/rig/skeleton")
            blocks += ["Skeleton sheet: FRONT (u, v) | SIDE (uy: front->back, v) | BACK (1-u, v) (0..1 grid; green = bones, red = joints)",
                       Image(data=_to_png_bytes(raw, max_side=2048), format="png")]
        except ToolError as e:
            blocks.append(f"(skeleton picture unavailable: {e})")
        poses_url = rig_report.rig_view_url(job, "poses")
        if poses_url:
            try:
                raw, _ = await backend.bytes_req(poses_url)
                annotated, names = _annotate_poses(raw, ((job.get("result") or {}).get("metrics") or {}).get("poses") or None)
                blocks += [f"Test poses: {', '.join(names)}", Image(data=annotated, format="png")]
            except ToolError:
                pass
        return blocks

    @mcp.tool(annotations=RO, structured_output=False)
    async def read_skill(
        name: Annotated[str | None, Field(description="Skill playbook to read: 3dengine (hub/router), 3dengine-texture, 3dengine-retopo, 3dengine-workbench, 3dengine-rigging, 3dengine-animation, or 3dengine-game-pack. Omit to list them.")] = None,
    ) -> str:
        """Read a linked 3dengine Markdown playbook (same text as installable skills and `3dengine://skill/*` resources):
        router, hybrid PBR texturing, quad retopology, viewer QA, rigging conventions, and animation clips."""
        files = _skill_files()
        if name is None:
            out = []
            for n, f in files.items():
                head = next((ln[len("description:"):].strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.startswith("description:")), "")
                out.append(f"- {n}: {head}")
            return "\n".join(out)
        return _skill_text(name)

    @mcp.tool(annotations=RO, structured_output=False)
    async def view_model(
        job_id: Annotated[str, Field(description="ID of a finished model.")],
        preset: Annotated[Literal["turntable", "turntable8", "front_back", "clip", "weights"] | None, Field(description="Ready-made set of cameras. turntable (default): front, 3/4, side, back. turntable8: eight angles. front_back. clip: the camera `yaw` over one cycle of `clip` (needs `clip`, `frames` pictures). weights: bone heat map from front, side and back (needs `bone`). Ignored when `views` is given.")] = None,
        views: Annotated[list[dict[str, Any]] | None, Field(description="Your own cameras, up to 16, one tile each. Keys: yaw (0 front, 90 the model's right side, 180 back), elev (degrees, default 8), zoom, box [u0,v0,u1,v1] (0..1 crop of the model's box: u from its right to its left, v from top to bottom; same grid as `inspect_rig`), clip + frame (an animation at that frame number), pose {bone: [rx,ry,rz] degrees, added on top of the clip} to test a joint, shading (textured | clay | weights | skeleton), bone (for weights), label.")] = None,
        clip: Annotated[str | None, Field(description="Animation name for preset=clip (the `clips` of a first call list them, e.g. Walk, Idle, Cheer).")] = None,
        frames: Annotated[int, Field(ge=2, le=16, description="Pictures along the clip for preset=clip.")] = 6,
        yaw: Annotated[float, Field(description="Camera yaw for preset=clip.")] = 0,
        shading: Annotated[Literal["textured", "clay", "weights", "skeleton"] | None, Field(description="Default shading of every camera. clay: grey studio light, shows shape and tears the texture hides. weights: heat map of one bone's skin weights (blue 0 -> red 1): where it pulls. skeleton: the bones drawn inside a ghost body.")] = None,
        pose: Annotated[dict[str, list[float]] | None, Field(description="Default custom pose for every camera: {bone: [rx, ry, rz] degrees} on top of the clip or the rest pose, e.g. {\"LeftUpperArm\": [0, 0, 80]} to test how a shoulder deforms when the arm goes up.")] = None,
        bone: Annotated[str | None, Field(description="Bone for shading=weights (names come back in `bones`; e.g. LeftUpperArm).")] = None,
        elev: Annotated[float | None, Field(ge=-89, le=89, description="Default camera elevation in degrees.")] = None,
        zoom: Annotated[float | None, Field(gt=0, le=8, description="Default zoom (1 = whole model).")] = None,
        box: Annotated[list[float] | None, Field(min_length=4, max_length=4, description="Default crop [u0,v0,u1,v1] (0..1) of the model's box, to zoom on a face, a shoulder or a hand.")] = None,
        size: Annotated[int, Field(ge=128, le=768, description="Pixels per tile.")] = 384,
        cols: Annotated[int | None, Field(ge=1, le=8, description="Tiles per row.")] = None,
        save_path: Annotated[str | None, Field(description="Optional file path to also write the PNG to.")] = None,
    ) -> list[Any]:
        """Look at a finished model like in a viewer: any angle, any animation frame, a custom bone pose, clay or
        bone-weight shading, the skeleton inside the body. Free, read-only (Blender, 5-20 s, cached). Use it to catch
        what the default 4 views hide: a torn shoulder in a pose, a tent over the arm, a bad back, a loose hat. The
        answer also lists `bones` (with 0..1 positions) and `clips`."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        if job.get("status") != "done":
            raise ToolError("This model is not finished yet: wait_job(job_id) first.")
        body: dict[str, Any] = {k: v for k, v in dict(
            preset=preset, views=views, clip=clip, frames=frames, yaw=yaw, shading=shading, bone=bone, elev=elev,
            zoom=zoom, box=box, size=size, cols=cols, pose=pose,
        ).items() if v is not None}
        res = await backend.json_req("POST", f"/api/jobs/{job_id}/view", json_body=body, timeout=300.0)
        raw, _ = await backend.bytes_req(res["image_url"])
        png = _to_png_bytes(raw)
        if save_path:
            Path(save_path).expanduser().write_bytes(png)
        summary = {
            "bounds": res.get("bounds"), "textured": res.get("textured"), "tris": res.get("tris"),
            "clips": [f"{c['name']} ({c['start']}-{c['end']})" for c in res.get("clips") or []],
            "bones": [{"name": b["name"], "parent": b["parent"], "head_uv": b["head_uv"], "weighted": b["weighted"]}
                      for b in res.get("bones") or []],
            "views": [v.get("label") or {k: x for k, x in v.items() if k in ("yaw", "elev", "clip", "frame", "shading", "bone")}
                      for v in res.get("views") or []],
        }
        return [json.dumps(summary, ensure_ascii=False), Image(data=png, format="png")]

    # ------------------------------------------------------------------ direct refinement actions
    @mcp.tool(annotations=CREATE, structured_output=False)
    async def clean_model(
        job_id: Annotated[str, Field(description="Finished job ID to clean.")],
        box: Annotated[list[float] | None, Field(min_length=4, max_length=4, description="Optional [x0, y0, x1, y1] (0..1) on the body map to also remove small attached bits inside that region.")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 120,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Remove floating blobs/debris from a finished model while keeping texture, skeleton, and animations."""
        body: dict[str, Any] = {}
        if box is not None:
            body["box"] = box
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/clean", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def retexture_model(
        job_id: Annotated[str, Field(description="Finished job ID to repaint (keeps existing geometry).")],
        description: Annotated[str | None, Field(description="What details/materials matter most on the texture.")] = None,
        focus_box: Annotated[list[float] | None, Field(min_length=4, max_length=4, description="Normalized [x0, y0, x1, y1] (0..1) region on the reference image to prioritize.")] = None,
        colors: Annotated[Literal["original", "delit"] | None, Field(description="Color fidelity mode for multiview painting.")] = None,
        strength: Annotated[float | None, Field(ge=0.0, le=1.0, description="Reference projection strength (0..1).")] = None,
        ai_back: Annotated[bool | None, Field(description="Have image AI draw the back view (for multiview models) or the turnaround sheet (for `geometrico`).")] = None,
        sheet_paint: Annotated[bool | None, Field(description="In `geometrico`, apply aligned turnaround sheet panels directly onto straight sides (True) or force per-side calls (False).")] = None,
        texture_size: Annotated[Literal[1024, 2048] | None, Field(description="Output texture resolution (1024 or 2048).")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Repaint the texture on an existing 3D mesh (supports both multiview and `geometrico` face-painted models)."""
        body = {
            k: v
            for k, v in {
                "description": description,
                "focus_box": focus_box,
                "colors": colors,
                "strength": strength,
                "ai_back": ai_back,
                "sheet_paint": sheet_paint,
                "texture_size": texture_size,
            }.items()
            if v is not None
        }
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/retexture", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def edit_model_image(
        job_id: Annotated[str, Field(description="Finished job ID whose base image should be edited.")],
        instruction: Annotated[str, Field(description="Clear English edit instruction for the image editor (e.g. 'add golden horns on the helmet', 'remove the cape').")],
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Modify a model's content via the Image AI and rebuild its 3D mesh/texture (preserves `geometrico` & rig if present)."""
        job = await backend.json_req(
            "POST", f"/api/jobs/{job_id}/actions/edit_image", json_body={"instruction": instruction}
        )
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def rig_model(
        job_id: Annotated[str, Field(description="Finished job ID to rig or re-rig with an automatic skeleton + animations.")],
        rig_type: Annotated[RigTypeName | None, Field(description="Skeleton archetype: auto (detects humanoid/bird/quadruped/serpent), humanoid (R15), bird (2-legged avian/chicken), quadruped (4-legged), or serpent (limbless snake/worm/eel: 14-28 body bones along the spine, slither gait).")] = None,
        ai_rig: Annotated[bool, Field(description="Use the configured Vision AI layer (if active) to refine skeleton type, joints, wing boxes, and accessories.")] = True,
        regions: Annotated[list[dict[str, Any]] | None, Field(description="Optional skinning fixes from the body_map_grid: [{'box': [x0,y0,x1,y1], 'follow': 'not_arms'|'torso'|'not_legs'|'Head'|'UpperTorso'|'Chest'|'Pelvis'|...}].")] = None,
        guidance: Annotated[dict[str, Any] | None, Field(description="YOUR reading of where the skeleton belongs, free (no vision AI call; replaces `ai_rig`). Take the joints from `inspect_rig` and correct the wrong ones: {'rig_type'?: 'humanoid'|..., 'joints': {'shoulderL': {'u': 0.62, 'v': 0.31, 'uy'?: 0.5}, ...}, 'wing_boxes'?: {'L': {'u': [a,b], 'v': [a,b], 'uy'?: [a,b]}}, 'extra_regions'?: [{'box': [x0,y0,x1,y1], 'follow': 'Head'}]}. u: 0..1 left-right on the body map (0 = the model's right, 1 = its left), v: 0 top .. 1 bottom, uy: 0 front .. 1 back (omit to keep the depth). Only the joints you send move; the rest stay as measured. Kept for later rigs of this model; pass {} to drop it.")] = None,
        arm_lift: Annotated[Literal["normal", "low"] | None, Field(description="Use 'low' when shoulder accessories/hair stick to arms.")] = None,
        anim_intensity: Annotated[float | None, Field(ge=0.4, le=1.8, description="Optional animation motion multiplier (0.4 subtle/heavy .. 1.0 default .. 1.8 energetic).")] = None,
        rigid_islands: Annotated[bool, Field(description="Keep disconnected mesh islands moving rigidly as whole pieces.")] = True,
        animations: Annotated[bool, Field(description="Include test/game animations (Idle, Walk, Run, Jump, Crouch, Attack, etc.).")] = True,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders + gridded body map + poses.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Add or refine an automatic skeleton (humanoid R15, bird/chicken, quadruped, serpent) and animations
        (requires Blender). With a vision AI configured, ai_rig=True makes a paid call; `guidance` (your own reading
        of the joints, from `inspect_rig`) does the same job for free."""
        body: dict[str, Any] = {"animations": animations, "rigid_islands": rigid_islands, "ai_rig": ai_rig}
        if rig_type is not None:
            body["rig_type"] = rig_type
        if regions is not None:
            for r in regions:
                follow = r.get("follow")
                if follow is not None and follow not in chatmod.FOLLOW:
                    raise ToolError(f"Invalid follow target '{follow}'. Allowed: {sorted(chatmod.FOLLOW)}")
            body["regions"] = regions
        if guidance is not None:
            body["guidance"] = guidance
        if arm_lift is not None:
            body["arm_lift"] = arm_lift
        if anim_intensity is not None:
            body["anim_intensity"] = anim_intensity
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/rig", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def stylize_model(
        job_id: Annotated[str, Field(description="Finished textured job ID to stylize.")],
        preset: Annotated[TextureStyleName, Field(description="Retro style: psx | pixel | lowres | none (removes existing retro style).")],
        pixels: Annotated[int | None, Field(ge=16, le=1024, description="Pixel grid size (smaller = blockier; PSX default 128, 384 on Pixal3D models, whose atlas needs it to keep eyes).")] = None,
        colors: Annotated[int | None, Field(ge=0, le=256, description="Palette color count (0 = keep all colors, 8..256 quantizes).")] = None,
        dither: Annotated[bool | None, Field(description="Enable ordered dithering (PS1 look).")] = None,
        matte: Annotated[bool | None, Field(description="Flatten normal/roughness for matte retro shading.")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 120,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Apply or remove a retro texture style (PSX, pixel art, low-res) without changing mesh or skeleton."""
        body: dict[str, Any] = {"preset": preset}
        for k, v in (("pixels", pixels), ("colors", colors), ("dither", dither), ("matte", matte)):
            if v is not None:
                body[k] = v
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/stylize", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def reprocess_model(
        job_id: Annotated[str, Field(description="Finished job ID to re-decimate from its dense shape mesh.")],
        target_tris: Annotated[int, Field(ge=200, le=500000, description="New target triangle budget (200..500000).")],
        flat: Annotated[bool | None, Field(description="Enable planar flat-faceted geometry mode.")] = None,
        silhouette_refine: Annotated[bool | None, Field(description="Refine mesh contour toward the base image silhouette (True/False).")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Re-decimate a generated model to a different triangle count or flat-faceted mode, preserving texture/rig.
        Pixal3D models are generated again from the same image and seed (minutes, not seconds)."""
        body: dict[str, Any] = {"target_tris": target_tris}
        if flat is not None:
            body["flat"] = flat
        if silhouette_refine is not None:
            body["silhouette_refine"] = silhouette_refine
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/reprocess", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def retopo_model(
        job_id: Annotated[str, Field(description="Finished job ID to retopologize into a clean quad mesh with rebaked PBR maps.")],
        target_faces: Annotated[int, Field(ge=200, le=100000, description="Target quad face count (default 4000).")] = 4000,
        engine: Annotated[Literal["auto", "quadriflow", "instant_meshes"], Field(description="Quad remesher backend (default 'auto' -> Blender QuadriFlow).")] = "auto",
        texture_size: Annotated[Literal[1024, 2048] | None, Field(description="Rebaked PBR atlas size (1024 or 2048).")] = None,
        symmetry: Annotated[bool, Field(description="Enable X symmetry in QuadriFlow (good for characters/symmetric props).")] = False,
        preserve_sharp: Annotated[bool, Field(description="Preserve sharp edges/creases during QuadriFlow.")] = True,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 300,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Convert a triangulated model into a clean quad-topology mesh (Blender QuadriFlow / optional Instant Meshes)
        and automatically rebake baseColor, metallicRoughness, and normal via Cycles."""
        body: dict[str, Any] = {
            "target_faces": target_faces,
            "engine": engine,
            "symmetry": symmetry,
            "preserve_sharp": preserve_sharp,
        }
        if texture_size is not None:
            body["texture_size"] = texture_size
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/retopo", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def regenerate_model(
        job_id: Annotated[str, Field(description="Finished job ID to regenerate from its base image.")],
        mode: Annotated[Literal["variation", "quality"], Field(description="'variation' tries a new random seed; 'quality' rebuilds the 3D shape at higher octree detail.")] = "variation",
        detail: Annotated[DetailName | None, Field(description="For mode='quality': normal (256), medio (320), or alto (380, default).")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Best-of-N 3D shape candidates (1-8) to generate and select the cleanest mesh.")] = None,
        engine: Annotated[Literal["hunyuan", "pixal3d"] | None, Field(description="Rebuild with the other 3D engine (default: the engine of the source model).")] = None,
        count: Annotated[int, Field(ge=1, le=4, description="mode='variation' only: make this many seeds and return one comparison sheet to pick from (the cure for made-up or deformed parts).")] = 1,
        rig: Annotated[bool | None, Field(description="False: leave the skeleton out of the variations of a rigged model (rig only the one you pick).")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait (all variations together) before returning `still_running: true`.")] = 600,
        ctx: Context | None = None,
    ) -> list[Any]:
        """New seed(s) or a higher-resolution shape pass from a finished model's image. count=3 gives three
        candidates side by side; costs nothing extra on picture models (minutes of GPU each)."""
        body: dict[str, Any] = {}
        if mode == "quality":
            body["octree_resolution"] = DETAIL_RESOLUTIONS[detail or "alto"]
        if candidates is not None:
            body["candidates"] = candidates
        if engine is not None:
            body["engine"] = engine
        if rig is not None:
            body["rig"] = rig
        if count > 1 and mode != "variation":
            raise ToolError("`count` applies to mode='variation' only.")
        jobs = [await backend.json_req("POST", f"/api/jobs/{job_id}/actions/{mode}", json_body=body) for _ in range(count)]
        if count == 1:
            return await _finish_job_response(backend, jobs[0], wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)
        ids = [j["id"] for j in jobs]
        deadline = time.monotonic() + max(5, min(int(wait_timeout_s), 1800))
        pending = not wait
        if wait:
            for k, j in enumerate(jobs):
                jobs[k], finished = await _wait_for_job(backend, j["id"], timeout_s=max(1, int(deadline - time.monotonic())), ctx=ctx)
                pending = pending or not finished
        if pending:
            return [json.dumps({"still_running": True, "job_ids": ids,
                                "next_step": f"Call compare_models(job_ids={ids}) when they finish (it waits)."},
                               ensure_ascii=False, indent=2)]
        return await _comparison_sheet(backend, jobs)

    @mcp.tool(annotations=RO, structured_output=False)
    async def compare_models(
        job_ids: Annotated[list[str], Field(min_length=2, max_length=6, description="2 to 6 job IDs to put side by side (e.g. variations, or the two engines on one picture).")],
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait for unfinished jobs (all together).")] = 600,
        ctx: Context | None = None,
    ) -> list[Any]:
        """One labelled image with the 4-view render of several models, to choose the best one."""
        deadline = time.monotonic() + wait_timeout_s
        jobs = []
        for job_id in job_ids:
            job, _ = await _wait_for_job(backend, job_id, timeout_s=max(1, int(deadline - time.monotonic())), ctx=ctx)
            jobs.append(job)
        return await _comparison_sheet(backend, jobs)

    # ------------------------------------------------------------------ export & lifecycle
    @mcp.tool(annotations=MUTATE)
    async def export_model(
        job_id: Annotated[str, Field(description="Finished job ID to export.")],
        output_path: Annotated[str, Field(description="Destination directory or full file path where the exported asset will be saved.")],
        fmt: Annotated[ExportFormatName, Field(description="Export format: glb, roblox (studs, <=20k tris, R15 bones), godot (meters, SkeletonProfileHumanoid), fbx_lod (Unity Humanoid + LODs + UCX), unreal (UE Mannequin bones + LODs + UCX), fbx, obj, gltf, stl, ply, usdz.")] = "glb",
        clips: Annotated[list[str] | None, Field(description="Optional list of animation clip names to keep in the export (e.g. ['Idle', 'Walk', 'Run']); omits the rest for smaller files.")] = None,
    ) -> dict[str, Any]:
        """Export a finished 3D model to disk in a game-engine or DCC format, optionally filtered to selected animation clips."""
        url = f"/api/jobs/{job_id}/export/{fmt}"
        clean_clips = [c.strip() for c in (clips or []) if c and c.strip()]
        if clean_clips:
            url += "?clips=" + urllib.parse.quote(",".join(clean_clips))
        raw, headers = await backend.bytes_req(url, timeout=300.0)
        dest = Path(output_path).expanduser().resolve()
        if dest.exists() and dest.is_dir() or not dest.suffix:
            dest.mkdir(parents=True, exist_ok=True)
            m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', headers.get("content-disposition") or "")
            fname = urllib.parse.unquote(m.group(1)) if m else f"{job_id}_{fmt}{EXPORT_FORMATS[fmt][0]}"
            dest = dest / _safe_name(fname)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        out_res: dict[str, Any] = {"job_id": job_id, "format": fmt, "path": str(dest), "bytes": len(raw)}
        if clean_clips:
            out_res["clips"] = clean_clips
        return out_res

    @mcp.tool(annotations=RO)
    async def audit_pack(
        project: Annotated[str | None, Field(description="Project ID or unique partial project name to audit (defaults to most recent project).")] = None,
        target: Annotated[TargetName, Field(description="Target engine polygon budget preset: roblox | godot | unity | unreal | print3d | free.")] = "roblox",
    ) -> dict[str, Any]:
        """Audit all finished models in a project for triangle budgets, estimated texture VRAM, PBR/retopo coverage, sockets, foot contact, and score."""
        proj = await _resolve_project(backend, project)
        return await backend.json_req("GET", f"/api/projects/{proj['id']}/audit?target={urllib.parse.quote(target)}")

    @mcp.tool(annotations=CREATE)
    async def create_batch(
        prompts: Annotated[list[str], Field(min_length=1, max_length=30, description="List of up to 30 standalone asset descriptions to queue with consistent project settings (PAID image AI per item).")],
        project: Annotated[str | None, Field(description="Project ID or unique partial name (defaults to most recent project).")] = None,
        visual: Annotated[VisualName | None, Field(description="Optional visual preset override shared by every item in the batch.")] = None,
        kind: Annotated[KindName | None, Field(description="Optional category override shared by every item (default: project setting or 'object').")] = None,
        rig: Annotated[bool | None, Field(description="Enable auto-rigging on every item in the batch.")] = None,
        target_tris: Annotated[int | None, Field(ge=0, le=500000, description="Triangle budget override applied to every item.")] = None,
        height_m: Annotated[float | None, Field(ge=0.01, le=1000.0, description="Real-world height in meters applied to every item.")] = None,
        metallic_max: Annotated[float | None, Field(ge=0.0, le=1.0, description="Optional PBR metallic cap (0..1) applied to every item (e.g. 0.25 for organic creatures).")] = None,
        style: Annotated[str | None, Field(description="Shared art style prompt appended to every item (defaults to project style).")] = None,
    ) -> dict[str, Any]:
        """Queue a consistent batch of text-to-3D assets (up to 30) sharing style, visual, budget, and priority=batch. Uses paid image AI for each prompt."""
        proj = await _resolve_project(backend, project)
        body: dict[str, Any] = {"prompts": prompts}
        for k, v in (
            ("visual", visual),
            ("kind", kind),
            ("rig", rig),
            ("target_tris", target_tris),
            ("height_m", height_m),
            ("metallic_max", metallic_max),
            ("style", style),
        ):
            if v is not None:
                body[k] = v
        return await backend.json_req("POST", f"/api/projects/{proj['id']}/batch", json_body=body)

    @mcp.tool(annotations=RO, structured_output=False)
    async def render_icon(
        job_id: Annotated[str, Field(description="Finished job ID to render as a transparent RGBA icon.")],
        size: Annotated[int, Field(ge=64, le=1024, description="Square icon size in pixels (default 256).")] = 256,
        yaw: Annotated[float, Field(description="Camera yaw angle in degrees (default 35 = 3/4 view).")] = 35.0,
        elev: Annotated[float, Field(ge=-89, le=89, description="Camera elevation angle in degrees (default 18).")] = 18.0,
        output_path: Annotated[str | None, Field(description="Optional file path to save the transparent PNG icon on disk.")] = None,
    ) -> list[Any]:
        """Render a crisp transparent RGBA 2D inventory/UI icon of a finished 3D model via Blender and return it inline."""
        raw, _ = await backend.bytes_req(f"/api/jobs/{job_id}/icon?size={size}&yaw={yaw}&elev={elev}", timeout=180.0)
        saved: str | None = None
        if output_path:
            dest = Path(output_path).expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            saved = str(dest)
        return [
            json.dumps({"job_id": job_id, "size": size, "yaw": yaw, "elev": elev, "bytes": len(raw), "path": saved}, ensure_ascii=False),
            Image(data=raw, format="png"),
        ]

    @mcp.tool(annotations=CREATE)
    async def import_animation(
        job_id: Annotated[str, Field(description="Finished rigged job ID to retarget the external animation onto.")],
        file_path: Annotated[str, Field(description="Local path to a .bvh or Mixamo .fbx animation file.")],
        clip_name: Annotated[str | None, Field(description="Optional clip name to store inside the exported GLB NLA track.")] = None,
    ) -> dict[str, Any]:
        """Retarget an external BVH or Mixamo FBX animation onto a finished rigged model (R15 bone mapping), producing a new GLB keeping existing clips and sockets."""
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise ToolError(f"Animation file not found: {p}")
        ext = p.suffix.lower()
        if ext not in (".bvh", ".fbx"):
            raise ToolError(f"Unsupported animation format '{ext}' (use .bvh or .fbx)")
        data = p.read_bytes()
        mime = "application/octet-stream"
        return await backend.multipart_req(
            f"/api/jobs/{job_id}/retarget",
            data={"name": clip_name or ""},
            files=[("file", (p.name, data, mime))],
            timeout=240.0,
        )

    @mcp.tool(annotations=RO)
    async def verify_asset(
        job_id: Annotated[str, Field(description="Finished job ID to run the one-call technical QA check on.")],
        target: Annotated[TargetName, Field(description="Target engine polygon budget preset: roblox | godot | unity | unreal | print3d | free.")] = "roblox",
    ) -> dict[str, Any]:
        """Run one-call QA across shape/scale, PBR/ORM, topology, rig/foot-contact, and sockets, returning a `pass|warn|fail` verdict, project rules, and exact `suggested_calls`."""
        return await backend.json_req("GET", f"/api/jobs/{job_id}/verify?target={urllib.parse.quote(target)}")

    @mcp.tool(annotations=RO, structured_output=False)
    async def diff_models(
        before_job_id: Annotated[str, Field(description="Baseline finished job ID (BEFORE).")],
        after_job_id: Annotated[str, Field(description="Candidate finished job ID (AFTER).")],
    ) -> list[Any]:
        """Compare two models quantitatively (deltas for tris, VRAM, quads, AO, metallic, fidelity, stretch, foot slide, sockets, clips) AND return a visual side-by-side sheet."""
        stats = await backend.json_req("GET", f"/api/diff?a={urllib.parse.quote(before_job_id)}&b={urllib.parse.quote(after_job_id)}")
        ja = await backend.json_req("GET", f"/api/jobs/{before_job_id}")
        jb = await backend.json_req("GET", f"/api/jobs/{after_job_id}")
        sheet = await _comparison_sheet(backend, [ja, jb])
        return [json.dumps(stats, ensure_ascii=False, indent=2), *sheet[1:]]

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def compose_animation(
        job_id: Annotated[str, Field(description="Finished rigged job ID to author a custom animation clip onto.")],
        name: Annotated[str, Field(min_length=1, max_length=60, description="Name of the new custom clip (e.g. 'Throw', 'Salute', 'KnockDoor').")],
        keyframes: Annotated[list[dict[str, Any]], Field(min_length=1, description="List of pose keyframes: [{'frame': 1, 'bones': {'UpperTorso': {'z': -12}, 'RightUpperArm': {'x': 30}}, 'root_move'?: [x, y, z]}, ...]. World-axis degrees.")],
        loop: Annotated[bool, Field(description="Whether the composed clip loops cleanly.")] = False,
        fps: Annotated[int, Field(ge=12, le=60, description="Frames per second (default 30).")] = 30,
        yaw: Annotated[float, Field(description="Preview strip camera yaw in degrees (default 35).")] = 35.0,
    ) -> list[Any]:
        """Compile an agent-authored keyframe choreography recipe onto a rigged character via Blender (Bezier smoothing + foot-contact QA), keeping existing clips/sockets, and return a 6-frame preview strip."""
        res = await backend.json_req(
            "POST",
            f"/api/jobs/{job_id}/compose-animation",
            json_body={"name": name, "keyframes": keyframes, "loop": loop, "fps": fps, "yaw": yaw},
            timeout=300.0,
        )
        blocks: list[Any] = [json.dumps(res, ensure_ascii=False, indent=2)]
        strip_url = res.get("strip_url")
        if strip_url:
            try:
                raw, _ = await backend.bytes_req(strip_url)
                blocks += [f"Preview strip for '{res.get('clip')}' (6 frames)", Image(data=_to_png_bytes(raw, max_side=2048), format="png")]
            except ToolError:
                pass
        return blocks

    @mcp.tool(annotations=MUTATE)
    async def export_pack(
        project: Annotated[str | None, Field(description="Project ID or unique partial name to export (defaults to most recent project).")] = None,
        output_dir: Annotated[str | None, Field(description="Optional destination directory path (defaults to storage/packs/<project>_<fmt>).")] = None,
        fmt: Annotated[ExportFormatName | None, Field(description="Optional export format override for all assets (defaults to the project's configured export format).")] = None,
        target: Annotated[TargetName | None, Field(description="Optional target engine preset for the manifest audit summary (defaults to the project's target).")] = None,
        with_icons: Annotated[bool, Field(description="Render transparent RGBA inventory icons under icons/*.png (default True).")] = True,
        clips: Annotated[list[str] | None, Field(description="Optional list of animation clips to keep across rigged assets.")] = None,
    ) -> dict[str, Any]:
        """Export every finished model of a project into one engine-ready folder with `manifest.json`, audit summary, and optional RGBA inventory icons."""
        proj = await _resolve_project(backend, project)
        body: dict[str, Any] = {"with_icons": with_icons}
        if fmt is not None:
            body["fmt"] = fmt
        if target is not None:
            body["target"] = target
        if output_dir:
            body["out_dir"] = output_dir
        if clips:
            body["clips"] = clips
        return await backend.json_req("POST", f"/api/projects/{proj['id']}/export-pack", json_body=body, timeout=600.0)

    @mcp.tool(annotations=MUTATE)
    async def rename_model(
        job_id: Annotated[str, Field(description="Any job ID belonging to the model whose title should change.")],
        title: Annotated[str, Field(min_length=1, max_length=100, description="New base name for the model and all its versions.")],
    ) -> dict[str, Any]:
        """Rename a model and all of its derived versions in the library."""
        job = await backend.json_req("GET", f"/api/jobs/{job_id}")
        thread = (job.get("params") or {}).get("thread") or job["id"]
        return await backend.json_req("PATCH", f"/api/threads/{thread}", json_body={"title": title})

    @mcp.tool(annotations=CREATE, structured_output=False)
    async def retry_job(
        job_id: Annotated[str, Field(description="Failed or cancelled job ID to requeue with the same parameters.")],
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Requeue a failed or cancelled job with its original inputs and parameters."""
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/retry")
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    @mcp.tool(annotations=MUTATE)
    async def cancel_job(
        job_id: Annotated[str, Field(description="Running or queued job ID to cancel.")],
    ) -> dict[str, Any]:
        """Cancel a running or queued GPU job safely (only when requested by the user or recovering a stuck job)."""
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/cancel")
        return _summarize_job(job)

    @mcp.tool(annotations=DELETE)
    async def delete_model(
        job_id: Annotated[str, Field(description="Job ID to permanently delete.")],
        delete_all_versions: Annotated[bool, Field(description="Delete this model along with all derived versions and chat history.")] = False,
        confirm: Annotated[bool, Field(description="Must be True to confirm permanent deletion.")] = False,
    ) -> dict[str, Any]:
        """Permanently delete a model job (or all versions of a model) from 3dengine (requires `confirm=True`)."""
        if not confirm:
            raise ToolError("Permanent deletion blocked: pass `confirm=True` only when the user explicitly asked to delete.")
        if delete_all_versions:
            job = await backend.json_req("GET", f"/api/jobs/{job_id}")
            thread = (job.get("params") or {}).get("thread") or job["id"]
            return await backend.json_req("DELETE", f"/api/threads/{thread}")
        return await backend.json_req("DELETE", f"/api/jobs/{job_id}")

    return mcp


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    ap = argparse.ArgumentParser(prog="3de-mcp", description="3dengine MCP server")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"3dengine backend URL (default: {DEFAULT_URL})")
    ap.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports")
    ap.add_argument("--port", type=int, default=8001, help="Bind port for HTTP transports")
    ap.add_argument("--no-auto-start", action="store_true", help="Do not auto-start the 3dengine backend if unreachable")
    args = ap.parse_args(argv)

    server = create_mcp_server(base_url=args.url, auto_start=not args.no_auto_start)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
