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
from .config import IMAGE_EXTS, MESH_EXTS, REPO_ROOT, STORAGE_DIR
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
RigTypeName = Literal["auto", "humanoid", "bird", "quadruped", "serpent"]
EngineName = Literal["auto", "hunyuan", "pixal3d"]
ExportFormatName = Literal["glb", "roblox", "godot", "fbx_lod", "unreal", "fbx", "obj", "gltf", "stl", "ply", "usdz"]

SERVER_INSTRUCTIONS = """3dengine is a local GPU-powered 3D asset studio (Hunyuan3D-2 + Blender + optional Image AI).
Every model created or edited through MCP lives in the user's project library and updates live in the web UI.

FOLLOW THIS WORKFLOW FOR HIGH-QUALITY, GAME-READY 3D ASSETS:
1. CHECK ENVIRONMENT FIRST:
   - Call `get_status` to inspect GPU/VRAM, model pack readiness (`setup_ready`), Blender, and whether
     `ai_configured.image_generator` and `ai_configured.llm` are enabled.
   - Call `list_projects` (or `get_project`) to choose the right project, or `create_project`/`update_project`
     to configure target engine defaults (`roblox`, `godot`, `unity`, `print3d`, `free`).
2. PLAN ONE STANDALONE ASSET PER CALL:
   - Never ask for a cluttered multi-object scene ("desk with monitor, mug, and papers") in one mesh;
     generate each prop separately and assemble them in the game engine.
   - Avoid thin dangling parts (cables, chains, strings, thin antennas, whiskers) — the local 3D shape
     model merges or turns them into spikes. Generate the solid body and add wires/ropes in-engine.
   - Flat/thin sheets (single paper bill, thin plate) work poorly; build them as textured quads in-engine,
     or frame thicker slabs (tray, book) at 3/4 from above.
   - Characters for animation (`rig=True`): specify standing upright A-pose, arms slightly away from torso,
     legs apart, and pass `kind="character"` (or `"creature"`).
3. PICK THE RIGHT `visual` TO AVOID THE BLURRY DIFFUSION LOOK:
   - `geometrico`: **ALWAYS use for hard-surface props & planar objects** (crates, arcade cabinets,
     vending machines, chests, furniture, monitors, consoles, signs, vehicles, boxy sci-fi props,
     anything with text, logos, labels, buttons, or screens). Draws a hard-surface reference and paints
     EACH SIDE orthogonally with the Image AI — NO blurry multiview diffusion texture! (Requires Image AI.)
   - `jogo`: 10k tris, 1K texture — default for organic props, creatures, stylized characters.
   - `realista`: 20k tris, 2K texture, 380 octree detail — hero organic models/characters.
   - `psx`: 3k tris, retro PS1 pixelated matte dithered texture (128px grid).
   - `lowpoly`: 3k tris, flat-shaded planar geometry + multiview texture.
   - `pixel`: 3k tris, flat-color pixel art texture.
   - `forma`: dense untextured mesh (for 3D printing / sculpts).
4. USE REFERENCE IMAGES WHENEVER POSSIBLE:
   - The local 3D shape model is small; bare text prompts for organic/character assets look generic.
   - Find 1-3 clean candidate images, verify them with `fetch_reference_image`, and pass them in
     `reference_images` with a `prompt` explaining what to combine/keep/change.
   - `visual="geometrico"` works well both from `prompt` alone AND with `reference_images`.
   - Use `direct=True` ONLY when your single image is already an isolated front-facing cutout (or a `.glb`/`.obj` mesh).
5. ALWAYS INSPECT AFTER GENERATION (`create_model(wait=True)` / `wait_job` / `inspect_model`):
   - All three automatically return the 4-view 3D render (`front | 3/4 top | right | back`), the 2D base
     image (`imagem_base_do_3d`), and for rigged models the gridded `body_map` (0..1) + test `poses`.
   - Check the render critically and fix defects directly (never use natural-language chat workarounds):
     * Floating blobs/debris -> `clean_model(job_id)` (or pass `box=[x0,y0,x1,y1]` from `body_map_grid`)
     * Diffusion-blurred text/panels on a hard-surface prop -> recreate with `visual="geometrico"`
     * Wrong back/side or detail focus -> `retexture_model(job_id, description=..., focus_box=..., ai_back=True)`
     * Missing/wrong parts or pose -> `edit_model_image(job_id, instruction=...)` (English) or `regenerate_model`
     * Stretched sleeves/hair/accessories on rig -> `rig_model(job_id, regions=[{"box":[...],"follow":"not_arms"}], arm_lift="low")`
     * Retro PSX/pixel look -> `stylize_model(job_id, preset="psx"|"pixel"|"lowres")`
     * Polycount too high/low -> `reprocess_model(job_id, target_tris=..., flat=...)`
   - TWO ENGINES (`engine`): `hunyuan` (default, ~2-3 min) and the optional `pixal3d` (3-8 min, only when
     `get_status` shows `pixal3d.available`). `auto` sends textured `character`/`creature` models to Pixal3D
     and everything else to the default. Pixal3D is much better on faces, hair, sides and back; it is worse
     on flat objects, packaging, transparent things, text and labels. What the camera saw is painted with
     the input picture; unseen sides are invented (check them for made-up parts). Pass `engine` explicitly for vehicles or other volumetric props that need good
     sides. Pixal3D models cannot be retextured or "quality"-rebuilt: use `regenerate_model`
     (`engine="hunyuan"` switches back), `reprocess_model` (regenerates with the same seed) or `edit_model_image`.
     Below ~10k triangles check thin parts (hair, straps) in the render.
6. GPU QUEUE & RECOVERY:
   - Only ONE job runs on the GPU at a time (2-10 min per full creation). Avoid firing heavy parallel creates
     unless batching (`batch=True`, `wait=False`).
   - If `create_model` or `wait_job` returns `still_running: true`, simply call `wait_job(job_id)` again.
   - If a job fails transiently, call `get_model(job_id)` to read the exact stage error, then `retry_job(job_id)`.
7. EXPORT: Call `export_model(job_id, output_path, fmt=...)` (`roblox`, `godot`, `fbx_lod`, `glb`, `stl`, etc.) once verified."""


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
    if metrics:
        out["metrics"] = metrics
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
    if metrics.get("rig_type"):
        out["rig_type"] = metrics["rig_type"]
    if isinstance(metrics.get("rig_quality"), dict):
        out["rig_quality"] = metrics["rig_quality"]
    if res.get("model_url"):
        out["model_url"] = res["model_url"]
    if status == "done":
        out["next_steps"] = (
            "Review the 4-view render and base image; fix issues with clean_model/retexture_model/"
            "edit_model_image/rig_model/stylize_model/reprocess_model, or call export_model when ready."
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
            "- **Blurry/melted text, decals, or panels on props**: Recreate with `visual='geometrico'`.\n"
            "- **Floating debris/blobs around hands, feet, or base**: Call `clean_model(job_id)` (or pass `box` from `body_map_grid`).\n"
            "- **Generic/weak organic shape**: Provide 1-3 clear front/3-4 `reference_images` instead of bare text.\n"
            "- **Hair/cape/sleeves stretch with arms in poses**: Call `rig_model(job_id, regions=[{'box':[x0,y0,x1,y1],'follow':'not_arms'}], arm_lift='low')`.\n"
            "- **Missing back details on organic models**: Call `retexture_model(job_id, ai_back=True, focus_box=...)`.\n"
            "- **Too many/too few triangles**: Call `reprocess_model(job_id, target_tris=..., flat=...)`.\n"
            "- **Job timed out while waiting**: Call `wait_job(job_id)` again; GPU work continues in background.\n"
            "- **Transient job failure**: Inspect `get_model(job_id)` and call `retry_job(job_id)`.\n"
        )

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
            'Use visual="geometrico" so each flat face is painted sharply without diffusion blur.'
            if is_hard_surface
            else 'Gather 1-3 clean front/3-4 reference images via `fetch_reference_image` '
                 '(or use user-provided images) and use visual="jogo" or "realista".'
        )
        return (
            f"Create a standalone 3D game asset for {target}: {description}\n\n"
            f"Recommended workflow:\n"
            f"1. Call `get_status` and `list_projects` to verify the server and select/create a '{target}' project.\n"
            f"2. {step2}\n"
            f'3. Call `create_model` with `visual="{visual}"` and `rig={needs_rig}`.\n'
            f"4. Inspect the 4-view 3D render returned by `create_model`/`wait_job`/`inspect_model`.\n"
            f"5. Fix any floating debris (`clean_model`), texture defects (`retexture_model`), or rig stretching "
            f"(`rig_model`) before calling `export_model`."
        )

    @mcp.prompt(
        name="fix_3d_model",
        title="Inspect and Fix an Existing 3D Model",
        description="Guided visual inspection and targeted refinement workflow for a generated 3D model.",
    )
    def prompt_fix_3d_model(job_id: str, issue_description: str) -> str:
        return (
            f"Inspect and fix 3dengine model `{job_id}` for issue: {issue_description}\n\n"
            "1. Call `inspect_model(job_id)` to view the 4-view 3D render, base image, and rig views.\n"
            "2. Choose the lightest targeted tool:\n"
            "   - Floating artifacts -> `clean_model`\n"
            "   - Blurry/wrong surface colors -> `retexture_model` (or recreate with `visual='geometrico'` for hard-surface)\n"
            "   - Missing/wrong geometry parts -> `edit_model_image`\n"
            "   - Rig skinning stretching -> `rig_model` with `regions` from `body_map_grid`\n"
            "   - Retro PSX/pixel aesthetic -> `stylize_model`\n"
            "   - Polycount/flatness -> `reprocess_model`\n"
            "3. Re-inspect the resulting job render to confirm the fix."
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
        finally:
            backend.auto_start = prev
        st = settings.get("status") or {}
        running = [_summarize_job(j) for j in jobs if j.get("status") == "running"]
        queued = [_summarize_job(j) for j in jobs if j.get("status") == "queued"]
        pack = next((p for p in setup.get("packs") or [] if p.get("id") == setup.get("pack")), None)
        return {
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
            "pixal3d": st.get("pixal3d") or {"available": False},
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
        engine: Annotated[EngineName | None, Field(description="Default 3D engine: auto (Pixal3D for textured characters/creatures when installed) | hunyuan | pixal3d.")] = None,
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
        engine: Annotated[EngineName | None, Field(description="Default 3D engine: auto | hunyuan | pixal3d.")] = None,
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
        prompt: Annotated[str | None, Field(description="Clear description of the single object/character to create, and how to use the reference_images.")] = None,
        reference_images: Annotated[list[str] | None, Field(description="Up to 4 local image paths or http(s) image URLs (strongly recommended for non-geometric models). In `direct=True`, pass 1 local image or mesh (.glb/.obj/.stl/.fbx).")] = None,
        views: Annotated[list[str] | dict[str, str] | None, Field(description="Multi-view mode (2-16 photos/renders of the same object from different angles, or a dict mapping `front`/`right`/`back`/`left`/`top`/`threequarter` to paths/URLs, or `'front:path'` items). Uses user PNGs directly for shape (2mini vs 2mv) and face textures with zero image-AI calls.")] = None,
        visual: Annotated[VisualName | None, Field(description="Preset controlling mesh + texture pipeline: `geometrico` (HARD-SURFACE: flat planes + crisp per-face AI painting, NO diffusion blur), `jogo` (10k tris, 1K), `realista` (20k tris, 2K), `psx`, `lowpoly`, `pixel`, `forma` (untextured).")] = None,
        project: Annotated[str | None, Field(description="Project ID or unique partial name (defaults to the most recently used project).")] = None,
        title: Annotated[str | None, Field(description="Short display name for the model in the library.")] = None,
        direct: Annotated[bool, Field(description="Use the single provided image/mesh directly as-is without AI redrawing (only when it is already an isolated front-view cutout or 3D mesh).")] = False,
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
        remove_bg: Annotated[RemoveBgMode | None, Field(description="Background removal mode: auto | always | never (for cutouts).")] = None,
        seed: Annotated[int | None, Field(ge=0, description="Deterministic random seed for shape/texture generation.")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Best-of-N 3D shape seeds to generate and rank by consensus, silhouette IoU, and defect checks (1-8; default 3 in `geometrico`, 1 otherwise).")] = None,
        batch: Annotated[bool, Field(description="Queue at lower batch priority so interactive edits jump ahead.")] = False,
        wait: Annotated[bool, Field(description="Wait for the GPU job to finish (up to `wait_timeout_s`) and return the 4-view render.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true` (default 180s).")] = 180,
        engine: Annotated[EngineName | None, Field(description="3D engine (defaults to the project's): auto = Pixal3D for textured characters/creatures when installed | hunyuan = default engine | pixal3d = second engine (better faces/sides/back, worse flat objects and text; one image, always textured, 3-8 min).")] = None,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Create a new 3D model in 3dengine.

        Tips for best quality:
        - Hard-surface props (crates, arcade cabinets, chests, furniture, screens, signs, vehicles): pass `visual='geometrico'`!
        - Characters/creatures/organic assets: provide 1-3 `reference_images` + `prompt` (or `direct=True` on an already isolated front image).
        - One standalone object per call; omit thin dangling wires/cables/chains.
        """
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
                raise ToolError("Provide `prompt` (ideally with `reference_images`), pass `views`, or set `direct=True` with an image/mesh.")
            if not text_only and not is_geo:
                raise ToolError(
                    "Without `reference_images`, organic/character models from the local 3D model tend to look generic. "
                    "Pass 1-3 `reference_images` (paths or URLs), pass `views` for multi-angle PNGs, "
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

        how = (
            f" · {len(view_items)} view(s)" if view_items
            else (f" · {len(upload_files)} ref(s)" if fields.get("guide") else "")
        )
        fields["note"] = f"(via MCP{how}) {prompt_clean}" if prompt_clean else f"(via MCP{how}) {upload_files[0][1][0]}"

        job = await backend.multipart_req("/api/jobs", fields, upload_files, timeout=300.0)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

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
            save_dir=save_dir,
        )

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
        arm_lift: Annotated[Literal["normal", "low"] | None, Field(description="Use 'low' when shoulder accessories/hair stick to arms.")] = None,
        rigid_islands: Annotated[bool, Field(description="Keep disconnected mesh islands moving rigidly as whole pieces.")] = True,
        animations: Annotated[bool, Field(description="Include test/game animations (Idle, Walk, Run, Jump, Crouch, Attack, etc.).")] = True,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders + gridded body map + poses.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Add or refine an automatic skeleton (humanoid R15, bird/chicken, or quadruped) and animations (requires Blender)."""
        body: dict[str, Any] = {"animations": animations, "rigid_islands": rigid_islands, "ai_rig": ai_rig}
        if rig_type is not None:
            body["rig_type"] = rig_type
        if regions is not None:
            for r in regions:
                follow = r.get("follow")
                if follow is not None and follow not in chatmod.FOLLOW:
                    raise ToolError(f"Invalid follow target '{follow}'. Allowed: {sorted(chatmod.FOLLOW)}")
            body["regions"] = regions
        if arm_lift is not None:
            body["arm_lift"] = arm_lift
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
    async def regenerate_model(
        job_id: Annotated[str, Field(description="Finished job ID to regenerate from its base image.")],
        mode: Annotated[Literal["variation", "quality"], Field(description="'variation' tries a new random seed; 'quality' rebuilds the 3D shape at higher octree detail.")] = "variation",
        detail: Annotated[DetailName | None, Field(description="For mode='quality': normal (256), medio (320), or alto (380, default).")] = None,
        candidates: Annotated[int | None, Field(ge=1, le=8, description="Best-of-N 3D shape candidates (1-8) to generate and select the cleanest mesh.")] = None,
        engine: Annotated[Literal["hunyuan", "pixal3d"] | None, Field(description="Rebuild with the other 3D engine (default: the engine of the source model).")] = None,
        wait: Annotated[bool, Field(description="Wait for completion and return updated renders.")] = True,
        wait_timeout_s: Annotated[int, Field(ge=5, le=1800, description="Max seconds to wait before returning `still_running: true`.")] = 180,
        ctx: Context | None = None,
    ) -> list[Any]:
        """Run a fresh seed variation or higher-resolution shape pass from a finished model's image."""
        body: dict[str, Any] = {}
        if mode == "quality":
            body["octree_resolution"] = DETAIL_RESOLUTIONS[detail or "alto"]
        if candidates is not None:
            body["candidates"] = candidates
        if engine is not None:
            body["engine"] = engine
        job = await backend.json_req("POST", f"/api/jobs/{job_id}/actions/{mode}", json_body=body)
        return await _finish_job_response(backend, job, wait=wait, wait_timeout_s=wait_timeout_s, ctx=ctx)

    # ------------------------------------------------------------------ export & lifecycle
    @mcp.tool(annotations=MUTATE)
    async def export_model(
        job_id: Annotated[str, Field(description="Finished job ID to export.")],
        output_path: Annotated[str, Field(description="Destination directory or full file path where the exported asset will be saved.")],
        fmt: Annotated[ExportFormatName, Field(description="Export format: glb, roblox (studs, <=20k tris, R15 bones), godot (meters, SkeletonProfileHumanoid), fbx_lod (Unity Humanoid + LODs + UCX), unreal (UE Mannequin bones + LODs + UCX), fbx, obj, gltf, stl, ply, usdz.")] = "glb",
    ) -> dict[str, Any]:
        """Export a finished 3D model to disk in a game-engine or DCC format."""
        raw, headers = await backend.bytes_req(f"/api/jobs/{job_id}/export/{fmt}", timeout=300.0)
        dest = Path(output_path).expanduser().resolve()
        if dest.exists() and dest.is_dir() or not dest.suffix:
            dest.mkdir(parents=True, exist_ok=True)
            m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', headers.get("content-disposition") or "")
            fname = urllib.parse.unquote(m.group(1)) if m else f"{job_id}_{fmt}{EXPORT_FORMATS[fmt][0]}"
            dest = dest / _safe_name(fname)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return {"job_id": job_id, "format": fmt, "path": str(dest), "bytes": len(raw)}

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
