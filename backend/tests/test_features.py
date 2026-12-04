"""Settings, chat edits, derived actions, text->3D validation and export (no GPU, no network)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.core.pipeline import PIPELINES, Pipeline, Stage, choose_pipeline, map_box_through_frame
from app.main import Harness, create_app
from test_queue_api import TEST_PIPELINES, dummy_spec, png_bytes, stage, wait_status

PIPES = dict(TEST_PIPELINES)
for name in ("rig_existing", "texture_existing+rig", "reprocess_existing", "image_to_3d+rig", "rgba_to_3d+rig",
             "image_to_3d_tex+rig", "text_to_3d_tex", "edit_to_3d_tex", "ref_to_3d_tex", "ref_to_3d_tex+rig",
             "geo_to_3d", "geo_to_3d_tex", "geo_to_3d_tex+rig"):
    PIPES[name] = Pipeline(name, name, (stage("X"),))


@pytest.fixture
def client(tmp_path):
    h = Harness(db_path=tmp_path / "db.sqlite", jobs_dir=tmp_path / "jobs", storage_dir=tmp_path,
                pipelines=PIPES, resolve_spec=dummy_spec)
    with TestClient(create_app(h, serve_frontend=False)) as c:
        c.harness = h
        yield c


def done_job(client, **data):
    job = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(False))}, data=data).json()
    return wait_status(client, job["id"], {"done"})


def test_pipeline_variants():
    assert choose_pipeline(None, False, texture=True) == "text_to_3d_tex"
    assert choose_pipeline("a.png", True, texture=True, rig=True) == "rgba_to_3d_tex+rig"
    assert choose_pipeline("a.glb", False, rig=True) == "mesh_postprocess+rig"
    assert PIPELINES["image_to_3d_tex+rig"].stages[-1].worker == "rig_blender"
    assert "rig_existing+rig" not in PIPELINES


def test_focus_box_follows_background_framing():
    # 1000x500 upload, object bbox = the right half; framed into a 1000 px square at 0.85
    data = {"source_size": [1000, 500], "bbox": [500, 0, 1000, 500], "size": 1000, "fg_ratio": 0.85}
    x0, y0, x1, y1 = map_box_through_frame([0.5, 0.0, 1.0, 1.0], data)
    assert x0 == pytest.approx(0.075) and x1 == pytest.approx(0.925)
    assert y0 == pytest.approx(0.075) and y1 == pytest.approx(0.925)
    assert map_box_through_frame([0.1, 0.1, 0.2, 0.2], None) == [0.1, 0.1, 0.2, 0.2]


def test_settings_mask_keys_and_keep_them(client, tmp_path):
    r = client.put("/api/settings", json={"llm": {"provider": "anthropic", "api_key": "sk-ant-secret-1234"}})
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["llm"]["api_key"] == "••••1234" and s["llm"]["has_key"] and s["status"]["llm"]
    # the masked value coming back from the UI must not overwrite the real key
    client.put("/api/settings", json={"llm": {"api_key": "••••1234", "model": "claude-opus-5-5"}})
    raw = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert raw["llm"]["api_key"] == "sk-ant-secret-1234" and raw["llm"]["model"] == "claude-opus-5-5"
    assert "secret" not in client.get("/api/settings").text
    assert client.put("/api/settings", json={"llm": {"provider": "skynet"}}).status_code == 422


def test_text_to_3d_needs_an_image_provider(client):
    r = client.post("/api/jobs", data={"prompt": "um dragão de pelúcia"})
    assert r.status_code == 422 and "Ajustes" in r.json()["detail"]
    assert client.post("/api/jobs", data={}).status_code == 422
    client.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-x"}})
    r = client.post("/api/jobs", data={"prompt": "um dragão de pelúcia", "texture": "true"})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "text_to_3d_tex" and job["title"] == "um dragão de pelúcia" and job["input_name"] is None


def test_reference_plus_text_redraws_from_the_pictures(client):
    ref = ("ref.png", png_bytes(False))
    # needs a picture, a description and an image provider
    r = client.post("/api/jobs", files={"file": ref}, data={"guide": "true", "prompt": "um golem de pedra"})
    assert r.status_code == 422 and "Ajustes" in r.json()["detail"]
    client.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-x"}})
    assert client.post("/api/jobs", data={"guide": "true", "prompt": "golem"}).status_code == 422
    assert client.post("/api/jobs", files={"file": ref}, data={"guide": "true"}).status_code == 422
    # extra pictures only in this mode, at most 3
    extra = [("refs", (f"r{k}.png", png_bytes(False))) for k in range(2)]
    assert client.post("/api/jobs", files=[("file", ref), *extra], data={"texture": "true"}).status_code == 422
    r = client.post("/api/jobs", files=[("file", ref), *extra],
                    data={"guide": "true", "prompt": "um golem de pedra musgoso", "texture": "true", "rig": "true"})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "ref_to_3d_tex+rig" and job["title"] == "um golem de pedra musgoso"
    refs = job["params"]["refs"]
    assert len(refs) == 3 and refs[0].endswith("input.png") and refs[1].endswith("ref1.png")
    assert all((client.harness.queue.job_dir(job["id"]) / name).is_file() for name in ("input.png", "ref1.png", "ref2.png"))
    assert job["params"]["prompt"] == job["params"]["description"] == "um golem de pedra musgoso"
    four = [("refs", (f"r{k}.png", png_bytes(False))) for k in range(4)]
    assert client.post("/api/jobs", files=[("file", ref), *four], data={"guide": "true", "prompt": "x"}).status_code == 422


def test_create_with_description_focus_and_rig(client):
    r = client.post("/api/jobs", files={"file": ("bicho.png", png_bytes(True))},
                    data={"description": "foca no rosto", "focus_box": "0.4,0.02,0.62,0.24", "preset": "creature",
                          "rig": "true"})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["pipeline"] == "rgba_to_3d+rig"
    assert job["params"]["focus_box"] == [0.4, 0.02, 0.62, 0.24] and job["params"]["preset"] == "creature"
    bad = client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"focus_box": "0.5,0.5,0.1,0.9"})
    assert bad.status_code == 422
    assert client.post("/api/jobs", files={"file": ("a.png", png_bytes(False))}, data={"preset": "x"}).status_code == 422


def test_actions_derive_jobs(client):
    src = done_job(client)
    r = client.post(f"/api/jobs/{src['id']}/actions/rig", json={})
    assert r.status_code == 201, r.text
    rig = r.json()
    assert rig["pipeline"] == "rig_existing" and rig["params"]["seed_from"] == "final"
    assert rig["params"]["thread"] == src["id"]
    rig_done = wait_status(client, rig["id"], {"done", "failed"})
    assert rig_done["status"] == "done", rig_done
    # rigging a rigged model again starts from the mesh before the skeleton
    again = client.post(f"/api/jobs/{rig['id']}/actions/rig", json={})
    assert again.status_code == 201, again.text
    again = again.json()
    assert again["params"]["seed_from"] == "unrigged" and again["title"] == "bicho · novo esqueleto"
    assert wait_status(client, again["id"], {"done", "failed"})["status"] == "done"
    # a rigged model keeps its skeleton when re-textured
    tex = client.post(f"/api/jobs/{rig['id']}/actions/texture", json={"description": "rosto fiel"}).json()
    assert tex["pipeline"] == "texture_existing+rig" and tex["params"]["description"] == "rosto fiel"
    assert tex["title"] == "bicho · textura"
    var = client.post(f"/api/jobs/{src['id']}/actions/variation", json={}).json()
    assert var["pipeline"] == "image_to_3d" and var["params"]["seed"] != src["params"]["seed"]
    assert client.post(f"/api/jobs/{src['id']}/actions/edit_image", json={"instruction": "chifres"}).status_code == 422
    assert client.post(f"/api/jobs/{src['id']}/actions/fly", json={}).status_code == 422


def test_chat_without_llm_uses_keywords(client):
    src = done_job(client)
    r = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "cria o esqueleto pra animar"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["action"] == "rig" and out["job"]["pipeline"] == "rig_existing" and out["via"] == "palavras-chave"
    out2 = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "coloca chifres nele"}).json()
    assert out2["action"] == "none" and "Ajustes" in out2["reply"]  # no image editor configured
    hist = client.get(f"/api/chats/{src['id']}").json()
    assert [h["role"] for h in hist] == ["user", "assistant", "user", "assistant"]
    assert hist[1]["job_id"] == out["job"]["id"]
    assert client.get("/api/chats/..%2Fetc").status_code in (404, 422)


def test_export_validation(client):
    src = done_job(client)
    assert client.get(f"/api/jobs/{src['id']}/export/dwg").status_code == 422
    assert client.get("/api/jobs/nope/export/glb").status_code == 404


def test_render_needs_a_finished_model(client):
    assert client.get("/api/jobs/nope/render").status_code == 404
    src = done_job(client)
    jobs_dir = client.harness.queue.jobs_dir
    model = (jobs_dir / (src["result"].get("model_url") or "/x").removeprefix("/files/"))
    if model.is_file():
        model.unlink()  # gone from disk: nothing to render
    assert client.get(f"/api/jobs/{src['id']}/render").status_code == 410


# ---------------------------------------------------------------- with an AI provider (local mock)
class _MockAI:
    """In-process OpenAI-compatible server: answers chat with a fixed JSON per system prompt."""

    def __init__(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = self.seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                system = body["messages"][0]["content"]
                user = body["messages"][1]["content"]
                seen.append({"system": system, "images": sum(c.get("type") == "image_url" for c in user)})
                if "transforma UMA imagem" in system:
                    out = {"focus_box": [0.4, 0.0, 0.6, 0.2], "colors": "original", "strength": 0.9, "note": "rosto"}
                elif "chifre" in json.dumps(user, ensure_ascii=False):
                    out = {"action": "edit_image", "params": {"instruction": "add horns"}, "reply": "chifres"}
                else:
                    out = {"action": "retexture", "params": {"description": "rosto fiel", "focus_box": [0.4, 0, 0.6, 0.2]},
                           "reply": "repinto"}
                data = json.dumps({"choices": [{"message": {"content": "```json\n" + json.dumps(out) + "\n```"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_chat_and_texture_plan_with_llm(client):
    mock = _MockAI()
    try:
        cfg = {"provider": "openai_compat", "model": "m", "base_url": mock.url}
        assert client.put("/api/settings", json={"llm": cfg, "image": cfg}).status_code == 200
        src = done_job(client)
        out = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "deixa o rosto igual ao desenho"}).json()
        assert out["via"] == "ia" and out["action"] == "retexture", out
        assert out["job"]["params"]["focus_box"] == [0.4, 0, 0.6, 0.2]
        assert mock.seen[-1]["images"] == 1  # the reference image goes with the message
        out2 = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "coloca chifres"}).json()
        assert out2["action"] == "edit_image" and out2["job"]["pipeline"] == "edit_to_3d_tex"
        assert out2["job"]["params"]["prompt"] == "add horns"

        from app.settings import ai

        plan = ai.plan_texture(ai.llm_config({"llm": cfg}), png_bytes(False), "foca no rosto")
        assert plan == {"note": "rosto", "focus_box": [0.4, 0.0, 0.6, 0.2], "colors": "original", "strength": 0.9}
    finally:
        mock.server.shutdown()


def test_thumbnail_upload(client):
    src = done_job(client)
    r = client.post(f"/api/jobs/{src['id']}/thumb", files={"file": ("t.png", png_bytes(False), "image/png")})
    assert r.status_code == 200, r.text
    url = r.json()["thumb_url"]
    assert url.startswith(f"/files/{src['id']}/thumb.jpg")
    assert client.get(f"/api/jobs/{src['id']}").json()["result"]["thumb_url"] == url
    assert client.get(url.split("?")[0]).status_code == 200
    bad = client.post(f"/api/jobs/{src['id']}/thumb", files={"file": ("t.png", b"not an image", "image/png")})
    assert bad.status_code == 415


def test_roblox_export_height():
    from app.jobs_api import EXPORT_FORMATS, roblox_height

    assert EXPORT_FORMATS["roblox"] == (".glb", False) and EXPORT_FORMATS["godot"] == (".glb", False)
    assert roblox_height({"height_m": 1.4}) == "5.000"
    assert roblox_height({"preset": "character"}) == "5.5"
    assert roblox_height({"preset": "object"}) == ""


def test_ai_back_flows_from_upload_to_texture_worker(client, tmp_path):
    from app.core.pipeline import _tex

    hist = {"input": {"path": tmp_path / "a.png"}, "shape_hy3d": None}
    assert "ai_back" not in _tex({}, tmp_path / "m.glb", hist)
    assert _tex({"ai_back": True}, tmp_path / "m.glb", hist)["ai_back"] is True
    src = done_job(client, ai_back="true")
    assert src["params"]["ai_back"] is True
    plain = done_job(client)
    assert plain["params"].get("ai_back") is None
    # a repaint asks for it explicitly; otherwise it inherits the original upload's choice
    tex = client.post(f"/api/jobs/{plain['id']}/actions/texture", json={"ai_back": True}).json()
    assert tex["params"]["ai_back"] is True
    tex2 = client.post(f"/api/jobs/{src['id']}/actions/texture", json={}).json()
    assert tex2["params"].get("ai_back") is True


def test_project_style_is_saved_and_capped(client):
    s = client.put("/api/settings", json={"defaults": {"project_style": "  cartoon colorido, contornos grossos  "}}).json()
    assert s["defaults"]["project_style"] == "cartoon colorido, contornos grossos"
    s = client.put("/api/settings", json={"defaults": {"project_style": "x" * 999}}).json()
    assert len(s["defaults"]["project_style"]) == 300
    # saving other sections keeps it
    s = client.put("/api/settings", json={"blender_path": ""}).json()
    assert len(s["defaults"]["project_style"]) == 300


def test_image_model_check_suggests_close_names():
    from app.settings import model_check

    cfg = {"provider": "gemini", "model": "gemini-nano-banana-2"}
    ids = ["gemini-2.5-flash", "gemini-2.5-flash-image", "gemini-nano-banana-2.1", "gemini-3-pro-image"]
    r = model_check(cfg, ids)
    assert not r["ok"] and "gemini-nano-banana-2.1" in r["msg"]
    assert model_check({**cfg, "model": "gemini-2.5-flash-image"}, ids)["ok"]


def test_image_model_typo_falls_back_to_near_identical_name(monkeypatch):
    from app.settings import ai

    seen = []

    def fake(cfg, prompt, timeout):
        seen.append(cfg["model"])
        if cfg["model"] != "gemini-nano-banana-2.1":
            raise ai.AIError("modelo ou endpoint não encontrado: models/x is not found")
        return b"png"

    monkeypatch.setattr(ai, "_generate_image", fake)
    monkeypatch.setattr(ai, "model_ids", lambda cfg, timeout=30: ["gemini-2.5-flash-image", "gemini-nano-banana-2.1"])
    cfg = {"provider": "gemini", "model": "gemini-nano-banana-2."}
    assert ai.generate_image(cfg, "x") == b"png" and cfg["model_used"] == "gemini-nano-banana-2.1"
    # a name that is not almost identical is never swapped for another model
    with pytest.raises(ai.AIError):
        ai.generate_image({"provider": "gemini", "model": "imagen-9"}, "x")
    assert seen == ["gemini-nano-banana-2.", "gemini-nano-banana-2.1", "imagen-9"]


def test_provider_key_vault_migration_vision_and_models_endpoint(client, monkeypatch):
    from pathlib import Path
    from app import settings as settingsmod
    from app.settings import ai

    storage_dir = Path(client.app.state.harness.storage_dir)
    # Seed legacy settings.json format where Google key lived only in `image` (Nano Banana)
    (storage_dir / "settings.json").write_text(
        json.dumps({
            "llm": {"provider": "openai", "api_key": "sk-old-openai-key", "model": "gpt-5-mini", "base_url": ""},
            "vision": {"provider": "none", "api_key": "", "model": "", "base_url": ""},
            "image": {"provider": "gemini", "api_key": "AIza-legacy-google-key", "model": "gemini-2.5-flash-image", "use_llm_key": True},
        }),
        encoding="utf-8",
    )
    loaded = settingsmod.load(storage_dir)
    assert loaded["providers"]["openai"]["api_key"] == "sk-old-openai-key"
    assert loaded["providers"]["gemini"]["api_key"] == "AIza-legacy-google-key"

    # Public API masks every provider key
    pub = client.get("/api/settings").json()
    assert pub["providers"]["gemini"]["has_key"] is True
    assert "AIza" not in pub["providers"]["gemini"]["api_key"]
    assert "••" in pub["providers"]["gemini"]["api_key"]

    # Configure Vision to use Google Gemini using the already-saved provider key (no re-pasting key!)
    s2 = client.put("/api/settings", json={"vision": {"provider": "gemini", "model": "gemini-2.5-flash"}}).json()
    assert s2["status"]["vision"] is True
    vcfg = ai.vision_config(settingsmod.load(storage_dir))
    assert vcfg and vcfg["provider"] == "gemini" and vcfg["api_key"] == "AIza-legacy-google-key"

    # `vision="same"` inherits llm config
    client.put("/api/settings", json={"vision": {"provider": "same", "model": ""}})
    vcfg_same = ai.vision_config(settingsmod.load(storage_dir))
    assert vcfg_same and vcfg_same["provider"] == "openai" and vcfg_same["api_key"] == "sk-old-openai-key"

    # Model listing endpoint filters text vs image models from saved provider key
    monkeypatch.setattr(
        ai,
        "model_ids",
        lambda cfg, timeout=30: [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-image",
            "imagen-3.0-generate-002",
        ],
    )
    res = client.get("/api/settings/models?provider=gemini")
    assert res.status_code == 200
    body = res.json()
    assert "gemini-2.5-flash" in body["text_models"]
    assert "gemini-2.5-flash-image" in body["image_models"]


def test_vision_rig_grid_and_adjustments(monkeypatch):
    import sys
    from pathlib import Path

    rig_dir = str(Path(__file__).resolve().parents[2] / "workers" / "rig_blender")
    workers_dir = str(Path(__file__).resolve().parents[2] / "workers")
    for d in (rig_dir, workers_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import vision_rig
    from _sdk import ai

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

    front_b = {"x0": -1.0, "x1": 1.0, "z0": 0.0, "z1": 2.0}
    side_b = {"y0": -1.0, "y1": 1.0, "z0": 0.0, "z1": 2.0}
    mesh_b = {"xmin": -0.8, "xmax": 0.8, "ymin": -0.7, "ymax": 0.7, "zmin": 0.0, "zmax": 1.8}

    monkeypatch.setattr(ai, "vision_config", lambda s: {"provider": "gemini", "api_key": "k", "model": "m", "base_url": "u"})
    monkeypatch.setattr(
        ai,
        "llm_json",
        lambda cfg, sys_p, usr_p, images=None, timeout=90: {
            "rig_type": "bird",
            "notes": "galinha de boné com asas dobradas",
            "joints": {
                "wing_hL": {"u": 0.75, "uy": 0.45, "v": 0.50},
                "head_top": {"u": 0.50, "v": 0.10},
            },
            "wing_boxes": {
                "L": {"u": [0.60, 0.85], "uy": [0.35, 0.75], "v": [0.40, 0.70]},
            },
            "extra_regions": [
                {"box": [0.35, 0.05, 0.65, 0.25], "follow": "Head"},
            ],
        },
    )

    out = vision_rig.analyze_rig_with_vision(png, png, requested_rig_type="auto", settings={"dummy": 1})
    assert vision_rig.pick_vision_rig_type("auto", out) == "bird"
    assert vision_rig.pick_vision_rig_type("humanoid", out) is None

    adj = vision_rig.extract_vision_adjustments("bird", out, front_b, side_b, mesh_b)
    assert adj["joints"]["wing_hL"] == pytest.approx((0.5, -0.1, 1.0))
    assert adj["joints"]["head_top"][1] is None  # uy omitted -> preserves depth
    assert adj["joints"]["head_top"][2] == pytest.approx(1.8)
    assert "L" in adj["wing_boxes"] and adj["wing_boxes"]["L"]["x0"] == pytest.approx(0.2)
    assert adj["extra_regions"] == [{"box": [0.35, 0.05, 0.65, 0.25], "follow": "Head"}]

    # Graceful silent fallback when vision LLM raises
    monkeypatch.setattr(ai, "llm_json", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("network error")))
    assert vision_rig.analyze_rig_with_vision(png, png, settings={"dummy": 1}) is None


def test_engine_rig_profiles_mapping():
    import sys
    from pathlib import Path
    from app.jobs_api import EXPORT_FORMATS
    from app.projects import EXPORT_OF_TARGET, TARGETS

    assert EXPORT_FORMATS["unreal"] == (".fbx", False)
    assert "unreal" in TARGETS and EXPORT_OF_TARGET["unreal"] == "unreal"

    exp_dir = str(Path(__file__).resolve().parents[2] / "workers" / "export_blender")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import rig_profiles

    hum = [
        "Root", "LowerTorso", "UpperTorso", "Head",
        "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
        "RightUpperLeg", "RightLowerLeg", "RightFoot",
    ]
    assert rig_profiles.is_humanoid_skeleton(hum) is True
    assert rig_profiles.remap_skeleton(hum, "roblox") == {}  # already R15
    godot_map = rig_profiles.remap_skeleton(hum, "godot")
    assert godot_map == {"LowerTorso": "Hips", "UpperTorso": "Spine"}
    assert rig_profiles.remap_skeleton(hum, "unity") == godot_map
    ue_map = rig_profiles.remap_skeleton(hum, "unreal")
    assert ue_map["Root"] == "root" and ue_map["LowerTorso"] == "pelvis"
    assert ue_map["UpperTorso"] == "spine_01" and ue_map["LeftUpperArm"] == "upperarm_l"
    assert ue_map["RightLowerLeg"] == "calf_r"

    # Blender `.L` / `.R` names also convert cleanly to Roblox R15
    blender_hum = ["root", "hips", "spine", "head", "upper_arm.L", "thigh.R"]
    bl_to_r15 = rig_profiles.remap_skeleton(blender_hum, "roblox")
    assert bl_to_r15 == {
        "root": "Root", "hips": "LowerTorso", "spine": "UpperTorso",
        "head": "Head", "upper_arm.L": "LeftUpperArm", "thigh.R": "RightUpperLeg",
    }

    # Creature skeletons (`bird`) preserve custom wing bones for Roblox/Godot and convert cleanly to Unreal
    bird = ["Root", "Pelvis", "Chest", "Neck", "Head", "Tail", "LeftWing", "RightWing", "LeftUpperLeg"]
    assert rig_profiles.is_humanoid_skeleton(bird) is False
    assert rig_profiles.remap_skeleton(bird, "godot") == {}
    ue_bird = rig_profiles.remap_skeleton(bird, "unreal")
    assert ue_bird["LeftWing"] == "wing_l" and ue_bird["Chest"] == "spine_02"


def test_chat_harness_multistep_plan_and_bird_keywords(client, monkeypatch):
    from app import chat as chatmod

    src = done_job(client)
    # Offline keyword planner recognizes bird rig & Unreal export
    r_bird = chatmod.plan("coloca esqueleto de galinha", src, [], {}, [])
    assert r_bird["action"] == "rig" and r_bird["params"]["rig_type"] == "bird"
    r_ue = chatmod.plan("exporta para unreal", src, [], {}, [])
    assert r_ue["action"] == "export" and r_ue["params"]["fmt"] == "unreal"

    # LLM multi-step harness executes project update + create or clean + rig sequentially
    monkeypatch.setattr(chatmod.ai, "llm_config", lambda s: {"provider": "openai", "api_key": "k", "model": "m", "base_url": "u"})
    monkeypatch.setattr(chatmod.ai, "image_config", lambda s: {"provider": "openai", "api_key": "k", "model": "m", "base_url": "u"})
    monkeypatch.setattr(
        chatmod.ai,
        "llm_json",
        lambda cfg, sys_p, usr_p, images=None, timeout=120: {
            "steps": [
                {"action": "rename", "params": {"title": "Galinha de Boné"}},
                {"action": "rig", "params": {"rig_type": "bird", "ai_rig": True}},
                {"action": "export", "params": {"fmt": "unreal"}},
            ],
            "reply": "Renomeei, vou gerar o esqueleto de galinha e preparar o export Unreal.",
        },
    )
    res = client.post(f"/api/jobs/{src['id']}/chat", json={"message": "renomeia pra Galinha de Boné, faz rig de galinha e exporta pra unreal"})
    assert res.status_code == 200
    body = res.json()
    assert body["action"] == "rig"
    assert body["planned_steps"] == 3
    assert body["job"]["pipeline"] == "rig_existing"
    assert body["job"]["params"]["rig_type"] == "bird"
    assert client.get(f"/api/jobs/{src['id']}").json()["title"] == "Galinha de Boné"
    wait_status(client, body["job"]["id"], {"done"})


def test_small_model_resilience_and_submit_text_options(client, monkeypatch):
    from _sdk import ai as sdk_ai
    from app import chat as chatmod
    from app import settings as settingsmod

    # parse_json handles trailing commas from smaller/local models
    assert sdk_ai.parse_json('{"action": "clean", "params": {"box": null,}, "reply": "ok",}')["action"] == "clean"

    # _sanitize_step drops/clamps invalid values emitted by small LLMs
    act, par = chatmod._sanitize_step(
        "rig",
        {"rig_type": "DRAGON", "arm_lift": "super", "ai_rig": 1, "regions": []},
        {"id": "j1"},
        True,
        None,
    )
    assert act == "rig" and "rig_type" not in par and "arm_lift" not in par and par["ai_rig"] is True

    act, par = chatmod._sanitize_step("reprocess", {"target_tris": 9999999, "flat": 1}, {"id": "j1"}, True, None)
    assert act == "reprocess" and par["target_tris"] == 500_000 and par["flat"] is True

    act, par = chatmod._sanitize_step("export", {"fmt": "OBJ"}, {"id": "j1"}, True, None)
    assert act == "export" and par["fmt"] == "obj"

    # list_models filters utility models (embeddings/tts/veo) out of text_models
    monkeypatch.setattr(
        settingsmod.ai,
        "model_ids",
        lambda cfg: ["gpt-4o-mini", "text-embedding-3-small", "whisper-1", "gpt-image-2", "tts-1"],
    )
    client.put("/api/settings", json={"providers": {"openai": {"api_key": "sk-test"}}})
    res = settingsmod.list_models("openai", client.harness.storage_dir)
    assert res["text_models"] == ["gpt-4o-mini"]
    assert res["image_models"] == ["gpt-image-2"]

    # Chat create inherits candidates/silhouette_refine/sheet_paint and supports visual override
    proj = client.post("/api/projects", json={"name": "Arcade", "settings": {"target": "roblox", "look": "jogo"}}).json()
    client.put("/api/settings", json={"image": {"provider": "openai", "api_key": "sk-x"}})
    monkeypatch.setattr(chatmod.ai, "llm_config", lambda s: {"provider": "openai", "api_key": "k", "model": "m", "base_url": "u"})
    monkeypatch.setattr(chatmod.ai, "image_config", lambda s: {"provider": "openai", "api_key": "k", "model": "m", "base_url": "u"})
    monkeypatch.setattr(
        chatmod.ai,
        "llm_json",
        lambda cfg, sys_p, usr_p, images=None, timeout=120: {
            "action": "create",
            "params": {"prompt": "fliperama retrô", "title": "Fliperama", "visual": "geometrico"},
            "reply": "Criando em modo geométrico.",
        },
    )
    c_res = client.post(f"/api/projects/{proj['id']}/chat", json={"message": "cria um fliperama retrô"}).json()
    c_job = c_res["job"]
    assert c_job["params"]["paint"] == "faces"
    assert c_job["params"]["candidates"] == 3
    assert c_job["params"]["sheet_paint"] is True
    assert c_job["params"]["silhouette_refine"] is True
    wait_status(client, c_job["id"], {"done"})


def test_openai_compat_json_mode_fallback(monkeypatch):
    from _sdk import ai as sdk_ai

    calls = []

    def fake_post(url, body, headers, timeout, content_type="application/json"):
        calls.append(dict(body))
        if "response_format" in body:
            raise sdk_ai.AIError("erro HTTP 400: response_format is not supported")
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    monkeypatch.setattr(sdk_ai, "_post", fake_post)
    cfg = {"provider": "openai_compat", "api_key": "", "model": "qwen2.5", "base_url": "http://127.0.0.1:11434/v1"}
    out = sdk_ai.llm_json(cfg, "sys", "usr")
    assert out == {"ok": True}
    assert len(calls) == 2 and "response_format" in calls[0] and "response_format" not in calls[1]


def test_ollama_unload_local_models_and_schema_order(monkeypatch):
    from _sdk import ai as sdk_ai

    assert sdk_ai.ollama_native_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434"
    # Cloud providers trigger zero network probes
    assert sdk_ai.unload_local_models({"llm": {"provider": "openai", "api_key": "sk-1"}}) == []

    posts = []
    gets = []

    def fake_get(url, headers, timeout):
        gets.append(url)
        return {"models": [{"name": "qwen2.5vl:7b"}, {"name": "qwen2.5vl:7b"}]}

    def fake_post(url, body, headers, timeout, content_type="application/json"):
        posts.append((url, dict(body)))
        return {"done": True}

    monkeypatch.setattr(sdk_ai, "_get", fake_get)
    monkeypatch.setattr(sdk_ai, "_post", fake_post)
    freed = sdk_ai.unload_local_models({
        "llm": {"provider": "openai_compat", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b"},
        "vision": {"provider": "same"},
    })
    assert gets == ["http://127.0.0.1:11434/api/ps"]
    assert posts == [("http://127.0.0.1:11434/api/generate", {"model": "qwen2.5vl:7b", "keep_alive": 0})]
    assert freed == ["qwen2.5vl:7b"]

    # SchemaTax mitigation: observation field ("note") must precede decision fields in PLAN_SYSTEM & prompt
    seen_prompts = []

    def fake_llm_json(cfg, system, user, images=None, timeout=120):
        seen_prompts.append((system, user))
        return {"note": "rosto frontal", "focus_box": [0.3, 0.1, 0.7, 0.4], "colors": "original", "strength": 1.0}

    monkeypatch.setattr(sdk_ai, "llm_json", fake_llm_json)
    plan = sdk_ai.plan_texture({"provider": "openai_compat", "model": "m"}, b"png", "foca no rosto", "character")
    assert plan["note"] == "rosto frontal" and plan["focus_box"] == [0.3, 0.1, 0.7, 0.4]
    sys_txt, usr_txt = seen_prompts[0]
    assert sys_txt.index("- note:") < sys_txt.index("- focus_box:")
    assert usr_txt.index('"note":') < usr_txt.index('"focus_box":')
    assert usr_txt.count("foca no rosto") >= 2  # repeated once for non-reasoning local models


def test_queue_unloads_local_vram_before_gpu_stage(tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path
    from app import settings as settingsmod
    from app.core.db import JobStore
    from app.core.events import EventBus
    from app.core.pipeline import Pipeline, Stage
    from app.core.queue import JobQueue
    from app.workers.manager import Outcome, StageResult, WorkerSpec

    storage = tmp_path / "storage"
    jobs_dir = storage / "jobs"
    jobs_dir.mkdir(parents=True)
    settingsmod.update({"llm": {"provider": "openai_compat", "base_url": "http://127.0.0.1:11434/v1"}}, storage)

    events_order = []

    def fake_unload(cfg):
        events_order.append(("unload", (cfg.get("llm") or {}).get("provider")))
        return ["qwen2.5vl:7b"]

    monkeypatch.setattr(settingsmod.ai, "unload_local_models", fake_unload)

    class _FakeMgr:
        async def run_stage(self, spec, stage_dir, params, on_event):
            events_order.append(("stage", spec.name))
            out = Path(stage_dir) / "out.glb"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"glTF")
            return StageResult(
                worker=spec.name, outcome=Outcome.OK, exit_code=0, duration_s=0.01,
                peak_ram_mb=10, peak_commit_mb=10,
                data={}, artifacts=[{"path": str(out), "kind": "mesh/glb"}],
            )

    store = JobStore(tmp_path / "db.sqlite")
    pipes = {"p": Pipeline("p", "p", (Stage("shape_hy3d", "Forma 3D", lambda p, prev, hist: {}),))}
    q = JobQueue(
        store, _FakeMgr(), EventBus(), jobs_dir, pipelines=pipes,
        resolve_spec=lambda n: WorkerSpec(name=n, python=Path("py"), entry=Path("e.py")),
    )
    job_id = "j1"
    (jobs_dir / job_id).mkdir(parents=True)
    (jobs_dir / job_id / "in.png").write_bytes(png_bytes(False))
    job = q.submit(job_id, "p", {}, input_name="in.png")

    asyncio.run(q._run_job(job))
    assert events_order == [("unload", "openai_compat"), ("stage", "shape_hy3d")]


def test_texture_render_guide_and_flow_on_oblique_camera():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    import sys
    from pathlib import Path
    from PIL import Image

    tex_dir = str((Path(__file__).resolve().parents[2] / "workers" / "texture_hy3d"))
    if tex_dir not in sys.path:
        sys.path.insert(0, tex_dir)
    import reference

    H, W = 64, 64

    class _FakeRender:
        def __init__(self):
            self.pos_idx = torch.zeros((1, 3), dtype=torch.int64)
            self.uv_idx = torch.zeros((1, 3), dtype=torch.int64)
            self.vtx_uv = torch.zeros((3, 2), dtype=torch.float32)

        def get_pos_from_mvp(self, elev, azim, *a):
            return (elev, azim), (elev, azim)

        def raster_rasterize(self, pos_clip, pos_idx, resolution=(64, 64)):
            Rh, Rw = resolution
            rast = torch.zeros((1, Rh, Rw, 4), dtype=torch.float32)
            # oblique camera shifts the visible square slightly to confirm azim/elev are used
            dx = int(round(pos_clip[1] / 10))
            x0, x1 = max(2, Rw // 4 + dx), min(Rw - 2, 3 * Rw // 4 + dx)
            rast[0, Rh // 4 : 3 * Rh // 4, x0:x1, 3] = 1.0
            return rast, pos_clip

        def raster_interpolate(self, vtx_uv, rast, uv_idx):
            _, Rh, Rw, _ = rast.shape
            ys = torch.linspace(0.0, 1.0, Rh).view(1, Rh, 1, 1).expand(1, Rh, Rw, 1)
            xs = torch.linspace(0.0, 1.0, Rw).view(1, 1, Rw, 1).expand(1, Rh, Rw, 1)
            return torch.cat([xs, ys], dim=-1), None

    tex = torch.zeros((H, W, 3), dtype=torch.float32)
    tex[..., 0] = 0.2
    tex[..., 1] = 0.6
    tex[..., 2] = 0.9
    guide = reference.render_guide(_FakeRender(), tex, azim=30, elev=20, R=64)
    assert isinstance(guide, Image.Image) and guide.size == (64, 64)
    # Corners outside silhouette must be pure white (255, 255, 255) and interior painted
    assert guide.getpixel((0, 0)) == (255, 255, 255)
    assert guide.getpixel((38, 32))[2] > 200
