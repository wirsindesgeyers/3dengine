"""Auto-rig a generated 3D character or creature (Blender headless).

    blender -b --factory-startup --python rig.py -- <in.glb> <out.glb> <params.json>

Modular skeleton archetypes live under `workers/rig_blender/archetypes/<name>.py`, each
exposing `detect()`, `joints()`, `bones()`, `torso_bone()`, `weights()`, and `clips()`:
  - `humanoid`: R15-compatible biped (LowerTorso, UpperTorso, Head, Left/Right arms & legs)
  - `bird`: Avian biped (Pelvis, Chest, Neck, Head, Tail, Left/Right wings & legs)
  - `quadruped`: 4-legged creature (Pelvis, Spine, Chest, Neck, Head, TailBase/Tip, 4x 3-bone legs)
  - `serpent`: limbless body (Head + 14-28 Body bones along geodesic centerline)

Prints one line `RIG_RESULT {json}` with the chosen rig_type, joints, clips, and diagnostics.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKERS = os.path.dirname(_HERE)
for _p in (_HERE, _WORKERS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vision_rig  # noqa: E402
from archetypes import choose_rig  # noqa: E402
from rig_anim import AnimBuilder  # noqa: E402
from rig_geom import (  # noqa: E402
    RigContext,
    frame_camera,
    render_gridded_png_bytes,
    render_png,
    render_setup,
)
from rig_weights import (  # noqa: E402
    SkinContext,
    apply_regions,
    cut_bridges,
    evaluate_rig_quality,
    rigid_islands,
    smooth_weights_along_edges,
)

argv = sys.argv[sys.argv.index("--") + 1 :]
IN, OUT = argv[0], argv[1]
PARAMS = json.loads(open(argv[2], encoding="utf-8").read()) if len(argv) > 2 else {}

CLIP_GROUP = {
    "Idle": "move", "Walk": "move", "Run": "move", "Fly": "move", "Jump": "move", "Crouch": "move",
    "StrafeLeft": "move", "StrafeRight": "move", "Carry": "move", "Swim": "move",
    "Sidewinding": "move", "Concertina": "move",
    "Attack": "action", "Kick": "action", "Hit": "action", "Fall": "action", "Die": "action",
    "Land": "action", "Block": "action", "Interact": "action", "Sit": "move",
    "RangeOfMotion": "test",
}
ONE_SHOT = {"Fall", "Die", "Jump", "Land", "Attack", "Kick", "Hit", "Interact"}  # the rest loop


def add_sockets(rig, rig_type: str, H: float) -> list[dict]:
    """Attach standard game-engine socket Empties directly to skeleton bones so weapons, hats and
    backpacks snap cleanly in Roblox/Godot/Unity/Unreal."""
    import bpy

    specs = (
        [
            ("HandR_Grip", "RightHand", (0.0, 0.0, 0.0)),
            ("HandL_Grip", "LeftHand", (0.0, 0.0, 0.0)),
            ("Head_Hat", "Head", (0.0, 0.06 * H, 0.0)),
            ("Back_Mount", "UpperTorso", (0.0, 0.0, 0.09 * H)),
        ]
        if rig_type in ("humanoid", "winged_humanoid")
        else [
            ("Head_Hat", "Head", (0.0, 0.04 * H, 0.0)),
            ("Back_Mount", "Chest", (0.0, 0.0, 0.08 * H)),
        ]
    )
    created: list[dict] = []
    for sname, bname, offset in specs:
        if bname not in rig.data.bones or sname in bpy.data.objects:
            continue
        emp = bpy.data.objects.new(sname, None)
        emp.empty_display_type = "ARROWS"
        emp.empty_display_size = max(0.03, 0.04 * H)
        bpy.context.collection.objects.link(emp)
        emp.parent = rig
        emp.parent_type = "BONE"
        emp.parent_bone = bname
        emp.location = offset
        created.append({"name": sname, "bone": bname})
    return created


def measure_foot_contact(rig, actions: list[str], floor_z: float, H: float) -> dict | None:
    """Measure floor penetration and horizontal foot sliding across Walk/Run/Idle cycles."""
    import bpy

    bones = [b for b in ("LeftFoot", "RightFoot") if b in rig.pose.bones]
    target_clips = [c for c in ("Idle", "Walk", "Run") if c in actions and c in bpy.data.actions]
    if not bones or not target_clips or H <= 1e-6:
        return None
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    worst_pen = 0.0
    worst_slide = 0.0
    by_clip: dict[str, dict] = {}
    prev_action = rig.animation_data.action if rig.animation_data else None
    try:
        for cname in target_clips:
            act = bpy.data.actions[cname]
            rig.animation_data.action = act
            f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
            step = max(1, (f1 - f0) // 16)
            samples = {b: [] for b in bones}
            for f in range(f0, f1 + 1, step):
                scene.frame_set(f)
                deps.update()
                erig = rig.evaluated_get(deps)
                mw = erig.matrix_world
                for b in bones:
                    pos = mw @ erig.pose.bones[b].head
                    samples[b].append((float(pos.x), float(pos.y), float(pos.z)))
            clip_pen = 0.0
            clip_slide = 0.0
            for b in bones:
                pts = samples[b]
                if not pts:
                    continue
                min_z = min(p[2] for p in pts)
                clip_pen = max(clip_pen, max(0.0, floor_z - min_z) / H)
                ground_band = min_z + 0.03 * H
                prev_p = None
                for p in pts:
                    if p[2] <= ground_band:
                        if prev_p is not None:
                            clip_slide = max(clip_slide, math.hypot(p[0] - prev_p[0], p[1] - prev_p[1]) / H)
                        prev_p = p
                    else:
                        prev_p = None
            worst_pen = max(worst_pen, clip_pen)
            worst_slide = max(worst_slide, clip_slide)
            by_clip[cname] = {"floor_penetration_h": round(clip_pen, 4), "foot_slide_h": round(clip_slide, 4)}
    finally:
        if rig.animation_data:
            rig.animation_data.action = prev_action
        scene.frame_set(1)
    return {
        "floor_penetration_h": round(worst_pen, 4),
        "foot_slide_h": round(worst_slide, 4),
        "ok": worst_pen <= 0.035 and worst_slide <= 0.14,
        "clips": by_clip,
    }


def log(msg: str) -> None:
    print(f"RIG_LOG {msg}", flush=True)


def _import_body():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=IN, merge_vertices=True)  # UV seams would split the skin
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            for m in [m for m in o.modifiers if m.type == "ARMATURE"]:
                o.modifiers.remove(m)
            o.vertex_groups.clear()
            if o.parent and o.parent.type == "ARMATURE":
                mw = o.matrix_world.copy()
                o.parent = None
                o.matrix_world = mw
    for o in [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]:
        bpy.data.objects.remove(o, do_unlink=True)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("no mesh in input")
    for o in bpy.context.scene.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    for o in meshes:
        if o.parent:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    if len(meshes) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.context.scene.objects):
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    body.name = "Body"
    return body


VISION_CALLS: list[bool] = []  # every paid request, also one whose answer a retry later dropped


def _run_vision_rig(ctx: RigContext, cam):
    guidance = ctx.params.get("guidance")
    if isinstance(guidance, dict) and guidance:
        # the calling agent already looked at the model and says where things are: same schema as the vision AI's
        # answer, validated and clamped the same way, but free (no request is made)
        log(f"guidance from the agent: type={guidance.get('rig_type')}, joints={len(guidance.get('joints') or {})}, "
            f"wing_boxes={list((guidance.get('wing_boxes') or {}).keys())}, regions={len(guidance.get('extra_regions') or [])}")
        return guidance
    req = str(ctx.params.get("rig_type") or "auto").lower()
    preset = str(ctx.params.get("preset") or "").lower()
    if not ctx.params.get("ai_rig", True) or cam is None:
        return None
    from _sdk import ai

    settings = ai.load_settings()
    if not ai.vision_config(settings):
        return None
    try:
        front_bytes = render_gridded_png_bytes(
            cam, ctx, ctx.MAP["x0"], ctx.MAP["x1"], ctx.MAP["z0"], ctx.MAP["z1"], 0.0,
            "FRONT u=X v=Z", ctx.out + ".vfront.png", size=512,
        )
        side_bytes = render_gridded_png_bytes(
            cam, ctx, ctx.SMAP["y0"], ctx.SMAP["y1"], ctx.SMAP["z0"], ctx.SMAP["z1"], 90.0,
            "SIDE u=Y(front->back) v=Z", ctx.out + ".vside.png", size=512,
        )
        VISION_CALLS.append(True)
        res = vision_rig.analyze_rig_with_vision(
            front_bytes, side_bytes,
            requested_rig_type=req, preset=preset,
            ref_images=ctx.params.get("ref_images") or [],
            settings=settings,
        )
        if res:
            log(f"vision_rig: type={res.get('rig_type')}, joints={len(res.get('joints') or {})}, "
                f"wing_boxes={list((res.get('wing_boxes') or {}).keys())}, regions={len(res.get('extra_regions') or [])}")
        return res
    except Exception as e:
        log(f"vision_rig skipped: {e}")
        return None


def _quality_rank(q: dict | None) -> tuple:
    if not q:
        return (2, 999.0, 999.0, 999.0)
    return (
        0 if q.get("ok") else 1,
        float(q.get("torn_pct", 999.0)),
        float(q.get("stretch_max", 999.0)),
        float(q.get("bleed_pct", 999.0)),
    )


def _choose_retry(first_res: dict, base_params: dict, cached_vision: dict | None):
    if not base_params.get("auto_retry", True) or not base_params.get("animations", True):
        return None
    rt = first_res.get("rig_type")
    if first_res.get("vision_rig") and rt != "serpent" and not base_params.get("guidance"):
        return ({**base_params, "ai_rig": False}, None, "sem ajustes da IA de visão")
    if rt == "serpent":
        if base_params.get("serpent_skin") == "heat":
            return ({**base_params, "serpent_skin": "spine"}, cached_vision, "pele pela coluna geodésica")
        if float(base_params.get("serpent_amp_scale", 1.0)) > 0.7:
            return ({**base_params, "serpent_amp_scale": 0.65}, cached_vision, "amplitude reduzida das ondas")
        return None
    cur_passes = int(base_params.get("smooth_weights_passes", 0))
    nxt = {
        **base_params,
        "arm_lift": "low",
        "smooth_weights_passes": max(2, cur_passes),
        "voxel_div": min(int(base_params.get("voxel_div", 200)), 140),
    }
    if nxt == base_params:
        return None
    return (nxt, cached_vision, "elevação suave e pesos suavizados nas bordas")


def _run_attempt(params: dict, cached_vision: dict | None, *, use_cached_vision: bool) -> tuple[dict, dict | None]:
    body = _import_body()
    ctx = RigContext(body, params, OUT, log)
    cam = render_setup()

    vision_data = cached_vision if use_cached_vision else _run_vision_rig(ctx, cam)
    arch, rig_info = choose_rig(ctx, vision_data)
    rig_type = rig_info["rig_type"]
    detected = rig_info["detected"]
    notes = rig_info["notes"]
    joints = rig_info["joints"]
    log(f"rig_type={rig_type}, detected={detected}, notes={notes}")

    # ------------------------------------------------------------------ armature construction
    arm_data = bpy.data.armatures.new("Armature")
    rig = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent=None, connect=False, deform=True):
        b = eb.new(name)
        b.head, b.tail = head, tail
        if (tail - head).length < 1e-4:
            b.tail = head + Vector((0, 0, 0.01 * ctx.H))
        b.use_deform = deform
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    arch.bones(ctx, rig_info, add_bone)
    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type=arch.ROLL_TYPE)
    bpy.ops.object.mode_set(mode="OBJECT")

    # ------------------------------------------------------------------ skinning + weight clean-up
    wctx = SkinContext(ctx, rig, rig_info, arch)
    heat_ok = arch.weights(wctx, prepare=True)

    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE")

    missing_count = wctx.fill_missing_by_distance()
    log(f"weights: heat={'ok' if heat_ok else 'failed'}, filled {missing_count}/{wctx.nv} vertices by distance")

    wctx.read_groups()
    arch.weights(wctx, prepare=False)

    islands_n = (0, 0)
    if params.get("rigid_islands", True):
        islands_n = rigid_islands(wctx)
        log(f"loose pieces: {islands_n[0]} follow where they attach ({islands_n[1]} vertices)")
    regions_done = apply_regions(wctx, (rig_info.get("extra_regions") or []) + (params.get("regions") or []))
    if regions_done:
        log(f"regions: {', '.join(regions_done)}")
    changed = np.where(np.abs(wctx.W - wctx.W_START).sum(1) > 1e-6)[0]
    seam_passes = int(params.get("seam_smooth_passes", 4))
    if len(changed) and seam_passes > 0:
        # the clean-ups hand weight from one bone to another in blocks: blur the edge of what they changed
        # so the skin has no hard seam there
        smooth_weights_along_edges(wctx, passes=seam_passes, only=changed, rings=3, write=False)
        changed = np.where(np.abs(wctx.W - wctx.W_START).sum(1) > 1e-6)[0]
    wctx.write_weights(changed, wctx.W_START)
    smooth_passes = int(params.get("smooth_weights_passes", 0))
    if smooth_passes > 0:
        smoothed = smooth_weights_along_edges(wctx, passes=smooth_passes)
        log(f"smoothed weights along edges: {smoothed} vertices ({smooth_passes} passes)")

    # ------------------------------------------------------------------ pictures for AI inspection
    if params.get("body_map_png"):
        try:
            if cam is None:
                cam = render_setup()
            if cam:
                frame_camera(cam, ctx, ctx.MAP["x0"], ctx.MAP["x1"], ctx.MAP["z0"], ctx.MAP["z1"])
                render_png(params["body_map_png"], 768)
                if params.get("side_map_png"):
                    frame_camera(cam, ctx, ctx.SMAP["y0"], ctx.SMAP["y1"], ctx.SMAP["z0"], ctx.SMAP["z1"], yaw_deg=90.0)
                    render_png(params["side_map_png"], 768)
                if params.get("back_map_png"):
                    frame_camera(cam, ctx, ctx.MAP["x0"], ctx.MAP["x1"], ctx.MAP["z0"], ctx.MAP["z1"], yaw_deg=180.0)
                    render_png(params["back_map_png"], 768)
        except Exception as e:
            log(f"body map failed: {e}")

    # ------------------------------------------------------------------ test animations
    actions: list[str] = []
    pose_frames: list[tuple[str, int]] = []
    rig_quality = None
    scene = bpy.context.scene

    if params.get("animations", True):
        neutral_fn = getattr(arch, "neutral_pose", None)
        neutral = neutral_fn(ctx, rig_info) if neutral_fn else {}
        if neutral:
            log(f"pose: {rig_info['pose']['arms']} ({rig_info['pose']['arm_angle_deg']}); clips start from the arms hanging")
        anim = AnimBuilder(
            rig, ctx.H,
            low_lift=(params.get("arm_lift") == "low"),
            neutral_dirs=neutral,
            intensity=float(params.get("anim_intensity", 1.0)),
        )
        actions, pose_frames = arch.clips(ctx, rig_info, anim)
        AnimBuilder.finish_actions(actions)

        bpy.ops.object.mode_set(mode="OBJECT")
        if params.get("cut_bridges", True):
            try:
                torn_n = cut_bridges(wctx, actions)
                if torn_n:
                    log(f"bridges cut: {torn_n[0]} triangles torn by the animations removed, "
                        f"{torn_n[1]} loose pieces now follow one bone")
                    notes.append("pontes entre membros cortadas")
            except Exception as e:
                log(f"bridge check failed: {e}")

        rig_quality = evaluate_rig_quality(body, rig, actions, log)

        if cam and params.get("poses_png"):
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
                pad = 0.25 * ctx.H
                span = max(ctx.MAP["x1"] - ctx.MAP["x0"], ctx.Y_SPAN)
                yaw = 0.0 if rig_type == "humanoid" else 36.0
                frame_camera(
                    cam, ctx, ctx.cx - span / 2 - pad, ctx.cx + span / 2 + pad,
                    ctx.MAP["z0"] - 0.05 * ctx.H, ctx.MAP["z1"] + pad, yaw_deg=yaw,
                )
                arch.pose_camera_setup(ctx, rig_info, cam, frame_camera)
                tiles = []
                for name, frame in pose_frames:
                    rig.animation_data.action = bpy.data.actions[name]
                    scene.frame_set(frame)
                    tile = params["poses_png"] + f".{name}.png"
                    render_png(tile, 384)
                    tiles.append(tile)
                imgs = [np.array(bpy.data.images.load(t).pixels[:]).reshape(384, 384, 4) for t in tiles]
                strip = bpy.data.images.new("poses", 384 * len(imgs), 384)
                strip.pixels = np.concatenate(imgs, axis=1).ravel()
                strip.filepath_raw = params["poses_png"]
                strip.file_format = "PNG"
                strip.save()
                for t in tiles:
                    os.remove(t)
                scene.frame_set(1)
            except Exception as e:
                log(f"pose pictures failed: {e}")
        rig.animation_data.action = bpy.data.actions["Idle"]
        for name in actions:
            tr = rig.animation_data.nla_tracks.new()
            tr.name = name
            tr.strips.new(name, 1, bpy.data.actions[name])
        rig.animation_data.action = None
        bpy.ops.object.mode_set(mode="OBJECT")

    # ------------------------------------------------------------------ sockets & foot-contact QA
    sockets: list[dict] = []
    foot_contact = None
    try:
        sockets = add_sockets(rig, rig_type, ctx.H)
    except Exception as e:
        log(f"sockets failed: {e}")
    if actions and rig_type == "humanoid":
        try:
            foot_contact = measure_foot_contact(rig, actions, float(ctx.zmin), ctx.H)
            if foot_contact:
                log(f"foot contact: pen={foot_contact['floor_penetration_h']:.3f}H "
                    f"slide={foot_contact['foot_slide_h']:.3f}H ok={foot_contact['ok']}")
        except Exception as e:
            log(f"foot contact check failed: {e}")

    # ------------------------------------------------------------------ export
    for o in list(bpy.context.scene.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=OUT,
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_force_sampling=True,
        export_def_bones=False,
    )

    res = {
        "rig_type": rig_type,
        "vision_rig": bool(rig_info.get("vision_used")),
        "bones": len(arm_data.bones),
        "sockets": sockets,
        "detected": detected,
        "notes": notes,
        "heat_weights": heat_ok,
        "distance_filled": missing_count,
        "vertices": wctx.nv,
        "animations": actions,
        "clips": [{"name": n, "group": CLIP_GROUP.get(n, "gesture"), "loop": n not in ONE_SHOT,
                   "frames": int(bpy.data.actions[n].frame_range[1])} for n in actions],
        "height": round(float(ctx.H), 4),
        "joints": {k: [round(x, 4) for x in v[:]] for k, v in joints.items() if isinstance(v, Vector)},
        "body_map": {k: round(v, 5) for k, v in ctx.MAP.items()},
        "side_map": {k: round(v, 5) for k, v in ctx.SMAP.items()},
        "guided": bool(params.get("guidance")),
        "poses": [n for n, _ in pose_frames] if actions else [],
        "loose_pieces": int(islands_n[0]),
        "regions": regions_done,
        "arm_lift": params.get("arm_lift") or "normal",
        **({"body_pose": rig_info["pose"]} if rig_info.get("pose") else {}),
        **({"rig_quality": rig_quality} if rig_quality is not None else {}),
        **({"foot_contact": foot_contact} if foot_contact is not None else {}),
    }
    return res, vision_data


def main() -> None:
    final, vision_data = _run_attempt(PARAMS, None, use_cached_vision=False)
    q1 = final.get("rig_quality")
    if isinstance(q1, dict) and not q1.get("ok"):
        plan = _choose_retry(final, PARAMS, vision_data)
        if plan is not None:
            retry_params, retry_vision, reason = plan
            log(f"auto-retry triggered ({reason}): stretch={q1.get('stretch_max')}x, "
                f"torn={q1.get('torn_pct')}%, bleed={q1.get('bleed_pct')}%")
            watched = [OUT] + [p for p in (PARAMS.get("body_map_png"), PARAMS.get("side_map_png"), PARAMS.get("back_map_png"), PARAMS.get("poses_png")) if p]
            backups = {}
            for p in watched:
                if os.path.exists(p):
                    bak = p + ".try1"
                    os.replace(p, bak)
                    backups[p] = bak
            res2, _ = _run_attempt(retry_params, retry_vision, use_cached_vision=True)
            q2 = res2.get("rig_quality")
            improved = _quality_rank(q2) < _quality_rank(q1)
            if improved:
                for bak in backups.values():
                    if os.path.exists(bak):
                        os.remove(bak)
                final = res2
                final["notes"].append(f"re-tentativa automática melhorou o rig ({reason})")
            else:
                for p, bak in backups.items():
                    if os.path.exists(bak):
                        os.replace(bak, p)
                final["notes"].append(f"re-tentativa automática mantida na versão inicial ({reason})")
            if isinstance(final.get("rig_quality"), dict):
                final["rig_quality"]["retried"] = True
                final["rig_quality"]["retry_improved"] = improved
                final["rig_quality"]["retry_reason"] = reason
                final["rig_quality"]["first_attempt"] = {
                    "stretch_max": q1.get("stretch_max"),
                    "torn_pct": q1.get("torn_pct"),
                    "bleed_pct": q1.get("bleed_pct"),
                }

    final["vision_calls"] = len(VISION_CALLS)
    print("RIG_RESULT " + json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
