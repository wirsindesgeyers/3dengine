"""Modular skeleton archetypes (`detect`, `joints`, `bones`, `weights`, `clips`)."""

from __future__ import annotations

from typing import Any, Callable, Protocol

from . import arachnid, bird, floating, humanoid, quadruped, serpent, winged_humanoid


class Archetype(Protocol):
    NAME: str
    ROLL_TYPE: str

    def detect(self, ctx: Any) -> dict | None: ...
    def joints(self, ctx: Any, detected_info: dict | None = None) -> dict: ...
    def bones(self, ctx: Any, rig_info: dict, add_bone: Callable) -> None: ...
    def torso_bone(self, ctx: Any, rig_info: dict, z: float, y: float | None = None) -> str: ...
    def weights(self, wctx: Any, prepare: bool = False): ...
    def clips(self, ctx: Any, rig_info: dict, anim: Any) -> tuple[list[str], list[tuple[str, int]]]: ...
    def pose_camera_setup(self, ctx: Any, rig_info: dict, cam: Any, frame_fn: Callable) -> float | None: ...


ARCHETYPES: dict[str, Any] = {
    "humanoid": humanoid,
    "bird": bird,
    "quadruped": quadruped,
    "serpent": serpent,
    "floating": floating,
    "winged_humanoid": winged_humanoid,
    "arachnid": arachnid,
}

REQUIRED_HOOKS = ("detect", "joints", "bones", "weights", "clips", "torso_bone")


def _apply_vision(ctx, info: dict, vision_data: dict | None, vision_rt: str | None) -> dict:
    import vision_rig
    from mathutils import Vector

    if vision_data and info["rig_type"] == "serpent":  # centerline is measured; only keep the AI note
        note = str(vision_data.get("notes") or "").strip()
        if note:
            info["notes"].insert(0, note[:140])
        info["vision_used"] = bool(vision_rt)
        return info
    if vision_data:
        adj = vision_rig.extract_vision_adjustments(info["rig_type"], vision_data, ctx.MAP, ctx.SMAP, ctx.MESH_BOUNDS)
        applied_j = 0
        for jname, (jx, jy, jz) in adj["joints"].items():
            if jname in info["joints"]:
                cur = info["joints"][jname]
                info["joints"][jname] = Vector((jx, cur.y if jy is None else jy, jz))
                applied_j += 1
        if adj["wing_boxes"]:
            info["wing_boxes"] = adj["wing_boxes"]
        if adj["extra_regions"]:
            info["extra_regions"] = adj["extra_regions"]
        for n in adj["notes"]:
            if n not in info["notes"]:
                info["notes"].insert(0, n)
        info["vision_used"] = bool(vision_rt or applied_j or adj["wing_boxes"] or adj["extra_regions"])
        if applied_j and info["rig_type"] == "humanoid" and info.get("pose"):
            # the arms may have moved: the pose the clips start from is read again from the joints that are used
            info["pose"] = humanoid.pose_report(info["joints"], info.get("detected"))
    return info


def choose_rig(ctx, vision_data: dict | None = None) -> tuple[Any, dict]:
    """Select an archetype automatically (or honor explicit `rig_type`) and return `(archetype, rig_info)`."""
    import vision_rig

    req = str(ctx.params.get("rig_type") or "auto").lower()
    vision_rt = vision_rig.pick_vision_rig_type(req, vision_data)
    eff_req = vision_rt or req

    def finish(arch, info):
        return arch, _apply_vision(ctx, info, vision_data, vision_rt)

    if eff_req in ARCHETYPES:
        arch = ARCHETYPES[eff_req]
        return finish(arch, arch.joints(ctx))

    # Auto selection order: serpent -> quadruped -> humanoid/bird check -> humanoid
    serp_hit = serpent.detect(ctx)
    if serp_hit is not None:
        return finish(serpent, serpent.joints(ctx, serp_hit))

    quad_hit = quadruped.detect(ctx)
    if quad_hit is not None:
        return finish(quadruped, quadruped.joints(ctx, quad_hit))

    hum_probe = humanoid.detect(ctx)
    bird_hit = bird.detect(ctx, humanoid_probe=hum_probe)
    if bird_hit is not None:
        return finish(bird, bird.joints(ctx, bird_hit))

    return finish(humanoid, humanoid.joints(ctx, hum_probe))
