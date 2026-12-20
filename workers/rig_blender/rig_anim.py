"""Pose-mode animation builder helpers for headless Blender rigging.

The clips are written for a body whose arms hang at its sides. A model that comes in a T- or A-pose has the
arms out in its rest pose, so the builder takes a *neutral pose*: bones that must hang (`neutral_dirs`, the
upper arms) are turned to that direction first, and every clip is keyed on top of it. A hanging arm needs no
neutral pose, so the clips of such a model come out exactly as before.
"""

from __future__ import annotations

import math


class AnimBuilder:
    """World-axis keyframing helper bound to a Blender Armature in POSE mode."""

    X = (1, 0, 0)
    Y = (0, 1, 0)
    Z = (0, 0, 1)

    def __init__(self, rig, H: float, low_lift: bool = False, neutral_dirs: dict | None = None,
                 intensity: float = 1.0) -> None:
        import bpy

        self.rig = rig
        self.scene = bpy.context.scene
        self.H = H
        self.low = low_lift
        self.intensity = max(0.4, min(1.8, float(intensity)))
        self.scene.render.fps = 30
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        self.pb = rig.pose.bones
        for p in self.pb:
            p.rotation_mode = "QUATERNION"
        self._init_neutral(neutral_dirs or {})

    # ------------------------------------------------------------------ neutral pose
    def _rest(self, name: str):
        return self.rig.data.bones[name].matrix_local.to_quaternion()

    def _init_neutral(self, neutral_dirs: dict) -> None:
        """`N[b]`: world rotation that takes bone b from its rest direction to its neutral direction.
        `PP[b]`: the pose rotation its parent already carries (neutral poses of the ancestors)."""
        from mathutils import Quaternion, Vector

        self.N: dict[str, Quaternion] = {}
        for name, target in neutral_dirs.items():
            if name not in self.rig.data.bones:
                continue
            b = self.rig.data.bones[name]
            cur = (b.tail_local - b.head_local).normalized()
            self.N[name] = cur.rotation_difference(Vector(target).normalized())
        self.PP: dict[str, Quaternion] = {}

        def parent_pose(bone) -> Quaternion:
            if bone.name in self.PP:
                return self.PP[bone.name]
            p = bone.parent
            q = Quaternion() if p is None else self.N.get(p.name, Quaternion()) @ parent_pose(p)
            self.PP[bone.name] = q
            return q

        for b in self.rig.data.bones:
            parent_pose(b)

    def _local(self, name: str, world_q) -> object:
        """Pose-bone rotation that applies `world_q` (a world rotation) on top of the bone's neutral pose."""
        rest, pp, n = self._rest(name), self.PP[name], self.N.get(name)
        from mathutils import Quaternion

        return rest.inverted() @ pp.inverted() @ world_q @ (n if n is not None else Quaternion()) @ pp @ rest

    def neutral_local(self, name: str):
        from mathutils import Quaternion

        return self._local(name, Quaternion())

    # ------------------------------------------------------------------ rotations (all in world axes)
    def world_rot(self, name: str, axis, deg: float):
        from mathutils import Quaternion, Vector

        return self._local(name, Quaternion(Vector(axis), math.radians(deg * self.intensity)))

    def toward(self, name: str, target_dir):
        """Local rotation that points the bone along `target_dir` (absolute: the neutral pose does not matter)."""
        from mathutils import Vector

        rest_b = self.rig.data.bones[name]
        cur = (rest_b.tail_local - rest_b.head_local).normalized()
        q = cur.rotation_difference(Vector(target_dir).normalized())
        rest, pp = self._rest(name), self.PP[name]
        return rest.inverted() @ pp.inverted() @ q @ rest

    def wr(self, name: str, *rots):
        from mathutils import Quaternion, Vector

        q = Quaternion()
        for axis, deg in rots:
            q = Quaternion(Vector(axis), math.radians(deg * self.intensity)) @ q
        return self._local(name, q)

    def key(self, name: str, frame: int, q) -> None:
        if name not in self.pb:
            return
        p = self.pb[name]
        p.rotation_quaternion = q
        p.keyframe_insert("rotation_quaternion", frame=frame)

    def reset(self, frame: int) -> None:
        """Every bone back to the neutral pose (the rest pose, unless a bone has a neutral direction)."""
        for p in self.pb:
            p.rotation_quaternion = self.neutral_local(p.name) if p.name in self.N else (1, 0, 0, 0)
            p.location = (0, 0, 0)
            p.keyframe_insert("rotation_quaternion", frame=frame)

    def new_action(self, name: str):
        import bpy

        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        self.rig.animation_data_create()
        self.rig.animation_data.action = act
        return act

    def move(self, frame: int, world_vec) -> None:
        from mathutils import Vector

        p = self.pb["Root"]
        p.location = self.rig.data.bones["Root"].matrix_local.to_3x3().inverted() @ Vector(world_vec)
        p.keyframe_insert("location", frame=frame)

    @staticmethod
    def finish_actions(actions: list[str]) -> None:
        import bpy

        for name in actions:
            for fc in bpy.data.actions[name].fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
