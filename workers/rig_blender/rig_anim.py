"""Pose-mode animation builder helpers for headless Blender rigging."""

from __future__ import annotations

import math


class AnimBuilder:
    """World-axis keyframing helper bound to a Blender Armature in POSE mode."""

    X = (1, 0, 0)
    Y = (0, 1, 0)
    Z = (0, 0, 1)

    def __init__(self, rig, H: float, low_lift: bool = False) -> None:
        import bpy

        self.rig = rig
        self.scene = bpy.context.scene
        self.H = H
        self.low = low_lift
        self.scene.render.fps = 30
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        self.pb = rig.pose.bones
        for p in self.pb:
            p.rotation_mode = "QUATERNION"

    def world_rot(self, name: str, axis, deg: float):
        from mathutils import Quaternion, Vector

        rest = self.rig.data.bones[name].matrix_local.to_quaternion()
        q = Quaternion(Vector(axis), math.radians(deg))
        return rest.inverted() @ q @ rest

    def toward(self, name: str, target_dir):
        from mathutils import Vector

        rest_b = self.rig.data.bones[name]
        cur = (rest_b.tail_local - rest_b.head_local).normalized()
        q = cur.rotation_difference(Vector(target_dir).normalized())
        rest = rest_b.matrix_local.to_quaternion()
        return rest.inverted() @ q @ rest

    def wr(self, name: str, *rots):
        from mathutils import Quaternion, Vector

        rest = self.rig.data.bones[name].matrix_local.to_quaternion()
        q = Quaternion()
        for axis, deg in rots:
            q = Quaternion(Vector(axis), math.radians(deg)) @ q
        return rest.inverted() @ q @ rest

    def key(self, name: str, frame: int, q) -> None:
        if name not in self.pb:
            return
        p = self.pb[name]
        p.rotation_quaternion = q
        p.keyframe_insert("rotation_quaternion", frame=frame)

    def reset(self, frame: int) -> None:
        for p in self.pb:
            p.rotation_quaternion = (1, 0, 0, 0)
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
