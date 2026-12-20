"""Convert a GLB to another format with a headless Blender (textures and rig kept where the format allows).

    blender -b --factory-startup --python export.py -- <in.glb> <out_dir> <fmt>

fmt: gltf | obj | fbx | fbx_lod | unreal | stl | ply | usdz | roblox | godot. Writes into out_dir (model.<ext> plus
textures) and prints EXPORT_OK <path>.

roblox: a .glb ready for Studio's 3D importer with Scale Unit = Stud: 1 unit = 1 stud
(the model's meters x 1/0.28, or the height in studs given as a 4th argument), at most
19 900 triangles per mesh (MeshPart limit 20k), textures of at most 1024 px, baked (1,1,1)
rig scale with root at (0,0,0), max 4 bone influences per vertex, and R15 humanoid naming.

godot: a .glb for Godot 4 in meters; static meshes get "-convcol", humanoid bones map to
Godot SkeletonProfileHumanoid (Hips, Spine, Head, Left/RightUpperArm...).

fbx_lod: FBX for Unity with Unity Humanoid bone naming (Hips, Spine, Head...), _LOD0.._LOD2
and UCX_ convex collider. Rigged meshes: LOD0 only.

unreal: FBX for Unreal Engine 4/5 with Mannequin naming (root, pelvis, spine_01, upperarm_l,
thigh_l...), _LOD0.._LOD2 and UCX_ convex collider.
"""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from rig_profiles import EXPORT_TO_PROFILE, remap_skeleton  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
src, out_dir, fmt = args[:3]
height_studs = float(args[3]) if len(args) > 3 and args[3] else 0.0
clips_filter = [c.strip() for c in (args[4] if len(args) > 4 else "").split(",") if c.strip()]
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
# the glTF importer draws bones with a helper mesh ("Icosphere" custom shape): not part of the model
for arm in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
    for pb in arm.pose.bones:
        shape = pb.custom_shape
        pb.custom_shape = None
        if shape is not None and shape.name in bpy.data.objects:
            bpy.data.objects.remove(shape, do_unlink=True)
bpy.ops.object.select_all(action="SELECT")

if clips_filter:
    keep = {c.lower() for c in clips_filter}
    for arm in [o for o in bpy.data.objects if o.type == "ARMATURE" and o.animation_data]:
        for tr in list(arm.animation_data.nla_tracks):
            if tr.name.lower() not in keep:
                arm.animation_data.nla_tracks.remove(tr)
        if arm.animation_data.action and arm.animation_data.action.name.lower() not in keep:
            arm.animation_data.action = None
    for act in list(bpy.data.actions):
        if act.name.lower() not in keep:
            bpy.data.actions.remove(act, do_unlink=True)
    print(f"CLIPS_FILTER kept={sorted(a.name for a in bpy.data.actions)}", flush=True)

# glTF textures arrive packed (no file on disk): give each one a real file next to the
# export, so OBJ/FBX/USD can reference or embed them
if fmt in ("obj", "fbx", "fbx_lod", "unreal", "usdz"):
    for i, img in enumerate(bpy.data.images):
        if img.type != "IMAGE" or img.size[0] == 0:  # .size loads the packed pixels
            continue
        ext = ".jpg" if (img.file_format or "").upper() == "JPEG" else ".png"
        name = f"texture_{i}{ext}"
        img.filepath_raw = str(out / name)
        img.file_format = "JPEG" if ext == ".jpg" else "PNG"
        img.save()
        if img.packed_file:
            img.unpack(method="REMOVE")
        img.filepath = str(out / name)


def call(op, **kw):
    """Blender renames export options between versions: drop the ones this build rejects."""
    while True:
        try:
            return op(**kw)
        except TypeError as e:
            bad = next((k for k in kw if f'"{k}"' in str(e)), None)
            if bad is None:
                raise
            kw.pop(bad)


def cleanup_skin_weights(meshes, root_names=("Root", "root")):
    """Limit weights to 4 bones per vertex, normalize, and drop accidental Root weights."""
    for o in meshes:
        if not o.vertex_groups:
            continue
        for rn in root_names:
            vg = o.vertex_groups.get(rn)
            if vg is not None:
                o.vertex_groups.remove(vg)
        if not o.vertex_groups:
            continue
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        try:
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
            bpy.ops.object.vertex_group_normalize_all(lock_active=False)
        except RuntimeError:
            pass
    bpy.ops.object.select_all(action="SELECT")


def apply_engine_rig_conventions(export_fmt: str) -> dict:
    """Rename bones and clean weights/object names for Roblox, Godot, Unity, or Unreal."""
    profile = EXPORT_TO_PROFILE.get(export_fmt, "keep")
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    renamed: dict[str, str] = {}
    all_bone_names: set[str] = set()
    for arm in arms:
        bone_names = [b.name for b in arm.data.bones]
        mapping = remap_skeleton(bone_names, profile)
        if mapping:
            # Two-pass rename prevents A<->B swap collisions inside Armature/VertexGroups/FCurves
            tmp_map = {old: f"__tmp_{i}_{old}" for i, old in enumerate(mapping)}
            for old, tmp in tmp_map.items():
                arm.data.bones[old].name = tmp
            for old, new in mapping.items():
                arm.data.bones[tmp_map[old]].name = new
            renamed.update(mapping)
        for b in arm.data.bones:
            if b.name.lower() == "root":
                b.use_deform = False
            all_bone_names.add(b.name)

    if arms:
        cleanup_skin_weights(meshes)

    # Roblox converts meshes whose names equal a bone name into Motor6D joints (resetting rest rotation).
    if profile == "roblox" and arms:
        for o in meshes:
            if o.name in all_bone_names or not o.name.endswith("_Geo"):
                o.name = f"{o.name}_Geo"

    bpy.ops.object.select_all(action="SELECT")
    return {"profile": profile, "renamed": renamed}


def prepare_roblox(max_tris: int = 19_900, max_tex: int = 1024) -> dict:
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    lo = [min((o.matrix_world @ v.co).z for v in o.data.vertices) for o in meshes] if meshes else [0.0]
    hi = [max((o.matrix_world @ v.co).z for v in o.data.vertices) for o in meshes] if meshes else [1.0]
    lo_z, hi_z = min(lo), max(hi)
    height = hi_z - lo_z if meshes else 1.0
    scale = height_studs / height if height_studs > 0 and height > 0 else 1 / 0.28
    dz = -lo_z

    if arms:
        # Bake stud scale + ground origin cleanly into geometry, EditBones, and F-curves
        # so Roblox Studio sees scale=(1,1,1) on both Armature and Mesh objects.
        for o in bpy.data.objects:
            if o.parent is None and (o.scale[:] != (1.0, 1.0, 1.0) or any(abs(c) > 1e-6 for c in o.rotation_euler[:])):
                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        for o in meshes:
            for v in o.data.vertices:
                v.co.x *= scale
                v.co.y *= scale
                v.co.z = (v.co.z + dz) * scale
            o.scale = (1.0, 1.0, 1.0)
            o.location = (0.0, 0.0, 0.0)
        for arm in arms:
            bpy.ops.object.select_all(action="DESELECT")
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="EDIT")
            for eb in arm.data.edit_bones:
                eb.head = Vector((eb.head.x * scale, eb.head.y * scale, (eb.head.z + dz) * scale))
                eb.tail = Vector((eb.tail.x * scale, eb.tail.y * scale, (eb.tail.z + dz) * scale))
                if eb.name.lower() == "root":
                    eb.head = Vector((0.0, 0.0, 0.0))
                    eb.tail = Vector((0.0, 0.1 * scale, 0.0))
            bpy.ops.object.mode_set(mode="OBJECT")
            arm.scale = (1.0, 1.0, 1.0)
            arm.location = (0.0, 0.0, 0.0)
        for act in bpy.data.actions:
            for fc in act.fcurves:
                if fc.data_path.endswith(".location"):
                    for kp in fc.keyframe_points:
                        kp.co.y *= scale
                        kp.handle_left.y *= scale
                        kp.handle_right.y *= scale
        bpy.ops.object.select_all(action="SELECT")
    else:
        for o in bpy.data.objects:
            if o.parent is None:
                o.scale = [c * scale for c in o.scale]
                o.location = [o.location[0] * scale, o.location[1] * scale, (o.location[2] + dz) * scale]
        if meshes:
            bpy.ops.object.select_all(action="DESELECT")
            for o in meshes:
                o.select_set(True)
            bpy.context.view_layer.objects.active = meshes[0]
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.select_all(action="SELECT")

    stats = {"scale": round(scale, 4), "height_studs": round(height * scale, 2), "decimated": []}
    for o in meshes:
        tris = sum(len(poly.vertices) - 2 for poly in o.data.polygons)
        if tris <= max_tris:
            continue
        bpy.context.view_layer.objects.active = o
        mod = o.modifiers.new("roblox_limit", "DECIMATE")
        mod.ratio = max_tris / tris * 0.98
        bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)  # before the armature
        bpy.ops.object.modifier_apply(modifier=mod.name)
        stats["decimated"].append([o.name, tris, sum(len(poly.vertices) - 2 for poly in o.data.polygons)])
    if arms:
        cleanup_skin_weights(meshes)
    for img in bpy.data.images:
        if img.type == "IMAGE" and max(img.size[:]) > max_tex:
            w, h = img.size[:]
            k = max_tex / max(w, h)
            img.scale(max(1, round(w * k)), max(1, round(h * k)))
    return stats


def add_lods_and_collision(ratios=(0.4, 0.15)) -> dict:
    stats = {"lods": [], "collision": []}
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        rigged = any(m.type == "ARMATURE" for m in o.modifiers)
        base = o.name
        o.name = f"{base}_LOD0"
        if rigged:
            continue
        for i, r in enumerate(ratios, start=1):
            lod = o.copy()
            lod.data = o.data.copy()
            lod.name = f"{base}_LOD{i}"
            bpy.context.collection.objects.link(lod)
            mod = lod.modifiers.new("lod", "DECIMATE")
            mod.ratio = r
            bpy.context.view_layer.objects.active = lod
            bpy.ops.object.select_all(action="DESELECT")
            lod.select_set(True)
            bpy.ops.object.modifier_apply(modifier=mod.name)
            stats["lods"].append([lod.name, sum(len(p.vertices) - 2 for p in lod.data.polygons)])
        # convex hull collider
        import bmesh

        # hull of an evenly spread subset of the points: same shape, far fewer vertices
        # (Unreal accepts up to ~255 per convex hull)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        pts = [v.co.copy() for v in bm.verts]
        bm.free()
        for cap in (2000, 800, 300, 120):
            step = max(1, len(pts) // cap)
            bm = bmesh.new()
            for co in pts[::step]:
                bm.verts.new(co)
            bmesh.ops.convex_hull(bm, input=bm.verts, use_existing_faces=False)
            loose = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            if len(bm.verts) <= 250:
                break
            bm.free()
        hull = bpy.data.meshes.new(f"UCX_{base}_LOD0")
        bm.to_mesh(hull)
        bm.free()
        col = bpy.data.objects.new(f"UCX_{base}_LOD0", hull)
        col.matrix_world = o.matrix_world.copy()
        bpy.context.collection.objects.link(col)
        stats["collision"].append([col.name, len(hull.polygons)])
    bpy.ops.object.select_all(action="SELECT")
    return stats


if fmt in ("fbx_lod", "unreal"):
    print(f"RIG_PROFILE {apply_engine_rig_conventions(fmt)}", flush=True)
    print(f"LODS {add_lods_and_collision()}", flush=True)
    path = out / "model.fbx"
    call(bpy.ops.export_scene.fbx, filepath=str(path), path_mode="COPY", embed_textures=True, add_leaf_bones=False,
         object_types={"ARMATURE", "MESH"}, bake_anim=bool(bpy.data.actions), bake_anim_use_nla_strips=False,
         bake_anim_use_all_actions=True, axis_forward="-Z", axis_up="Y")
elif fmt == "godot":
    print(f"RIG_PROFILE {apply_engine_rig_conventions(fmt)}", flush=True)
    for o in bpy.data.objects:
        if o.type == "MESH" and not any(m.type == "ARMATURE" for m in o.modifiers):
            o.name = f"{o.name}-convcol"
    path = out / "model.glb"
    call(bpy.ops.export_scene.gltf, filepath=str(path), export_format="GLB", export_animation_mode="NLA_TRACKS")
elif fmt == "roblox":
    print(f"RIG_PROFILE {apply_engine_rig_conventions(fmt)}", flush=True)
    print(f"ROBLOX {prepare_roblox()}", flush=True)
    path = out / "model.glb"
    call(bpy.ops.export_scene.gltf, filepath=str(path), export_format="GLB", export_animation_mode="NLA_TRACKS",
         export_image_format="JPEG")
elif fmt == "glb":
    path = out / "model.glb"
    call(bpy.ops.export_scene.gltf, filepath=str(path), export_format="GLB", export_animation_mode="NLA_TRACKS")
elif fmt == "gltf":
    path = out / "model.gltf"
    call(bpy.ops.export_scene.gltf, filepath=str(path), export_format="GLTF_SEPARATE", export_animation_mode="NLA_TRACKS")
elif fmt == "obj":
    path = out / "model.obj"
    call(bpy.ops.wm.obj_export, filepath=str(path), export_materials=True, path_mode="COPY", export_uv=True, export_normals=True)
elif fmt == "fbx":
    path = out / "model.fbx"
    call(bpy.ops.export_scene.fbx, filepath=str(path), path_mode="COPY", embed_textures=True, add_leaf_bones=False,
         object_types={"ARMATURE", "MESH"}, bake_anim=bool(bpy.data.actions), bake_anim_use_nla_strips=False,
         bake_anim_use_all_actions=True, axis_forward="-Z", axis_up="Y")
elif fmt == "stl":
    path = out / "model.stl"
    call(bpy.ops.wm.stl_export, filepath=str(path), ascii_format=False, apply_modifiers=True)
elif fmt == "ply":
    path = out / "model.ply"
    call(bpy.ops.wm.ply_export, filepath=str(path), export_colors="SRGB", export_uv=True, apply_modifiers=True)
elif fmt == "usdz":
    path = out / "model.usdz"
    call(bpy.ops.wm.usd_export, filepath=str(path), export_materials=True, export_textures=True, export_animation=True)
else:
    raise SystemExit(f"formato desconhecido: {fmt}")
print(f"EXPORT_OK {path}", flush=True)
