"""Headless Blender quad retopology (QuadriFlow / optional Instant Meshes) + Cycles PBR rebake.

    blender -b --factory-startup --python retopo.py -- <in.glb> <out.glb> <params.json>

Imports the input GLB (keeping a high-poly source copy with its original materials/textures),
cleans topology, runs QuadriFlow (or Instant Meshes when explicitly present) to produce a clean
quad mesh, creates non-overlapping UVs, rebakes baseColor, metallicRoughness, and normal via
Cycles Selected->Active (EMIT for exact albedo/ORM transfer, tangent-space NORMAL for surface
relief), and exports `out.glb`.

Prints `RETOPO_RESULT {json}` on success.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
IN_PATH, OUT_PATH = argv[0], argv[1]
PARAMS = json.loads(Path(argv[2]).read_text(encoding="utf-8")) if len(argv) > 2 else {}
OUT_DIR = Path(PARAMS.get("out_dir") or Path(OUT_PATH).parent)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"RETOPO_LOG {msg}", flush=True)


def call(op, **kw):
    """Drop keyword arguments rejected by this Blender build."""
    while True:
        try:
            return op(**kw)
        except TypeError as e:
            bad = next((k for k in kw if f'"{k}"' in str(e)), None)
            if bad is None:
                raise
            kw.pop(bad)


def mesh_stats(obj) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris_f = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    total_f = len(bm.faces)
    tri_equiv = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    verts = len(bm.verts)
    bm.free()
    return {
        "verts": int(verts),
        "faces": int(total_f),
        "quads": int(quads),
        "tris_faces": int(tris_f),
        "ngons": int(ngons),
        "tris": int(tri_equiv),
        "quad_pct": round(100.0 * quads / max(1, total_f), 1),
        "non_manifold_edges": int(non_manifold),
    }


def bbox_diag(obj) -> float:
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return float((hi - lo).length)


def import_and_join() -> tuple[bpy.types.Object, bool]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=IN_PATH, merge_vertices=False)
    had_armature = any(o.type == "ARMATURE" for o in bpy.context.scene.objects)
    for o in list(bpy.context.scene.objects):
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
        raise RuntimeError("no mesh in input GLB")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    for o in meshes:
        if o.parent:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.context.scene.objects):
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = "HighPoly"
    return obj, had_armature


def prepare_proxy_for_remesh(src_obj) -> tuple[bpy.types.Object, int]:
    """Duplicate source mesh, merge UV seam splits, clear custom split normals, and fix winding;
    only voxel-remesh as a fallback when non-manifold edges remain."""
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    dup.name = "Retopo"
    bpy.context.collection.objects.link(dup)

    # Clear materials and UVs on the retopo target copy until rebake creates its clean PBR material
    dup.data.materials.clear()
    while dup.data.uv_layers:
        dup.data.uv_layers.remove(dup.data.uv_layers[0])

    bpy.ops.object.select_all(action="DESELECT")
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    try:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    except RuntimeError:
        pass

    bm = bmesh.new()
    bm.from_mesh(dup.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(dup.data)
    bm.free()
    dup.data.update()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    if nm > 0:
        diag = max(bbox_diag(dup), 1e-4)
        vox = diag / 220.0
        log(f"remesh: {nm} non-manifold edges -> voxel prep (size={vox:.5f})")
        mod = dup.modifiers.new("voxprep", "REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = vox
        mod.use_smooth_shade = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
    return dup, nm


def run_instant_meshes(obj, binary: str, target_faces: int) -> bool:
    with tempfile.TemporaryDirectory() as td:
        in_obj = str(Path(td) / "in.obj")
        out_obj = str(Path(td) / "out.obj")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        call(bpy.ops.wm.obj_export, filepath=in_obj, export_selected_objects=True, export_materials=False)
        cmd = [binary, "-o", out_obj, "-f", str(target_faces), "-c", "2", in_obj]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not Path(out_obj).is_file():
            log(f"remesh: instant_meshes failed ({r.returncode}), falling back to quadriflow")
            return False
        bpy.data.objects.remove(obj, do_unlink=True)
        before = set(bpy.context.scene.objects)
        call(bpy.ops.wm.obj_import, filepath=out_obj)
        created = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
        if not created:
            return False
        created[0].name = "Retopo"
        return True


def run_quadriflow(obj, target_faces: int, symmetry: bool, preserve_sharp: bool) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    res = call(
        bpy.ops.object.quadriflow_remesh,
        use_mesh_symmetry=bool(symmetry),
        use_preserve_sharp=bool(preserve_sharp),
        use_preserve_boundary=True,
        preserve_attributes=False,
        smooth_normals=False,
        mode="FACES",
        target_faces=int(target_faces),
    )
    if "FINISHED" in res:
        return "quadriflow"
    # Retry once after slightly coarser voxel remesh + consistent winding
    diag = max(bbox_diag(obj), 1e-4)
    vox = diag / 160.0
    log(f"remesh: quadriflow retry after voxel prep (size={vox:.5f})")
    mod = obj.modifiers.new("voxretry", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = vox
    mod.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    res = call(
        bpy.ops.object.quadriflow_remesh,
        use_mesh_symmetry=False,
        use_preserve_sharp=False,
        use_preserve_boundary=True,
        preserve_attributes=False,
        smooth_normals=False,
        mode="FACES",
        target_faces=int(target_faces),
    )
    if "FINISHED" in res:
        return "quadriflow"
    # Graceful fallback for meshes QuadriFlow rejects (e.g. non-orientable pinches):
    # decimate cleanly to ~target_faces * 2 tris then convert triangles to quads.
    log("remesh: quadriflow rejected mesh, falling back to decimate+tris_to_quads")
    cur_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    target_tris = max(400, int(target_faces) * 2)
    if cur_tris > target_tris:
        dec = obj.modifiers.new("dec_fallback", "DECIMATE")
        dec.ratio = max(0.02, min(1.0, target_tris / float(cur_tris)))
        bpy.ops.object.modifier_apply(modifier=dec.name)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.tris_convert_to_quads()
    bpy.ops.object.mode_set(mode="OBJECT")
    return "decimate_quads"


def smart_unwrap(obj) -> None:
    log("uv: smart_project + pack_islands")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    call(bpy.ops.uv.smart_project, angle_limit=1.15192, island_margin=0.008, area_weight=0.0, correct_aspect=True)
    call(bpy.ops.uv.pack_islands, margin=0.008, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def _find_principled(mat):
    if not mat or not mat.use_nodes:
        return None, None
    nt = mat.node_tree
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is None:
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    return bsdf, out


def _socket_has_data(sock) -> bool:
    return sock is not None and bool(sock.is_linked)


def _new_bake_image(name: str, size: int, colorspace: str, fill=(0.0, 0.0, 0.0, 1.0)) -> bpy.types.Image:
    img = bpy.data.images.new(name, width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.generated_color = fill
    return img


def _set_active_bake_target(mat, img: bpy.types.Image) -> bpy.types.Node:
    nt = mat.node_tree
    for n in nt.nodes:
        n.select = False
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "__bake_target"
    tex.image = img
    tex.select = True
    nt.nodes.active = tex
    return tex


def _setup_cycles(samples: int = 8) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.bake_type = "EMIT"
    scene.render.bake.use_clear = True
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.margin = 8


def _bake_emit_channel(high_obj, low_obj, low_mat, img: bpy.types.Image, swap_fn, ray_dist: float, cage_extr: float) -> None:
    """Temporarily swap each highpoly material output to an Emission node carrying one channel,
    bake EMIT Selected->Active into `img`, then restore the original output link."""
    restorers = []
    for slot in high_obj.material_slots:
        mat = slot.material
        bsdf, out = _find_principled(mat)
        if not bsdf or not out:
            continue
        nt = mat.node_tree
        orig_links = [(lk.from_socket, lk.to_socket) for lk in list(out.inputs["Surface"].links)]
        temp_nodes = swap_fn(nt, bsdf, out)
        restorers.append((nt, out, orig_links, temp_nodes))

    tex_node = _set_active_bake_target(low_mat, img)
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    try:
        bpy.ops.object.bake(
            type="EMIT",
            use_selected_to_active=True,
            max_ray_distance=ray_dist,
            cage_extrusion=cage_extr,
            margin=8,
            use_clear=True,
        )
    finally:
        low_mat.node_tree.nodes.remove(tex_node)
        for nt, out, orig_links, temp_nodes in restorers:
            for lk in list(out.inputs["Surface"].links):
                nt.links.remove(lk)
            for src_s, dst_s in orig_links:
                nt.links.new(src_s, dst_s)
            for n in temp_nodes:
                nt.nodes.remove(n)


def _swap_base_color(nt, bsdf, out):
    em = nt.nodes.new("ShaderNodeEmission")
    bc = bsdf.inputs["Base Color"]
    if bc.is_linked:
        nt.links.new(bc.links[0].from_socket, em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = tuple(bc.default_value)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return [em]


def _swap_orm(nt, bsdf, out):
    """Pack (AO, Roughness, Metallic) into RGB so Blender preserves glTF ORM values."""
    em = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.mode = "RGB"
    # Preserve existing Red (AO) channel when Metallic/Roughness comes from a Separate Color node
    ao_sock = None
    r_sock = bsdf.inputs["Roughness"]
    if r_sock.is_linked and r_sock.links[0].from_node.type == "SEPARATE_COLOR":
        src_col = r_sock.links[0].from_node.inputs["Color"]
        if src_col.is_linked:
            sep_ao = nt.nodes.new("ShaderNodeSeparateColor")
            sep_ao.mode = "RGB"
            nt.links.new(src_col.links[0].from_socket, sep_ao.inputs["Color"])
            ao_sock = sep_ao.outputs["Red"]
    created = [comb, em]
    if ao_sock is not None:
        nt.links.new(ao_sock, comb.inputs["Red"])
        created.append(ao_sock.node)
    else:
        comb.inputs["Red"].default_value = 1.0

    if r_sock.is_linked:
        nt.links.new(r_sock.links[0].from_socket, comb.inputs["Green"])
    else:
        comb.inputs["Green"].default_value = float(r_sock.default_value)

    m_sock = bsdf.inputs["Metallic"]
    if m_sock.is_linked:
        nt.links.new(m_sock.links[0].from_socket, comb.inputs["Blue"])
    else:
        comb.inputs["Blue"].default_value = float(m_sock.default_value)

    nt.links.new(comb.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return created


def _uv_coverage_of_image(img: bpy.types.Image) -> float:
    px = img.pixels[:]
    if not px:
        return 0.0
    # Image is filled black only where unused when cleared; estimate using non-zero alpha on dedicated check or R+G+B > 0
    total = len(px) // 4
    nz = 0
    for i in range(0, len(px), 4):
        if px[i] > 1e-4 or px[i + 1] > 1e-4 or px[i + 2] > 1e-4:
            nz += 1
    return round(float(nz) / max(1, total), 4)


def bake_pbr_maps(high_obj, low_obj, tex_size: int) -> tuple[list[str], dict]:
    has_mat = any(s.material and _find_principled(s.material)[0] is not None for s in high_obj.material_slots)
    has_bc = has_mat and any(
        _socket_has_data(_find_principled(s.material)[0].inputs["Base Color"])
        for s in high_obj.material_slots if s.material and _find_principled(s.material)[0]
    )
    has_mr = has_mat and any(
        _socket_has_data(_find_principled(s.material)[0].inputs["Roughness"])
        or _socket_has_data(_find_principled(s.material)[0].inputs["Metallic"])
        for s in high_obj.material_slots if s.material and _find_principled(s.material)[0]
    )
    has_norm = has_mat and any(
        _socket_has_data(_find_principled(s.material)[0].inputs["Normal"])
        for s in high_obj.material_slots if s.material and _find_principled(s.material)[0]
    )

    diag = max(bbox_diag(high_obj), 1e-4)
    cage_extr = diag * 0.025
    ray_dist = diag * 0.08
    _setup_cycles(samples=4)

    low_mat = bpy.data.materials.new("RetopoPBR")
    low_mat.use_nodes = True
    nt = low_mat.node_tree
    bsdf, out = _find_principled(low_mat)
    low_obj.data.materials.clear()
    low_obj.data.materials.append(low_mat)

    maps: list[str] = []
    info: dict = {}

    if has_bc or has_mat:
        log(f"bake: baseColor ({tex_size}x{tex_size})")
        alb = _new_bake_image("retopo_albedo", tex_size, "sRGB", (0.0, 0.0, 0.0, 1.0))
        _bake_emit_channel(high_obj, low_obj, low_mat, alb, _swap_base_color, ray_dist, cage_extr)
        alb_path = OUT_DIR / "albedo.png"
        alb.filepath_raw = str(alb_path)
        alb.file_format = "PNG"
        alb.save()
        info["uv_coverage"] = _uv_coverage_of_image(alb)
        tex_bc = nt.nodes.new("ShaderNodeTexImage")
        tex_bc.image = alb
        nt.links.new(tex_bc.outputs["Color"], bsdf.inputs["Base Color"])
        maps.append("baseColor")

    if has_mr:
        log(f"bake: metallicRoughness ({tex_size}x{tex_size})")
        mr = _new_bake_image("retopo_mr", tex_size, "Non-Color", (1.0, 0.8, 0.0, 1.0))
        _bake_emit_channel(high_obj, low_obj, low_mat, mr, _swap_orm, ray_dist, cage_extr)
        mr_path = OUT_DIR / "metallic_roughness.png"
        mr.filepath_raw = str(mr_path)
        mr.file_format = "PNG"
        mr.save()
        tex_mr = nt.nodes.new("ShaderNodeTexImage")
        tex_mr.image = mr
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.mode = "RGB"
        nt.links.new(tex_mr.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        maps.append("metallicRoughness")
    elif has_mat:
        # Preserve scalar roughness/metallic from primary material
        first_bsdf = next(
            (_find_principled(s.material)[0] for s in high_obj.material_slots if s.material and _find_principled(s.material)[0]),
            None,
        )
        if first_bsdf:
            bsdf.inputs["Metallic"].default_value = float(first_bsdf.inputs["Metallic"].default_value)
            bsdf.inputs["Roughness"].default_value = float(first_bsdf.inputs["Roughness"].default_value)

    if has_norm or has_bc:
        log(f"bake: normal ({tex_size}x{tex_size})")
        nrm = _new_bake_image("retopo_normal", tex_size, "Non-Color", (0.5, 0.5, 1.0, 1.0))
        tex_target = _set_active_bake_target(low_mat, nrm)
        bpy.ops.object.select_all(action="DESELECT")
        high_obj.select_set(True)
        low_obj.select_set(True)
        bpy.context.view_layer.objects.active = low_obj
        try:
            bpy.ops.object.bake(
                type="NORMAL",
                normal_space="TANGENT",
                use_selected_to_active=True,
                max_ray_distance=ray_dist,
                cage_extrusion=cage_extr,
                margin=8,
                use_clear=True,
            )
        finally:
            nt.nodes.remove(tex_target)
        nrm_path = OUT_DIR / "normal.png"
        nrm.filepath_raw = str(nrm_path)
        nrm.file_format = "PNG"
        nrm.save()
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = nrm
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        maps.append("normal")

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return maps, info


def main() -> None:
    t0 = time.perf_counter()
    target_faces = int(PARAMS.get("target_faces") or 4000)
    engine_req = str(PARAMS.get("engine") or "auto").lower()
    tex_size = int(PARAMS.get("texture_size") or 2048)
    symmetry = bool(PARAMS.get("symmetry", False))
    preserve_sharp = bool(PARAMS.get("preserve_sharp", True))
    im_bin = PARAMS.get("instant_meshes_path")

    high_obj, had_armature = import_and_join()
    orig = mesh_stats(high_obj)
    log(f"import: orig tris={orig['tris']}, verts={orig['verts']}, nm={orig['non_manifold_edges']}")

    t_remesh = time.perf_counter()
    retopo_obj, prep_nm = prepare_proxy_for_remesh(high_obj)
    used_engine = "quadriflow"
    if engine_req == "instant_meshes" and im_bin:
        log(f"remesh: instant_meshes target_faces={target_faces}")
        if run_instant_meshes(retopo_obj, im_bin, target_faces):
            retopo_obj = bpy.data.objects["Retopo"]
            used_engine = "instant_meshes"
        else:
            used_engine = run_quadriflow(retopo_obj, target_faces, symmetry, preserve_sharp)
    else:
        log(f"remesh: quadriflow target_faces={target_faces}")
        used_engine = run_quadriflow(retopo_obj, target_faces, symmetry, preserve_sharp)

    # Smooth shading on quad surface
    bpy.ops.object.select_all(action="DESELECT")
    retopo_obj.select_set(True)
    bpy.context.view_layer.objects.active = retopo_obj
    bpy.ops.object.shade_smooth()
    remesh_s = time.perf_counter() - t_remesh

    smart_unwrap(retopo_obj)

    t_bake = time.perf_counter()
    maps, bake_info = bake_pbr_maps(high_obj, retopo_obj, tex_size)
    bake_s = time.perf_counter() - t_bake

    out_stats = mesh_stats(retopo_obj)

    log(f"export: {OUT_PATH}")
    bpy.ops.object.select_all(action="DESELECT")
    retopo_obj.select_set(True)
    bpy.context.view_layer.objects.active = retopo_obj
    call(
        bpy.ops.export_scene.gltf,
        filepath=OUT_PATH,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )

    result = {
        **out_stats,
        "engine": used_engine,
        "target_faces": target_faces,
        "orig_tris": orig["tris"],
        "orig_non_manifold": prep_nm,
        "stripped_rig": had_armature,
        "texture_size": tex_size,
        "maps": maps,
        "size_bytes": os.path.getsize(OUT_PATH),
        "uv_coverage": bake_info.get("uv_coverage", 0.0),
        "remesh_s": round(remesh_s, 2),
        "bake_s": round(bake_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
    }
    print(f"RETOPO_RESULT {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()
