"""Independent Multi-View CAD Renderer for B-Rep STEP Models.

Tessellates the source STEP B-Rep cleanly via Gmsh OpenCASCADE while tracking exact
CAD face tags per triangle (never modifying the source STEP file) and exports
8 standardized high-resolution PyVista views including an internal cross-section.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv

from src.services.cad_analysis.cad_geometry_extractor import CADGeometryExtraction


def tessellate_step_with_face_tags(
    cad_path: str,
    stl_out_path: Optional[str] = None,
    mesh_size_min: float = 0.20,
    mesh_size_max: float = 0.75,
) -> Tuple[pv.PolyData, Dict[int, str]]:
    """Tessellates a STEP file via OpenCASCADE and returns a PyVista PolyData mesh
    with exact `face_tag` cell data plus optional STL export.
    """
    import gmsh

    was_init = bool(gmsh.isInitialized())
    if not was_init:
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
    gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
    gmsh.option.setNumber("Mesh.Binary", 1)

    face_types: Dict[int, str] = {}
    all_verts: Optional[np.ndarray] = None
    tri_list: List[np.ndarray] = []
    face_tag_list: List[int] = []

    try:
        gmsh.model.add("cad_analysis_render")
        gmsh.model.occ.importShapes(cad_path)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)

        if stl_out_path:
            os.makedirs(os.path.dirname(os.path.abspath(stl_out_path)), exist_ok=True)
            gmsh.write(stl_out_path)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        tag_to_idx = {int(t): idx for idx, t in enumerate(node_tags)}
        all_verts = np.asarray(node_coords, dtype=float).reshape((-1, 3))

        for _, ftag in gmsh.model.getEntities(2):
            ftag = int(ftag)
            face_types[ftag] = str(gmsh.model.getType(2, ftag))
            elem_types, _, elem_nodes = gmsh.model.mesh.getElements(2, ftag)
            for etype, enodes in zip(elem_types, elem_nodes):
                if int(etype) == 2:  # 3-node triangle
                    tris = np.asarray(enodes, dtype=np.int64).reshape((-1, 3))
                    for tri in tris:
                        tri_list.append(
                            np.array(
                                [tag_to_idx[int(tri[0])], tag_to_idx[int(tri[1])], tag_to_idx[int(tri[2])]],
                                dtype=np.int64,
                            )
                        )
                        face_tag_list.append(ftag)
    finally:
        try:
            gmsh.clear()
        except Exception:
            pass
        if not was_init:
            try:
                gmsh.finalize()
            except Exception:
                pass

    if all_verts is None or not tri_list:
        raise RuntimeError(f"Failed to tessellate STEP model '{cad_path}' into surface triangles.")

    tri_arr = np.vstack(tri_list)
    # PyVista faces buffer: [3, v0, v1, v2, ...]
    cells = np.column_stack([np.full(len(tri_arr), 3, dtype=np.int64), tri_arr]).ravel()
    poly = pv.PolyData(all_verts, cells)
    poly.cell_data["face_tag"] = np.asarray(face_tag_list, dtype=np.int32)
    poly = poly.clean(tolerance=1e-6)
    return poly, face_types


def render_cad_views(
    cad_path: str,
    extraction: CADGeometryExtraction,
    output_dir: str,
) -> Dict[str, Any]:
    """Generates 8 standardized CAD renders (Iso, Front, Rear, Top, Bottom, Left, Right,
    and Cross-Section) under `output_dir` while preserving the original STEP model.
    """
    os.makedirs(output_dir, exist_ok=True)
    pv.OFF_SCREEN = True

    ref_stl_path = os.path.join(output_dir, "cad_reference_surface.stl")
    mesh, _ = tessellate_step_with_face_tags(cad_path, stl_out_path=ref_stl_path)

    cx, cy, cz = extraction.center_of_mass_mm
    dx, dy, dz = extraction.dimensions_mm
    scale_caption = (
        f"Dims: {dx:.2f} x {dy:.2f} x {dz:.2f} mm | "
        f"Vol: {extraction.total_volume_mm3:.1f} mm^3 | "
        f"Faces: {extraction.faces_count}"
    )

    view_specs = [
        ("isometric", "Isometric View", lambda p: p.view_isometric()),
        ("front", "Front View (-Y)", lambda p: p.view_xz(negative=False)),
        ("rear", "Rear View (+Y)", lambda p: p.view_xz(negative=True)),
        ("top", "Top View (+Z)", lambda p: p.view_xy(negative=False)),
        ("bottom", "Bottom View (-Z)", lambda p: p.view_xy(negative=True)),
        ("left", "Left View (-X)", lambda p: p.view_yz(negative=True)),
        ("right", "Right View (+X)", lambda p: p.view_yz(negative=False)),
    ]

    rendered_paths: Dict[str, str] = {}
    for key, title, cam_fn in view_specs:
        out_png = os.path.join(output_dir, f"view_{key}.png")
        pl = pv.Plotter(off_screen=True, window_size=(960, 760))
        pl.set_background("white")
        pl.add_mesh(
            mesh,
            color="#8a9ba8",
            smooth_shading=True,
            split_sharp_edges=True,
            feature_angle=35.0,
            show_edges=False,
        )
        pl.add_axes(interactive=False)
        pl.show_bounds(
            mesh=mesh,
            grid=False,
            location="outer",
            font_size=10,
            color="black",
            xtitle="X (mm)",
            ytitle="Y (mm)",
            ztitle="Z (mm)",
        )
        pl.add_text(f"{title}\n{scale_caption}", position="upper_left", font_size=10, color="black")
        cam_fn(pl)
        pl.reset_camera()
        pl.screenshot(out_png)
        pl.close()
        rendered_paths[key] = out_png

    # 8. Cross-Section View clipped along mid-plane Y = cy
    section_png = os.path.join(output_dir, "view_cross_section.png")
    clipped = mesh.clip(normal=(0.0, -1.0, 0.0), origin=(cx, cy, cz), invert=False)
    pl_sec = pv.Plotter(off_screen=True, window_size=(960, 760))
    pl_sec.set_background("white")
    pl_sec.add_mesh(
        clipped,
        color="#6488a3",
        smooth_shading=True,
        split_sharp_edges=True,
        feature_angle=35.0,
        backface_culling=False,
    )
    pl_sec.add_axes(interactive=False)
    pl_sec.show_bounds(
        mesh=clipped,
        grid=False,
        location="outer",
        font_size=10,
        color="black",
        xtitle="X (mm)",
        ytitle="Y (mm)",
        ztitle="Z (mm)",
    )
    pl_sec.add_text(
        f"Cross-Section View (Mid-Plane Y={cy:.2f} mm)\n{scale_caption}",
        position="upper_left",
        font_size=10,
        color="black",
    )
    pl_sec.camera_position = [
        (cx + max(dx, dy) * 0.55, cy - max(dx, dy) * 1.45, cz + max(dx, dz) * 0.65),
        (cx, cy, cz),
        (0.0, 0.0, 1.0),
    ]
    pl_sec.screenshot(section_png)
    pl_sec.close()
    rendered_paths["cross_section"] = section_png

    return {
        "status": "success",
        "reference_surface_stl": ref_stl_path,
        "views": rendered_paths,
        "view_count": len(rendered_paths),
    }
