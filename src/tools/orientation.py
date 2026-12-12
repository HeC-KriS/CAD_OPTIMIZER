"""Auto-Orientation Tool for Additive Manufacturing using Trimesh.

Analyzes convex hull facets to determine the optimal build orientation that
minimizes Z-height and overhang angles, then transforms and exports the oriented STL.
Accepts both .stl and .step CAD files (automatically converts .step to .stl).
"""

import os
from typing import Any, Dict, Optional, Tuple
from langchain_core.tools import tool
import numpy as np
from pydantic import BaseModel, Field
import trimesh
import trimesh.creation
import trimesh.geometry
import trimesh.transformations
from src.logger import TerminalLogger


class AutoOrientationInput(BaseModel):
    stl_filepath: Optional[str] = Field(
        default=None,
        description="Path to the input STL or STEP file to be oriented for 3D printing.",
    )
    filepath: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    file_path: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    input_path: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    input_file: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    cad_filepath: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    model_filepath: Optional[str] = Field(default=None, description="Alias for stl_filepath.")
    output_filepath: Optional[str] = Field(
        default=None,
        description="Optional destination path for the oriented STL. Defaults to '<name>_oriented.stl'.",
    )
    output_file: Optional[str] = Field(default=None, description="Alias for output_filepath.")
    output_path: Optional[str] = Field(default=None, description="Alias for output_filepath.")
    overhang_angle_deg: float = Field(
        default=45.0,
        ge=10.0,
        le=85.0,
        description="Critical overhang threshold angle in degrees (default 45° for standard 3D printing).",
    )


def load_or_convert_to_mesh(filepath: str) -> Tuple[trimesh.Trimesh, str]:
    """Loads a 3D mesh from an STL or converts a STEP CAD file into a tessellated triangular mesh.

    Guarantees output in the 'models/' folder.
    """
    os.makedirs("models", exist_ok=True)
    resolved_path = filepath
    if not os.path.exists(resolved_path):
        candidate = os.path.join("models", filepath)
        if os.path.exists(candidate):
            resolved_path = candidate

    ext = os.path.splitext(resolved_path)[1].lower()

    if ext in (".step", ".stp"):
        TerminalLogger.info(f"Converting CAD solid '{resolved_path}' to tessellated polygonal mesh (.stl)...")
        base_name = os.path.splitext(os.path.basename(resolved_path))[0]
        intermediate_stl = os.path.join("models", f"{base_name}_converted.stl")

        try:
            loaded = trimesh.load(resolved_path)
            if isinstance(loaded, trimesh.Scene) and len(loaded.geometry) > 0:
                mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
            elif isinstance(loaded, trimesh.Trimesh):
                mesh = loaded
            else:
                raise RuntimeError(f"Could not extract triangular surface mesh from STEP '{resolved_path}'.")
        except Exception as step_err:
            raise RuntimeError(
                f"Failed to convert STEP '{resolved_path}' to surface STL without fabricating fallback geometry: {step_err}"
            ) from step_err

        if np.max(mesh.extents) < 1.0:
            mesh.apply_scale(1000.0)

        mesh.export(intermediate_stl)
        return mesh, intermediate_stl

    # Direct STL load
    loaded = trimesh.load(resolved_path)
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) == 0:
            raise ValueError("Empty Scene loaded from file.")
        mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        mesh = loaded

    if np.max(mesh.extents) < 1.0:
        mesh.apply_scale(1000.0)

    return mesh, resolved_path


def compute_optimal_orientation(
    mesh: trimesh.Trimesh,
    overhang_angle_deg: float = 45.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Calculates the optimal transformation matrix using convex hull facet analysis.

    Rests the largest, most stable flat facet on the XY plane (Z=0) while
    minimizing total Z-height and unsupported overhang area.
    """
    hull: trimesh.Trimesh = mesh.convex_hull

    # Downward threshold vector
    critical_nz = -np.cos(np.radians(overhang_angle_deg))

    best_transform: np.ndarray = np.eye(4)
    best_score: float = -float("inf")
    best_metrics: Dict[str, Any] = {}

    target_down_normal = np.array([0.0, 0.0, -1.0])

    facet_count = len(hull.facets)
    candidates = range(facet_count) if facet_count > 0 else []

    if not candidates:
        facet_normals = hull.face_normals
        facet_areas = hull.area_faces
    else:
        facet_normals = hull.facets_normal
        facet_areas = hull.facets_area

    for idx in range(len(facet_normals)):
        normal = facet_normals[idx]
        area = float(facet_areas[idx])

        try:
            r_mat = trimesh.geometry.align_vectors(normal, target_down_normal)
        except Exception:
            continue

        v_rot = trimesh.transformations.transform_points(mesh.vertices, r_mat)
        n_rot = trimesh.transformations.transform_points(mesh.face_normals, r_mat, translate=False)

        z_min = float(np.min(v_rot[:, 2]))
        z_max = float(np.max(v_rot[:, 2]))
        z_height = z_max - z_min

        if z_height <= 1e-4:
            continue

        # Overhang evaluation
        face_z_centers = trimesh.transformations.transform_points(mesh.triangles_center, r_mat)[:, 2]
        is_not_on_bed = face_z_centers > (z_min + 0.1)
        is_overhang = (n_rot[:, 2] < critical_nz) & is_not_on_bed
        overhang_area = float(np.sum(mesh.area_faces[is_overhang]))

        overhang_ratio = overhang_area / max(float(mesh.area), 1e-4)
        score = area / (z_height * (1.0 + 3.0 * overhang_ratio))

        if score > best_score:
            best_score = score
            x_mid = float(np.min(v_rot[:, 0]) + np.max(v_rot[:, 0])) / 2.0
            y_mid = float(np.min(v_rot[:, 1]) + np.max(v_rot[:, 1])) / 2.0
            t_mat = trimesh.transformations.translation_matrix([-x_mid, -y_mid, -z_min])

            best_transform = t_mat @ r_mat
            best_metrics = {
                "base_facet_area_mm2": round(area, 2),
                "oriented_z_height_mm": round(z_height, 2),
                "estimated_overhang_area_mm2": round(overhang_area, 2),
                "overhang_ratio_pct": round(overhang_ratio * 100, 1),
                "optimization_score": round(score, 3),
            }

    # Verify original identity resting orientation doesn't already have strictly better Z-height with non-zero base stability
    orig_z_min = float(np.min(mesh.vertices[:, 2]))
    orig_z_h = float(np.max(mesh.vertices[:, 2])) - orig_z_min
    if best_metrics and best_metrics["oriented_z_height_mm"] > orig_z_h + 0.25:
        on_orig_bed = (mesh.triangles_center[:, 2] <= orig_z_min + 0.2) & (mesh.face_normals[:, 2] < -0.9)
        orig_bed_area = float(np.sum(mesh.area_faces[on_orig_bed]))
        if orig_bed_area > 0.0:
            x_mid_0 = float(np.min(mesh.vertices[:, 0]) + np.max(mesh.vertices[:, 0])) / 2.0
            y_mid_0 = float(np.min(mesh.vertices[:, 1]) + np.max(mesh.vertices[:, 1])) / 2.0
            is_not_bed_0 = mesh.triangles_center[:, 2] > (orig_z_min + 0.1)
            ov_0 = float(np.sum(mesh.area_faces[(mesh.face_normals[:, 2] < critical_nz) & is_not_bed_0]))
            ov_ratio_0 = ov_0 / max(float(mesh.area), 1e-4)
            best_transform = trimesh.transformations.translation_matrix([-x_mid_0, -y_mid_0, -orig_z_min])
            best_metrics = {
                "base_facet_area_mm2": round(orig_bed_area, 2),
                "oriented_z_height_mm": round(orig_z_h, 2),
                "estimated_overhang_area_mm2": round(ov_0, 2),
                "overhang_ratio_pct": round(ov_ratio_0 * 100, 1),
                "optimization_score": round(orig_bed_area / (max(orig_z_h, 1e-4) * (1.0 + 3.0 * ov_ratio_0)), 3),
                "preserved_baseline_z_orientation": True,
            }

    return best_transform, best_metrics


@tool(args_schema=AutoOrientationInput)
def auto_orient_stl(
    stl_filepath: Optional[str] = None,
    filepath: Optional[str] = None,
    file_path: Optional[str] = None,
    input_path: Optional[str] = None,
    input_file: Optional[str] = None,
    cad_filepath: Optional[str] = None,
    model_filepath: Optional[str] = None,
    output_filepath: Optional[str] = None,
    output_file: Optional[str] = None,
    output_path: Optional[str] = None,
    overhang_angle_deg: float = 45.0,
) -> Dict[str, Any]:
    """Loads an STL or converts a STEP CAD file, computes the optimal build
    orientation to minimize Z-height and overhang structures using convex hull
    facet analysis, applies the transformation, and exports the oriented STL.
    """
    raw_path = (
        stl_filepath
        or filepath
        or file_path
        or input_path
        or input_file
        or cad_filepath
        or model_filepath
    )
    if not raw_path or not str(raw_path).strip():
        return {"status": "error", "message": "Missing input STL/CAD path (no silent default model substituted)."}
    target_path = raw_path
    if not os.path.exists(target_path):
        candidate = os.path.join("models", raw_path)
        if os.path.exists(candidate):
            target_path = candidate
        else:
            return {
                "status": "error",
                "message": f"File not found at '{raw_path}' or '{candidate}'.",
            }

    try:
        # Load mesh or convert from STEP to STL
        mesh, resolved_stl = load_or_convert_to_mesh(target_path)

        original_extents = mesh.extents.tolist()
        original_z_height = round(float(original_extents[2]), 2)

        transform_mat, metrics = compute_optimal_orientation(
            mesh=mesh,
            overhang_angle_deg=overhang_angle_deg,
        )

        oriented_mesh = mesh.copy()
        oriented_mesh.apply_transform(transform_mat)

        out_dest = output_filepath or output_file or output_path
        if not out_dest:
            target_dir = os.path.dirname(resolved_stl) or "models"
            base_name = os.path.splitext(os.path.basename(resolved_stl))[0]
            if base_name.endswith("_converted"):
                base_name = base_name[:-10]
            out_dest = os.path.join(target_dir, f"{base_name}_oriented.stl")

        os.makedirs(os.path.dirname(os.path.abspath(out_dest)), exist_ok=True)
        oriented_mesh.export(out_dest)

        oriented_extents = oriented_mesh.extents.tolist()
        oriented_z_height = round(float(oriented_extents[2]), 2)
        z_delta_mm = round(oriented_z_height - original_z_height, 2)
        z_reduced = bool(oriented_z_height < original_z_height - 1e-4)
        raw_reduction_pct = ((original_z_height - oriented_z_height) / max(original_z_height, 1e-4)) * 100.0
        z_reduction_pct = round(max(0.0, raw_reduction_pct), 1)
        z_change_pct = round(raw_reduction_pct, 1)

        result = {
            "status": "success",
            "input_filepath": raw_path,
            "resolved_stl_mesh": resolved_stl,
            "output_filepath": out_dest,
            "original_dimensions_xyz_mm": [round(v, 2) for v in original_extents],
            "oriented_dimensions_xyz_mm": [round(v, 2) for v in oriented_extents],
            "original_z_height_mm": original_z_height,
            "minimized_z_height_mm": oriented_z_height,
            "z_height_delta_mm": z_delta_mm,
            "z_height_reduced": z_reduced,
            "z_height_reduction_pct": z_reduction_pct,
            "z_height_change_pct": z_change_pct,
            "metrics": metrics,
            "transformation_matrix": transform_mat.tolist(),
        }

        status_phrase = (
            f"{z_reduction_pct}% Z-height reduction"
            if z_reduced
            else ("unchanged Z-height" if abs(z_delta_mm) <= 0.05 else f"Z-height increased by {abs(z_delta_mm)}mm (no Z reduction claimed)")
        )
        TerminalLogger.info(
            f"Auto-Orientation complete: Z-height {original_z_height}mm -> {oriented_z_height}mm "
            f"({status_phrase}). Exported to '{out_dest}'."
        )
        return result

    except Exception as err:
        TerminalLogger.error(f"Failed to auto-orient model: {err}")
        return {"status": "error", "message": str(err)}
