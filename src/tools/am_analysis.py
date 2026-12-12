"""Additive Manufacturing (AM) Constraint & Overhang Analysis Tool.

Performs rigorous build plate contact analysis, overhang angle distribution calculations,
unsupported surface area integration, support volume estimation, and geometric stability
evaluation (center of gravity vs. contact footprint).
Exports separate oriented STL and saves overhang_analysis.json.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from shapely.geometry import MultiPoint, Point
import trimesh

from src.logger import TerminalLogger
from src.tools.orientation import compute_optimal_orientation, load_or_convert_to_mesh


class AMAnalysisInput(BaseModel):
    stl_path: Optional[str] = Field(
        default=None,
        description="Path to the optimized STL or CAD model to analyze.",
    )
    cad_path: Optional[str] = Field(
        default=None,
        description="Path to original CAD file for naming and output folder resolution.",
    )
    filepath: Optional[str] = Field(default=None, description="Alias for stl_path.")
    file_path: Optional[str] = Field(default=None, description="Alias for stl_path.")
    critical_overhang_deg: Optional[float] = Field(
        default=45.0,
        ge=15.0,
        le=75.0,
        description="Critical overhang threshold angle in degrees requiring support structures.",
    )
    output_dir: Optional[str] = Field(
        default=None,
        description="Directory for exporting oriented STL and analysis reports.",
    )


def compute_overhang_distribution(
    mesh: trimesh.Trimesh,
    critical_deg: float = 45.0,
) -> Dict[str, Any]:
    """Computes face-by-face normal angles relative to build plate (Z=0) and
    calculates exact angle bins, unsupported surface area, and estimated support volume.
    """
    normals = mesh.face_normals
    areas = mesh.area_faces
    total_area = float(np.sum(areas))

    # Angle relative to vertical build direction (0 deg = facing up +Z, 180 deg = facing down -Z)
    z_components = np.clip(normals[:, 2], -1.0, 1.0)
    angles_from_up_deg = np.degrees(np.arccos(z_components))
    # Overhang angle relative to horizontal plane (0 deg = horizontal flat down, 90 deg = vertical wall)
    # Downward-facing faces have z_components < 0
    downward_mask = normals[:, 2] < -1e-4

    # Bins for downward faces:
    bins = {
        "0_to_15_deg_severe": 0.0,
        "15_to_30_deg_critical": 0.0,
        "30_to_45_deg_moderate": 0.0,
        "45_to_60_deg_self_supporting": 0.0,
        "60_to_90_deg_steep": 0.0,
    }

    # Critical threshold: normal pointing downward with slope below critical_deg
    crit_rad = np.radians(critical_deg)
    critical_nz = -np.cos(crit_rad)

    # Unsupported faces (below critical angle and not resting on the build bed)
    z_centers = mesh.triangles_center[:, 2]
    z_min = float(np.min(mesh.vertices[:, 2]))
    not_on_bed = z_centers > (z_min + 0.2)

    unsupported_mask = (normals[:, 2] < critical_nz) & not_on_bed
    unsupported_area = float(np.sum(areas[unsupported_mask]))

    for idx in np.where(downward_mask)[0]:
        ang = 90.0 - (180.0 - angles_from_up_deg[idx])
        ang = max(0.0, min(90.0, ang))
        ar = float(areas[idx])
        if ang <= 15.0:
            bins["0_to_15_deg_severe"] += ar
        elif ang <= 30.0:
            bins["15_to_30_deg_critical"] += ar
        elif ang <= 45.0:
            bins["30_to_45_deg_moderate"] += ar
        elif ang <= 60.0:
            bins["45_to_60_deg_self_supporting"] += ar
        else:
            bins["60_to_90_deg_steep"] += ar

    # Estimated support volume (projecting unsupported triangles down to bed)
    est_support_vol_mm3 = 0.0
    if np.any(unsupported_mask):
        heights_above_bed = z_centers[unsupported_mask] - z_min
        est_support_vol_mm3 = float(np.sum(areas[unsupported_mask] * heights_above_bed * 0.4))

    # Build plate contact footprint
    on_bed_mask = z_centers <= (z_min + 0.2)
    bed_contact_area = float(np.sum(areas[on_bed_mask]))

    # Stability: Center of Mass vs. Base Footprint
    center_of_mass = mesh.center_mass
    bed_verts = mesh.vertices[mesh.vertices[:, 2] <= (z_min + 0.2)]
    is_stable = True
    if len(bed_verts) >= 3:
        try:
            poly = MultiPoint(bed_verts[:, :2]).convex_hull
            com_pt = Point(center_of_mass[0], center_of_mass[1])
            is_stable = bool(poly.contains(com_pt) or poly.touches(com_pt))
        except Exception:
            is_stable = True

    return {
        "total_part_surface_area_mm2": round(total_area, 2),
        "unsupported_overhang_area_mm2": round(unsupported_area, 2),
        "unsupported_area_ratio_pct": round((unsupported_area / max(total_area, 1e-4)) * 100, 2),
        "bed_contact_area_mm2": round(bed_contact_area, 2),
        "estimated_support_volume_mm3": round(est_support_vol_mm3, 2),
        "estimated_support_to_part_ratio_pct": round(
            (est_support_vol_mm3 / max(float(abs(mesh.volume)), 1e-4)) * 100, 2
        ),
        "geometric_stability": "STABLE" if is_stable else "UNSTABLE - SUPPORT/BRIM REQUIRED",
        "center_of_mass_xyz": [round(float(v), 2) for v in center_of_mass],
        "overhang_angle_distribution_mm2": {k: round(v, 2) for k, v in bins.items()},
        "estimation_notice": "NOTE: Support volume and area are analytical geometric estimates. Actual toolpath extrusion depends on slicer support settings.",
    }


@tool(args_schema=AMAnalysisInput)
def analyze_additive_manufacturing(
    stl_path: Optional[str] = None,
    cad_path: Optional[str] = None,
    filepath: Optional[str] = None,
    file_path: Optional[str] = None,
    critical_overhang_deg: Optional[float] = 45.0,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates Additive Manufacturing constraints: computes optimal build orientation,
    quantifies overhang angle distributions, unsupported surface area, bed contact area,
    support volume estimates, and geometric stability.

    Exports a separate 'oriented_model.stl' without overwriting the original optimized STL.
    """
    start_time = time.time()
    raw_path = stl_path or filepath or file_path
    if not raw_path:
        from src.pipeline_state import get_current_pipeline_state
        effective_cad = cad_path or get_current_pipeline_state().cad_path
        base_name = os.path.splitext(os.path.basename(effective_cad))[0]
        cand = os.path.join("models", "output", base_name, "optimized_model.stl")
        if os.path.exists(cand):
            raw_path = cand
        elif os.path.exists("models/output/optimized_model.stl"):
            raw_path = "models/output/optimized_model.stl"
        else:
            raw_path = cand

    if not os.path.exists(raw_path):
        cand = os.path.join("models", raw_path)
        if os.path.exists(cand):
            raw_path = cand
        else:
            return {"status": "error", "message": f"Geometry file not found at '{raw_path}'."}

    # Determine output folder
    from src.pipeline_state import get_current_pipeline_state
    effective_cad = cad_path or get_current_pipeline_state().cad_path
    if effective_cad:
        base_name = os.path.splitext(os.path.basename(effective_cad))[0]
    else:
        base_name = os.path.splitext(os.path.basename(raw_path))[0]
        for sfx in ("_optimized", "_oriented", "_converted"):
            if base_name.endswith(sfx):
                base_name = base_name[: -len(sfx)]

    target_dir = output_dir or os.path.join("models", "output", base_name)
    os.makedirs(target_dir, exist_ok=True)

    TerminalLogger.info(f"[AM Constraint Analysis] Evaluating '{raw_path}' for 3D printing preparation...")

    mesh, resolved_file = load_or_convert_to_mesh(raw_path)
    crit_angle = float(critical_overhang_deg or 45.0)

    # 1. Compute optimal orientation
    transform_mat, orient_metrics = compute_optimal_orientation(mesh, overhang_angle_deg=crit_angle)
    oriented_mesh = mesh.copy()
    oriented_mesh.apply_transform(transform_mat)

    # 2. Export separate oriented STL
    oriented_stl_path = os.path.join(target_dir, "oriented_model.stl")
    oriented_mesh.export(oriented_stl_path)

    # Legacy copy for backward compatibility
    legacy_oriented = os.path.join("models", f"{base_name}_oriented.stl")
    try:
        import shutil
        shutil.copyfile(oriented_stl_path, legacy_oriented)
    except Exception:
        pass

    # 3. Overhang Analysis on the oriented model
    overhang_data = compute_overhang_distribution(oriented_mesh, critical_deg=crit_angle)

    orig_z = round(float(mesh.extents[2]), 2)
    orient_z = round(float(oriented_mesh.extents[2]), 2)
    raw_red = ((orig_z - orient_z) / max(orig_z, 1e-4)) * 100.0
    z_red = round(max(0.0, raw_red), 1)
    z_reduced = bool(orient_z < orig_z - 1e-4)

    result_record = {
        "status": "success",
        "stage": "Additive Manufacturing Constraint Analysis & Orientation",
        "input_geometry": raw_path,
        "oriented_stl_path": oriented_stl_path,
        "legacy_oriented_path": legacy_oriented,
        "original_z_height_mm": orig_z,
        "oriented_z_height_mm": orient_z,
        "z_height_reduced": z_reduced,
        "z_height_reduction_pct": z_red,
        "z_height_change_pct": round(raw_red, 1),
        "oriented_dimensions_xyz_mm": [round(float(v), 2) for v in oriented_mesh.extents],
        "critical_overhang_angle_deg": crit_angle,
        "orientation_metrics": orient_metrics,
        "overhang_analysis": overhang_data,
        "computation_time_s": round(time.time() - start_time, 2),
    }

    # Save overhang analysis report
    overhang_file = os.path.join(target_dir, "overhang_analysis.json")
    try:
        with open(overhang_file, "w", encoding="utf-8") as f:
            json.dump(result_record, f, indent=2)
        result_record["overhang_analysis_file"] = overhang_file
    except Exception:
        pass

    TerminalLogger.info(
        f"AM Preparation Complete | Oriented Z-Height: {orient_z}mm ({z_red}% reduction) | "
        f"Unsupported Overhang Area: {overhang_data['unsupported_overhang_area_mm2']} mm^2 "
        f"({overhang_data['unsupported_area_ratio_pct']}%) | Stability: {overhang_data['geometric_stability']}"
    )

    return result_record
