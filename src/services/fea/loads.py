"""Applied loads and Natural Language Load Intent Parser for SfePy."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .boundary_conditions import resolve_region_expression
from .config import (
    DistributionMethod,
    FaceSelector,
    FixedRegion,
    LoadConfig,
    LoadType,
    RegionSelectorType,
    TargetRegion,
)
from .meshing import VolumeMesh

logger = logging.getLogger(__name__)

# Unit conversion factors to standard: Force -> N, Stress/Pressure -> MPa, Acceleration -> mm/s^2
_FORCE_UNITS: Dict[str, float] = {
    "n": 1.0,
    "newtons": 1.0,
    "newton": 1.0,
    "kn": 1000.0,
    "kilonewton": 1000.0,
    "kilonewtons": 1000.0,
    "mn": 1e6,
    "lbf": 4.44822,
}

_PRESSURE_UNITS: Dict[str, float] = {
    "mpa": 1.0,
    "pa": 1e-6,
    "kpa": 1e-3,
    "bar": 0.1,
    "bars": 0.1,
    "psi": 0.00689476,
}


def convert_force_to_newtons(magnitude: float, unit: str) -> float:
    """Convert given force magnitude to Newtons."""
    norm = unit.strip().lower()
    factor = _FORCE_UNITS.get(norm, 1.0)
    return magnitude * factor


def convert_pressure_to_mpa(magnitude: float, unit: str) -> float:
    """Convert given pressure magnitude to MPa (N/mm^2)."""
    norm = unit.strip().lower()
    factor = _PRESSURE_UNITS.get(norm, 1.0)
    return magnitude * factor


def compute_surface_area(mesh: VolumeMesh, node_indices: List[int]) -> float:
    """Estimate the surface area (in mm^2) spanned by a set of nodes on the boundary."""
    node_set = set(node_indices)
    coords = mesh.nodes
    area = 0.0

    # Look through outer facets of tetrahedra
    # A tet has 4 faces: (0,1,2), (0,2,3), (0,3,1), (1,3,2)
    face_defs = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
    for elem in mesh.elements:
        c_nodes = elem[:4]
        for f in face_defs:
            f_nodes = [c_nodes[k] for k in f]
            if all(n in node_set for n in f_nodes):
                p0, p1, p2 = coords[f_nodes[0]], coords[f_nodes[1]], coords[f_nodes[2]]
                tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
                area += tri_area

    # Fallback if facet area is degenerate
    if area < 1e-6:
        # Approximate area from bounding box of selected nodes
        sub_pts = coords[node_indices]
        ext = np.ptp(sub_pts, axis=0)
        nonzero_ext = [e for e in ext if e > 1e-3]
        if len(nonzero_ext) >= 2:
            area = float(nonzero_ext[0] * nonzero_ext[1])
        else:
            area = max(1.0, float(len(node_indices)))

    return max(1e-4, area)


def build_load_definitions(
    loads: List[LoadConfig],
    mesh: VolumeMesh,
) -> Tuple[dict, dict, list]:
    """Resolve load specifications into SfePy materials, regions, and equation term strings.

    Args:
        loads: List of LoadConfig objects.
        mesh: VolumeMesh.

    Returns:
        Tuple of (load_materials_dict, load_regions_dict, equation_terms_list).
    """
    materials_dict: dict = {}
    regions_dict: dict = {}
    eq_terms: list = []

    for i, ld in enumerate(loads):
        load_name = f"Load_{i + 1}"

        if ld.type == LoadType.GRAVITY:
            # Body force: b = rho * g (requires density in material)
            # Default direction [0, 0, -1] * 9810 mm/s^2
            accel_val = convert_force_to_newtons(ld.magnitude, ld.unit) if ld.magnitude else 9810.0
            dir_vec = np.array(ld.direction, dtype=np.float64)
            norm = np.linalg.norm(dir_vec)
            if norm > 0:
                dir_vec /= norm
            gravity_vec = (dir_vec * accel_val).reshape(3, 1)

            materials_dict[f"mat_{load_name}"] = ({f"val_{load_name}": gravity_vec},)
            eq_terms.append(f"dw_volume_lvf.i.Omega(mat_{load_name}.val_{load_name}, v)")
            logger.info("Added gravity load: magnitude=%.2f mm/s^2, direction=%s", accel_val, dir_vec.tolist())
            continue

        # Force or Pressure load on a region
        if ld.target is None:
            continue

        region_name = f"Region_{load_name}"
        expr, matched_nodes = resolve_region_expression(
            selector_type=ld.target.type,
            face_selector=ld.target.selector,
            bbox=ld.target.bbox,
            mesh=mesh,
        )

        if len(matched_nodes) == 0:
            raise ValueError(f"Load #{i + 1} ({ld.description}) matched 0 nodes on mesh. Check target region.")

        regions_dict[region_name] = (expr, "facet")

        if ld.type == LoadType.FORCE:
            total_force_n = convert_force_to_newtons(ld.magnitude, ld.unit)
            dir_vec = np.array(ld.direction, dtype=np.float64)
            norm = np.linalg.norm(dir_vec)
            if norm > 0:
                dir_vec /= norm

            if ld.distribution == DistributionMethod.FACE_DISTRIBUTED:
                # Traction = Total Force / Face Area (N/mm^2 = MPa)
                area = compute_surface_area(mesh, matched_nodes)
                traction_mag = total_force_n / area
                traction_vec = (dir_vec * traction_mag).reshape(3, 1)
                materials_dict[f"mat_{load_name}"] = ({f"val_{load_name}": traction_vec},)
                eq_terms.append(f"dw_surface_ltr.i.{region_name}(mat_{load_name}.val_{load_name}, v)")
                logger.info(
                    "Face traction load '%s': total=%.1f N, area=%.2f mm^2, traction=%.4f MPa, %d nodes",
                    load_name, total_force_n, area, traction_mag, len(matched_nodes)
                )
            elif ld.distribution == DistributionMethod.POINT:
                # Point load: concentrated force on closest node or distributed evenly on nodes
                f_per_node = (dir_vec * (total_force_n / len(matched_nodes))).reshape(3, 1)
                materials_dict[f"mat_{load_name}"] = ({f"val_{load_name}": f_per_node},)
                eq_terms.append(f"dw_point_load.i.{region_name}(mat_{load_name}.val_{load_name}, v)")
                logger.info("Point load '%s': total=%.1f N on %d nodes", load_name, total_force_n, len(matched_nodes))

        elif ld.type == LoadType.PRESSURE:
            pressure_mpa = convert_pressure_to_mpa(ld.magnitude, ld.unit)
            # Pressure acts normal or in direction
            materials_dict[f"mat_{load_name}"] = ({f"val_{load_name}": float(pressure_mpa)},)
            eq_terms.append(f"dw_surface_pressure.i.{region_name}(mat_{load_name}.val_{load_name}, v)")
            logger.info("Pressure load '%s': %.3f MPa on region '%s'", load_name, pressure_mpa, region_name)

    return materials_dict, regions_dict, eq_terms


# ---------------------------------------------------------------------------
# Natural Language Load Intent Parser
# ---------------------------------------------------------------------------


def parse_natural_language_intent(prompt: str) -> Dict[str, Any]:
    """Parse engineering load and support intent from natural language prompts.

    Examples:
        - "Apply 500 N downward on the top face. Fix the bottom face."
        - "Apply 0.5 MPa internal pressure inside the cavity."
        - "Apply 200 N sideways load on the right face. Fix bottom face."
        - "Include self-weight."

    Returns:
        Structured dictionary matching AnalysisRequest configuration fields.
    """
    text = prompt.strip()
    fixed_regions = []
    loads = []

    # 1. Parse fixed support intent
    if re.search(r"fix(?:ed|ing)?\s+(?:the\s+)?bottom(?:\s+face)?", text, re.I):
        fixed_regions.append({"type": "face", "selector": "bottom_face", "description": "Fixed bottom face"})
    elif re.search(r"fix(?:ed|ing)?\s+(?:the\s+)?top(?:\s+face)?", text, re.I):
        fixed_regions.append({"type": "face", "selector": "top_face", "description": "Fixed top face"})
    elif re.search(r"fix(?:ed|ing)?\s+(?:the\s+)?left(?:\s+face)?", text, re.I):
        fixed_regions.append({"type": "face", "selector": "left_face", "description": "Fixed left face"})
    elif re.search(r"fix(?:ed|ing)?\s+(?:the\s+)?right(?:\s+face)?", text, re.I):
        fixed_regions.append({"type": "face", "selector": "right_face", "description": "Fixed right face"})
    else:
        # Default fallback support if not mentioned
        fixed_regions.append({"type": "face", "selector": "bottom_face", "description": "Auto-selected bottom face support"})

    # 2. Parse force magnitude and unit
    force_match = re.search(r"(\d+(?:\.\d+)?)\s*(kn|kilonewton|newton|n|lbf)\b", text, re.I)
    pressure_match = re.search(r"(\d+(?:\.\d+)?)\s*(mpa|kpa|pa|bar|bars|psi)\b", text, re.I)

    # 3. Parse target selector
    target_selector = "top_face"
    if re.search(r"\bon\s+(?:the\s+)?top(?:\s+face)?", text, re.I):
        target_selector = "top_face"
    elif re.search(r"\bon\s+(?:the\s+)?bottom(?:\s+face)?", text, re.I):
        target_selector = "bottom_face"
    elif re.search(r"\bon\s+(?:the\s+)?left(?:\s+face)?", text, re.I):
        target_selector = "left_face"
    elif re.search(r"\bon\s+(?:the\s+)?right(?:\s+face)?", text, re.I):
        target_selector = "right_face"
    elif re.search(r"\bon\s+(?:the\s+)?front(?:\s+face)?", text, re.I):
        target_selector = "front_face"
    elif re.search(r"\bon\s+(?:the\s+)?back(?:\s+face)?", text, re.I):
        target_selector = "back_face"
    elif re.search(r"cavity|inner", text, re.I):
        target_selector = "inner_cavity"

    # 4. Parse direction
    direction = [0.0, 0.0, -1.0]  # default downward
    if re.search(r"downward|down|-z", text, re.I):
        direction = [0.0, 0.0, -1.0]
    elif re.search(r"upward|up|\+z", text, re.I):
        direction = [0.0, 0.0, 1.0]
    elif re.search(r"sideways|lateral|\+x", text, re.I):
        direction = [1.0, 0.0, 0.0]
    elif re.search(r"-x", text, re.I):
        direction = [-1.0, 0.0, 0.0]
    elif re.search(r"\+y", text, re.I):
        direction = [0.0, 1.0, 0.0]
    elif re.search(r"-y", text, re.I):
        direction = [0.0, -1.0, 0.0]

    # 5. Build load object
    if force_match:
        mag = float(force_match.group(1))
        unit = force_match.group(2).upper()
        loads.append({
            "type": "force",
            "target": {"type": "face", "selector": target_selector},
            "magnitude": mag,
            "unit": unit,
            "direction": direction,
            "distribution": "face_distributed",
            "description": f"{mag} {unit} force on {target_selector}",
        })
    elif pressure_match:
        mag = float(pressure_match.group(1))
        unit = pressure_match.group(2).upper()
        loads.append({
            "type": "pressure",
            "target": {"type": "face", "selector": target_selector},
            "magnitude": mag,
            "unit": unit,
            "direction": direction,
            "description": f"{mag} {unit} pressure on {target_selector}",
        })
    else:
        # Default load if none detected
        loads.append({
            "type": "force",
            "target": {"type": "face", "selector": "top_face"},
            "magnitude": 500.0,
            "unit": "N",
            "direction": [0.0, 0.0, -1.0],
            "distribution": "face_distributed",
            "description": "Default 500 N downward compressive force on top face",
        })

    # 6. Self-weight / Gravity
    if re.search(r"gravity|self[- ]weight|weight", text, re.I):
        loads.append({
            "type": "gravity",
            "magnitude": 9810.0,
            "unit": "N",
            "direction": [0.0, 0.0, -1.0],
            "description": "Self-weight gravity load (9810 mm/s^2)",
        })

    # 7. Extract material if mentioned
    material = "aluminium_6061_t6"
    if re.search(r"steel|1045", text, re.I):
        material = "steel_1045"
    elif re.search(r"titanium|ti6al4v", text, re.I):
        material = "titanium_ti6al4v"
    elif re.search(r"pla", text, re.I):
        material = "pla"
    elif re.search(r"nylon", text, re.I):
        material = "nylon"
    elif re.search(r"petg", text, re.I):
        material = "petg"
    elif re.search(r"stainless", text, re.I):
        material = "stainless_304"

    # 8. Extract required FOS if mentioned
    fos_match = re.search(r"(?:fos|safety factor|factor of safety)\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)", text, re.I)
    required_fos = float(fos_match.group(1)) if fos_match else 1.5

    return {
        "material": material,
        "boundary_conditions": {"fixed_regions": fixed_regions},
        "loads": loads,
        "safety_criteria": {
            "required_safety_factor": required_fos,
            "failure_criterion": "von_mises_yield",
        },
    }
