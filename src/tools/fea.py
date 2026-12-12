"""FEA Structural Analysis Tool powered by SfePy & Gmsh.

Evaluates structural integrity, Von Mises stress, displacement, and Factor of Safety (FoS),
providing real physics feedback to drive the closed-loop optimization cycle.
"""

from __future__ import annotations

import logging
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from langchain_core.tools import tool
import numpy as np
from pydantic import BaseModel, Field

# Ensure SfePy has a writable config directory in sandboxed/restricted environments
if "HOME" not in os.environ or os.environ["HOME"] == "/home/niteshkumar":
    os.environ["HOME"] = "/tmp"

from src.services.fea.config import (
    AnalysisRequest,
    AnalysisType,
    BoundaryConditionsConfig,
    DistributionMethod,
    FaceSelector,
    FailureCriterion,
    FixedRegion,
    LoadConfig,
    LoadType,
    MeshSettings,
    OutputSettings,
    RegionSelectorType,
    SafetyCriteria,
    TargetRegion,
)
from src.services.fea.pipeline import FEAPipeline

logger = logging.getLogger(__name__)

FaceEnum = Literal[
    "top_face",
    "bottom_face",
    "left_face",
    "right_face",
    "front_face",
    "back_face",
    "outer_surface",
    "inner_cavity",
]

MaterialEnum = Literal[
    "aluminium_6061_t6",
    "steel_1045",
    "titanium_ti6al4v",
    "stainless_304",
    "pla",
    "petg",
    "abs",
    "nylon",
]


class FEAAnalysisInput(BaseModel):
    model_filepath: Optional[str] = Field(
        default=None,
        description="Path to the 3D geometry file (STL or STEP) to evaluate.",
    )
    filepath: Optional[str] = Field(default=None, description="Alias for model_filepath.")
    file_path: Optional[str] = Field(default=None, description="Alias for model_filepath.")
    material: Optional[MaterialEnum] = Field(
        default=None,
        description=(
            "Required material key: 'aluminium_6061_t6', 'steel_1045', 'titanium_ti6al4v', "
            "'stainless_304', 'pla', 'petg', 'abs', 'nylon'. Must be specified explicitly."
        ),
    )
    load_magnitude_n: Optional[float] = Field(
        default=None,
        description="Required magnitude of applied operational force in Newtons (N).",
    )
    applied_load_n: Optional[float] = Field(
        default=None,
        description="Alias for load_magnitude_n.",
    )
    load_direction: Optional[List[float]] = Field(
        default=None,
        description="Required 3D direction vector [dx, dy, dz] (e.g. downward is [0, 0, -1]).",
    )
    load_target_face: Optional[FaceEnum] = Field(
        default=None,
        description="Required loaded face: 'top_face' (+Z), 'bottom_face' (-Z), 'left_face' (-X), 'right_face' (+X), 'front_face' (-Y), 'back_face' (+Y), or 'outer_surface'.",
    )
    fixed_support_face: Optional[FaceEnum] = Field(
        default=None,
        description="Required fixed support face: 'bottom_face' (-Z), 'top_face' (+Z), 'left_face' (-X), 'right_face' (+X), 'front_face' (-Y), 'back_face' (+Y).",
    )
    target_fos: Optional[float] = Field(
        default=None,
        description="Required Factor of Safety (FoS) threshold.",
    )
    conditions_assumed: bool = Field(
        default=False,
        description="Set True when operating conditions are provisional assumptions rather than verified specs.",
    )
    element_size: Optional[float] = Field(
        default=2.5,
        description="Target tetrahedral mesh element size in mm. Default: 2.5 mm.",
    )
    yield_strength_mpa: Optional[float] = Field(
        default=None,
        description="Optional material yield strength override in MPa.",
    )
    iteration: Optional[int] = Field(
        default=1,
        ge=1,
        description="Current optimization loop iteration counter.",
    )
    max_iterations: Optional[int] = Field(
        default=3,
        description="Maximum loop limit before exiting to orientation and slicing.",
    )


def validate_fea_boundary_conditions(
    *,
    load_magnitude_n: Optional[float],
    load_direction: Optional[List[float]],
    load_target_face: Optional[str],
    fixed_support_face: Optional[str],
    material: Optional[str],
    target_fos: Optional[float],
    conditions_assumed: bool = False,
) -> Dict[str, Any]:
    """Strictly validates all 6 named FEA fields without silently filling defaults or swapping faces."""
    from src.services.fea.materials import MATERIAL_LIBRARY

    errors: List[str] = []
    if material is None or not str(material).strip():
        errors.append("material")
    elif str(material).strip().lower() not in MATERIAL_LIBRARY:
        errors.append(f"material (unknown '{material}')")

    if load_magnitude_n is None or not math.isfinite(float(load_magnitude_n)) or float(load_magnitude_n) <= 0.0:
        errors.append("load_magnitude_n (> 0 N)")

    norm_dir: Optional[List[float]] = None
    if load_direction is None or not isinstance(load_direction, (list, tuple)) or len(load_direction) != 3:
        errors.append("load_direction ([dx, dy, dz])")
    else:
        vec = [float(v) for v in load_direction]
        nrm = math.sqrt(sum(v * v for v in vec))
        if not math.isfinite(nrm) or nrm <= 1e-9:
            errors.append("load_direction (non-zero vector)")
        else:
            norm_dir = [round(v / nrm, 6) for v in vec]

    if not load_target_face or not str(load_target_face).strip():
        errors.append("load_target_face")
    if not fixed_support_face or not str(fixed_support_face).strip():
        errors.append("fixed_support_face")
    if load_target_face and fixed_support_face and str(load_target_face).strip().lower() == str(fixed_support_face).strip().lower():
        errors.append("load_target_face != fixed_support_face (load and fixed support cannot collapse to identical face selector)")

    if target_fos is None or not math.isfinite(float(target_fos)) or float(target_fos) <= 0.0:
        errors.append("target_fos (> 0)")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "normalized_direction": norm_dir,
        "validation_mode": "PROVISIONAL_ASSUMED" if conditions_assumed else "VERIFIED_EXPLICIT_INPUTS",
    }


@tool(args_schema=FEAAnalysisInput)
def run_fea_analysis(
    model_filepath: Optional[str] = None,
    filepath: Optional[str] = None,
    file_path: Optional[str] = None,
    material: Optional[MaterialEnum] = None,
    load_magnitude_n: Optional[float] = None,
    applied_load_n: Optional[float] = None,
    load_direction: Optional[List[float]] = None,
    load_target_face: Optional[FaceEnum] = None,
    fixed_support_face: Optional[FaceEnum] = None,
    target_fos: Optional[float] = None,
    conditions_assumed: bool = False,
    element_size: Optional[float] = 2.5,
    yield_strength_mpa: Optional[float] = None,
    iteration: Optional[int] = 1,
    max_iterations: Optional[int] = 3,
) -> Dict[str, Any]:
    """Runs high-fidelity finite element analysis (FEA) using SfePy and Gmsh.

    Solves 3D linear static elasticity (Hooke's law), calculates nodal displacements,
    evaluates von Mises stress fields, and computes the Factor of Safety (FoS).
    Requires all 6 explicit engineering boundary condition fields without guessing defaults.
    """
    raw_path = model_filepath or filepath or file_path
    if not raw_path or not str(raw_path).strip():
        return {
            "status": "error",
            "message": "Missing required 'model_filepath' (no default CAD model substituted).",
            "retryable": False,
        }
    resolved_path = raw_path

    # Check candidates if path does not exist verbatim
    if not os.path.exists(resolved_path):
        candidates = [
            os.path.join("models", raw_path),
            os.path.join("examples/endcap", os.path.basename(raw_path)),
            os.path.join("models", os.path.basename(raw_path)),
        ]
        for c in candidates:
            if os.path.exists(c):
                resolved_path = c
                break

    if not os.path.exists(resolved_path):
        return {
            "status": "error",
            "message": f"Input model file not found: {raw_path}. Checked: {resolved_path}",
        }

    # If input is STEP, convert to STL to guarantee tetrahedral meshing compatibility
    input_for_fea = resolved_path
    if resolved_path.lower().endswith((".step", ".stp")):
        from src.tools.orientation import load_or_convert_to_mesh

        _, intermediate_stl = load_or_convert_to_mesh(resolved_path)
        input_for_fea = intermediate_stl

    # Validate ALL 6 named engineering boundary condition fields strictly before FEA
    eff_load_n = load_magnitude_n if load_magnitude_n is not None else applied_load_n
    bc_check = validate_fea_boundary_conditions(
        load_magnitude_n=eff_load_n,
        load_direction=load_direction,
        load_target_face=load_target_face,
        fixed_support_face=fixed_support_face,
        material=material,
        target_fos=target_fos,
        conditions_assumed=conditions_assumed,
    )
    if not bc_check["valid"]:
        return {
            "status": "error",
            "message": (
                f"Invalid or missing required boundary condition(s): {', '.join(bc_check['errors'])}. "
                "DO NOT call run_fea_analysis with null/None, zero, swapped, or guessed values!"
            ),
            "retryable": False,
        }

    iter_num = iteration or 1
    max_iter = max_iterations or 3
    target_safety = float(target_fos)
    load_val = float(eff_load_n)
    direction_vec = bc_check["normalized_direction"]

    target_face = load_target_face
    support_face = fixed_support_face
    elem_size = max(float(element_size or 2.5), 1.5)
    mat_key = str(material).strip().lower()

    job_id = f"fea_{Path(resolved_path).stem}_iter{iter_num}_{uuid.uuid4().hex[:6]}"
    output_dir = Path("output/fea_agent")
    job_dir = output_dir / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the AnalysisRequest for SfePy
    try:
        req = AnalysisRequest(
            job_id=job_id,
            input_model_path=str(input_for_fea),
            material=mat_key,
            analysis_type=AnalysisType.STATIC_LINEAR,
            boundary_conditions=BoundaryConditionsConfig(
                fixed_regions=[
                    FixedRegion(
                        type=RegionSelectorType.FACE,
                        selector=support_face,
                        description=f"Fixed support on {support_face}",
                    )
                ]
            ),
            loads=[
                LoadConfig(
                    type=LoadType.FORCE,
                    target=TargetRegion(type=RegionSelectorType.FACE, selector=target_face),
                    magnitude=float(load_val),
                    unit="N",
                    direction=direction_vec,
                    distribution=DistributionMethod.FACE_DISTRIBUTED,
                    description=f"{load_val} N force on {target_face}",
                )
            ],
            mesh_settings=MeshSettings(
                target_element_size=float(elem_size),
                second_order_elements=False,
            ),
            safety_criteria=SafetyCriteria(
                required_safety_factor=float(target_safety),
                failure_criterion=FailureCriterion.VON_MISES_YIELD,
            ),
            output_settings=OutputSettings(
                generate_json=True,
                generate_report=True,
                generate_visualization=True,
                save_mesh=True,
                save_solution=True,
            ),
            output_dir=str(output_dir),
        )
    except Exception as validation_err:
        return {
            "status": "error",
            "message": f"Invalid FEA configuration: {validation_err}",
            "retryable": False,
        }

    try:
        pipeline = FEAPipeline()
        fea_res = pipeline.run(req)

        max_von_mises = (
            round(fea_res.stress.max_von_mises_mpa, 2)
            if fea_res.stress and fea_res.stress.max_von_mises_mpa is not None
            else 0.0
        )
        avg_von_mises = (
            round(fea_res.stress.avg_von_mises_mpa, 2)
            if fea_res.stress and fea_res.stress.avg_von_mises_mpa is not None
            else 0.0
        )
        max_displacement = (
            round(fea_res.displacement.max_magnitude_mm, 5)
            if fea_res.displacement and fea_res.displacement.max_magnitude_mm is not None
            else 0.0
        )
        calculated_fos = (
            round(fea_res.safety.factor_of_safety, 2)
            if fea_res.safety and fea_res.safety.factor_of_safety is not None
            else 0.0
        )
        safety_margin = (
            round(fea_res.safety.margin, 2)
            if fea_res.safety and fea_res.safety.margin is not None
            else 0.0
        )
        safety_status = (
            fea_res.safety.status.value if fea_res.safety else "unknown"
        )
        critical_loc = (
            fea_res.stress.max_location_mm if fea_res.stress else [0.0, 0.0, 0.0]
        )
        mesh_nodes = fea_res.mesh_stats.num_nodes if fea_res.mesh_stats else 0
        mesh_elements = fea_res.mesh_stats.num_elements if fea_res.mesh_stats else 0

        # Assess compliance
        is_good = (
            calculated_fos >= target_safety
            if (calculated_fos and math.isfinite(calculated_fos))
            else False
        )

        loop_limit_reached = iter_num >= max_iter

        if is_good:
            verdict = "GOOD - STRUCTURAL COMPLIANCE VERIFIED"
            next_step = "PROCEED_TO_ORIENTATION"
            recommendation = (
                f"Factor of Safety ({calculated_fos}) satisfies target ({target_safety}). "
                f"Design is structurally compliant. Proceed to auto-orientation and slicing."
            )
        elif not loop_limit_reached:
            verdict = "NOT GOOD - INSUFFICIENT SAFETY MARGIN"
            next_step = "RE_OPTIMIZE"
            recommendation = (
                f"Factor of Safety ({calculated_fos}) is below target ({target_safety}). "
                f"Increase section volume fraction and re-run topology optimization."
            )
        else:
            verdict = "LOOP LIMIT REACHED - PROCEEDING WITH CURRENT CONFIG"
            next_step = "PROCEED_TO_ORIENTATION"
            recommendation = (
                f"Reached loop limit of {max_iter} iterations. Proceeding to manufacturing."
            )

        # Artifact locations
        artifacts = {
            "result_json": fea_res.result_json_path or str(job_dir / "result.json"),
            "report_md": fea_res.report_md_path or str(job_dir / "report.md"),
            "result_vtk": fea_res.result_vtk_path or str(job_dir / "result.vtk"),
            "visualization_png": fea_res.visualization_png_path or str(job_dir / "visualizations" / f"{job_id}_contour.png"),
        }

        return {
            "status": "success",
            "is_placeholder": False,
            "engine": "SfePy 3D Linear Static Elasticity",
            "is_good": is_good,
            "stage": f"FEA Structural Validation (Iteration {iter_num}/{max_iter})",
            "model_evaluated": resolved_path,
            "geometry_sha256": fea_res.geometry_sha256,
            "config_fingerprint": fea_res.config_fingerprint,
            "validation_mode": bc_check["validation_mode"],
            "material": mat_key,
            "boundary_conditions": {
                "material": mat_key,
                "load_magnitude_n": load_val,
                "load_direction": direction_vec,
                "load_target_face": target_face,
                "fixed_support_face": support_face,
                "target_fos": target_safety,
            },
            "iteration": iter_num,
            "max_iterations": max_iter,
            "loop_limit_reached": loop_limit_reached,
            "next_step": next_step,
            "verdict": verdict,
            "recommendation": recommendation,
            "factor_of_safety": calculated_fos,
            "target_fos": target_safety,
            "safety_margin": safety_margin,
            "safety_status": safety_status,
            "max_von_mises_stress_mpa": max_von_mises,
            "avg_von_mises_stress_mpa": avg_von_mises,
            "max_displacement_mm": max_displacement,
            "critical_location_mm": critical_loc,
            "mesh_stats": {"nodes": mesh_nodes, "elements": mesh_elements},
            "artifacts": artifacts,
            "fea_results": {
                "max_von_mises_stress_mpa": max_von_mises,
                "yield_strength_mpa": fea_res.safety.reference_strength_mpa if fea_res.safety else 276.0,
                "max_displacement_mm": max_displacement,
                "factor_of_safety": calculated_fos,
                "target_fos": target_safety,
                "applied_load_n": load_val,
                "compliance_pass": is_good,
            },
        }

    except Exception as exc:
        logger.exception("FEA solve error: %s", exc)
        return {
            "status": "error",
            "message": f"SfePy FEA execution failed: {exc}",
            "is_placeholder": False,
            "is_good": False,
            "next_step": "RE_TRY",
        }


# Backwards-compatibility aliases
FEAPINNAnalysisInput = FEAAnalysisInput
run_fea_pinn_analysis = run_fea_analysis
