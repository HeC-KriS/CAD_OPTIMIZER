"""Independent Validator for CAD Understanding & Feature Protection Outputs.

Verifies:
1. All referenced face_tags & stable_refs exist in the CAD kernel extraction.
2. Dimensions and physical measurements match OpenCASCADE measurements.
3. Every protected feature maps strictly to real CAD faces.
4. Safety invariant: NO UNKNOWN feature is ever classified as POTENTIALLY_DESIGNABLE.
5. Source STEP file SHA-256 hash remains bit-for-bit unmodified.
6. Strict isolation: NO topology optimization (pyMOTO) or FEA (SfePy) execution occurred.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from src.services.cad_analysis.cad_geometry_extractor import (
    CADGeometryExtraction,
    compute_file_sha256,
)
from src.services.cad_analysis.feature_protection import ProtectionMapResult


def validate_cad_analysis_outputs(
    cad_path: str,
    sha256_before: str,
    extraction: CADGeometryExtraction,
    protection_map: ProtectionMapResult,
    output_dir: str,
    rendered_views: Dict[str, str],
    vision_result: Optional_Dict = None,
) -> Dict[str, Any]:
    """Runs independent verification checks over CAD analysis artifacts & isolation invariants."""
    errors: List[str] = []
    checks: Dict[str, bool] = {}

    valid_face_tags = {f.face_tag for f in extraction.faces}
    valid_stable_refs = {f.stable_ref for f in extraction.faces}
    face_by_tag = {f.face_tag: f for f in extraction.faces}

    # 1. All referenced face_tags & stable_refs exist in extracted CAD geometry
    missing_tags: List[int] = []
    missing_refs: List[str] = []
    for fc in extraction.feature_candidates:
        for ft in fc.face_tags:
            if ft not in valid_face_tags:
                missing_tags.append(ft)
        for sr in fc.stable_refs:
            if sr not in valid_stable_refs:
                missing_refs.append(sr)
    for ft_key in protection_map.face_classifications:
        if int(ft_key) not in valid_face_tags:
            missing_tags.append(int(ft_key))
    for reg in protection_map.regions:
        for ft in reg.face_tags:
            if ft not in valid_face_tags:
                missing_tags.append(ft)
        for sr in reg.stable_refs:
            if sr not in valid_stable_refs:
                missing_refs.append(sr)

    checks["all_face_ids_exist"] = len(missing_tags) == 0 and len(missing_refs) == 0
    if not checks["all_face_ids_exist"]:
        errors.append(f"Invalid face references: missing_tags={missing_tags}, missing_refs={missing_refs}")

    # 2. Geometric dimensions match OpenCASCADE bounds & plausible positive volume/area
    dim_diffs = [
        abs((extraction.bbox_max_mm[i] - extraction.bbox_min_mm[i]) - extraction.dimensions_mm[i])
        for i in range(3)
    ]
    area_sum = sum(f.area_mm2 for f in extraction.faces)
    checks["dimensions_match_kernel"] = (
        extraction.total_volume_mm3 > 0.0
        and extraction.total_surface_area_mm2 > 0.0
        and max(dim_diffs) < 1e-2
        and abs(area_sum - extraction.total_surface_area_mm2) < 1.0
    )
    if not checks["dimensions_match_kernel"]:
        errors.append("Extracted dimensions or surface area sum disagree with CAD kernel totals.")

    # 3. Protected features correspond to actual geometry & cover all extracted faces
    prot_regions = [r for r in protection_map.regions if r.classification == "PROTECTED"]
    checks["protected_features_map_to_real_geometry"] = (
        len(prot_regions) > 0
        and all(len(r.face_tags) > 0 and all(t in face_by_tag for t in r.face_tags) for r in prot_regions)
        and len(protection_map.face_classifications) == extraction.faces_count
    )
    if not checks["protected_features_map_to_real_geometry"]:
        errors.append("Protected feature regions do not cover valid real CAD face tags.")

    # 4. Invariant: NO UNKNOWN region or ambiguous/BSpline feature marked POTENTIALLY_DESIGNABLE
    unknown_violations: List[str] = []
    for reg in protection_map.regions:
        if reg.classification == "POTENTIALLY_DESIGNABLE":
            if "unknown" in reg.region_id.lower() or "unknown" in reg.feature_type.lower():
                unknown_violations.append(reg.region_id)
            if any("bspline" in face_by_tag[ft].surface_type.lower() for ft in reg.face_tags if ft in face_by_tag):
                unknown_violations.append(f"{reg.region_id} (contains unverified BSpline face)")
    checks["no_unknown_classified_as_designable"] = len(unknown_violations) == 0
    if not checks["no_unknown_classified_as_designable"]:
        errors.append(f"Safety violation: UNKNOWN/unverified features marked POTENTIALLY_DESIGNABLE: {unknown_violations}")

    # 4b. Volumetric invariant: non-overlapping partitions & local uncertainty (when volumetric analysis enabled)
    vs = protection_map.volumetric_summary
    if vs is not None:
        checks["volumetric_categories_mutually_exclusive"] = bool(vs.categories_mutually_exclusive)
        checks["uncertainty_remains_local"] = bool(vs.uncertainty_remains_local)
        if not checks["volumetric_categories_mutually_exclusive"]:
            errors.append("Volumetric partition categories overlap or do not sum to sampled solid volume.")
        if vs.unknown_volume_mm3 > 0 and vs.unknown_volume_pct >= 99.0 and vs.total_voxels_in_solid > 10:
            errors.append("Unknown volume flooded entire component instead of remaining strictly local.")

    # 5. Original STEP file SHA-256 unchanged
    sha_after = compute_file_sha256(cad_path)
    checks["original_step_unmodified"] = (sha256_before == sha_after == extraction.cad_sha256)
    if not checks["original_step_unmodified"]:
        errors.append("Original CAD STEP file hash changed during analysis.")

    # 6. Protection map references correct original model & CAD_ANALYSIS_ONLY mode
    checks["protection_map_references_correct_model"] = (
        os.path.abspath(protection_map.cad_path) == os.path.abspath(cad_path)
        and protection_map.execution_mode == "CAD_ANALYSIS_ONLY"
    )
    if not checks["protection_map_references_correct_model"]:
        errors.append("Protection map CAD path or execution_mode mismatch.")

    # 7. Required 8 views + no forbidden topology/FEA/manufacturing artifacts in output_dir
    required_views = {"isometric", "front", "rear", "top", "bottom", "left", "right", "cross_section"}
    checks["all_required_views_generated"] = required_views.issubset(set(rendered_views.keys())) and all(
        os.path.exists(rendered_views[k]) for k in required_views
    )
    if not checks["all_required_views_generated"]:
        errors.append(f"Missing required CAD views. Generated={list(rendered_views.keys())}")

    forbidden_outputs = [
        "optimized_model.stl",
        "optimized_density.npy",
        "optimized_design.vti",
        "fea_result.json",
        "toolpath.gcode",
    ]
    found_forbidden = [f for f in forbidden_outputs if os.path.exists(os.path.join(output_dir, f))]
    forbidden_modules_loaded = [
        m for m in ("pymoto", "src.tools.topology_engine", "src.services.fea.pipeline", "src.services.fea.solver")
        if m in sys.modules
    ]
    checks["no_topology_or_fea_executed"] = (len(found_forbidden) == 0 and len(forbidden_modules_loaded) == 0)
    if not checks["no_topology_or_fea_executed"]:
        errors.append(
            f"Isolation violation: forbidden_outputs={found_forbidden}, loaded_modules={forbidden_modules_loaded}"
        )

    return {
        "all_checks_passed": len(errors) == 0 and all(checks.values()),
        "checks": checks,
        "errors": errors,
        "step_sha256_verified": sha_after,
        "faces_verified_count": len(valid_face_tags),
        "vision_status": vision_result.get("status") if isinstance(vision_result, dict) else "not_run",
    }


Optional_Dict = Any
