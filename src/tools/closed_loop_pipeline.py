"""Closed-Loop Intelligent Topology Optimization, SfePy FEA Validation,
Acceptance Gate, Manufacturing Compatibility, and Versioned Artifact Orchestrator.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.common.constants import FDM_MATERIALS, NON_FDM_MATERIALS
from src.config import TopologyOptimizationConfig
from src.logger import TerminalLogger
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
from src.services.fea.materials import get_material
from src.services.fea.pipeline import FEAPipeline
from src.tools.cad_analyzer import (
    EngineeringAssumptions,
    FeatureClassification,
    analyze_component_and_determine_loads,
    save_engineering_assumptions_and_classification,
)
from src.tools.geometry_reconstructor import generate_comparison_visuals
from src.tools.topology_engine import TopologyOptimizationEngine


def _export_original_cad_stl(cad_path: str, output_stl_path: str) -> str:
    """Exports an exact B-Rep-derived STL of the original STEP/STL input for baseline comparisons."""
    os.makedirs(os.path.dirname(output_stl_path) or ".", exist_ok=True)
    if cad_path.lower().endswith(".stl") and os.path.exists(cad_path):
        shutil.copyfile(cad_path, output_stl_path)
        return output_stl_path
    try:
        import gmsh

        was_init = bool(gmsh.isInitialized())
        if not was_init:
            gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.95)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.add("orig_cad_ref")
        gmsh.model.occ.importShapes(cad_path)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.write(output_stl_path)
        try:
            gmsh.clear()
        except Exception:
            pass
        if not was_init:
            try:
                gmsh.finalize()
            except Exception:
                pass
    except Exception:
        from src.tools.orientation import load_or_convert_to_mesh
        _, tmp_stl = load_or_convert_to_mesh(cad_path)
        if tmp_stl and os.path.exists(tmp_stl):
            shutil.copyfile(tmp_stl, output_stl_path)
    return output_stl_path


# ==============================================================================
# Manufacturing Process Compatibility Checker (Phase 6 Item 19)
# ==============================================================================


def check_manufacturing_compatibility(
    material_name: str,
    requested_process: Optional[str] = None,
    min_wall_thickness_mm: float = 1.6,
    pins_preserved: bool = True,
    bore_open: bool = True,
) -> Dict[str, Any]:
    """Determines valid manufacturing processes from engineering material & geometry
    and strictly prevents polymer FDM G-code mismatch for metals.
    """
    norm_mat = (material_name or "aluminium_6061_t6").strip().lower()
    req_proc = (requested_process or "").strip().lower() or None

    if norm_mat in NON_FDM_MATERIALS:
        supported = ["cnc_machining_5axis", "cnc_mill_turn", "metal_lpbf_dmls"]
        recommended = "cnc_machining_5axis" if min_wall_thickness_mm >= 1.2 else "metal_lpbf_dmls"
        blocked = ["fdm_polymer", "sla_dlp_resin"]
        wall_min_req = 1.2
    elif norm_mat in FDM_MATERIALS:
        supported = ["fdm_polymer"]
        if norm_mat == "nylon":
            supported.append("sls_powder")
        recommended = "fdm_polymer"
        blocked = ["metal_lpbf_dmls"]
        wall_min_req = 0.8
    else:
        supported = ["sla_dlp_resin", "cnc_machining_5axis"]
        recommended = "cnc_machining_5axis"
        blocked = []
        wall_min_req = 1.0

    selected = req_proc or recommended
    is_compatible = selected in supported and selected not in blocked
    warnings: List[str] = []

    if req_proc in blocked:
        warnings.append(
            f"BLOCKED PROCESS MISMATCH: Material '{norm_mat}' is incompatible with requested process "
            f"'{req_proc}'. Use {', '.join(supported)} instead."
        )
    elif norm_mat in NON_FDM_MATERIALS:
        warnings.append(
            f"Notice: Material '{norm_mat}' requires CNC machining or Metal LPBF; standard polymer FDM slicing "
            "is blocked for production approval (experimental preview only)."
        )

    wall_ok = float(min_wall_thickness_mm) >= wall_min_req
    if not wall_ok:
        warnings.append(
            f"Minimum wall thickness {min_wall_thickness_mm:.2f} mm is below {wall_min_req:.2f} mm threshold for {selected}."
        )
    if not pins_preserved or not bore_open:
        warnings.append("Critical tool-access or mating geometry (bore / pins) violated.")

    return {
        "material": norm_mat,
        "recommended_process": recommended,
        "selected_process": selected,
        "supported_processes": supported,
        "blocked_processes": blocked,
        "process_compatible": bool(is_compatible and wall_ok and pins_preserved and bore_open),
        "fdm_gcode_blocked_for_production": norm_mat in NON_FDM_MATERIALS,
        "min_wall_thickness_mm": round(float(min_wall_thickness_mm), 3),
        "required_min_wall_mm": wall_min_req,
        "wall_thickness_ok": wall_ok,
        "tool_access_ok": bool(pins_preserved and bore_open),
        "warnings": warnings,
    }


# ==============================================================================
# Structural & Functional Acceptance Gate (Phase 6 Item 18)
# ==============================================================================


def evaluate_acceptance_gate(
    assumptions: EngineeringAssumptions,
    geom_validation: Dict[str, Any],
    fea_results_by_case: Dict[str, Dict[str, Any]],
    compat_report: Dict[str, Any],
    target_fos: float = 2.0,
    max_displacement_mm: float = 0.25,
    min_total_retention: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluates whether an optimized candidate meets ALL engineering, structural,
    geometric, and manufacturing acceptance gates.
    """
    reasons: List[str] = []

    assumptions_ok = bool(len(assumptions.load_cases) > 0 and len(assumptions.evidence_items) > 0)
    if not assumptions_ok:
        reasons.append("Missing documented engineering load cases or evidence.")

    geom_ok = bool(geom_validation.get("all_functional_checks_passed", False))
    if not geom_validation.get("is_watertight", False):
        reasons.append("Reconstructed STL mesh is not watertight.")
    if not geom_validation.get("single_connected_body", False):
        reasons.append("Reconstructed geometry has multiple disconnected bodies.")
    if not geom_validation.get("central_bore_open", False):
        reasons.append("Central through-bore closed or violated tolerance.")
    if geom_validation.get("conservative_od_enforced", True) and not geom_validation.get("outer_diameter_preserved", True):
        reasons.append(
            f"External flange OD deviated by {geom_validation.get('outer_diameter_deviation_mm')} mm "
            f"(nominal={geom_validation.get('nominal_outer_diameter_mm')} mm, "
            f"measured={geom_validation.get('measured_outer_diameter_mm')} mm)."
        )
    if float(geom_validation.get("thickness_deviation_mm") or 0.0) > 0.45:
        geom_ok = False
        reasons.append(
            f"Overall thickness deviated by {geom_validation.get('thickness_deviation_mm')} mm "
            f"(nominal={geom_validation.get('nominal_thickness_mm')} mm, "
            f"measured={geom_validation.get('measured_thickness_mm')} mm)."
        )
    if geom_validation.get("pins_preserved", 0) < geom_validation.get("pins_expected", 0):
        reasons.append(
            f"Only {geom_validation.get('pins_preserved')}/{geom_validation.get('pins_expected')} "
            "engagement pins preserved."
        )
    if not geom_validation.get("bottom_seating_preserved", False):
        reasons.append("Bottom annular seating surface deformed or insufficient.")

    ret_ratio = float(geom_validation.get("final_to_original_volume_ratio") or 1.0)
    retention_ok = True
    if min_total_retention is not None and ret_ratio < float(min_total_retention):
        retention_ok = False
        reasons.append(
            f"Retained volume ratio {ret_ratio:.4f} is below conservative floor {float(min_total_retention):.4f} "
            f"(excessive material removal violates conservative redesign bounds)."
        )

    fea_ok = len(fea_results_by_case) > 0
    min_fos = float("inf")
    worst_stress_mpa = 0.0
    max_disp_mm = 0.0
    max_sc_ratio = 1.0
    worst_case_id = "N/A"

    for cid, cres in fea_results_by_case.items():
        if cres.get("solver_status") != "success":
            fea_ok = False
            reasons.append(f"FEA solver failed on load case {cid} (status={cres.get('solver_status')}).")
            continue
        fos = float(cres.get("factor_of_safety") or 0.0)
        vm = float(cres.get("max_von_mises_mpa") or 0.0)
        disp = float(cres.get("max_displacement_mm") or 0.0)
        sc = float(cres.get("stress_concentration_ratio") or 1.0)
        if fos < min_fos:
            min_fos = fos
            worst_case_id = cid
        worst_stress_mpa = max(worst_stress_mpa, vm)
        max_disp_mm = max(max_disp_mm, disp)
        max_sc_ratio = max(max_sc_ratio, sc)

    if not math.isfinite(min_fos):
        min_fos = 0.0

    fos_ok = fea_ok and (min_fos >= float(target_fos))
    if fea_ok and not fos_ok:
        reasons.append(
            f"Minimum Factor of Safety ({min_fos:.3f} on {worst_case_id}) is below required target FoS={target_fos:.2f} "
            f"(peak von Mises stress={worst_stress_mpa:.2f} MPa)."
        )

    disp_ok = fea_ok and (max_disp_mm <= float(max_displacement_mm))
    if fea_ok and not disp_ok:
        reasons.append(
            f"Maximum displacement ({max_disp_mm:.4f} mm) exceeds limit ({max_displacement_mm:.4f} mm)."
        )

    proc_ok = bool(compat_report.get("process_compatible", False))
    if not proc_ok:
        reasons.extend(compat_report.get("warnings", ["Manufacturing process compatibility check failed."]))

    approved = bool(assumptions_ok and geom_ok and retention_ok and fea_ok and fos_ok and disp_ok and proc_ok)
    return {
        "status": "APPROVED_FOR_MANUFACTURING" if approved else "REJECTED",
        "production_approved": approved,
        "experimental_preview_only": not approved,
        "target_fos": float(target_fos),
        "achieved_min_fos": round(min_fos, 3),
        "worst_load_case": worst_case_id,
        "worst_max_von_mises_mpa": round(worst_stress_mpa, 3),
        "max_displacement_mm": round(max_disp_mm, 5),
        "max_displacement_limit_mm": float(max_displacement_mm),
        "max_stress_concentration_ratio": round(max_sc_ratio, 2),
        "total_retention_ratio": round(ret_ratio, 4),
        "gates": {
            "assumptions_documented": assumptions_ok,
            "geometry_and_interfaces_valid": geom_ok,
            "conservative_retention_satisfied": retention_ok,
            "fea_converged": fea_ok,
            "stress_fos_satisfied": fos_ok,
            "displacement_satisfied": disp_ok,
            "manufacturing_process_compatible": proc_ok,
        },
        "rejection_reasons": reasons,
    }


# ==============================================================================
# SfePy Multi-Load Execution & Reproducibility Verification
# ==============================================================================


def _run_sfepy_case(
    pipeline: FEAPipeline,
    stl_path: Path,
    job_id: str,
    material_name: str,
    magnitude_n: float,
    direction: List[float],
    target_selector: FaceSelector,
    support_selector: FaceSelector,
    target_fos: float,
    element_size: float,
    output_dir: Path,
    load_distribution: DistributionMethod = DistributionMethod.FACE_DISTRIBUTED,
) -> Dict[str, Any]:
    """Runs SfePy FEAPipeline cleanly without modifying SfePy equations."""
    req = AnalysisRequest(
        job_id=job_id,
        input_model_path=stl_path,
        material=material_name,
        analysis_type=AnalysisType.STATIC_LINEAR,
        boundary_conditions=BoundaryConditionsConfig(
            fixed_regions=[
                FixedRegion(
                    type=RegionSelectorType.FACE,
                    selector=support_selector,
                    description=f"Fixed support at {support_selector.value}",
                )
            ]
        ),
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                target=TargetRegion(type=RegionSelectorType.FACE, selector=target_selector),
                magnitude=float(magnitude_n),
                unit="N",
                direction=direction,
                distribution=load_distribution,
                description=f"{magnitude_n} N load on {target_selector.value}",
            )
        ],
        mesh_settings=MeshSettings(
            target_element_size=float(element_size),
            min_element_size=max(0.5, float(element_size) * 0.4),
            max_element_size=max(float(element_size) * 1.5, 2.5),
        ),
        safety_criteria=SafetyCriteria(
            required_safety_factor=float(target_fos),
            failure_criterion=FailureCriterion.VON_MISES_YIELD,
        ),
        output_settings=OutputSettings(
            generate_json=True,
            generate_report=True,
            generate_visualization=False,
            save_mesh=True,
            save_solution=True,
        ),
        output_dir=output_dir,
    )
    res = pipeline.run(req)
    return {
        "job_id": job_id,
        "input_stl": str(stl_path),
        "solver_status": res.solver_status.value,
        "mesh_nodes": res.mesh_stats.num_nodes if res.mesh_stats else 0,
        "mesh_elements": res.mesh_stats.num_elements if res.mesh_stats else 0,
        "mesh_volume_mm3": res.mesh_stats.mesh_volume_mm3 if res.mesh_stats else 0.0,
        "max_von_mises_mpa": res.stress.max_von_mises_mpa if res.stress else None,
        "avg_von_mises_mpa": res.stress.avg_von_mises_mpa if res.stress else None,
        "max_location_mm": res.stress.max_location_mm if res.stress else None,
        "max_displacement_mm": res.displacement.max_magnitude_mm if res.displacement else None,
        "factor_of_safety": res.safety.factor_of_safety if res.safety else None,
        "stress_concentration_ratio": res.safety.stress_concentration_ratio if res.safety else None,
        "safety_status": res.safety.status.value if res.safety else "error",
        "strain_energy_j": res.strain_energy_j,
        "result_json_path": res.result_json_path,
        "result_vtk_path": res.result_vtk_path,
        "errors": res.errors,
    }


def _evaluate_analytical_torsional_pin_check(
    fc: FeatureClassification,
    torque_nm: float,
    yield_strength_mpa: float,
) -> Dict[str, Any]:
    """Complements 3D SfePy runs with closed-form pin root shear/bending check for torsional LC2."""
    n_pins = max(fc.pin_count, 1)
    r_pcd = fc.pin_circle_radius_mm if fc.pin_circle_radius_mm > 0 else 15.0
    r_pin = fc.pin_radius_mm if fc.pin_radius_mm > 0 else 1.2
    pin_h = max(fc.top_z_mm - fc.deck_z_mm, 1.0)
    f_total_n = (float(torque_nm) * 1000.0) / r_pcd
    f_per_pin = f_total_n / n_pins
    area_pin = math.pi * (r_pin ** 2)
    tau_shear = f_per_pin / max(area_pin, 1e-6)
    # Bending moment at pin root (moment arm = 0.5 * pin engagement height)
    moment_arm = 0.5 * pin_h
    sigma_bend = (32.0 * f_per_pin * moment_arm) / (math.pi * ((2.0 * r_pin) ** 3))
    vm_root = math.sqrt(sigma_bend ** 2 + 3.0 * (tau_shear ** 2))
    fos_pin = yield_strength_mpa / max(vm_root, 1e-6)
    return {
        "torque_nm": float(torque_nm),
        "total_tangential_force_n": round(f_total_n, 2),
        "force_per_pin_n": round(f_per_pin, 2),
        "pin_diameter_mm": round(2.0 * r_pin, 3),
        "root_bending_mpa": round(sigma_bend, 2),
        "root_direct_shear_mpa": round(tau_shear, 2),
        "pin_root_von_mises_mpa": round(vm_root, 2),
        "pin_root_fos": round(fos_pin, 3),
    }


def verify_fea_reproducibility(
    stl_path: str,
    output_dir: str,
    material_name: str = "aluminium_6061_t6",
    magnitude_n: float = 500.0,
    target_fos: float = 2.0,
    element_size: float = 2.0,
    repeats: int = 2,
) -> Dict[str, Any]:
    """Runs identical SfePy FEA evaluations repeatedly to measure exact numerical repeatability."""
    pipe = FEAPipeline()
    runs: List[Dict[str, Any]] = []
    out_p = Path(output_dir)
    for k in range(1, max(repeats, 2) + 1):
        runs.append(
            _run_sfepy_case(
                pipeline=pipe,
                stl_path=Path(stl_path),
                job_id=f"repro_check_{k}",
                material_name=material_name,
                magnitude_n=magnitude_n,
                direction=[0.0, 0.0, -1.0],
                target_selector=FaceSelector.TOP_FACE,
                support_selector=FaceSelector.BOTTOM_FACE,
                target_fos=target_fos,
                element_size=element_size,
                output_dir=out_p,
            )
        )

    vms = [r["max_von_mises_mpa"] for r in runs if r["max_von_mises_mpa"] is not None]
    disps = [r["max_displacement_mm"] for r in runs if r["max_displacement_mm"] is not None]
    nodes = [r["mesh_nodes"] for r in runs]
    elems = [r["mesh_elements"] for r in runs]

    vm_spread = round(max(vms) - min(vms), 6) if vms else None
    disp_spread = round(max(disps) - min(disps), 8) if disps else None
    identical_mesh = (len(set(nodes)) == 1 and len(set(elems)) == 1)
    reproducible = bool(
        identical_mesh
        and vm_spread is not None
        and vm_spread <= 1e-3
        and disp_spread is not None
        and disp_spread <= 1e-6
    )

    return {
        "stl_path": stl_path,
        "repeats": len(runs),
        "identical_mesh_topology": identical_mesh,
        "reproducible_within_tolerance": reproducible,
        "von_mises_spread_mpa": vm_spread,
        "displacement_spread_mm": disp_spread,
        "runs": runs,
    }


# ==============================================================================
# Versioned End-to-End Closed-Loop Pipeline (Phases 1 -> 9)
# ==============================================================================


def run_intelligent_topology_pipeline(
    cad_path: str = "models/endcap_tool.step",
    material_name: str = "aluminium_6061_t6",
    target_fos: float = 2.0,
    initial_volfrac: float = 0.88,
    total_retention_target: Optional[float] = None,
    voxel_size_mm: float = 1.4,
    radial_expansion_mm: float = 0.0,
    preserve_outer_rim: bool = True,
    conservative_cad_reconstruction: bool = True,
    max_outer_cycles: int = 3,
    max_solver_iterations: int = 30,
    sfepy_element_size_mm: float = 1.6,
    verify_sensitivities: bool = False,
    output_base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Executes the full versioned engineering pipeline:
    CAD Ingest -> Functional Analysis -> 4-Region Classification -> pyMOTO ->
    Conservative B-Rep / Hybrid STL Reconstruction -> Independent SfePy Multi-Load FEA ->
    Feedback Loop -> Acceptance Gate -> Manufacturing Compatibility -> Visuals & Reports.
    """
    t_start = time.time()
    base_name = os.path.splitext(os.path.basename(cad_path))[0]
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(output_base_dir) if output_base_dir else Path("models") / "output" / base_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Export clean reference STL of original CAD for baseline FEA & overlay visual comparison
    orig_stl_path = _export_original_cad_stl(cad_path, str(run_dir / "original_model.stl"))

    # 1. Phase 1 & 2: Autonomous Functional Analysis & 4-Region Classification
    assump, fc = analyze_component_and_determine_loads(
        cad_path=cad_path,
        material_name=material_name,
        target_fos=target_fos,
        radial_expansion_mm=radial_expansion_mm,
        z_min_expansion_mm=0.0,
        z_max_expansion_mm=0.0,
        preserve_outer_rim=preserve_outer_rim,
    )
    save_engineering_assumptions_and_classification(str(run_dir), assump, fc)

    mat = get_material(material_name)
    multi_loads = [lc.model_dump() for lc in assump.load_cases]
    fea_pipeline = FEAPipeline()

    # Baseline SfePy FEA on original CAD geometry for exact stiffness / stress delta comparison
    baseline_fea: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(orig_stl_path):
        base_fea_dir = run_dir / "baseline_sfepy_fea"
        baseline_fea["LC1_axial"] = _run_sfepy_case(
            pipeline=fea_pipeline,
            stl_path=Path(orig_stl_path),
            job_id="baseline_LC1_axial",
            material_name=material_name,
            magnitude_n=assump.load_cases[0].magnitude_n,
            direction=[0.0, 0.0, -1.0],
            target_selector=FaceSelector.TOP_FACE,
            support_selector=FaceSelector.BOTTOM_FACE,
            target_fos=target_fos,
            element_size=sfepy_element_size_mm,
            output_dir=base_fea_dir,
        )
        lc3_ax_b = assump.load_cases[2].magnitude_n
        lc3_lat_b = 0.35 * lc3_ax_b
        lc3_mag_b = math.hypot(lc3_ax_b, lc3_lat_b)
        lc3_dir_b = [round(lc3_lat_b / lc3_mag_b, 4), 0.0, round(-lc3_ax_b / lc3_mag_b, 4)]
        baseline_fea["LC3_asymmetric"] = _run_sfepy_case(
            pipeline=fea_pipeline,
            stl_path=Path(orig_stl_path),
            job_id="baseline_LC3_asymmetric",
            material_name=material_name,
            magnitude_n=lc3_mag_b,
            direction=lc3_dir_b,
            target_selector=FaceSelector.TOP_FACE,
            support_selector=FaceSelector.BOTTOM_FACE,
            target_fos=target_fos,
            element_size=sfepy_element_size_mm,
            output_dir=base_fea_dir,
        )

    # Track optimization config parameters dynamically adapted across outer feedback cycles
    curr_volfrac = float(initial_volfrac)
    is_conservative = (radial_expansion_mm <= 0.0) and preserve_outer_rim
    curr_total_ret = (
        float(total_retention_target)
        if total_retention_target is not None
        else (0.95 if is_conservative else None)
    )
    min_retention_floor = (max(0.85, (curr_total_ret - 0.04)) if (is_conservative and curr_total_ret is not None) else None)
    enable_stress = False
    use_robust = not is_conservative
    curr_min_member = 2.0 if is_conservative else 2.8
    disp_limit = float(assump.max_displacement_mm)
    outer_termination = "MAX_OUTER_CYCLES_REACHED"
    outer_term_state = "MAX_ITERATIONS_REACHED"
    cycles_log: List[Dict[str, Any]] = []
    seen_stl_hashes: List[str] = []

    final_cycle_dir: Optional[Path] = None
    final_opt_res: Dict[str, Any] = {}
    final_fea_cases: Dict[str, Dict[str, Any]] = {}
    final_gate: Dict[str, Any] = {}
    final_compat: Dict[str, Any] = {}

    for cycle in range(1, max(int(max_outer_cycles), 1) + 1):
        cycle_dir = run_dir / f"cycle_{cycle:02d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        save_engineering_assumptions_and_classification(str(cycle_dir), assump, fc)

        ret_lbl = f"{curr_total_ret:.3f}" if curr_total_ret is not None else "N/A"
        TerminalLogger.header(
            f"[Closed-Loop Cycle {cycle}/{max_outer_cycles}] TotalRetention={ret_lbl} | DesignVF={curr_volfrac:.2f} | StressCon={enable_stress}"
        )

        use_step_brep_cut = bool(
            conservative_cad_reconstruction and (radial_expansion_mm <= 0.0) and cad_path.lower().endswith((".step", ".stp"))
        )
        cfg = TopologyOptimizationConfig(
            formulation="compliance",
            material_model="SIMP",
            optimizer="MMA",
            simp_penalty=3.0,
            use_continuation=True,
            continuation_steps=2,
            filter_type="active_domain",
            filter_radius=max(1.5, 0.5 * curr_min_member + 0.25 * voxel_size_mm),
            min_member_size_mm=curr_min_member,
            use_robust_projection=use_robust,
            heaviside_beta_init=1.5,
            heaviside_beta_max=6.0,
            voxel_size=voxel_size_mm,
            target_volfrac=curr_volfrac,
            total_retention_target=curr_total_ret,
            applied_load_n=500.0,
            multi_loads=multi_loads,
            material_name=mat.name,
            e_modulus=float(mat.youngs_modulus),
            poisson_ratio=float(mat.poissons_ratio),
            yield_strength=float(mat.yield_strength),
            max_solver_iterations=max_solver_iterations,
            use_functional_classification=True,
            use_expanded_domain=(radial_expansion_mm > 0.0),
            radial_expansion_mm=radial_expansion_mm,
            preserve_outer_rim=preserve_outer_rim,
            enable_stress_constraint=enable_stress,
            target_fos=target_fos,
            displacement_limit_mm=disp_limit,
            use_hybrid_reconstruction=not use_step_brep_cut,
            conservative_cad_reconstruction=use_step_brep_cut,
            reconstruction_pitch_mm=0.45,
        )

        engine = TopologyOptimizationEngine(cfg)
        opt_res = engine.solve(
            cad_path=cad_path,
            volume_fraction=curr_volfrac,
            total_retention_target=curr_total_ret,
            iteration=cycle,
            max_iterations=max_outer_cycles,
            output_dir=str(cycle_dir),
            analysis_stl_override=orig_stl_path if os.path.exists(orig_stl_path) else None,
            verify_sensitivities=verify_sensitivities and (cycle == 1),
            feature_classification=fc,
            assumptions=assump,
        )

        cycle_stl = Path(cycle_dir / "optimized_model.stl")
        cycle_stl_sha = hashlib.sha256(cycle_stl.read_bytes()).hexdigest() if cycle_stl.exists() else None
        is_distinct_geom = (cycle == 1) or (cycle_stl_sha is not None and cycle_stl_sha not in seen_stl_hashes)
        if cycle_stl_sha is not None:
            seen_stl_hashes.append(cycle_stl_sha)
        geom_val = opt_res.get("mesh_metrics", {}).get("functional_validation", {})

        # Independent SfePy FEA on THIS cycle's optimized_model.stl (never original CAD!)
        fea_dir = cycle_dir / "sfepy_fea"
        fea_cases: Dict[str, Dict[str, Any]] = {}
        fea_cases["LC1_axial"] = _run_sfepy_case(
            pipeline=fea_pipeline,
            stl_path=cycle_stl,
            job_id="fea_LC1_axial",
            material_name=material_name,
            magnitude_n=assump.load_cases[0].magnitude_n,
            direction=[0.0, 0.0, -1.0],
            target_selector=FaceSelector.TOP_FACE,
            support_selector=FaceSelector.BOTTOM_FACE,
            target_fos=target_fos,
            element_size=sfepy_element_size_mm,
            output_dir=fea_dir,
        )
        lc3_axial = assump.load_cases[2].magnitude_n
        lc3_lat = 0.35 * lc3_axial
        lc3_mag = math.hypot(lc3_axial, lc3_lat)
        lc3_dir = [round(lc3_lat / lc3_mag, 4), 0.0, round(-lc3_axial / lc3_mag, 4)]
        fea_cases["LC3_asymmetric"] = _run_sfepy_case(
            pipeline=fea_pipeline,
            stl_path=cycle_stl,
            job_id="fea_LC3_asymmetric",
            material_name=material_name,
            magnitude_n=lc3_mag,
            direction=lc3_dir,
            target_selector=FaceSelector.TOP_FACE,
            support_selector=FaceSelector.BOTTOM_FACE,
            target_fos=target_fos,
            element_size=sfepy_element_size_mm,
            output_dir=fea_dir,
        )

        # Sensitivity sweep + torsional LC2 pin-root mechanics
        lc2_torque = assump.load_cases[1].torque_nm or 15.0
        pin_check = _evaluate_analytical_torsional_pin_check(fc, lc2_torque, float(mat.yield_strength))
        lc1_fos = fea_cases["LC1_axial"].get("factor_of_safety") or 0.0
        lc1_vm = fea_cases["LC1_axial"].get("max_von_mises_mpa") or 0.0
        lc1_disp = fea_cases["LC1_axial"].get("max_displacement_mm") or 0.0
        sweep_results = []
        for sc in assump.sensitivity_scenarios:
            scale_ax = sc["axial_n"] / max(assump.load_cases[0].magnitude_n, 1e-6)
            sweep_results.append({
                "scenario": sc["scenario"],
                "axial_n": sc["axial_n"],
                "torque_nm": sc["torque_nm"],
                "scaled_axial_max_vm_mpa": round(lc1_vm * scale_ax, 2) if lc1_vm else None,
                "scaled_axial_fos": round(lc1_fos / max(scale_ax, 1e-6), 3) if lc1_fos else None,
                "scaled_axial_disp_mm": round(lc1_disp * scale_ax, 5) if lc1_disp else None,
                "pin_root_torsion_check": _evaluate_analytical_torsional_pin_check(
                    fc, sc["torque_nm"], float(mat.yield_strength)
                ),
            })

        compat = check_manufacturing_compatibility(
            material_name=material_name,
            min_wall_thickness_mm=fc.envelope_config.bore_wall_min_thickness_mm,
            pins_preserved=(geom_val.get("pins_preserved", 0) == fc.pin_count),
            bore_open=bool(geom_val.get("central_bore_open", True)),
        )

        gate = evaluate_acceptance_gate(
            assumptions=assump,
            geom_validation=geom_val,
            fea_results_by_case=fea_cases,
            compat_report=compat,
            target_fos=target_fos,
            max_displacement_mm=disp_limit,
            min_total_retention=min_retention_floor,
        )

        fea_payload = {
            "cycle": cycle,
            "evaluated_stl_path": str(cycle_stl),
            "material": material_name,
            "yield_strength_mpa": float(mat.yield_strength),
            "target_fos": float(target_fos),
            "load_cases": fea_cases,
            "lc2_torsional_pin_check": pin_check,
            "sensitivity_sweep": sweep_results,
            "acceptance_gate": gate,
        }
        with open(cycle_dir / "fea_result.json", "w", encoding="utf-8") as f:
            json.dump(fea_payload, f, indent=2)

        cycles_log.append({
            "cycle": cycle,
            "outer_feedback_cycle": cycle,
            "inner_solver_iterations": opt_res.get("iterations_run"),
            "fea_evaluations_count": len(fea_cases),
            "cycle_dir": str(cycle_dir),
            "stl_path": str(cycle_stl),
            "stl_sha256": cycle_stl_sha,
            "is_distinct_geometry_from_prev": is_distinct_geom,
            "target_design_volfrac": curr_volfrac,
            "achieved_design_volfrac": opt_res.get("achieved_volume_fraction"),
            "volume_breakdown": opt_res.get("volume_breakdown"),
            "initial_compliance": opt_res.get("initial_compliance"),
            "final_compliance": opt_res.get("final_compliance"),
            "opt_termination_reason": opt_res.get("termination_reason"),
            "min_fos": gate["achieved_min_fos"],
            "worst_case": gate["worst_load_case"],
            "max_von_mises_mpa": gate["worst_max_von_mises_mpa"],
            "max_displacement_mm": gate["max_displacement_mm"],
            "gate_status": gate["status"],
            "rejection_reasons": gate["rejection_reasons"],
            "feedback_action": None,
        })

        final_cycle_dir = cycle_dir
        final_opt_res = opt_res
        final_fea_cases = fea_cases
        final_gate = gate
        final_compat = compat

        if gate["production_approved"]:
            outer_termination = "CONVERGED_ACCEPTED"
            outer_term_state = "CONVERGED_ACCEPTED"
            cycles_log[-1]["feedback_action"] = "ACCEPTED_STOP"
            break

        if cycle >= max_outer_cycles:
            outer_termination = "MAX_OUTER_CYCLES_REACHED_REJECTED"
            outer_term_state = "MAX_ITERATIONS_REACHED"
            cycles_log[-1]["feedback_action"] = "HARD_CYCLE_LIMIT_REACHED_REJECTED"
            break

        if cycle > 1 and not is_distinct_geom:
            outer_termination = "STAGNANT_UNCHANGED_GEOMETRY"
            outer_term_state = "FAILED_CONVERGENCE_UNCHANGED_GEOMETRY"
            cycles_log[-1]["feedback_action"] = "ABORTED_IDENTICAL_STL_ARTIFACT"
            break

        # Closed-loop diagnostic decision (parameterized update, not just blind volfrac bump)
        fb_actions: List[str] = []
        if not enable_stress:
            enable_stress = True
            fb_actions.append("enabled P-norm relaxed von Mises stress constraint (yield / target_fos)")
        if gate["max_stress_concentration_ratio"] > 5.0 and curr_min_member < 3.5:
            curr_min_member = round(curr_min_member + 0.6, 2)
            fb_actions.append(f"increased min_member_size_mm -> {curr_min_member}")
        if not gate["gates"]["stress_fos_satisfied"] or not gate["gates"]["displacement_satisfied"]:
            if curr_total_ret is not None:
                curr_total_ret = min(0.98, round(curr_total_ret + 0.02, 3))
                fb_actions.append(f"adjusted total_retention_target -> {curr_total_ret}")
            else:
                curr_volfrac = min(0.88, round(curr_volfrac + 0.08, 2))
                fb_actions.append(f"adjusted designable volume fraction -> {curr_volfrac}")

        cycles_log[-1]["feedback_action"] = "; ".join(fb_actions) if fb_actions else "RE_OPTIMIZED_SAME_CONSTRAINTS"
        TerminalLogger.warn(
            f"[Feedback Controller] Cycle {cycle} REJECTED (min FoS={gate['achieved_min_fos']:.2f} < {target_fos:.2f}). "
            f"Adapting Cycle {cycle+1}: {cycles_log[-1]['feedback_action']}"
        )

    # Copy canonical Phase 9 required artifacts to run_dir top-level from final cycle
    if final_cycle_dir is not None:
        for fname in (
            "optimization_config.json",
            "design_domain.vti",
            "optimized_density.npy",
            "optimization_history.json",
            "optimized_design.vti",
            "optimized_model.stl",
            "optimized_model.step",
            "geometry_validation.json",
            "fea_result.json",
        ):
            src_f = final_cycle_dir / fname
            if src_f.exists():
                shutil.copyfile(src_f, run_dir / fname)

    visuals = generate_comparison_visuals(
        original_stl_path=orig_stl_path,
        optimized_stl_path=str(run_dir / "optimized_model.stl"),
        output_dir=str(run_dir),
        label=f"Conservative ({round(final_gate.get('total_retention_ratio', 1.0) * 100, 1)}% Retained)",
    )

    # Run repeatability verification on final optimized_model.stl
    repro = verify_fea_reproducibility(
        stl_path=str(run_dir / "optimized_model.stl"),
        output_dir=str(run_dir / "reproducibility_fea"),
        material_name=material_name,
        magnitude_n=assump.load_cases[0].magnitude_n,
        target_fos=target_fos,
        element_size=sfepy_element_size_mm,
        repeats=2,
    )

    with open(run_dir / "manufacturing_compatibility.json", "w", encoding="utf-8") as f:
        json.dump(final_compat, f, indent=2)

    # Compile comprehensive engineering_report.md
    vb = final_opt_res.get("volume_breakdown", {})
    gv = final_opt_res.get("mesh_metrics", {}).get("functional_validation", {})
    rep_lines = [
        f"# Engineering Optimization & Validation Report: {fc.model_name}",
        "",
        f"**Run Directory**: `{run_dir}`  ",
        f"**Termination Reason**: `{outer_termination}`  ",
        f"**Acceptance Gate**: **`{final_gate.get('status')}`** (`production_approved={final_gate.get('production_approved')}`)  ",
        f"**Duration**: {round(time.time() - t_start, 2)} s",
        "",
        "---",
        "## 1. Functional Analysis & Load Cases",
        f"- **Inferred Function**: {assump.inferred_functionality}",
        f"- **Confidence**: `{assump.confidence_level}`",
        "- **Uncertainties**:",
    ]
    for u in assump.uncertainties:
        rep_lines.append(f"  - {u}")

    rep_lines.extend([
        "",
        "## 2. Volumetric & Protected Feature Metrics",
        f"- Original CAD Solid Volume: `{vb.get('original_total_volume_mm3')}` mm^3",
        f"- Designable Region Envelope: `{vb.get('designable_region_volume_mm3')}` mm^3",
        f"- Achieved Designable Volume Fraction: `{vb.get('achieved_designable_volume_fraction')}` (target `{vb.get('target_designable_volume_fraction')}`)",
        f"- Preserved Functional Solid Volume: `{vb.get('preserved_solid_volume_mm3')}` mm^3",
        f"- Final Reconstructed STL Volume: `{vb.get('final_reconstructed_volume_mm3')}` mm^3 (`{vb.get('final_to_original_volume_ratio')}x` original)",
        f"- Bore Open (`20.0 mm` nominal): `{gv.get('central_bore_open')}` (`{gv.get('measured_bore_diameter_mm')} mm`), Pins: `{gv.get('pins_preserved')}/{gv.get('pins_expected')}`, Watertight: `{gv.get('is_watertight')}`",
        "",
        "## 3. Closed-Loop Optimization <-> SfePy FEA History",
    ])
    for cyc in cycles_log:
        rep_lines.append(
            f"- **Cycle {cyc['cycle']}**: DesignVolFrac=`{cyc['achieved_design_volfrac']}`, "
            f"FinalSTLVol=`{cyc['volume_breakdown'].get('final_reconstructed_volume_mm3')} mm^3`, "
            f"Compliance `{cyc['initial_compliance']} -> {cyc['final_compliance']}`, "
            f"MinFoS=`{cyc['min_fos']}` ({cyc['worst_case']}), Gate=`{cyc['gate_status']}`, "
            f"Action=`{cyc['feedback_action']}`"
        )

    rep_lines.extend([
        "",
        "## 4. FEA Reproducibility & Governing Equations",
        "- Formulation: `min sum w_k * (f_k^T u_k / c0_k)` with `E(x) = E_min + x^p (E_0 - E_min)` (`p = 3.0`), units `mm-N-MPa-tonne`.",
        f"- Reproducibility Check (`{repro['repeats']}` identical SfePy runs): identical_mesh=`{repro['identical_mesh_topology']}`, "
        f"reproducible=`{repro['reproducible_within_tolerance']}`, VonMisesSpread=`{repro['von_mises_spread_mpa']} MPa`, DispSpread=`{repro['displacement_spread_mm']} mm`.",
        "",
        "## 5. Manufacturing Process Compatibility",
        f"- Material: `{final_compat.get('material')}` | Recommended: `{final_compat.get('recommended_process')}` | Compatible: `{final_compat.get('process_compatible')}` | FDM Blocked: `{final_compat.get('fdm_gcode_blocked_for_production')}`",
    ])
    with open(run_dir / "engineering_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(rep_lines) + "\n")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "outer_termination_reason": outer_termination,
        "termination_state": outer_term_state,
        "cycles_executed": len(cycles_log),
        "cycles": cycles_log,
        "baseline_fea": baseline_fea,
        "final_opt": final_opt_res,
        "final_fea": final_fea_cases,
        "final_acceptance_gate": final_gate,
        "final_compatibility": final_compat,
        "visuals": visuals,
        "reproducibility": repro,
    }
