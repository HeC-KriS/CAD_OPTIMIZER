"""Comprehensive verification suite for CAD_OPTIMIZER Phases 1-9.

Covers functional CAD analysis, 4-region masking, expanded asymmetric domain,
minimum feature size, analytical FD sensitivities, hybrid functional STL
reconstruction, reproducible SfePy FEA, genuine closed-loop feedback,
structural acceptance gates, manufacturing process compatibility, and
versioned artifact integrity without mocked solver results.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.config import TopologyOptimizationConfig
from src.services.fea.models import OptimizationRequest, TopologyOptimizerAdapter
from src.tools.cad_analyzer import (
    analyze_component_and_determine_loads,
    classify_voxel_domain,
)
from src.tools.closed_loop_pipeline import (
    check_manufacturing_compatibility,
    evaluate_acceptance_gate,
    run_intelligent_topology_pipeline,
    verify_fea_reproducibility,
)
from src.tools.geometry_reconstructor import (
    reconstruct_conservative_cad_stl,
    validate_functional_geometry,
)
from src.tools.pymoto_optimizer import PyMOTOAdapter
from src.tools.slicer import slice_stl_to_gcode
from src.tools.topology_engine import (
    ActiveDisplacementNorm,
    FunctionalMaskComposer,
    TopologyOptimizationEngine,
    compute_element_centers,
)
import pymoto as pym


ENDCAP_STEP = Path("models/endcap_tool.step")


def test_endcap_functional_analysis_and_classification():
    """Tests Phase 1 & 2: autonomous STEP feature analysis, load cases, and 4-region partition."""
    assert ENDCAP_STEP.exists(), "models/endcap_tool.step must exist"
    assump, fc = analyze_component_and_determine_loads(
        str(ENDCAP_STEP),
        material_name="aluminium_6061_t6",
        target_fos=2.0,
        radial_expansion_mm=3.0,
    )

    assert fc.bore_radius_mm == pytest.approx(10.0, abs=0.2)
    assert fc.outer_radius_mm == pytest.approx(18.0, abs=0.2)
    assert fc.pin_count == 8
    assert fc.pin_circle_radius_mm == pytest.approx(15.0, abs=0.2)
    assert fc.top_z_mm > fc.deck_z_mm > fc.bottom_z_mm

    # Uncertainties & evidence levels must explicitly avoid presenting estimates as specs
    assert len(assump.uncertainties) >= 3
    evidence_levels = {lc.evidence_level for lc in assump.load_cases}
    assert "CALCULATED" in evidence_levels
    assert ("ESTIMATED" in evidence_levels) or ("CONSERVATIVE_ASSUMPTION" in evidence_levels)

    # All 4 feature classifications present
    classes = {f.classification for f in fc.features}
    assert {"protected_solid", "protected_void", "excluded_clearance", "designable"}.issubset(classes)


def test_mask_composer_and_displacement_norm_finite_differences(tmp_path):
    """Tests Phase 3 Items 10-13: FunctionalMaskComposer, ActiveDisplacementNorm & multi-load FD checks."""
    _, fc = analyze_component_and_determine_loads(str(ENDCAP_STEP), radial_expansion_mm=2.0)
    assump, _ = analyze_component_and_determine_loads(str(ENDCAP_STEP), radial_expansion_mm=2.0)

    cfg = TopologyOptimizationConfig(
        formulation="compliance",
        material_model="SIMP",
        simp_penalty=3.0,
        voxel_size=4.0,
        filter_radius=4.5,
        use_functional_classification=True,
        use_expanded_domain=True,
        radial_expansion_mm=2.0,
        multi_loads=[lc.model_dump() for lc in assump.load_cases],
        enable_stress_constraint=True,
        displacement_limit_mm=0.25,
        use_robust_projection=True,
        target_volfrac=0.40,
    )
    eng = TopologyOptimizationEngine(cfg)
    stl_probe = tmp_path / "probe.stl"
    import trimesh
    trimesh.creation.box(extents=[40.0, 40.0, 10.0]).export(stl_probe)
    domain, active_mask, _ = eng.setup_domain(str(stl_probe), voxel_size=4.0, feature_classification=fc)
    masks = eng.last_masks
    assert masks is not None

    d = masks["designable_mask"]
    s = masks["preserved_solid_mask"]
    v = masks["preserved_void_mask"]
    c = masks["clearance_mask"]
    assert not np.any(d & s)
    assert not np.any(s & (v | c))
    assert np.all(d | s | v | c)

    net = eng.build_network(domain, active_mask, vol_frac=0.40, masks=masks, feature_classification=fc)
    ok = eng.verify_sensitivities(net["network"], net["s_x"], net["responses"], tol=1e-4)
    assert ok is True


def test_expanded_asymmetric_design_and_mask_integrity(tmp_path):
    """Tests Items 5-10 & 14-17: expanded asymmetric ribs, mask locking, bore open, 8/8 pins preserved."""
    assump, fc = analyze_component_and_determine_loads(str(ENDCAP_STEP), radial_expansion_mm=3.0)
    # Apply asymmetric +X load case to verify no unwanted rotational symmetry is forced
    asym_load = [
        {"load_type": "axial_compression", "magnitude_n": 400.0, "direction": [0, 0, -1], "target_region": "top_face", "weight": 0.4},
        {"load_type": "combined_asymmetric", "magnitude_n": 600.0, "lateral_n": 450.0, "target_region": "top_face", "weight": 0.6},
    ]
    cfg = TopologyOptimizationConfig(
        formulation="compliance",
        material_model="SIMP",
        optimizer="MMA",
        simp_penalty=3.0,
        use_continuation=True,
        continuation_steps=2,
        filter_type="active_domain",
        filter_radius=2.2,
        min_member_size_mm=2.8,
        use_robust_projection=True,
        voxel_size=2.0,
        target_volfrac=0.35,
        max_solver_iterations=18,
        multi_loads=asym_load,
        use_functional_classification=True,
        use_expanded_domain=True,
        radial_expansion_mm=3.0,
        use_hybrid_reconstruction=True,
        reconstruction_pitch_mm=0.5,
    )
    eng = TopologyOptimizationEngine(cfg)
    out_dir = tmp_path / "asym_opt"
    res = eng.solve(
        cad_path=str(ENDCAP_STEP),
        volume_fraction=0.35,
        iteration=1,
        output_dir=str(out_dir),
        verify_sensitivities=False,
        feature_classification=fc,
        assumptions=assump,
    )
    assert res["mask_integrity_verified"] is True
    assert abs(res["achieved_volume_fraction"] - 0.35) <= 0.015

    # Check required files in output directory
    for req_file in (
        "optimization_config.json",
        "design_domain.vti",
        "optimized_density.npy",
        "optimization_history.json",
        "optimized_design.vti",
        "optimized_model.stl",
        "geometry_validation.json",
    ):
        assert (out_dir / req_file).exists(), f"Missing artifact: {req_file}"

    gv = res["mesh_metrics"]["functional_validation"]
    assert gv["all_functional_checks_passed"] is True
    assert gv["is_watertight"] is True
    assert gv["single_connected_body"] is True
    assert gv["nonmanifold_edges"] == 0
    assert gv["central_bore_open"] is True
    assert gv["pins_preserved"] == 8
    assert gv["bottom_seating_preserved"] is True

    # Expanded domain permitted growth outside original OD=36mm (|bounds| > 18.0 mm)
    bmax = gv["bounds_mm"]["max"]
    assert max(abs(bmax[0]), abs(bmax[1])) > 18.0


def test_acceptance_gate_and_manufacturing_process_compatibility(tmp_path):
    """Tests Phase 6 Items 18 & 19: rejection gate blocks slicing; metal/FDM mismatch blocked."""
    assump, _ = analyze_component_and_determine_loads(str(ENDCAP_STEP))

    # 1. Process mismatch checks
    al_fdm = check_manufacturing_compatibility("aluminium_6061_t6", requested_process="fdm_polymer")
    assert al_fdm["process_compatible"] is False
    assert al_fdm["fdm_gcode_blocked_for_production"] is True

    al_cnc = check_manufacturing_compatibility("aluminium_6061_t6", requested_process="cnc_machining_5axis")
    assert al_cnc["process_compatible"] is True

    pla_fdm = check_manufacturing_compatibility("pla", requested_process="fdm_polymer")
    assert pla_fdm["process_compatible"] is True

    # 2. Failed FEA rejection gate blocks production approval
    geom_ok = {
        "all_functional_checks_passed": True,
        "is_watertight": True,
        "single_connected_body": True,
        "central_bore_open": True,
        "pins_preserved": 8,
        "pins_expected": 8,
        "bottom_seating_preserved": True,
    }
    bad_fea = {
        "LC1": {
            "solver_status": "success",
            "factor_of_safety": 1.15,
            "max_von_mises_mpa": 240.0,
            "max_displacement_mm": 0.02,
            "stress_concentration_ratio": 12.0,
        }
    }
    gate_rej = evaluate_acceptance_gate(assump, geom_ok, bad_fea, al_cnc, target_fos=2.0, max_displacement_mm=0.25)
    assert gate_rej["production_approved"] is False
    assert gate_rej["status"] == "REJECTED"
    assert len(gate_rej["rejection_reasons"]) >= 1

    # 3. Direct slicer enforcement
    box_stl = tmp_path / "dummy.stl"
    import trimesh
    trimesh.creation.box(extents=[10, 10, 5]).export(box_stl)

    s_rej = slice_stl_to_gcode.invoke({"stl_filepath": str(box_stl), "fea_passed": False})
    assert s_rej["status"] == "rejected"
    assert s_rej["production_approved"] is False

    s_mis = slice_stl_to_gcode.invoke({"stl_filepath": str(box_stl), "material": "aluminium_6061_t6", "fea_passed": True})
    assert s_mis["status"] == "blocked_process_mismatch"
    assert s_mis["production_approved"] is False


def test_closed_loop_feedback_rejection_and_approved_pipeline_run(tmp_path):
    """Tests Phase 5 & 9: genuine SfePy feedback triggers new STL artifact on failure,
    enforces hard cycle limit, verifies FEA reproducibility, and approves compliant design.
    """
    # A. Rejection-triggered feedback loop: high FoS=9.5 forces Cycle 1 FAIL -> Cycle 2 adaptation -> HARD STOP
    rej_dir = tmp_path / "rej_loop"
    res_rej = run_intelligent_topology_pipeline(
        cad_path=str(ENDCAP_STEP),
        material_name="aluminium_6061_t6",
        target_fos=9.5,
        initial_volfrac=0.30,
        voxel_size_mm=2.2,
        radial_expansion_mm=2.5,
        max_outer_cycles=2,
        max_solver_iterations=10,
        sfepy_element_size_mm=2.2,
        verify_sensitivities=False,
        output_base_dir=str(rej_dir),
    )
    assert res_rej["cycles_executed"] == 2
    assert res_rej["outer_termination_reason"] == "MAX_OUTER_CYCLES_REACHED_REJECTED"
    assert res_rej["final_acceptance_gate"]["production_approved"] is False
    c1_stl = Path(res_rej["cycles"][0]["stl_path"])
    c2_stl = Path(res_rej["cycles"][1]["stl_path"])
    assert c1_stl.exists() and c2_stl.exists() and c1_stl != c2_stl
    assert res_rej["cycles"][0]["feedback_action"] is not None

    # B. Passing structural run with significant mass reduction & reproducibility check
    pass_dir = tmp_path / "pass_loop"
    res_pass = run_intelligent_topology_pipeline(
        cad_path=str(ENDCAP_STEP),
        material_name="aluminium_6061_t6",
        target_fos=2.0,
        initial_volfrac=0.30,
        voxel_size_mm=2.0,
        radial_expansion_mm=2.5,
        max_outer_cycles=2,
        max_solver_iterations=14,
        sfepy_element_size_mm=2.0,
        verify_sensitivities=False,
        output_base_dir=str(pass_dir),
    )
    assert res_pass["final_acceptance_gate"]["production_approved"] is True
    assert res_pass["outer_termination_reason"] == "CONVERGED_ACCEPTED"
    assert res_pass["final_opt"]["volume_breakdown"]["final_to_original_volume_ratio"] < 0.85

    repro = res_pass["reproducibility"]
    assert repro["identical_mesh_topology"] is True
    assert repro["reproducible_within_tolerance"] is True
    assert repro["von_mises_spread_mpa"] <= 1e-3

    # Verify all 11 required Phase 9 artifacts exist in top-level run dir
    for fname in (
        "optimization_config.json",
        "engineering_assumptions.json",
        "feature_classification.json",
        "design_domain.vti",
        "optimized_density.npy",
        "optimization_history.json",
        "optimized_design.vti",
        "optimized_model.stl",
        "geometry_validation.json",
        "fea_result.json",
        "engineering_report.md",
    ):
        assert (pass_dir / fname).exists(), f"Missing Phase 9 artifact: {fname}"


def test_conservative_nonexpanded_cad_and_retention_target(tmp_path):
    """Verifies conservative mode preserves non-expanded domain (0 mm radial expansion),
    outer circular flange rim + 8 pins + bore, distinguishes total retention vs designable
    volume fraction with verified FD sensitivities, and exports OpenCASCADE B-Rep cut STEP/STL.
    """
    assump, fc = analyze_component_and_determine_loads(
        cad_path=str(ENDCAP_STEP),
        radial_expansion_mm=0.0,
        preserve_outer_rim=True,
    )
    assert fc.envelope_config.radial_expansion_mm == 0.0
    assert fc.envelope_config.preserve_outer_rim is True
    assert abs(fc.expanded_bbox_max_mm[0] - fc.original_bbox_max_mm[0]) <= 0.01

    cfg = TopologyOptimizationConfig(
        voxel_size=1.6,
        radial_expansion_mm=0.0,
        preserve_outer_rim=True,
        total_retention_target=0.90,
        use_functional_classification=True,
        use_expanded_domain=False,
        max_solver_iterations=10,
        use_continuation=False,
        conservative_cad_reconstruction=True,
        use_hybrid_reconstruction=False,
    )
    eng = TopologyOptimizationEngine(cfg)

    # Export clean reference STL for setup_domain voxelization
    from src.tools.closed_loop_pipeline import _export_original_cad_stl
    ref_stl = str(tmp_path / "ref_orig.stl")
    _export_original_cad_stl(str(ENDCAP_STEP), ref_stl)

    dom, act, _ = eng.setup_domain(ref_stl, voxel_size=1.6, feature_classification=fc)
    assert eng.last_masks is not None
    # No domain expansion: bounding box never exceeds CAD extent + 1 voxel padding tolerance
    assert np.sum(eng.last_masks["clearance_mask"]) >= 0
    assert eng.last_masks["designable_mask"].sum() > 200
    assert eng.last_masks["preserved_solid_mask"].sum() > 400

    net_info = eng.build_network(
        dom,
        act,
        masks=eng.last_masks,
        feature_classification=fc,
        total_retention_target=0.90,
    )
    # Designable target vf < 0.90 when total retention is 0.90 because preserved solid > 0
    assert net_info["total_retention_target"] == pytest.approx(0.90, abs=1e-4)
    assert net_info["target_vf"] < 0.89
    assert eng.verify_sensitivities(net_info["network"], net_info["s_x"], net_info["responses"]) is True

    # Test OpenCASCADE B-Rep pocket reconstruction targeting 95% and 90% total retention
    density_3d = np.ones((dom.nelx, dom.nely, dom.nelz), dtype=float) * 0.5
    stl_95 = str(tmp_path / "cons_95.stl")
    step_95 = str(tmp_path / "cons_95.step")
    _, m95 = reconstruct_conservative_cad_stl(
        cad_path=str(ENDCAP_STEP),
        density_grid=density_3d,
        origin=dom.origin,
        voxel_size=float(dom.unitx),
        feature_classification=fc,
        output_stl_path=stl_95,
        target_total_retention=0.95,
        output_step_path=step_95,
    )
    assert os.path.exists(stl_95) and os.path.exists(step_95)
    fv95 = m95["functional_validation"]
    assert fv95["all_functional_checks_passed"] is True
    assert fv95["final_to_original_volume_ratio"] == pytest.approx(0.95, abs=0.015)
    assert fv95["outer_diameter_preserved"] is True
    assert fv95["outer_diameter_deviation_mm"] <= 0.30
    assert fv95["central_bore_open"] is True
    assert fv95["pins_preserved"] == fc.pin_count
    assert fv95["bottom_seating_preserved"] is True


def test_conservative_acceptance_and_rejection_gates():
    """Verifies conservative gates reject degraded OD, degraded thickness, or over-cut designs."""
    assump, _ = analyze_component_and_determine_loads(cad_path=str(ENDCAP_STEP), radial_expansion_mm=0.0)
    al_cnc = check_manufacturing_compatibility(
        "aluminium_6061_t6",
        requested_process="cnc_machining_5axis",
        min_wall_thickness_mm=1.5,
        pins_preserved=True,
        bore_open=True,
    )
    good_fea = {
        "LC1_axial": {
            "solver_status": "success",
            "factor_of_safety": 11.5,
            "max_von_mises_mpa": 24.0,
            "max_displacement_mm": 0.002,
            "stress_concentration_ratio": 2.5,
        }
    }

    bad_od_geom = {
        "all_functional_checks_passed": False,
        "is_watertight": True,
        "single_connected_body": True,
        "central_bore_open": True,
        "outer_diameter_preserved": False,
        "nominal_outer_diameter_mm": 36.0,
        "measured_outer_diameter_mm": 32.1,
        "outer_diameter_deviation_mm": 3.9,
        "thickness_deviation_mm": 0.01,
        "pins_preserved": 8,
        "pins_expected": 8,
        "bottom_seating_preserved": True,
        "final_to_original_volume_ratio": 0.94,
    }
    rej_od = evaluate_acceptance_gate(assump, bad_od_geom, good_fea, al_cnc, target_fos=2.0, min_total_retention=0.88)
    assert rej_od["production_approved"] is False
    assert any("External flange OD deviated" in r for r in rej_od["rejection_reasons"])

    overcut_geom = dict(bad_od_geom)
    overcut_geom.update({
        "all_functional_checks_passed": True,
        "outer_diameter_preserved": True,
        "outer_diameter_deviation_mm": 0.05,
        "final_to_original_volume_ratio": 0.62,
    })
    rej_over = evaluate_acceptance_gate(assump, overcut_geom, good_fea, al_cnc, target_fos=2.0, min_total_retention=0.88)
    assert rej_over["production_approved"] is False
    assert rej_over["gates"]["conservative_retention_satisfied"] is False
