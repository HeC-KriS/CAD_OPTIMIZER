"""Non-Executing Audit & Regression Unit Tests (Parts C, D, E, F, I-28).

Strictly adheres to execution isolation:
  - NO real pyMOTO optimization runs
  - NO real SfePy solver executions
  - NO real optimization-to-FEA feedback loop runs
  - NO real G-code slicing runs
"""
from __future__ import annotations

import json
import numpy as np
import pymoto as pym
import pytest
import trimesh
import trimesh.creation
import trimesh.transformations
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.pipeline_state import parse_boundary_conditions_from_text
from src.services.fea.config import AnalysisRequest, FaceSelector, LoadConfig, TargetRegion
from src.services.fea.pipeline import compute_fea_config_fingerprint
from src.think_middleware import determine_next_pipeline_call
from src.tools.cad_analyzer import FeatureClassification, DesignEnvelopeConfig
from src.tools.fea import run_fea_analysis, validate_fea_boundary_conditions
from src.tools.geometry_reconstructor import validate_functional_geometry
from src.tools.orientation import auto_orient_stl, compute_optimal_orientation, load_or_convert_to_mesh
from src.tools.slicer import check_slicer_material_compatibility, slice_stl_to_gcode
from src.tools.topology_engine import (
    ActiveDomainFilter,
    FunctionalMaskComposer,
    TopologyOptimizationEngine,
)


def test_voxel_resolution_and_geometric_fidelity_unit():
    # Coarse 3.0 mm grid under-resolves 2.4 mm pins; recommended resolution is ~1.09 mm
    rec = TopologyOptimizationEngine.recommend_voxel_resolution([36.15, 36.0, 9.75], min_feature_mm=2.4)
    assert rec["adequate_for_min_feature"] is True
    assert rec["recommended_voxel_size_mm"] <= 1.25

    dom_coarse = pym.VoxelDomain(14, 14, 6, unitx=3.0, unity=3.0, unitz=3.0)
    act_coarse = np.ones(dom_coarse.nel, dtype=bool)
    fid_coarse = TopologyOptimizationEngine.assess_voxel_domain_fidelity(
        dom_coarse, act_coarse, reference_volume_mm3=5236.77, min_feature_mm=2.4
    )
    assert fid_coarse["feature_resolution_adequate"] is False
    assert fid_coarse["warning"] is not None

    dom_fine = pym.VoxelDomain(33, 33, 9, unitx=1.1, unity=1.1, unitz=1.1)
    act_fine = np.ones(dom_fine.nel, dtype=bool)
    fid_fine = TopologyOptimizationEngine.assess_voxel_domain_fidelity(
        dom_fine, act_fine, reference_volume_mm3=5236.77, min_feature_mm=2.4
    )
    assert fid_fine["feature_resolution_adequate"] is True
    assert fid_fine["warning"] is None


def test_protected_mask_composer_and_filter_boundary_preservation():
    dom = pym.VoxelDomain(6, 6, 4, unitx=1.5, unity=1.5, unitz=1.5)
    all_idx = np.arange(dom.nel)
    solid_idx = all_idx[:18]
    design_idx = all_idx[18:100]
    void_idx = all_idx[100:]

    filt = ActiveDomainFilter(dom, radius_elems=1.5, active_indices=design_idx)
    comp = FunctionalMaskComposer(dom.nel, design_idx, solid_idx, void_val=1e-6)
    s_x = pym.Signal("x_d", state=np.full(len(design_idx), 0.4))
    s_rho_act = filt(s_x)
    s_rho_full = comp(s_rho_act)
    # OverhangFilter applied globally would bleed across masks unless recomposed cleanly:
    slicer = pym.Module  # verify Composer output directly stays strict:
    oh = pym.OverhangFilter(dom, direction=(0.0, 0.0, 1.0), overhang_angle=45.0)
    from src.tools.topology_engine import DomainSliceToActive
    sl = DomainSliceToActive(dom.nel, design_idx)
    comp_after = FunctionalMaskComposer(dom.nel, design_idx, solid_idx, void_val=1e-6)
    s_out = comp_after(sl(oh(s_rho_full)))
    net = pym.Network(filt, comp, oh, sl, comp_after)
    net.response()

    assert np.all(s_out.state[solid_idx] == pytest.approx(1.0, abs=1e-9))
    assert np.all(s_out.state[void_idx] == pytest.approx(1e-6, abs=1e-9))


def test_volume_accounting_distinction_unit():
    vb = TopologyOptimizationEngine.compute_volume_accounting(
        orig_cad_vol_mm3=5236.77,
        preserved_solid_mm3=3100.0,
        designable_total_mm3=2136.77,
        designable_used_mm3=1875.0,
        target_vf=0.8775,
        final_vf=0.8775,
        eff_total_ret=0.95,
        final_total_ret=0.95,
        reconstructed_vol_mm3=4975.0,
        mask_integrity_verified=True,
    )
    assert vb["achieved_designable_volume_fraction"] != vb["final_to_original_volume_ratio"]
    assert vb["actual_material_reduction_pct"] == pytest.approx(5.0, abs=0.05)


def test_stl_reconstruction_validation_invariants_without_optimization(tmp_path):
    # Synthetic watertight flanged cylinder with central bore ID=20 mm, OD=36 mm (no optimization run)
    cyl = trimesh.creation.annulus(r_min=10.0, r_max=18.0, height=7.5, sections=64)
    cyl.apply_translation([0.0, 0.0, 61.9 + 3.75])
    stl_p = tmp_path / "annulus_fixture.stl"
    cyl.export(str(stl_p))

    fc = FeatureClassification(
        cad_path="synthetic.step",
        model_name="synthetic",
        centroid_xy_mm=[0.0, 0.0],
        original_bbox_min_mm=[-18.0, -18.0, 61.9],
        original_bbox_max_mm=[18.0, 18.0, 69.4],
        expanded_bbox_min_mm=[-18.0, -18.0, 61.9],
        expanded_bbox_max_mm=[18.0, 18.0, 69.4],
        original_solid_volume_mm3=float(abs(cyl.volume)),
        bore_radius_mm=10.0,
        outer_radius_mm=18.0,
        bottom_z_mm=61.9,
        deck_z_mm=69.4,
        top_z_mm=69.4,
        pin_count=0,
        envelope_config=DesignEnvelopeConfig(radial_expansion_mm=0.0, preserve_outer_rim=True),
    )
    val = validate_functional_geometry(str(stl_p), fc)
    assert val["is_watertight"] is True
    assert val["single_connected_body"] is True
    assert val["nonmanifold_edges"] == 0
    assert val["central_bore_open"] is True
    assert val["measured_bore_diameter_mm"] == pytest.approx(20.0, abs=0.35)
    assert val["outer_diameter_preserved"] is True
    assert val["measured_outer_diameter_mm"] == pytest.approx(36.0, abs=0.35)
    assert val["final_to_original_volume_ratio"] == pytest.approx(1.0, abs=0.02)


def test_fea_bc_validation_parser_and_config_fingerprint(tmp_path):
    # Reject missing, zero, non-zero-norm direction, swapped/same-face, or unknown material BEFORE SfePy
    assert validate_fea_boundary_conditions(
        load_magnitude_n=500.0, load_direction=[0.0, 0.0, -1.0],
        load_target_face="top_face", fixed_support_face="bottom_face",
        material="aluminium_6061_t6", target_fos=1.5,
    )["valid"] is True

    same_face = validate_fea_boundary_conditions(
        load_magnitude_n=500.0, load_direction=[0.0, 0.0, -1.0],
        load_target_face="bottom_face", fixed_support_face="bottom_face",
        material="aluminium_6061_t6", target_fos=1.5,
    )
    assert same_face["valid"] is False

    zero_dir = validate_fea_boundary_conditions(
        load_magnitude_n=500.0, load_direction=[0.0, 0.0, 0.0],
        load_target_face="top_face", fixed_support_face="bottom_face",
        material="aluminium_6061_t6", target_fos=1.5,
    )
    assert zero_dir["valid"] is False

    missing_mat = validate_fea_boundary_conditions(
        load_magnitude_n=500.0, load_direction=[0.0, 0.0, -1.0],
        load_target_face="top_face", fixed_support_face="bottom_face",
        material=None, target_fos=None,
    )
    assert missing_mat["valid"] is False

    # Missing model path / missing BCs rejected at tool entry without invoking SfePy
    err_no_file = run_fea_analysis.invoke({})
    assert err_no_file["status"] == "error"
    dummy_stl = tmp_path / "m.stl"
    trimesh.creation.box([10, 10, 10]).export(dummy_stl)
    err_missing_bcs = run_fea_analysis.invoke({"model_filepath": str(dummy_stl)})
    assert err_missing_bcs["status"] == "error"

    # Parse without swapping fixed & load faces
    parsed_kv = parse_boundary_conditions_from_text(
        "material=steel_1045, fixed_support_face=top_face, load_target_face=bottom_face, load_magnitude_n=750, target_fos=2.0"
    )
    assert parsed_kv["fixed_support_face"] == "top_face"
    assert parsed_kv["load_target_face"] == "bottom_face"

    # Config fingerprint invariant for identical inputs, changes when load or geometry changes
    req1 = AnalysisRequest(
        job_id="j1", input_model_path=dummy_stl, material="aluminium_6061_t6",
        loads=[LoadConfig(magnitude=500.0, target=TargetRegion(selector=FaceSelector.TOP_FACE))],
    )
    req2 = AnalysisRequest(
        job_id="j2", input_model_path=dummy_stl, material="aluminium_6061_t6",
        loads=[LoadConfig(magnitude=500.0, target=TargetRegion(selector=FaceSelector.TOP_FACE))],
    )
    req3 = AnalysisRequest(
        job_id="j3", input_model_path=dummy_stl, material="aluminium_6061_t6",
        loads=[LoadConfig(magnitude=1000.0, target=TargetRegion(selector=FaceSelector.TOP_FACE))],
    )
    assert compute_fea_config_fingerprint(req1) == compute_fea_config_fingerprint(req2)
    assert compute_fea_config_fingerprint(req1) != compute_fea_config_fingerprint(req3)


def test_closed_loop_hard_termination_state_machine():
    msgs = [HumanMessage(content="Apply 500 N downward on top_face, fix bottom_face, material aluminium_6061_t6.")]
    for it in range(1, 4):
        msgs.append(ToolMessage(content=json.dumps({"status": "success", "iteration": it, "optimized_stl_path": f"opt_{it}.stl"}), name="run_pymoto_topology_optimization", tool_call_id=f"o{it}"))
        msgs.append(ToolMessage(content=json.dumps({"status": "success", "iteration": it, "max_iterations": 3, "is_good": False}), name="run_fea_analysis", tool_call_id=f"f{it}"))

    nxt = determine_next_pipeline_call(msgs)
    assert nxt is not None
    # Hard limit reached: must NEVER invoke cycle 4 optimization or repeat cycle 3 FEA
    assert nxt["name"] == "auto_orient_stl"


def test_orientation_and_manufacturing_compatibility(tmp_path):
    # 1. Flat annulus rests at lowest Z_height=7.5mm -> must not rotate taller & never report negative reduction
    flat = trimesh.creation.annulus(r_min=10.0, r_max=18.0, height=7.5, sections=48)
    flat_stl = tmp_path / "flat_ring.stl"
    flat.export(str(flat_stl))
    res_flat = auto_orient_stl.invoke({"stl_filepath": str(flat_stl), "output_filepath": str(tmp_path / "flat_out.stl")})
    assert res_flat["status"] == "success"
    assert res_flat["z_height_reduction_pct"] >= 0.0
    assert res_flat["minimized_z_height_mm"] <= res_flat["original_z_height_mm"] + 0.05

    # 2. Bad STEP raises instead of fabricating a 120x60x25 box
    bad_step = tmp_path / "corrupt.step"
    bad_step.write_text("NOT A VALID STEP FILE", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_or_convert_to_mesh(str(bad_step))

    # 3. Missing path rejected cleanly without sample_bracket fallback
    assert auto_orient_stl.invoke({})["status"] == "error"

    # 4. Metal & failed-FEA production slicing blocked cleanly before G-code generation
    blk, _ = check_slicer_material_compatibility(material="aluminium_6061_t6", fea_passed=True, allow_experimental_preview=False)
    assert blk is not None and blk["status"] == "blocked_process_mismatch"
    blk_fea, _ = check_slicer_material_compatibility(material="pla", fea_passed=False, allow_experimental_preview=False)
    assert blk_fea is not None and blk_fea["status"] == "rejected"
    assert slice_stl_to_gcode.invoke({"stl_filepath": str(flat_stl), "material": "steel_1045", "fea_passed": True})["status"] == "blocked_process_mismatch"
