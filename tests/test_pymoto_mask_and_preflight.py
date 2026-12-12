"""Regression tests reproducing & verifying fixes for:
  1. pyMOTO active_mask UnboundLocalError in TopologyOptimizationEngine.setup_domain
  2. Validated active_mask construction (inside/outside CAD, protected/designable, empty/invalid guards)
  3. Domain lattice quantization padding vs original STEP coordinate frame (no artificial solid expansion)
  4. Coarse (12x12x4 at 3.0mm) vs fine voxelization geometric fidelity & pin/bore checks
  5. Volume-fraction vs conservative total retention accounting
  6. Missing/conflicting engineering parameter preflight validation in run_pymoto_topology_optimization & middleware
  7. Functional mask filtering preservation (all executed WITHOUT full solver / FEA / slicing runs)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import gmsh
import numpy as np
import pymoto as pym
import pytest
import trimesh
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from stl import mesh as stl_mesh_module

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.tools.pymoto_optimizer as pymoto_opt_mod
from src.config import TopologyOptimizationConfig
from src.tools.cad_analyzer import analyze_component_and_determine_loads
from src.tools.pymoto_optimizer import (
    run_pymoto_topology_optimization,
    validate_optimization_engineering_inputs,
)
from src.tools.topology_engine import (
    ActiveDomainFilter,
    FunctionalMaskComposer,
    TopologyOptimizationEngine,
    build_validated_active_mask,
    validate_active_mask,
)
from src.think_middleware import determine_next_pipeline_call


ENDCAP_STEP = Path("models/endcap_tool.step")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tessellate_step_to_tmp(step_path: Path, out_stl: Path) -> Path:
    was_init = bool(gmsh.isInitialized())
    if not was_init:
        gmsh.initialize(interruptible=False)
    else:
        gmsh.clear()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(step_path))
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.write(str(out_stl))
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
    return out_stl


def test_reproduces_and_fixes_active_mask_unbound_error_on_endcap(tmp_path):
    """Reproduces the exact failing call configuration:
    voxel_size=3.0, optimizer='MMA', default use_functional_classification=False, feature_classification=None.
    Before fix, TopologyOptimizationEngine.setup_domain raised:
    UnboundLocalError: cannot access local variable 'active_mask' where it is not associated with a value.
    """
    assert ENDCAP_STEP.exists(), "models/endcap_tool.step is required"
    orig_hash = _sha256(ENDCAP_STEP)

    probe_stl = _tessellate_step_to_tmp(ENDCAP_STEP, tmp_path / "endcap_surface.stl")

    cfg = TopologyOptimizationConfig(
        optimizer="MMA",
        voxel_size=3.0,
        target_volfrac=0.35,
        use_functional_classification=False,  # exact failing code path
    )
    eng = TopologyOptimizationEngine(cfg)

    domain, active_mask, _ = eng.setup_domain(
        str(probe_stl),
        voxel_size=3.0,
        feature_classification=None,
        output_dir=str(tmp_path),
    )

    assert _sha256(ENDCAP_STEP) == orig_hash
    assert [domain.nelx, domain.nely, domain.nelz] == [12, 12, 4]
    assert active_mask.shape == (domain.nel,)
    assert active_mask.dtype == np.bool_
    assert int(active_mask.sum()) > 0
    assert int(active_mask.sum()) < int(domain.nel), "Outside-CAD corner/air voxels must be excluded"
    assert eng.last_mask_validation is not None and eng.last_mask_validation["valid"] is True
    assert eng.last_domain_fidelity is not None
    # 3.0 mm grid under-resolves 2.4 mm pins -> explicit warning emitted, not crash
    assert eng.last_domain_fidelity["feature_resolution_adequate"] is False
    assert eng.last_domain_fidelity["warning"] is not None


def test_mocked_pymoto_invocation_runs_validated_mask_without_solver(monkeypatch, tmp_path):
    """Verifies run_pymoto_topology_optimization executes preflight + setup_domain cleanly with mocked solver."""
    box_stl = tmp_path / "block.stl"
    box = trimesh.creation.box(extents=[24.0, 12.0, 12.0])
    box.apply_translation([12.0, 6.0, 6.0])
    box.export(str(box_stl))

    captured = {}

    def _mock_solve(self, cad_path, volume_fraction=None, iteration=1, max_iterations=3, output_dir=None, **kwargs):
        domain, active_mask, _ = self.setup_domain(cad_path, voxel_size=self.config.voxel_size, output_dir=output_dir)
        net = self.build_network(domain, active_mask, vol_frac=volume_fraction)
        captured["nel"] = domain.nel
        captured["active_count"] = int(active_mask.sum())
        captured["n_act"] = net["n_act"]
        captured["fidelity"] = self.last_domain_fidelity
        captured["validation"] = self.last_mask_validation
        return {
            "status": "success",
            "is_mock": True,
            "iteration": iteration,
            "max_iterations": max_iterations,
            "optimizer": self.config.optimizer,
            "achieved_volume_fraction": volume_fraction,
            "target_volume_fraction": volume_fraction,
            "optimized_stl_path": cad_path,
            "domain_fidelity": self.last_domain_fidelity,
            "mask_validation": self.last_mask_validation,
        }

    monkeypatch.setattr(TopologyOptimizationEngine, "solve", _mock_solve)

    res = run_pymoto_topology_optimization.invoke({
        "cad_path": str(box_stl),
        "volume_fraction": 0.35,
        "voxel_size": 3.0,
        "optimizer": "MMA",
        "material": "aluminium_6061_t6",
        "applied_load_n": 500.0,
        "load_direction": [0.0, 0.0, -1.0],
        "load_target_face": "top_face",
        "fixed_support_face": "bottom_face",
    })
    assert res["status"] == "success"
    assert captured["active_count"] == captured["n_act"] > 0
    assert captured["validation"]["valid"] is True


def test_empty_cad_occupancy_refuses_all_true_fallback(tmp_path):
    """Empty voxelization MUST raise an informative ValueError instead of silently setting active_mask[:] = True."""
    box_stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[12.0, 12.0, 6.0]).export(str(box_stl))
    sm = stl_mesh_module.Mesh.from_file(str(box_stl))
    domain = pym.VoxelDomain.create_for_mesh(sm, h=3.0, Npadding=0)

    with pytest.raises(ValueError, match="empty CAD occupancy"):
        build_validated_active_mask(
            domain,
            sm,
            vox_solid_indices=np.empty(0, dtype=int),
            voxel_size=3.0,
        )


def test_empty_designable_and_fully_protected_geometry_rejected(tmp_path):
    """100% protected/excluded domain (0 designable voxels) must raise ValueError cleanly before MMA."""
    box_stl = tmp_path / "box.stl"
    box = trimesh.creation.box(extents=[12.0, 12.0, 6.0])
    box.apply_translation([6.0, 6.0, 3.0])
    box.export(str(box_stl))
    sm = stl_mesh_module.Mesh.from_file(str(box_stl))
    domain = pym.VoxelDomain.create_for_mesh(sm, h=3.0, Npadding=0)

    solid_all = np.ones(domain.nel, dtype=bool)
    void_none = np.zeros(domain.nel, dtype=bool)
    masks_fully_protected = {
        "designable_mask": void_none,
        "preserved_solid_mask": solid_all,
        "preserved_void_mask": void_none,
        "clearance_mask": void_none,
        "active_structural_mask": solid_all,
    }
    with pytest.raises(ValueError, match="Empty designable region"):
        validate_active_mask(domain, solid_all, masks=masks_fully_protected, require_non_empty_designable=True)

    eng = TopologyOptimizationEngine(TopologyOptimizationConfig(voxel_size=3.0))
    with pytest.raises(ValueError, match="Empty designable region"):
        eng.build_network(domain, solid_all, vol_frac=0.35, masks=masks_fully_protected)


def test_invalid_mask_dimensions_dtype_and_overlap_rejected(tmp_path):
    """Invalid shape, non-bool dtype, overlapping masks, and outside-CAD padding leaks must fail validation."""
    box_stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[12.0, 12.0, 6.0]).export(str(box_stl))
    sm = stl_mesh_module.Mesh.from_file(str(box_stl))
    domain = pym.VoxelDomain.create_for_mesh(sm, h=3.0, Npadding=0)

    with pytest.raises(ValueError, match="Invalid active_mask dimensions"):
        validate_active_mask(domain, np.ones((domain.nelx, domain.nely, domain.nelz), dtype=bool))

    with pytest.raises(ValueError, match="Invalid active_mask dimensions"):
        validate_active_mask(domain, np.ones(domain.nel - 1, dtype=bool))

    with pytest.raises(ValueError, match="Invalid active_mask dtype"):
        validate_active_mask(domain, np.full(domain.nel, 0.5, dtype=float))

    with pytest.raises(ValueError, match="Empty active CAD occupancy"):
        validate_active_mask(domain, np.zeros(domain.nel, dtype=bool))

    cad_mask = np.zeros(domain.nel, dtype=bool)
    cad_mask[: domain.nel // 2] = True
    leaking_mask = cad_mask.copy()
    leaking_mask[-1] = True  # leaked outside CAD solid
    with pytest.raises(ValueError, match="Mask boundary leak"):
        validate_active_mask(domain, leaking_mask, cad_solid_mask=cad_mask, allow_expanded=False)

    d = cad_mask.copy()
    s = np.zeros(domain.nel, dtype=bool)
    s[0] = True  # overlaps designable[0]
    c = ~cad_mask
    v = np.zeros(domain.nel, dtype=bool)
    with pytest.raises(ValueError, match="overlap"):
        validate_active_mask(
            domain,
            d | s,
            masks={
                "designable_mask": d,
                "preserved_solid_mask": s,
                "preserved_void_mask": v,
                "clearance_mask": c,
                "active_structural_mask": d | s,
            },
        )


def test_domain_padding_non_centered_and_coordinate_frame_consistency(tmp_path):
    """Checks:
      - Why [12, 12, 4] rounds Z to [60.775, 72.775] around midpoint 66.775 mm
      - Outside-CAD Z/corner voxels stay excluded when use_expanded_domain=False
      - Shifted/non-centered CAD preserves world coordinates
      - Misaligned coordinate frames raise ValueError
    """
    probe_stl = _tessellate_step_to_tmp(ENDCAP_STEP, tmp_path / "endcap.stl")
    tri = trimesh.load(str(probe_stl))
    sm = stl_mesh_module.Mesh.from_file(str(probe_stl))
    domain = pym.VoxelDomain.create_for_mesh(sm, h=3.0, Npadding=0)

    bundle = build_validated_active_mask(
        domain,
        sm,
        voxel_size=3.0,
        mesh_bounds=(np.asarray(tri.bounds[0], dtype=float), np.asarray(tri.bounds[1], dtype=float)),
    )
    pinfo = bundle["domain_padding_info"]
    assert pinfo["coordinate_frame"] == "ORIGINAL_CAD_MM"
    # Centered lattice quantization: 4*3.0 - 9.75 = 2.25 mm total Z lattice overhang -> [60.775, 72.775]
    assert pinfo["domain_origin_mm"][2] == pytest.approx(60.775, abs=0.02)
    assert pinfo["domain_max_mm"][2] == pytest.approx(72.775, abs=0.02)
    assert pinfo["outside_cad_voxels_excluded"] > 0
    assert not np.any(bundle["active_mask"] & (~bundle["cad_solid_mask"]))

    # Non-centered arbitrary world offset (+100, -50, +61.9) preserves coordinate frame
    shifted = tri.copy()
    shifted.apply_translation([100.0, -50.0, 0.0])
    shifted_stl = tmp_path / "shifted.stl"
    shifted.export(str(shifted_stl))
    eng = TopologyOptimizationEngine(TopologyOptimizationConfig(voxel_size=3.0))
    sdom, sact, _ = eng.setup_domain(str(shifted_stl), voxel_size=3.0)
    assert sdom.origin[0] == pytest.approx(shifted.bounds[0][0], abs=0.5)
    assert sdom.origin[1] == pytest.approx(shifted.bounds[0][1], abs=0.5)
    assert sact.sum() > 0

    # Coordinate frame mismatch detection
    with pytest.raises(ValueError, match="Coordinate-frame mismatch"):
        build_validated_active_mask(
            domain,
            sm,
            voxel_size=3.0,
            mesh_bounds=(np.array([-100.0, -100.0, 0.0]), np.array([-80.0, -80.0, 10.0])),
        )


def test_voxel_resolution_feature_fidelity_and_volume_semantics(tmp_path):
    """Checks coarse (3.0 mm) vs fine (1.0 mm) pin/bore fidelity and full volume accounting fields."""
    _, fc = analyze_component_and_determine_loads(str(ENDCAP_STEP))
    probe_stl = _tessellate_step_to_tmp(ENDCAP_STEP, tmp_path / "endcap.stl")

    eng_coarse = TopologyOptimizationEngine(
        TopologyOptimizationConfig(voxel_size=3.0, use_functional_classification=True)
    )
    dom_c, act_c, _ = eng_coarse.setup_domain(str(probe_stl), voxel_size=3.0, feature_classification=fc)
    assert eng_coarse.last_domain_fidelity["pin_resolution"]["pins_captured"] < 8
    assert eng_coarse.last_domain_fidelity["feature_resolution_adequate"] is False

    eng_fine = TopologyOptimizationEngine(
        TopologyOptimizationConfig(voxel_size=1.0, use_functional_classification=True)
    )
    dom_f, act_f, _ = eng_fine.setup_domain(str(probe_stl), voxel_size=1.0, feature_classification=fc)
    assert eng_fine.last_domain_fidelity["pin_resolution"]["pins_captured"] == 8
    assert eng_fine.last_domain_fidelity["pin_resolution"]["all_pins_captured"] is True

    # Volume-fraction semantics: vf=0.35 on designable region != 35% total component retention!
    vb = TopologyOptimizationEngine.compute_volume_accounting(
        orig_cad_vol_mm3=5236.77,
        preserved_solid_mm3=3226.0,
        designable_total_mm3=2660.0,
        designable_used_mm3=931.0,  # 0.35 * 2660
        target_vf=0.35,
        final_vf=0.35,
        eff_total_ret=None,
        final_total_ret=(3226.0 + 931.0) / 5886.0,
        reconstructed_vol_mm3=4157.0,
        mask_integrity_verified=True,
    )
    assert vb["original_component_volume_mm3"] == pytest.approx(5236.77, abs=0.01)
    assert vb["protected_volume_mm3"] == pytest.approx(3226.0, abs=0.01)
    assert vb["designable_volume_mm3"] == pytest.approx(2660.0, abs=0.01)
    assert vb["target_designable_material_volume_mm3"] == pytest.approx(931.0, abs=0.01)
    assert vb["fixed_material_volume_mm3"] == pytest.approx(3226.0, abs=0.01)
    assert vb["expected_total_retained_volume_mm3"] == pytest.approx(4157.0, abs=0.01)
    assert vb["actual_total_retained_volume_mm3"] == pytest.approx(4157.0, abs=0.01)
    assert vb["expected_total_retention_ratio"] > 0.65
    assert "does not" in vb["conservative_target_note"].lower() or "only to the free designable region" in vb["conservative_target_note"].lower()


def test_missing_engineering_parameters_preflight_and_middleware_guard(tmp_path):
    """Exact reproduction of calling run_pymoto_topology_optimization with all 5 BC args = None."""
    err = run_pymoto_topology_optimization.invoke({
        "cad_path": str(ENDCAP_STEP),
        "volume_fraction": 0.35,
        "voxel_size": 3.0,
        "optimizer": "MMA",
        "material": None,
        "applied_load_n": None,
        "load_direction": None,
        "load_target_face": None,
        "fixed_support_face": None,
    })
    assert err["status"] == "error"
    assert err["retryable"] is False
    assert set(err["missing_fields"]) >= {
        "material",
        "applied_load_n (> 0 N)",
        "load_direction ([dx, dy, dz])",
        "load_target_face",
        "fixed_support_face",
    }

    # Unknown material or load_target == fixed_support rejected cleanly
    bad_chk = validate_optimization_engineering_inputs(
        material="unobtainium_999",
        applied_load_n=0.0,
        load_direction=[0.0, 0.0, 0.0],
        load_target_face="top_face",
        fixed_support_face="top_face",
    )
    assert bad_chk["valid"] is False
    assert len(bad_chk["errors"]) == 4

    # Auto-recovery middleware must NOT invoke run_pymoto_topology_optimization without BCs
    msgs_no_bcs = [
        HumanMessage(content="Run optimization on models/endcap_tool.step."),
        AIMessage(content="", tool_calls=[{"name": "load_cad_model", "args": {"filepath": "models/endcap_tool.step"}, "id": "c1", "type": "tool_call"}]),
        ToolMessage(content=json.dumps({"status": "success", "filepath": "models/endcap_tool.step"}), name="load_cad_model", tool_call_id="c1"),
    ]
    assert determine_next_pipeline_call(msgs_no_bcs) is None


def test_filter_and_functional_mask_composer_preserves_protected_boundaries(tmp_path):
    """Density filter + FunctionalMaskComposer must never modify fixed solid or void/clearance voxels."""
    box_stl = tmp_path / "filter_box.stl"
    box = trimesh.creation.box(extents=[15.0, 15.0, 9.0])
    box.apply_translation([7.5, 7.5, 4.5])
    box.export(str(box_stl))
    sm = stl_mesh_module.Mesh.from_file(str(box_stl))
    domain = pym.VoxelDomain.create_for_mesh(sm, h=3.0, Npadding=0)

    void_m = np.zeros(domain.nel, dtype=bool)
    void_m[:10] = True
    solid_m = np.zeros(domain.nel, dtype=bool)
    solid_m[10:25] = True
    clear_m = np.zeros(domain.nel, dtype=bool)
    clear_m[25:35] = True
    des_m = ~(void_m | solid_m | clear_m)

    des_idx = np.where(des_m)[0]
    solid_idx = np.where(solid_m)[0]
    void_idx = np.where(void_m | clear_m)[0]

    s_x = pym.Signal("x_act", state=np.full(len(des_idx), 0.35, dtype=float))
    filt_mod = ActiveDomainFilter(domain, radius_elems=1.5, active_indices=des_idx)
    comp_mod = FunctionalMaskComposer(domain.nel, des_idx, solid_idx, void_val=1e-6)
    s_des_filt = filt_mod(s_x)
    s_full = comp_mod(s_des_filt)

    net = pym.Network(filt_mod, comp_mod)
    net.response()

    rho_full = np.asarray(s_full.state, dtype=float)
    assert np.allclose(rho_full[solid_idx], 1.0)
    assert np.allclose(rho_full[void_idx], 1e-6)
    assert np.allclose(rho_full[des_idx], 0.35, atol=1e-6)
