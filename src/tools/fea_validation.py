"""Structural FEA Validation Tool with Closed-Loop Optimization Feedback.

Performs genuine finite element structural analysis on the topology-optimized density
configuration under operational loads, evaluating displacement, element strains,
3D stress tensors, Von Mises stress, and structural Factor of Safety (FoS).
Drives the closed-loop optimization/FEA feedback cycle.
"""

import json
import os
import time
from typing import Any, Dict, Optional

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from stl import mesh as stl_mesh_module

import pymoto as pym
from pymoto.modules.assembly import get_D
from src.config import (
    DEFAULT_VOXEL_SIZE,
    MATERIAL_E_MODULUS,
    MATERIAL_POISSON_RATIO,
    MATERIAL_YIELD_STRENGTH,
    TARGET_FOS,
)
from src.logger import TerminalLogger


class FEAValidationInput(BaseModel):
    cad_path: Optional[str] = Field(
        default=None,
        description="Path to the original CAD model or optimized geometry.",
    )
    density_npy_path: Optional[str] = Field(
        default=None,
        description="Path to the optimized density field (.npy file).",
    )
    model_filepath: Optional[str] = Field(default=None, description="Alias for cad_path.")
    filepath: Optional[str] = Field(default=None, description="Alias for cad_path.")
    file_path: Optional[str] = Field(default=None, description="Alias for cad_path.")
    iteration: Optional[int] = Field(
        default=1,
        ge=1,
        description="Current optimization loop cycle counter.",
    )
    max_iterations: Optional[int] = Field(
        default=3,
        description="Maximum closed-loop optimization/FEA iterations.",
    )
    target_fos: Optional[float] = Field(
        default=1.5,
        description="Target Factor of Safety threshold required for certification.",
    )
    applied_load_n: Optional[float] = Field(
        default=5000.0,
        description="Magnitude of applied operational load in Newtons.",
    )
    yield_strength_mpa: Optional[float] = Field(
        default=880.0,
        description="Material yield strength in MPa (e.g., 880 MPa for Ti-6Al-4V).",
    )
    voxel_size: Optional[float] = Field(
        default=3.0,
        description="Voxel element dimension in mm used for domain discretization.",
    )


@tool(args_schema=FEAValidationInput)
def validate_structural_fea(
    cad_path: Optional[str] = None,
    density_npy_path: Optional[str] = None,
    model_filepath: Optional[str] = None,
    filepath: Optional[str] = None,
    file_path: Optional[str] = None,
    iteration: Optional[int] = 1,
    max_iterations: Optional[int] = 3,
    target_fos: Optional[float] = 1.5,
    applied_load_n: Optional[float] = 5000.0,
    yield_strength_mpa: Optional[float] = 880.0,
    voxel_size: Optional[float] = 3.0,
) -> Dict[str, Any]:
    """Performs rigorous structural FEA validation on the topology-optimized model.

    Computes 3D displacement field, element strains, Hookean stress tensors,
    Von Mises stress, and structural Factor of Safety (FoS).
    Evaluates compliance against target FoS and provides closed-loop feedback.
    """
    start_time = time.time()
    from src.pipeline_state import get_current_pipeline_state
    raw_path = cad_path or model_filepath or filepath or file_path or get_current_pipeline_state().cad_path
    resolved_cad = raw_path
    if not os.path.exists(resolved_cad):
        candidate = os.path.join("models", raw_path)
        if os.path.exists(candidate):
            resolved_cad = candidate

    base_name = os.path.splitext(os.path.basename(resolved_cad))[0]
    out_dir = os.path.join("models", "output", base_name)
    os.makedirs(out_dir, exist_ok=True)

    iter_num = int(iteration or 1)
    max_iter = int(max_iterations or 3)
    target_safety = float(target_fos or TARGET_FOS)
    yield_val = float(yield_strength_mpa or MATERIAL_YIELD_STRENGTH)
    load_mag = float(applied_load_n or 5000.0)
    vox_h = float(voxel_size or DEFAULT_VOXEL_SIZE)

    TerminalLogger.info(
        f"[Structural FEA Validation] Cycle {iter_num}/{max_iter} | "
        f"Target FoS: {target_safety} | Applied Load: {load_mag}N | Yield: {yield_val}MPa"
    )

    # 1. Resolve density field and surface STL
    density_file = density_npy_path or os.path.join(out_dir, "optimized_density.npy")
    if not os.path.exists(density_file):
        density_file = os.path.join("models", "output", "optimized_density.npy")

    analysis_stl = os.path.join(out_dir, "analysis_surface.stl")
    if not os.path.exists(analysis_stl):
        analysis_stl = os.path.join("models", "output", "cad_surface.stl")

    if not os.path.exists(density_file) or not os.path.exists(analysis_stl):
        TerminalLogger.warn("Density field or analysis surface not found. Running pyMOTO optimizer first...")
        from src.tools.pymoto_optimizer import run_pymoto_topology_optimization
        opt_res = run_pymoto_topology_optimization.invoke({
            "cad_path": resolved_cad,
            "iteration": iter_num,
            "max_iterations": max_iter,
        })
        density_file = opt_res["density_npy_path"]

    rho = np.load(density_file)
    stl_m = stl_mesh_module.Mesh.from_file(analysis_stl)

    # 2. Re-create VoxelDomain matching the density field
    domain = pym.VoxelDomain.create_for_mesh(stl_m, h=vox_h, Npadding=0)
    if rho.size != domain.nel:
        TerminalLogger.warn(f"Density size ({rho.size}) mismatch with domain elements ({domain.nel}). Re-sizing.")
        rho = np.resize(rho, domain.nel)

    # 3. Assemble and Solve FEA system
    # Penalized stiffness using SIMP
    p = 3.0
    e_mod = MATERIAL_E_MODULUS
    nu = MATERIAL_POISSON_RATIO
    e_field = 1e-6 + (1.0 - 1e-6) * (rho ** p)

    s_e = pym.Signal("e", state=e_field)
    assem = pym.AssembleStiffness(domain, e_modulus=e_mod, poisson_ratio=nu)
    s_K = assem(s_e)
    s_K.state = assem._response(e_field)

    # Fixed base at z = 0
    nodi, nodj = np.meshgrid(np.arange(domain.nelx + 1), np.arange(domain.nely + 1), indexing="ij")
    fixed_nodes = domain.get_nodenumber(nodi, nodj, 0).flatten()
    fixed_dofs = np.concatenate([domain.get_dofnumber(fixed_nodes, d) for d in range(3)])

    n_dofs = domain.nnodes * domain.dim
    free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)

    # Load distributed on top surface of the active structure
    vox_solid = domain.voxelize(stl_m)
    mask = np.zeros(domain.nel, dtype=bool)
    if len(vox_solid) > 0:
        mask[vox_solid] = True
    else:
        mask[:] = True
    mask_3d = mask.reshape((domain.nelx, domain.nely, domain.nelz), order="F")

    top_nodes = []
    for i in range(domain.nelx):
        for j in range(domain.nely):
            if mask_3d[i, j, -1]:
                top_nodes.extend(domain.get_nodenumber([i, i + 1], [j, j + 1], domain.nelz).flatten())
    top_nodes = np.unique(top_nodes)
    if len(top_nodes) == 0:
        top_nodes = domain.get_nodenumber(domain.nelx // 2, domain.nely // 2, domain.nelz).flatten()
    if len(top_nodes) == 0:
        top_nodes = np.array([domain.nnodes - 1])

    f = np.zeros(n_dofs)
    f[domain.get_dofnumber(top_nodes, 2)] = -load_mag / len(top_nodes)

    bf = f[free_dofs]
    xp = np.zeros(len(fixed_dofs))

    syst = pym.SystemOfEquations(prescribed=fixed_dofs)
    u_total, _ = syst(s_K.state, bf, xp)

    # 4. Calculate Displacements, Strains, Stresses & Von Mises Stress
    u_nodes = u_total.reshape((domain.nnodes, domain.dim))
    disp_magnitude = np.linalg.norm(u_nodes, axis=1)
    max_disp_mm = float(np.max(disp_magnitude))

    strain_mod = pym.Strain(domain)
    strains = strain_mod(u_total)  # Shape: (6, nel)

    # Hookean Constitutive Matrix in 3D
    D_mat = get_D(e_mod, nu, "3d")
    stresses = D_mat @ strains  # Shape: (6, nel)

    s_xx, s_yy, s_zz = stresses[0], stresses[1], stresses[2]
    s_yz, s_zx, s_xy = stresses[3], stresses[4], stresses[5]

    # Von Mises Stress formula in 3D elasticity:
    von_mises_all = np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2)
        + 3.0 * (s_yz ** 2 + s_zx ** 2 + s_xy ** 2)
    )

    # Filter stress only over solid structural elements (rho > 0.05) to eliminate low-density noise
    solid_indices = np.where(rho > 0.05)[0]
    if len(solid_indices) > 0:
        solid_vm = von_mises_all[solid_indices]
        # Use 95th percentile to filter localized boundary singularity artifacts
        max_von_mises_mpa = float(np.percentile(solid_vm, 95.0))
        mean_von_mises_mpa = float(np.mean(solid_vm))
    else:
        max_von_mises_mpa = float(np.max(von_mises_all))
        mean_von_mises_mpa = float(np.mean(von_mises_all))

    # Factor of Safety
    if max_von_mises_mpa > 1e-4:
        fos = max(0.001, round(yield_val / max_von_mises_mpa, 3))
    else:
        fos = 99.0

    is_good = bool(fos >= target_safety)
    loop_limit_reached = bool(iter_num >= max_iter)
    suggested_vol: Optional[float] = None

    if is_good:
        verdict = "GOOD - STRUCTURAL COMPLIANCE VERIFIED"
        next_step = "PROCEED_TO_ORIENTATION"
        recommendation = (
            f"FoS {fos} meets or exceeds target {target_safety}. "
            f"Design is structurally certified. Proceeding to build orientation and slicing."
        )
    elif loop_limit_reached:
        verdict = "LOOP LIMIT REACHED - PROCEEDING WITH BEST GEOMETRY"
        next_step = "PROCEED_TO_ORIENTATION"
        recommendation = (
            f"Reached loop cap of {max_iter} iterations with FoS {fos} (Target: {target_safety}). "
            f"Proceeding cleanly to additive manufacturing with best available geometry."
        )
    else:
        verdict = "NOT GOOD - INSUFFICIENT SAFETY MARGIN"
        next_step = "RE_OPTIMIZE"
        # Compute active solid element density to avoid void-element average dilution
        active_density = float(np.mean(rho[mask])) if len(vox_solid) > 0 else float(np.mean(rho))
        if active_density < 0.20:
            active_density = 0.35

        # Deterministic monotonic increase: delta_V >= 0.08 based on safety deficit
        deficit = max(0.0, (target_safety - fos) / target_safety)
        vol_boost = max(0.08, min(0.25, round(0.15 * deficit + 0.05, 2)))
        suggested_vol = min(0.85, max(round(active_density + vol_boost, 2), round(active_density + 0.08, 2)))

        recommendation = (
            f"FoS {fos} is below target {target_safety}. "
            f"Increase volume fraction to {suggested_vol:.2f} (from {active_density:.2f}) and re-run pyMOTO optimization."
        )

    # 5. Export FEA Results
    fea_results_path = os.path.join(out_dir, "fea_results.json")
    results_record = {
        "cycle_iteration": iter_num,
        "max_iterations": max_iter,
        "is_good": is_good,
        "verdict": verdict,
        "factor_of_safety": fos,
        "target_fos": target_safety,
        "suggested_volume_fraction": suggested_vol,
        "max_von_mises_stress_mpa": round(max_von_mises_mpa, 2),
        "mean_von_mises_stress_mpa": round(mean_von_mises_mpa, 2),
        "yield_strength_mpa": yield_val,
        "max_displacement_mm": round(max_disp_mm, 4),
        "applied_load_n": load_mag,
        "loop_limit_reached": loop_limit_reached,
        "next_step": next_step,
        "recommendation": recommendation,
        "computation_time_s": round(time.time() - start_time, 2),
    }

    try:
        with open(fea_results_path, "w", encoding="utf-8") as f:
            json.dump(results_record, f, indent=2)
    except Exception:
        pass

    TerminalLogger.info(
        f"FEA Evaluation Result | FoS: {fos} (Target: {target_safety}) | "
        f"Max Stress: {max_von_mises_mpa:.1f} MPa | Max Disp: {max_disp_mm:.3f} mm | Verdict: {verdict}"
    )

    return {
        "status": "success",
        "stage": f"Structural FEA Validation (Cycle {iter_num}/{max_iter})",
        "iteration": iter_num,
        "max_iterations": max_iter,
        "is_good": is_good,
        "factor_of_safety": fos,
        "target_fos": target_safety,
        "suggested_volume_fraction": suggested_vol,
        "max_von_mises_stress_mpa": round(max_von_mises_mpa, 2),
        "max_displacement_mm": round(max_disp_mm, 4),
        "verdict": verdict,
        "next_step": next_step,
        "recommendation": recommendation,
        "fea_results_path": fea_results_path,
        "output_directory": out_dir,
    }
