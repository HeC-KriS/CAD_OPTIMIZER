"""3D Topology Optimization Tool & SfePy FEA Adapter powered by pyMOTO 2.0.1."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_VOXEL_SIZE,
    MMA_MAX_ITER,
    TopologyOptimizationConfig,
)
from src.logger import TerminalLogger
from src.services.fea.materials import MATERIAL_LIBRARY, get_material
from src.services.fea.models import (
    OptimizationRequest,
    OptimizedModel,
    TopologyOptimizerAdapter,
)
from src.tools.topology_engine import (
    ActiveDomainFilter,
    ActiveToDomainEmbedding,
    HeavisideProjection,
    RAMPInterpolation,
    SIMPInterpolation,
    TopologyOptimizationEngine,
    VonMisesRelaxedStress,
    build_validated_active_mask,
    reconstruct_density_to_stl,
    validate_active_mask,
)


class PyMOTOInput(BaseModel):
    cad_path: Optional[str] = Field(
        default=None,
        description="Required path to the input CAD model (.step or surface .stl) to optimize.",
    )
    cad_filepath: Optional[str] = Field(default=None, description="Alias for cad_path.")
    filepath: Optional[str] = Field(default=None, description="Alias for cad_path.")
    file_path: Optional[str] = Field(default=None, description="Alias for cad_path.")
    volume_fraction: Optional[float] = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="Target volume fraction within the FREE designable region (NOT total component retention when protected regions are active).",
    )
    target_volume_fraction: Optional[float] = Field(default=None, description="Alias for volume_fraction.")
    total_retention_target: Optional[float] = Field(
        default=None,
        ge=0.40,
        le=0.99,
        description="Optional conservative total component retention target (e.g., 0.95 for ~5% material reduction).",
    )
    iteration: Optional[int] = Field(
        default=1,
        ge=1,
        description="Current closed-loop optimization cycle counter (1..max_iterations).",
    )
    max_iterations: Optional[int] = Field(
        default=3,
        description="Maximum closed-loop optimization/FEA iterations.",
    )
    voxel_size: Optional[float] = Field(
        default=3.0,
        ge=0.5,
        le=20.0,
        description="Voxel element dimension in mm for 3D discretization.",
    )
    mma_iterations: Optional[int] = Field(
        default=30,
        ge=5,
        le=200,
        description="Inner solver iterations (MMA / GCMMA / OC).",
    )
    material: Optional[str] = Field(
        default=None,
        description="Required material key (e.g. 'aluminium_6061_t6', 'steel_1045', 'titanium_ti6al4v'). Must not be omitted or guessed.",
    )
    applied_load_n: Optional[float] = Field(
        default=None,
        description="Required magnitude of applied operational load in Newtons (> 0).",
    )
    load_magnitude_n: Optional[float] = Field(
        default=None,
        description="Alias for applied_load_n.",
    )
    load_direction: Optional[List[float]] = Field(
        default=None,
        description="Required 3D unit vector for applied load direction [dx, dy, dz].",
    )
    load_target_face: Optional[str] = Field(
        default=None,
        description="Required loaded face selector (top_face, bottom_face, left_face, right_face, etc.).",
    )
    fixed_support_face: Optional[str] = Field(
        default=None,
        description="Required fixed support face selector (bottom_face, left_face, etc.).",
    )
    target_fos: Optional[float] = Field(
        default=None,
        description="Optional target Factor of Safety threshold.",
    )
    conditions_assumed: bool = Field(
        default=False,
        description="Set True when operating conditions are explicitly documented provisional assumptions from evidence.",
    )
    allow_evidence_resolution: bool = Field(
        default=False,
        description="When True and explicit inputs are omitted, resolve inputs strictly from documented engineering_assumptions.json or project evidence (never silent defaults).",
    )
    assumptions_path: Optional[str] = Field(
        default=None,
        description="Optional path to an engineering_assumptions.json file documenting loads, faces, and material.",
    )
    use_functional_classification: bool = Field(
        default=False,
        description="Enable 4-region functional CAD classification & protected element masks.",
    )
    optimizer: Optional[str] = Field(
        default="MMA",
        description="Optimization algorithm ('MMA', 'GCMMA', or 'OC').",
    )


class PyMOTOAdapter(TopologyOptimizerAdapter):
    """Protocol-compliant pyMOTO adapter implementing src.services.fea.models.TopologyOptimizerAdapter."""

    def __init__(self, base_config: Optional[TopologyOptimizationConfig] = None) -> None:
        self.base_config = base_config or TopologyOptimizationConfig()

    def optimize(self, request: OptimizationRequest) -> OptimizedModel:
        mat = get_material(request.material_name)
        cfg = self.base_config.model_copy(
            update={
                "target_volfrac": request.volume_fraction,
                "max_solver_iterations": request.max_iterations,
                "material_name": request.material_name,
                "e_modulus": mat.youngs_modulus,
                "poisson_ratio": mat.poissons_ratio,
                "yield_strength": mat.yield_strength,
            }
        )
        engine = TopologyOptimizationEngine(cfg)
        res = engine.solve(
            cad_path=str(request.input_cad_path),
            volume_fraction=request.volume_fraction,
            output_dir=str(request.output_dir),
        )
        return OptimizedModel(
            output_stl_path=Path(res["optimized_stl_path"]),
            volume_fraction_achieved=float(res["achieved_volume_fraction"]),
            iterations_run=int(res["iterations_run"]),
            compliance=float(res["final_compliance"]),
            converged=bool(res["converged"]),
            optimizer_name=f"pyMOTO ({res['optimizer']})",
            metadata=res,
        )


def _resolve_material_props(material_name: Optional[str]) -> tuple[str, float, float, float]:
    """Strictly resolves known engineering material properties without inventing defaults."""
    if material_name is None or not str(material_name).strip():
        raise ValueError("Missing required 'material' (never silently substituting a default material).")
    mat = get_material(str(material_name).strip())
    return mat.name, float(mat.youngs_modulus), float(mat.poissons_ratio), float(mat.yield_strength)


def resolve_engineering_inputs_from_evidence(
    cad_path: str,
    assumptions_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Loads documented engineering assumptions & BCs from explicit evidence JSON if present.

    Returns None when no verifiable evidence file exists (never fabricates arbitrary defaults).
    """
    base_name = os.path.splitext(os.path.basename(cad_path))[0]
    cand_paths = [p for p in (
        assumptions_path,
        os.path.join("models", "output", base_name, "engineering_assumptions.json"),
    ) if p]

    for p in cand_paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                load_cases = data.get("load_cases") or []
                primary = load_cases[0] if isinstance(load_cases, list) and load_cases else {}
                mat = data.get("material_name")
                mag = primary.get("magnitude_n")
                direction = primary.get("direction")
                tgt = primary.get("target_region")
                sup = primary.get("support_region")
                if mat and mag and direction and tgt and sup:
                    return {
                        "material": mat,
                        "applied_load_n": float(mag),
                        "load_direction": [float(v) for v in direction],
                        "load_target_face": tgt,
                        "fixed_support_face": sup,
                        "target_fos": float(data.get("target_fos") or 1.5),
                        "conditions_assumed": True,
                        "evidence_source": p,
                        "assumptions_summary": {
                            "material_rationale": data.get("material_rationale"),
                            "inferred_functionality": data.get("inferred_functionality"),
                            "confidence_level": data.get("confidence_level"),
                            "evidence_level": primary.get("evidence_level"),
                            "source": primary.get("source"),
                        },
                    }
            except Exception:
                continue
    return None


def validate_optimization_engineering_inputs(
    *,
    material: Optional[str],
    applied_load_n: Optional[float],
    load_direction: Optional[List[float]],
    load_target_face: Optional[str],
    fixed_support_face: Optional[str],
    conditions_assumed: bool = False,
) -> Dict[str, Any]:
    """Preflight validator rejecting missing, invalid, or contradictory engineering inputs."""
    errors: List[str] = []

    resolved_mat = None
    mat_props = None
    if material is None or not str(material).strip():
        errors.append("material")
    else:
        try:
            mat_props = _resolve_material_props(material)
            resolved_mat = mat_props[0]
        except Exception:
            valid_opts = ", ".join(sorted(MATERIAL_LIBRARY.keys()))
            errors.append(f"material (unknown '{material}'; expected one of: {valid_opts})")

    if applied_load_n is None or not math.isfinite(float(applied_load_n)) or float(applied_load_n) <= 0.0:
        errors.append("applied_load_n (> 0 N)")

    norm_dir: Optional[List[float]] = None
    if load_direction is None or not isinstance(load_direction, (list, tuple)) or len(load_direction) != 3:
        errors.append("load_direction ([dx, dy, dz])")
    else:
        vec = [float(v) for v in load_direction]
        nrm = math.sqrt(sum(v * v for v in vec))
        if not math.isfinite(nrm) or nrm <= 1e-9:
            errors.append("load_direction (non-zero 3D vector)")
        else:
            norm_dir = [round(v / nrm, 6) for v in vec]

    if not load_target_face or not str(load_target_face).strip():
        errors.append("load_target_face")
    if not fixed_support_face or not str(fixed_support_face).strip():
        errors.append("fixed_support_face")
    if (
        load_target_face
        and fixed_support_face
        and str(load_target_face).strip().lower() == str(fixed_support_face).strip().lower()
    ):
        errors.append("load_target_face != fixed_support_face (load and fixed support cannot be identical)")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "resolved_material": resolved_mat,
        "material_props": mat_props,
        "normalized_direction": norm_dir,
        "validation_mode": "PROVISIONAL_EVIDENCE_ASSUMED" if conditions_assumed else "VERIFIED_EXPLICIT_INPUTS",
    }


@tool(args_schema=PyMOTOInput)
def run_pymoto_topology_optimization(
    cad_path: Optional[str] = None,
    cad_filepath: Optional[str] = None,
    filepath: Optional[str] = None,
    file_path: Optional[str] = None,
    volume_fraction: Optional[float] = None,
    target_volume_fraction: Optional[float] = None,
    total_retention_target: Optional[float] = None,
    iteration: Optional[int] = 1,
    max_iterations: Optional[int] = 3,
    voxel_size: Optional[float] = 3.0,
    mma_iterations: Optional[int] = 30,
    material: Optional[str] = None,
    applied_load_n: Optional[float] = None,
    load_magnitude_n: Optional[float] = None,
    load_direction: Optional[List[float]] = None,
    load_target_face: Optional[str] = None,
    fixed_support_face: Optional[str] = None,
    target_fos: Optional[float] = None,
    conditions_assumed: bool = False,
    allow_evidence_resolution: bool = False,
    assumptions_path: Optional[str] = None,
    use_functional_classification: bool = False,
    optimizer: Optional[str] = "MMA",
) -> Dict[str, Any]:
    """Executes genuine 3D topology optimization via pyMOTO after strict engineering preflight validation,
    exporting a watertight optimized STL strictly distinct from the input CAD file.
    Refuses to run when required engineering parameters (material, load, direction, loaded/fixed faces)
    are missing and cannot be established from documented evidence.
    """
    raw_path = cad_path or cad_filepath or filepath or file_path
    if not raw_path or not str(raw_path).strip():
        return {
            "status": "error",
            "retryable": False,
            "message": "Missing required 'cad_path' (no default CAD model substituted).",
        }
    resolved_cad = raw_path
    if not os.path.exists(resolved_cad):
        for cand in (
            os.path.join("models", raw_path),
            os.path.join("models", os.path.basename(raw_path)),
            os.path.join("examples/endcap", os.path.basename(raw_path)),
        ):
            if os.path.exists(cand):
                resolved_cad = cand
                break
        else:
            return {"status": "error", "retryable": False, "message": f"CAD model not found at '{raw_path}'"}

    eff_load_n = applied_load_n if applied_load_n is not None else load_magnitude_n
    eff_material = material
    eff_dir = load_direction
    eff_load_face = load_target_face
    eff_fixed_face = fixed_support_face
    eff_assumed = bool(conditions_assumed)
    evidence_provenance: Optional[Dict[str, Any]] = None

    # Only fill missing fields from recorded evidence when caller explicitly opts into evidence resolution
    if allow_evidence_resolution and any(
        x is None for x in (eff_material, eff_load_n, eff_dir, eff_load_face, eff_fixed_face)
    ):
        ev = resolve_engineering_inputs_from_evidence(resolved_cad, assumptions_path=assumptions_path)
        if ev is not None:
            eff_material = eff_material or ev["material"]
            eff_load_n = eff_load_n if eff_load_n is not None else ev["applied_load_n"]
            eff_dir = eff_dir or ev["load_direction"]
            eff_load_face = eff_load_face or ev["load_target_face"]
            eff_fixed_face = eff_fixed_face or ev["fixed_support_face"]
            eff_assumed = True
            evidence_provenance = ev.get("assumptions_summary")

    preflight = validate_optimization_engineering_inputs(
        material=eff_material,
        applied_load_n=eff_load_n,
        load_direction=eff_dir,
        load_target_face=eff_load_face,
        fixed_support_face=eff_fixed_face,
        conditions_assumed=eff_assumed,
    )
    if not preflight["valid"]:
        missing_str = ", ".join(preflight["errors"])
        return {
            "status": "error",
            "retryable": False,
            "missing_fields": preflight["errors"],
            "message": (
                f"Refusing structural topology optimization: missing/invalid required engineering inputs "
                f"({missing_str}). Supply explicit material, applied_load_n, load_direction, "
                f"load_target_face, and fixed_support_face without substituting arbitrary defaults."
            ),
        }

    base_name = os.path.splitext(os.path.basename(resolved_cad))[0]
    out_dir = os.path.join("models", "output", base_name)
    os.makedirs(out_dir, exist_ok=True)

    vol_val = volume_fraction if volume_fraction is not None else target_volume_fraction
    vol_frac = max(0.05, min(0.95, float(vol_val if vol_val is not None else 0.35)))
    iter_num = int(iteration or 1)
    max_iter = int(max_iterations or 3)
    vox_h = float(voxel_size or DEFAULT_VOXEL_SIZE)
    solver_steps = int(mma_iterations or MMA_MAX_ITER)
    load_mag = float(eff_load_n)
    mat_key, e_mod, nu, yield_lim = preflight["material_props"]
    norm_dir = preflight["normalized_direction"]

    TerminalLogger.info(
        f"[pyMOTO 3D Topology Optimization] Cycle {iter_num}/{max_iter} | "
        f"Model: '{resolved_cad}' | VolFrac: {vol_frac:.2f} | Voxel: {vox_h}mm | Optimizer: {optimizer}"
    )

    opt_config = TopologyOptimizationConfig(
        optimizer=optimizer or "MMA",
        voxel_size=vox_h,
        filter_radius=max(vox_h * 1.5, 1.5),
        target_volfrac=vol_frac,
        total_retention_target=total_retention_target,
        use_functional_classification=bool(use_functional_classification),
        max_solver_iterations=solver_steps,
        applied_load_n=load_mag,
        load_direction=norm_dir,
        load_target_face=str(eff_load_face),
        fixed_support_face=str(eff_fixed_face),
        target_fos=float(target_fos) if target_fos is not None else 2.0,
        material_name=mat_key,
        e_modulus=e_mod,
        poisson_ratio=nu,
        yield_strength=yield_lim,
    )
    engine = TopologyOptimizationEngine(opt_config)
    res = engine.solve(
        cad_path=resolved_cad,
        volume_fraction=vol_frac,
        iteration=iter_num,
        max_iterations=max_iter,
        output_dir=out_dir,
        total_retention_target=total_retention_target,
    )
    res["engineering_inputs"] = {
        "material": mat_key,
        "applied_load_n": load_mag,
        "load_direction": norm_dir,
        "load_target_face": str(eff_load_face),
        "fixed_support_face": str(eff_fixed_face),
        "conditions_assumed": eff_assumed,
        "validation_mode": preflight["validation_mode"],
        "evidence_provenance": evidence_provenance,
    }
    return res
