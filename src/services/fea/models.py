"""Data and result models for SfePy FEA analysis."""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

from pydantic import BaseModel, Field as PydanticField


class SafetyStatus(str, Enum):
    """Overall safety verdict based on Factor of Safety."""
    PASS = "PASS"                  # FOS >= required
    WARNING = "WARNING"            # required <= FOS < required * 1.1 or high stress concentration
    FAIL = "FAIL"                  # FOS < required
    INCONCLUSIVE = "INCONCLUSIVE"  # Solver or mesh failure, or non-finite stresses


class SolverStatus(str, Enum):
    """SfePy solver execution outcome."""
    SUCCESS = "success"
    FAILED = "failed"
    MESH_FAILED = "mesh_failed"
    NOT_RUN = "not_run"


class MeshStats(BaseModel):
    """Mesh statistics and quality indicators."""
    num_nodes: int = 0
    num_elements: int = 0
    num_tet_elements: int = 0
    second_order: bool = False
    mesh_volume_mm3: float = 0.0
    bounding_box_min_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounding_box_max_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_element_size_mm: float = 0.0
    max_element_size_mm: float = 0.0
    avg_element_size_mm: float = 0.0
    is_valid: bool = False
    validation_message: str = ""


class DisplacementResult(BaseModel):
    """Displacement field summary."""
    max_magnitude_mm: Optional[float] = None
    max_location_mm: Optional[Tuple[float, float, float]] = None
    mean_magnitude_mm: Optional[float] = None
    vector_field_available: bool = False


class StressResult(BaseModel):
    """Stress tensor and scalar stress summary."""
    max_von_mises_mpa: Optional[float] = None
    min_von_mises_mpa: Optional[float] = None
    avg_von_mises_mpa: Optional[float] = None
    max_location_mm: Optional[Tuple[float, float, float]] = None
    max_principal_stress_mpa: Optional[float] = None
    min_principal_stress_mpa: Optional[float] = None


class ReactionResult(BaseModel):
    """Reaction force summary."""
    reaction_forces_n: Optional[Tuple[float, float, float]] = None
    total_magnitude_n: Optional[float] = None


class SafetyResult(BaseModel):
    """Safety evaluation and Factor of Safety."""
    status: SafetyStatus = SafetyStatus.INCONCLUSIVE
    factor_of_safety: Optional[float] = None
    required_safety_factor: float = 1.5
    margin: Optional[float] = None
    failure_criterion_used: str = ""
    max_stress_mpa: Optional[float] = None
    reference_strength_mpa: Optional[float] = None
    critical_location_mm: Optional[Tuple[float, float, float]] = None
    stress_concentration_ratio: Optional[float] = None
    warnings: List[str] = PydanticField(default_factory=list)


class FEAResult(BaseModel):
    """Full structured output of a single SfePy FEA analysis job."""
    job_id: str
    input_model_path: str
    geometry_sha256: Optional[str] = None
    config_fingerprint: Optional[str] = None
    material_name: str
    analysis_type: str = "static_linear"
    boundary_conditions_provisional: bool = False
    timestamp: str = PydanticField(
        default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds")
    )
    duration_seconds: float = 0.0

    # Mesh & solver
    mesh_stats: MeshStats = PydanticField(default_factory=MeshStats)
    solver_status: SolverStatus = SolverStatus.NOT_RUN
    solver_warnings: List[str] = PydanticField(default_factory=list)

    # Physical results
    displacement: DisplacementResult = PydanticField(default_factory=DisplacementResult)
    stress: StressResult = PydanticField(default_factory=StressResult)
    reactions: ReactionResult = PydanticField(default_factory=ReactionResult)
    strain_energy_j: Optional[float] = None

    # Safety
    safety: SafetyResult = PydanticField(default_factory=SafetyResult)

    # Artifact paths
    mesh_msh_path: Optional[str] = None
    mesh_vtk_path: Optional[str] = None
    sfepy_problem_py_path: Optional[str] = None
    result_vtk_path: Optional[str] = None
    result_json_path: Optional[str] = None
    report_md_path: Optional[str] = None
    visualization_png_path: Optional[str] = None

    # Issues
    errors: List[str] = PydanticField(default_factory=list)
    warnings: List[str] = PydanticField(default_factory=list)

    disclaimer: str = (
        "DISCLAIMER: This is a linear-static FEA approximation solved via SfePy. "
        "Real engineering validation may require nonlinear, fatigue, buckling, "
        "contact modeling, and physical experimental testing. "
        "Do NOT use for life-critical design without qualified engineering review."
    )

    def is_success(self) -> bool:
        return self.solver_status == SolverStatus.SUCCESS and self.safety.status in (SafetyStatus.PASS, SafetyStatus.WARNING)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.safety.status = SafetyStatus.FAIL

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
        if self.safety.status == SafetyStatus.PASS:
            self.safety.status = SafetyStatus.WARNING

    def summary_line(self) -> str:
        fos_str = f"FOS={self.safety.factor_of_safety:.2f}" if self.safety.factor_of_safety else "FOS=N/A"
        vm_str = f"MaxVM={self.stress.max_von_mises_mpa:.1f}MPa" if self.stress.max_von_mises_mpa else "MaxVM=N/A"
        disp_str = f"MaxDisp={self.displacement.max_magnitude_mm:.4f}mm" if self.displacement.max_magnitude_mm else "MaxDisp=N/A"
        return f"[{self.safety.status.value}] Job={self.job_id} Solver={self.solver_status.value} {fos_str} {vm_str} {disp_str}"


# ---------------------------------------------------------------------------
# Topology Optimization Adapter Interface (Placeholder)
# ---------------------------------------------------------------------------


@dataclass
class OptimizationRequest:
    """Input parameters for a topology optimization request."""
    input_cad_path: Path
    output_dir: Path
    volume_fraction: float = 0.35
    max_iterations: int = 50
    material_name: str = "aluminium_6061_t6"


@dataclass
class OptimizedModel:
    """Output from a topology optimizer run."""
    output_stl_path: Path
    volume_fraction_achieved: float
    iterations_run: int
    compliance: float
    converged: bool
    optimizer_name: str
    metadata: dict = field(default_factory=dict)


@runtime_checkable
class TopologyOptimizerAdapter(Protocol):
    """Protocol for topology optimizer backends (pyMOTO, ToPy, etc.)."""
    def optimize(self, request: OptimizationRequest) -> OptimizedModel: ...


class PlaceholderTopologyOptimizerAdapter:
    """Pass-through adapter placeholder for future pyMOTO / PyTopo3D integration."""

    def optimize(self, request: OptimizationRequest) -> OptimizedModel:
        return OptimizedModel(
            output_stl_path=Path(request.input_cad_path),
            volume_fraction_achieved=1.0,
            iterations_run=0,
            compliance=float("nan"),
            converged=False,
            optimizer_name="PlaceholderPassThrough",
            metadata={
                "note": "PLACEHOLDER: No topology optimization performed. Passes through existing CAD/STL.",
                "input_path": str(request.input_cad_path),
            },
        )
