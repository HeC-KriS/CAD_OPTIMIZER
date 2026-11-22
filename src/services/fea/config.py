"""Configuration schemas and Pydantic models for SfePy FEA Analysis."""
from __future__ import annotations

import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field, model_validator


class ModelFormat(str, Enum):
    """Supported 3D geometry formats."""
    STL = "stl"
    STEP = "step"
    OPTIMIZED_MODEL = "optimized_model"


class AnalysisType(str, Enum):
    """FEA analysis type."""
    STATIC_LINEAR = "static_linear"


class FailureCriterion(str, Enum):
    """Failure criteria for Factor of Safety calculation."""
    VON_MISES_YIELD = "von_mises_yield"       # Ductile materials (default)
    MAX_PRINCIPAL_STRESS = "max_principal_stress"  # Brittle materials


class RegionSelectorType(str, Enum):
    """Region selector type."""
    FACE = "face"
    BOUNDING_BOX = "bounding_box"
    ALL = "all"


class FaceSelector(str, Enum):
    """Semantic face selectors resolved geometrically."""
    TOP_FACE = "top_face"         # Highest Z
    BOTTOM_FACE = "bottom_face"   # Lowest Z
    LEFT_FACE = "left_face"       # Lowest X
    RIGHT_FACE = "right_face"     # Highest X
    FRONT_FACE = "front_face"     # Lowest Y
    BACK_FACE = "back_face"       # Highest Y
    OUTER_SURFACE = "outer_surface"
    INNER_CAVITY = "inner_cavity"


class LoadType(str, Enum):
    """Applied load types."""
    FORCE = "force"
    PRESSURE = "pressure"
    GRAVITY = "gravity"


class DistributionMethod(str, Enum):
    """How the load is distributed over the target region."""
    FACE_DISTRIBUTED = "face_distributed"  # Applied as surface traction
    POINT = "point"                        # Concentrated at nearest node
    PRESSURE_EQUIVALENT = "pressure_equivalent"


class PressureDirection(str, Enum):
    """Direction for pressure loads."""
    INWARD = "inward"
    OUTWARD = "outward"
    SURFACE_NORMAL = "surface_normal"


class BoundingBox(BaseModel):
    """3D bounding box for coordinate-based selection (mm)."""
    min: Tuple[float, float, float]
    max: Tuple[float, float, float]

    @model_validator(mode="after")
    def _validate_bounds(self) -> BoundingBox:
        for i, ax in enumerate("xyz"):
            if self.min[i] >= self.max[i]:
                raise ValueError(f"BoundingBox min[{ax}]={self.min[i]} must be < max[{ax}]={self.max[i]}")
        return self


class TargetRegion(BaseModel):
    """Specification of a geometric target region."""
    type: RegionSelectorType = RegionSelectorType.FACE
    selector: Optional[FaceSelector] = FaceSelector.TOP_FACE
    bbox: Optional[BoundingBox] = None
    tolerance: float = 0.05  # Fraction of bounding extent used to capture face


class FixedRegion(BaseModel):
    """Fixed boundary condition (encastre / displacement restraint)."""
    type: RegionSelectorType = RegionSelectorType.FACE
    selector: Optional[FaceSelector] = FaceSelector.BOTTOM_FACE
    bbox: Optional[BoundingBox] = None
    constrained_dofs: List[str] = Field(default_factory=lambda: ["u.all"], description="DOFs to constrain: u.all, u.1, u.2, u.3")
    description: str = "Fixed support"


class BoundaryConditionsConfig(BaseModel):
    """Boundary conditions specification."""
    fixed_regions: List[FixedRegion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_at_least_one_fixed(self) -> BoundaryConditionsConfig:
        if not self.fixed_regions:
            raise ValueError("At least one fixed region is required to prevent rigid body motion.")
        return self


class LoadConfig(BaseModel):
    """Applied mechanical load definition."""
    type: LoadType = LoadType.FORCE
    target: Optional[TargetRegion] = None
    magnitude: float = Field(default=0.0, description="Load magnitude in specified unit.")
    unit: str = Field(default="N", description="Unit: N, kN for force; MPa, Pa, bar, psi for pressure; m/s^2 for gravity.")
    direction: Tuple[float, float, float] = Field(default=(0.0, 0.0, -1.0), description="Load direction vector [x, y, z].")
    distribution: DistributionMethod = DistributionMethod.FACE_DISTRIBUTED
    description: str = "Applied mechanical load"

    @model_validator(mode="after")
    def _validate_load_config(self) -> LoadConfig:
        if self.type in (LoadType.FORCE, LoadType.PRESSURE):
            if self.target is None:
                raise ValueError(f"Load type '{self.type.value}' requires a 'target' region.")
            if self.magnitude == 0.0:
                raise ValueError("Load magnitude must be non-zero.")
        # Normalize direction vector
        norm = sum(d * d for d in self.direction) ** 0.5
        if norm > 1e-12:
            self.direction = (self.direction[0] / norm, self.direction[1] / norm, self.direction[2] / norm)
        return self


class MeshSettings(BaseModel):
    """3D tetrahedral meshing configuration."""
    target_element_size: float = Field(default=2.5, gt=0, description="Target tet edge length in mm.")
    min_element_size: float = Field(default=0.5, gt=0)
    max_element_size: float = Field(default=8.0, gt=0)
    second_order_elements: bool = Field(default=False, description="Use quadratic C3D10 (True) or linear C3D4 (False).")
    max_elements: int = Field(default=350_000, description="Quality gate element cap.")


class SolverSettings(BaseModel):
    """SfePy solver parameters."""
    linear_solver: str = Field(default="scipy_direct", description="Linear solver backend (e.g. scipy_direct).")
    tolerance: float = Field(default=1e-6, gt=0)
    max_iterations: int = Field(default=50, gt=0)


class MaterialConfig(BaseModel):
    """Engineering material properties in mm-N-MPa-tonne unit system."""
    name: str
    youngs_modulus: float = Field(description="Young's modulus E [MPa]")
    poissons_ratio: float = Field(ge=0.0, lt=0.5, description="Poisson's ratio nu [-]")
    density: float = Field(description="Density rho [tonne/mm^3]")
    yield_strength: float = Field(description="Yield strength Sy [MPa]")
    ultimate_tensile_strength: float = Field(description="Ultimate tensile strength UTS [MPa]")
    is_ductile: bool = Field(default=True, description="True -> von Mises yield, False -> max principal stress")


class SafetyCriteria(BaseModel):
    """Factor of Safety calculation settings."""
    required_safety_factor: float = Field(default=1.5, gt=0)
    failure_criterion: FailureCriterion = FailureCriterion.VON_MISES_YIELD
    warn_if_stress_concentration_ratio_exceeds: float = Field(default=5.0)


class OutputSettings(BaseModel):
    """Output generation options."""
    generate_json: bool = True
    generate_report: bool = True
    generate_visualization: bool = True
    save_mesh: bool = True
    save_solution: bool = True


class AnalysisRequest(BaseModel):
    """Complete specification for an automated SfePy FEA analysis job."""
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    input_model_path: Path
    model_format: ModelFormat = ModelFormat.STL
    material: str = Field(default="aluminium_6061_t6")
    material_override: Optional[MaterialConfig] = None
    analysis_type: AnalysisType = AnalysisType.STATIC_LINEAR
    boundary_conditions: Union[BoundaryConditionsConfig, List[FixedRegion]] = Field(
        default_factory=lambda: BoundaryConditionsConfig(fixed_regions=[FixedRegion()])
    )
    loads: List[LoadConfig] = Field(default_factory=list)
    mesh_settings: MeshSettings = Field(default_factory=MeshSettings)
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)
    safety_criteria: SafetyCriteria = Field(default_factory=SafetyCriteria)
    output_settings: OutputSettings = Field(default_factory=OutputSettings)
    output_dir: Path = Field(default=Path("output"))

    @model_validator(mode="before")
    @classmethod
    def _coerce_bc_and_loads(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Allow boundary_conditions to be passed as list of fixed_regions or dict with fixed_regions
            bcs = data.get("boundary_conditions")
            if isinstance(bcs, list):
                data["boundary_conditions"] = {"fixed_regions": bcs}
            elif bcs is None:
                data["boundary_conditions"] = {"fixed_regions": [{"type": "face", "selector": "bottom_face"}]}
        return data

    @model_validator(mode="after")
    def _validate_request(self) -> AnalysisRequest:
        if not self.loads:
            raise ValueError("AnalysisRequest requires at least one load definition.")
        return self
