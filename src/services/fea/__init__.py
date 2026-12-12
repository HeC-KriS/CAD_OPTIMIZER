"""Automated SfePy-based FEA Analysis Package."""
from .config import (
    AnalysisRequest,
    AnalysisType,
    BoundaryConditionsConfig,
    DistributionMethod,
    FaceSelector,
    FailureCriterion,
    FixedRegion,
    LoadConfig,
    LoadType,
    MaterialConfig,
    MeshSettings,
    ModelFormat,
    OutputSettings,
    RegionSelectorType,
    SafetyCriteria,
    SolverSettings,
    TargetRegion,
)
from .materials import get_material, list_materials
from .models import (
    DisplacementResult,
    FEAResult,
    MeshStats,
    OptimizationRequest,
    OptimizedModel,
    PlaceholderTopologyOptimizerAdapter,
    ReactionResult,
    SafetyResult,
    SafetyStatus,
    SolverStatus,
    StressResult,
    TopologyOptimizerAdapter,
)
__version__ = "0.2.0"


def __getattr__(name: str):
    """Lazily load heavy solver orchestrators only when requested."""
    if name == "FEAPipeline":
        from .pipeline import FEAPipeline

        return FEAPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AnalysisRequest",
    "AnalysisType",
    "BoundaryConditionsConfig",
    "DistributionMethod",
    "FaceSelector",
    "FailureCriterion",
    "FixedRegion",
    "LoadConfig",
    "LoadType",
    "MaterialConfig",
    "MeshSettings",
    "ModelFormat",
    "OutputSettings",
    "RegionSelectorType",
    "SafetyCriteria",
    "SolverSettings",
    "TargetRegion",
    "get_material",
    "list_materials",
    "DisplacementResult",
    "FEAResult",
    "MeshStats",
    "OptimizationRequest",
    "OptimizedModel",
    "PlaceholderTopologyOptimizerAdapter",
    "ReactionResult",
    "SafetyResult",
    "SafetyStatus",
    "SolverStatus",
    "StressResult",
    "TopologyOptimizerAdapter",
    "FEAPipeline",
]
