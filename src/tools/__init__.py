"""Agent manufacturing tools and adapters (lazily loaded for minimal import overhead)."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_MAP: Dict[str, Tuple[str, str]] = {
    "load_cad_model": (".cad", "load_cad_model"),
    "inspect_cad_file": (".cad", "inspect_cad_file"),
    "CADInspectInput": (".cad", "CADInspectInput"),
    "run_pymoto_topology_optimization": (".pymoto_optimizer", "run_pymoto_topology_optimization"),
    "PyMOTOInput": (".pymoto_optimizer", "PyMOTOInput"),
    "PyMOTOAdapter": (".pymoto_optimizer", "PyMOTOAdapter"),
    "TopologyOptimizationEngine": (".topology_engine", "TopologyOptimizationEngine"),
    "reconstruct_density_to_stl": (".topology_engine", "reconstruct_density_to_stl"),
    "run_ntop_topology_optimization": (".ntop", "run_ntop_topology_optimization"),
    "MockNTopInput": (".ntop", "MockNTopInput"),
    "run_fea_analysis": (".fea", "run_fea_analysis"),
    "FEAAnalysisInput": (".fea", "FEAAnalysisInput"),
    "run_fea_pinn_analysis": (".fea", "run_fea_pinn_analysis"),
    "FEAPINNAnalysisInput": (".fea", "FEAPINNAnalysisInput"),
    "auto_orient_stl": (".orientation", "auto_orient_stl"),
    "AutoOrientationInput": (".orientation", "AutoOrientationInput"),
    "compute_optimal_orientation": (".orientation", "compute_optimal_orientation"),
    "slice_stl_to_gcode": (".slicer", "slice_stl_to_gcode"),
    "HeadlessSlicerInput": (".slicer", "HeadlessSlicerInput"),
}

__all__ = list(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_rel, attr = _LAZY_MAP[name]
        mod = importlib.import_module(mod_rel, package=__name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
