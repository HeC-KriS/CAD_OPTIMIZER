"""Lightweight shared unit-conversion and material-process constants.

Keeps common engineering constants free of heavy solver imports (SfePy, Gmsh,
pyMOTO, VTK) so pipeline orchestration and parsing load instantaneously.
"""
from __future__ import annotations

from typing import Dict, Set

# Unit conversion factors to standard mm-N-MPa-tonne system:
# Force -> N, Stress/Pressure -> MPa (N/mm^2)
FORCE_UNITS: Dict[str, float] = {
    "n": 1.0,
    "newtons": 1.0,
    "newton": 1.0,
    "kn": 1000.0,
    "kilonewton": 1000.0,
    "kilonewtons": 1000.0,
    "mn": 1e6,
    "lbf": 4.44822,
}

PRESSURE_UNITS: Dict[str, float] = {
    "mpa": 1.0,
    "pa": 1e-6,
    "kpa": 1e-3,
    "bar": 0.1,
    "bars": 0.1,
    "psi": 0.00689476,
}

NON_FDM_MATERIALS: Set[str] = {
    "aluminium_6061_t6",
    "steel_1045",
    "stainless_304",
    "titanium_ti6al4v",
}

FDM_MATERIALS: Set[str] = {"pla", "petg", "abs", "nylon"}
