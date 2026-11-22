"""Engineering Material Library for SfePy FEA.

All units follow the consistent mm-N-MPa-tonne system:
- Length: mm
- Force: N
- Stress / Modulus / Pressure: MPa (N/mm^2)
- Mass: tonne (t = 1000 kg)
- Density: t/mm^3  (e.g., steel: 7850 kg/m^3 = 7.85e-9 t/mm^3)
- Acceleration: mm/s^2 (gravity g = 9810 mm/s^2)
"""
from __future__ import annotations

from typing import Dict
from .config import MaterialConfig

MATERIAL_LIBRARY: Dict[str, MaterialConfig] = {
    "pla": MaterialConfig(
        name="PLA",
        youngs_modulus=3500.0,
        poissons_ratio=0.36,
        density=1.24e-9,
        yield_strength=50.0,
        ultimate_tensile_strength=65.0,
        is_ductile=False,
    ),
    "petg": MaterialConfig(
        name="PETG",
        youngs_modulus=2100.0,
        poissons_ratio=0.38,
        density=1.27e-9,
        yield_strength=45.0,
        ultimate_tensile_strength=53.0,
        is_ductile=False,
    ),
    "abs": MaterialConfig(
        name="ABS",
        youngs_modulus=2300.0,
        poissons_ratio=0.35,
        density=1.05e-9,
        yield_strength=40.0,
        ultimate_tensile_strength=48.0,
        is_ductile=True,
    ),
    "nylon": MaterialConfig(
        name="Nylon PA12",
        youngs_modulus=1600.0,
        poissons_ratio=0.39,
        density=1.01e-9,
        yield_strength=48.0,
        ultimate_tensile_strength=58.0,
        is_ductile=True,
    ),
    "aluminium_6061_t6": MaterialConfig(
        name="Aluminium 6061-T6",
        youngs_modulus=68900.0,
        poissons_ratio=0.33,
        density=2.70e-9,
        yield_strength=276.0,
        ultimate_tensile_strength=310.0,
        is_ductile=True,
    ),
    "steel_1045": MaterialConfig(
        name="Steel AISI 1045",
        youngs_modulus=200000.0,
        poissons_ratio=0.29,
        density=7.85e-9,
        yield_strength=530.0,
        ultimate_tensile_strength=625.0,
        is_ductile=True,
    ),
    "stainless_304": MaterialConfig(
        name="Stainless Steel 304",
        youngs_modulus=193000.0,
        poissons_ratio=0.29,
        density=7.90e-9,
        yield_strength=215.0,
        ultimate_tensile_strength=505.0,
        is_ductile=True,
    ),
    "titanium_ti6al4v": MaterialConfig(
        name="Titanium Ti-6Al-4V",
        youngs_modulus=113800.0,
        poissons_ratio=0.342,
        density=4.43e-9,
        yield_strength=880.0,
        ultimate_tensile_strength=950.0,
        is_ductile=True,
    ),
}

_ALIASES: Dict[str, str] = {
    "aluminum_6061_t6": "aluminium_6061_t6",
    "aluminum": "aluminium_6061_t6",
    "al6061": "aluminium_6061_t6",
    "al6061_t6": "aluminium_6061_t6",
    "steel": "steel_1045",
    "aisi_1045": "steel_1045",
    "stainless": "stainless_304",
    "ss304": "stainless_304",
    "ti6al4v": "titanium_ti6al4v",
    "titanium": "titanium_ti6al4v",
}


def get_material(key: str) -> MaterialConfig:
    """Retrieve material properties by canonical key or common alias."""
    norm = key.strip().lower().replace("-", "_").replace(" ", "_")
    target = _ALIASES.get(norm, norm)
    if target not in MATERIAL_LIBRARY:
        available = sorted(list(MATERIAL_LIBRARY.keys()) + list(_ALIASES.keys()))
        raise ValueError(
            f"Material '{key}' not found in library. Available: {available}. "
            "You can provide custom properties via 'material_override'."
        )
    return MATERIAL_LIBRARY[target]


def list_materials() -> Dict[str, MaterialConfig]:
    """Return all standard materials."""
    return dict(MATERIAL_LIBRARY)
