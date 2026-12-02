"""Tests for engineering materials library."""
import pytest
from src.services.fea.materials import (
    MATERIAL_LIBRARY,
    get_material,
    list_materials,
)
from src.services.fea.config import MaterialConfig


def test_standard_materials_present():
    """Verify standard engineering materials exist in the library."""
    required = [
        "pla",
        "petg",
        "abs",
        "nylon",
        "aluminium_6061_t6",
        "steel_1045",
        "stainless_304",
        "titanium_ti6al4v",
    ]
    materials = list_materials()
    for mat_key in required:
        assert mat_key in materials, f"Missing required material: {mat_key}"


def test_material_units_consistency():
    """Verify units are in mm-N-MPa-tonne: E in MPa, density in tonne/mm^3."""
    al = get_material("aluminium_6061_t6")
    assert 60000.0 <= al.youngs_modulus <= 80000.0  # MPa
    assert 0.3 <= al.poissons_ratio <= 0.35
    assert 2.0e-9 <= al.density <= 3.5e-9  # tonne/mm^3
    assert al.yield_strength == 276.0  # MPa
    assert al.ultimate_tensile_strength == 310.0  # MPa


def test_case_insensitive_lookup_and_aliases():
    """Verify material lookup is flexible with case and aliases."""
    mat1 = get_material("aluminium 6061-t6")
    mat2 = get_material("ALUMINIUM 6061-T6")
    mat3 = get_material("aluminum")
    mat4 = get_material("steel")
    assert mat1.name == "Aluminium 6061-T6"
    assert mat2.name == "Aluminium 6061-T6"
    assert mat3.name == "Aluminium 6061-T6"
    assert mat4.name == "Steel AISI 1045"


def test_unknown_material_raises_error():
    """Requesting an unknown material should raise a descriptive ValueError."""
    with pytest.raises(ValueError, match="not found"):
        get_material("Kryptonite-999")


def test_custom_material_override():
    """User should be able to instantiate a custom material."""
    custom = MaterialConfig(
        name="Custom Polymer",
        youngs_modulus=3200.0,
        poissons_ratio=0.38,
        density=1.25e-9,
        yield_strength=65.0,
        ultimate_tensile_strength=75.0,
    )
    assert custom.youngs_modulus == 3200.0
    assert custom.name == "Custom Polymer"
