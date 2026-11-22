"""Tests for load conversion, surface area calculation, and natural language parser."""
import pytest
from src.services.fea.loads import (
    convert_force_to_newtons,
    convert_pressure_to_mpa,
    compute_surface_area,
    build_load_definitions,
    parse_natural_language_intent,
)
from src.services.fea.config import (
    LoadConfig,
    LoadType,
    TargetRegion,
    FaceSelector,
)
from src.services.fea.meshing import create_synthetic_box_mesh


def test_force_unit_conversions():
    """Verify force units convert correctly to Newtons."""
    assert convert_force_to_newtons(1.0, "N") == 1.0
    assert convert_force_to_newtons(2.5, "kN") == 2500.0
    assert abs(convert_force_to_newtons(10.0, "lbf") - 44.4822) < 0.01


def test_pressure_unit_conversions():
    """Verify pressure units convert correctly to MPa (N/mm^2)."""
    assert convert_pressure_to_mpa(10.0, "MPa") == 10.0
    assert convert_pressure_to_mpa(1.0e6, "Pa") == 1.0
    assert convert_pressure_to_mpa(10.0, "bar") == 1.0
    assert abs(convert_pressure_to_mpa(100.0, "psi") - 0.689476) < 0.001


def test_surface_area_computation():
    """Verify surface area calculation for a face on synthetic box mesh."""
    mesh = create_synthetic_box_mesh(dimensions=(20.0, 10.0, 10.0), num_subdivisions=(2, 2, 2))
    # Top face nodes have z=10.0
    top_nodes = [i for i, pt in enumerate(mesh.nodes) if pt[2] >= 9.99]
    area = compute_surface_area(mesh, top_nodes)
    # Expected area of 20 x 10 face is 200 mm^2
    assert 180.0 <= area <= 220.0


def test_build_load_definitions():
    """Verify build_load_definitions creates materials, regions, and equation terms for SfePy."""
    mesh = create_synthetic_box_mesh(dimensions=(20.0, 10.0, 10.0), num_subdivisions=(2, 2, 2))
    load = LoadConfig(
        type=LoadType.FORCE,
        magnitude=500.0,
        unit="N",
        direction=(0.0, 0.0, -1.0),
        target=TargetRegion(selector=FaceSelector.TOP_FACE),
    )

    load_mats, load_regs, eq_terms = build_load_definitions([load], mesh)
    assert len(load_mats) == 1
    assert len(load_regs) == 1
    assert len(eq_terms) == 1
    assert "dw_surface_ltr" in eq_terms[0]


def test_parse_natural_language_intent():
    """Verify natural language prompt parsing into structured dictionary."""
    prompt = "Apply 500 N downward on the top face. Fix the bottom face. Material aluminium 6061-t6. FOS 1.5."
    parsed = parse_natural_language_intent(prompt)

    assert "boundary_conditions" in parsed
    assert "loads" in parsed
    assert parsed["material"] == "aluminium_6061_t6"
    assert parsed["boundary_conditions"]["fixed_regions"][0]["selector"] == "bottom_face"
    assert parsed["loads"][0]["magnitude"] == 500.0
    assert parsed["loads"][0]["unit"] == "N"
    assert parsed["loads"][0]["direction"] == [0.0, 0.0, -1.0]
