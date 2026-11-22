"""Tests for Factor of Safety (FOS) evaluation and safety status logic."""
import pytest
from src.services.fea.safety import SafetyCalculator
from src.services.fea.config import (
    SafetyCriteria,
    FailureCriterion,
)
from src.services.fea.models import StressResult, SafetyStatus
from src.services.fea.materials import get_material


def test_safety_pass_condition():
    """Verify PASS when FOS exceeds required factor and stress concentration is modest."""
    material = get_material("aluminium_6061_t6")  # Sy = 276 MPa
    criteria = SafetyCriteria(
        required_safety_factor=1.5,
        failure_criterion=FailureCriterion.VON_MISES_YIELD,
        warn_if_stress_concentration_ratio_exceeds=5.0,
    )
    # Max von Mises = 100 MPa -> FOS = 276 / 100 = 2.76 >= 1.5
    # Avg von Mises = 50 MPa -> Concentration = 2.0 <= 5.0
    stress_res = StressResult(
        max_von_mises_mpa=100.0,
        min_von_mises_mpa=10.0,
        avg_von_mises_mpa=50.0,
        max_location_mm=(0.0, 0.0, 0.0),
        max_principal_stress_mpa=100.0,
        min_principal_stress_mpa=-20.0,
    )

    calculator = SafetyCalculator(criteria, material)
    safety = calculator.calculate(stress_res, solver_succeeded=True)

    assert safety.status == SafetyStatus.PASS
    assert abs(safety.factor_of_safety - 2.76) < 0.01
    assert safety.margin > 0.0


def test_safety_fail_condition():
    """Verify FAIL when stress exceeds allowable yield strength."""
    material = get_material("aluminium_6061_t6")  # Sy = 276 MPa
    criteria = SafetyCriteria(
        required_safety_factor=1.5,
        failure_criterion=FailureCriterion.VON_MISES_YIELD,
    )
    # Max von Mises = 250 MPa -> FOS = 276 / 250 = 1.104 < 1.5 -> FAIL
    stress_res = StressResult(
        max_von_mises_mpa=250.0,
        min_von_mises_mpa=10.0,
        avg_von_mises_mpa=100.0,
        max_location_mm=(0.0, 0.0, 0.0),
        max_principal_stress_mpa=250.0,
        min_principal_stress_mpa=-10.0,
    )

    calculator = SafetyCalculator(criteria, material)
    safety = calculator.calculate(stress_res, solver_succeeded=True)

    assert safety.status == SafetyStatus.FAIL
    assert safety.factor_of_safety < 1.5


def test_safety_warning_high_concentration():
    """Verify WARNING when FOS is adequate but stress concentration ratio exceeds threshold."""
    material = get_material("aluminium_6061_t6")  # Sy = 276 MPa
    criteria = SafetyCriteria(
        required_safety_factor=1.5,
        warn_if_stress_concentration_ratio_exceeds=4.0,
    )
    # Max = 150 MPa -> FOS = 276 / 150 = 1.84 >= 1.5
    # Avg = 15 MPa -> Concentration = 150 / 15 = 10.0 > 4.0 -> WARNING
    stress_res = StressResult(
        max_von_mises_mpa=150.0,
        min_von_mises_mpa=5.0,
        avg_von_mises_mpa=15.0,
        max_location_mm=(0.0, 0.0, 0.0),
        max_principal_stress_mpa=150.0,
        min_principal_stress_mpa=-5.0,
    )

    calculator = SafetyCalculator(criteria, material)
    safety = calculator.calculate(stress_res, solver_succeeded=True)

    assert safety.status == SafetyStatus.WARNING
    assert safety.stress_concentration_ratio == 10.0
