"""Tests for FEA configuration schema and validation."""
from pathlib import Path
import pytest
from pydantic import ValidationError
from src.services.fea.config import (
    AnalysisRequest,
    MaterialConfig,
    LoadConfig,
    FixedRegion,
    TargetRegion,
    FaceSelector,
    MeshSettings,
    SolverSettings,
    SafetyCriteria,
    OutputSettings,
    LoadType,
    FailureCriterion,
)
from src.services.fea.materials import get_material


def test_valid_analysis_request():
    """Verify standard AnalysisRequest instantiates correctly."""
    req = AnalysisRequest(
        job_id="test_job_001",
        input_model_path=Path("examples/endcap/endcap.stl"),
        material="aluminium_6061_t6",
        boundary_conditions=[
            FixedRegion(selector=FaceSelector.BOTTOM_FACE)
        ],
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=500.0,
                unit="N",
                direction=(0.0, 0.0, -1.0),
                target=TargetRegion(selector=FaceSelector.TOP_FACE),
            )
        ],
        safety_criteria=SafetyCriteria(
            required_safety_factor=1.5,
            failure_criterion=FailureCriterion.VON_MISES_YIELD,
        ),
    )
    assert req.job_id == "test_job_001"
    assert req.material == "aluminium_6061_t6"
    assert len(req.loads) == 1
    assert req.loads[0].magnitude == 500.0
    assert req.loads[0].direction == (0.0, 0.0, -1.0)


def test_zero_force_magnitude_rejected():
    """Load with 0 magnitude must fail validation."""
    with pytest.raises(ValidationError):
        LoadConfig(
            type=LoadType.FORCE,
            magnitude=0.0,
            target=TargetRegion(selector=FaceSelector.TOP_FACE),
        )


def test_invalid_poisson_ratio():
    """Poisson ratio >= 0.5 must be rejected."""
    with pytest.raises(ValidationError):
        MaterialConfig(
            name="InvalidMat",
            youngs_modulus=10000.0,
            poissons_ratio=0.55,  # Invalid: >= 0.5
            density=2.7e-9,
            yield_strength=100.0,
            ultimate_tensile_strength=150.0,
        )


def test_invalid_target_element_size():
    """Target element size <= 0 must fail validation."""
    with pytest.raises(ValidationError):
        MeshSettings(target_element_size=0.0)


def test_config_json_roundtrip(tmp_path):
    """Verify serialization to and from JSON file."""
    req = AnalysisRequest(
        job_id="json_roundtrip",
        input_model_path=Path("dummy.stl"),
        material="steel_1045",
        boundary_conditions=[FixedRegion(selector=FaceSelector.BOTTOM_FACE)],
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=1000.0,
                target=TargetRegion(selector=FaceSelector.TOP_FACE),
            )
        ],
    )
    json_path = tmp_path / "req.json"
    json_path.write_text(req.model_dump_json(indent=2))

    loaded = AnalysisRequest.model_validate_json(json_path.read_text())
    assert loaded.job_id == req.job_id
    assert loaded.material == "steel_1045"
    assert loaded.loads[0].magnitude == 1000.0
