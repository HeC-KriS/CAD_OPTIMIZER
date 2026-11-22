"""Tests for SfePy problem formulation and Hooke's elasticity tensor."""
from pathlib import Path
import pytest
import numpy as np
from sfepy.mechanics.matcoefs import stiffness_from_youngpoisson
from src.services.fea.sfepy_problem_builder import SfePyProblemBuilder
from src.services.fea.config import (
    AnalysisRequest,
    FixedRegion,
    FaceSelector,
    LoadConfig,
    LoadType,
    TargetRegion,
)
from src.services.fea.meshing import create_synthetic_box_mesh


def test_hooke_stiffness_matrix():
    """Verify 3D isotropic elasticity matrix D in Voigt notation."""
    E = 68900.0  # Al6061-T6
    nu = 0.33
    D = stiffness_from_youngpoisson(dim=3, young=E, poisson=nu)

    assert D.shape == (6, 6)
    # Check symmetry
    np.testing.assert_allclose(D, D.T, rtol=1e-5)
    # Lamé parameters
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    assert abs(D[0, 0] - (lam + 2.0 * mu)) < 1.0
    assert abs(D[0, 1] - lam) < 1.0
    assert abs(D[3, 3] - mu) < 1.0


def test_problem_builder_instance(tmp_path):
    """Verify SfePyProblemBuilder generates a valid SfePy Problem and script."""
    mesh = create_synthetic_box_mesh(dimensions=(20.0, 10.0, 10.0), num_subdivisions=(2, 2, 2))
    req = AnalysisRequest(
        job_id="test_builder",
        input_model_path=Path("dummy.stl"),
        material="aluminium_6061_t6",
        boundary_conditions=[FixedRegion(selector=FaceSelector.BOTTOM_FACE)],
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=500.0,
                target=TargetRegion(selector=FaceSelector.TOP_FACE),
            )
        ],
    )

    builder = SfePyProblemBuilder(req, mesh)
    problem, conf_dict = builder.build(output_dir=tmp_path)

    assert problem is not None
    assert "regions" in conf_dict
    assert "Omega" in conf_dict["regions"]
    assert "ebcs" in conf_dict
    assert "equations" in conf_dict
    assert (tmp_path / "sfepy_problem.py").exists()
