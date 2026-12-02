"""Tests for SfePy linear static FEA solver execution."""
from pathlib import Path
import pytest
import numpy as np
from src.services.fea.solver import SfePySolverRunner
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
from src.services.fea.models import SolverStatus


def test_sfepy_cantilever_solve(tmp_path):
    """Verify SfePy successfully solves a 3D cantilever beam problem."""
    # 20 x 5 x 5 mm beam
    mesh = create_synthetic_box_mesh(dimensions=(20.0, 5.0, 5.0), num_subdivisions=(4, 2, 2))

    req = AnalysisRequest(
        job_id="cantilever_solve",
        input_model_path=Path("dummy.stl"),
        material="steel_1045",
        # Fixed at left face (lowest x)
        boundary_conditions=[FixedRegion(selector=FaceSelector.LEFT_FACE)],
        # Downward load at right face (highest x)
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=100.0,
                direction=(0.0, 0.0, -1.0),
                target=TargetRegion(selector=FaceSelector.RIGHT_FACE),
            )
        ],
    )

    builder = SfePyProblemBuilder(req, mesh)
    problem, _ = builder.build(output_dir=tmp_path)

    runner = SfePySolverRunner()
    result = runner.solve(problem)

    assert result.status == SolverStatus.SUCCESS
    assert result.elapsed_seconds > 0.0
    u = result.variables.create_output()["u"].data
    assert u is not None
    assert u.shape[1] == 3  # (N_nodes, 3)
    # Displacement at root should be zero, tip non-zero in -Z direction
    max_disp = np.max(np.linalg.norm(u, axis=1))
    assert max_disp > 0.0
    assert np.min(u[:, 2]) < 0.0
