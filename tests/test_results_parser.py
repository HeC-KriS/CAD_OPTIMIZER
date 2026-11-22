"""Tests for FEA results extraction, stress evaluation, and VTK export."""
from pathlib import Path
import pytest
import numpy as np
from sfepy.mechanics.tensors import get_von_mises_stress
from src.services.fea.results_parser import SfePyResultExtractor
from src.services.fea.solver import SfePySolverRunner
from src.services.fea.sfepy_problem_builder import SfePyProblemBuilder
from src.services.fea.meshing import create_synthetic_box_mesh
from src.services.fea.config import (
    AnalysisRequest,
    FixedRegion,
    FaceSelector,
    LoadConfig,
    LoadType,
    TargetRegion,
)


def test_von_mises_calculation():
    """Verify von Mises stress evaluation from Cauchy stress tensor components."""
    # Uniaxial stress: s11 = 100 MPa, others = 0 -> von Mises = 100 MPa
    stress_uniaxial = np.array([[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    vm = get_von_mises_stress(stress_uniaxial)
    assert abs(float(vm[0, 0]) - 100.0) < 1e-4

    # Pure shear: s12 = 50 MPa, others = 0 -> von Mises = sqrt(3)*50 = 86.6025 MPa
    # In SfePy Voigt notation [s11, s22, s33, s12, s13, s23]: s12 is index 3
    stress_shear = np.array([[0.0, 0.0, 0.0, 50.0, 0.0, 0.0]])
    vm_shear = get_von_mises_stress(stress_shear)
    assert abs(float(vm_shear[0, 0]) - 86.6025) < 0.01


def test_extract_results_and_vtk(tmp_path):
    """Verify result extraction pipeline and result.vtk export."""
    mesh = create_synthetic_box_mesh(dimensions=(20.0, 5.0, 5.0), num_subdivisions=(3, 2, 2))
    req = AnalysisRequest(
        job_id="test_parser",
        input_model_path=Path("dummy.stl"),
        material="aluminium_6061_t6",
        boundary_conditions=[FixedRegion(selector=FaceSelector.LEFT_FACE)],
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=200.0,
                direction=(0.0, 0.0, -1.0),
                target=TargetRegion(selector=FaceSelector.RIGHT_FACE),
            )
        ],
    )

    builder = SfePyProblemBuilder(req, mesh)
    problem, _ = builder.build(output_dir=tmp_path)

    runner = SfePySolverRunner()
    solve_res = runner.solve(problem)

    extractor = SfePyResultExtractor()
    parsed = extractor.extract(problem, solve_res.variables, mesh, output_dir=tmp_path)

    assert parsed.displacement.max_magnitude_mm > 0.0
    assert parsed.stress.max_von_mises_mpa > 0.0
    assert parsed.stress.avg_von_mises_mpa > 0.0
    assert parsed.strain_energy_j is not None
    assert (tmp_path / "result.vtk").exists()
