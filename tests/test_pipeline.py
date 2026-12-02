"""Tests for the complete automated FEA pipeline and placeholder adapter."""
from pathlib import Path
import pytest
from src.services.fea.pipeline import FEAPipeline
from src.services.fea.config import (
    AnalysisRequest,
    FixedRegion,
    FaceSelector,
    LoadConfig,
    LoadType,
    MeshSettings,
    OutputSettings,
    SafetyCriteria,
    FailureCriterion,
    TargetRegion,
)
from src.services.fea.models import (
    PlaceholderTopologyOptimizerAdapter,
    OptimizationRequest,
    SolverStatus,
    TopologyOptimizerAdapter,
)


def test_placeholder_topology_optimizer_adapter(tmp_path):
    """Verify placeholder adapter protocol compliance and passthrough behavior."""
    adapter = PlaceholderTopologyOptimizerAdapter()
    assert isinstance(adapter, TopologyOptimizerAdapter)

    opt_req = OptimizationRequest(
        input_cad_path=Path("examples/endcap/endcap.stl"),
        output_dir=tmp_path,
        volume_fraction=0.4,
    )
    result = adapter.optimize(opt_req)
    assert result.output_stl_path == Path("examples/endcap/endcap.stl")
    assert result.optimizer_name == "PlaceholderPassThrough"


def test_pipeline_end_to_end(tmp_path):
    """Verify end-to-end FEAPipeline execution from request to report artifacts."""
    endcap_path = Path("examples/endcap/endcap.stl")
    if not endcap_path.exists():
        pytest.skip(f"Endcap sample model not found at {endcap_path}")

    req = AnalysisRequest(
        job_id="pipeline_e2e_test",
        input_model_path=endcap_path,
        material="aluminium_6061_t6",
        mesh_settings=MeshSettings(
            target_element_size=4.0,  # Coarser for fast test
            min_element_size=2.0,
            max_element_size=6.0,
        ),
        boundary_conditions=[
            FixedRegion(selector=FaceSelector.BOTTOM_FACE)
        ],
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=300.0,
                direction=(0.0, 0.0, -1.0),
                target=TargetRegion(selector=FaceSelector.TOP_FACE),
            )
        ],
        safety_criteria=SafetyCriteria(
            required_safety_factor=1.5,
            failure_criterion=FailureCriterion.VON_MISES_YIELD,
        ),
        output_settings=OutputSettings(
            generate_report=True,
            generate_json=True,
            generate_visualization=False,  # Skip offscreen render for fast test
            save_mesh=True,
            save_solution=True,
        ),
        output_dir=tmp_path,
    )

    pipeline = FEAPipeline()
    res = pipeline.run(req)

    assert res.solver_status == SolverStatus.SUCCESS
    assert res.displacement.max_magnitude_mm > 0.0
    assert res.stress.max_von_mises_mpa > 0.0
    assert res.safety.factor_of_safety > 0.0

    # Verify generated artifacts
    job_dir = tmp_path / req.job_id
    assert (job_dir / "result.json").exists()
    assert (job_dir / "report.md").exists()
    assert (job_dir / "mesh.msh").exists()
    assert (job_dir / "result.vtk").exists()
