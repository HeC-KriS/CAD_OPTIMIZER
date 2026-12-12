"""Comprehensive Audit, Numerical Benchmark, and SfePy Integration Tests for pyMOTO."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
import trimesh.creation
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pymoto as pym
import src.agent as agent_mod
from src.config import AgentSettings, LLMConfig, TopologyOptimizationConfig, load_topology_config
from src.services.fea.config import (
    AnalysisRequest,
    BoundaryConditionsConfig,
    FaceSelector,
    FailureCriterion,
    FixedRegion,
    LoadConfig,
    LoadType,
    MeshSettings,
    OutputSettings,
    SafetyCriteria,
    TargetRegion,
)
from src.services.fea.models import OptimizationRequest, SolverStatus, TopologyOptimizerAdapter
from src.services.fea.pipeline import FEAPipeline
from src.think_middleware import determine_next_pipeline_call, sanitize_ai_message
from src.tools.pymoto_optimizer import PyMOTOAdapter, run_pymoto_topology_optimization
from src.tools.topology_engine import (
    ActiveDomainFilter,
    ActiveToDomainEmbedding,
    DomainSliceToActive,
    HeavisideProjection,
    RAMPInterpolation,
    SIMPInterpolation,
    TopologyOptimizationEngine,
    VonMisesRelaxedStress,
    element_array_to_3d,
    reconstruct_density_to_stl,
    select_face_nodes,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_element_indexing_fortran_order():
    """Verifies element_array_to_3d matches pyMOTO's (k * nely + j) * nelx + i numbering."""
    dom = pym.VoxelDomain(6, 4, 3, unitx=2.0, unity=2.0, unitz=2.0)
    vals = np.arange(dom.nel, dtype=float)
    arr3d = element_array_to_3d(vals, dom)
    assert arr3d.shape == (6, 4, 3)
    for i in range(6):
        for j in range(4):
            for k in range(3):
                assert arr3d[i, j, k] == vals[dom.get_elemnumber(i, j, k)]


def test_finite_difference_all_modules_and_stress():
    """Validates analytical vs numerical finite-difference sensitivities across all custom modules."""
    # 1. ActiveDomainFilter exact volume + FD
    dom = pym.VoxelDomain(4, 3, 2, unitx=2.0, unity=2.0, unitz=2.0)
    active = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22])
    filt = ActiveDomainFilter(dom, radius_elems=1.5, active_indices=active)
    x_val = np.linspace(0.2, 0.8, len(active))
    s_x = pym.Signal("x_act", state=x_val)
    s_rho = filt(s_x)
    pym.finite_difference(s_x, s_rho, function=pym.Network(filt), dx=1e-7, tol=1e-4, verbose=False)

    # Uniform active volume exact preservation
    assert abs(float(np.mean(filt(np.full(len(active), 0.35)))) - 0.35) < 1e-12

    # 2. SIMP, RAMP, Heaviside, Embedding/Slice
    for mod, xs in [
        (SIMPInterpolation(p=3.0), np.array([0.1, 0.35, 0.65, 0.9])),
        (RAMPInterpolation(q=4.0), np.array([0.1, 0.35, 0.65, 0.9])),
        (HeavisideProjection(beta=3.0, eta=0.5), np.array([0.15, 0.4, 0.6, 0.85])),
    ]:
        sx = pym.Signal("x", state=xs)
        sy = mod(sx)
        pym.finite_difference(sx, sy, function=pym.Network(mod), dx=1e-7, tol=1e-4, verbose=False)

    # 3. VonMisesRelaxedStress + PNorm against full Cauchy stress & density
    s_rho_v = pym.Signal("rho", state=np.full(dom.nel, 0.5))
    s_sig = pym.Signal("sig", state=np.random.RandomState(7).randn(6, dom.nel) * 80.0)
    vm = VonMisesRelaxedStress(np.arange(dom.nel), q_relax=0.5)
    pnorm = pym.PNorm(p=6.0)
    s_pn = pnorm(vm(s_sig, s_rho_v))
    pym.finite_difference([s_sig, s_rho_v], s_pn, function=pym.Network(vm, pnorm), dx=1e-6, tol=1e-3, verbose=False)


def test_cantilever_benchmark_solvers_and_reproducibility(tmp_path):
    """Benchmarks SIMP+MMA, SIMP+OC, SIMP+GCMMA, and RAMP+MMA on a 60x20x20 cantilever beam."""
    beam_stl = tmp_path / "cantilever.stl"
    beam = trimesh.creation.box(extents=[60.0, 20.0, 20.0])
    beam.apply_translation([30.0, 10.0, 10.0])
    beam.export(str(beam_stl))

    for opt_name, mat_model, use_cont in [
        ("MMA", "SIMP", True),
        ("OC", "SIMP", False),
        ("GCMMA", "SIMP", False),
        ("MMA", "RAMP", False),
    ]:
        cfg = TopologyOptimizationConfig(
            formulation="compliance",
            material_model=mat_model,
            optimizer=opt_name,
            voxel_size=5.0,
            filter_radius=7.5,
            target_volfrac=0.40,
            applied_load_n=1000.0,
            load_direction=[0.0, 0.0, -1.0],
            load_target_face="cantilever_tip",
            fixed_support_face="left_face",
            max_solver_iterations=25,
            use_continuation=use_cont,
            continuation_steps=3 if use_cont else 1,
        )
        out_dir = tmp_path / f"{mat_model}_{opt_name}"
        res = TopologyOptimizationEngine(cfg).solve(cad_path=str(beam_stl), output_dir=str(out_dir))

        assert res["status"] == "success"
        assert res["volume_error"] <= 0.015, f"{mat_model}+{opt_name} exceeded volume tolerance: {res['volume_error']}"
        assert res["iterations_run"] <= 25
        assert res["termination_reason"] in ("CONVERGED_TOLERANCE", "MAX_ITERATIONS_REACHED")

        rho = np.load(res["density_npy_path"])
        assert float(rho.min()) >= 0.0 and float(rho.max()) <= 1.0 + 1e-8

        hist = json.loads(Path(res["history_file"]).read_text(encoding="utf-8"))["history"]
        assert len(hist) >= 5
        if not use_cont:
            assert hist[-1]["compliance"] < hist[0]["compliance"], f"{mat_model}+{opt_name} did not reduce compliance!"

        assert res["mesh_metrics"]["is_watertight"] is True
        dims = res["mesh_metrics"]["bounds"]["dimensions_mm"]
        # Ensure beam spans near full [60, 20, 20] envelope (not collapsed to small island)
        assert dims[0] >= 45.0 and dims[1] >= 15.0 and dims[2] >= 15.0

    # Reproducibility check for identical inputs/settings
    cfg_rep = TopologyOptimizationConfig(
        formulation="compliance", material_model="SIMP", optimizer="MMA",
        voxel_size=5.0, filter_radius=7.5, target_volfrac=0.40,
        load_target_face="cantilever_tip", fixed_support_face="left_face",
        max_solver_iterations=15, use_continuation=False,
    )
    r1 = TopologyOptimizationEngine(cfg_rep).solve(cad_path=str(beam_stl), output_dir=str(tmp_path / "rep1"))
    r2 = TopologyOptimizationEngine(cfg_rep).solve(cad_path=str(beam_stl), output_dir=str(tmp_path / "rep2"))
    assert abs(r1["final_compliance"] - r2["final_compliance"]) < 1e-6
    assert np.allclose(np.load(r1["density_npy_path"]), np.load(r2["density_npy_path"]), atol=1e-7)


def test_mbb_standard_filter_heaviside_thermal_and_stress(tmp_path):
    """Tests MBB beam, standard filter branch, Heaviside projection, Poisson thermal, and stress constraint."""
    box_stl = tmp_path / "block.stl"
    box = trimesh.creation.box(extents=[60.0, 20.0, 20.0])
    box.apply_translation([30.0, 10.0, 10.0])
    box.export(str(box_stl))

    configs = [
        ("mbb", dict(formulation="compliance", optimizer="OC", fixed_support_face="mbb_symmetry", load_target_face="mbb_load", target_volfrac=0.45, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=15, use_continuation=False)),
        ("std_filter", dict(formulation="compliance", optimizer="MMA", filter_type="standard", fixed_support_face="left_face", load_target_face="cantilever_tip", target_volfrac=0.40, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=12, use_continuation=False)),
        ("heaviside", dict(formulation="compliance", optimizer="MMA", filter_type="heaviside", fixed_support_face="left_face", load_target_face="cantilever_tip", target_volfrac=0.40, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=15, use_continuation=True, continuation_steps=2)),
        ("overhang", dict(formulation="compliance", optimizer="MMA", filter_type="overhang", fixed_support_face="bottom_face", load_target_face="top_face", target_volfrac=0.45, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=12, use_continuation=False)),
        ("stress", dict(formulation="stress_constrained", optimizer="MMA", fixed_support_face="left_face", load_target_face="cantilever_tip", target_volfrac=0.40, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=15, use_continuation=False)),
        ("thermal", dict(formulation="thermal_compliance", optimizer="OC", fixed_support_face="bottom_face", load_target_face="top_face", target_volfrac=0.35, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=15, use_continuation=False)),
        ("multiload", dict(formulation="multi_load", optimizer="MMA", fixed_support_face="left_face", load_target_face="cantilever_tip", target_volfrac=0.45, voxel_size=5.0, filter_radius=7.5, max_solver_iterations=15, use_continuation=False)),
    ]
    for label, kw in configs:
        cfg = TopologyOptimizationConfig(**kw)
        res = TopologyOptimizationEngine(cfg).solve(cad_path=str(box_stl), output_dir=str(tmp_path / label))
        assert res["status"] == "success", f"Failed on {label}: {res}"
        assert res["volume_error"] <= 0.025, f"Volume error too high on {label}: {res['volume_error']}"
        assert Path(res["optimized_stl_path"]).exists()


def test_reconstruct_coordinate_alignment(tmp_path):
    """Verifies reconstructed STL bounding box aligns directly with domain [origin, origin+nel*h]."""
    grid = np.ones((8, 6, 4), dtype=float)
    origin = np.array([10.0, -5.0, 2.0])
    h = 2.0
    out_stl = tmp_path / "aligned.stl"
    mesh, metrics = reconstruct_density_to_stl(grid, origin=origin, voxel_size=h, threshold=0.5, output_stl_path=str(out_stl))
    assert metrics["is_watertight"] is True
    # Exact match to [10..26, -5..7, 2..10]
    np.testing.assert_allclose(mesh.bounds[0], origin, atol=0.1)
    np.testing.assert_allclose(mesh.bounds[1], origin + np.array([8, 6, 4]) * h, atol=0.1)


def test_pymoto_adapter_and_independent_sfepy_fea_validation(tmp_path):
    """Validates PyMOTOAdapter + independent SfePy FEAPipeline execution on examples/endcap/endcap.stl."""
    endcap = Path("examples/endcap/endcap.stl")
    if not endcap.exists():
        pytest.skip("examples/endcap/endcap.stl not found")

    orig_hash = _sha256(endcap)

    adapter = PyMOTOAdapter(
        TopologyOptimizationConfig(
            voxel_size=2.5,
            filter_radius=3.75,
            max_solver_iterations=20,
            use_continuation=True,
            continuation_steps=3,
        )
    )
    assert isinstance(adapter, TopologyOptimizerAdapter)

    opt_dir = tmp_path / "pymoto_out"
    opt_model = adapter.optimize(
        OptimizationRequest(
            input_cad_path=endcap,
            output_dir=opt_dir,
            volume_fraction=0.45,
            max_iterations=20,
            material_name="aluminium_6061_t6",
        )
    )

    assert _sha256(endcap) == orig_hash, "Original CAD file was modified!"
    assert opt_model.output_stl_path.exists()
    assert opt_model.output_stl_path.resolve() != endcap.resolve()
    assert abs(opt_model.volume_fraction_achieved - 0.45) <= 0.02

    # Pass ONLY the optimized STL independently to SfePy FEAPipeline
    fea_pipeline = FEAPipeline()
    req = AnalysisRequest(
        job_id="verify_opt_endcap",
        input_model_path=opt_model.output_stl_path,
        material="aluminium_6061_t6",
        mesh_settings=MeshSettings(target_element_size=3.0, min_element_size=1.5, max_element_size=5.0),
        boundary_conditions=BoundaryConditionsConfig(
            fixed_regions=[FixedRegion(selector=FaceSelector.BOTTOM_FACE)]
        ),
        loads=[
            LoadConfig(
                type=LoadType.FORCE,
                magnitude=500.0,
                direction=[0.0, 0.0, -1.0],
                target=TargetRegion(selector=FaceSelector.TOP_FACE),
            )
        ],
        safety_criteria=SafetyCriteria(required_safety_factor=1.5, failure_criterion=FailureCriterion.VON_MISES_YIELD),
        output_settings=OutputSettings(generate_report=True, generate_json=True, generate_visualization=False, save_mesh=True, save_solution=True),
        output_dir=tmp_path / "fea_out",
    )
    fea_res = fea_pipeline.run(req)

    assert fea_res.solver_status == SolverStatus.SUCCESS
    assert fea_res.stress.max_von_mises_mpa > 0.0
    assert fea_res.safety.factor_of_safety > 0.0
    assert Path(fea_res.input_model_path).resolve() == opt_model.output_stl_path.resolve()


def test_agent_closed_loop_routes_optimized_stl_to_fea_and_terminates(monkeypatch, tmp_path):
    """Verifies end-to-end ReAct pipeline passes pyMOTO optimized STL to SfePy FEA and terminates cleanly."""
    endcap = Path("examples/endcap/endcap.stl")
    if not endcap.exists():
        pytest.skip("examples/endcap/endcap.stl not found")

    orig_hash = _sha256(endcap)

    class _SimPyMOTOAgent(BaseChatModel):
        bound_tools: list = []

        @property
        def _llm_type(self) -> str:
            return "sim-pymoto-agent"

        def bind_tools(self, tools, **kwargs):
            return _SimPyMOTOAgent(bound_tools=list(tools))

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            tool_names = [m.name for m in tool_msgs]
            if "load_cad_model" not in tool_names:
                raw = '```json\n{"name": "load_cad_model", "arguments": {"filepath": "examples/endcap/endcap.stl"}}\n```'
            elif "run_pymoto_topology_optimization" not in tool_names:
                raw = '```json\n{"name": "run_pymoto_topology_optimization", "arguments": {"cad_path": "examples/endcap/endcap.stl", "volume_fraction": 0.45, "voxel_size": 3.0, "mma_iterations": 12, "iteration": 1}}\n```'
            elif "run_fea_analysis" not in tool_names:
                opt_payload = json.loads(tool_msgs[-1].content)
                opt_stl = opt_payload["optimized_stl_path"]
                raw = f'```json\n{{"name": "run_fea_analysis", "arguments": {{"model_filepath": "{opt_stl}", "material": "aluminium_6061_t6", "load_magnitude_n": 500, "load_direction": [0, 0, -1], "load_target_face": "top_face", "fixed_support_face": "bottom_face", "target_fos": 1.5, "iteration": 1}}}}\n```'
            elif "auto_orient_stl" not in tool_names:
                opt_msg = next(m for m in tool_msgs if m.name == "run_pymoto_topology_optimization")
                opt_stl = json.loads(opt_msg.content)["optimized_stl_path"]
                raw = f'```json\n{{"name": "auto_orient_stl", "arguments": {{"stl_filepath": "{opt_stl}"}}}}\n```'
            elif "slice_stl_to_gcode" not in tool_names:
                ori_msg = next(m for m in tool_msgs if m.name == "auto_orient_stl")
                ori_stl = json.loads(ori_msg.content)["output_filepath"]
                raw = f'```json\n{{"name": "slice_stl_to_gcode", "arguments": {{"stl_filepath": "{ori_stl}"}}}}\n```'
            else:
                raw = "Pipeline complete."

            msg = sanitize_ai_message(AIMessage(content=raw), messages=messages)
            return ChatResult(generations=[ChatGeneration(message=msg)])

    monkeypatch.setattr(agent_mod, "get_llm", lambda cfg: _SimPyMOTOAgent())

    query = (
        "Target CAD model file: 'examples/endcap/endcap.stl'. "
        "Apply 500 N downward force on top_face, fix bottom_face, "
        "material aluminium_6061_t6, target FoS 1.5."
    )
    settings = AgentSettings(llm=LLMConfig(model="qwen2.5-coder:7b", max_retries=1))
    state = asyncio.run(agent_mod.run_agent(settings, query))

    assert _sha256(endcap) == orig_hash
    assert state["completed"] is True
    assert len(state["iterations"]) == 1
    opt_out = state["iterations"][0]["ntop"]["output"]
    fea_out = state["iterations"][0]["fea"]["output"]
    assert Path(opt_out["optimized_stl_path"]).resolve() != endcap.resolve()
    assert Path(fea_out["model_evaluated"]).resolve() == Path(opt_out["optimized_stl_path"]).resolve()
    assert Path(state["slicing"]["output"]["output_gcode_path"]).exists()


def test_all_five_configs_validate():
    for name in (
        "configs/structural_simp.json",
        "configs/structural_multiload.json",
        "configs/stress_constrained.json",
        "configs/thermal_optimization.json",
        "configs/manufacturing_aware.json",
    ):
        cfg = load_topology_config(name)
        assert isinstance(cfg, TopologyOptimizationConfig)
