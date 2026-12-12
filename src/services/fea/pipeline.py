"""High-level SfePy FEA Pipeline Orchestrator."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config import AnalysisRequest
from .geometry import load_and_validate_geometry
from .materials import get_material
from .meshing import generate_tetrahedral_mesh
from .models import FEAResult, SolverStatus
from .report import generate_reports
from .results_parser import SfePyResultExtractor
from .safety import SafetyCalculator
from .sfepy_problem_builder import SfePyProblemBuilder
from .solver import SfePySolverRunner

logger = logging.getLogger(__name__)


def compute_fea_file_sha256(path: Path) -> Optional[str]:
    """Computes deterministic SHA-256 hash of input STL/CAD geometry file."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_fea_config_fingerprint(
    request: AnalysisRequest,
    geometry_sha256: Optional[str] = None,
) -> str:
    """Computes deterministic SHA-256 fingerprint of FEA geometry hash + full solver/BC/mesh/material config."""
    payload: Dict[str, Any] = {
        "geometry_sha256": geometry_sha256 or compute_fea_file_sha256(request.input_model_path),
        "material": request.material,
        "material_override": request.material_override.model_dump() if request.material_override else None,
        "analysis_type": request.analysis_type.value,
        "boundary_conditions": request.boundary_conditions.model_dump(),
        "loads": [ld.model_dump() for ld in request.loads],
        "mesh_settings": request.mesh_settings.model_dump(),
        "solver_settings": request.solver_settings.model_dump(),
        "safety_criteria": request.safety_criteria.model_dump(),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FEAPipeline:
    """Orchestrates the automated end-to-end FEA pipeline using SfePy."""

    def __init__(self) -> None:
        self.solver_runner = SfePySolverRunner()
        self.result_extractor = SfePyResultExtractor()

    def run(self, request: AnalysisRequest) -> FEAResult:
        """Execute all pipeline stages for the given AnalysisRequest.

        Args:
            request: Validated AnalysisRequest specification.

        Returns:
            FEAResult containing all mesh stats, displacements, stresses, FOS, and file paths.
        """
        t0 = time.time()

        # Material resolution
        if request.material_override:
            mat = request.material_override
        else:
            mat = get_material(request.material)

        job_dir = Path(request.output_dir) / request.job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        geom_sha = compute_fea_file_sha256(request.input_model_path)
        cfg_fp = compute_fea_config_fingerprint(request, geometry_sha256=geom_sha)
        res = FEAResult(
            job_id=request.job_id,
            input_model_path=str(request.input_model_path),
            geometry_sha256=geom_sha,
            config_fingerprint=cfg_fp,
            material_name=mat.name,
            analysis_type=request.analysis_type.value,
        )

        # -------------------------------------------------------------------
        # Stage 1: Geometry Loading & Validation
        # -------------------------------------------------------------------
        logger.info("[Stage 1/7] Ingesting and validating geometry: %s", request.input_model_path)
        try:
            trimesh_geom, geom_val = load_and_validate_geometry(
                model_path=request.input_model_path,
                output_dir=job_dir,
            )
            for w in geom_val.warnings:
                res.add_warning(w)
            for e in geom_val.errors:
                res.add_error(e)
            if not geom_val.is_valid:
                res.add_error("Geometry validation failed (degenerate mesh).")
                res.duration_seconds = round(time.time() - t0, 3)
                generate_reports(res, job_dir)
                return res
        except Exception as exc:
            msg = f"Geometry ingestion failed: {exc}"
            logger.error(msg)
            res.add_error(msg)
            res.duration_seconds = round(time.time() - t0, 3)
            generate_reports(res, job_dir)
            return res

        # -------------------------------------------------------------------
        # Stage 2: Tetrahedral Meshing
        # -------------------------------------------------------------------
        logger.info("[Stage 2/7] Generating 3D tetrahedral volume mesh (target size=%.2f mm)...", request.mesh_settings.target_element_size)
        # Use prepared STL if exported, else original path
        stl_input = job_dir / f"{Path(request.input_model_path).stem}_prepared.stl"
        if not stl_input.exists():
            stl_input = Path(request.input_model_path)

        try:
            mesh = generate_tetrahedral_mesh(
                stl_path=stl_input,
                settings=request.mesh_settings,
                output_dir=job_dir,
            )
            res.mesh_stats = mesh.stats
            if request.output_settings.save_mesh:
                res.mesh_msh_path = str(job_dir / "mesh.msh") if (job_dir / "mesh.msh").exists() else None
                res.mesh_vtk_path = str(job_dir / "mesh.vtk") if (job_dir / "mesh.vtk").exists() else None
            logger.info("Mesh generated: %d nodes, %d tetrahedral elements.", mesh.num_nodes, mesh.num_elements)
        except Exception as exc:
            msg = f"Tetrahedral meshing failed: {exc}"
            logger.error(msg)
            res.add_error(msg)
            res.solver_status = SolverStatus.MESH_FAILED
            res.duration_seconds = round(time.time() - t0, 3)
            generate_reports(res, job_dir)
            return res

        # -------------------------------------------------------------------
        # Stage 3: SfePy Problem Assembly
        # -------------------------------------------------------------------
        logger.info("[Stage 3/7] Assembling SfePy problem definition and boundary conditions...")
        try:
            builder = SfePyProblemBuilder(request=request, mesh=mesh)
            problem, raw_conf = builder.build(output_dir=job_dir)
            res.sfepy_problem_py_path = str(job_dir / "sfepy_problem.py")
        except Exception as exc:
            msg = f"Failed to build SfePy problem: {exc}"
            logger.error(msg)
            res.add_error(msg)
            res.solver_status = SolverStatus.FAILED
            res.duration_seconds = round(time.time() - t0, 3)
            generate_reports(res, job_dir)
            return res

        # -------------------------------------------------------------------
        # Stage 4: SfePy Solver Execution
        # -------------------------------------------------------------------
        logger.info("[Stage 4/7] Solving linear static elasticity in SfePy...")
        solver_exec = self.solver_runner.solve(problem)
        res.solver_status = solver_exec.status
        res.solver_warnings = solver_exec.warnings

        if solver_exec.status != SolverStatus.SUCCESS or solver_exec.variables is None:
            msg = solver_exec.error_message or "SfePy solver did not converge or failed."
            res.add_error(msg)
            res.duration_seconds = round(time.time() - t0, 3)
            generate_reports(res, job_dir)
            return res

        # -------------------------------------------------------------------
        # Stage 5: Result Field Extraction
        # -------------------------------------------------------------------
        logger.info("[Stage 5/7] Extracting displacement, Cauchy stress, and reaction fields...")
        try:
            parsed = self.result_extractor.extract(
                problem=problem,
                variables=solver_exec.variables,
                mesh=mesh,
                output_dir=job_dir if request.output_settings.save_solution else None,
            )
            res.displacement = parsed.displacement
            res.stress = parsed.stress
            res.reactions = parsed.reactions
            res.strain_energy_j = parsed.strain_energy_j
            if request.output_settings.save_solution and (job_dir / "result.vtk").exists():
                res.result_vtk_path = str(job_dir / "result.vtk")
        except Exception as exc:
            msg = f"Result extraction encountered error: {exc}"
            logger.warning(msg)
            res.add_warning(msg)

        # -------------------------------------------------------------------
        # Stage 6: Factor of Safety Calculation
        # -------------------------------------------------------------------
        logger.info("[Stage 6/7] Evaluating Factor of Safety and failure criteria...")
        calc = SafetyCalculator(criteria=request.safety_criteria, material=mat)
        res.safety = calc.calculate(
            stress=res.stress,
            solver_succeeded=(res.solver_status == SolverStatus.SUCCESS),
        )

        res.duration_seconds = round(time.time() - t0, 3)

        # -------------------------------------------------------------------
        # Stage 7: Report & Visualization Generation
        # -------------------------------------------------------------------
        logger.info("[Stage 7/7] Generating output reports (JSON, Markdown, VTK)...")
        generate_reports(
            result=res,
            output_dir=job_dir,
            generate_json=request.output_settings.generate_json,
            generate_md=request.output_settings.generate_report,
            generate_viz=request.output_settings.generate_visualization,
        )

        self._print_terminal_banner(res, job_dir)
        return res

    def _print_terminal_banner(self, res: FEAResult, job_dir: Path) -> None:
        """Print rich console summary of results."""
        print()
        print("=" * 72)
        print("  SfePy FEA ANALYSIS COMPLETE")
        print("=" * 72)
        print(f"  {res.summary_line()}")
        print(f"  Duration    : {res.duration_seconds:.2f} s")
        print(f"  Job Output  : {job_dir}")
        if res.result_json_path:
            print(f"  result.json : {res.result_json_path}")
        if res.report_md_path:
            print(f"  report.md   : {res.report_md_path}")
        if res.result_vtk_path:
            print(f"  result.vtk  : {res.result_vtk_path}")
        if res.errors:
            print(f"\n  ERRORS ({len(res.errors)}):")
            for e in res.errors:
                print(f"    ✗ {e}")
        if res.warnings:
            print(f"\n  WARNINGS ({len(res.warnings)}):")
            for w in res.warnings:
                print(f"    ⚠ {w}")
        print("=" * 72)
        print()
