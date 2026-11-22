"""SfePy Problem Builder for Linear Elastic Static Analysis."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sfepy.base.conf import ProblemConf
from sfepy.discrete import Problem
from sfepy.discrete.fem import Mesh as SfePyMesh
from sfepy.mechanics.matcoefs import stiffness_from_youngpoisson

from .boundary_conditions import build_ebc_definitions
from .config import AnalysisRequest, MaterialConfig
from .loads import build_load_definitions
from .materials import get_material
from .meshing import VolumeMesh

logger = logging.getLogger(__name__)


class SfePyProblemBuilder:
    """Constructs a fully configured SfePy Problem instance from AnalysisRequest and VolumeMesh."""

    def __init__(self, request: AnalysisRequest, mesh: VolumeMesh) -> None:
        self.request = request
        self.mesh = mesh
        self.sfepy_mesh = mesh.to_sfepy_mesh(name=f"mesh_{request.job_id}")

        # Resolve material
        if request.material_override:
            self.material = request.material_override
        else:
            self.material = get_material(request.material)

    def build(self, output_dir: Optional[Path] = None) -> Tuple[Problem, dict]:
        """Assemble SfePy configuration dictionary and instantiate Problem.

        Args:
            output_dir: If provided, saves 'sfepy_problem.py' definition script for reproduction.

        Returns:
            Tuple of (configured SfePy Problem, raw configuration dict).
        """
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            self.sfepy_mesh.name = str(output_dir / f"mesh_{self.request.job_id}")

        req = self.request
        E = self.material.youngs_modulus
        nu = self.material.poissons_ratio

        logger.info(
            "Building SfePy linear elastic problem for material '%s' (E=%.1f MPa, nu=%.3f)...",
            self.material.name, E, nu
        )

        # 1. 3D Hooke's elasticity stiffness tensor (6x6 symmetric matrix)
        D_matrix = stiffness_from_youngpoisson(dim=3, young=E, poisson=nu)

        # 2. Base domain region
        regions = {
            "Omega": ("all", "cell"),
        }

        # 3. Fixed support boundary conditions
        bc_regions, ebcs = build_ebc_definitions(
            fixed_regions=req.boundary_conditions.fixed_regions,
            mesh=self.mesh,
        )
        regions.update(bc_regions)

        # 4. Mechanical loads
        load_materials, load_regions, eq_load_terms = build_load_definitions(
            loads=req.loads,
            mesh=self.mesh,
        )
        regions.update(load_regions)

        # 5. Materials dictionary for SfePy
        materials = {
            "solid": ({"D": D_matrix},),
        }
        materials.update(load_materials)

        # 6. Elasticity equation string
        # Left-hand side: internal strain energy weak form
        lhs = "dw_lin_elastic.i.Omega(solid.D, v, u)"
        if eq_load_terms:
            rhs = " + ".join(eq_load_terms)
            equation_str = f"{lhs} = {rhs}"
        else:
            equation_str = f"{lhs} = 0"

        logger.debug("SfePy equation: %s", equation_str)

        # 7. Complete SfePy configuration dictionary
        conf = {
            "filename_mesh": self.sfepy_mesh,
            "options": {
                "nls": "newton",
                "ls": "ls",
            },
            "fields": {
                "displacement": ("real", 3, "Omega", 2 if self.mesh.second_order else 1),
            },
            "materials": materials,
            "variables": {
                "u": ("unknown field", "displacement", 0),
                "v": ("test field", "displacement", "u"),
            },
            "regions": regions,
            "ebcs": ebcs,
            "integrals": {
                "i": 2,
            },
            "equations": {
                "elasticity": equation_str,
            },
            "solvers": {
                "ls": ("ls.scipy_direct", {}),
                "newton": ("nls.newton", {
                    "i_max": req.solver_settings.max_iterations,
                    "eps_a": req.solver_settings.tolerance,
                }),
            },
        }

        # 8. Export problem definition script if requested
        if output_dir:
            self._save_problem_script(conf, output_dir / "sfepy_problem.py")

        # 9. Create SfePy Problem
        module_context = sys.modules[__name__]
        if not hasattr(module_context, "__file__"):
            module_context.__file__ = str(Path(__file__).resolve())

        problem_conf = ProblemConf.from_dict(conf, module_context)
        problem = Problem.from_conf(problem_conf)
        return problem, conf

    def _save_problem_script(self, conf: dict, output_file: Path) -> None:
        """Write a standalone Python script reproducing the SfePy configuration."""
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            script_lines = [
                '"""Auto-generated SfePy problem definition script."""',
                "import numpy as np",
                f"# Material: {self.material.name}",
                f"# Young's Modulus: {self.material.youngs_modulus} MPa",
                f"# Poisson's Ratio: {self.material.poissons_ratio}",
                f"# Job ID: {self.request.job_id}",
                f"# Equations: {conf.get('equations')}",
                f"# Regions: {list(conf.get('regions', {}).keys())}",
                f"# EBCs: {list(conf.get('ebcs', {}).keys())}",
            ]
            output_file.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
            logger.info("Saved SfePy problem script: %s", output_file)
        except Exception as exc:
            logger.warning("Could not write sfepy_problem.py: %s", exc)
