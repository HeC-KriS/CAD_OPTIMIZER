"""Extract, parse, and evaluate displacement, stress, and reactions from SfePy."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sfepy.base.base import Struct
from sfepy.discrete import Problem
from sfepy.mechanics.tensors import get_von_mises_stress

from .meshing import VolumeMesh
from .models import DisplacementResult, ReactionResult, StressResult

logger = logging.getLogger(__name__)


class ParsedSfePyResults:
    """Extracted physical field results from SfePy solve."""

    def __init__(self) -> None:
        self.displacement = DisplacementResult()
        self.stress = StressResult()
        self.reactions = ReactionResult()
        self.strain_energy_j: Optional[float] = None
        self.u_vectors: Optional[np.ndarray] = None          # shape (N, 3)
        self.von_mises_cells: Optional[np.ndarray] = None    # shape (M, 1)


class SfePyResultExtractor:
    """Evaluates and extracts field quantities from SfePy Problem and Variables."""

    def extract(
        self,
        problem: Problem,
        variables: Any,
        mesh: VolumeMesh,
        output_dir: Optional[Path] = None,
    ) -> ParsedSfePyResults:
        """Extract displacement field, Cauchy stress, von Mises stress, principal stresses, and reactions.

        Args:
            problem: Solved SfePy Problem.
            variables: Variables container from solve().
            mesh: VolumeMesh.
            output_dir: Optional directory to save result.vtk.

        Returns:
            ParsedSfePyResults.
        """
        parsed = ParsedSfePyResults()

        # -------------------------------------------------------------------
        # 1. Displacement extraction
        # -------------------------------------------------------------------
        try:
            output_data = variables.create_output()
            u_field = output_data["u"].data
            u_vec = u_field.reshape(-1, 3)
            parsed.u_vectors = u_vec

            magnitudes = np.linalg.norm(u_vec, axis=1)
            max_idx = int(np.argmax(magnitudes))
            max_mag = float(magnitudes[max_idx])
            mean_mag = float(np.mean(magnitudes))
            max_loc = tuple(float(x) for x in mesh.nodes[max_idx])

            parsed.displacement = DisplacementResult(
                max_magnitude_mm=round(max_mag, 6),
                max_location_mm=max_loc,
                mean_magnitude_mm=round(mean_mag, 6),
                vector_field_available=True,
            )
            logger.info("Displacement: Max = %.6f mm at %s, Mean = %.6f mm", max_mag, max_loc, mean_mag)
        except Exception as exc:
            logger.error("Failed to extract displacement field: %s", exc)

        # -------------------------------------------------------------------
        # 2. Stress extraction (Cauchy & von Mises)
        # -------------------------------------------------------------------
        try:
            # Evaluate element-averaged Cauchy stress tensor: components [s11, s22, s33, s12, s13, s23]
            ev_stress = problem.evaluate("ev_cauchy_stress.i.Omega(solid.D, u)", mode="el_avg")
            stress_flat = ev_stress.squeeze()
            if stress_flat.ndim == 1:
                stress_flat = stress_flat.reshape(1, -1)

            # Compute von Mises stress: shape (M, 1)
            vm = get_von_mises_stress(stress_flat)
            parsed.von_mises_cells = vm

            vm_flat = vm.ravel()
            max_vm_idx = int(np.argmax(vm_flat))
            max_vm = float(vm_flat[max_vm_idx])
            min_vm = float(np.min(vm_flat))
            avg_vm = float(np.mean(vm_flat))

            # Element centroid for maximum stress location
            max_elem_nodes = mesh.elements[max_vm_idx, :4]
            max_elem_loc = tuple(float(x) for x in mesh.nodes[max_elem_nodes].mean(axis=0))

            # Principal stresses from 3x3 symmetric tensor eigenvalues
            s1_list, s3_list = [], []
            for row in stress_flat[:min(2000, len(stress_flat))]:
                s11, s22, s33, s12, s13, s23 = row[:6]
                tensor = np.array([
                    [s11, s12, s13],
                    [s12, s22, s23],
                    [s13, s23, s33],
                ])
                eigvals = np.linalg.eigvalsh(tensor)
                s1_list.append(eigvals[2])
                s3_list.append(eigvals[0])

            max_p1 = float(np.max(s1_list)) if s1_list else None
            min_p3 = float(np.min(s3_list)) if s3_list else None

            parsed.stress = StressResult(
                max_von_mises_mpa=round(max_vm, 3),
                min_von_mises_mpa=round(min_vm, 3),
                avg_von_mises_mpa=round(avg_vm, 3),
                max_location_mm=max_elem_loc,
                max_principal_stress_mpa=round(max_p1, 3) if max_p1 else None,
                min_principal_stress_mpa=round(min_p3, 3) if min_p3 else None,
            )
            logger.info("Stress: Max von Mises = %.2f MPa at %s, Avg = %.2f MPa", max_vm, max_elem_loc, avg_vm)
        except Exception as exc:
            logger.error("Failed to extract stress field: %s", exc)

        # -------------------------------------------------------------------
        # 3. Strain energy
        # -------------------------------------------------------------------
        try:
            ev_energy = problem.evaluate("dw_lin_elastic.i.Omega(solid.D, u, u)")
            parsed.strain_energy_j = round(float(np.sum(ev_energy)) * 0.5 * 1e-3, 6)  # N*mm to Joules
        except Exception as exc:
            logger.debug("Strain energy evaluation skipped: %s", exc)

        # -------------------------------------------------------------------
        # 4. Save result.vtk
        # -------------------------------------------------------------------
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            vtk_path = output_dir / "result.vtk"
            try:
                out = variables.create_output()
                if parsed.von_mises_cells is not None:
                    out["von_mises"] = Struct(
                        name="output_data",
                        mode="cell",
                        data=parsed.von_mises_cells.reshape(-1, 1, 1, 1),
                    )
                problem.save_state(str(vtk_path), out=out)
                logger.info("Saved 3D solution to VTK: %s", vtk_path)
            except Exception as exc:
                logger.warning("Could not save result.vtk: %s", exc)

        return parsed
