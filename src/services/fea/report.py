"""Report generators: JSON, Markdown, and optional PyVista visualization."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .models import FEAResult, SafetyStatus

logger = logging.getLogger(__name__)


def generate_reports(
    result: FEAResult,
    output_dir: Path,
    generate_json: bool = True,
    generate_md: bool = True,
    generate_viz: bool = True,
) -> None:
    """Generate all requested output reports and visualizations in the job directory.

    Args:
        result: Complete FEAResult.
        output_dir: Job output directory.
        generate_json: Write result.json if True.
        generate_md: Write report.md if True.
        generate_viz: Try creating 3D visualization PNG via PyVista if True.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if generate_json:
        json_path = output_dir / "result.json"
        try:
            json_content = result.model_dump_json(indent=2)
            json_path.write_text(json_content, encoding="utf-8")
            result.result_json_path = str(json_path)
            logger.info("Saved result JSON: %s", json_path)
        except Exception as exc:
            logger.error("Failed to write result.json: %s", exc)

    if generate_md:
        md_path = output_dir / "report.md"
        try:
            md_content = _build_markdown_report(result)
            md_path.write_text(md_content, encoding="utf-8")
            result.report_md_path = str(md_path)
            logger.info("Saved Markdown report: %s", md_path)
        except Exception as exc:
            logger.error("Failed to write report.md: %s", exc)

    if generate_viz:
        viz_path = output_dir / "visualizations" / f"{result.job_id}_contour.png"
        _try_generate_pyvista_visualization(result, viz_path)


def _build_markdown_report(res: FEAResult) -> str:
    """Format rich human-readable engineering Markdown report."""
    status_badges = {
        SafetyStatus.PASS: "🟢 **PASS**",
        SafetyStatus.WARNING: "🟡 **WARNING**",
        SafetyStatus.FAIL: "🔴 **FAIL**",
        SafetyStatus.INCONCLUSIVE: "⚪ **INCONCLUSIVE**",
    }
    badge = status_badges.get(res.safety.status, str(res.safety.status.value))

    fos_str = f"**{res.safety.factor_of_safety:.2f}**" if res.safety.factor_of_safety else "N/A"
    margin_str = f"{res.safety.margin:+.2f}" if res.safety.margin is not None else "N/A"
    disp_str = f"{res.displacement.max_magnitude_mm:.4f} mm" if res.displacement.max_magnitude_mm is not None else "N/A"
    vm_str = f"{res.stress.max_von_mises_mpa:.2f} MPa" if res.stress.max_von_mises_mpa is not None else "N/A"
    p1_str = f"{res.stress.max_principal_stress_mpa:.2f} MPa" if res.stress.max_principal_stress_mpa is not None else "N/A"
    sc_str = f"{res.safety.stress_concentration_ratio:.1f}" if res.safety.stress_concentration_ratio else "N/A"

    lines = [
        f"# SfePy FEA Structural Analysis Report — Job `{res.job_id}`",
        "",
        "## Executive Summary",
        "",
        f"> ## Status: {badge}",
        ">",
        "> | Metric | Value |",
        "> |:---|:---|",
        f"> | **Factor of Safety (FOS)** | {fos_str} |",
        f"> | **Required FOS** | {res.safety.required_safety_factor:.2f} |",
        f"> | **Safety Margin** | {margin_str} |",
        f"> | **Failure Criterion** | `{res.safety.failure_criterion_used or 'N/A'}` |",
        f"> | **Max Von Mises Stress** | {vm_str} |",
        f"> | **Max Displacement** | {disp_str} |",
        f"> | **Solver Status** | `{res.solver_status.value}` (SfePy) |",
        f"> | **Duration** | {res.duration_seconds:.2f} s |",
        "",
        "---",
        "",
        "## Model & Material Information",
        "",
        "| Parameter | Value |",
        "|:---|:---|",
        f"| Input Geometry | `{res.input_model_path}` |",
        f"| Material | {res.material_name} |",
        f"| Reference Strength | {res.safety.reference_strength_mpa or 'N/A'} MPa |",
        f"| Analysis Type | {res.analysis_type} |",
        f"| Timestamp | {res.timestamp} |",
        "",
        "---",
        "",
        "## Mesh Statistics (3D Tetrahedral Volume)",
        "",
        "| Metric | Value |",
        "|:---|:---|",
        f"| Nodes | {res.mesh_stats.num_nodes:,} |",
        f"| Tetrahedral Elements | {res.mesh_stats.num_elements:,} ({'C3D10' if res.mesh_stats.second_order else 'C3D4'}) |",
        f"| Estimated Volume | {res.mesh_stats.mesh_volume_mm3:,.2f} mm³ |",
        f"| Min Element Size | {res.mesh_stats.min_element_size_mm:.3f} mm |",
        f"| Max Element Size | {res.mesh_stats.max_element_size_mm:.3f} mm |",
        f"| Bounding Box Min | {res.mesh_stats.bounding_box_min_mm} mm |",
        f"| Bounding Box Max | {res.mesh_stats.bounding_box_max_mm} mm |",
        "",
        "---",
        "",
        "## Structural Results",
        "",
        "### Displacements",
        "| Quantity | Value |",
        "|:---|:---|",
        f"| Max Magnitude | {disp_str} |",
        f"| Mean Magnitude | {res.displacement.mean_magnitude_mm or 'N/A'} mm |",
        f"| Critical Node Location | {res.displacement.max_location_mm or 'N/A'} mm |",
        "",
        "### Stresses",
        "| Quantity | Value |",
        "|:---|:---|",
        f"| Max Von Mises Stress | {vm_str} |",
        f"| Avg Von Mises Stress | {res.stress.avg_von_mises_mpa or 'N/A'} MPa |",
        f"| Min Von Mises Stress | {res.stress.min_von_mises_mpa or 'N/A'} MPa |",
        f"| Max Principal Stress (S1) | {p1_str} |",
        f"| Stress Concentration Ratio | {sc_str} |",
        f"| Critical Element Location | {res.stress.max_location_mm or 'N/A'} mm |",
        "",
        "---",
        "",
        "## Factor of Safety Evaluation",
        "",
        f"- **Criterion Applied**: `{res.safety.failure_criterion_used}`",
        f"- **Calculated FOS**: {fos_str} (Required: {res.safety.required_safety_factor:.2f})",
        f"- **Margin**: {margin_str}",
        f"- **Verdict**: {badge}",
        "",
    ]

    if res.warnings:
        lines += ["### Warnings", ""]
        for w in res.warnings:
            lines.append(f"- ⚠️ {w}")
        lines.append("")

    if res.errors:
        lines += ["### Errors", ""]
        for e in res.errors:
            lines.append(f"- ✗ {e}")
        lines.append("")

    lines += [
        "---",
        "",
        "## Output Artifacts",
        "",
        f"- **Result JSON**: `{res.result_json_path or 'N/A'}`",
        f"- **Report Markdown**: `{res.report_md_path or 'N/A'}`",
        f"- **Mesh VTK**: `{res.mesh_vtk_path or 'N/A'}`",
        f"- **Solution VTK**: `{res.result_vtk_path or 'N/A'}`",
        f"- **Problem Script**: `{res.sfepy_problem_py_path or 'N/A'}`",
        "",
        "---",
        "",
        f"> ℹ️ *{res.disclaimer}*",
        "",
    ]

    return "\n".join(lines)


def _try_generate_pyvista_visualization(res: FEAResult, png_path: Path) -> None:
    """Generate off-screen 3D contour rendering if PyVista and VTK are available."""
    if not res.result_vtk_path or not Path(res.result_vtk_path).exists():
        return

    try:
        import pyvista as pv
        pv.OFF_SCREEN = True
        grid = pv.read(res.result_vtk_path)

        plotter = pv.Plotter(off_screen=True)
        plotter.set_background("white")

        # Plot von Mises stress if present, else displacement magnitude
        if "von_mises" in grid.cell_data:
            plotter.add_mesh(grid, scalars="von_mises", cmap="viridis", show_edges=True, edge_color="gray")
            plotter.add_text(f"Job {res.job_id}: Von Mises Stress [MPa]", font_size=12, color="black")
        elif "u" in grid.point_data:
            plotter.add_mesh(grid, scalars="u", cmap="coolwarm", show_edges=True)
            plotter.add_text(f"Job {res.job_id}: Displacement [mm]", font_size=12, color="black")
        else:
            plotter.add_mesh(grid, color="lightblue", show_edges=True)

        png_path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(png_path))
        plotter.close()
        res.visualization_png_path = str(png_path)
        logger.info("Saved 3D visualization screenshot: %s", png_path)
    except Exception as exc:
        logger.debug("PyVista visualization skipped: %s", exc)
