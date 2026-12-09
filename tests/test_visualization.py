"""Unit and headless rendering tests for the 3D visualization service."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from typer.testing import CliRunner

from src.services.visualization import (
    export_snapshot,
    view_comparison,
    view_fea,
    view_topopt,
)
from src.services.visualization.cli import app
from src.services.visualization.viewer import _detect_density_field, _detect_fea_fields

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_fea_grid() -> pv.UnstructuredGrid:
    """Create a small synthetic hexahedral mesh with SfePy-like 'u' and 'von_mises' fields."""
    grid = pv.ImageData(dimensions=(4, 3, 3), spacing=(10.0, 10.0, 10.0)).cast_to_unstructured_grid()
    pts = grid.points
    # Cantilever-like deflection in -Z proportional to x^2
    u = np.zeros_like(pts)
    u[:, 2] = -0.002 * (pts[:, 0] ** 2)
    grid.point_data["u"] = u
    grid.point_data["node_groups"] = np.zeros(grid.n_points, dtype=int)

    centers = grid.cell_centers().points
    grid.cell_data["von_mises"] = np.linspace(10.0, 150.0, grid.n_cells) + 0.5 * centers[:, 0]
    grid.cell_data["mat_id"] = np.ones(grid.n_cells, dtype=int)
    return grid


def _make_topopt_grid() -> pv.UnstructuredGrid:
    """Create a small synthetic topology-optimization grid with a cell 'density' field."""
    grid = pv.ImageData(dimensions=(5, 3, 3), spacing=(5.0, 5.0, 5.0)).cast_to_unstructured_grid()
    centers = grid.cell_centers().points
    # High density along bottom/left, low in upper-right corner
    density = np.clip(1.0 - 0.04 * (centers[:, 0] + centers[:, 2]), 0.05, 1.0)
    grid.cell_data["density"] = density
    return grid


def _make_topopt_stl() -> pv.PolyData:
    """Create a simple bracket/cube surface mesh."""
    return pv.Cube(center=(0.0, 0.0, 0.0), x_length=30.0, y_length=20.0, z_length=10.0).triangulate()


@pytest.fixture(scope="module")
def sample_paths() -> dict[str, Path]:
    """Ensure synthetic .vtk and .stl fixtures exist under tests/fixtures/."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    fea_vtk = FIXTURES_DIR / "sample_fea.vtk"
    topopt_vtk = FIXTURES_DIR / "sample_topopt.vtk"
    topopt_stl = FIXTURES_DIR / "sample_topopt.stl"

    _make_fea_grid().save(str(fea_vtk))
    _make_topopt_grid().save(str(topopt_vtk))
    _make_topopt_stl().save(str(topopt_stl))
    return {"fea_vtk": fea_vtk, "topopt_vtk": topopt_vtk, "topopt_stl": topopt_stl}


def test_field_detection_defaults_and_overrides() -> None:
    fea_grid = _make_fea_grid()
    scalar, vector = _detect_fea_fields(fea_grid)
    assert scalar == "von_mises"
    assert vector == "u"

    topopt_grid = _make_topopt_grid()
    assert _detect_density_field(topopt_grid) == "density"
    assert _detect_density_field(_make_topopt_stl()) is None

    with pytest.raises(ValueError, match="Scalar field"):
        _detect_fea_fields(fea_grid, scalar="missing_scalar")
    with pytest.raises(ValueError, match="Displacement vector field"):
        _detect_fea_fields(fea_grid, vector="missing_vector")


def test_view_fea_offscreen_with_warp(sample_paths: dict[str, Path]) -> None:
    plotter = view_fea(sample_paths["fea_vtk"], warp_factor=5.0, off_screen=True, show=False)
    try:
        assert len(plotter.actors) >= 1
    finally:
        plotter.close()


def test_view_topopt_stl_and_vtk_threshold(sample_paths: dict[str, Path]) -> None:
    # Accepts file path (.stl) with wireframe overlay
    p_stl = view_topopt(sample_paths["topopt_stl"], wireframe=True, off_screen=True, show=False)
    try:
        assert len(p_stl.actors) >= 2
    finally:
        p_stl.close()

    # Accepts decoupled PyVista object directly + density thresholding
    p_vtk = view_topopt(_make_topopt_grid(), density_threshold=0.5, off_screen=True, show=False)
    try:
        assert len(p_vtk.actors) >= 1
    finally:
        p_vtk.close()

    with pytest.raises(ValueError, match="No cells remain"):
        view_topopt(_make_topopt_grid(), density_threshold=1.5, off_screen=True, show=False)


def test_view_comparison_linked_subplots(sample_paths: dict[str, Path]) -> None:
    plotter = view_comparison(
        sample_paths["topopt_stl"],
        sample_paths["fea_vtk"],
        warp_factor=2.0,
        off_screen=True,
        show=False,
    )
    try:
        assert len(plotter.renderers) == 2
    finally:
        plotter.close()


def test_export_snapshot_creates_png(sample_paths: dict[str, Path], tmp_path: Path) -> None:
    fea_png = export_snapshot(
        tmp_path / "fea.png",
        fea_source=sample_paths["fea_vtk"],
        warp_factor=3.0,
        camera_position="iso",
        window_size=(640, 480),
    )
    assert fea_png.exists() and fea_png.stat().st_size > 1000

    cmp_png = export_snapshot(
        tmp_path / "comparison.png",
        fea_source=sample_paths["fea_vtk"],
        topopt_source=sample_paths["topopt_vtk"],
        density_threshold=0.4,
        wireframe=True,
        window_size=(800, 400),
    )
    assert cmp_png.exists() and cmp_png.stat().st_size > 1000


def test_cli_screenshot_and_validation(sample_paths: dict[str, Path], tmp_path: Path) -> None:
    runner = CliRunner()
    out_png = tmp_path / "cli_out.png"

    result = runner.invoke(
        app,
        [
            "--fea",
            str(sample_paths["fea_vtk"]),
            "--topopt",
            str(sample_paths["topopt_stl"]),
            "--warp",
            "2.5",
            "--screenshot",
            str(out_png),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_png.exists() and out_png.stat().st_size > 1000

    bad = runner.invoke(app, [])
    assert bad.exit_code != 0
