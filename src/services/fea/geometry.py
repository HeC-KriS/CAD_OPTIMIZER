"""Geometry ingestion, validation, and repair using Trimesh."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import trimesh

logger = logging.getLogger(__name__)


class GeometryValidationResult:
    """Outcome of geometric checks."""
    def __init__(self) -> None:
        self.is_valid: bool = False
        self.is_watertight: bool = False
        self.is_volume_positive: bool = False
        self.was_repaired: bool = False
        self.was_scaled: bool = False
        self.volume_mm3: float = 0.0
        self.bounds_min: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.bounds_max: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.extents_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.errors: list[str] = []
        self.warnings: list[str] = []


def load_and_validate_geometry(
    model_path: Path,
    output_dir: Optional[Path] = None,
) -> Tuple[trimesh.Trimesh, GeometryValidationResult]:
    """Load STL/STEP, validate manifoldness and volume, auto-scale from meters if needed.

    Args:
        model_path: Path to input STL or STEP file.
        output_dir: Directory to save scaled/repaired STL if modifications occur.

    Returns:
        Tuple of (repaired/scaled Trimesh object, GeometryValidationResult).

    Raises:
        FileNotFoundError: If input file does not exist.
        ValueError: If geometry is completely degenerate.
    """
    path = Path(model_path)
    val = GeometryValidationResult()

    if not path.exists():
        raise FileNotFoundError(f"Geometry file not found: {path}")

    ext = path.suffix.lower()
    if ext not in (".stl", ".step", ".stp"):
        val.warnings.append(f"Uncommon file extension '{ext}', attempting trimesh load.")

    logger.info("Loading geometry: %s", path)
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) == 0:
            raise ValueError(f"Loaded Scene from {path} has no geometries.")
        mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected Trimesh object, got {type(mesh)}.")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Geometry mesh is empty (0 vertices or 0 faces).")

    # Scale check: if max extent < 1.0, geometry is almost certainly in meters -> scale to mm
    max_extent = float(np.max(mesh.extents))
    if max_extent < 1.0:
        logger.info("Geometry max extent is %.4f (< 1.0); auto-scaling x1000 from meters to mm.", max_extent)
        mesh.apply_scale(1000.0)
        val.was_scaled = True
        val.warnings.append("Geometry auto-scaled from metres to millimetres (max extent was < 1.0).")

    val.bounds_min = tuple(float(x) for x in mesh.bounds[0])
    val.bounds_max = tuple(float(x) for x in mesh.bounds[1])
    val.extents_mm = tuple(float(x) for x in mesh.extents)

    # Check watertightness and volume
    if not mesh.is_watertight:
        logger.warning("Geometry is not watertight; attempting automatic mesh repair...")
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fix_inversion(mesh)
        val.was_repaired = True

    val.is_watertight = bool(mesh.is_watertight)
    try:
        vol = float(mesh.volume)
        val.volume_mm3 = abs(vol)
        val.is_volume_positive = val.volume_mm3 > 1e-6
    except Exception:
        val.is_volume_positive = False

    if not val.is_volume_positive:
        val.warnings.append("Computed surface volume is zero or negative; check if geometry is 2D or inverted.")

    val.is_valid = len(mesh.vertices) >= 4 and len(mesh.faces) >= 4

    # Export normalized/repaired STL if output_dir provided
    if output_dir is not None and (val.was_scaled or val.was_repaired or ext in (".step", ".stp")):
        output_dir.mkdir(parents=True, exist_ok=True)
        export_path = output_dir / f"{path.stem}_prepared.stl"
        mesh.export(str(export_path))
        logger.info("Saved prepared geometry STL: %s", export_path)

    return mesh, val
