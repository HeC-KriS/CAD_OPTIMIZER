"""Utilities and Environment Doctor for fea_analyzer."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


def setup_fea_logger(verbose: bool = False) -> None:
    """Configure structured logging for the FEA pipeline."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run_doctor() -> Dict[str, bool]:
    """Inspect environment, dependencies, and permissions for SfePy FEA.

    Checks:
    - Python version (>= 3.9)
    - SfePy package import & version
    - Gmsh Python API import & version
    - Meshio import
    - Trimesh import
    - Output directory write permissions
    - Materials library

    Note: Explicitly does NOT check for CalculiX / ccx.
    """
    results: Dict[str, bool] = {}

    print("=" * 65)
    print("  FEA Analyzer — Environment Doctor (SfePy Engine)")
    print("=" * 65)

    # 1. Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 9)
    results["python"] = py_ok
    status_icon = "✓" if py_ok else "✗"
    print(f"[{status_icon}] Python Version       : {py_ver} ({sys.executable})")

    # 2. SfePy
    try:
        import sfepy
        sfepy_ver = getattr(sfepy, "__version__", "unknown")
        results["sfepy"] = True
        print(f"[✓] SfePy FEA Engine     : OK (v{sfepy_ver})")
    except Exception as exc:
        results["sfepy"] = False
        print(f"[✗] SfePy FEA Engine     : FAILED ({exc}) -> run: pip install sfepy")

    # 3. Gmsh Python API
    try:
        import gmsh
        gmsh.initialize()
        gmsh_ver = gmsh.option.getString("General.Version")
        gmsh.finalize()
        results["gmsh"] = True
        print(f"[✓] Gmsh Meshing API     : OK (v{gmsh_ver})")
    except Exception as exc:
        results["gmsh"] = False
        print(f"[✗] Gmsh Meshing API     : FAILED ({exc}) -> run: pip install gmsh")

    # 4. Trimesh
    try:
        import trimesh
        results["trimesh"] = True
        print(f"[✓] Trimesh CAD Geometry : OK (v{trimesh.__version__})")
    except Exception as exc:
        results["trimesh"] = False
        print(f"[✗] Trimesh CAD Geometry : FAILED ({exc}) -> run: pip install trimesh")

    # 5. Meshio
    try:
        import meshio
        results["meshio"] = True
        print(f"[✓] meshio VTK/MSH I/O   : OK (v{meshio.__version__})")
    except Exception as exc:
        results["meshio"] = False
        print(f"[✗] meshio VTK/MSH I/O   : FAILED ({exc}) -> run: pip install meshio")

    # 6. PyVista (Optional)
    try:
        import pyvista
        results["pyvista"] = True
        print(f"[✓] PyVista 3D Render    : OK (v{pyvista.__version__})")
    except Exception:
        results["pyvista"] = False
        print("[ℹ] PyVista 3D Render    : Optional (offline contour plots disabled)")

    # 7. Output directory permissions
    out_dir = Path("output")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        test_file = out_dir / ".doctor_test.tmp"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
        results["output_dir"] = True
        print(f"[✓] Output Permissions   : OK (writable at '{out_dir.resolve()}')")
    except Exception as exc:
        results["output_dir"] = False
        print(f"[✗] Output Permissions   : FAILED ({exc})")

    # 8. Materials
    from .materials import list_materials
    mats = list_materials()
    print(f"[✓] Material Library     : {len(mats)} engineering materials calibrated")

    print("=" * 65)
    all_critical_ok = all(results.get(k, False) for k in ("python", "sfepy", "gmsh", "trimesh", "output_dir"))
    if all_critical_ok:
        print("  Status: ALL CRITICAL REQUIREMENTS SATISFIED. Ready to solve!")
    else:
        print("  Status: SOME REQUIREMENTS FAILED. Please check the items marked [✗].")
    print("=" * 65)
    print()
    return results
