"""3D visualization engine for SfePy FEA results and Topology Optimization meshes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import pyvista as pv

MeshInput = Union[str, Path, pv.DataSet]

_STRESS_CANDIDATES = ("von_mises", "vonmises", "vm_stress", "stress")
_VECTOR_CANDIDATES = ("u", "displacement", "disp")
_DENSITY_CANDIDATES = ("density", "rho", "dens", "x", "topology_density")
_METADATA_ARRAYS = {"node_groups", "mat_id"}


def _load_mesh(source: MeshInput) -> pv.DataSet:
    """Load a mesh from a file path or pass through an existing PyVista DataSet."""
    if isinstance(source, pv.DataSet):
        return source
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")
    return pv.read(str(path))


def _find_array_case_insensitive(names: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    lowered = {name.lower(): name for name in names}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _detect_fea_fields(
    mesh: pv.DataSet,
    scalar: Optional[str] = None,
    vector: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Detect stress/scalar field and displacement vector field on an FEA mesh."""
    all_names = list(mesh.array_names)
    point_names = list(mesh.point_data.keys())
    cell_names = list(mesh.cell_data.keys())

    if vector is not None:
        if vector not in mesh.point_data:
            raise ValueError(f"Displacement vector field '{vector}' not found in point_data: {point_names}")
        vector_name: Optional[str] = vector
    else:
        vector_name = _find_array_case_insensitive(point_names, _VECTOR_CANDIDATES)
        if vector_name is None:
            for name in point_names:
                arr = mesh.point_data[name]
                if getattr(arr, "ndim", 1) == 2 and arr.shape[1] == 3:
                    vector_name = name
                    break

    if scalar is not None:
        if scalar not in all_names:
            raise ValueError(f"Scalar field '{scalar}' not found in mesh arrays: {all_names}")
        scalar_name: Optional[str] = scalar
    else:
        # Prefer cell stress arrays (SfePy saves von_mises as cell_data), then point arrays.
        scalar_name = _find_array_case_insensitive(cell_names, _STRESS_CANDIDATES)
        if scalar_name is None:
            scalar_name = _find_array_case_insensitive(point_names, _STRESS_CANDIDATES)
        if scalar_name is None:
            for name in all_names:
                if name in _METADATA_ARRAYS or name == vector_name:
                    continue
                arr = mesh[name]
                if getattr(arr, "ndim", 1) == 1 or (getattr(arr, "ndim", 1) == 2 and arr.shape[1] == 1):
                    scalar_name = name
                    break
        if scalar_name is None and vector_name is not None:
            scalar_name = vector_name

    return scalar_name, vector_name


def _detect_density_field(mesh: pv.DataSet, density_field: Optional[str] = None) -> Optional[str]:
    """Detect a topology density scalar array on a mesh, if present."""
    all_names = list(mesh.array_names)
    if density_field is not None:
        if density_field not in all_names:
            raise ValueError(f"Density field '{density_field}' not found in mesh arrays: {all_names}")
        return density_field
    return _find_array_case_insensitive(
        list(mesh.cell_data.keys()) + list(mesh.point_data.keys()),
        _DENSITY_CANDIDATES,
    )


def _add_fea_mesh(
    plotter: pv.Plotter,
    source: MeshInput,
    *,
    warp_factor: float = 0.0,
    scalar: Optional[str] = None,
    vector: Optional[str] = None,
    cmap: str = "turbo",
    show_edges: bool = True,
    smooth_shading: bool = True,
) -> pv.DataSet:
    mesh = _load_mesh(source)
    scalar_name, vector_name = _detect_fea_fields(mesh, scalar=scalar, vector=vector)

    if warp_factor != 0.0:
        if vector_name is None:
            raise ValueError("Cannot warp mesh: no displacement vector field found.")
        mesh = mesh.warp_by_vector(vectors=vector_name, factor=warp_factor)

    mesh_kwargs: dict[str, Any] = {
        "show_edges": show_edges,
        "smooth_shading": smooth_shading,
    }
    if scalar_name is not None:
        mesh_kwargs.update(
            scalars=scalar_name,
            cmap=cmap,
            scalar_bar_args={"title": scalar_name},
        )
    else:
        mesh_kwargs["color"] = "lightsteelblue"

    plotter.add_mesh(mesh, **mesh_kwargs)
    return mesh


def _add_topopt_mesh(
    plotter: pv.Plotter,
    source: MeshInput,
    *,
    density_threshold: Optional[float] = None,
    density_field: Optional[str] = None,
    wireframe: bool = False,
    color: str = "lightsteelblue",
    smooth_shading: bool = True,
) -> pv.DataSet:
    mesh = _load_mesh(source)
    dens_name = _detect_density_field(mesh, density_field=density_field)

    if density_threshold is not None and dens_name is not None:
        mesh = mesh.threshold(value=density_threshold, scalars=dens_name)
        if mesh.n_cells == 0:
            raise ValueError(
                f"No cells remain after thresholding '{dens_name}' >= {density_threshold}"
            )

    if dens_name is not None and density_threshold is None:
        plotter.add_mesh(
            mesh,
            scalars=dens_name,
            cmap="viridis",
            smooth_shading=smooth_shading,
            scalar_bar_args={"title": dens_name},
        )
    else:
        plotter.add_mesh(mesh, color=color, smooth_shading=smooth_shading)

    if wireframe:
        plotter.add_mesh(mesh, style="wireframe", color="black", line_width=0.5, opacity=0.35)

    return mesh


def _apply_camera(plotter: pv.Plotter, camera_position: Any = "iso") -> None:
    """Apply named camera preset or explicit PyVista camera_position."""
    if camera_position in (None, "iso", "isometric"):
        plotter.view_isometric()
    elif camera_position == "xy":
        plotter.view_xy()
    elif camera_position == "xz":
        plotter.view_xz()
    elif camera_position == "yz":
        plotter.view_yz()
    else:
        plotter.camera_position = camera_position


def view_fea(
    fea_source: MeshInput,
    *,
    warp_factor: float = 0.0,
    scalar: Optional[str] = None,
    vector: Optional[str] = None,
    cmap: str = "turbo",
    show_edges: bool = True,
    smooth_shading: bool = True,
    off_screen: bool = False,
    show: bool = True,
    window_size: Tuple[int, int] = (1280, 800),
) -> pv.Plotter:
    """Render an SfePy FEA .vtk mesh with stress scalars and optional displacement warping."""
    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
    plotter.set_background("white")
    _add_fea_mesh(
        plotter,
        fea_source,
        warp_factor=warp_factor,
        scalar=scalar,
        vector=vector,
        cmap=cmap,
        show_edges=show_edges,
        smooth_shading=smooth_shading,
    )
    plotter.add_axes()
    plotter.view_isometric()
    if show and not off_screen:
        plotter.show()
    return plotter


def view_topopt(
    topopt_source: MeshInput,
    *,
    density_threshold: Optional[float] = None,
    density_field: Optional[str] = None,
    wireframe: bool = False,
    color: str = "lightsteelblue",
    smooth_shading: bool = True,
    off_screen: bool = False,
    show: bool = True,
    window_size: Tuple[int, int] = (1280, 800),
) -> pv.Plotter:
    """Render a Topology Optimization .stl or .vtk mesh with optional density thresholding."""
    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
    plotter.set_background("white")
    _add_topopt_mesh(
        plotter,
        topopt_source,
        density_threshold=density_threshold,
        density_field=density_field,
        wireframe=wireframe,
        color=color,
        smooth_shading=smooth_shading,
    )
    plotter.add_axes()
    plotter.view_isometric()
    if show and not off_screen:
        plotter.show()
    return plotter


def view_comparison(
    topopt_source: MeshInput,
    fea_source: MeshInput,
    *,
    warp_factor: float = 0.0,
    density_threshold: Optional[float] = None,
    density_field: Optional[str] = None,
    wireframe: bool = False,
    scalar: Optional[str] = None,
    vector: Optional[str] = None,
    cmap: str = "turbo",
    show_edges: bool = True,
    off_screen: bool = False,
    show: bool = True,
    window_size: Tuple[int, int] = (1600, 800),
) -> pv.Plotter:
    """Render a 1x2 linked comparison of TopOpt geometry (left) and FEA results (right)."""
    plotter = pv.Plotter(shape=(1, 2), off_screen=off_screen, window_size=window_size)
    plotter.set_background("white")

    plotter.subplot(0, 0)
    _add_topopt_mesh(
        plotter,
        topopt_source,
        density_threshold=density_threshold,
        density_field=density_field,
        wireframe=wireframe,
    )
    plotter.add_text("Topology Optimization", font_size=12, color="black")
    plotter.add_axes()

    plotter.subplot(0, 1)
    _add_fea_mesh(
        plotter,
        fea_source,
        warp_factor=warp_factor,
        scalar=scalar,
        vector=vector,
        cmap=cmap,
        show_edges=show_edges,
    )
    plotter.add_text("FEA Stress & Deformation", font_size=12, color="black")
    plotter.add_axes()

    plotter.link_views()
    plotter.view_isometric()
    if show and not off_screen:
        plotter.show()
    return plotter


def export_snapshot(
    output_path: Union[str, Path],
    *,
    fea_source: Optional[MeshInput] = None,
    topopt_source: Optional[MeshInput] = None,
    warp_factor: float = 0.0,
    density_threshold: Optional[float] = None,
    density_field: Optional[str] = None,
    wireframe: bool = False,
    scalar: Optional[str] = None,
    vector: Optional[str] = None,
    cmap: str = "turbo",
    show_edges: bool = True,
    camera_position: Any = "iso",
    window_size: Tuple[int, int] = (1920, 1080),
) -> Path:
    """Render off-screen and export a PNG snapshot for FEA, TopOpt, or side-by-side comparison."""
    if fea_source is None and topopt_source is None:
        raise ValueError("Provide at least one of 'fea_source' or 'topopt_source'.")

    pv.OFF_SCREEN = True
    if fea_source is not None and topopt_source is not None:
        plotter = view_comparison(
            topopt_source,
            fea_source,
            warp_factor=warp_factor,
            density_threshold=density_threshold,
            density_field=density_field,
            wireframe=wireframe,
            scalar=scalar,
            vector=vector,
            cmap=cmap,
            show_edges=show_edges,
            off_screen=True,
            show=False,
            window_size=window_size,
        )
    elif fea_source is not None:
        plotter = view_fea(
            fea_source,
            warp_factor=warp_factor,
            scalar=scalar,
            vector=vector,
            cmap=cmap,
            show_edges=show_edges,
            off_screen=True,
            show=False,
            window_size=window_size,
        )
    else:
        assert topopt_source is not None
        plotter = view_topopt(
            topopt_source,
            density_threshold=density_threshold,
            density_field=density_field,
            wireframe=wireframe,
            off_screen=True,
            show=False,
            window_size=window_size,
        )

    _apply_camera(plotter, camera_position)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out))
    plotter.close()
    return out
