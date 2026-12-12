"""Tetrahedral volume meshing for SfePy FEA analysis."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sfepy.discrete.fem import Mesh as SfePyMesh

from .config import MeshSettings
from .models import MeshStats

logger = logging.getLogger(__name__)


class VolumeMesh:
    """In-memory tetrahedral volume mesh representation."""

    def __init__(
        self,
        nodes: np.ndarray,          # shape (N, 3), float64
        elements: np.ndarray,       # shape (M, 4) for linear or (M, 10) for quadratic, int64
        second_order: bool = False,
    ) -> None:
        self.nodes = nodes
        self.elements = elements
        self.second_order = second_order
        self.stats = MeshStats()
        self._compute_stats()

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_elements(self) -> int:
        return len(self.elements)

    def to_sfepy_mesh(self, name: str = "fea_domain") -> SfePyMesh:
        """Convert into an in-memory SfePy Mesh instance."""
        desc = "3_10" if self.second_order else "3_4"
        mat_ids = np.zeros(self.num_elements, dtype=np.int32)
        conns = [self.elements.astype(np.int32)]
        return SfePyMesh.from_data(name, self.nodes, None, conns, [mat_ids], [desc])

    def save_vtk(self, output_path: Path) -> Path:
        """Export tetrahedral mesh to VTK format."""
        try:
            import meshio
            cells = [("tetra" if not self.second_order else "tetra10", self.elements)]
            m = meshio.Mesh(points=self.nodes, cells=cells)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            m.write(str(output_path))
            return output_path
        except Exception as exc:
            logger.warning("Could not write VTK mesh via meshio: %s", exc)
            return output_path

    def _compute_stats(self) -> None:
        """Compute bounding box, estimated volume, and element size metrics."""
        if len(self.nodes) == 0 or len(self.elements) == 0:
            self.stats.is_valid = False
            self.stats.validation_message = "Mesh is empty (0 nodes or 0 elements)."
            return

        bb_min = tuple(float(x) for x in self.nodes.min(axis=0))
        bb_max = tuple(float(x) for x in self.nodes.max(axis=0))

        # Sample edge lengths for min/max/avg size
        corner_nids = self.elements[:, :4]
        sample = corner_nids[:min(500, len(corner_nids))]
        edges = []
        for elem in sample:
            pts = self.nodes[elem]
            edges.extend([
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[2] - pts[0]),
                np.linalg.norm(pts[0] - pts[3]),
                np.linalg.norm(pts[1] - pts[3]),
                np.linalg.norm(pts[2] - pts[3]),
            ])

        # Compute volume by summing positive tet determinants
        vol = 0.0
        v0 = self.nodes[corner_nids[:, 0]]
        v1 = self.nodes[corner_nids[:, 1]]
        v2 = self.nodes[corner_nids[:, 2]]
        v3 = self.nodes[corner_nids[:, 3]]
        tet_vols = np.abs(np.einsum("ij,ij->i", v1 - v0, np.cross(v2 - v0, v3 - v0))) / 6.0
        vol = float(np.sum(tet_vols))

        self.stats = MeshStats(
            num_nodes=self.num_nodes,
            num_elements=self.num_elements,
            num_tet_elements=self.num_elements,
            second_order=self.second_order,
            mesh_volume_mm3=round(vol, 3),
            bounding_box_min_mm=bb_min,
            bounding_box_max_mm=bb_max,
            min_element_size_mm=round(float(np.min(edges)), 4) if edges else 0.0,
            max_element_size_mm=round(float(np.max(edges)), 4) if edges else 0.0,
            avg_element_size_mm=round(float(np.mean(edges)), 4) if edges else 0.0,
            is_valid=True,
            validation_message="Mesh generated successfully.",
        )


def generate_tetrahedral_mesh(
    stl_path: Path,
    settings: Optional[MeshSettings] = None,
    output_dir: Optional[Path] = None,
) -> VolumeMesh:
    """Generate a 3D tetrahedral volume mesh from an STL file.

    Uses Gmsh Python API (pip install gmsh) with robust surface classification
    and Netgen volume optimization.

    Args:
        stl_path: Path to STL file.
        settings: Mesh configuration parameters.
        output_dir: Destination directory to save intermediate mesh files.

    Returns:
        VolumeMesh object ready for SfePy.
    """
    settings = settings or MeshSettings()
    stl_path = Path(stl_path)
    if not stl_path.exists():
        raise FileNotFoundError(f"STL file not found: {stl_path}")

    try:
        import gmsh
    except ImportError as exc:
        raise RuntimeError(
            "The 'gmsh' Python package is required for tetrahedral meshing. "
            "Install it via: pip install gmsh"
        ) from exc

    logger.info("Initializing Gmsh for 3D tetrahedral meshing (target size=%.2f mm)...", settings.target_element_size)
    if not gmsh.is_initialized():
        gmsh.initialize(interruptible=False)
    else:
        gmsh.clear()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("fea_volume")
        gmsh.merge(str(stl_path))

        # Classify surfaces and build geometric volume (preserve 20 deg primary path,
        # falling back to relaxed feature-edge angles only if organic STL curvature fails parametrization).
        classified_ok = False
        last_classify_err: Optional[Exception] = None
        for angle in (20.0, 25.0, 35.0, 45.0):
            try:
                if angle > 20.0:
                    gmsh.clear()
                    gmsh.option.setNumber("General.Terminal", 0)
                    gmsh.model.add("fea_volume")
                    gmsh.merge(str(stl_path))
                gmsh.model.mesh.classifySurfaces(math.radians(angle), True, True, math.radians(180.0))
                gmsh.model.mesh.createGeometry()
                classified_ok = True
                if angle > 20.0:
                    logger.info("Gmsh surface classification succeeded at fallback angle=%.1f deg.", angle)
                break
            except Exception as cls_err:
                last_classify_err = cls_err
        if not classified_ok and last_classify_err is not None:
            raise last_classify_err

        surfs = gmsh.model.getEntities(2)
        if not surfs:
            raise RuntimeError("Gmsh found no surface entities after STL import.")

        surface_tags = [s[1] for s in surfs]
        loop = gmsh.model.geo.addSurfaceLoop(surface_tags)
        gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()

        # Mesh sizing & deterministic Gmsh seed so identical STL+config yield identical mesh topology
        eff_min = float(settings.min_element_size)
        eff_max = float(settings.max_element_size)
        if settings.target_element_size > 0 and eff_max == 8.0 and eff_min == 0.5:
            eff_min = max(0.4, round(float(settings.target_element_size) * 0.45, 4))
            eff_max = min(8.0, max(eff_min + 0.1, round(float(settings.target_element_size) * 1.45, 4)))
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", eff_min)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", eff_max)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
        try:
            gmsh.option.setNumber("Mesh.RandomSeed", 42)
        except Exception:
            pass

        # Generate 3D tets
        gmsh.model.mesh.generate(3)

        # Netgen pass on linear elements first
        try:
            gmsh.model.mesh.optimize("Netgen")
        except Exception as opt_err:
            logger.warning("Netgen mesh optimizer skipped: %s", opt_err)

        if settings.second_order_elements:
            gmsh.model.mesh.setOrder(2)

        # Extract nodes
        tags, coords, _ = gmsh.model.mesh.getNodes()
        coords_arr = np.array(coords, dtype=np.float64).reshape(-1, 3)

        # Extract elements
        tet_type = 11 if settings.second_order_elements else 4
        elem_tags, conns_raw = gmsh.model.mesh.getElementsByType(tet_type)
        if len(elem_tags) == 0 and settings.second_order_elements:
            logger.warning("No quadratic tets found; falling back to linear C3D4.")
            tet_type = 4
            elem_tags, conns_raw = gmsh.model.mesh.getElementsByType(4)

        if len(elem_tags) == 0:
            raise RuntimeError("Gmsh generated 0 tetrahedral volume elements. Geometry may be degenerate.")

        nodes_per_elem = 10 if tet_type == 11 else 4
        conns_matrix = np.array(conns_raw, dtype=np.int64).reshape(-1, nodes_per_elem)

        # Map 1-based Gmsh tags to 0-based array indices for SfePy
        tag_to_idx = {tag: i for i, tag in enumerate(tags)}
        elements = np.vectorize(tag_to_idx.get)(conns_matrix)

        # Save mesh.msh if output_dir provided
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            msh_path = output_dir / "mesh.msh"
            gmsh.write(str(msh_path))
            logger.info("Saved Gmsh mesh: %s", msh_path)

        mesh = VolumeMesh(
            nodes=coords_arr,
            elements=elements,
            second_order=(tet_type == 11),
        )

        # Quality gate check
        if mesh.num_elements > settings.max_elements:
            raise RuntimeError(
                f"Mesh element count ({mesh.num_elements}) exceeds limit ({settings.max_elements}). "
                "Increase target_element_size."
            )

        if output_dir:
            mesh.save_vtk(output_dir / "mesh.vtk")

        return mesh

    finally:
        gmsh.finalize()


def create_synthetic_box_mesh(
    dimensions: Tuple[float, float, float] = (10.0, 10.0, 10.0),
    num_subdivisions: Tuple[int, int, int] = (2, 2, 2),
) -> VolumeMesh:
    """Generate a clean synthetic tetrahedral mesh of a box (useful for unit testing)."""
    lx, ly, lz = dimensions
    nx, ny, nz = num_subdivisions

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)

    nodes = []
    node_map = {}
    idx = 0
    for z in zs:
        for y in ys:
            for x in xs:
                nodes.append((x, y, z))
                node_map[(round(x, 4), round(y, 4), round(z, 4))] = idx
                idx += 1

    nodes_arr = np.array(nodes, dtype=np.float64)

    # Decompose each hex sub-box into 5 or 6 tetrahedra
    elements = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                x0, x1 = xs[i], xs[i + 1]
                y0, y1 = ys[j], ys[j + 1]
                z0, z1 = zs[k], zs[k + 1]

                n000 = node_map[(round(x0, 4), round(y0, 4), round(z0, 4))]
                n100 = node_map[(round(x1, 4), round(y0, 4), round(z0, 4))]
                n110 = node_map[(round(x1, 4), round(y1, 4), round(z0, 4))]
                n010 = node_map[(round(x0, 4), round(y1, 4), round(z0, 4))]
                n001 = node_map[(round(x0, 4), round(y0, 4), round(z1, 4))]
                n101 = node_map[(round(x1, 4), round(y0, 4), round(z1, 4))]
                n111 = node_map[(round(x1, 4), round(y1, 4), round(z1, 4))]
                n011 = node_map[(round(x0, 4), round(y1, 4), round(z1, 4))]

                # 5-tet subdivision of hex
                elements.append([n000, n100, n010, n001])
                elements.append([n100, n110, n010, n111])
                elements.append([n100, n001, n101, n111])
                elements.append([n010, n001, n111, n011])
                elements.append([n100, n010, n001, n111])

    return VolumeMesh(nodes=nodes_arr, elements=np.array(elements, dtype=np.int64), second_order=False)
