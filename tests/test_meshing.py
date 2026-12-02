"""Tests for 3D tetrahedral meshing and VolumeMesh representation."""
from pathlib import Path
import pytest
from src.services.fea.meshing import (
    create_synthetic_box_mesh,
    generate_tetrahedral_mesh,
    VolumeMesh,
)
from src.services.fea.config import MeshSettings


def test_synthetic_box_mesh_generation():
    """Verify synthetic 3D box mesh generation."""
    mesh = create_synthetic_box_mesh(
        dimensions=(20.0, 10.0, 10.0),
        num_subdivisions=(2, 2, 2),
    )
    assert isinstance(mesh, VolumeMesh)
    assert mesh.num_nodes > 0
    assert mesh.num_elements > 0
    # Expected box volume: 20 * 10 * 10 = 2000 mm^3
    assert 1800.0 <= mesh.stats.mesh_volume_mm3 <= 2200.0


def test_mesh_to_sfepy_conversion():
    """Verify conversion from VolumeMesh to in-memory SfePy Mesh."""
    mesh = create_synthetic_box_mesh(dimensions=(10.0, 10.0, 10.0), num_subdivisions=(1, 1, 1))
    sfepy_mesh = mesh.to_sfepy_mesh(name="test_domain")
    assert sfepy_mesh.n_nod == mesh.num_nodes
    assert sfepy_mesh.n_el == mesh.num_elements


def test_mesh_save_vtk(tmp_path):
    """Verify exporting VolumeMesh to VTK."""
    mesh = create_synthetic_box_mesh(dimensions=(10.0, 10.0, 10.0), num_subdivisions=(1, 1, 1))
    vtk_file = tmp_path / "test_mesh.vtk"
    out = mesh.save_vtk(vtk_file)
    assert out.exists()
    assert out.stat().st_size > 0


def test_mesh_from_stl(tmp_path):
    """Verify generating tetrahedral mesh from existing endcap STL using Gmsh."""
    endcap_stl = Path("examples/endcap/endcap.stl")
    if not endcap_stl.exists():
        pytest.skip("Endcap model not found at examples/endcap/endcap.stl")

    settings = MeshSettings(target_element_size=4.0, min_element_size=2.0, max_element_size=6.0)
    mesh = generate_tetrahedral_mesh(endcap_stl, settings=settings, output_dir=tmp_path)
    assert mesh.num_nodes > 100
    assert mesh.num_elements > 100
    assert mesh.stats.mesh_volume_mm3 > 0.0
