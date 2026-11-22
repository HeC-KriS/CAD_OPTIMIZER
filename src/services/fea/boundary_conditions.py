"""Boundary condition resolvers and geometric region selectors for SfePy."""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from .config import BoundingBox, FaceSelector, FixedRegion, RegionSelectorType
from .meshing import VolumeMesh

logger = logging.getLogger(__name__)


def resolve_region_expression(
    selector_type: RegionSelectorType,
    face_selector: FaceSelector | None,
    bbox: BoundingBox | None,
    mesh: VolumeMesh,
    tolerance: float = 0.05,
) -> Tuple[str, List[int]]:
    """Convert geometric selector or bounding box into a SfePy coordinate expression and node list.

    Args:
        selector_type: FACE, BOUNDING_BOX, or ALL.
        face_selector: TOP_FACE, BOTTOM_FACE, etc.
        bbox: Bounding box coordinates if selector_type=BOUNDING_BOX.
        mesh: VolumeMesh with node coordinates.
        tolerance: Fraction of coordinate range used to capture faces.

    Returns:
        Tuple of (SfePy region expression string, list of matching node indices).
    """
    coords = mesh.nodes
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)
    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min

    if selector_type == RegionSelectorType.ALL:
        expr = "all"
        matching_nodes = list(range(len(coords)))
        return expr, matching_nodes

    if selector_type == RegionSelectorType.BOUNDING_BOX and bbox is not None:
        xmin, ymin, zmin = bbox.min
        xmax, ymax, zmax = bbox.max
        expr = f"(x >= {xmin:.4f}) & (x <= {xmax:.4f}) & (y >= {ymin:.4f}) & (y <= {ymax:.4f}) & (z >= {zmin:.4f}) & (z <= {zmax:.4f})"
        mask = (
            (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax) &
            (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax) &
            (coords[:, 2] >= zmin) & (coords[:, 2] <= zmax)
        )
        matching_nodes = np.where(mask)[0].tolist()
        return f"vertices in {expr}", matching_nodes

    # Face selectors
    selector = face_selector or FaceSelector.BOTTOM_FACE
    if selector == FaceSelector.BOTTOM_FACE:
        thresh = z_min + max(0.001, dz * tolerance)
        expr = f"(z <= {thresh:.4f})"
        mask = coords[:, 2] <= thresh
    elif selector == FaceSelector.TOP_FACE:
        thresh = z_max - max(0.001, dz * tolerance)
        expr = f"(z >= {thresh:.4f})"
        mask = coords[:, 2] >= thresh
    elif selector == FaceSelector.LEFT_FACE:
        thresh = x_min + max(0.001, dx * tolerance)
        expr = f"(x <= {thresh:.4f})"
        mask = coords[:, 0] <= thresh
    elif selector == FaceSelector.RIGHT_FACE:
        thresh = x_max - max(0.001, dx * tolerance)
        expr = f"(x >= {thresh:.4f})"
        mask = coords[:, 0] >= thresh
    elif selector == FaceSelector.FRONT_FACE:
        thresh = y_min + max(0.001, dy * tolerance)
        expr = f"(y <= {thresh:.4f})"
        mask = coords[:, 1] <= thresh
    elif selector == FaceSelector.BACK_FACE:
        thresh = y_max - max(0.001, dy * tolerance)
        expr = f"(y >= {thresh:.4f})"
        mask = coords[:, 1] >= thresh
    else:
        # Default fallback to bottom face
        thresh = z_min + max(0.001, dz * tolerance)
        expr = f"(z <= {thresh:.4f})"
        mask = coords[:, 2] <= thresh

    matching_nodes = np.where(mask)[0].tolist()
    return f"vertices in {expr}", matching_nodes


def build_ebc_definitions(
    fixed_regions: List[FixedRegion],
    mesh: VolumeMesh,
) -> Tuple[dict, dict]:
    """Generate SfePy region and EBC (Essential Boundary Condition) dictionaries.

    Args:
        fixed_regions: List of FixedRegion specifications.
        mesh: VolumeMesh.

    Returns:
        Tuple of (regions_dict, ebcs_dict).

    Raises:
        ValueError: If a fixed region matches zero nodes.
    """
    regions_dict: dict = {}
    ebcs_dict: dict = {}

    for i, fr in enumerate(fixed_regions):
        region_name = f"FixedRegion_{i + 1}"
        expr, matched = resolve_region_expression(
            selector_type=fr.type,
            face_selector=fr.selector,
            bbox=fr.bbox,
            mesh=mesh,
        )

        if len(matched) == 0:
            raise ValueError(
                f"FixedRegion #{i + 1} ({fr.selector or fr.type}) matched 0 nodes in the mesh. "
                "Check the region bounds or mesh coordinate extents."
            )

        logger.info("Fixed region '%s': matched %d nodes via '%s'.", region_name, len(matched), expr)
        regions_dict[region_name] = (expr, "facet")

        # Constrained DOFs
        constraints = {}
        for dof in fr.constrained_dofs:
            constraints[dof] = 0.0

        ebcs_dict[f"EBC_{region_name}"] = (region_name, constraints)

    return regions_dict, ebcs_dict
