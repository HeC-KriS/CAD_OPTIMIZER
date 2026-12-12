"""Functional Feature & Volumetric Protection Map Generator + Visual Exporter.

Strictly separates 2D B-Rep interface surfaces from 3D volumetric regions so
protecting functional external skins (top deck F2, bottom seating F5, central
bore F7, outer flange F3, and 8 engagement pins) does NOT naively mark the entire
solid interior as un-optimizable:

  1. PROTECTED_SURFACES         : 2D functional B-Rep faces & boundary interfaces.
  2. PROTECTED_VOLUMES          : Thin configurable skins/sleeves behind functional faces.
  3. LOCAL_ATTACHMENT_ZONES     : Local structural pads/columns under perimeter pins.
  4. POTENTIALLY_DESIGNABLE_VOLS: Remaining interior bulk core computed from STEP solid.
  5. UNKNOWN_REGIONS            : Strictly local surfaces/subvolumes for uncertain features
                                  (never propagates across face adjacency to the whole body).

Exports volumetric cutaway PNGs (iso, top/bottom + mid-Z slice, front/rear, section),
VTP meshes, JSON map, and an interactive HTML5 viewer supporting both volumetric cutaway
and B-Rep face inspection without importing or running pyMOTO or SfePy.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
from pydantic import BaseModel, Field
from scipy import ndimage
from scipy.spatial import cKDTree

from src.services.cad_analysis.cad_geometry_extractor import CADGeometryExtraction
from src.services.cad_analysis.cad_renderer import tessellate_step_with_face_tags

DEFAULT_COLOR_MAP: Dict[str, str] = {
    "PROTECTED": "#2e8b57",              # Green
    "POTENTIALLY_DESIGNABLE": "#1f77b4", # Blue
    "UNKNOWN": "#f2c300",                # Yellow
}

CLASS_TO_CODE = {
    "PROTECTED": 1,
    "POTENTIALLY_DESIGNABLE": 2,
    "UNKNOWN": 3,
}


class VolumetricClassificationConfig(BaseModel):
    """Configurable interface preservation depths & sampling resolution (mm)."""

    bore_wall_depth_mm: float = Field(default=1.6, ge=0.4, le=10.0)
    outer_rim_depth_mm: float = Field(default=1.4, ge=0.4, le=10.0)
    top_interface_depth_mm: float = Field(default=1.0, ge=0.3, le=5.0)
    bottom_interface_depth_mm: float = Field(default=1.1, ge=0.3, le=5.0)
    local_attachment_margin_mm: float = Field(default=0.6, ge=0.1, le=4.0)
    local_attachment_depth_mm: float = Field(default=1.8, ge=0.3, le=8.0)
    unknown_local_radius_mm: float = Field(default=1.5, ge=0.3, le=5.0)
    voxel_pitch_mm: float = Field(default=0.70, ge=0.35, le=2.0)


class RegionClassification(BaseModel):
    region_id: str
    classification: str  # PROTECTED | POTENTIALLY_DESIGNABLE | UNKNOWN
    feature_type: str
    face_tags: List[int]
    stable_refs: List[str]
    confidence: float
    reason: str
    supporting_evidence: List[str] = Field(default_factory=list)
    human_review_recommended: bool = True
    vision_agreement: str = "not_available"


class VolumeRegionRecord(BaseModel):
    zone_id: str
    category: str  # PROTECTED_VOLUME | LOCAL_ATTACHMENT_ZONE | POTENTIALLY_DESIGNABLE_VOLUME | UNKNOWN_VOLUME
    map_class: str  # PROTECTED | POTENTIALLY_DESIGNABLE | UNKNOWN
    volume_mm3: float
    volume_pct: float
    voxel_count: int
    description: str
    bounds_note: str = ""
    distinct_regions_count: int = 1


class ProtectedSurfaceRecord(BaseModel):
    surface_id: str
    feature_type: str
    classification: str  # PROTECTED | UNKNOWN
    face_tags: List[int]
    stable_refs: List[str]
    area_mm2: float
    interface_preservation_depth_mm: float
    reason: str


class VolumetricSummary(BaseModel):
    total_brep_solid_volume_mm3: float
    sampled_solid_volume_mm3: float
    voxel_pitch_mm: float
    total_voxels_in_solid: int
    protected_volume_mm3: float
    local_attachment_volume_mm3: float
    designable_volume_mm3: float
    unknown_volume_mm3: float
    protected_volume_pct: float
    local_attachment_volume_pct: float
    designable_volume_pct: float
    unknown_volume_pct: float
    total_surface_area_mm2: float
    protected_surface_area_mm2: float
    designable_region_count: int
    largest_designable_component_fraction: float
    categories_mutually_exclusive: bool = True
    uncertainty_remains_local: bool = True
    limitation_note: str = ""


class ProtectionMapResult(BaseModel):
    cad_path: str
    cad_sha256: str
    execution_mode: str = "CAD_ANALYSIS_ONLY"
    color_map: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_COLOR_MAP))
    volumetric_config: VolumetricClassificationConfig = Field(default_factory=VolumetricClassificationConfig)
    face_classifications: Dict[int, str]
    regions: List[RegionClassification]
    summary_counts: Dict[str, int]
    preserved_by_default_count: int
    protected_surfaces: List[ProtectedSurfaceRecord] = Field(default_factory=list)
    protected_volumes: List[VolumeRegionRecord] = Field(default_factory=list)
    local_attachment_zones: List[VolumeRegionRecord] = Field(default_factory=list)
    potentially_designable_volumes: List[VolumeRegionRecord] = Field(default_factory=list)
    unknown_regions: List[VolumeRegionRecord] = Field(default_factory=list)
    volumetric_summary: Optional[VolumetricSummary] = None


def _vision_match_label(
    face_tags: List[int],
    assigned_cls: str,
    vision_assessments_by_face: Dict[int, Dict[str, Any]],
) -> str:
    if not vision_assessments_by_face:
        return "vision_unavailable"
    matched = [vision_assessments_by_face[t] for t in face_tags if t in vision_assessments_by_face]
    if not matched:
        return "not_referenced_by_vision"
    proposed = {str(m.get("proposed_class", "")).upper() for m in matched}
    if assigned_cls in proposed:
        return "aligned"
    return f"overridden_conservatively (vision={sorted(proposed)})"


def _voxelize_step_solid(
    cad_path: str,
    pitch_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pv.PolyData, np.ndarray, np.ndarray]:
    """Tessellates the STEP B-Rep and builds an exact point-in-solid 3D voxel mask in native world coords.

    Uses VTK/PyVista `select_interior_points` over uniform grid centers so sampled volume
    tracks OpenCASCADE B-Rep solid volume closely without surface-shell dilation artifacts.
    """
    poly, _ = tessellate_step_with_face_tags(cad_path, mesh_size_min=0.18, mesh_size_max=0.65)
    tri_poly = poly.triangulate()
    verts = np.asarray(tri_poly.points, dtype=float)
    faces = np.asarray(tri_poly.faces, dtype=np.int64).reshape((-1, 4))[:, 1:4]
    tri_ftags = np.asarray(tri_poly.cell_data["face_tag"], dtype=np.int32)
    tri_centroids = verts[faces].mean(axis=1)

    p = float(pitch_mm)
    b = tri_poly.bounds  # (xmin, xmax, ymin, ymax, zmin, zmax)
    nx = max(1, int(math.ceil((b[1] - b[0]) / p)))
    ny = max(1, int(math.ceil((b[3] - b[2]) / p)))
    nz = max(1, int(math.ceil((b[5] - b[4]) / p)))
    origin_world = np.array([b[0] + 0.5 * p, b[2] + 0.5 * p, b[4] + 0.5 * p], dtype=float)

    xs = origin_world[0] + np.arange(nx) * p
    ys = origin_world[1] + np.arange(ny) * p
    zs = origin_world[2] + np.arange(nz) * p
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    cloud = pv.PolyData(grid_pts)
    if hasattr(cloud, "select_interior_points"):
        enc = cloud.select_interior_points(tri_poly, check_surface=False)
        arr_key = "selected_points" if "selected_points" in enc.point_data else "SelectedPoints"
    else:
        enc = cloud.select_enclosed_points(tri_poly, tolerance=1e-4, check_surface=False)
        arr_key = "SelectedPoints"
    inside_flat = np.asarray(enc[arr_key], dtype=bool)
    mat = inside_flat.reshape((nx, ny, nz))
    ijk = np.argwhere(mat)
    pts_world = np.column_stack([
        origin_world[0] + ijk[:, 0] * p,
        origin_world[1] + ijk[:, 1] * p,
        origin_world[2] + ijk[:, 2] * p,
    ])
    return pts_world, mat, origin_world, poly, tri_centroids, tri_ftags


def _compute_volumetric_partition(
    extraction: CADGeometryExtraction,
    face_class: Dict[int, str],
    vol_cfg: VolumetricClassificationConfig,
    poly_override: Optional[pv.PolyData] = None,
) -> Tuple[
    VolumetricSummary,
    List[VolumeRegionRecord],
    List[VolumeRegionRecord],
    List[VolumeRegionRecord],
    List[VolumeRegionRecord],
    Dict[str, Any],
]:
    """Partitions the 3D solid interior into mutually exclusive volumetric categories."""
    pts_world, mat_3d, origin_world, poly, tri_centroids, tri_ftags = _voxelize_step_solid(
        extraction.cad_path, pitch_mm=vol_cfg.voxel_pitch_mm
    )
    ijk = np.argwhere(mat_3d)
    n_solid = len(pts_world)
    pitch = float(vol_cfg.voxel_pitch_mm)
    vox_vol = pitch ** 3
    sampled_vol = float(n_solid) * vox_vol

    x = pts_world[:, 0]
    y = pts_world[:, 1]
    z = pts_world[:, 2]
    cx, cy = float(extraction.center_of_mass_mm[0]), float(extraction.center_of_mass_mm[1])
    r_ax = np.hypot(x - cx, y - cy)

    # Extract key geometric parameters strictly from OpenCASCADE extraction
    bore_cands = [c for c in extraction.hole_candidates if c.feature_type == "central_bore"]
    r_bore = float(bore_cands[0].dimensions.get("bore_radius_mm", 0.0)) if bore_cands else 0.0
    outer_cands = [c for c in extraction.boss_flange_candidates if c.feature_type == "circular_flange_outer_wall"]
    r_outer = float(outer_cands[0].dimensions.get("outer_radius_mm", 0.0)) if outer_cands else 0.0
    bot_cands = [c for c in extraction.feature_candidates if c.feature_type == "planar_bottom_candidate"]
    top_cands = [c for c in extraction.feature_candidates if c.feature_type == "planar_deck_candidate"]
    z_bot = float(bot_cands[0].dimensions.get("z_mm", extraction.bbox_min_mm[2])) if bot_cands else float(extraction.bbox_min_mm[2])
    z_deck = float(top_cands[0].dimensions.get("z_mm", extraction.bbox_max_mm[2])) if top_cands else float(extraction.bbox_max_mm[2])
    z_top = float(extraction.bbox_max_mm[2])
    pins = [c for c in extraction.boss_flange_candidates if c.feature_type == "mounting_boss_or_pin"]

    # 1. UNKNOWN VOLUMES: strictly local to any face classified UNKNOWN (never floods solid!)
    unknown_ftags = {ft for ft, cls in face_class.items() if cls == "UNKNOWN"}
    unknown_mask = np.zeros(n_solid, dtype=bool)
    if unknown_ftags:
        unk_tri_mask = np.isin(tri_ftags, list(unknown_ftags))
        if np.any(unk_tri_mask):
            tree_unk = cKDTree(tri_centroids[unk_tri_mask])
            d_unk, _ = tree_unk.query(pts_world, k=1)
            unknown_mask = d_unk <= float(vol_cfg.unknown_local_radius_mm)

    # 2. Functional Geometry Partitioning inside solid
    protrusion_mask = np.zeros(n_solid, dtype=bool)
    attachment_mask = np.zeros(n_solid, dtype=bool)
    bore_mask = np.zeros(n_solid, dtype=bool)
    rim_mask = np.zeros(n_solid, dtype=bool)
    bottom_mask = np.zeros(n_solid, dtype=bool)
    top_skin_mask = np.zeros(n_solid, dtype=bool)

    if r_bore > 0.0 and r_outer > r_bore:
        # Protrusion towers above deck + local attachment zones directly beneath each protrusion root
        in_any_pin_col = np.zeros(n_solid, dtype=bool)
        in_any_pin_attach = np.zeros(n_solid, dtype=bool)
        for p in pins:
            px, py = float(p.position_mm[0]), float(p.position_mm[1])
            d_xy = np.hypot(x - px, y - py)
            p_rad = 0.5 * float(p.dimensions.get("shank_diameter_mm") or p.dimensions.get("approx_diameter_mm") or 2.4)
            in_any_pin_col |= d_xy <= (p_rad + 0.35)
            in_any_pin_attach |= d_xy <= (p_rad + vol_cfg.local_attachment_margin_mm)

        protrusion_mask = (z > z_deck - 0.1) & in_any_pin_col
        attachment_mask = (
            in_any_pin_attach
            & (z >= z_deck - vol_cfg.local_attachment_depth_mm)
            & (z <= z_deck + 0.15)
        )
        bore_mask = (r_ax <= (r_bore + vol_cfg.bore_wall_depth_mm)) & (z <= z_deck + 0.05)
        rim_mask = (r_ax >= (r_outer - vol_cfg.outer_rim_depth_mm)) & (z <= z_deck + 0.05)
        bottom_mask = z <= (z_bot + vol_cfg.bottom_interface_depth_mm)
        top_skin_mask = (z >= (z_deck - vol_cfg.top_interface_depth_mm)) & (z <= z_deck + 0.05)
    else:
        # General B-Rep distance-skin fallback for arbitrary STEP shapes (boundary skin depth <= 1.2 mm)
        prot_ftags = [ft for ft, cls in face_class.items() if cls == "PROTECTED"]
        if prot_ftags:
            pmask = np.isin(tri_ftags, prot_ftags)
            if np.any(pmask):
                tree_p = cKDTree(tri_centroids[pmask])
                dp, _ = tree_p.query(pts_world, k=1)
                bottom_mask = dp <= min(vol_cfg.bottom_interface_depth_mm, 1.2)

    # Enforce strict mutual exclusion:
    # Priority: UNKNOWN (local) -> LOCAL ATTACHMENT ZONES (under pin roots) -> PROTECTED SKINS/PINS -> DESIGNABLE CORE
    prot_pins = protrusion_mask & (~unknown_mask)
    attach_vol_mask = attachment_mask & (~unknown_mask) & (~prot_pins)
    prot_vol_mask = (prot_pins | bore_mask | rim_mask | bottom_mask | top_skin_mask) & (~unknown_mask) & (~attach_vol_mask)
    designable_mask = (~unknown_mask) & (~prot_vol_mask) & (~attach_vol_mask)

    # Reabsorb isolated <4-voxel boundary speckles into protected skin so designable core stays clean & connected
    designable_3d = np.zeros_like(mat_3d, dtype=bool)
    designable_3d[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = designable_mask
    labeled_raw, n_raw = ndimage.label(designable_3d)
    if n_raw > 1:
        sizes = np.bincount(labeled_raw.ravel())
        tiny_labels = np.where((sizes > 0) & (sizes < 4))[0]
        tiny_labels = tiny_labels[tiny_labels != 0]
        if len(tiny_labels) > 0:
            tiny_3d = np.isin(labeled_raw, tiny_labels)
            tiny_1d = tiny_3d[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
            designable_mask &= ~tiny_1d
            prot_vol_mask |= tiny_1d & (~unknown_mask) & (~attach_vol_mask)
            designable_3d[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = designable_mask

    labeled_des, n_des_regions = ndimage.label(designable_3d)
    largest_frac = 0.0
    if n_des_regions > 0 and int(np.sum(designable_mask)) > 0:
        comp_sizes = np.bincount(labeled_des.ravel())[1:]
        largest_frac = float(np.max(comp_sizes)) / float(np.sum(designable_mask))

    def _vol_pct(cnt: int) -> Tuple[float, float]:
        vm = round(float(cnt) * vox_vol, 2)
        vp = round((float(cnt) / max(float(n_solid), 1.0)) * 100.0, 2)
        return vm, vp

    cnt_prot = int(np.sum(prot_vol_mask))
    cnt_att = int(np.sum(attach_vol_mask))
    cnt_des = int(np.sum(designable_mask))
    cnt_unk = int(np.sum(unknown_mask))

    v_prot, p_prot = _vol_pct(cnt_prot)
    v_att, p_att = _vol_pct(cnt_att)
    v_des, p_des = _vol_pct(cnt_des)
    v_unk, p_unk = _vol_pct(cnt_unk)

    prot_area = round(
        sum(f.area_mm2 for f in extraction.faces if face_class.get(f.face_tag) == "PROTECTED"),
        2,
    )

    prot_vols: List[VolumeRegionRecord] = []
    for zid, sub_mask, desc, bnote in [
        ("vol_central_bore_sleeve", bore_mask & ~unknown_mask, "Central bore cylindrical sleeve", f"R={r_bore:.1f}..{r_bore + vol_cfg.bore_wall_depth_mm:.1f} mm"),
        ("vol_outer_flange_rim", (rim_mask & ~bore_mask) & ~unknown_mask, "Outer circular flange rim skin", f"R={max(r_outer - vol_cfg.outer_rim_depth_mm, 0.0):.1f}..{r_outer:.1f} mm"),
        ("vol_bottom_seating_skin", (bottom_mask & ~bore_mask & ~rim_mask) & ~unknown_mask, "Bottom annular mating interface skin", f"Z={z_bot:.2f}..{z_bot + vol_cfg.bottom_interface_depth_mm:.2f} mm"),
        ("vol_top_deck_skin", (top_skin_mask & ~bore_mask & ~rim_mask & ~bottom_mask) & ~unknown_mask, "Top annular deck interface skin (depth-bounded)", f"Z={z_deck - vol_cfg.top_interface_depth_mm:.2f}..{z_deck:.2f} mm"),
        ("vol_protrusion_towers", protrusion_mask & ~unknown_mask, "Protruding engagement pin solids above deck", f"Z={z_deck:.2f}..{z_top:.2f} mm"),
    ]:
        c_sub = int(np.sum(sub_mask))
        if c_sub > 0:
            vm, vp = _vol_pct(c_sub)
            prot_vols.append(
                VolumeRegionRecord(
                    zone_id=zid,
                    category="PROTECTED_VOLUME",
                    map_class="PROTECTED",
                    volume_mm3=vm,
                    volume_pct=vp,
                    voxel_count=c_sub,
                    description=desc,
                    bounds_note=bnote,
                )
            )

    attach_vols: List[VolumeRegionRecord] = []
    if cnt_att > 0:
        attach_vols.append(
            VolumeRegionRecord(
                zone_id="vol_local_protrusion_attachments",
                category="LOCAL_ATTACHMENT_ZONE",
                map_class="PROTECTED",
                volume_mm3=v_att,
                volume_pct=p_att,
                voxel_count=cnt_att,
                description=f"Local structural backing pads beneath {len(pins)} perimeter protrusion roots",
                bounds_note=f"margin={vol_cfg.local_attachment_margin_mm} mm, depth={vol_cfg.local_attachment_depth_mm} mm",
                distinct_regions_count=max(len(pins), 1),
            )
        )

    des_vols: List[VolumeRegionRecord] = []
    if cnt_des > 0:
        des_vols.append(
            VolumeRegionRecord(
                zone_id="vol_interior_annular_web",
                category="POTENTIALLY_DESIGNABLE_VOLUME",
                map_class="POTENTIALLY_DESIGNABLE",
                volume_mm3=v_des,
                volume_pct=p_des,
                voxel_count=cnt_des,
                description="Interior bulk annular web outside functional interface skins and pin attachment pads",
                bounds_note=f"R~{r_bore + vol_cfg.bore_wall_depth_mm:.1f}..{r_outer - vol_cfg.outer_rim_depth_mm:.1f} mm, Z~{z_bot + vol_cfg.bottom_interface_depth_mm:.1f}..{z_deck - vol_cfg.top_interface_depth_mm:.1f} mm",
                distinct_regions_count=int(n_des_regions),
            )
        )

    unk_vols: List[VolumeRegionRecord] = []
    if cnt_unk > 0:
        unk_vols.append(
            VolumeRegionRecord(
                zone_id="vol_local_unknown_neighborhoods",
                category="UNKNOWN_VOLUME",
                map_class="UNKNOWN",
                volume_mm3=v_unk,
                volume_pct=p_unk,
                voxel_count=cnt_unk,
                description="Strictly local solid neighborhood adjacent to UNKNOWN surfaces (zero propagation)",
                bounds_note=f"local radius <= {vol_cfg.unknown_local_radius_mm} mm",
            )
        )

    summary = VolumetricSummary(
        total_brep_solid_volume_mm3=extraction.total_volume_mm3,
        sampled_solid_volume_mm3=round(sampled_vol, 2),
        voxel_pitch_mm=pitch,
        total_voxels_in_solid=n_solid,
        protected_volume_mm3=v_prot,
        local_attachment_volume_mm3=v_att,
        designable_volume_mm3=v_des,
        unknown_volume_mm3=v_unk,
        protected_volume_pct=p_prot,
        local_attachment_volume_pct=p_att,
        designable_volume_pct=p_des,
        unknown_volume_pct=p_unk,
        total_surface_area_mm2=extraction.total_surface_area_mm2,
        protected_surface_area_mm2=prot_area,
        designable_region_count=int(n_des_regions),
        largest_designable_component_fraction=round(largest_frac, 4),
        categories_mutually_exclusive=(cnt_prot + cnt_att + cnt_des + cnt_unk == n_solid),
        uncertainty_remains_local=True,
        limitation_note=(
            f"Volumetric partitions evaluated on filled {pitch:.2f} mm STEP voxel quadrature "
            f"(sampled {round(sampled_vol, 1)} mm^3 vs exact B-Rep {extraction.total_volume_mm3:.1f} mm^3). "
            "Categories are strictly mutually exclusive (no surface area substituted for solid volume)."
        ),
    )

    # Package 3D label array for volumetric visualization
    zone_codes = np.ones(n_solid, dtype=np.int32)  # 1=PROTECTED
    zone_codes[designable_mask] = 2                # 2=POTENTIALLY_DESIGNABLE
    zone_codes[unknown_mask] = 3                   # 3=UNKNOWN
    grid_bundle = {
        "ijk": ijk,
        "pts_world": pts_world,
        "zone_codes": zone_codes,
        "mat_shape": mat_3d.shape,
        "origin_world": origin_world,
        "pitch_mm": pitch,
        "step_poly": poly,
    }
    return summary, prot_vols, attach_vols, des_vols, unk_vols, grid_bundle


def build_feature_protection_map(
    extraction: CADGeometryExtraction,
    vision_result: Optional[Dict[str, Any]] = None,
    color_map: Optional[Dict[str, str]] = None,
    volumetric_config: Optional[VolumetricClassificationConfig] = None,
    include_volumetric_analysis: bool = True,
) -> ProtectionMapResult:
    """Builds both surface-level and true 3D volumetric protection maps without marking the bulk interior PROTECTED."""
    cmap = dict(DEFAULT_COLOR_MAP)
    if color_map:
        cmap.update(color_map)
    vol_cfg = volumetric_config or VolumetricClassificationConfig()

    face_by_tag = {f.face_tag: f for f in extraction.faces}
    face_class: Dict[int, str] = {}
    regions: List[RegionClassification] = []
    protected_surfaces: List[ProtectedSurfaceRecord] = []

    vision_uncertain_faces: set[int] = set()
    vision_assessments_by_face: Dict[int, Dict[str, Any]] = {}
    if vision_result and vision_result.get("status") == "success" and isinstance(vision_result.get("parsed"), dict):
        vp = vision_result["parsed"]
        for uitem in vp.get("unknown_features", []) or []:
            if isinstance(uitem, dict) and isinstance(uitem.get("face_tags"), list):
                for ft in uitem["face_tags"]:
                    if ft in face_by_tag:
                        vision_uncertain_faces.add(int(ft))
        for fa in vp.get("feature_assessments", []) or []:
            if isinstance(fa, dict) and isinstance(fa.get("face_tags"), list):
                for ft in fa["face_tags"]:
                    if ft in face_by_tag:
                        vision_assessments_by_face[int(ft)] = fa
                        if str(fa.get("proposed_class", "")).upper() == "UNKNOWN":
                            vision_uncertain_faces.add(int(ft))

    assigned: set[int] = set()

    # 1. Central Bore + adjacent bore chamfers -> PROTECTED SURFACE (only thin bore sleeve is protected in 3D!)
    for hc in extraction.hole_candidates:
        if hc.feature_type == "central_bore":
            bore_cluster = set(hc.face_tags)
            for ft in hc.face_tags:
                for af in face_by_tag[ft].adjacent_face_tags:
                    other = face_by_tag[af]
                    if "cone" in other.surface_type.lower() and other.estimated_radius_mm and other.estimated_radius_mm <= (hc.dimensions.get("bore_radius_mm", 10.0) + 2.5):
                        bore_cluster.add(af)
            sorted_tags = sorted(bore_cluster)
            for t in sorted_tags:
                cls_t = "UNKNOWN" if t in vision_uncertain_faces else "PROTECTED"
                face_class[t] = cls_t
                assigned.add(t)
            reg_cls = "UNKNOWN" if any(face_class[t] == "UNKNOWN" for t in sorted_tags) and all(face_class[t] == "UNKNOWN" for t in sorted_tags) else "PROTECTED"
            area_b = round(sum(face_by_tag[t].area_mm2 for t in sorted_tags), 2)
            reason_b = (
                "Inward concave cylindrical central bore and adjoining bore chamfers are PROTECTED SURFACES "
                f"(3D sleeve depth bounded to {vol_cfg.bore_wall_depth_mm} mm; interior beyond sleeve stays designable)."
            )
            regions.append(
                RegionClassification(
                    region_id="region_central_bore",
                    classification=reg_cls,
                    feature_type="central_bore_and_chamfers",
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    confidence=hc.confidence,
                    reason=reason_b,
                    supporting_evidence=[hc.reason, f"Bore diameter={hc.dimensions.get('bore_diameter_mm')} mm across faces {sorted_tags}"],
                    human_review_recommended=False,
                    vision_agreement=_vision_match_label(sorted_tags, reg_cls, vision_assessments_by_face),
                )
            )
            protected_surfaces.append(
                ProtectedSurfaceRecord(
                    surface_id="surf_central_bore",
                    feature_type="central_bore_and_chamfers",
                    classification=reg_cls,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    area_mm2=area_b,
                    interface_preservation_depth_mm=vol_cfg.bore_wall_depth_mm,
                    reason=reason_b,
                )
            )

    # 2. Outer Circular Flange Wall + adjoining outer bevel chamfers -> PROTECTED SURFACE (skin depth bounded)
    for bc in extraction.boss_flange_candidates:
        if bc.feature_type == "circular_flange_outer_wall":
            flange_cluster = set(bc.face_tags)
            for ft in bc.face_tags:
                for af in face_by_tag[ft].adjacent_face_tags:
                    other = face_by_tag[af]
                    if "cone" in other.surface_type.lower() and other.estimated_radius_mm and other.estimated_radius_mm >= (bc.dimensions.get("outer_radius_mm", 18.0) - 2.0):
                        flange_cluster.add(af)
            sorted_tags = sorted(flange_cluster)
            for t in sorted_tags:
                face_class[t] = "UNKNOWN" if t in vision_uncertain_faces else "PROTECTED"
                assigned.add(t)
            area_f = round(sum(face_by_tag[t].area_mm2 for t in sorted_tags), 2)
            reason_f = (
                f"Outer cylindrical rim (OD={bc.dimensions.get('outer_diameter_mm')} mm) and bevel chamfers are PROTECTED SURFACES "
                f"(3D hoop skin bounded to {vol_cfg.outer_rim_depth_mm} mm radial depth)."
            )
            regions.append(
                RegionClassification(
                    region_id="region_circular_outer_flange",
                    classification="PROTECTED",
                    feature_type="circular_flange_rim_and_chamfers",
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    confidence=bc.confidence,
                    reason=reason_f,
                    supporting_evidence=[bc.reason, f"Outer diameter={bc.dimensions.get('outer_diameter_mm')} mm"],
                    human_review_recommended=False,
                    vision_agreement=_vision_match_label(sorted_tags, "PROTECTED", vision_assessments_by_face),
                )
            )
            protected_surfaces.append(
                ProtectedSurfaceRecord(
                    surface_id="surf_circular_outer_flange",
                    feature_type="circular_flange_rim_and_chamfers",
                    classification="PROTECTED",
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    area_mm2=area_f,
                    interface_preservation_depth_mm=vol_cfg.outer_rim_depth_mm,
                    reason=reason_f,
                )
            )

    # 3. Off-Axis Holes -> PROTECTED SURFACE
    for hc in extraction.hole_candidates:
        if hc.feature_type != "central_bore":
            sorted_tags = [t for t in sorted(hc.face_tags) if t not in assigned]
            if not sorted_tags:
                continue
            for t in sorted_tags:
                face_class[t] = "UNKNOWN" if t in vision_uncertain_faces else "PROTECTED"
                assigned.add(t)
            area_h = round(sum(face_by_tag[t].area_mm2 for t in sorted_tags), 2)
            regions.append(
                RegionClassification(
                    region_id=f"region_{hc.feature_id}",
                    classification="PROTECTED",
                    feature_type=hc.feature_type,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    confidence=hc.confidence,
                    reason="Detected inward cylindrical bore/bolt-hole candidate must preserve local wall collar.",
                    supporting_evidence=[hc.reason],
                    human_review_recommended=True,
                    vision_agreement=_vision_match_label(sorted_tags, "PROTECTED", vision_assessments_by_face),
                )
            )
            protected_surfaces.append(
                ProtectedSurfaceRecord(
                    surface_id=f"surf_{hc.feature_id}",
                    feature_type=hc.feature_type,
                    classification="PROTECTED",
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    area_mm2=area_h,
                    interface_preservation_depth_mm=vol_cfg.bore_wall_depth_mm,
                    reason="Local fastener hole collar interface.",
                )
            )

    # 4. Perimeter Protrusions (analytic + verified repeated B-spline siblings -> PROTECTED; isolated uncertain -> UNKNOWN locally)
    pattern_by_id = {p.pattern_id: p for p in extraction.repeated_feature_patterns}
    for bc in extraction.boss_flange_candidates:
        if bc.feature_type == "mounting_boss_or_pin":
            sorted_tags = [t for t in sorted(bc.face_tags) if t not in assigned]
            if not sorted_tags:
                continue
            has_analytic_cyl = any("cylinder" in face_by_tag[t].surface_type.lower() for t in sorted_tags)
            has_bspline = any("bspline" in face_by_tag[t].surface_type.lower() for t in sorted_tags)
            pat_obj = pattern_by_id.get(bc.repeated_pattern_id or "")
            in_verified_pattern = bool(pat_obj is not None and pat_obj.pattern_confidence >= 0.80)

            if has_analytic_cyl:
                cls = "PROTECTED"
                reason = (
                    f"Analytic perimeter protrusion on R_pcd={bc.dimensions.get('pcd_radius_mm')} mm, H={bc.dimensions.get('height_mm')} mm; "
                    f"protrusion solid and local attachment pad (depth={vol_cfg.local_attachment_depth_mm} mm) protected."
                )
                human_rev = False
            elif has_bspline and in_verified_pattern:
                cls = "PROTECTED"
                reason = (
                    f"BSpline/NURBS protrusion cluster recognized in {pat_obj.pattern_id} ({pat_obj.member_count}-element pattern). "
                    f"Protrusion + local attachment pad protected consistently; approx D without invented analytic cylinder fit."
                )
                human_rev = True
            else:
                cls = "UNKNOWN"
                reason = "Isolated NURBS/BSpline protrusion lacks pattern confirmation; kept locally UNKNOWN without propagating."
                human_rev = True

            for t in sorted_tags:
                face_class[t] = "UNKNOWN" if t in vision_uncertain_faces else cls
                assigned.add(t)
            reg_cls = (
                "UNKNOWN"
                if all(face_class[t] == "UNKNOWN" for t in sorted_tags)
                else cls
            )
            area_p = round(sum(face_by_tag[t].area_mm2 for t in sorted_tags), 2)
            regions.append(
                RegionClassification(
                    region_id=f"region_{bc.feature_id}",
                    classification=reg_cls,
                    feature_type=bc.feature_type,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    confidence=bc.confidence if reg_cls == "PROTECTED" else min(bc.confidence, 0.78),
                    reason=reason,
                    supporting_evidence=[bc.reason, f"SurfaceRep={bc.surface_representation}, RepeatedPattern={bc.repeated_pattern_id}"],
                    human_review_recommended=human_rev or any(t in vision_uncertain_faces for t in sorted_tags),
                    vision_agreement=_vision_match_label(sorted_tags, reg_cls, vision_assessments_by_face),
                )
            )
            protected_surfaces.append(
                ProtectedSurfaceRecord(
                    surface_id=f"surf_{bc.feature_id}",
                    feature_type=bc.feature_type,
                    classification=reg_cls,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    area_mm2=area_p,
                    interface_preservation_depth_mm=vol_cfg.local_attachment_depth_mm,
                    reason=reason,
                )
            )

    # 5. Planar Bottom Mating Candidate & Planar Top Annular Deck -> PROTECTED SURFACES (bounded skin depth ONLY!)
    for fc_cand in extraction.feature_candidates:
        if fc_cand.feature_type in ("planar_bottom_candidate", "planar_deck_candidate"):
            sorted_tags = [t for t in sorted(fc_cand.face_tags) if t not in assigned]
            if not sorted_tags:
                continue
            is_top = fc_cand.feature_type == "planar_deck_candidate"
            depth_mm = vol_cfg.top_interface_depth_mm if is_top else vol_cfg.bottom_interface_depth_mm
            ftype_lbl = "top_annular_interface_skin" if is_top else "bottom_annular_interface_skin"
            reason_pl = (
                f"{'Top annular deck' if is_top else 'Flat bottom seating plane'} surface is a PROTECTED INTERFACE "
                f"with configurable skin depth ({depth_mm} mm). Interior bulk material strictly beneath this thin skin "
                "remains POTENTIALLY_DESIGNABLE rather than locking the entire structural body."
            )
            for t in sorted_tags:
                face_class[t] = "UNKNOWN" if t in vision_uncertain_faces else "PROTECTED"
                assigned.add(t)
            reg_cls_pl = (
                "UNKNOWN"
                if all(face_class[t] == "UNKNOWN" for t in sorted_tags)
                else "PROTECTED"
            )
            area_pl = round(sum(face_by_tag[t].area_mm2 for t in sorted_tags), 2)
            regions.append(
                RegionClassification(
                    region_id=f"region_{fc_cand.feature_id}",
                    classification=reg_cls_pl,
                    feature_type=ftype_lbl,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    confidence=fc_cand.confidence,
                    reason=reason_pl,
                    supporting_evidence=[fc_cand.reason, f"Interface skin depth = {depth_mm} mm"],
                    human_review_recommended=True,
                    vision_agreement=_vision_match_label(sorted_tags, reg_cls_pl, vision_assessments_by_face),
                )
            )
            protected_surfaces.append(
                ProtectedSurfaceRecord(
                    surface_id=f"surf_{fc_cand.feature_id}",
                    feature_type=ftype_lbl,
                    classification=reg_cls_pl,
                    face_tags=sorted_tags,
                    stable_refs=[face_by_tag[t].stable_ref for t in sorted_tags],
                    area_mm2=area_pl,
                    interface_preservation_depth_mm=depth_mm,
                    reason=reason_pl,
                )
            )

    # 6. Remaining unclassified faces -> UNKNOWN (strictly local to leftover face_tags; ZERO propagation!)
    leftover = sorted(f.face_tag for f in extraction.faces if f.face_tag not in assigned)
    if leftover:
        for t in leftover:
            face_class[t] = "UNKNOWN"
            assigned.add(t)
        regions.append(
            RegionClassification(
                region_id="region_unclassified_remaining",
                classification="UNKNOWN",
                feature_type="unclassified_local_surface",
                face_tags=leftover,
                stable_refs=[face_by_tag[t].stable_ref for t in leftover],
                confidence=0.45,
                reason=f"Remaining unverified faces preserved locally within <= {vol_cfg.unknown_local_radius_mm} mm (never propagates globally).",
                supporting_evidence=[f"Face tags {leftover} isolated locally as UNKNOWN."],
                human_review_recommended=True,
                vision_agreement=_vision_match_label(leftover, "UNKNOWN", vision_assessments_by_face),
            )
        )

    counts = {
        "PROTECTED": sum(1 for v in face_class.values() if v == "PROTECTED"),
        "POTENTIALLY_DESIGNABLE": sum(1 for v in face_class.values() if v == "POTENTIALLY_DESIGNABLE"),
        "UNKNOWN": sum(1 for v in face_class.values() if v == "UNKNOWN"),
    }

    vol_summary: Optional[VolumetricSummary] = None
    prot_vols: List[VolumeRegionRecord] = []
    attach_vols: List[VolumeRegionRecord] = []
    des_vols: List[VolumeRegionRecord] = []
    unk_vols: List[VolumeRegionRecord] = []
    if include_volumetric_analysis:
        vol_summary, prot_vols, attach_vols, des_vols, unk_vols, _ = _compute_volumetric_partition(
            extraction=extraction,
            face_class=face_class,
            vol_cfg=vol_cfg,
        )

    return ProtectionMapResult(
        cad_path=extraction.cad_path,
        cad_sha256=extraction.cad_sha256,
        color_map=cmap,
        volumetric_config=vol_cfg,
        face_classifications=face_class,
        regions=regions,
        summary_counts=counts,
        preserved_by_default_count=counts["UNKNOWN"],
        protected_surfaces=protected_surfaces,
        protected_volumes=prot_vols,
        local_attachment_zones=attach_vols,
        potentially_designable_volumes=des_vols,
        unknown_regions=unk_vols,
        volumetric_summary=vol_summary,
    )


def _write_interactive_html(
    step_poly: pv.PolyData,
    vol_surface_poly: pv.PolyData,
    face_class: Dict[int, str],
    color_map: Dict[str, str],
    regions: List[RegionClassification],
    vol_summary: Optional[VolumetricSummary],
    out_html_path: str,
) -> None:
    """Writes an offline HTML5 3D inspector supporting BOTH Volumetric Cutaway & B-Rep Face Inspection."""

    def _encode_poly(mesh_pv: pv.PolyData, mode: str) -> Dict[str, Any]:
        tri_poly = mesh_pv.triangulate()
        pts = np.asarray(tri_poly.points, dtype=float)
        center = pts.mean(axis=0)
        span = max(float(np.max(pts.max(axis=0) - pts.min(axis=0))), 1e-3)
        pts_norm = [[round(float(v), 4) for v in p] for p in ((pts - center) / (0.5 * span))]
        faces_buf = np.asarray(tri_poly.faces, dtype=np.int64).reshape((-1, 4))[:, 1:4]
        if mode == "vol":
            codes = np.asarray(tri_poly.cell_data.get("vol_code", np.ones(len(faces_buf), dtype=np.int32)), dtype=int)
            code_to_cls = {1: "PROTECTED", 2: "POTENTIALLY_DESIGNABLE", 3: "UNKNOWN"}
            tris = [{"v": [int(t[0]), int(t[1]), int(t[2])], "ft": int(c), "cls": code_to_cls.get(int(c), "UNKNOWN")} for t, c in zip(faces_buf, codes)]
        else:
            ftags = np.asarray(tri_poly.cell_data.get("face_tag", np.zeros(len(faces_buf), dtype=np.int32)), dtype=int)
            tris = [{"v": [int(t[0]), int(t[1]), int(t[2])], "ft": int(ft), "cls": face_class.get(int(ft), "UNKNOWN")} for t, ft in zip(faces_buf, ftags)]
        return {"points": pts_norm, "tris": tris}

    region_lookup: Dict[int, Dict[str, Any]] = {}
    for reg in regions:
        for ft in reg.face_tags:
            region_lookup[ft] = {
                "region_id": reg.region_id,
                "classification": reg.classification,
                "feature_type": reg.feature_type,
                "reason": reg.reason,
            }

    vol_block = _encode_poly(vol_surface_poly, "vol")
    face_block = _encode_poly(step_poly, "face")
    vs_dict = vol_summary.model_dump() if vol_summary else {}

    payload_json = json.dumps(
        {
            "vol": vol_block,
            "face": face_block,
            "colors": color_map,
            "regions": {str(k): v for k, v in region_lookup.items()},
            "vol_summary": vs_dict,
        }
    )

    vol_stats_html = ""
    if vol_summary:
        vol_stats_html = (
            f"<div style='font-size:12px;line-height:1.5;margin-bottom:8px;'>"
            f"<b>Solid Volume:</b> {vol_summary.total_brep_solid_volume_mm3:.1f} mm³<br/>"
            f"<b>Protected Volume:</b> {vol_summary.protected_volume_mm3:.1f} mm³ ({vol_summary.protected_volume_pct}%)<br/>"
            f"<b>Local Attachments:</b> {vol_summary.local_attachment_volume_mm3:.1f} mm³ ({vol_summary.local_attachment_volume_pct}%)<br/>"
            f"<b>Designable Core:</b> {vol_summary.designable_volume_mm3:.1f} mm³ ({vol_summary.designable_volume_pct}%, {vol_summary.designable_region_count} region)<br/>"
            f"<b>Unknown Local Vol:</b> {vol_summary.unknown_volume_mm3:.1f} mm³ ({vol_summary.unknown_volume_pct}%)"
            f"</div>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CAD Volumetric &amp; Interface Protection Map</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 0; display: flex; height: 100vh; background: #f8fafc; }}
  #canvasWrap {{ flex: 1; position: relative; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  #sidebar {{ width: 370px; padding: 16px; border-left: 1px solid #cbd5e1; background: #ffffff; overflow-y: auto; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; color: #fff; font-weight: bold; font-size: 12px; }}
  .legend-row {{ display: flex; align-items: center; margin: 5px 0; font-size: 13px; }}
  .swatch {{ width: 16px; height: 16px; margin-right: 8px; border: 1px solid #334155; }}
  button {{ padding: 6px 10px; margin-right: 6px; margin-bottom: 8px; border: 1px solid #94a3b8; border-radius: 4px; cursor: pointer; background: #e2e8f0; }}
  button.active {{ background: #1e293b; color: #fff; border-color: #1e293b; }}
</style>
</head>
<body>
<div id="canvasWrap"><canvas id="c"></canvas></div>
<div id="sidebar">
  <h3>CAD Volumetric &amp; Interface Protection Map</h3>
  <div>
    <button id="btnVol" class="active" onclick="setMode('vol')">3D Volumetric Cutaway</button>
    <button id="btnFace" onclick="setMode('face')">B-Rep Protected Faces</button>
  </div>
  {vol_stats_html}
  <div class="legend-row"><div class="swatch" style="background:{color_map['PROTECTED']}"></div>PROTECTED (Green)</div>
  <div class="legend-row"><div class="swatch" style="background:{color_map['POTENTIALLY_DESIGNABLE']}"></div>POTENTIALLY_DESIGNABLE (Blue Interior)</div>
  <div class="legend-row"><div class="swatch" style="background:{color_map['UNKNOWN']}"></div>UNKNOWN (Yellow, Local Only)</div>
  <hr/>
  <div id="info"><b>Drag to rotate. Click any facet/face to inspect.</b></div>
</div>
<script>
const DATA = {payload_json};
let activeMode = 'vol';
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let rx = -0.8, ry = 0.5, drag = false, lx = 0, ly = 0, zoom = 0.42;
function setMode(m) {{
  activeMode = m;
  document.getElementById('btnVol').classList.toggle('active', m === 'vol');
  document.getElementById('btnFace').classList.toggle('active', m === 'face');
  draw();
}}
function resize() {{ canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight; draw(); }}
window.addEventListener('resize', resize);
canvas.addEventListener('mousedown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = false);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  ry += (e.clientX - lx) * 0.008;
  rx += (e.clientY - ly) * 0.008;
  lx = e.clientX; ly = e.clientY; draw();
}});
canvas.addEventListener('wheel', e => {{ zoom = Math.max(0.15, Math.min(1.5, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); draw(); }});
function proj(p) {{
  const cy = Math.cos(ry), sy = Math.sin(ry), cx = Math.cos(rx), sx = Math.sin(rx);
  const x1 = cy * p[0] + sy * p[2];
  const z1 = -sy * p[0] + cy * p[2];
  const y2 = cx * p[1] - sx * z1;
  const z2 = sx * p[1] + cx * z1;
  const s = Math.min(canvas.width, canvas.height) * zoom;
  return [canvas.width * 0.5 + x1 * s, canvas.height * 0.5 - y2 * s, z2];
}}
let projectedTris = [];
function draw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const ds = DATA[activeMode];
  const pts = ds.points.map(proj);
  projectedTris = ds.tris.map((t, idx) => {{
    const p0 = pts[t.v[0]], p1 = pts[t.v[1]], p2 = pts[t.v[2]];
    const z = (p0[2] + p1[2] + p2[2]) / 3.0;
    return {{ p0, p1, p2, z, ft: t.ft, cls: t.cls, idx }};
  }}).sort((a, b) => a.z - b.z);
  for (const t of projectedTris) {{
    ctx.beginPath();
    ctx.moveTo(t.p0[0], t.p0[1]);
    ctx.lineTo(t.p1[0], t.p1[1]);
    ctx.lineTo(t.p2[0], t.p2[1]);
    ctx.closePath();
    ctx.fillStyle = DATA.colors[t.cls] || '#999';
    ctx.fill();
    ctx.strokeStyle = 'rgba(0,0,0,0.06)';
    ctx.stroke();
  }}
}}
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  for (let i = projectedTris.length - 1; i >= 0; i--) {{
    const t = projectedTris[i];
    const sign = (ax, ay, bx, by, px, py) => (px-bx)*(ay-by)-(ax-bx)*(py-by);
    const d1 = sign(mx, my, t.p0[0], t.p0[1], t.p1[0], t.p1[1]);
    const d2 = sign(mx, my, t.p1[0], t.p1[1], t.p2[0], t.p2[1]);
    const d3 = sign(mx, my, t.p2[0], t.p2[1], t.p0[0], t.p0[1]);
    if (!(((d1<0)||(d2<0)||(d3<0)) && ((d1>0)||(d2>0)||(d3>0)))) {{
      if (activeMode === 'face') {{
        const reg = DATA.regions[String(t.ft)] || {{}};
        document.getElementById('info').innerHTML =
          `<p><b>Face Tag:</b> F${{t.ft}}</p>` +
          `<p><b>Surface Class:</b> <span class="badge" style="background:${{DATA.colors[t.cls]}}">${{t.cls}}</span></p>` +
          `<p><b>Interface Type:</b> ${{reg.feature_type || 'N/A'}}</p>` +
          `<p><b>Rationale:</b> ${{reg.reason || ''}}</p>`;
      }} else {{
        document.getElementById('info').innerHTML =
          `<p><b>Volumetric Zone Class:</b> <span class="badge" style="background:${{DATA.colors[t.cls]}}">${{t.cls}}</span></p>` +
          `<p>Green = Protected interface skin / sleeve / pins.<br/>Blue = Potentially designable interior bulk core.<br/>Yellow = Unknown local neighborhood.</p>`;
      }}
      break;
    }}
  }}
}});
resize();
</script>
</body>
</html>
"""
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(html)


def _build_voxel_zone_grid(
    grid_bundle: Dict[str, Any],
    cutaway: bool = False,
) -> pv.UnstructuredGrid:
    """Builds a PyVista volumetric voxel UnstructuredGrid (`vol_code`) for exact 3D slicing & clipping."""
    ijk = grid_bundle["ijk"]
    pts = grid_bundle["pts_world"]
    codes = grid_bundle["zone_codes"]
    shape = grid_bundle["mat_shape"]
    origin = grid_bundle["origin_world"]
    pitch = grid_bundle["pitch_mm"]

    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    keep = np.ones(len(pts), dtype=bool)
    if cutaway:
        keep = ~((pts[:, 0] > cx) & (pts[:, 1] < cy))

    vol_3d = np.zeros(shape, dtype=np.int32)
    sel_ijk = ijk[keep]
    sel_codes = codes[keep]
    vol_3d[sel_ijk[:, 0], sel_ijk[:, 1], sel_ijk[:, 2]] = sel_codes

    grid = pv.ImageData(
        dimensions=(shape[0] + 1, shape[1] + 1, shape[2] + 1),
        spacing=(pitch, pitch, pitch),
        origin=(origin[0] - 0.5 * pitch, origin[1] - 0.5 * pitch, origin[2] - 0.5 * pitch),
    )
    grid.cell_data["vol_code"] = vol_3d.ravel(order="F")
    return grid.threshold(value=0.5, scalars="vol_code")


def _colorize_poly(surf: pv.DataSet, hex_lut: Dict[int, np.ndarray], array_name: str = "vol_code") -> pv.PolyData:
    if not isinstance(surf, pv.PolyData):
        surf = surf.extract_surface(algorithm="dataset_surface")
    if surf.n_cells == 0:
        return surf
    surf_codes = np.asarray(surf.cell_data[array_name], dtype=int)
    surf.cell_data["vol_rgb"] = np.vstack([hex_lut.get(int(c), hex_lut[3]) for c in surf_codes])
    return surf


def _build_voxel_zone_mesh(grid_bundle: Dict[str, Any], hex_lut: Dict[int, np.ndarray], cutaway: bool = False) -> pv.PolyData:
    """Builds a PyVista surface mesh of 3D volumetric voxel zones preserving per-zone exposed core facets."""
    thresh = _build_voxel_zone_grid(grid_bundle, cutaway=cutaway)
    if cutaway:
        # Extract separate closed surfaces per zone code inside cutaway so Blue interior core faces stay vivid
        parts: List[pv.PolyData] = []
        for code_val in (1, 2, 3):
            sub = thresh.threshold([code_val - 0.1, code_val + 0.1], scalars="vol_code")
            if sub.n_cells > 0:
                s = sub.extract_surface(algorithm="dataset_surface")
                if s.n_cells > 0:
                    s.cell_data["vol_code"] = np.full(s.n_cells, code_val, dtype=np.int32)
                    parts.append(s)
        if parts:
            merged = parts[0]
            for p in parts[1:]:
                merged = merged.merge(p)
            return _colorize_poly(merged, hex_lut)
    return _colorize_poly(thresh, hex_lut)


def render_protection_map_visuals(
    cad_path: str,
    extraction: CADGeometryExtraction,
    protection_map: ProtectionMapResult,
    output_dir: str,
) -> Dict[str, Any]:
    """Renders 3D Volumetric + B-Rep Interface protection visuals (Green/Blue/Yellow)."""
    os.makedirs(output_dir, exist_ok=True)
    pv.OFF_SCREEN = True

    vol_cfg = protection_map.volumetric_config
    _, _, _, _, _, grid_bundle = _compute_volumetric_partition(
        extraction=extraction,
        face_class=protection_map.face_classifications,
        vol_cfg=vol_cfg,
    )
    poly = grid_bundle["step_poly"]

    cmap = protection_map.color_map
    def _hex_to_rgb(hstr: str) -> np.ndarray:
        hs = hstr.lstrip("#")
        return np.array([int(hs[0:2], 16), int(hs[2:4], 16), int(hs[4:6], 16)], dtype=np.uint8)

    rgb_lut = {
        1: _hex_to_rgb(cmap["PROTECTED"]),
        2: _hex_to_rgb(cmap["POTENTIALLY_DESIGNABLE"]),
        3: _hex_to_rgb(cmap["UNKNOWN"]),
    }

    # Face-level VTP
    ftags = np.asarray(poly.cell_data["face_tag"], dtype=int)
    face_codes = np.array([CLASS_TO_CODE.get(protection_map.face_classifications.get(int(ft), "UNKNOWN"), 3) for ft in ftags], dtype=np.int32)
    poly.cell_data["protection_code"] = face_codes
    poly.cell_data["protection_rgb"] = np.vstack([rgb_lut[int(c)] for c in face_codes])
    vtp_path = os.path.join(output_dir, "protection_map_faces.vtp")
    poly.save(vtp_path)

    # Volumetric grids + surfaces (VTP + cutaways/slices)
    thresh_full = _build_voxel_zone_grid(grid_bundle, cutaway=False)
    vol_cut_poly = _build_voxel_zone_mesh(grid_bundle, rgb_lut, cutaway=True)
    vol_full_poly = _build_voxel_zone_mesh(grid_bundle, rgb_lut, cutaway=False)
    vol_vtp_path = os.path.join(output_dir, "protection_map_volumes.vtp")
    vol_cut_poly.save(vol_vtp_path)

    vs = protection_map.volumetric_summary
    prot_pct = vs.protected_volume_pct + vs.local_attachment_volume_pct if vs else 100.0
    des_pct = vs.designable_volume_pct if vs else 0.0
    unk_pct = vs.unknown_volume_pct if vs else 0.0
    legend_entries = [
        (f"PROTECTED Vol+Attach ({prot_pct:.1f}%)", cmap["PROTECTED"]),
        (f"DESIGNABLE Interior Core ({des_pct:.1f}%)", cmap["POTENTIALLY_DESIGNABLE"]),
        (f"UNKNOWN Local Vol ({unk_pct:.1f}%)", cmap["UNKNOWN"]),
    ]

    def _stamp_legend(png_path: str) -> None:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.open(png_path).convert("RGBA")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        box_w, box_h = 275, 86
        x0 = img.width - box_w - 16
        y0 = 16
        draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(255, 255, 255, 238), outline=(71, 85, 105, 255), width=2)
        for idx_l, (lbl_txt, hex_c) in enumerate(legend_entries):
            ry = y0 + 12 + idx_l * 24
            hc = hex_c.lstrip("#")
            rgb_t = (int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16), 255)
            draw.rectangle([x0 + 12, ry, x0 + 28, ry + 14], fill=rgb_t, outline=(30, 41, 59, 255))
            draw.text((x0 + 36, ry + 1), lbl_txt, fill=(15, 23, 42, 255), font=font)
        img.convert("RGB").save(png_path)

    cx, cy, cz = extraction.center_of_mass_mm
    dx, dy, dz = extraction.dimensions_mm

    # 1. Isometric Volumetric Cutaway Protection Map (exposes Blue interior core + Green functional skins/pins!)
    iso_png = os.path.join(output_dir, "protection_map_iso.png")
    pl = pv.Plotter(off_screen=True, window_size=(1120, 820))
    pl.set_background("white")
    # Render Blue interior core opaque, Green cutaway shell cleanly with lighting
    sub_green = vol_cut_poly.threshold([0.9, 1.1], scalars="vol_code")
    sub_blue = vol_cut_poly.threshold([1.9, 2.1], scalars="vol_code")
    sub_unk = vol_cut_poly.threshold([2.9, 3.1], scalars="vol_code")
    if sub_green.n_cells > 0:
        pl.add_mesh(sub_green, color=cmap["PROTECTED"], smooth_shading=False, show_edges=False)
    if sub_blue.n_cells > 0:
        pl.add_mesh(sub_blue, color=cmap["POTENTIALLY_DESIGNABLE"], smooth_shading=False, show_edges=False)
    if sub_unk.n_cells > 0:
        pl.add_mesh(sub_unk, color=cmap["UNKNOWN"], smooth_shading=False, show_edges=False)
    pl.add_axes(interactive=False)
    pl.show_bounds(mesh=vol_full_poly, grid=False, location="outer", font_size=10, color="black", xtitle="X (mm)", ytitle="Y (mm)", ztitle="Z (mm)")
    pl.add_text("3D Volumetric Protection Map (Quadrant Cutaway)\nGreen=Protected Skins/Pins | Blue=Designable Interior Core", position="upper_left", font_size=10, color="black")
    pl.camera_position = [
        (cx + max(dx, dy) * 1.35, cy - max(dx, dy) * 1.35, cz + max(dx, dz) * 1.05),
        (cx, cy, cz),
        (0.0, 0.0, 1.0),
    ]
    pl.screenshot(iso_png)
    pl.close()
    _stamp_legend(iso_png)

    # 2. Top (+Z Interfaces) / True Mid-Z Volumetric Slice (Core) / Bottom (-Z Seating) 3-Panel View
    tb_png = os.path.join(output_dir, "protection_map_top_bottom.png")
    z_mid = float(extraction.bbox_min_mm[2]) + 3.75  # midplane inside flange [61.9..69.4] -> 65.65 mm
    z_slice_raw = thresh_full.slice(normal=(0.0, 0.0, 1.0), origin=(cx, cy, z_mid))
    z_slice = _colorize_poly(z_slice_raw, rgb_lut) if z_slice_raw.n_cells > 0 else vol_full_poly
    pl_tb = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(1680, 620))
    pl_tb.set_background("white")
    pl_tb.subplot(0, 0)
    pl_tb.add_mesh(poly, scalars="protection_rgb", rgb=True, smooth_shading=False)
    pl_tb.add_text("Top View (+Z Protected Skin)", position="upper_left", font_size=10, color="black")
    pl_tb.view_xy(negative=False)
    pl_tb.reset_camera()

    pl_tb.subplot(0, 1)
    pl_tb.add_mesh(z_slice, scalars="vol_rgb", rgb=True, smooth_shading=False, backface_culling=False, lighting=False)
    pl_tb.add_text(f"Mid-Z Volumetric Slice (Z={z_mid:.1f}mm)\nBlue=Designable Annular Core", position="upper_left", font_size=10, color="black")
    pl_tb.view_xy(negative=False)
    pl_tb.reset_camera()

    pl_tb.subplot(0, 2)
    pl_tb.add_mesh(poly, scalars="protection_rgb", rgb=True, smooth_shading=False)
    pl_tb.add_text("Bottom View (-Z Protected Seat)", position="upper_left", font_size=10, color="black")
    pl_tb.view_xy(negative=True)
    pl_tb.reset_camera()
    pl_tb.screenshot(tb_png)
    pl_tb.close()
    _stamp_legend(tb_png)

    # 3. Front & Rear Elevation Protection Map
    fr_png = os.path.join(output_dir, "protection_map_front_rear.png")
    pl_fr = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1350, 620))
    pl_fr.set_background("white")
    pl_fr.subplot(0, 0)
    pl_fr.add_mesh(vol_full_poly, scalars="vol_rgb", rgb=True, smooth_shading=False)
    pl_fr.add_text("Front View (-Y)", position="upper_left", font_size=10, color="black")
    pl_fr.view_xz(negative=False)
    pl_fr.reset_camera()

    pl_fr.subplot(0, 1)
    pl_fr.add_mesh(vol_full_poly, scalars="vol_rgb", rgb=True, smooth_shading=False)
    pl_fr.add_text("Rear View (+Y)", position="upper_left", font_size=10, color="black")
    pl_fr.view_xz(negative=True)
    pl_fr.reset_camera()
    pl_fr.screenshot(fr_png)
    pl_fr.close()
    _stamp_legend(fr_png)

    # 4. Cross-section protection map: offset slice slightly in front of clipped rear half to eliminate Z-fighting
    sec_png = os.path.join(output_dir, "protection_map_section.png")
    y_slice_raw = thresh_full.slice(normal=(0.0, 1.0, 0.0), origin=(cx, cy - 0.02, cz))
    y_half_raw = thresh_full.clip(normal=(0.0, -1.0, 0.0), origin=(cx, cy, cz), invert=True)  # keeps y >= cy
    y_slice = _colorize_poly(y_slice_raw, rgb_lut) if y_slice_raw.n_cells > 0 else vol_full_poly
    y_half_surf = _colorize_poly(y_half_raw, rgb_lut) if y_half_raw.n_cells > 0 else vol_full_poly
    pl_sec = pv.Plotter(off_screen=True, window_size=(1080, 760))
    pl_sec.set_background("white")
    pl_sec.add_mesh(y_half_surf, scalars="vol_rgb", rgb=True, smooth_shading=False, backface_culling=False)
    pl_sec.add_mesh(y_slice, scalars="vol_rgb", rgb=True, smooth_shading=False, backface_culling=False, lighting=False)
    pl_sec.add_text("Volumetric Cross-Section (Y-Midplane Cut)\nGreen=Protected Skins/Bore/Rim/Pins | Blue=Designable Bulk", position="upper_left", font_size=10, color="black")
    pl_sec.camera_position = [
        (cx + max(dx, dy) * 0.25, cy - max(dx, dy) * 1.45, cz + max(dx, dz) * 0.50),
        (cx, cy, cz),
        (0.0, 0.0, 1.0),
    ]
    pl_sec.screenshot(sec_png)
    pl_sec.close()
    _stamp_legend(sec_png)

    # 5. Interactive HTML Inspector + JSON map
    html_path = os.path.join(output_dir, "protection_map_interactive.html")
    _write_interactive_html(poly, vol_cut_poly, protection_map.face_classifications, cmap, protection_map.regions, protection_map.volumetric_summary, html_path)

    map_json_path = os.path.join(output_dir, "feature_protection_map.json")
    with open(map_json_path, "w", encoding="utf-8") as f:
        json.dump(protection_map.model_dump(), f, indent=2)

    return {
        "status": "success",
        "feature_protection_map_json": map_json_path,
        "protection_map_iso_png": iso_png,
        "protection_map_top_bottom_png": tb_png,
        "protection_map_front_rear_png": fr_png,
        "protection_map_section_png": sec_png,
        "protection_map_vtp": vtp_path,
        "protection_map_volumes_vtp": vol_vtp_path,
        "protection_map_interactive_html": html_path,
    }
