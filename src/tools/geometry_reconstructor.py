"""Hybrid Functional-Preserving 3D Geometry Reconstruction & Validation.

Reconstructs watertight STL geometry from topology-optimized voxel density fields
by fusing smooth trilinear-upsampled designable ribs with analytical implicit
signed-distance primitives of protected functional CAD features (bores, chamfers,
flat mating surfaces, and engagement pins), preventing hole closure, smoothing loss,
or disconnected fragments.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from skimage.measure import marching_cubes
import trimesh
import trimesh.repair

from src.logger import TerminalLogger
from src.tools.cad_analyzer import FeatureClassification


def reconstruct_functional_cad_stl(
    density_grid: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    feature_classification: FeatureClassification,
    output_stl_path: str,
    threshold: float = 0.45,
    pitch_mm: float = 0.4,
) -> Tuple[trimesh.Trimesh, Dict[str, Any]]:
    """Reconstructs a hybrid functional-preserving watertight STL mesh and runs
    quantitative dimensional validation against protected CAD interfaces.
    """
    out_dir = os.path.dirname(output_stl_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fc = feature_classification
    pitch = max(0.35, min(float(pitch_mm), max(float(voxel_size) * 0.45, 0.55)))
    h = float(voxel_size)
    org = np.asarray(origin, dtype=float)
    nx, ny, nz = density_grid.shape

    # 1. Build RegularGridInterpolator over voxel element centers (padded by 1 zero outer layer)
    pad_rho = np.pad(np.asarray(density_grid, dtype=float), pad_width=1, mode="constant", constant_values=0.0)
    xc = org[0] + (np.arange(-1, nx + 1) + 0.5) * h
    yc = org[1] + (np.arange(-1, ny + 1) + 0.5) * h
    zc = org[2] + (np.arange(-1, nz + 1) + 0.5) * h
    interp = RegularGridInterpolator(
        (xc, yc, zc),
        pad_rho,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    # 2. High-resolution reconstruction grid spanning expanded envelope + margin
    g_min = np.array(fc.expanded_bbox_min_mm, dtype=float) - 1.5 * pitch
    g_max = np.array(fc.expanded_bbox_max_mm, dtype=float) + 1.5 * pitch
    gx = np.arange(g_min[0], g_max[0] + 0.5 * pitch, pitch)
    gy = np.arange(g_min[1], g_max[1] + 0.5 * pitch, pitch)
    gz = np.arange(g_min[2], g_max[2] + 0.5 * pitch, pitch)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")

    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    rho_hi = interp(pts).reshape(X.shape)
    phi_design = (rho_hi - float(threshold)) / max(1.0 - float(threshold), 0.25)
    phi_design = np.clip(phi_design, -1.5, 1.5)

    # 3. Analytical Continuous Functional SDF Composition (C0 continuous -> crisp Gmsh facets)
    cx, cy = fc.centroid_xy_mm
    R_ax = np.hypot(X - cx, Y - cy)

    if fc.pin_count > 0 and fc.bore_radius_mm > 0.0:
        r_bore = fc.bore_radius_mm
        r_outer = fc.outer_radius_mm
        z_bot = fc.bottom_z_mm
        z_deck = fc.deck_z_mm
        z_top = fc.top_z_mm
        r_env = r_outer + fc.envelope_config.radial_expansion_mm

        # Effective inner bore radius with smooth 1.0 mm 45-deg chamfers clamped strictly inside [z_bot, z_deck]
        chamf_bot = np.maximum(0.0, 1.0 - np.abs(Z - z_bot)) * (Z >= z_bot - 0.5) * (Z <= z_bot + 1.0)
        chamf_top = np.maximum(0.0, 1.0 - np.abs(z_deck - Z)) * (Z >= z_deck - 1.0) * (Z <= z_deck + 0.5)
        r_bore_eff = r_bore + np.maximum(chamf_bot, chamf_top)

        r_seat_out = min(r_outer - 0.3, fc.pin_circle_radius_mm + fc.pin_radius_mm + 0.6)
        r_collar_out = min(r_bore + fc.envelope_config.bore_wall_min_thickness_mm, r_outer - 1.5)
        z_seat_top = min(z_bot + fc.envelope_config.mating_ring_thickness_mm, z_deck - 1.0)

        # Protected Solid 1: Central bore collar
        phi_collar = np.minimum.reduce([
            R_ax - r_bore_eff,
            r_collar_out - R_ax,
            Z - z_bot,
            z_deck - Z,
        ])

        # Protected Solid 2: Bottom flat annular seating ring (preserves Z=z_bot contact face)
        phi_seat = np.minimum.reduce([
            R_ax - r_bore_eff,
            r_seat_out - R_ax,
            Z - z_bot,
            z_seat_top - Z,
        ])

        # Protected Solid 3: 8 Protruding Engagement Pins with smooth quadratic root fillet & flat crown
        fillet_t = np.clip((Z - (z_deck - 0.6)) / 1.6, 0.0, 1.0)
        fillet_flare = 0.65 * (1.0 - fillet_t) ** 2
        r_pin_prof = fc.pin_radius_mm + fillet_flare + 0.10

        phi_pins = np.full_like(phi_design, -10.0)
        for px, py in fc.pin_centers_xy_mm:
            d_p = np.hypot(X - float(px), Y - float(py))
            phi_p = np.minimum.reduce([
                r_pin_prof - d_p,
                Z - (z_deck - 1.2),
                z_top - Z,
            ])
            phi_pins = np.maximum(phi_pins, phi_p)

        phi_prot_solid = np.maximum.reduce([phi_collar, phi_seat, phi_pins])
        norm_scale = max(pitch, 0.45)
        phi_union = np.maximum(phi_design, np.clip(phi_prot_solid / norm_scale, -2.5, 2.5))

        # Continuous Clearance / Void Clipping (zero step discontinuities!)
        phi_bore_clip = (R_ax - r_bore_eff) / norm_scale
        phi_z_bot_clip = (Z - z_bot) / norm_scale
        phi_r_env_clip = (r_env - R_ax) / norm_scale
        # Upper envelope: deck at z_deck EXCEPT smoothly inside pin shafts up to z_top
        phi_upper_clip = np.maximum((z_deck - Z) / norm_scale, phi_pins / norm_scale)

        phi_final = np.minimum.reduce([
            phi_union,
            phi_bore_clip,
            phi_z_bot_clip,
            phi_upper_clip,
            phi_r_env_clip,
        ])
    else:
        norm_scale = max(pitch, 0.45)
        phi_z0 = (Z - fc.expanded_bbox_min_mm[2]) / norm_scale
        phi_z1 = (fc.expanded_bbox_max_mm[2] - Z) / norm_scale
        phi_final = np.minimum.reduce([phi_design, phi_z0, phi_z1])

    # 4. Extract zero isosurface on 1-voxel padded SDF so closed boundary caps seal cleanly
    padded_phi = np.pad(phi_final, pad_width=1, mode="constant", constant_values=-1.0)
    verts, faces, _, _ = marching_cubes(padded_phi, level=0.0, spacing=(pitch, pitch, pitch))
    verts = verts + (g_min - pitch)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    # Collapse near-coincident sliver edges (< 0.04 mm) to keep Gmsh parametrization healthy
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=2)
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-4))
    mesh.remove_unreferenced_vertices()

    # Keep primary connected closed manifold; record disconnected fragment count
    comps = mesh.split(only_watertight=False)
    disconnected_fragments = max(0, len(comps) - 1)
    if len(comps) > 1:
        watertight_comps = [c for c in comps if c.is_watertight]
        pool = watertight_comps if watertight_comps else comps
        mesh = max(pool, key=lambda m: abs(m.volume) if m.is_volume else abs(m.area))

    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-4))
    mesh.remove_unreferenced_vertices()

    # Light uniform Taubin smoothing (preserves pin tip flatness while smoothing staircase fillets)
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.35, nu=-0.36, iterations=2)
        mesh.update_faces(mesh.unique_faces())
        mesh.update_faces(mesh.nondegenerate_faces(height=1e-4))
        mesh.remove_unreferenced_vertices()
    except Exception as sm_err:
        TerminalLogger.warn(f"Taubin smoothing skipped: {sm_err}")

    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if mesh.volume < 0:
        mesh.invert()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)

    mesh.export(output_stl_path)

    # 5. Quantitative Functional & Geometric Validation
    val_report = validate_functional_geometry(
        stl_path=output_stl_path,
        feature_classification=fc,
        disconnected_fragments_removed=disconnected_fragments,
    )

    metrics = {
        "output_stl_path": output_stl_path,
        "reconstruction_mode": "hybrid_functional_sdf_csg",
        "grid_pitch_mm": pitch,
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces),
        "is_watertight": bool(mesh.is_watertight),
        "reconstructed_volume_mm3": round(float(abs(mesh.volume)), 2),
        "surface_area_mm2": round(float(mesh.area), 2),
        "bounds": {
            "min": [round(float(v), 2) for v in mesh.bounds[0]],
            "max": [round(float(v), 2) for v in mesh.bounds[1]],
            "dimensions_mm": [round(float(v), 2) for v in mesh.extents],
        },
        "functional_validation": val_report,
    }
    return mesh, metrics


def _build_interpin_pocket_candidates(
    fc: FeatureClassification,
    interp: RegularGridInterpolator,
) -> List[Dict[str, float]]:
    """Builds candidate circular/pill pockets strictly inside protected non-critical annular web
    and ranks them by pyMOTO void sensitivity (1 - mean density in pocket column).
    """
    cx, cy = fc.centroid_xy_mm
    env_cfg = fc.envelope_config
    r_inner_safe = max(fc.bore_radius_mm + env_cfg.bore_wall_min_thickness_mm, 1.0)
    r_outer_safe = max(r_inner_safe + 1.2, fc.outer_radius_mm - env_cfg.outer_rim_thickness_mm)
    r_mid = 0.5 * (r_inner_safe + r_outer_safe)
    rad_half_band = 0.5 * (r_outer_safe - r_inner_safe)

    z_floor_min = fc.bottom_z_mm + env_cfg.mating_ring_thickness_mm
    z_top_cut = fc.deck_z_mm + 0.25  # cut cleanly through top inter-pin deck surface
    max_depth = max(0.4, fc.deck_z_mm - z_floor_min)

    pins = list(fc.pin_centers_xy_mm or [])
    angles_rad: List[float] = []
    if len(pins) >= 2:
        pin_angles = sorted(math.atan2(py - cy, px - cx) for px, py in pins)
        for i in range(len(pin_angles)):
            a0 = pin_angles[i]
            a1 = pin_angles[(i + 1) % len(pin_angles)]
            if a1 <= a0:
                a1 += 2.0 * math.pi
            amid = 0.5 * (a0 + a1)
            span = a1 - a0
            angles_rad.append(amid)
            if span >= 0.45:
                angles_rad.append(amid - 0.16 * span)
                angles_rad.append(amid + 0.16 * span)
    else:
        for i in range(12):
            angles_rad.append(2.0 * math.pi * i / 12.0)

    candidates: List[Dict[str, float]] = []
    pin_safe_r = fc.pin_radius_mm + env_cfg.pin_protection_margin_mm
    for ang in angles_rad:
        px = cx + r_mid * math.cos(ang)
        py = cy + r_mid * math.sin(ang)
        min_pin_clear = min(
            [math.hypot(px - ppx, py - ppy) - pin_safe_r for ppx, ppy in pins],
            default=rad_half_band,
        )
        # Fit strictly inside [r_inner_safe, r_outer_safe] and away from protected pins
        r_max = min(rad_half_band * 0.90, min_pin_clear * 0.92, 2.25)
        if r_max < 0.75:
            continue

        zs = np.linspace(z_floor_min, fc.deck_z_mm - 0.2, 6)
        pts = np.column_stack([np.full_like(zs, px), np.full_like(zs, py), zs])
        rho_col = np.asarray(interp(pts), dtype=float)
        mean_rho = float(np.clip(np.mean(rho_col), 0.0, 1.0))
        void_score = float(np.clip(1.0 - mean_rho, 0.05, 1.0))
        candidates.append({
            "x": float(px),
            "y": float(py),
            "angle": float(ang),
            "r_max": float(r_max),
            "z_floor_min": float(z_floor_min),
            "z_top_cut": float(z_top_cut),
            "max_depth": float(max_depth),
            "mean_rho": mean_rho,
            "void_score": void_score,
        })

    # Normalize void scores across candidates while keeping relative pyMOTO asymmetry
    if candidates:
        max_vs = max(c["void_score"] for c in candidates)
        min_vs = min(c["void_score"] for c in candidates)
        for c in candidates:
            if max_vs - min_vs > 1e-4:
                rel = (c["void_score"] - min_vs) / (max_vs - min_vs)
                c["weight"] = 0.55 + 0.45 * rel
            else:
                c["weight"] = 1.0
    return candidates


def reconstruct_conservative_cad_stl(
    cad_path: str,
    density_grid: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    feature_classification: FeatureClassification,
    output_stl_path: str,
    target_total_retention: float = 0.95,
    designable_mask_3d: Optional[np.ndarray] = None,
    output_step_path: Optional[str] = None,
) -> Tuple[trimesh.Trimesh, Dict[str, Any]]:
    """Conservative CAD-anchored B-Rep reconstruction using OpenCASCADE pocket boolean cuts.

    Imports the exact original STEP solid, preserves 100% of external OD, central bore,
    chamfers, bottom mating face, and engagement pins, and subtracts clean inter-pin relief
    pockets guided by pyMOTO's solved density field to achieve exact target total retention.
    Exports both watertight STL and native B-Rep STEP.
    """
    import gmsh

    out_dir = os.path.dirname(output_stl_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if output_step_path:
        os.makedirs(os.path.dirname(output_step_path) or ".", exist_ok=True)

    fc = feature_classification
    h = float(voxel_size)
    org = np.asarray(origin, dtype=float)
    nx, ny, nz = density_grid.shape
    pad_rho = np.pad(np.asarray(density_grid, dtype=float), pad_width=1, mode="constant", constant_values=1.0)
    xc = org[0] + (np.arange(-1, nx + 1) + 0.5) * h
    yc = org[1] + (np.arange(-1, ny + 1) + 0.5) * h
    zc = org[2] + (np.arange(-1, nz + 1) + 0.5) * h
    interp = RegularGridInterpolator((xc, yc, zc), pad_rho, method="linear", bounds_error=False, fill_value=1.0)

    candidates = _build_interpin_pocket_candidates(fc, interp)
    target_ratio = max(0.75, min(0.99, float(target_total_retention)))

    was_init = bool(gmsh.isInitialized())
    if not was_init:
        gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.95)
    gmsh.option.setNumber("Mesh.Binary", 1)

    pockets_applied = 0
    achieved_brep_ratio = 1.0
    orig_brep_vol = float(fc.original_solid_volume_mm3 or 0.0)
    new_brep_vol = orig_brep_vol

    def _evaluate_cut(scale: float, export_files: bool = False) -> Tuple[float, int, int]:
        gmsh.clear()
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("conservative_cad_cut")
        vols = gmsh.model.occ.importShapes(cad_path)
        gmsh.model.occ.synchronize()
        solids = [d for d in vols if d[0] == 3] or gmsh.model.occ.getEntities(3)
        base_vol = float(sum(gmsh.model.occ.getMass(3, s[1]) for s in solids))

        tools: List[Tuple[int, int]] = []
        if scale > 1e-4 and candidates:
            for c in candidates:
                w = c["weight"]
                depth = min(c["max_depth"], max(0.35, c["max_depth"] * scale * w))
                rad = min(c["r_max"], max(0.55, c["r_max"] * (0.45 + 0.55 * min(1.0, scale * w * 1.15))))
                if depth < 0.30 or rad < 0.50:
                    continue
                z0 = fc.deck_z_mm - depth
                dz = (c["z_top_cut"] - z0)
                if dz > 0.2:
                    ctag = gmsh.model.occ.addCylinder(c["x"], c["y"], z0, 0.0, 0.0, dz, rad)
                    tools.append((3, ctag))

        if tools:
            out_dt, _ = gmsh.model.occ.cut(solids, tools, removeObject=True, removeTool=True)
            gmsh.model.occ.synchronize()
            solids_after = gmsh.model.occ.getEntities(3)
        else:
            solids_after = solids

        # Enforce single valid solid
        n_solids = len(solids_after)
        cut_vol = float(sum(gmsh.model.occ.getMass(3, s[1]) for s in solids_after))
        if export_files and n_solids == 1:
            if output_step_path:
                gmsh.write(output_step_path)
            gmsh.model.mesh.generate(2)
            gmsh.write(output_stl_path)
        return cut_vol / max(base_vol, 1e-9), n_solids, len(tools)

    try:
        # Bisection over cut intensity scale in [0.02, 1.0] to hit exact target_total_retention
        lo, hi = 0.02, 1.0
        best_scale = 0.25
        best_err = 999.0
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            ratio, n_sol, _ = _evaluate_cut(mid, export_files=False)
            if n_sol != 1:
                hi = mid
                continue
            err = abs(ratio - target_ratio)
            if err < best_err:
                best_err = err
                best_scale = mid
            if err <= 0.0012:
                break
            if ratio > target_ratio:
                # Too much material kept -> cut deeper
                lo = mid
            else:
                # Too much material removed -> cut less
                hi = mid

        achieved_brep_ratio, n_sol_final, pockets_applied = _evaluate_cut(best_scale, export_files=True)
        if n_sol_final != 1:
            # Safe fallback scale if fragmentation occurred at edge
            achieved_brep_ratio, n_sol_final, pockets_applied = _evaluate_cut(0.15, export_files=True)

        solids_final = gmsh.model.occ.getEntities(3)
        new_brep_vol = float(sum(gmsh.model.occ.getMass(3, s[1]) for s in solids_final))
    finally:
        try:
            gmsh.clear()
        except Exception:
            pass
        if not was_init:
            try:
                gmsh.finalize()
            except Exception:
                pass

    mesh = trimesh.load(output_stl_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if mesh.volume < 0:
        mesh.invert()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    mesh.export(output_stl_path)

    val_report = validate_functional_geometry(
        stl_path=output_stl_path,
        feature_classification=fc,
        disconnected_fragments_removed=0,
    )

    metrics = {
        "output_stl_path": output_stl_path,
        "optimized_step_path": output_step_path,
        "reconstruction_mode": "conservative_opencascade_brep_cut",
        "pocket_candidates": len(candidates),
        "pockets_applied": pockets_applied,
        "target_total_retention": round(target_ratio, 4),
        "achieved_brep_retention_ratio": round(achieved_brep_ratio, 4),
        "brep_volume_mm3": round(new_brep_vol, 2),
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces),
        "is_watertight": bool(mesh.is_watertight),
        "reconstructed_volume_mm3": round(float(abs(mesh.volume)), 2),
        "surface_area_mm2": round(float(mesh.area), 2),
        "bounds": {
            "min": [round(float(v), 2) for v in mesh.bounds[0]],
            "max": [round(float(v), 2) for v in mesh.bounds[1]],
            "dimensions_mm": [round(float(v), 2) for v in mesh.extents],
        },
        "functional_validation": val_report,
    }
    return mesh, metrics


def validate_functional_geometry(
    stl_path: str,
    feature_classification: FeatureClassification,
    disconnected_fragments_removed: int = 0,
    output_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Quantitatively compares reconstructed STL geometry against protected CAD interfaces."""
    mesh = trimesh.load(stl_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    fc = feature_classification
    cx, cy = fc.centroid_xy_mm
    vol = float(abs(mesh.volume))
    orig_vol = float(fc.original_solid_volume_mm3) if fc.original_solid_volume_mm3 > 0 else vol

    # Non-manifold check: count edges shared by != 2 faces
    nonmanifold_edges = 0
    try:
        edge_counts = np.bincount(mesh.edges_unique_inverse)
        nonmanifold_edges = int(np.sum(edge_counts != 2))
    except Exception:
        pass

    bore_preserved = True
    measured_min_bore_diameter_mm = None
    bore_deviation_mm = 0.0
    measured_outer_diameter_mm = None
    outer_diameter_deviation_mm = 0.0
    outer_diameter_preserved = True
    pins_preserved_count = 0
    pin_position_errors_mm: List[float] = []
    measured_pin_diameters_mm: List[float] = []
    bottom_seat_preserved = True
    bottom_area_mm2 = 0.0
    bottom_plane_deviation_mm = 0.0
    measured_thickness_mm = round(float(mesh.bounds[1][2] - mesh.bounds[0][2]), 3)
    nominal_thickness_mm = round(float(fc.top_z_mm - fc.bottom_z_mm), 3) if fc.top_z_mm > fc.bottom_z_mm else measured_thickness_mm
    thickness_deviation_mm = round(abs(measured_thickness_mm - nominal_thickness_mm), 3)

    # Outer cylindrical flange OD check: check mid-Z section cross-section first, falling back to wall-band vertices
    if fc.outer_radius_mm > 0.0:
        z_mid_od = 0.5 * (fc.bottom_z_mm + fc.deck_z_mm)
        sec_od = mesh.section(plane_origin=[0.0, 0.0, z_mid_od], plane_normal=[0.0, 0.0, 1.0])
        if sec_od is not None and len(sec_od.discrete) > 0:
            outer_r_cands = []
            for lp in sec_od.discrete:
                lp_c = lp[:, :2].mean(axis=0)
                if math.hypot(lp_c[0] - cx, lp_c[1] - cy) < 2.5:
                    outer_r_cands.append(float(np.percentile(np.hypot(lp[:, 0] - cx, lp[:, 1] - cy), 99.0)))
            if outer_r_cands:
                measured_outer_diameter_mm = round(2.0 * max(outer_r_cands), 3)
        if measured_outer_diameter_mm is None:
            z_band = (mesh.vertices[:, 2] >= (fc.bottom_z_mm + 1.2)) & (mesh.vertices[:, 2] <= (fc.deck_z_mm - 1.2))
            if np.any(z_band):
                band_r = np.hypot(mesh.vertices[z_band, 0] - cx, mesh.vertices[z_band, 1] - cy)
                measured_outer_diameter_mm = round(2.0 * float(np.percentile(band_r, 99.5)), 3)
        if measured_outer_diameter_mm is not None:
            nominal_od = 2.0 * fc.outer_radius_mm
            outer_diameter_deviation_mm = round(abs(measured_outer_diameter_mm - nominal_od), 3)
            outer_diameter_preserved = outer_diameter_deviation_mm <= 0.40
        else:
            outer_diameter_preserved = False

    if fc.bore_radius_mm > 0.0:
        z_mid = 0.5 * (fc.bottom_z_mm + fc.deck_z_mm)
        sec = mesh.section(plane_origin=[0.0, 0.0, z_mid], plane_normal=[0.0, 0.0, 1.0])
        if sec is not None and len(sec.discrete) > 0:
            # Innermost closed loop around (cx, cy) defines the central bore
            loop_rads = []
            for lp in sec.discrete:
                lp_c = lp[:, :2].mean(axis=0)
                if math.hypot(lp_c[0] - cx, lp_c[1] - cy) < 2.5:
                    loop_rads.append(float(np.min(np.hypot(lp[:, 0] - cx, lp[:, 1] - cy))))
            if loop_rads:
                min_r = min(loop_rads)
                measured_min_bore_diameter_mm = round(2.0 * min_r, 3)
                bore_deviation_mm = round(abs(measured_min_bore_diameter_mm - 2.0 * fc.bore_radius_mm), 3)
                # Bore is open if clear diameter >= 94% of nominal ID
                bore_preserved = measured_min_bore_diameter_mm >= (2.0 * fc.bore_radius_mm * 0.94)
            else:
                bore_preserved = False
        else:
            bore_preserved = False

    if fc.pin_count > 0:
        z_probe = fc.deck_z_mm + 0.65 * max(fc.top_z_mm - fc.deck_z_mm, 0.5)
        sec_pins = mesh.section(plane_origin=[0.0, 0.0, z_probe], plane_normal=[0.0, 0.0, 1.0])
        detected_loops: List[Tuple[np.ndarray, float]] = []
        if sec_pins is not None and len(sec_pins.discrete) > 0:
            for lp in sec_pins.discrete:
                lc = lp[:, :2].mean(axis=0)
                lr = float(np.mean(np.hypot(lp[:, 0] - lc[0], lp[:, 1] - lc[1])))
                detected_loops.append((lc, lr))
        for px, py in fc.pin_centers_xy_mm:
            if detected_loops:
                dists = [math.hypot(dc[0] - px, dc[1] - py) for dc, _ in detected_loops]
                idx_best = int(np.argmin(dists))
                min_d = dists[idx_best]
                pin_position_errors_mm.append(round(min_d, 3))
                measured_pin_diameters_mm.append(round(2.0 * detected_loops[idx_best][1], 3))
                if min_d <= 0.9:
                    pins_preserved_count += 1
            else:
                pin_position_errors_mm.append(999.0)

    # Bottom mating plane flatness & area check
    z_bot_faces = (mesh.triangles_center[:, 2] <= (fc.bottom_z_mm + 0.15)) & (mesh.face_normals[:, 2] < -0.95)
    bottom_area_mm2 = round(float(np.sum(mesh.area_faces[z_bot_faces])), 2)
    if np.any(z_bot_faces):
        w_bot = np.maximum(mesh.area_faces[z_bot_faces], 1e-9)
        bottom_plane_deviation_mm = round(
            float(np.average(np.abs(mesh.triangles_center[z_bot_faces, 2] - fc.bottom_z_mm), weights=w_bot)),
            4,
        )
    bottom_seat_preserved = (
        (bottom_area_mm2 >= 150.0 and bottom_plane_deviation_mm <= 0.10)
        if fc.pin_count > 0
        else (mesh.bounds[0][2] <= fc.bottom_z_mm + 0.2)
    )

    single_body = len(mesh.split(only_watertight=False)) == 1
    euler_num = int(getattr(mesh, "euler_number", 0))
    pin_height_preserved = True
    if fc.pin_count > 0 and fc.top_z_mm > fc.deck_z_mm:
        pin_height_preserved = float(mesh.bounds[1][2]) >= (fc.top_z_mm - 0.25)
    pins_ok = (pins_preserved_count == fc.pin_count and pin_height_preserved) if fc.pin_count > 0 else True
    conservative_od_enforced = bool(
        fc.envelope_config.radial_expansion_mm <= 0.0 and fc.envelope_config.preserve_outer_rim
    )
    all_passed = bool(
        mesh.is_watertight
        and nonmanifold_edges == 0
        and single_body
        and bore_preserved
        and (outer_diameter_preserved if conservative_od_enforced else True)
        and pins_ok
        and bottom_seat_preserved
    )

    report = {
        "stl_path": stl_path,
        "all_functional_checks_passed": all_passed,
        "conservative_od_enforced": conservative_od_enforced,
        "is_watertight": bool(mesh.is_watertight),
        "single_connected_body": single_body,
        "nonmanifold_edges": nonmanifold_edges,
        "euler_number": euler_num,
        "disconnected_fragments_removed": int(disconnected_fragments_removed),
        "reconstructed_volume_mm3": round(vol, 2),
        "original_volume_mm3": round(orig_vol, 2),
        "final_to_original_volume_ratio": round(vol / max(orig_vol, 1e-6), 4),
        "mass_reduction_pct": round((1.0 - vol / max(orig_vol, 1e-6)) * 100.0, 2),
        "central_bore_open": bore_preserved,
        "nominal_bore_diameter_mm": round(2.0 * fc.bore_radius_mm, 3),
        "measured_bore_diameter_mm": measured_min_bore_diameter_mm,
        "bore_diameter_deviation_mm": bore_deviation_mm,
        "outer_diameter_preserved": outer_diameter_preserved,
        "nominal_outer_diameter_mm": round(2.0 * fc.outer_radius_mm, 3),
        "measured_outer_diameter_mm": measured_outer_diameter_mm,
        "outer_diameter_deviation_mm": outer_diameter_deviation_mm,
        "nominal_thickness_mm": nominal_thickness_mm,
        "measured_thickness_mm": measured_thickness_mm,
        "thickness_deviation_mm": thickness_deviation_mm,
        "pins_expected": fc.pin_count,
        "pins_preserved": pins_preserved_count,
        "pin_height_preserved": pin_height_preserved,
        "max_pin_center_shift_mm": round(max(pin_position_errors_mm), 3) if pin_position_errors_mm else 0.0,
        "measured_min_pin_diameter_mm": min(measured_pin_diameters_mm) if measured_pin_diameters_mm else None,
        "bottom_seating_preserved": bottom_seat_preserved,
        "bottom_seating_area_mm2": bottom_area_mm2,
        "bottom_plane_deviation_mm": bottom_plane_deviation_mm,
        "bounds_mm": {
            "min": [round(float(v), 3) for v in mesh.bounds[0]],
            "max": [round(float(v), 3) for v in mesh.bounds[1]],
        },
    }

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    TerminalLogger.info(
        f"[Geometry Validation] Watertight={mesh.is_watertight} | BoreOpen={bore_preserved} "
        f"(ID={measured_min_bore_diameter_mm}mm) | OD={measured_outer_diameter_mm}mm | Pins={pins_preserved_count}/{fc.pin_count} | "
        f"Vol={vol:.1f}mm^3 ({report['final_to_original_volume_ratio']:.3f}x orig)"
    )
    return report


def generate_comparison_visuals(
    original_stl_path: str,
    optimized_stl_path: str,
    output_dir: str,
    label: str = "Conservative Optimized",
) -> Dict[str, Any]:
    """Generates side-by-side and overlay comparison PNG images of original vs optimized geometry."""
    os.makedirs(output_dir, exist_ok=True)
    comp_path = os.path.join(output_dir, "comparison_overlay.png")
    diff_path = os.path.join(output_dir, "difference_visualization.png")
    try:
        import pyvista as pv

        pv.OFF_SCREEN = True
        orig_mesh = pv.read(original_stl_path)
        opt_mesh = pv.read(optimized_stl_path)

        # Panel 1: Side-by-side comparison (Original vs Optimized) + Overlay
        pl = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(1650, 560))
        pl.set_background("white")

        pl.subplot(0, 0)
        pl.add_mesh(orig_mesh, color="#7a8c99", smooth_shading=True, show_edges=False)
        pl.add_text("Original CAD", font_size=12, color="black")
        pl.view_isometric()

        pl.subplot(0, 1)
        pl.add_mesh(opt_mesh, color="#2e7d9b", smooth_shading=True, show_edges=False)
        pl.add_text(label, font_size=12, color="black")
        pl.view_isometric()

        pl.subplot(0, 2)
        pl.add_mesh(orig_mesh, color="#d9534f", opacity=0.22, smooth_shading=True)
        pl.add_mesh(opt_mesh, color="#2b6cb0", opacity=0.90, smooth_shading=True)
        pl.add_text("Red=Removed Envelope | Blue=Kept", font_size=11, color="black")
        pl.view_isometric()

        pl.link_views()
        pl.screenshot(comp_path)
        pl.close()

        # Difference map (surface distance from original CAD to optimized mesh)
        pl_diff = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1200, 560))
        pl_diff.set_background("white")
        orig_sampled = orig_mesh.compute_implicit_distance(opt_mesh, inplace=False)
        dists = np.abs(orig_sampled.point_data.get("implicit_distance", np.zeros(orig_sampled.n_points)))
        orig_sampled["Removed_Depth_mm"] = np.clip(dists, 0.0, 5.0)

        pl_diff.subplot(0, 0)
        pl_diff.add_mesh(
            orig_sampled,
            scalars="Removed_Depth_mm",
            cmap="coolwarm",
            smooth_shading=True,
            scalar_bar_args={"title": "Cut Deviation (mm)", "color": "black"},
        )
        pl_diff.add_text("Material Modification Map", font_size=12, color="black")
        pl_diff.view_isometric()

        pl_diff.subplot(0, 1)
        pl_diff.add_mesh(opt_mesh, color="#2e7d9b", smooth_shading=True)
        pl_diff.add_text("Optimized Pocket View (Top)", font_size=12, color="black")
        pl_diff.view_xy()

        pl_diff.screenshot(diff_path)
        pl_diff.close()

        return {
            "status": "success",
            "comparison_overlay_png": comp_path,
            "difference_visualization_png": diff_path,
        }
    except Exception as e:
        TerminalLogger.warn(f"Visual comparison generation notice: {e}")
        return {"status": "skipped", "error": str(e)}
