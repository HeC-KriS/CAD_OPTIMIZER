# CAD Understanding Agent — Architecture Report (`CAD_ANALYSIS_ONLY`)

## 1. Existing Project Audit & Model Separation

### CAD Import & Geometry Processing
- [src/tools/cad.py](file:///d:/Projects/mtai_proj/src/tools/cad.py): Handles DXF (`ezdxf`), STL (`trimesh`), and STEP (`gmsh 4.15.2` OpenCASCADE kernel).
- [src/tools/step_export.py](file:///d:/Projects/mtai_proj/src/tools/step_export.py): Converts watertight triangular meshes back into planar B-Rep STEP solids via `gmsh.model.occ`.
- **Installed CAD / Visualization Packages (`.venv`, Python 3.11.0)**: `gmsh 4.15.2` (OpenCASCADE B-Rep kernel), `trimesh 5.2.2`, `pyvista 0.49.3`, `vtk 9.7.2`, `numpy 2.4.6`, `scipy 1.17.1`, `matplotlib`, `pillow`. `pythonOCC`, `CadQuery`, and `FreeCAD` are not installed; OpenCASCADE access runs cleanly through `gmsh.model.occ`.

### Model Responsibilities (Strict Separation)
- **Coding / Agent Model**: `qwen2.5-coder:7b` (`OLLAMA_MODEL` in `.env`, [src/config.py](file:///d:/Projects/mtai_proj/src/config.py)) — orchestrates engineering tools and coding workflows.
- **Vision Understanding Model**: `qwen3-vl:4b` (`CAD_VISION_MODEL` in `.env`, [src/services/cad_analysis/vision_client.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/vision_client.py)) — designated strictly for multi-view CAD render analysis (`view_isometric.png`, `view_top.png`, `view_bottom.png`, `view_cross_section.png`). Never silently substitutes another model; refuses with explicit `ollama pull qwen3-vl:4b` instructions if absent or incompatible with Ollama `< 0.12.0`.

### Strict Execution Isolation Boundary
- **Topology Optimization**: Triggered only through [src/tools/pymoto_optimizer.py](file:///d:/Projects/mtai_proj/src/tools/pymoto_optimizer.py), [src/tools/topology_engine.py](file:///d:/Projects/mtai_proj/src/tools/topology_engine.py), [src/tools/cad_analyzer.py](file:///d:/Projects/mtai_proj/src/tools/cad_analyzer.py), [src/tools/geometry_reconstructor.py](file:///d:/Projects/mtai_proj/src/tools/geometry_reconstructor.py), and [src/tools/closed_loop_pipeline.py](file:///d:/Projects/mtai_proj/src/tools/closed_loop_pipeline.py).
- **SfePy FEA Service**: Under [src/services/fea/](file:///d:/Projects/mtai_proj/src/services/fea/pipeline.py) and [src/tools/fea.py](file:///d:/Projects/mtai_proj/src/tools/fea.py).
- **Isolation Guarantee**: `CAD_ANALYSIS_ONLY` ([src/services/cad_analysis/run_analysis.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/run_analysis.py) / `main.py --mode CAD_ANALYSIS_ONLY`) has zero runtime or transitive imports of `pymoto`, `topology_engine`, `services.fea.*`, `orientation`, or `slicer` (verified via subprocess `sys.modules` assertions).

---

## 2. Modular Architecture (`src/services/cad_analysis/`)

1. **`cad_geometry_extractor.py`**:
   - Extracts solids, shells (`closed_shell_verified`), faces, edges, vertices, B-Rep surface types, edge curves, normals, adjacency graphs, connected components, thin walls, and **repeated geometric patterns** (`RepeatedFeaturePattern`: matching both analytic cylindrical and NURBS/BSpline protrusions via radial PCD, angular spacing, height, direction, area, and shared deck adjacency).
   - Records **Coordinate Frame Metadata** (`coordinate_frame_info`: world bbox offset e.g. `Z = [61.90, 71.65] mm`, origin-centered flag, identity world-to-analysis transform) and enriched repeatable SHA-1 **stable face signatures** (`surface_type`, `area`, `COM`, `bbox`, `radius`, `normal`, `curvature`, `edge_count`).
2. **`cad_renderer.py`**:
   - Exports a lossless B-Rep reference mesh without modifying the source STEP and generates 8 standardized views (`isometric`, `front`, `rear`, `top`, `bottom`, `left`, `right`, `cross_section`).
3. **`vision_client.py`**:
   - Enforces `qwen3-vl:4b`, validates Ollama version/model presence, sends real base64 PNG views + B-Rep metadata, validates Pydantic `VisionAnalysisResponse`, and cross-checks every claim (`validate_vision_claims_against_cad`) to reject nonexistent face tags, contradictory labels, wrong protrusion counts, nonexistent perimeter bolt holes, geometry mismatches, and invented millimeter dimensions. Saves raw LLM output + `claim_audit` separately.
4. **`feature_protection.py`** — **5-Category Surface & Volumetric Separation**:
   - Separates external 2D B-Rep **PROTECTED SURFACES** from 3D solid **PROTECTED VOLUMES**, **LOCAL ATTACHMENT ZONES**, **POTENTIALLY DESIGNABLE VOLUMES**, and strictly local **UNKNOWN REGIONS** using VTK `select_interior_points` quadrature over the STEP solid with configurable skin depths (`bore_wall_depth_mm`, `outer_rim_depth_mm`, `top_interface_depth_mm`, `bottom_interface_depth_mm`, `local_attachment_depth_mm`, `unknown_local_radius_mm`).
   - Prevents a protected outer surface (like top annular deck `F2`) from locking the interior bulk beneath it, and prevents `UNKNOWN` faces from propagating across face adjacency.
   - Exports 3D volumetric cutaway/section/elevation visuals (`protection_map_iso.png`, `protection_map_top_bottom.png`, `protection_map_front_rear.png`, `protection_map_section.png`, `protection_map_faces.vtp`, `protection_map_volumes.vtp`, and an offline dual-mode `protection_map_interactive.html`).
5. **`geometry_validator.py`**:
   - Verifies face ID existence, CAD kernel dimensional agreement, non-overlapping mutually exclusive volumetric categories, local-only `UNKNOWN` invariant, bit-identical STEP SHA-256 invariance, and absence of pyMOTO/SfePy/slicer imports.
6. **`report_generator.py` & `run_analysis.py`**:
   - Produces `cad_analysis_report.json` and `cad_analysis_report.md` separating B-Rep measurements, visual renders, vision hypotheses + claim audit, and volumetric vs. surface protection summaries.
