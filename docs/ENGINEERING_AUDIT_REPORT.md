# CAD_OPTIMIZER — Full Engineering Audit & Correction Report

> **Execution Isolation Notice**: All CAD Understanding tasks (`CAD_ANALYSIS_ONLY` on `models/endcap_tool.step` with `qwen3-vl:4b`) were executed and verified end-to-end. All topology optimization, SfePy FEA, closed-loop feedback, orientation, and manufacturing fixes were audited in source code and verified via isolated unit/mock regression tests **without** executing a real topology optimization, FEA solve, feedback loop, or G-code slicing run. `models/endcap_tool.step` remains bit-for-bit unmodified (`SHA-256: dcf91860849147c3eb38af9c3f6d15064dd51fc9fdff35ef8a195392575e4977`).

---

## 1. Model Configuration & Environment Audit (Parts A & I-26)

| Item | Finding Before Audit | Resolution / Status |
| :--- | :--- | :--- |
| **Designated Vision Model** | `.env` had `OLLAMA_MODEL=qwen3-vl:8b`; `vision_client.py` defaulted to `qwen3-vl:8b`; `qwen3-vl:4b` was not pulled locally. | Pulled `qwen3-vl:4b` (`a1b29c246319`, 3.3 GB) into Ollama `0.40.21`; set `CAD_VISION_MODEL=qwen3-vl:4b` in `.env` and `DEFAULT_VISION_MODEL = "qwen3-vl:4b"` in `src/services/cad_analysis/vision_client.py`. Strictly forbids silent model substitution (`ollama pull qwen3-vl:4b` error message if absent). |
| **Coding Model Separation** | `.env` `OLLAMA_MODEL` was overwritten with vision model. | Restored `OLLAMA_MODEL=qwen2.5-coder:7b` in `.env` while keeping `CAD_VISION_MODEL=qwen3-vl:4b` separate. |
| **Vision JSON & Schema** | `qwen3-vl:4b` hit `done_reason="length"` thinking on verbose prompt; `confidence="High"` failed float-only validation. | Updated `build_vision_prompt()` and `client.chat(..., format="json", think=False)` + `VisionAnalysisResponse` schema (`Union[float, str]` confidence) + Ollama HTTP `/api/version` check (`>= 0.12.0`). |
| **Python Environment** | Risk of global/Roaming site-packages conflicts across NumPy 1.x/2.x & JAX. | Audited isolated `.venv`: Python `3.11.0`, `numpy 2.4.6`, `scipy 1.17.1`, `pymoto 2.0.1`, `sfepy 2026.3`, `gmsh 4.15.2`, `trimesh 5.2.2`, `pyvista 0.49.3`, `vtk 9.7.2`. `pip check` reports zero broken requirements. (Optional `jax`/`rtree` are not installed; VTK `select_interior_points` avoids `rtree` dependency.) |
| **Import Isolation (`CAD_ANALYSIS_ONLY`)** | Verified via fresh subprocess `sys.modules` guard. | `pymoto`, `src.tools.topology_engine`, `src.services.fea.*`, `src.tools.orientation`, and `src.tools.slicer` are never imported during `CAD_ANALYSIS_ONLY`. |

---

## 2. Root-Cause Analyses & Fixes Per Subsystem

### Issue 1 — "All-Protected" (`56/56`) CAD Classification (Part B Sections 3, 5, 6, 7)
- **Original Behaviour**: `feature_protection.py` classified 56/56 faces as `PROTECTED` (`designable = 0`), making the entire part appear non-optimizable.
- **Root Cause**: Classification existed **only at the 2D B-Rep boundary skin level**. On `endcap_tool.step`, every external face (`F1..F56`) belongs to a functional boundary (bore + chamfers, outer rim + chamfers, top annular deck `F2`, bottom seating `F5`, or 8 perimeter pins). Protecting all external interfaces collapsed the 3D interior to zero designable space.
- **Affected Files & Functions**: [feature_protection.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/feature_protection.py) (`VolumetricClassificationConfig`, `_voxelize_step_solid`, `_compute_volumetric_partition`, `build_feature_protection_map`, `render_protection_map_visuals`), [geometry_validator.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/geometry_validator.py) (`validate_cad_analysis_outputs`).
- **Correction**:
  - Separated 5 mutually exclusive categories: `PROTECTED_SURFACES`, `PROTECTED_VOLUMES`, `LOCAL_ATTACHMENT_ZONES`, `POTENTIALLY_DESIGNABLE_VOLUMES`, and local-only `UNKNOWN_REGIONS`.
  - Bounded each protected surface to configurable finite skin depths (`bore_wall_depth_mm=1.6`, `outer_rim_depth_mm=1.4`, `top_interface_depth_mm=1.0`, `bottom_interface_depth_mm=1.1`, `local_attachment_depth_mm=1.8`, `unknown_local_radius_mm=1.5`).
  - Evaluated interior solid volume via PyVista/VTK `select_interior_points` at `0.70 mm` pitch, recovering ~`2,113 mm^3` (`~39.75%`) of contiguous 1-component interior annular bulk core (`POTENTIALLY_DESIGNABLE`) while keeping all functional skins and pin backing pads (`PROTECTED` + `LOCAL_ATTACHMENT_ZONE`) intact.
  - Added quadrant cutaway ISO (`protection_map_iso.png`), Mid-Z volumetric slice (`protection_map_top_bottom.png`), Front/Rear (`protection_map_front_rear.png`), Y-midplane cross-section (`protection_map_section.png`), `protection_map_volumes.vtp`, and dual-mode `protection_map_interactive.html`.
- **Remaining Limitations**: Voxel quadrature (`0.70 mm` pitch) gives `5316.5 mm^3` vs exact B-Rep `5236.77 mm^3` (~1.5% discretization delta); mechanical safety of removing interior core still requires real FEA load-path validation.

### Issue 2 — Repeated Protrusion Pattern, Stable Signatures, Global Coordinates & Vision Hallucination Guards (Part A-2, B-4, I-20..25)
- **Original Behaviour**: Initial B-Rep detector missed 2 NURBS/BSpline protrusions; `_stable_face_signature` excluded normal/curvature/edge count; global Z offset (`61.90..71.65 mm`) was undocumented; `validate_vision_claims_against_cad` only checked missing face IDs & crude mm numbers.
- **Root Cause**: Tight BFS cap (`15 mm^2`) excluded toroidal root fillets, BSpline diameter used root blends, and vision validator lacked checks for geometry-type contradiction, wrong protrusion counts, phantom perimeter bolt holes, and ungrounded functional certainties.
- **Affected Files & Functions**: [cad_geometry_extractor.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/cad_geometry_extractor.py) (`_stable_face_signature`, `extract_cad_geometry`), [vision_client.py](file:///d:/Projects/mtai_proj/src/services/cad_analysis/vision_client.py) (`validate_vision_claims_against_cad`).
- **Correction**:
  - Enriched `_stable_face_signature` with surface normal, curvature, and boundary edge count (verified deterministic across repeated STEP loads).
  - Recorded `coordinate_frame_info` (`global_origin_offset_mm`, `is_origin_centered=False`, identity world-to-analysis matrix).
  - Upgraded `validate_vision_claims_against_cad` + `claim_audit` to flag/reject all 6 hallucination classes.

### Issue 3 — Topology Voxel Resolution, Overhang Filter Boundary Bleed, Volume Accounting & STL Validation (Part C Sections 8–11, 24)
- **Root Cause & Defects Confirmed**:
  1. **Coarse Voxel Resolution (`src/config.py`, `src/tools/topology_engine.py`)**: Default `3.0 mm` voxel (`14x14x6`) under-resolves `2.4 mm` diameter pins (< 1 voxel/pin!). Added `recommend_voxel_resolution` & `assess_voxel_domain_fidelity` in `TopologyOptimizationEngine` (`setup_domain` warns if `< 1.5` voxels across smallest feature).
  2. **`OverhangFilter` Protected-Boundary Leakage (`src/tools/topology_engine.py` lines 742–751)**: Applying `pym.OverhangFilter` directly to `s_rho_full` without re-composing through `FunctionalMaskComposer` allowed overhang sweeps to alter fixed solid/void regions. Fixed by slicing `design_indices` and recomposing via `_embed_signal(s_rho_act)`.
  3. **Voxel Z-Thickness Volume Clamping (`src/tools/topology_engine.py` line 1400)**: `max(domain.unitz, 1.0)` distorted `elem_vol` whenever `voxel_size < 1.0 mm`. Fixed to `max(domain.unitz, 1e-9)` and extracted `compute_volume_accounting` explicitly distinguishing designable volume fraction, preserved solid volume, total retention target, and reconstructed STL volume.
  4. **Gmsh Session Accumulation & Wall-Band OD Blindspot (`src/tools/geometry_reconstructor.py`)**: `_evaluate_cut` bisection lacked `gmsh.clear()` between iterations; `validate_functional_geometry` checked `z_band` vertices only, returning `measured_outer_diameter_mm = None` on straight un-subdivided outer cylinder walls. Fixed both (using mid-Z `mesh.section` cross-section + adding `euler_number` and `pin_height_preserved`).
- **Remaining Limitations**: pyMOTO solver convergence on fine meshes with active stress/overhang constraints was **not** executed during this audit per Section 19 isolation rules.

### Issue 4 — FEA Reproducibility & Boundary-Condition Validation (Part D Sections 12–13)
- **Root Cause of Inconsistent Stress (`119.37 / 1193.72 / 25.62 / 256.16 MPa`) & Mesh (`1006` vs `3456` nodes)**:
  1. **10x Load Differences**: Linear elasticity stresses/displacements scaled 10x between runs using `100 N` vs `1000 N` (or `500 N` vs `5000 N` in legacy `fea_validation.py`).
  2. **Mesh Parameter Mismatch + Ignored `target_element_size`**: `src/services/fea/meshing.py` passed only `min_element_size`/`max_element_size` to Gmsh without deriving them from `target_element_size` or setting `Mesh.RandomSeed`, while `src/tools/fea.py` left `min/max` at defaults (`0.5 / 8.0`) vs `closed_loop_pipeline.py` (`0.4*h / 1.5*h`).
  3. **Missing Geometry/Config Traceability & Silent Tool Defaults**: `FEAResult` lacked geometry SHA-256 and config fingerprint; `run_fea_analysis` defaulted `material="aluminium_6061_t6"`, `load_direction=[0,0,-1]`, `target_fos=1.5`, and `"examples/endcap/endcap.stl"`.
- **Affected Files & Functions**: [models.py](file:///d:/Projects/mtai_proj/src/services/fea/models.py) (`FEAResult`), [pipeline.py](file:///d:/Projects/mtai_proj/src/services/fea/pipeline.py) (`compute_fea_file_sha256`, `compute_fea_config_fingerprint`, `FEAPipeline.run`), [meshing.py](file:///d:/Projects/mtai_proj/src/services/fea/meshing.py) (`generate_tetrahedral_mesh`), [fea.py](file:///d:/Projects/mtai_proj/src/tools/fea.py) (`FEAAnalysisInput`, `validate_fea_boundary_conditions`, `run_fea_analysis`).
- **Correction**: Added deterministic STL SHA-256 + config fingerprint to `FEAResult`, set `Mesh.RandomSeed=42` + `target_element_size`-derived Gmsh bounds, removed blind defaults from `FEAAnalysisInput`/`run_fea_analysis`, enforced strict 6-field `validate_fea_boundary_conditions` (rejecting null, zero, zero-norm, unknown material, or `load_target_face == fixed_support_face` before solver), and added `conditions_assumed` provisional validation tagging.
- **Remaining Limitations**: Actual SfePy run repeatability check was not executed during this audit (blocked by Section 19); verified via unit tests on `compute_fea_config_fingerprint` and BC validator.

### Issue 5 — Closed-Loop Termination, Orientation & Manufacturing Compatibility (Parts E & F Sections 14–16)
- **Root Cause & Defects Confirmed**:
  1. **Unchanged STL Stagnation (`src/tools/closed_loop_pipeline.py`, `src/think_middleware.py`)**: Cycles did not verify `stl_sha256` uniqueness across outer iterations, and `determine_next_pipeline_call` only checked `fea_iter < max_iter` without bounding `opt_count < max_iter`. Added `stl_sha256` tracking, `termination_state` (`CONVERGED_ACCEPTED`, `MAX_ITERATIONS_REACHED`, `FAILED_CONVERGENCE_UNCHANGED_GEOMETRY`), explicit inner/FEA/outer counters, and strict cycle cap guard.
  2. **Contradictory Orientation Reports & Fabricated Fallback Box (`src/tools/orientation.py`, `src/tools/am_analysis.py`)**: Heuristic scoring could pick a taller orientation and log negative `% reduction` as improvement; `load_or_convert_to_mesh` synthesized a fake `120x60x25` box if STEP conversion failed; `auto_orient_stl` defaulted to `"models/sample_bracket.step"`. Fixed by comparing against baseline resting orientation, clamping `z_height_reduction_pct >= 0.0` (reporting `z_height_reduced` + `z_height_delta_mm`), raising `RuntimeError` on failed STEP load, and removing silent model fallbacks.
  3. **Metal/FDM Slicer Mismatch (`src/tools/slicer.py`)**: Refactored `check_slicer_material_compatibility()` to deterministically block non-FDM metals and failed-FEA designs prior to binary resolution or slicing, removing silent `"models/test_primitive_oriented.stl"` fallback.

---

## 3. Exact Execution Commands (`CAD_ANALYSIS_ONLY`)

```powershell
# Recommended isolated virtual environment command:
& "d:\Projects\mtai_proj\.venv\Scripts\python.exe" -m src.services.cad_analysis.run_analysis --input models/endcap_tool.step --vision-model qwen3-vl:4b

# Or via top-level CLI entrypoint:
& "d:\Projects\mtai_proj\.venv\Scripts\python.exe" main.py --file_path models/endcap_tool.step --mode CAD_ANALYSIS_ONLY
```

## 4. Verified Verification & `CAD_ANALYSIS_ONLY` Execution Results *(Observed Post-Final-Edit)*

### 4.1 Live `CAD_ANALYSIS_ONLY` Run (`models/endcap_tool.step` + `qwen3-vl:4b`)
- **Command**: `& "d:\Projects\mtai_proj\.venv\Scripts\python.exe" -m src.services.cad_analysis.run_analysis --input models/endcap_tool.step --vision-model qwen3-vl:4b` (exit code `0`)
- **STEP Invariance**: `models/endcap_tool.step` unmodified (`SHA-256: dcf91860849147c3eb38af9c3f6d15064dd51fc9fdff35ef8a195392575e4977`, `134,362` bytes)
- **Measured B-Rep Kernel Output**: `1` solid, `56` faces, `119` edges, `73` vertices; bbox `[36.1482, 36.0, 9.75]` mm (`z = [61.9, 71.65]` mm); B-Rep volume `5236.7749 mm^3`, surface area `2653.4276 mm^2`
- **Repeated Protrusions**: All `8` perimeter pins (`geom_protrusion_1..8`, `6` analytic + `2` BSpline/NURBS) grouped into `pattern_circular_protrusion_1` on `R_pcd = 15.0 mm`, `45.0 deg` step (`max_err = 0.007 deg`), `H = 2.25 mm`
- **Volumetric 5-Category Partition (`0.70 mm` pitch)**:
  - Protected Functional Skins: `3024.23 mm^3` (`56.88%`)
  - Local Pin Attachment Zones: `179.05 mm^3` (`3.37%`)
  - Potentially Designable Interior Core: `2113.22 mm^3` (`39.75%`, `1` connected region, largest component=`1.0`)
  - Unknown Local Volume: `0.0 mm^3` (`0.0%`, `uncertainty_remains_local=True`)
  - Mutually Exclusive: `True` | Validation `all_checks_passed=True`
- **Live Vision Invocation (`qwen3-vl:4b`)**:
  - Ollama CLI `0.40.21` (`min_compatible_version: 0.12.0`, `version_compatible=True`)
  - `4` views sent (`view_isometric.png`, `view_top.png`, `view_bottom.png`, `view_cross_section.png`)
  - `status: "success"`, `done_reason: "stop"`, `schema_valid: true`, `validation_warnings: []`
  - Raw response saved to [vision_raw_response.json](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/vision_raw_response.json)

### 4.2 Non-Executing Unit & Mock Regression Test Suite + Environment Check
- **Command**: `& "d:\Projects\mtai_proj\.venv\Scripts\python.exe" -m pytest tests\test_cad_analysis.py tests\test_audit_fixes.py tests\test_config.py tests\test_loads.py tests\test_materials.py tests\test_problem_builder.py tests\test_results_parser.py tests\test_safety.py tests\test_middleware.py tests\test_agent_pipeline.py -k "not test_end_to_end_agent_no_prompt_and_deterministic_summary" -v -W ignore`
- **Observed Result**: **`45 passed, 1 deselected in 71.47s (0:01:11)`** (exit code `0`)
  - [test_cad_analysis.py](file:///d:/Projects/mtai_proj/tests/test_cad_analysis.py): 5 passed (B-Rep integrity & face signatures, 5-category volumetric partition & local UNKNOWN isolation, `qwen3-vl:4b` enforcement & 6-class hallucination checks, live `qwen3-vl:4b` call, `CAD_ANALYSIS_ONLY` import isolation)
  - [test_audit_fixes.py](file:///d:/Projects/mtai_proj/tests/test_audit_fixes.py): 7 passed (voxel resolution & fidelity, protected mask composer / overhang filter boundary preservation, volume accounting, STL functional validation invariants without optimization, FEA 6-field BC validation & config fingerprint, closed-loop hard termination & unchanged STL guard, orientation baseline / metal-FDM slicer blocking)
  - Remaining non-executing unit suites (`test_config`, `test_loads`, `test_materials`, `test_problem_builder`, `test_results_parser`, `test_safety`, `test_middleware`, 7 tests in `test_agent_pipeline`): 33 passed
- **Intentionally Not Executed (Per Section 19 Execution Restriction)**: `test_end_to_end_agent_no_prompt_and_deterministic_summary`, `tests/test_pipeline.py`, `tests/test_topology_engine.py`, `tests/test_intelligent_pipeline.py`, `tests/test_manufacturing.py` (invoke real topology optimization, SfePy FEA solves, or G-code slicing).
- **Dependency Health (`python -m pip check`)**: Exit code `0` — `No broken requirements found.`

### 4.3 Updated Deliverables (`models/output/endcap_tool/cad_analysis/`)
- [cad_analysis_report.json](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/cad_analysis_report.json) & [cad_analysis_report.md](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/cad_analysis_report.md)
- [feature_protection_map.json](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/feature_protection_map.json)
- [vision_raw_response.json](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/vision_raw_response.json)
- [protection_map_iso.png](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_iso.png), [protection_map_top_bottom.png](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_top_bottom.png), [protection_map_front_rear.png](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_front_rear.png), [protection_map_section.png](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_section.png)
- [protection_map_volumes.vtp](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_volumes.vtp) & [protection_map_interactive.html](file:///d:/Projects/mtai_proj/models/output/endcap_tool/cad_analysis/protection_map_interactive.html)
- Pre-audit backup preserved at `models/output/endcap_tool/cad_analysis_backup_pre_audit/`
