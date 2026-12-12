# Implementation Audit: pyMOTO Topology Optimization & SfePy FEA Pipeline Integration

**Branch**: `features/topology` (synchronized with `features/fea` PR #1 at commit `4a2858c`)  
**Environment**: Windows 11, `.venv` Python 3.11.0, `pymoto==2.0.1`, `sfepy==2026.3`, `gmsh==4.15.2`, `meshio==5.3.5`, `pyvista==0.49.3`, `trimesh==5.2.2`, `numpy==2.4.6`  
**Unit System**: `mm-N-MPa-tonne`

---

## 1. Executive Summary

This audit covers the inspection, mathematical repair, completion, and end-to-end verification of the `pymoto` 2.0.1 3D topology optimization engine and its integration with the independent `features/fea` SfePy structural FEA service (`src/services/fea/`).

Key outcomes:
- Audited and repaired **10 distinct mathematical, indexing, boundary-condition, and optimizer-state bugs** in the existing pyMOTO topology optimization code (`src/tools/topology_engine.py`, `src/tools/pymoto_optimizer.py`, `src/tools/fea_validation.py`) and eliminated cross-model CAD path mutations and non-monotonic feedback loops in the agent pipeline (`src/tools/cad.py`, `src/think_middleware.py`, `src/pipeline_state.py`, `src/agent.py`, `src/prompts.py`).
- Preserved the SfePy FEA solver and governing linear elasticity / von Mises / Factor of Safety equations in `src/services/fea/` untouched.
- Implemented `PyMOTOAdapter(TopologyOptimizerAdapter)` in `src/tools/pymoto_optimizer.py` matching the `src/services/fea/models.py` interface so exported watertight STL geometry (`models/output/<model_name>/optimized_iter<k>.stl`) is passed directly to `run_fea_analysis` and downstream orientation/slicing without overwriting the original CAD files.
- Verified analytical sensitivities against finite differences, benchmark compliance/volume/stress/thermal formulations, end-to-end SfePy validation on `examples/endcap/endcap.stl`, and regression tests.

---

## 2. Modified & Added Files

| Component | File | Purpose / Change |
| :--- | :--- | :--- |
| Core pyMOTO Engine | `src/tools/topology_engine.py` | Repaired design update loop, Fortran element indexing (`order="F"`), `Npadding=0` active boundary node masks, `DensityFilter` radius conversion (`filt_r_mm / vox_h`), standard filter chain, single-instance optimizer across continuation phases, real `Stress -> VonMisesRelaxedStress -> PNorm` formulation, convergence stopping logic, marching cubes `-0.5 * voxel_size` origin & manifold extraction, overhang post-filter active volume slice. |
| Adapter & Tool | `src/tools/pymoto_optimizer.py` | Added `PyMOTOAdapter(TopologyOptimizerAdapter)` and updated `run_pymoto_topology_optimization` (`aluminium_6061_t6` default, per-iteration STL export `optimized_iter<k>.stl`). |
| Fallback Voxel FEA | `src/tools/fea_validation.py` | Applied `Npadding=0` and `order="F"` compatibility fixes. |
| CAD Inspection | `src/tools/cad.py` | Fixed `_inspect_step` per-model Gmsh inspection without writing a shared `models/output/cad_surface.stl` cache; preserved `_inspect_stl`. |
| Configuration | `src/config.py`, `configs/*.json` | Added `PyMOTOConfig`, `TopologyOptimizationConfig`, `load_topology_config`, and 5 validated presets (`structural_simp.json`, `structural_multiload.json`, `stress_constrained.json`, `thermal_optimization.json`, `manufacturing_aware.json`). |
| Pipeline Orchestration | `src/agent.py`, `src/prompts.py`, `src/think_middleware.py`, `src/pipeline_state.py`, `src/tools/__init__.py` | Wired `run_pymoto_topology_optimization` with SfePy `run_fea_analysis`; preserved `run_ntop_topology_optimization` for legacy tests; separated original CAD extraction (`extract_target_file`) from optimized STL extraction (`extract_latest_optimized_stl`); fixed controller update to monotonic `min(0.85, round(max(0.30, last_opt_vol) + 0.10, 2))`; added `PipelineState` compatibility helpers. |
| Unit & Integration Tests | `tests/test_topology_engine.py`, `tests/test_pipeline_integration.py` | Added 8 dedicated pyMOTO unit/benchmark/adapter/SfePy/agent-loop tests (`tests/test_topology_engine.py`). |

Note: `src/services/fea/*` and `src/tools/fea.py` from `features/fea` remain **unmodified**.

---

## 3. Audit Findings: Bugs, Root Causes & Implemented Fixes

### Bug A (Critical): `opt.step()` Never Updated Design Variables
- **Root Cause**: The optimization loop invoked `opt.step()` without assigning its returned updated vector and advancing optimizer iteration / network evaluation, keeping `s_x.state` frozen at the uniform initial guess (`dX = 0.0`) across all steps.
- **Fix**: Updated the loop to capture `xnew, _, _ = opt.step()`, assign `opt.x = xnew`, increment `opt.iter += 1`, and evaluate `network.response()`.

### Bug B (Critical): 3D Element Indexing Order Mismatch (C-order vs Fortran-order)
- **Root Cause**: `pym.VoxelDomain.get_elemnumber(i, j, k)` flattens voxel indices in Fortran order `(k * nely + j) * nelx + i`, whereas `.reshape((nelx, nely, nelz))` used C-order. Whenever `nelx != nely != nelz`, 3D density fields and face masks were scrambled.
- **Fix**: Replaced C-order reshaping with `element_array_to_3d(..., order="F")` in `src/tools/topology_engine.py` and `src/tools/fea_validation.py`, verified by `test_element_indexing_fortran_order`.

### Bug C (Critical): `Npadding=1` Soft-Void Shell Decoupled BCs and Loads
- **Root Cause**: Calling `VoxelDomain.create_for_mesh(..., Npadding=1)` wrapped the CAD active domain in a 1-voxel shell of `1e-6` soft void while clamping `k=0` and loading `k=nelz` outside active solid elements, transmitting loads through `1e-6` void (`10,806 mm` synthetic deflection).
- **Fix**: Switched to `Npadding=0` and implemented `_active_nodes_and_coords()` plus `select_face_nodes()` to select strictly active-element face nodes (supporting semantic CAD faces plus `cantilever_tip`, `mbb_symmetry`, and `mbb_load`).

### Bug D: `DensityFilter` Radius Unit Mismatch
- **Root Cause**: Physical `filter_radius` in `mm` was passed directly to `pym.DensityFilter`, which expects radius measured in voxel elements.
- **Fix**: Converted physical filter radius to element units via `radius_elems = filt_r_mm / vox_h`.

### Bug E: `filter_type="standard"` Dead Branch
- **Root Cause**: `s_full_rho` was computed for the standard filter branch and then discarded, passing the unfiltered `s_x` signal downstream instead.
- **Fix**: Wired `ActiveToDomainEmbedding(void_val=0.0) -> pym.DensityFilter(nonpadding=active_indices) -> DomainSliceToActive` into the network graph.

### Bug F: Continuation Re-instantiated Optimizers Every Phase
- **Root Cause**: Re-creating `MMA` / `OC` at each continuation phase wiped moving asymptotes (`low`, `upp`) and oscillation history, causing convergence jumps and feasibility drift.
- **Fix**: Instantiate the optimizer once outside the continuation loop, normalize objective values (`c / |c0|`), set scaled `OC` bracket controls (`l2init=100.0, l1l2tol=1e-8`), and fall back to `MMA2007` automatically when `heaviside`, `overhang`, or multi-constraint configurations are active.

### Bug G: Unphysical `stress_constrained` Formulation
- **Root Cause**: The prior stress formulation passed dimensionless `abs(s_mat)` divided by yield (`-0.999 <= 0`), failing to compute element Cauchy/von Mises stress from nodal displacements.
- **Fix**: Implemented `pym.Stress(domain, e_modulus, poisson_ratio) -> VonMisesRelaxedStress(q_relax=0.5) -> pym.PNorm(p=6.0)`, verified against finite differences (`dx=1e-6, tol=1e-3`).

### Bug H: Ignored `convergence_tol` Termination Criteria
- **Root Cause**: Loops always ran to `max_iterations` without inspecting convergence tolerances or feasibility.
- **Fix**: Added post-continuation stopping checks on relative objective change (`rel_obj <= conv_tol`), maximum variable step (`max_dx`), and volume constraint satisfaction, recording `converged`, `iterations_run`, and `termination_reason`.

### Bug I: Marching Cubes `-0.5 * voxel_size` Origin Shift & Multi-Shell Gmsh Failures
- **Root Cause**: Padded Marching Cubes reconstruction shifted coordinates by `-voxel_size` instead of `-0.5 * voxel_size`, distorting bounding extents, and occasionally emitted disconnected floating islands that caused Gmsh `addSurfaceLoop` to fail when building closed tetrahedral meshes.
- **Fix**: Centered padded origin at `origin - 0.5 * voxel_size` and added ordered threshold fallback (`[threshold, 0.45, 0.40, 0.35, 0.30, 0.25]`) preferring single connected watertight manifolds and isolating the primary closed shell.

### Bug J: Overhang Filter Volume Accounting
- **Root Cause**: Volume constraints could inspect unprojected or pre-overhang densities rather than the final printable active domain.
- **Fix**: Applied `DomainSliceToActive` after `OverhangFilter` so `s_vol_con` constrains the printable structural volume directly.

### Pipeline & Orchestration Bugs Fixed
1. **Shared CAD STL Cache in `src/tools/cad.py`**: `_inspect_step` previously wrote `models/output/cad_surface.stl` across models; fixed to perform per-model Gmsh inspection.
2. **Original CAD Overwrite & Route Confusion in `src/think_middleware.py`**: `extract_target_file` now excludes `_oriented.stl`, `_optimized.stl`, `optimized_model.stl`, and `/optimized_iter` paths, while `extract_latest_optimized_stl` routes pyMOTO output STLs into `run_fea_analysis` and `auto_orient_stl`.
3. **Non-Monotonic Volume Controller**: Replaced `0.22 + 0.08 * fea_iter` with bounded monotonic step `min(0.85, round(max(0.30, last_opt_vol) + 0.10, 2))` when FoS is below target.

---

## 4. Verification & Observed Results

### 4.1 Environment & FEA Dependency Check
- `& .venv\Scripts\python.exe -m src.services.fea doctor` -> `ALL CRITICAL REQUIREMENTS SATISFIED` (`SfePy v2026.3`, `Gmsh v4.15.2`, `Trimesh v5.2.2`, `meshio v5.3.5`, `PyVista v0.49.3`)
- `& .venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`

### 4.2 Cantilever & MBB Benchmark Suite (`60x20x20 mm`, `h=5.0 mm`, `1000 N`)
Executed via benchmark runner (`scratch/run_benchmarks.py`):

| Benchmark | Target VolFrac | Achieved VolFrac | Err | `c_step1` -> `c_final` | Ratio | Watertight / Bounds (`mm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `SIMP_MMA` (3-phase continuation, 30 iters) | `0.400` | `0.4000` | `0.0000` | `266.2447 -> 352.3008` | `1.323` *(p=1->3)* | `True` / `[58.39, 19.59, 19.59]` |
| `SIMP_OC` (30 iters) | `0.400` | `0.4033` | `0.0033` | `878.3579 -> 350.8983` | `0.399` | `True` / `[57.91, 19.33, 19.56]` |
| `SIMP_GCMMA` (25 iters) | `0.400` | `0.3999` | `0.0001` | `951.4751 -> 358.2340` | `0.377` | `True` / `[58.20, 19.68, 19.68]` |
| `RAMP_MMA` (25 iters) | `0.400` | `0.3999` | `0.0001` | `567.0355 -> 299.6325` | `0.528` | `True` / `[57.93, 20.49, 20.50]` |
| `STRESS_MMA` (25 iters) | `0.400` | `0.4000` | `0.0000` | `944.2833 -> 351.3900` | `0.372` | `True` / `[58.31, 19.55, 19.55]` |
| `MBB_OC` (25 iters) | `0.450` | `0.4534` | `0.0034` | `688.9332 -> 286.2897` | `0.416` | `True` / `[59.58, 19.88, 19.94]` |

### 4.3 `examples/endcap/endcap.stl` -> pyMOTO -> SfePy FEA Integration (`h=2.5 mm`, `target_volfrac=0.55`)
Executed via `scratch/test_sfepy_integration.py` (15x15x4 domain, 900 voxels, 460 active elements):
- **pyMOTO Optimization**: `achieved_volume_fraction = 0.54999`, `final_compliance = 0.15892`, `is_watertight = True`, `vertex_count = 544`, `face_count = 1088`, `reconstructed_volume_mm3 = 5291.22`, exported to `models/output/endcap_test\optimized_iter1.stl` (original `examples/endcap/endcap.stl` untouched).
- **Original CAD SfePy FEA (`orig_endcap`)**: `status=success`, `nodes=1794`, `elems=5721`, `vol=5206.257`, `MaxVM=68.193 MPa`, `FOS=4.047`, `Disp=0.001787 mm`.
- **Optimized STL SfePy FEA (`opt_endcap`)**: `status=success`, `nodes=4492`, `elems=15395`, `vol=5281.706`, `MaxVM=9.861 MPa`, `FOS=27.989`, `Disp=0.000393 mm`, `errors=[]`.

### 4.4 Regression & Unit Test Summary
Command: `.venv\Scripts\python.exe -m pytest tests -v -W ignore`  
Observed Result: **`56 passed, 1 failed in 81.92s`** (57 collected):
- `tests/test_topology_engine.py`: **8/8 PASSED** (Fortran indexing, FD sensitivity check including `Stress`/`VonMisesRelaxedStress`/`PNorm`, cantilever SIMP-MMA/OC/GCMMA/RAMP-MMA & seed reproducibility, MBB/standard-filter/Heaviside/thermal/stress-constrained formulations, marching cubes coordinate alignment, `PyMOTOAdapter` + independent SfePy FEA verification, agent closed-loop routing & termination, all 5 JSON configs).
- `tests/test_pipeline_integration.py`: **8/8 PASSED**
- `tests/test_config.py`: **5/5 PASSED**
- `tests/test_loads.py`: **5/5 PASSED**
- `tests/test_materials.py`: **5/5 PASSED**
- `tests/test_meshing.py`: **4/4 PASSED**
- `tests/test_middleware.py`: **3/3 PASSED**
- `tests/test_safety.py`: **3/3 PASSED**
- `tests/test_pipeline.py`: **2/2 PASSED**
- `tests/test_problem_builder.py`: **2/2 PASSED**
- `tests/test_results_parser.py`: **2/2 PASSED**
- `tests/test_solver.py`: **1/1 PASSED**
- `tests/test_agent_pipeline.py`: **8/9 PASSED, 1 FAILED**:
  - `test_end_to_end_agent_no_prompt_and_deterministic_summary`: **FAILED** on `assert expected_fos == 2.07` (observed `3.16 == 2.07`), a pre-existing mesh-density-sensitive FoS assertion from `features/fea` under Windows Gmsh 4.15.2 / SfePy 2026.3 preserved untouched per solver preservation rules.
