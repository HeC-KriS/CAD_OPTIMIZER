# Intelligent, Function-Preserving 3D CAD Topology Optimization (`models/endcap_tool.step`)

**Canonical Verified Run**: `models\output\endcap_tool\run_20261208_013354_55cdd5`  
**Execution Command**: `.venv\Scripts\python.exe main.py --mode intelligent --file_path models/endcap_tool.step --volfrac 0.30 --voxel-size 1.8 --radial-expansion 2.5 --target-fos 2.0 --max-cycles 2`  
**Unit System**: `mm-N-MPa-tonne` ($1\,\text{MPa} = 1\,\text{N/mm}^2$, $1\,\text{N}\cdot\text{m} = 1000\,\text{N}\cdot\text{mm}$)

---

## 1. Component Identity & Inferred Mechanical Function
- **What `models/endcap_tool.step` Does**: From OpenCASCADE B-Rep topological inspection in [cad_analyzer.py](file:///d:/Projects/mtai_proj/src/tools/cad_analyzer.py), `endcap_tool.step` is a closed `MANIFOLD_SOLID_BREP` (`5236.7749 mm^3`, `56` B-Rep faces, `119` curves, bounding box `[-18.151..17.997] x [-18.000..18.000] x [61.900..71.650] mm`):
  - **Central Through-Bore** (`tag=7` cylinder, `R = 10.00 mm`, `ID = 20.00 mm`) with $1 \times 1\text{ mm}$ $45^\circ$ top/bottom chamfers (`tags=6, 56`) to clear a shaft, arbor, or barrel up to `20 mm` OD.
  - **Annular Body** (`OD = 36.00 mm`, `Z = 61.90..69.40 mm`, thickness `7.50 mm`) with flat bottom mating/seating face (`tag=5` plane at `Z = 61.90 mm`, area `527.79 mm^2`) and outer bottom/top chamfers.
  - **8 Protruding Engagement Pins/Lugs** arranged at every $45^\circ$ on Pitch Circle Radius $R_{\text{pcd}} = 15.00\text{ mm}$ (`PCD = 30.00 mm`), protruding `2.25 mm` above the deck (`Z = 69.40 -> 71.65 mm`) with `1.20 mm` shank radius (`OD = 2.40 mm`), root blend fillet, and `1.75 mm^2` flat tip seating lands. Two pins (`-135 deg` and `+45 deg`) are represented as `BSpline surface` patches while the remaining six are analytic `Cylinder+Cone+Torus`.
- **Inferred Functionality**: An **indexed 8-pin rotary spanner / endcap engagement tool & annular collar**. The protruding perimeter pins engage mating circular sockets in a removable endcap to transmit circumferential tightening/loosening torque under axial seating preload while the `20 mm` central bore clears the internal shaft/barrel. *(STEP ISO-10303-21 `FILE_NAME` in raw header: `'DeadAir Front EndCap tool.step'`.)*

## 2. Engineering Load Cases, Supports & Uncertainty Disclosure
Load cases distinguish verified CAD geometry, calculated mechanics, project metadata baselines, and conservative assumptions:

1. **LC1 — Axial Pin Seating / Engagement Compression (`ESTIMATED`)**:
   - `500.0 N` downward `[0, 0, -1]` distributed across the 8 pin top contact lands (`top_face`), reacted at the flat bottom annular mating/drive ring (`bottom_face`).
   - *Source*: `examples/endcap/endcap_config.json` baseline + axial cam-out preload estimate.
2. **LC2 — Torsional Torque Transmission (`CALCULATED`)**:
   - Estimated wrench torque $T = 15.0\text{ N}\cdot\text{m} = 15,000\text{ N}\cdot\text{mm}$ applied circumferentially across the 8 pins at $R_{\text{pcd}} = 15.00\text{ mm}$:
     $$F_{\text{total}} = \frac{T}{R_{\text{pcd}}} = \frac{15000}{15.00} = 1000.0\text{ N} \quad \left(125.0\text{ N/pin}\right)$$
   - Evaluated inside pyMOTO via nodal circumferential tangent vectors $\mathbf{t}_i = \frac{1}{r_i}(-(y_i - c_y), (x_i - c_x), 0)$ scaled per pin, and cross-checked analytically for combined pin root bending + direct shear ($\sigma_{\text{vm,pin}} = \sqrt{\sigma_b^2 + 3\tau^2}$).
3. **LC3 — Asymmetric Combined Wrench Envelope (`CONSERVATIVE_ASSUMPTION`)**:
   - `500.0 N` axial compression combined with `175.0 N` ($0.35\times$) lateral asymmetric `+X` force (resultant `529.74 N`), representing off-axis wrenching / uneven 2-to-3 pin contact and deliberately breaking rotational symmetry.
4. **Sensitivity Sweep Scenarios**: Light (`250 N / 5 N*m`), Nominal (`500 N / 15 N*m`), and Heavy/Seized (`1000 N / 25 N*m`).
5. **Remaining Uncertainties**: Exact mating socket tolerance/depth, actual peak service torque & shock factor, fatigue duty cycle, and final field alloy spec (`Aluminium 6061-T6` from project metadata vs CNC alloy steel if torque exceeds `25 N*m`) are unverified assumptions requiring customer specification prior to final tool release.

## 3. Four-Region Functional CAD Classification & Expanded Design Domain
Implemented in [cad_analyzer.py](file:///d:/Projects/mtai_proj/src/tools/cad_analyzer.py) (`classify_voxel_domain`) and exported to `feature_classification.json` and `design_domain.vti`:

| Region | Mask Signal | Coordinates / Rule | Behavior in pyMOTO |
| :--- | :--- | :--- | :--- |
| **A. Protected Solid** | `preserved_solid_mask` | Central bore collar ($R \in [10.0, 11.6]\text{ mm}$, $Z \in [61.9, 69.4]\text{ mm}$); bottom annular mating ring ($R \in [10.0, 17.7]\text{ mm}$, $Z \in [61.9, 62.9]\text{ mm}$); 8 pin towers ($R \le 1.65\text{ mm}$ around each pin, $Z \in [68.2, 71.65]\text{ mm}$) | Fixed $\rho_e = 1.0$; exempt from density erosion and excluded from removable design volume |
| **B. Protected Void** | `preserved_void_mask` | Central through-bore ($R \le 10.00\text{ mm}$) across full Z span | Fixed $\rho_e = 10^{-6}$ (empty void); strictly wins overlap checks |
| **C. Excluded / Clearance** | `clearance_mask` | Above-deck engagement clearance ($Z > 69.4\text{ mm}$ outside the 8 pins) and outside permitted envelope ($R > R_{\text{outer}} + \Delta R$) | Fixed $\rho_e = 10^{-6}$; prevents pin bridging and outer-envelope interference |
| **D. Designable + Expanded Envelope** | `designable_mask` | Structural web + configurable outward radial expansion ($R \in [11.6, 20.5]\text{ mm}$ for $\Delta R = 2.5\text{ mm}$, $Z \in [61.9, 69.4]\text{ mm}$) excluding Regions A–C | Free optimization variables $x_{\min} \le x_e \le 1.0$; no rotational symmetry enforced |

At `voxel_size = 1.8 mm`, the expanded domain creates a `23 x 23 x 6 = 3,174` voxel grid (`976` designable, `374` preserved solid, `588` preserved void, `1,236` clearance elements).

## 4. pyMOTO Optimization Formulation, Masking, Minimum Member Size & Adapter Audit
- **Adapter Audit**: Investigated `PlaceholderTopologyOptimizerAdapter` in [models.py](file:///d:/Projects/mtai_proj/src/services/fea/models.py) and traced its call graph: it is an unused passthrough stub (`optimizer_name="PlaceholderPassThrough"`, `iterations_run=0`) retained for unit test `test_placeholder_topology_optimizer_adapter`, while live pyMOTO integration is implemented by `PyMOTOAdapter(TopologyOptimizerAdapter)` in [pymoto_optimizer.py](file:///d:/Projects/mtai_proj/src/tools/pymoto_optimizer.py) and `TopologyOptimizationEngine` in [topology_engine.py](file:///d:/Projects/mtai_proj/src/tools/topology_engine.py).
- **Equations Implemented**:
  - **SIMP Material Interpolation**:
    $$E_e(\rho_e) = E_{\min} + \rho_e^p\,(E_0 - E_{\min}), \quad E_0 = 68900\text{ MPa}, \ \nu = 0.33, \ E_{\min}=10^{-6}\,E_0, \ p: 1.5 \rightarrow 3.0$$
  - **Active-Designable Density Filtering + Robust Minimum Member Size Control**:
    `ActiveDomainFilter` applies physical filter radius $R = \max(r_{\text{cfg}}, 0.5\,d_{\min} + 0.25\,h)$ in voxel index units ($R / h$) strictly over `designable_indices`. Optional two-field robust Heaviside tanh projection (`use_robust_projection=True`) evaluates both blueprint ($\eta = 0.50$) and eroded ($\eta = 0.65$) compliance $0.6\,\hat{C}_{\text{blue}} + 0.4\,\hat{C}_{\text{eroded}}$ with continuation ($\beta: 1.5 \rightarrow 6.0$), penalizing any strut below $d_{\min}$.
  - **Functional Mask Composition**: `FunctionalMaskComposer` maps filtered/projected design variables onto `designable_indices`, pins `preserved_solid_indices` at `1.0`, pins void/clearance at `1e-6`, and returns exact adjoint sensitivities $\partial J / \partial x_{\text{design}} = (\partial J / \partial \rho_{\text{full}})[\text{designable\_indices}]$.
  - **Multi-Load Compliance Objective & Designable Volume Constraint**:
    $$\min_{\mathbf{x}_{\text{design}}} \sum_{k=1}^{3} w_k \frac{\mathbf{f}_k^T \mathbf{u}_k}{c_{k,0}} \quad \text{s.t.} \quad \frac{1}{|D|}\sum_{e \in D}\rho_e \le f_{\text{target}}, \quad x_{\min} \le x_e \le 1$$
  - **Optional Stress & Displacement Constraints**: P-norm relaxed von Mises stress (`pym.Stress -> VonMisesRelaxedStress(q=0.5) -> pym.PNorm(p=6.0)`) and `ActiveDisplacementNorm -> PNorm(p=6.0)` when enabled, solved via single-instance `pym.MMA(..., mmaversion="MMA2007")`.
  - **Sensitivity Verification**: Analytical gradients passed directional & coordinate finite-difference checks to relative error `1.99e-06` (`<= 1e-4`).

## 5. Hybrid Functional-Preserving Geometry Reconstruction & SfePy Meshing Integration
- Implemented in [geometry_reconstructor.py](file:///d:/Projects/mtai_proj/src/tools/geometry_reconstructor.py) (`reconstruct_functional_cad_stl`):
  1. Interpolates the Fortran-ordered 3D density array (`element_array_to_3d(..., order="F")`) onto a `0.50 mm` super-sampled SDF grid (`RegularGridInterpolator`).
  2. Composes exact continuous analytical SDF primitives for protected solids (bore collar + $1\text{ mm}$ $45^\circ$ chamfers, flat bottom seating ring at `Z = 61.90 mm`, and 8 smooth-filleted flat-crowned pin towers at `Z = 71.65 mm`) and subtracts exact void/clearance SDFs (`R <= 10 mm` through-bore, `Z > 69.4 mm` pin clearance pockets, and radial envelope `R <= 20.5 mm`).
  3. Extracts closed isosurface (`marching_cubes`), isolates primary connected solid, removes degenerate slivers, applies light Taubin smoothing (`iterations=2, lamb=0.35, nu=-0.36`) keeping all `8/8` pin tips flat (`240` top vertices distributed across pins `[26, 34, 26, 34, 26, 34, 26, 34]`), and verifies dimensions quantitatively (`geometry_validation.json`).
- **Minimal SfePy FEA Integration Fixes** (while keeping `src/services/fea/` constitutive equations, elasticity weak forms, stress/FoS math intact):
  1. Added [constants.py](file:///d:/Projects/mtai_proj/src/common/constants.py) and lazy `FEAPipeline` / tool imports in [src/services/fea/__init__.py](file:///d:/Projects/mtai_proj/src/services/fea/__init__.py) and [src/tools/__init__.py](file:///d:/Projects/mtai_proj/src/tools/__init__.py) so importing units/schemas does not eagerly load SfePy/Gmsh.
  2. In [meshing.py](file:///d:/Projects/mtai_proj/src/services/fea/meshing.py), preserved `angle=20.0` as the primary path and added relaxed surface-classification fallback angles `(25.0, 35.0, 45.0)` ONLY on parametrization exception when meshing organic topology-optimized shells (`euler = 0`).

## 6. Reproducibility Investigation, Closed-Loop Feedback, Gates & Process Compatibility
- **Earlier FEA Inconsistency Root Cause**: Forensics on historical `output/fea_agent/` runs (`fea_optimized_iter1_iter1_c531e5`: `1193.72 MPa / 0.33124 mm / FoS 0.231`, `vol=886.68 mm^3` vs `fea_optimized_iter1_iter2_05150d`: `256.16 MPa / 0.00791 mm / FoS 1.077`, `vol=5855.46 mm^3`) proved two separate files overwrote the same non-versioned `models/output/endcap_tool/optimized_iter1.stl` path across pre-fix vs post-fix builds; identical inputs ran bit-for-bit identically (`0.000` variance). Versioned `run_<timestamp>_<hex>/cycle_XX/` directories eliminate cross-run file collisions permanently.
- **Canonical Endcap Results (`run_20261208_013354_55cdd5`)**:
  - **Volume & Mass Reduction**: Original `5236.77 mm^3` $\rightarrow$ Final STL `3920.71 mm^3` (**`25.13%` reduction**, ratio `0.7487`), designable fraction `0.3000` (target `0.30`), mask integrity verified (`True`).
  - **Protected Interface Comparison**: Bore `ID = 19.986 mm` (`20.000 mm` nominal, open `True`), `8/8` engagement pins (`max shift = 0.137 mm`), bottom seating area `509.38 mm^2`, `is_watertight = True`, `nonmanifold_edges = 0`, single connected solid, asymmetric envelope growth `[-18.75..20.49] x [-18.79..19.19] x [61.90..71.65] mm`.
  - **Multi-Load SfePy FEA (`Aluminium 6061-T6`, `2194` nodes, `7084` tets)**:
    - `LC1_axial` (`500 N`): `MaxVM = 93.036 MPa`, `MaxDisp = 0.003408 mm`, **`FoS = 2.967 >= 2.00`**
    - `LC3_asymmetric` (`500 N + 175 N lat`): `MaxVM = 116.154 MPa`, `MaxDisp = 0.004557 mm`, **`FoS = 2.376 >= 2.00`**
    - `LC2_torsional_pin_check` (`15 N*m`): Pin root VM `114.14 MPa`, **`FoS = 2.418 >= 2.00`**
    - **Reproducibility Check** (`repro_check_1` vs `repro_check_2`): `identical_mesh_topology = True`, `von_mises_spread_mpa = 0.0`, `displacement_spread_mm = 0.0`.
- **Structural Acceptance Gate & Process Compatibility ([closed_loop_pipeline.py](file:///d:/Projects/mtai_proj/src/tools/closed_loop_pipeline.py), [slicer.py](file:///d:/Projects/mtai_proj/src/tools/slicer.py))**:
  - Failed validations set `status="REJECTED"`, `production_approved=False`, and adapt optimization constraints (`stress_constrained`, `min_member_size_mm`, `target_volfrac`) into a new `cycle_02/optimized_model.stl` up to `max_outer_cycles`.
  - Metallic materials (`aluminium_6061_t6`, `steel_1045`, `stainless_304`, `titanium_ti6al4v`) recommend **5-axis CNC machining (`cnc_machining_5axis`) / Metal LPBF** and block polymer FDM production slicing (`status="blocked_process_mismatch"`).

## 7. Artifact Inventory & Verification Test Summary
Every versioned run produces all 11 required artifacts inside `models/output/endcap_tool/<run_id>/`:
`optimization_config.json`, `engineering_assumptions.json`, `feature_classification.json`, `design_domain.vti`, `optimized_density.npy`, `optimization_history.json`, `optimized_design.vti`, `optimized_model.stl`, `geometry_validation.json`, `fea_result.json`, and `engineering_report.md` (plus `manufacturing_compatibility.json` and `engineering_analysis.md`).

- **Environment**: `.venv\Scripts\python.exe -m src.services.fea doctor` -> `ALL CRITICAL REQUIREMENTS SATISFIED`; `pip check` -> `No broken requirements found.`
- **Full Pytest Suite (`.venv\Scripts\python.exe -m pytest tests -v -W ignore`)**: **`61 passed, 1 failed in 325.02s`** (`62` collected):
  - `tests/test_intelligent_pipeline.py`: **5/5 PASSED** (functional analysis, FD sensitivity check on masks + multi-load + stress + displacement, asymmetric expanded domain + 8/8 pins + open bore, acceptance gate & process compatibility, genuine feedback rejection + approved reproducible pipeline run)
  - `tests/test_topology_engine.py`: **8/8 PASSED**
  - `tests/test_pipeline_integration.py`: **8/8 PASSED**
  - `tests/test_config.py`, `test_loads.py`, `test_materials.py`, `test_meshing.py`, `test_middleware.py`, `test_pipeline.py`, `test_problem_builder.py`, `test_results_parser.py`, `test_safety.py`, `test_solver.py`: **ALL PASSED** (`32/32`)
  - `tests/test_agent_pipeline.py`: **8/9 PASSED, 1 FAILED** (`test_end_to_end_agent_no_prompt_and_deterministic_summary`: pre-existing `assert 3.16 == 2.07` mesh-density assertion preserved untouched in `tests/test_agent_pipeline.py`).
