# Pipeline Output Artifacts, Data Contracts, and Telemetry

## 1. Output Directory Hierarchy

Every execution generates a dedicated output folder located in `models/output/<model_name>/` alongside root compatibility files in `models/`:

```
models/output/<model_name>/
├── cad_inspection.json         # Stage 1: CAD Ingest metrics & bounding box
├── analysis_surface.stl        # Stage 1: Surface mesh for domain voxelization
├── optimized_density.npy       # Stage 2: 1D NumPy array of pseudo-densities
├── optimized_design.vti        # Stage 2: ParaView 3D grid (density & disp)
├── optimized_model.stl         # Stage 2: Watertight marching cubes STL mesh
├── optimization_history.json   # Stage 2: Step compliance & volume history
├── fea_results.json            # Stage 3: Displacements, stresses, and FoS
├── reconstructed_solid.step    # Stage 4: OpenCASCADE B-Rep Solid STEP
├── am_analysis.json            # Stage 5: Overhang facet analysis & support vol
├── optimized_oriented.stl      # Stage 6: Build-oriented STL on Z=0 bed
├── orientation_metrics.json    # Stage 6: Transformation matrix & Z-height
├── machine_toolpath.gcode      # Stage 7: Production-ready CNC G-code
└── pipeline_report.md          # Stage 8: Consolidated engineering summary
```

---

## 2. Exhaustive Artifact Specification

### 1. `cad_inspection.json`
- **Producer**: `src/tools/cad.py` (`load_cad_model`)
- **Format**: JSON
- **Contents**:
  - `bounding_box`: Dimensions along X, Y, Z (mm).
  - `volume_mm3`: Initial raw solid volume.
  - `surface_area_mm2`: Initial total boundary surface area.
  - `analysis_surface_stl`: Absolute path to the surface discretization mesh.

### 2. `optimized_density.npy`
- **Producer**: `src/tools/topology_engine.py` (`solve`)
- **Format**: Binary NumPy Array (`float64`)
- **Shape**: `(N_total,)` matching `domain.nel`
- **Values**: Continuous pseudo-densities $\rho_e \in [10^{-6}, 1.0]$.
- **Consumer**: `validate_structural_fea`, marching cubes isosurface reconstruction.

### 3. `optimized_design.vti`
- **Producer**: `src/tools/topology_engine.py` via `domain.write_to_vti`
- **Format**: XML VTK ImageData (`.vti`)
- **Contents**:
  - Cell Data: 3D density scalar field `density`.
  - Point Data: 3D nodal displacement vector field `displacement` $[u_x, u_y, u_z]$.
- **Consumer**: ParaView, VTK viewers, web-based 3D visualizers.

### 4. `optimized_model.stl`
- **Producer**: `src/tools/topology_engine.py` (`reconstruct_density_to_stl`)
- **Format**: Binary 3D STL Mesh
- **Guarantees**: Watertight 2-manifold surface, counter-clockwise face winding, outward-pointing normals, zero degenerate faces, disconnected islands filtered.
- **Consumer**: `investigate_and_export_step`, `auto_orient_stl`, 3D slicer.

### 5. `optimization_history.json`
- **Producer**: `src/tools/topology_engine.py`
- **Format**: JSON
- **Contents**:
  - Iteration-by-iteration convergence trajectory: step, phase, compliance, active volume fraction.
  - Overall computation time (seconds).

### 6. `fea_results.json`
- **Producer**: `src/tools/fea_validation.py` (`validate_structural_fea`)
- **Format**: JSON
- **Contents**:
  - `factor_of_safety`: Structural FoS ($\sigma_{yield} / \sigma_{max,vm}$).
  - `max_von_mises_stress_mpa`: Peak von Mises stress in MPa.
  - `max_displacement_mm`: Maximum resultant nodal deflection in mm.
  - `is_good`: Boolean flag (`FoS >= target_fos`).
  - `suggested_volume_fraction`: Monotonically adjusted volume fraction for re-optimization.

### 7. `reconstructed_solid.step`
- **Producer**: `src/tools/step_export.py` (`investigate_and_export_step`)
- **Format**: ISO 10303-21 STEP File (AP214 / AP242)
- **Features**: Genuine B-Rep compound solid geometry suitable for direct import into CAD systems (SolidWorks, Siemens NX, Autodesk Inventor, Fusion 360).

### 8. `am_analysis.json`
- **Producer**: `src/tools/am_analysis.py` (`analyze_additive_manufacturing`)
- **Format**: JSON
- **Contents**:
  - `overhang_facet_count`: Number of facets exceeding critical angle (default $45^\circ$).
  - `overhang_surface_area_mm2`: Total unsupported surface area.
  - `projected_support_volume_mm3`: Projected volume of required sacrificial support structures.

### 9. `optimized_oriented.stl` & `orientation_metrics.json`
- **Producer**: `src/tools/orientation.py` (`auto_orient_stl`)
- **Format**: Binary STL & JSON
- **Guarantees**: Model rotated by optimal SO(3) rotation matrix to minimize build height and support area, translated to rest flush on the build plate at $Z = 0$, centered horizontally at $(X=110, Y=110)$.

### 10. `machine_toolpath.gcode`
- **Producer**: `src/tools/slicer.py` (`slice_stl_to_gcode`)
- **Format**: ISO 6983 G-code Toolpath
- **Contents**:
  - Header with slicing parameters and bounding box extents.
  - Standard machine homing and bed/hotend thermal initialization (`M140`, `M190`, `M104`, `M109`).
  - Dual prime/purge bead routine.
  - Layer-by-layer perimeter wall extrusion contours (`G1 X... Y... E... F...`).
  - Internal rectilinear infill paths.
  - Machine end routine and motor shutdown.

### 11. `pipeline_report.md`
- **Producer**: `src/tools/pipeline_report.py` (`generate_manufacturing_report`)
- **Format**: Markdown
- **Contents**: Comprehensive engineering report summarizing CAD metrics, topology lightweighting percentage, FEA structural stress, AM printability, build time, and file links.
