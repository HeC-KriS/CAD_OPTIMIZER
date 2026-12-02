# Endcap Tool FEA Example (SfePy Engine)

This example demonstrates automated static linear-elastic structural verification of the endcap manufacturing tool model using the pure-Python SfePy FEA engine.

## Model Summary
- **Geometry**: `endcap.stl` (aerospace/tooling endcap bracket, dimensions: ~36 x 36 x 9.75 mm).
- **Material**: Aluminium 6061-T6 ($E = 68,900\text{ MPa}$, $\nu = 0.33$, $S_y = 276\text{ MPa}$).
- **Boundary Condition**: Fully fixed encastre support at bottom mounting flange (`bottom_face`).
- **Load**: 500 N compressive force distributed downward on the top face (`top_face`).
- **Required Factor of Safety**: 1.50 (von Mises yield criterion).

## Running via CLI

### 1. Validate Configuration
```bash
python -m src.services.fea validate-config examples/endcap/endcap_config.json
```

### 2. Generate and Inspect Mesh
```bash
python -m src.services.fea mesh examples/endcap/endcap.stl --element-size 2.5
```

### 3. Run Analysis Pipeline (JSON Config)
```bash
python -m src.services.fea analyze \
  --input examples/endcap/endcap.stl \
  --config examples/endcap/endcap_config.json \
  --output output/endcap_test
```

### 4. Run Analysis Pipeline (Natural Language Prompt)
```bash
python -m src.services.fea analyze \
  --input examples/endcap/endcap.stl \
  --prompt "Apply 500 N downward on the top face. Fix the bottom face. Use aluminium 6061-T6. Required FOS 1.5." \
  --output output/endcap_test
```

## Generated Artifacts in `output/endcap_test/<job_id>/`
- `mesh.msh`: Gmsh tetrahedral mesh.
- `mesh.vtk`: VTK volume mesh.
- `sfepy_problem.py`: Reproducible SfePy problem definition script.
- `result.vtk`: 3D nodal displacement and cell-averaged von Mises stress field.
- `result.json`: Machine-readable structured results.
- `report.md`: Human-readable engineering summary.
- `visualizations/`: Off-screen 3D contour rendering PNG.
