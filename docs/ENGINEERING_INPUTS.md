# Engineering Inputs, Material Models, and Geometry Specifications

## 1. Supported CAD Input Formats

The ingestion subsystem (`src/tools/cad.py`) supports industrial CAD and geometric representations:

| Format | Extensions | Ingestion Engine | Features Supported |
| :--- | :--- | :--- | :--- |
| **STEP** | `.step`, `.stp` | OpenCASCADE / Gmsh | Solid B-Rep solids, surfaces, compounds, exact topology |
| **STL** | `.stl` | `trimesh`, `numpy-stl` | Faceted triangular surface meshes (ASCII & Binary) |
| **DXF** | `.dxf` | `ezdxf` | 2D/3D profile polylines, extruded design boundaries |

### Geometric Requirements:
- **Units**: Millimeters (mm). Files defined in meters are automatically scaled ($\times 1000$).
- **Watertightness**: Non-manifold or open surface geometries are automatically healed via OpenCASCADE stitching and `trimesh.repair.fix_winding()`.
- **Bounding Box Integrity**: Discretization checks enforce positive non-zero extents along all 3 Cartesian axes ($X, Y, Z > 0$).

---

## 2. Standard Engineering Material Database

The system defines realistic linear elastic mechanical and thermal properties for standard additive manufacturing alloys:

| Alloy | Young's Modulus $E$ (GPa) | Poisson's Ratio $\nu$ | Yield Strength $\sigma_y$ (MPa) | Density $\rho$ ($\text{g/cm}^3$) | Thermal Cond. $k$ ($\text{W/m}\cdot\text{K}$) | Typical Application |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ti-6Al-4V (Grade 5)** | 110.0 | 0.34 | 880.0 | 4.43 | 6.7 | Aerospace brackets, medical implants |
| **AlSi10Mg** | 70.0 | 0.33 | 240.0 | 2.68 | 130.0 | Lightweight heat sinks, automotive casings |
| **316L Stainless Steel** | 193.0 | 0.30 | 500.0 | 7.99 | 16.3 | Marine fittings, chemical processing |
| **Inconel 718** | 205.0 | 0.29 | 1100.0 | 8.19 | 11.4 | High-temperature gas turbines, rocket nozzles |

---

## 3. Discretization & Mesh Sizing Guidelines

The design domain is discretized into a regular voxel grid of size $N_x \times N_y \times N_z$ where $N_i = \lceil L_i / h \rceil + 2 \cdot N_{pad}$.

### Sizing Recommendations:

| Part Scale (Max Extent) | Recommended Voxel Size $h$ | Typical Element Count | Optimization Memory | Solve Time (30 iters) |
| :--- | :--- | :--- | :--- | :--- |
| **Small (< 50 mm)** | $1.5 - 2.5\text{ mm}$ | $20,000 - 80,000$ | $< 500\text{ MB}$ | $10 - 25\text{ s}$ |
| **Medium (50 - 150 mm)** | $3.0 - 4.5\text{ mm}$ | $50,000 - 200,000$| $500\text{ MB} - 1.5\text{ GB}$ | $25 - 60\text{ s}$ |
| **Large (> 150 mm)** | $5.0 - 8.0\text{ mm}$ | $100,000 - 500,000$| $1.5\text{ GB} - 4.0\text{ GB}$ | $60 - 180\text{ s}$ |

---

## 4. Declarative JSON Configuration Schema

Problem formulations are fully declared in JSON format matching the `TopologyOptimizationConfig` Pydantic model:

```json
{
  "formulation": "compliance",
  "material_model": "SIMP",
  "optimizer": "MMA",
  "simp_penalty": 3.0,
  "ramp_q": 4.0,
  "use_continuation": true,
  "continuation_steps": 3,
  "filter_type": "active_domain",
  "filter_radius": 4.5,
  "heaviside_beta_init": 1.0,
  "heaviside_beta_max": 8.0,
  "overhang_angle": 45.0,
  "voxel_size": 3.0,
  "target_volfrac": 0.35,
  "applied_load_n": 5000.0,
  "load_direction": [0.0, 0.0, -1.0],
  "multi_loads": [
    {
      "direction": [0.0, 0.0, -1.0],
      "magnitude_n": 5000.0,
      "weight": 0.65
    },
    {
      "direction": [1.0, 0.0, 0.0],
      "magnitude_n": 1750.0,
      "weight": 0.35
    }
  ],
  "material_name": "Ti-6Al-4V",
  "e_modulus": 110000.0,
  "poisson_ratio": 0.34,
  "yield_strength": 880.0,
  "thermal_conductivity": 6.7,
  "max_solver_iterations": 30,
  "move_limit": 0.1,
  "convergence_tol": 0.0001
}
```
