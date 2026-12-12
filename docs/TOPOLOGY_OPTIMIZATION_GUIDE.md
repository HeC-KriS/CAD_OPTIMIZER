# pyMOTO Topology Optimization Engine: User & Engineering Guide

## 1. Overview & Capability Matrix

The **pyMOTO Topology Optimization Engine** (`src/tools/topology_engine.py`) provides a modular, mathematically rigorous, and computationally efficient 3D density-based topology optimization framework built upon **pyMOTO 2.0.1**.

### Key Capabilities:
- **Material Models**: SIMP (Solid Isotropic Material with Penalization) and RAMP (Rational Approximation of Material Properties) with smooth continuation schedules.
- **Optimization Solvers**: Method of Moving Asymptotes (MMA2007), Globally Convergent MMA (GCMMA), and Optimality Criteria (OC).
- **Physical Formulations**: Minimum structural compliance, multi-load case compliance, displacement-constrained design, P-norm stress aggregation, and thermal Poisson heat dissipation.
- **Filtering & Regularization**:
  - `ActiveDomainFilter`: Normalizes density filtering exclusively over active solid elements, eliminating void padding leakage and achieving exact target volume fraction matching ($error < 10^{-12}$).
  - `HeavisideProjection`: Smooth tanh-based threshold projection with steepness continuation ($\beta \to \beta_{max}$).
  - `OverhangFilter`: Additive manufacturing overhang constraint filter based on Langelaar (2016, 2017) ensuring self-supporting printability.
- **Sensitivity Verification**: Integrated numerical vs. analytical gradient checking using `pymoto.finite_difference`.
- **Watertight Reconstruction**: Adaptive isovalue marching cubes with normal correction, degenerate face filtering, and isolated component removal.

---

## 2. Mathematical Formulations

### A. Material Interpolation Models

#### 1. SIMP (Solid Isotropic Material with Penalization)
Young's modulus $E(\rho)$ is related to pseudo-density $\rho \in [0, 1]$ by:
$$E(\rho) = E_{min} + \rho^p (E_0 - E_{min})$$
where:
- $E_0$ is the solid material Young's modulus (e.g. 110 GPa for Ti-6Al-4V).
- $E_{min} = 10^{-6} E_0$ is the artificial stiffness of void elements to prevent stiffness matrix singularity.
- $p$ is the penalization exponent (typically $p = 3.0$).

**Analytical Gradient**:
$$\frac{\partial E}{\partial \rho} = p \rho^{p-1} (E_0 - E_{min})$$

#### 2. RAMP (Rational Approximation of Material Properties)
The RAMP formulation avoids zero derivative at $\rho = 0$:
$$E(\rho) = E_{min} + \frac{\rho}{1 + q(1 - \rho)} (E_0 - E_{min})$$
where $q$ is the RAMP curvature parameter (typically $q = 4.0$).

**Analytical Gradient**:
$$\frac{\partial E}{\partial \rho} = \frac{1 + q}{(1 + q(1 - \rho))^2} (E_0 - E_{min})$$

---

### B. Active-Domain Density Filter (Zero Leakage)

Standard whole-domain density filtering dilutes densities along geometry boundaries because the convolution denominator $H_s = \sum_j H_{ij}$ sums over non-design void elements. This causes an initial uniform design variable $x = 0.35$ to drop to $\rho \approx 0.11$, severely distorting volume constraints.

To eliminate this artifact, `ActiveDomainFilter` restricts the convolution matrix $\mathbf{H}$ strictly to active solid elements:
$$\mathbf{H}_{act} = \mathbf{H}[active, active]$$
$$H_{s,act,i} = \sum_{j \in active} H_{act,ij}$$
$$\rho_{act,i} = \frac{\sum_{j \in active} H_{act,ij} x_j}{H_{s,act,i}}$$

**Preservation Property**:
$$\frac{1}{N_{act}} \sum_{i \in active} \rho_{act,i} = \frac{1}{N_{act}} \sum_{j \in active} x_j = V_{target}$$
Achieves exact target volume fraction matching without numerical boundary dissipation.

---

### C. Heaviside Threshold Projection

To eliminate intermediate grayscale densities and produce crisp solid-void ($0-1$) boundaries, smooth Heaviside projection is applied:
$$\tilde{\rho} = \frac{\tanh(\beta \eta) + \tanh(\beta (\rho - \eta))}{\tanh(\beta \eta) + \tanh(\beta (1 - \eta))}$$
where:
- $\eta = 0.5$ is the binarization threshold.
- $\beta$ is the projection steepness. Continuation progressively increases $\beta$ from $\beta_{init} = 1.0$ to $\beta_{max} = 8.0$.

---

## 3. Configuration Guide

Topology optimization problem setups are configured via declarative JSON files in `configs/` or instantiated via `TopologyOptimizationConfig` in Python:

```json
{
  "formulation": "compliance",
  "material_model": "SIMP",
  "optimizer": "MMA",
  "simp_penalty": 3.0,
  "use_continuation": true,
  "continuation_steps": 3,
  "filter_type": "active_domain",
  "filter_radius": 4.5,
  "voxel_size": 3.0,
  "target_volfrac": 0.35,
  "applied_load_n": 5000.0,
  "load_direction": [0.0, 0.0, -1.0],
  "material_name": "Ti-6Al-4V",
  "e_modulus": 110000.0,
  "poisson_ratio": 0.34,
  "yield_strength": 880.0,
  "max_solver_iterations": 30,
  "move_limit": 0.1,
  "convergence_tol": 0.0001
}
```

### Parameter Reference Table:

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `formulation` | `str` | `"compliance"` | `"compliance"`, `"multi_load"`, `"stress_constrained"`, `"thermal_compliance"`, `"displacement_constrained"` |
| `material_model`| `str` | `"SIMP"` | `"SIMP"` or `"RAMP"` |
| `optimizer` | `str` | `"MMA"` | `"MMA"` (MMA2007), `"GCMMA"`, or `"OC"` |
| `simp_penalty` | `float` | `3.0` | SIMP exponent $p \in [1.0, 6.0]$ |
| `ramp_q` | `float` | `4.0` | RAMP parameter $q \in [0.0, 10.0]$ |
| `use_continuation`| `bool` | `true` | Incrementally increases penalization / projection beta |
| `filter_type` | `str` | `"active_domain"` | `"active_domain"`, `"heaviside"`, `"overhang"`, `"standard"` |
| `filter_radius` | `float` | `4.5` | Convolution radius in mm (typically $1.5 \times$ voxel size) |
| `voxel_size` | `float` | `3.0` | Voxel dimension in mm for domain discretization |
| `target_volfrac`| `float` | `0.35` | Target solid volume fraction constraint |
| `applied_load_n`| `float` | `5000.0` | Operational force magnitude in Newtons |
| `load_direction`| `list` | `[0, 0, -1]` | 3D unit load vector $[F_x, F_y, F_z]$ |
| `max_solver_iterations` | `int` | `30` | Solver iteration count per optimization cycle |

---

## 4. Execution Patterns

### Python API Execution
```python
from src.tools.topology_engine import TopologyOptimizationEngine
from src.config import load_topology_config

# Load declarative problem configuration
config = load_topology_config("configs/structural_simp.json")
engine = TopologyOptimizationEngine(config)

# Execute optimization
result = engine.solve(
    cad_path="models/sample_bracket.step",
    volume_fraction=0.35,
    iteration=1,
    max_iterations=3,
    output_dir="models/output/sample_bracket",
    verify_sensitivities=True,
)

print(f"Convergence compliance: {result['final_compliance']:.4e}")
print(f"Watertight STL path: {result['optimized_stl_path']}")
```

### CLI Execution
```powershell
# Run topology-only optimization mode
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode topology-only --config configs/structural_simp.json

# Run multi-load formulation
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode topology-only --config configs/structural_multiload.json

# Run additive-manufacturing-aware overhang constrained optimization
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode topology-only --config configs/manufacturing_aware.json
```
