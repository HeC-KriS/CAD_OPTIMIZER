# Optimization Methods, Algorithms, and Formulations

## 1. Problem Formulations

### A. Minimum Compliance Formulation (Single Load Case)
The classical structural topology optimization problem seeks the distribution of material that minimizes total strain energy (structural compliance) subject to a maximum volume fraction constraint:

$$\min_{\mathbf{x}} c(\mathbf{x}) = \mathbf{f}^T \mathbf{u}(\mathbf{x}) = \mathbf{u}^T \mathbf{K}(\mathbf{x}) \mathbf{u}$$

Subject to:
$$\mathbf{K}(\mathbf{x}) \mathbf{u} = \mathbf{f}$$
$$V(\mathbf{x}) = \frac{\sum_{i \in active} \rho_i(\mathbf{x})}{N_{act}} - V_{target} \le 0$$
$$\mathbf{0} \le \mathbf{x}_{min} \le \mathbf{x} \le \mathbf{x}_{max} \le \mathbf{1}$$

Where:
- $\mathbf{x} \in \mathbb{R}^{N_{act}}$ is the vector of continuous design variables defined on active elements.
- $\mathbf{K}(\mathbf{x}) = \sum_e E_e(\rho_e) \mathbf{K}_{e,0}$ is the global finite element stiffness matrix.
- $\mathbf{u}$ is the nodal displacement vector.
- $\mathbf{f}$ is the applied nodal force vector.
- $V_{target}$ is the target fraction of solid material remaining (e.g., 0.35).

**Adjoint Sensitivity**:
$$\frac{\partial c}{\partial x_j} = -\sum_{e} \mathbf{u}_e^T \frac{\partial \mathbf{K}_e}{\partial \rho_e} \mathbf{u}_e \cdot \frac{\partial \rho_e}{\partial x_j}$$
For SIMP penalization ($E_e = E_{min} + \rho_e^p (E_0 - E_{min})$):
$$\frac{\partial c}{\partial \rho_e} = -p \rho_e^{p-1} (E_0 - E_{min}) \mathbf{u}_e^T \mathbf{K}_{e,0} \mathbf{u}_e$$

---

### B. Multiple Load Cases Formulation
In real-world engineering environments, structures must endure combinations of operational loads (e.g. combined bending and torsional shear). The multi-load objective computes a weighted sum of compliances across $M$ distinct load vectors:

$$\min_{\mathbf{x}} C(\mathbf{x}) = \sum_{k=1}^M w_k \left( \mathbf{f}_k^T \mathbf{u}_k \right)$$

Subject to:
$$\mathbf{K}(\mathbf{x}) \mathbf{u}_k = \mathbf{f}_k, \quad k = 1, \dots, M$$
$$V(\mathbf{x}) \le 0$$

Where $\sum_{k=1}^M w_k = 1.0$ (e.g., $w_1 = 0.65$ for vertical downward load, $w_2 = 0.35$ for transverse lateral load).
Each linear system $\mathbf{K} \mathbf{u}_k = \mathbf{f}_k$ is solved independently using dedicated `SystemOfEquations` modules sharing the common stiffness matrix $\mathbf{K}$.

---

### C. Stress-Constrained Formulation (P-Norm Aggregation)
Local von Mises stresses $\sigma_{vm,e}$ cannot be directly constrained for each individual element due to high computational cost and the "singularity phenomenon" of stress constraints. The system aggregates element stresses into a differentiable global proxy via the $P$-norm:

$$\sigma_{PN} = \left( \frac{1}{N_{act}} \sum_{e \in active} (\sigma_{vm,e})^P \right)^{1/P}$$

As $P \to \infty$, $\sigma_{PN} \to \max_e (\sigma_{vm,e})$. In practice, $P = 6$ provides an optimal balance between peak stress capture and numerical conditioning.
The constraint is enforced as:
$$g_{stress}(\mathbf{x}) = \frac{\sigma_{PN}}{\sigma_{yield}} - 1.0 \le 0$$

---

### D. Thermal Compliance Formulation (Poisson Equation)
Thermal heat sink and heat dissipation optimization is formulated via the steady-state thermal conductivity Poisson equation:

$$\mathbf{K}_{th}(\mathbf{x}) \mathbf{T} = \mathbf{Q}$$

$$\min_{\mathbf{x}} c_{th}(\mathbf{x}) = \mathbf{Q}^T \mathbf{T}$$

Where:
- $\mathbf{K}_{th} = \sum_e k_e(\rho_e) \mathbf{K}_{th,e,0}$ is assembled using `pymoto.AssemblePoisson`.
- $k_e(\rho_e) = k_{min} + \rho_e^p (k_0 - k_{min})$ is the interpolated thermal conductivity.
- $\mathbf{Q}$ is the applied nodal heat source vector.
- $\mathbf{T}$ is the steady-state temperature field.

---

## 2. Optimization Solvers & Update Algorithms

### A. Method of Moving Asymptotes (MMA & GCMMA)
MMA (Svanberg 1987, 2007) is the industry standard for non-linear constrained topology optimization. In each outer iteration $k$, the non-linear objective and constraint functions are approximated by strictly convex separable functions based on moving asymptotes $L_j^{(k)}$ and $U_j^{(k)}$:

$$\tilde{f}_i^{(k)}(\mathbf{x}) = r_i^{(k)} + \sum_{j=1}^n \left( \frac{p_{ij}^{(k)}}{U_j^{(k)} - x_j} + \frac{q_{ij}^{(k)}}{x_j - L_j^{(k)}} \right)$$

- **MMA2007**: Features updated asymptote adaptation heuristics that dynamically dampen oscillations when objective signs alternate and accelerate steps when progress is monotonic.
- **GCMMA (Globally Convergent MMA)**: Incorporates an inner loop that evaluates conservatism. If the approximation underestimates the objective, second-order terms are increased to guarantee global convergence.

### B. Optimality Criteria (OC)
For single-constraint compliance minimization, the Optimality Criteria method provides rapid convergence. Design variables are updated using a Lagrange multiplier $\lambda$ bisected to satisfy the active volume constraint:

$$x_j^{(k+1)} = \begin{cases} 
\max(x_{min}, x_j^{(k)} - move) & \text{if } x_j^{(k)} B_j^\eta \le \max(x_{min}, x_j^{(k)} - move) \\
\min(x_{max}, x_j^{(k)} + move) & \text{if } x_j^{(k)} B_j^\eta \ge \min(x_{max}, x_j^{(k)} + move) \\
x_j^{(k)} B_j^\eta & \text{otherwise}
\end{cases}$$

Where $B_j = -\frac{\partial c / \partial x_j}{\lambda \partial V / \partial x_j}$ and $\eta = 0.5$ is a damping coefficient.

---

## 3. Manufacturing Constraints: Langelaar Overhang Filter

For additive manufacturing (e.g. SLM/DMLS metal 3D printing), overhang angles exceeding $\theta_{crit} = 45^\circ$ require support structures that waste material and induce thermal distortion.

The pyMOTO implementation integrates the layer-wise overhang filter formulated by Langelaar (2016, 2017).
Proceeding layer by layer in the build direction $+Z$:
1. The maximum printable density $s_i$ of element $i$ in layer $k$ is determined by the smooth maximum of supporting elements in layer $k-1$:
   $$s_i = \text{smax}(\mathbf{y}_{supp,i})$$
2. The final printable density $y_i$ is obtained via smooth minimum:
   $$y_i = \text{smin}(x_i, s_i)$$

This mathematical filter penalizes self-unsupported features directly in the adjoint sensitivities, forcing the topology optimizer to generate naturally self-supporting geometry requiring zero internal support material.

---

## 4. Sensitivity Verification via Finite Differences

Analytical gradient expressions derived via the adjoint method are verified against numerical central finite differences using `pymoto.finite_difference`:

$$\frac{\partial f}{\partial x_j} \approx \frac{f(\mathbf{x} + \delta \mathbf{e}_j) - f(\mathbf{x} - \delta \mathbf{e}_j)}{2 \delta}, \quad \delta = 10^{-8}$$

The relative discrepancy $\epsilon$ must satisfy:
$$\epsilon = \frac{|(\partial f / \partial x_j)_{analytical} - (\partial f / \partial x_j)_{FD}|}{\max(|(\partial f / \partial x_j)_{analytical}|, 1.0)} < 10^{-4}$$

The test suite in `tests/test_topology_engine.py` validates analytical gradients for all custom modules (`ActiveDomainFilter`, `SIMPInterpolation`, `RAMPInterpolation`, `HeavisideProjection`, `ActiveToDomainEmbedding`), verifying zero sensitivity error.
