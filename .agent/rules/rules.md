# Coding Rules & Constraints

## 1. Git Policy (Strict)
- **NEVER** run `git push` or `git pull` without explicit user permission.

## 2. Clarification & Zero-Assumption Policy (Strict)
- **NEVER assume anything**: If you do not know something, are unsure of user intent, or lack critical parameters/context, you **MUST ask the question directly**. Do not guess, improvise, or proceed on unverified assumptions.

## 3. Solver & Dependency Constraints
- **FEA Engine**: SfePy (`sfepy>=2026.0`) and Gmsh (`gmsh>=4.15.0`) only.
- **No External Binaries**: Never introduce or depend on external FEA executables (`ccx`, CalculiX, Code_Aster). All dependencies must be pip-installable via `requirements.txt`.

## 4. Directory & Import Hierarchy
- **FEA Service**: All FEA code lives strictly inside `src/services/fea/`. Never create root-level FEA directories.
- **Relative Imports**: Code within `src/services/fea/` must use relative imports (`from .config import ...`).
- **Tools & Agent**: LangChain manufacturing tools live in `src/tools/`. Core agent logic lives in `src/`.
- **CAD Models**: Input/output models live strictly in `models/` or `examples/`. Generated solver artifacts live in `output/<job_id>/`.

## 5. Engineering Units & Standards
- Standard unit system: **`mm-N-MPa-tonne`**.
  - Length: $\text{mm}$
  - Force: $\text{N}$
  - Stress / Young's Modulus / Pressure: $\text{MPa}$ ($\text{N/mm}^2$)
  - Mass: $\text{tonne}$ ($1\text{ t} = 1000\text{ kg}$)
  - Density: $\text{tonne/mm}^3$ (e.g., Al 6061: $2.70 \times 10^{-9}$)
  - Acceleration / Gravity: $\text{mm/s}^2$ ($g = 9810\text{ mm/s}^2$)

## 6. Code Style & Patterns
- **Typing**: Use standard Python type hints everywhere (`from __future__ import annotations`, `Optional`, `Tuple`, `List`, `Dict`).
- **Schemas**: Use Pydantic v2 (`BaseModel`, `Field`, `model_validator`) for all configs, request payloads, and output summaries.
- **No Boilerplate / Noise**: Write clean, modular, self-documenting code. Avoid redundant comments that rephrase obvious code.
- **Error Handling**: Use structured try/except blocks returning typed status models or descriptive exceptions rather than crashing unhandled.
- **Fast Testing**: Pytest tests must use synthetic geometries (`create_synthetic_box_mesh`) to remain sub-second, isolated, and deterministic.
