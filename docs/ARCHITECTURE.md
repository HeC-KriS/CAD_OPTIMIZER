# System Architecture: Autonomous Generative CAD & Additive Manufacturing Pipeline

## 1. Executive Overview

The **Autonomous Generative Manufacturing Pipeline** is an end-to-end engineering system designed to intake raw 3D CAD geometry, synthesize structurally optimized lightweight topology using mathematical physics-based formulations, validate structural integrity via finite element analysis (FEA), repair and reconstruct boundary-representation solid geometry, evaluate additive manufacturing (AM) constraints, determine optimal print bed orientations, and generate production-ready CNC G-code toolpaths.

The system is coordinated by an autonomous LLM reasoning agent (powered by local Ollama models such as `qwen2.5-coder:3b` or DeepSeek-R1 reasoning models) coupled with a deterministic state machine (`src/pipeline_state.py`) and safety middleware (`src/think_middleware.py`). This hybrid architecture guarantees convergence, eliminates infinite tool loops, prevents CAD path mutations, and isolates non-deterministic LLM behavior from critical engineering computations.

---

## 2. End-to-End Pipeline Workflow

```mermaid
flowchart TD
    A["Raw CAD Input (.STEP / .STL)"] --> B["Stage 1: CAD Ingestion & Inspection\n(OpenCASCADE & Gmsh)"]
    B --> C["Stage 2: 3D Topology Optimization\n(pyMOTO Engine: SIMP / RAMP / MMA / OC)"]
    C --> D["Watertight Isosurface Reconstruction\n(Marching Cubes & Normal Repair)"]
    D --> E["Stage 3: Structural FEA Validation\n(Hookean Tensor, Von Mises Stress, FoS)"]
    E --> F{"FoS >= Target FoS (1.5) or\nCycle Cap Reached?"}
    F -- "No: FoS < 1.5 & Cycle < 3" --> G["Closed-Loop Controller:\nMonotonic Delta-V Boost (+0.08..+0.25)"]
    G --> C
    F -- "Yes: FoS >= 1.5 or Cycle == 3" --> H["Stage 4: B-Rep Solid STEP Reconstruction\n(OpenCASCADE Compound Solid Export)"]
    H --> I["Stage 5: Additive Manufacturing Analysis\n(Overhang Vectors, Critical Angles, Support Vol)"]
    I --> J["Stage 6: Automatic Build Orientation\n(Minimal Z-Height, Projected Support Area)"]
    J --> K["Stage 7: Slicing & Machine G-Code Generation\n(Perimeter Contours, Infill, Print Speeds)"]
    K --> L["Stage 8: Comprehensive Engineering Report\n(Markdown Artifacts & JSON Telemetry)"]
```

---

## 3. Component Architecture & Modular Subsystems

The system is partitioned into strictly isolated modular subsystems, ensuring zero cross-module side effects and mathematical reproducibility:

| Subsystem | Source Module | Primary Dependencies | Key Output Artifacts |
| :--- | :--- | :--- | :--- |
| **Agent Orchestrator** | `src/agent.py` | `LangGraph`, `LangChain-Ollama` | Autonomous execution graph, session telemetry |
| **State Machine** | `src/pipeline_state.py` | Standard Library | Immutable state, stage transitions, loop caps |
| **Thought Middleware** | `src/think_middleware.py` | `re`, `json` | Extracted JSON tool calls, stripped `<think>` tags |
| **CAD Ingestion** | `src/tools/cad.py` | `gmsh`, `ezdxf`, `trimesh` | Surface mesh (`analysis_surface.stl`), geometry metadata |
| **Topology Engine** | `src/tools/topology_engine.py` | `pymoto`, `scipy.sparse`, `numpy` | Density field (`.npy`), 3D field (`.vti`), mesh (`.stl`) |
| **pyMOTO Tool Adapter** | `src/tools/pymoto_optimizer.py` | `src.tools.topology_engine` | Backwards-compatible LangChain tool contract |
| **FEA Validation** | `src/tools/fea_validation.py` | `numpy`, `scipy.sparse` | Displacements, Von Mises stress, FoS, `fea_results.json` |
| **B-Rep Solid Export** | `src/tools/step_export.py` | `trimesh`, OpenCASCADE | Solid CAD model (`.step`) |
| **AM Analysis** | `src/tools/am_analysis.py` | `trimesh` | Overhang angles, support volume, printable metrics |
| **Auto-Orientation** | `src/tools/orientation.py` | `trimesh`, `numpy` | Oriented STL (`_oriented.stl`), transformation matrix |
| **Headless Slicer** | `src/tools/slicer.py` | `shapely`, `numpy` | CNC G-code toolpath (`.gcode`), print time estimate |
| **Engineering Report** | `src/tools/pipeline_report.py` | Standard Library | Final comprehensive report (`pipeline_report.md`) |

---

## 4. State Machine & Orchestration Guarantees

In autonomous multi-stage agent workflows, non-deterministic language models frequently encounter failure modes such as:
1. Re-calling tools that have already succeeded (duplicate execution).
2. Mutating the input CAD file path between cycles (e.g. passing an intermediate `.stl` instead of the original `.step` design domain).
3. Inverting controller feedback parameters (e.g., lowering volume fraction when structural safety factor fails).
4. Emitting explanatory conversational text without emitting executable tool calls.

To definitively prevent these failure modes, the system implements an active `PipelineState` machine (`src/pipeline_state.py`):

```mermaid
stateDiagram-v2
    [*] --> IngestCAD
    IngestCAD --> RunTopologyOpt : Analysis STL Created
    RunTopologyOpt --> ValidateFEA : Watertight Mesh Exported
    ValidateFEA --> RunTopologyOpt : FoS < Target & Cycle < Max (V_next > V_curr)
    ValidateFEA --> ExportSTEP : FoS >= Target or Cycle == Max
    ExportSTEP --> AnalyzeAM : Solid STEP Verified
    AnalyzeAM --> AutoOrient : Overhang Angles Computed
    AutoOrient --> SliceGcode : Optimal Bed Vector Aligned
    SliceGcode --> GenerateReport : Machine G-Code Produced
    GenerateReport --> Finished : Report Exported to Brain
    Finished --> [*]
```

### Deterministic State Machine Guarantees:
- **CAD Path Immutability**: The target CAD filepath is stored once upon session initialization and locked. Tools querying the CAD target resolve `get_current_pipeline_state().cad_path`, ensuring that intermediate meshes never overwrite the design domain.
- **Duplicate Execution Interception**: `make_retryable_tool` intercepts incoming tool invocations. If a stage has already completed successfully, the cached result is returned instantly without re-executing expensive physics computations.
- **Hard Iteration Caps**: The outer FEA optimization cycle is strictly capped at `max_fea_cycles` (default: 3). Once `cycle == max_fea_cycles`, the state machine forces transition to `Stage 4` regardless of FoS status.
- **Monotonic Volume Adjustment**: In closed-loop re-optimization, `validate_structural_fea` computes the active solid element density (ignoring void padding) and applies a deterministic monotonic increase $\Delta V \ge 0.08$, bounded by 0.85.

---

## 5. Data Flow and Artifact Lineage

Every generated engineering file follows a strict hierarchical lineage rooted in `models/output/<model_name>/`:

```
models/
├── sample_bracket.step               <-- Input Master CAD Design
├── sample_bracket_optimized.stl      <-- Compatibility Root Link
├── sample_bracket_oriented.stl       <-- Compatibility Root Link
├── sample_bracket.gcode              <-- Compatibility Root Link
└── output/
    └── sample_bracket/
        ├── cad_inspection.json       <-- Bounding box, volume, facets
        ├── analysis_surface.stl      <-- Discrete domain boundary mesh
        ├── optimized_density.npy     <-- Raw 3D density vector (pyMOTO)
        ├── optimized_design.vti      <-- 3D ParaView grid (density & disp)
        ├── optimized_model.stl       <-- Watertight marching cubes mesh
        ├── optimization_history.json <-- Step compliance & active volume
        ├── fea_results.json          <-- Displacements, stresses, FoS
        ├── reconstructed_solid.step  <-- OpenCASCADE solid STEP CAD
        ├── am_analysis.json          <-- Critical overhang facets & area
        ├── optimized_oriented.stl    <-- Z-minimized print orientation
        ├── orientation_metrics.json  <-- Transformation matrix & heights
        ├── machine_toolpath.gcode    <-- Layer-by-layer 3D printer G-code
        └── pipeline_report.md        <-- Complete engineering summary
```
