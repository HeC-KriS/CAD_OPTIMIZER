# Autonomous Generative Manufacturing Agent (`ntop_optim`)

A local-first LangChain engineering agent powered by local Ollama models (**DeepSeek-R1**, **Qwen2.5-Coder**, etc.) that automates the closed-loop generative design and additive manufacturing pipeline:
**CAD Ingest** $\rightarrow$ **[nTop $\leftrightarrow$ FEA Closed-Loop]** $\rightarrow$ **Trimesh Auto-Orientation** $\rightarrow$ **High-Precision Slicing & G-Code Generation**.

---

## Directory Organization

All input models, converted intermediate meshes, oriented STLs, and final `.gcode` outputs live strictly in the [`models/`](file:///c:/Users/Nitesh%20Kumar%20S/Desktop/ntop_optim/models) directory:

```text
ntop_optim/
├── models/                     # Central repository for CAD, STL, and G-code
│   ├── endcap_tool.step        # Sample CAD tool design space
│   ├── sample_bracket.step     # Default input aerospace bracket design space
│   ├── sample_bracket.dxf      # 2D/3D DXF CAD drawing
│   ├── test_primitive.stl      # Generated primitive test mesh
│   ├── test_primitive_oriented.stl # Auto-oriented mesh
│   └── test_primitive.gcode    # Final generated machine-ready G-code
├── src/
│   ├── __init__.py             # Package exports
│   ├── config.py               # Reads OLLAMA_MODEL (supports any Ollama model) from .env
│   ├── logger.py               # Real-time formatted terminal logger with spinner animation
│   ├── prompts.py              # Dynamic closed-loop prompts adapting to thinking/standard models
│   ├── think_middleware.py     # Reasoning model <think> stripper & JSON payload isolator
│   ├── agent.py                # LangChain / LangGraph ReAct agent with automatic retries
│   └── tools/
│       ├── __init__.py         # Manufacturing tools registry
│       ├── cad.py              # Stage 1: Ingest CAD model (auto-resolves models/)
│       ├── ntop.py             # Stage 2/3: nTop topology optimization (closed-loop iteration support)
│       ├── fea_pinn.py         # Stage 2/3: FEA structural validation (feedback loop driver)
│       ├── orientation.py      # Stage 4: Trimesh convex hull auto-orientation (in models/)
│       └── slicer.py           # Stage 5: Headless PrusaSlicer & Built-in Geometric Slicer engine
├── tests/
│   ├── test_manufacturing.py   # Test suite supporting --file_path flag
│   └── test_middleware.py      # Unit tests for <think> stripping and JSON isolation
├── main.py                     # CLI entrypoint supporting --file_path flag
├── local_mcp_agent.py          # Backward-compatibility runner supporting --file_path
├── .env.example                # Example environment variables template
├── requirements.txt            # Dependencies (langchain, trimesh, shapely, networkx, pydantic)
└── README.md                   # Documentation
```

---

## Closed-Loop Optimization Pipeline

1. **CAD Ingest**: Loads `.step`, `.dxf`, or `.stl` geometry from `models/`.
2. **Iterative Optimization $\leftrightarrow$ FEA Validation (Loop Limit: 3)**:
   - **nTop**: Executes topology lightweighting for target volume fraction.
   - **FEA Analysis**: Evaluates structural Factor of Safety ($FoS$).
   - **Loop Decision**:
     - If $FoS < 1.5$ (`NOT GOOD`) and iteration $< 3$: Re-runs nTop with increased volume fraction.
     - If $FoS \ge 1.5$ (`GOOD`) or loop limit reached: Breaks loop and proceeds.
3. **Auto-Orientation**: Uses Trimesh convex hull resting analysis to seat the largest flat facet on the XY plane, minimizing Z-height and overhangs. Exports `models/<name>_oriented.stl`.
4. **Slicing & G-Code Generation**: Invokes headless `prusa-slicer` if available on the system PATH, or runs the built-in high-fidelity geometric slicing engine (`trimesh` + `shapely`) to calculate layer perimeters, rectilinear infill, and volumetric extrusion, exporting production-ready `models/<name>.gcode`.

---

## Usage

### Run Script (`main.py`)

```bash
# Run with default CAD model (models/sample_bracket.step)
python main.py

# Run with custom CAD model via --file_path
python main.py --file_path models/endcap_tool.step
python main.py --file_path models/sample_bracket.step

# Override Ollama model or URL if needed
python main.py --file_path models/endcap_tool.step --model qwen2.5-coder:3b
python main.py --file_path models/endcap_tool.step --model deepseek-r1:7b --thinking
```

### Test Suite (`tests/test_manufacturing.py`)

```bash
# Run test suite with default CAD model
python tests/test_manufacturing.py

# Run test suite on a custom CAD model
python tests/test_manufacturing.py --file_path models/endcap_tool.step
```

---

## Automated FEA Analysis Module (`src/services/fea`)

A pure-Python, headless Finite Element Analysis (FEA) backend service located at `src/services/fea/` built with **SfePy** and **Gmsh** for automated structural validation of topology-optimized 3D models.

- **Location**: [`src/services/fea/`](file:///c:/Users/Nitesh%20Kumar%20S/Desktop/ntop_optim/src/services/fea)
- **100% pip-installable**: No external solver executables, CalculiX, `ccx`, or Code_Aster required.
- **Unit System**: Consistent `mm-N-MPa-tonne` system.
- **Topology Optimizer Ready**: Includes `PlaceholderTopologyOptimizerAdapter` for seamless future integration with pyMOTO or PyTopo3D.

### Architecture & Pipeline Stages

1. **Geometry Ingestion**: Ingests STL or STEP files via Trimesh, repairs non-manifold normals/holes, and auto-scales from meters to millimeters if needed.
2. **Gmsh Meshing**: Generates 3D tetrahedral volume meshes (linear `C3D4` or quadratic `C3D10`) via Gmsh's Python API, with Netgen optimization and automated quality gating.
3. **SfePy Problem Builder**: Formulates 3D isotropic linear elasticity weak forms (`dw_lin_elastic.i.Omega(solid.D, v, u)`), semantic face/bounding-box boundary conditions, and surface traction loads ($F / \text{Area}$ in MPa).
4. **SfePy Solver Execution**: Runs linear static solve headlessly using direct Scipy solvers in pure Python.
5. **Result Parsing**: Evaluates displacement fields, Cauchy stress tensors, von Mises stresses, and principal stresses, exporting production 3D `result.vtk` files.
6. **Factor of Safety (FOS)**: Evaluates ductile materials using von Mises yield criterion ($FOS = S_y / \sigma_{vm}$) and brittle materials using Maximum Principal Tensile stress, detecting stress concentration hot-spots.
7. **Report & Visualization Generation**: Emits machine-readable `result.json`, executive Markdown `report.md`, and headless 3D contour PNG screenshots via PyVista.

### CLI Usage (`src.services.fea`)

```bash
# Check dependencies and solver status (verifies SfePy, Gmsh, Trimesh, PyVista, Meshio)
python -m src.services.fea doctor

# Validate a JSON configuration file
python -m src.services.fea validate-config examples/endcap/endcap_config.json

# Generate mesh and display statistics
python -m src.services.fea mesh examples/endcap/endcap.stl --element-size 3.0

# Run full FEA analysis via JSON config
python -m src.services.fea analyze --input examples/endcap/endcap.stl --config examples/endcap/endcap_config.json --output output/endcap_test

# Run full FEA analysis via Natural Language Prompt
python -m src.services.fea analyze --input examples/endcap/endcap.stl --prompt "Apply 500 N downward on the top face. Fix the bottom face. Use aluminium 6061-T6. Required FOS 1.5." --output output/endcap_test
```

### Python API

```python
from pathlib import Path
from src.services.fea import (
    FEAPipeline,
    AnalysisRequest,
    FixedRegion,
    FaceSelector,
    LoadConfig,
    LoadType,
    TargetRegion,
    MeshSettings,
    SafetyCriteria,
    FailureCriterion,
)

request = AnalysisRequest(
    input_model_path=Path("examples/endcap/endcap.stl"),
    material="aluminium_6061_t6",
    boundary_conditions=[FixedRegion(selector=FaceSelector.BOTTOM_FACE)],
    loads=[
        LoadConfig(
            type=LoadType.FORCE,
            magnitude=500.0,
            unit="N",
            direction=(0.0, 0.0, -1.0),
            target=TargetRegion(selector=FaceSelector.TOP_FACE),
        )
    ],
    mesh_settings=MeshSettings(target_element_size=2.5),
    safety_criteria=SafetyCriteria(required_safety_factor=1.5, failure_criterion=FailureCriterion.VON_MISES_YIELD),
)

pipeline = FEAPipeline()
result = pipeline.run(request)
print(result.summary_line())
print(f"Status: {result.safety.status.value}, FOS: {result.safety.factor_of_safety}")
```
    FailureCriterion,
)

request = AnalysisRequest(
    input_model_path=Path("examples/endcap/endcap.stl"),
    material="aluminium_6061_t6",
    boundary_conditions=[FixedRegion(selector=FaceSelector.BOTTOM_FACE)],
    loads=[
        LoadConfig(
            type=LoadType.FORCE,
            magnitude=500.0,
            unit="N",
            direction=(0.0, 0.0, -1.0),
            target=TargetRegion(selector=FaceSelector.TOP_FACE),
        )
    ],
    mesh_settings=MeshSettings(target_element_size=2.5),
    safety_criteria=SafetyCriteria(required_safety_factor=1.5, failure_criterion=FailureCriterion.VON_MISES_YIELD),
)

pipeline = FEAPipeline()
result = pipeline.run(request)
print(result.summary_line())
print(f"Status: {result.safety.status.value}, FOS: {result.safety.factor_of_safety}")
```

### Running FEA Unit & Integration Tests

```bash
python -m pytest tests/test_*.py -v
```
