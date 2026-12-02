# Repository Architecture & Context

## 1. System Overview
`ntop_optim` is an autonomous engineering system with two core subsystems:
1. **Generative Manufacturing Agent**: LangChain/LangGraph ReAct agent executing a closed-loop pipeline:
   $$\text{CAD Ingest} \longrightarrow [\text{nTop Optimization} \longleftrightarrow \text{FEA Structural Check}] \longrightarrow \text{Auto-Orientation} \longrightarrow \text{Slicing \& G-Code}$$
2. **Automated FEA Service**: Pure-Python SfePy + Gmsh backend service for linear static structural verification and Factor of Safety (FOS) evaluation.

## 2. Directory Layout
```text
ntop_optim/
├── .agent/
│   ├── rules/rules.md              # Coding standards & constraints
│   └── context/context.md          # Architecture map & entry points
├── src/
│   ├── agent.py                    # LangGraph ReAct agent loop
│   ├── config.py                   # LLMConfig (Ollama) & AgentSettings
│   ├── prompts.py                  # Dynamic system prompts & closed-loop instructions
│   ├── think_middleware.py         # Reasoning model (<think>) output sanitizer
│   ├── logger.py                   # Terminal status logging & animated spinners
│   ├── tools/                      # Agent tool implementations
│   │   ├── cad.py                  # STEP/STL model ingestion & bounding box
│   │   ├── ntop.py                 # Topology optimization (mocked/lightweighting loop)
│   │   ├── fea.py                  # Agent FEA analysis tool wrapper (SfePy + Gmsh)
│   │   ├── orientation.py          # Trimesh convex hull print orientation
│   │   └── slicer.py               # Headless PrusaSlicer & geometric slicing engine
│   └── services/
│       └── fea/                    # Canonical FEA analysis service
│           ├── config.py           # AnalysisRequest & load schemas (Pydantic v2)
│           ├── models.py           # Result models & PlaceholderTopologyOptimizerAdapter
│           ├── materials.py        # 8-material calibrated engineering database
│           ├── geometry.py         # CAD mesh ingestion, watertightness & scale repair
│           ├── meshing.py          # Gmsh tetrahedral meshing & VolumeMesh
│           ├── boundary_conditions.py # Semantic face & bbox selectors
│           ├── loads.py            # Surface tractions & natural language prompt parser
│           ├── sfepy_problem_builder.py # Hooke's elasticity & SfePy problem assembly
│           ├── solver.py           # SfePy direct linear elasticity solve
│           ├── results_parser.py   # Displacement, Cauchy/von Mises stress, VTK export
│           ├── safety.py           # FOS calculation & stress concentration warnings
│           ├── report.py           # result.json, report.md, PyVista contour image
│           ├── pipeline.py         # 7-stage FEAPipeline orchestrator
│           └── cli.py              # Typer CLI commands
├── models/                         # Central repository for CAD (.step, .stl, .gcode)
├── examples/endcap/                # Sample tooling endcap model & config
├── output/                         # Generated artifacts per job (mesh, results, reports)
├── tests/                          # Pytest test suites
├── main.py                         # CLI entrypoint for Autonomous Agent pipeline
├── requirements.txt                # pip dependencies
└── pytest.ini                      # Pytest configuration
```

## 3. Key Entry Points
- **Manufacturing Agent CLI**:
  ```bash
  python main.py --file_path models/sample_bracket.step
  ```
- **FEA Service CLI**:
  ```bash
  python -m src.services.fea doctor
  python -m src.services.fea validate-config examples/endcap/endcap_config.json
  python -m src.services.fea analyze --input examples/endcap/endcap.stl --config examples/endcap/endcap_config.json --output output/endcap_test
  python -m src.services.fea analyze --input examples/endcap/endcap.stl --prompt "Apply 500 N downward on the top face. Fix the bottom face. Material aluminium 6061-t6. FOS 1.5." --output output/endcap_test
  ```
- **Test Runner**:
  ```bash
  python -m pytest tests/test_*.py -v
  ```

## 4. Key Data Models & Schemas
- **`src.services.fea.config.AnalysisRequest`**: Job ID, CAD path, material, boundary conditions, loads, mesh settings, safety criteria, output settings.
- **`src.services.fea.config.MaterialConfig`**: Young's modulus ($E$), Poisson's ratio ($\nu$), density ($\rho$), yield strength ($S_y$), UTS ($S_{ut}$).
- **`src.services.fea.models.FEAResult`**: Structured run outcome containing `displacement`, `stress`, `safety` (FOS, margin, status), and file paths to artifacts.
- **`src.services.fea.models.PlaceholderTopologyOptimizerAdapter`**: Protocol-compliant placeholder for future pyMOTO / PyTopo3D topology optimization integration.
- **`src.config.LLMConfig`**: Local Ollama settings (model, temperature, context size, retries, thinking model auto-detection).
