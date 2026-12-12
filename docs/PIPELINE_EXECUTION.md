# Pipeline Execution & Operation Manual

## 1. Prerequisites & Environment Setup

The system operates in an isolated Python 3.11 virtual environment with strict NumPy 2.x and pyMOTO 2.0.1 compatibility.

### Activating the Virtual Environment:
```powershell
# In PowerShell from project root:
cd D:\Projects\mtai_proj
.\.venv\Scripts\Activate.ps1
```

### Verifying Environment Health:
```powershell
& .venv\Scripts\python.exe -m pip check
& .venv\Scripts\python.exe -m pytest -v
```

---

## 2. Command Line Interface (CLI) Reference

The primary entry point is `main.py`:

```
usage: main.py [-h] [--file_path FILE_PATH] [--model MODEL]
               [--ollama-url OLLAMA_URL] [--retries RETRIES] [--thinking]
               [--no-thinking] [--mode {full,topology-only}] [--config CONFIG]
               [--query QUERY]
```

### Available Flags:

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--file_path` | `str` | `models/sample_bracket.step` | Path to target CAD design file (`.step`, `.stl`, `.dxf`) |
| `--mode` | `str` | `full` | Execution mode: `full` (complete AM pipeline) or `topology-only` |
| `--config` | `str` | `None` | Path to declarative topology optimization JSON configuration |
| `--model` | `str` | `.env: OLLAMA_MODEL` | Ollama model override (e.g. `qwen2.5-coder:3b`, `deepseek-r1:1.5b`) |
| `--ollama-url`| `str` | `http://localhost:11434` | Ollama API endpoint base URL |
| `--retries` | `int` | `3` | Maximum LLM retry attempts per generation (1 - 5) |
| `--thinking` | `flag`| Auto-detected | Force-enable reasoning model `<think>` tag middleware |
| `--no-thinking`| `flag`| Auto-detected | Force-disable reasoning model middleware |
| `--query` | `str` | `None` | Custom natural language directive for agent execution |

---

## 3. Standard Execution Modes

### Mode 1: Full Autonomous Manufacturing Pipeline
Executes the complete 8-stage pipeline from raw CAD to 3D printer G-code:

```powershell
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode full
```

**Workflow Executed**:
1. CAD Ingest & Bounding Box Inspection
2. pyMOTO 3D Topology Optimization
3. Structural FEA Validation (Closed-Loop FoS Check)
4. OpenCASCADE B-Rep Solid STEP Export
5. Additive Manufacturing Overhang Analysis
6. Automatic Print Bed Orientation ($Z$-height Minimization)
7. Headless Slicing & Machine G-Code Generation
8. Consolidated Engineering Report Export

---

### Mode 2: Dedicated Topology Optimization Mode
Runs only the structural lightweighting and FEA stages without downstream slicing:

```powershell
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode topology-only --config configs/structural_simp.json
```

**Workflow Executed**:
1. CAD Ingest & Surface Discretization
2. pyMOTO 3D Topology Optimization with Active Domain Filtering
3. Structural FEA Validation & Isosurface Marching Cubes Reconstruction
4. Engineering Report Export

---

### Mode 3: Additive Manufacturing Aware Optimization
Enforces Langelaar overhang self-supporting constraints during topology optimization:

```powershell
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode full --config configs/manufacturing_aware.json
```

---

### Mode 4: Multi-Load Case Engineering Design
Optimizes the structure against combined vertical and transverse lateral load cases:

```powershell
& .venv\Scripts\python.exe main.py --file_path models/sample_bracket.step --mode full --config configs/structural_multiload.json
```

---

## 4. Verification and Output Inspection

Upon completion, inspect generated artifacts in `models/output/<model_name>/`:

```powershell
# View generated summary report
Get-Content models/output/sample_bracket/pipeline_report.md

# Inspect FEA structural validation metrics
Get-Content models/output/sample_bracket/fea_results.json

# Check first 30 lines of generated G-code toolpath
Get-Content models/output/sample_bracket/machine_toolpath.gcode -TotalCount 30
```
