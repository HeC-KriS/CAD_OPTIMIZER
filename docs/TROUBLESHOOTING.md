# Troubleshooting & Diagnostic Guide

## 1. Quick Diagnostic Checklist

When encountering pipeline anomalies, execute the following verification commands from the project root:

```powershell
# 1. Verify isolated virtual environment is being used
& .venv\Scripts\python.exe -c "import sys; print(sys.executable)"

# 2. Verify NumPy 2.x and pyMOTO 2.0.1 installation
& .venv\Scripts\python.exe -c "import numpy, pymoto; print('NumPy:', numpy.__version__, '| pyMOTO:', pymoto.__version__)"

# 3. Verify zero broken package dependencies
& .venv\Scripts\python.exe -m pip check

# 4. Verify all unit and integration tests pass
& .venv\Scripts\python.exe -m pytest -v
```

---

## 2. Common Issues, Root Causes, and Remediation

### Issue 1: JAX / `ml_dtypes` NumPy C-API Incompatibility
- **Symptom**:
  ```
  RuntimeError: module compiled against API version 0x10 but this version of numpy is 0x12
  ImportError: numpy.core.multiarray failed to import
  ```
- **Root Cause**: The user's global Python environment contains JAX / `ml_dtypes` compiled for NumPy 1.x, which conflicts when imported in a NumPy 2.x context.
- **Remediation**:
  Ensure all executions strictly invoke `.venv\Scripts\python.exe`. Never use global `python` without activating the virtual environment.

---

### Issue 2: Ollama Connection Failure (`All connection attempts failed`)
- **Symptom**:
  ```
  [!] Failed to execute agent: All connection attempts failed
  ```
- **Root Cause**: The local Ollama daemon is not running on port 11434, or the specified model is not pulled.
- **Remediation**:
  1. Start the Ollama background service:
     ```powershell
     ollama serve
     ```
  2. In another terminal, verify the model is downloaded:
     ```powershell
     ollama pull qwen2.5-coder:3b
     ollama list
     ```
  3. Verify port responsiveness:
     ```powershell
     curl http://localhost:11434/api/tags
     ```

---

### Issue 3: Infinite Agent ReAct Loops
- **Symptom**: The agent repeatedly calls `auto_orient_stl` or `slice_stl_to_gcode` in an endless cycle.
- **Root Cause**: The LLM emits conversational text after tool completion without recognizing that the terminal stage has passed.
- **Remediation**:
  The system includes active safety mechanisms in `src/agent.py` and `src/pipeline_state.py`:
  - `make_retryable_tool` caches tool results and returns instantly if a stage has completed.
  - `PipelineState.get_next_tool_call()` forces deterministic tool selection once consecutive text responses exceed 2.
  - `is_finished` halts agent execution immediately when `generate_manufacturing_report` finishes.

---

### Issue 4: Marching Cubes Isovalue Failure (`No surface found at given iso value`)
- **Symptom**:
  ```
  RuntimeError: No surface found at the given iso value.
  ```
- **Root Cause**: In early iterations where density is relatively uniform, fixed threshold levels (e.g. 0.35) may not cross any voxel boundaries.
- **Remediation**:
  `reconstruct_density_to_stl` in `src/tools/topology_engine.py` implements a multi-candidate adaptive level search (`0.35`, `0.40`, `0.30`, `0.20`, `0.10`, `0.50`), followed by a bounding box fallback if no isosurface can be extracted, ensuring marching cubes never terminates execution abnormally.

---

### Issue 5: pyMOTO Module Double-Addition (`Module already in network, cannot add twice`)
- **Symptom**:
  ```
  RuntimeError: Module already in network, cannot add twice.
  ```
- **Root Cause**: A single `pym.Module` instance (such as `SystemOfEquations`) was called on multiple distinct signals within the same `pym.Network`.
- **Remediation**:
  Instantiate separate module instances for each distinct evaluation path (e.g., `syst1` and `syst2` for independent load cases).

---

### Issue 6: Disconnected Floating Islands in Optimized Geometry
- **Symptom**: The reconstructed STL contains tiny floating particles of material not connected to the main body.
- **Remediation**:
  `reconstruct_density_to_stl` automatically executes `mesh.split(only_watertight=False)` and isolates the largest connected component, discarding isolated numerical artifacts.
