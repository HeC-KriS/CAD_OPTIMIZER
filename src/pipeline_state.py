"""Pipeline state tracking, boundary condition parsing, and deterministic summary formatting."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.common.constants import FDM_MATERIALS, FORCE_UNITS as _FORCE_UNITS, NON_FDM_MATERIALS
from src.services.fea.materials import MATERIAL_LIBRARY, _ALIASES

_FACE_CANONICAL = {
    "top": "top_face",
    "top_face": "top_face",
    "bottom": "bottom_face",
    "bottom_face": "bottom_face",
    "left": "left_face",
    "left_face": "left_face",
    "right": "right_face",
    "right_face": "right_face",
    "front": "front_face",
    "front_face": "front_face",
    "back": "back_face",
    "back_face": "back_face",
    "outer": "outer_surface",
    "outer_surface": "outer_surface",
    "inner": "inner_cavity",
    "inner_cavity": "inner_cavity",
    "cavity": "inner_cavity",
}

_FACE_PATTERN = (
    r"(top_face|bottom_face|left_face|right_face|front_face|back_face|"
    r"outer_surface|inner_cavity|top|bottom|left|right|front|back|outer|inner)"
    r"(?:\s+(?:face|surface|cavity))?"
)

_MATERIAL_TEXT_PATTERNS = [
    (r"\b(?:aluminium|aluminum)[\s_\-]*6061(?:[\s_\-]*t6)?\b|\bal[\s_\-]*6061(?:[\s_\-]*t6)?\b", "aluminium_6061_t6"),
    (r"\bsteel[\s_\-]*(?:aisi[\s_\-]*)?1045\b|\baisi[\s_\-]*1045\b", "steel_1045"),
    (r"\btitanium(?:[\s_\-]*ti[\s_\-]*6al[\s_\-]*4v)?\b|\bti[\s_\-]*6al[\s_\-]*4v\b|\bti6al4v\b", "titanium_ti6al4v"),
    (r"\bstainless(?:[\s_\-]*steel)?(?:[\s_\-]*304)?\b|\bss[\s_\-]*304\b", "stainless_304"),
    (r"\bpla\b", "pla"),
    (r"\bpetg\b", "petg"),
    (r"\babs\b", "abs"),
    (r"\bnylon(?:\s*pa12)?\b", "nylon"),
    (r"\bsteel\b", "steel_1045"),
    (r"\b(?:aluminium|aluminum)\b", "aluminium_6061_t6"),
]


def _normalize_face(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    norm = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return _FACE_CANONICAL.get(norm)


def _normalize_material(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    norm = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in MATERIAL_LIBRARY:
        return norm
    return _ALIASES.get(norm)


def _format_num(val: Any) -> str:
    if isinstance(val, bool) or val is None:
        return "N/A"
    if isinstance(val, (int, float)):
        if float(val).is_integer():
            return str(int(val))
        return f"{val:g}"
    return str(val)


def parse_tool_payload(content: Any) -> Dict[str, Any]:
    """Safely parses a ToolMessage payload (dict, JSON string, or Python literal)."""
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return {"raw": content}
    text = content.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {"raw": text}


def parse_boundary_conditions_from_text(text: str) -> Dict[str, Any]:
    """Extracts explicitly stated FEA boundary conditions from user text without guessing missing ones."""
    result: Dict[str, Any] = {
        "material": None,
        "load_magnitude_n": None,
        "load_direction": None,
        "load_target_face": None,
        "fixed_support_face": None,
        "target_fos": None,
        "ambiguous": [],
    }
    if not text or not isinstance(text, str):
        return result

    # 1. Material
    kv_mat = re.search(r"\bmaterial\s*[:=]\s*['\"]?([a-zA-Z0-9_\-]+)['\"]?", text, re.I)
    if kv_mat:
        result["material"] = _normalize_material(kv_mat.group(1))
    if result["material"] is None:
        for pat, mat_key in _MATERIAL_TEXT_PATTERNS:
            if re.search(pat, text, re.I):
                result["material"] = mat_key
                break

    # 2. Load magnitude (in Newtons)
    kv_load = re.search(r"\b(?:load_magnitude_n|applied_load_n|load_magnitude)\s*[:=]\s*(\d+(?:\.\d+)?)", text, re.I)
    if kv_load:
        result["load_magnitude_n"] = float(kv_load.group(1))
    else:
        force_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(kilonewtons|kilonewton|newtons|newton|kn|mn|lbf|n)\b",
            text,
            re.I,
        )
        if force_match:
            mag = float(force_match.group(1))
            unit = force_match.group(2).lower()
            result["load_magnitude_n"] = round(mag * _FORCE_UNITS.get(unit, 1.0), 6)

    # 3. Load direction vector
    kv_dir = re.search(
        r"\bload_direction\s*[:=]\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
        re.I,
    )
    if kv_dir:
        result["load_direction"] = [float(kv_dir.group(1)), float(kv_dir.group(2)), float(kv_dir.group(3))]
    elif re.search(r"\bdownward(?:s)?\b|\bdown\b|(?<!\w)-z\b|\bnegative\s+z\b", text, re.I):
        result["load_direction"] = [0.0, 0.0, -1.0]
    elif re.search(r"\bupward(?:s)?\b|\bup\b|\+z\b|\bpositive\s+z\b", text, re.I):
        result["load_direction"] = [0.0, 0.0, 1.0]
    elif re.search(r"\bpushing\s+right\b|\brightward\b|\+x\b|\bpositive\s+x\b", text, re.I):
        result["load_direction"] = [1.0, 0.0, 0.0]
    elif re.search(r"\bpushing\s+left\b|\bleftward\b|(?<!\w)-x\b|\bnegative\s+x\b", text, re.I):
        result["load_direction"] = [-1.0, 0.0, 0.0]
    elif re.search(r"\bfront[- ]to[- ]back\b|\+y\b|\bpositive\s+y\b", text, re.I):
        result["load_direction"] = [0.0, 1.0, 0.0]
    elif re.search(r"\bback[- ]to[- ]front\b|(?<!\w)-y\b|\bnegative\s+y\b", text, re.I):
        result["load_direction"] = [0.0, -1.0, 0.0]

    # 4. Fixed support face (match before load face and mask matched span so faces don't swap)
    masked_text = text
    kv_fixed = re.search(
        r"\bfixed_support_face\s*[:=]\s*['\"]?([a-zA-Z0-9_]+)['\"]?",
        masked_text,
        re.I,
    )
    if kv_fixed:
        result["fixed_support_face"] = _normalize_face(kv_fixed.group(1))
        masked_text = masked_text[: kv_fixed.start()] + " " + masked_text[kv_fixed.end() :]
    else:
        fixed_patterns = [
            rf"(?:fix(?:ed|ing)?(?:\s+support)?|clamp(?:ed|ing)?|constrain(?:ed|ing)?|support(?:ed)?(?:\s+face)?(?:\s+on|\s+at)?)\s*(?:[:=]|on|at)?\s*(?:the\s+)?{_FACE_PATTERN}\b",
            rf"\b(?:the\s+)?{_FACE_PATTERN}\s+(?:is\s+)?(?:fixed|clamped|constrained|supported)\b",
        ]
        for pat in fixed_patterns:
            m = re.search(pat, masked_text, re.I)
            if m:
                face = _normalize_face(m.group(1))
                if face:
                    result["fixed_support_face"] = face
                    masked_text = masked_text[: m.start()] + " " + masked_text[m.end() :]
                    break

    # 5. Load target face (using masked_text so fixed support clause cannot leak here)
    kv_load_face = re.search(
        r"\bload_target_face\s*[:=]\s*['\"]?([a-zA-Z0-9_]+)['\"]?",
        masked_text,
        re.I,
    )
    if kv_load_face:
        result["load_target_face"] = _normalize_face(kv_load_face.group(1))
    else:
        load_face_patterns = [
            rf"(?:loaded\s+face|load\s+face|load\s+target)\s*[:=]?\s*(?:the\s+)?{_FACE_PATTERN}\b",
            rf"\b{_FACE_PATTERN}\s+(?:load|loaded)\b",
            rf"(?:apply(?:\s+[^.\n,;]*)?|force(?:\s+[^.\n,;]*)?|load(?:\s+[^.\n,;]*)?)\b(?:on|to|at)\s+(?:the\s+)?{_FACE_PATTERN}\b",
            rf"\b(?:on|to|at)\s+(?:the\s+)?{_FACE_PATTERN}\b",
        ]
        for pat in load_face_patterns:
            m = re.search(pat, masked_text, re.I)
            if m:
                face = _normalize_face(m.group(1))
                if face:
                    result["load_target_face"] = face
                    break

    if result["load_target_face"] is None and re.search(r"\bside\s+face\b", masked_text, re.I):
        if result["load_direction"] == [1.0, 0.0, 0.0]:
            result["load_target_face"] = "right_face"
        elif result["load_direction"] == [-1.0, 0.0, 0.0]:
            result["load_target_face"] = "left_face"
        else:
            result["ambiguous"].append("load_target_face (ambiguous 'side face')")

    # 6. Target FoS
    kv_fos = re.search(r"\btarget_fos\s*[:=]\s*(\d+(?:\.\d+)?)", text, re.I)
    if kv_fos:
        result["target_fos"] = float(kv_fos.group(1))
    else:
        fos_match = re.search(
            r"\b(?:target\s+|required\s+)?(?:fos|factor\s+of\s+safety|safety\s+factor)\s*(?:of|is|>=|:|=)?\s*(\d+(?:\.\d+)?)",
            text,
            re.I,
        )
        if fos_match:
            result["target_fos"] = float(fos_match.group(1))

    return result


def extract_boundary_conditions_from_messages(messages: Optional[Sequence[BaseMessage]]) -> Dict[str, Any]:
    """Merges explicitly parsed BCs from user messages and prior FEA tool calls."""
    merged: Dict[str, Any] = {
        "material": None,
        "load_magnitude_n": None,
        "load_direction": None,
        "load_target_face": None,
        "fixed_support_face": None,
        "target_fos": None,
        "ambiguous": [],
        "missing_required": [],
        "is_complete": False,
    }
    if not messages:
        merged["missing_required"] = ["load_magnitude_n", "load_target_face", "fixed_support_face", "material"]
        return merged

    for msg in messages:
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            parsed = parse_boundary_conditions_from_text(msg.content)
            for key in ("material", "load_magnitude_n", "load_direction", "load_target_face", "fixed_support_face", "target_fos"):
                if parsed.get(key) is not None:
                    merged[key] = parsed[key]
            # Re-evaluate ambiguity based on resolved face
            merged["ambiguous"] = [a for a in parsed.get("ambiguous", []) if merged["load_target_face"] is None]
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.get("name") in ("run_fea_analysis", "run_fea_pinn_analysis"):
                    args = tc.get("args") or {}
                    for key in ("material", "load_magnitude_n", "load_direction", "load_target_face", "fixed_support_face", "target_fos"):
                        if merged.get(key) is None and args.get(key) is not None:
                            merged[key] = args[key]
                    if merged.get("load_magnitude_n") is None and args.get("applied_load_n") is not None:
                        merged["load_magnitude_n"] = args["applied_load_n"]

    required = ["load_magnitude_n", "load_target_face", "fixed_support_face", "material"]
    missing = [k for k in required if merged.get(k) is None]
    merged["missing_required"] = missing
    merged["is_complete"] = len(missing) == 0 and len(merged["ambiguous"]) == 0
    return merged


def create_pipeline_state(user_query: str) -> Dict[str, Any]:
    """Creates the structured execution state dictionary tracked across the ReAct loop."""
    return {
        "query": user_query,
        "boundary_conditions": parse_boundary_conditions_from_text(user_query),
        "cad": None,
        "iterations": [],
        "orientation": None,
        "slicing": None,
        "warnings": [],
        "completed": False,
        "_pending_calls": {},
    }


def _get_or_create_iteration(state: Dict[str, Any], iter_num: int) -> Dict[str, Any]:
    for entry in state["iterations"]:
        if entry["iteration"] == iter_num:
            return entry
    entry = {"iteration": iter_num, "ntop": None, "fea": None}
    state["iterations"].append(entry)
    state["iterations"].sort(key=lambda item: item["iteration"])
    return entry


def _detect_ntop_mode(output: Dict[str, Any]) -> str:
    stage = str(output.get("stage", ""))
    if output.get("is_mock") is True or output.get("is_placeholder") is True or "mock" in stage.lower():
        return "mock"
    return "live"


def _add_warning(state: Dict[str, Any], message: str) -> None:
    if message not in state["warnings"]:
        state["warnings"].append(message)


def record_tool_call(state: Dict[str, Any], call_id: Optional[str], tool_name: str, args: Dict[str, Any]) -> None:
    """Records outgoing tool call arguments so they can be paired with the ToolMessage."""
    if call_id:
        state["_pending_calls"][call_id] = {"name": tool_name, "args": dict(args or {})}


def record_tool_result(
    state: Dict[str, Any],
    tool_name: str,
    raw_output: Any,
    call_id: Optional[str] = None,
) -> None:
    """Records exact tool inputs and outputs into the structured pipeline state."""
    pending = state["_pending_calls"].pop(call_id, {}) if call_id else {}
    inputs = pending.get("args", {})
    output = parse_tool_payload(raw_output)

    if tool_name == "load_cad_model":
        if output.get("status") == "success" or state["cad"] is None:
            state["cad"] = {"inputs": inputs, "output": output}
        return

    if tool_name in ("run_ntop_topology_optimization", "run_pymoto_topology_optimization"):
        iter_num = int(output.get("iteration") or inputs.get("iteration") or (len(state["iterations"]) + 1))
        entry = _get_or_create_iteration(state, iter_num)
        is_pymoto = tool_name == "run_pymoto_topology_optimization"
        entry["ntop"] = {
            "inputs": inputs,
            "output": output,
            "mode": "live" if is_pymoto else _detect_ntop_mode(output),
            "engine": "pyMOTO" if is_pymoto else "nTop",
            "stage": output.get("stage", "pyMOTO 3D Topology Optimization" if is_pymoto else "nTop Topology Optimization"),
        }
        return

    if tool_name in ("run_fea_analysis", "run_fea_pinn_analysis"):
        iter_num = int(output.get("iteration") or inputs.get("iteration") or max(len(state["iterations"]), 1))
        entry = _get_or_create_iteration(state, iter_num)
        if output.get("status") == "success" or entry["fea"] is None:
            entry["fea"] = {"inputs": inputs, "output": output}
        if output.get("status") == "success":
            bc_out = output.get("boundary_conditions") or {}
            bcs = state["boundary_conditions"]
            bcs["material"] = bc_out.get("material") or output.get("material") or inputs.get("material") or bcs.get("material")
            bcs["load_magnitude_n"] = (
                bc_out.get("load_magnitude_n")
                or (output.get("fea_results") or {}).get("applied_load_n")
                or inputs.get("load_magnitude_n")
                or inputs.get("applied_load_n")
                or bcs.get("load_magnitude_n")
            )
            bcs["load_direction"] = bc_out.get("load_direction") or inputs.get("load_direction") or bcs.get("load_direction")
            bcs["load_target_face"] = bc_out.get("load_target_face") or inputs.get("load_target_face") or bcs.get("load_target_face")
            bcs["fixed_support_face"] = bc_out.get("fixed_support_face") or inputs.get("fixed_support_face") or bcs.get("fixed_support_face")
            bcs["target_fos"] = bc_out.get("target_fos") or output.get("target_fos") or inputs.get("target_fos") or bcs.get("target_fos")
        return

    if tool_name == "auto_orient_stl":
        if output.get("status") == "success" or state["orientation"] is None:
            state["orientation"] = {"inputs": inputs, "output": output}
        return

    if tool_name == "slice_stl_to_gcode":
        if output.get("status") == "success" or state["slicing"] is None:
            state["slicing"] = {"inputs": inputs, "output": output}
        if output.get("status") == "success":
            state["completed"] = True
            mat_key = _normalize_material(state["boundary_conditions"].get("material")) or state["boundary_conditions"].get("material")
            if mat_key in NON_FDM_MATERIALS:
                mat_cfg = MATERIAL_LIBRARY.get(mat_key)
                mat_label = f"{mat_cfg.name} ({mat_key})" if mat_cfg else str(mat_key)
                slicer_mode = output.get("mode", "fdm_slicer")
                _add_warning(
                    state,
                    f"Material vs. Manufacturing Mismatch: FEA evaluated metallic/non-FDM material "
                    f"'{mat_label}', but the geometry was sliced with an FDM polymer slicer "
                    f"('{slicer_mode}'). Generated G-code assumes polymer filament extrusion, "
                    f"not metal additive manufacturing or CNC machining.",
                )


def format_pipeline_summary(state: Dict[str, Any]) -> str:
    """Renders the deterministic pipeline summary strictly from recorded tool inputs and outputs."""
    lines: List[str] = []

    # 1. CAD Ingestion
    lines.append("1. CAD Ingestion (load_cad_model)")
    cad = state.get("cad") or {}
    cad_out = cad.get("output") or {}
    if cad_out:
        lines.append(f"   - Status       : {cad_out.get('status', 'unknown')}")
        lines.append(f"   - Filepath     : {cad_out.get('filepath', cad.get('inputs', {}).get('filepath', 'N/A'))}")
        lines.append(f"   - Format       : {cad_out.get('format', 'N/A')}")
        if cad_out.get("file_size_mb") is not None:
            lines.append(f"   - File Size    : {cad_out.get('file_size_mb')} MB")
        env = cad_out.get("estimated_envelope_mm") or (cad_out.get("bounding_box") or {}).get("size")
        if isinstance(env, dict):
            lines.append(f"   - Envelope     : {env.get('dx')} x {env.get('dy')} x {env.get('dz')} mm")
        if cad_out.get("vertices") is not None and cad_out.get("faces") is not None:
            lines.append(f"   - Mesh         : {cad_out.get('vertices')} vertices, {cad_out.get('faces')} faces")
    else:
        lines.append("   - Not executed")

    # 2 & 3. Closed-Loop Optimization & FEA
    lines.append("")
    lines.append("2. Closed-Loop Optimization & FEA Validation (nTop <-> SfePy FEA)")
    bcs = state.get("boundary_conditions") or {}
    lines.append("   Boundary Conditions:")
    lines.append(f"   - Material           : {bcs.get('material') or 'N/A'}")
    lines.append(f"   - Applied Load       : {_format_num(bcs.get('load_magnitude_n'))} N")
    lines.append(f"   - Load Direction     : {bcs.get('load_direction') or 'N/A'}")
    lines.append(f"   - Loaded Face        : {bcs.get('load_target_face') or 'N/A'}")
    lines.append(f"   - Fixed Support Face : {bcs.get('fixed_support_face') or 'N/A'}")
    lines.append(f"   - Target FoS         : {_format_num(bcs.get('target_fos'))}")

    iterations = state.get("iterations") or []
    if not iterations:
        lines.append("   - No optimization/FEA iterations recorded")
    for entry in iterations:
        iter_num = entry.get("iteration")
        ntop = entry.get("ntop") or {}
        ntop_out = ntop.get("output") or {}
        ntop_in = ntop.get("inputs") or {}
        fea = entry.get("fea") or {}
        fea_out = fea.get("output") or {}

        lines.append(f"   Iteration {iter_num}:")
        if ntop_out:
            mode_label = "Mock Mode" if ntop.get("mode") == "mock" else "Live Mode"
            engine_label = ntop.get("engine", "nTop")
            stage_str = ntop.get("stage") or ntop_out.get("stage", "N/A")
            vol_frac = (
                ntop_out.get("achieved_volume_fraction")
                or ntop_out.get("target_volume_fraction")
                or ntop_in.get("volume_fraction")
                or ntop_in.get("target_volume_fraction", "N/A")
            )
            lines.append(f"     * {engine_label} Optimization : {mode_label} (stage: {stage_str})")
            lines.append(f"       Volume Fraction   : {vol_frac} | Input: {ntop_out.get('input_file', 'N/A')}")
            if ntop_out.get("optimized_stl_path") or ntop_out.get("output_file"):
                lines.append(f"       Optimized STL     : {ntop_out.get('optimized_stl_path') or ntop_out.get('output_file')}")
            if ntop_out.get("final_compliance") is not None:
                lines.append(
                    f"       Compliance        : {_format_num(ntop_out.get('final_compliance'))} | "
                    f"Termination: {ntop_out.get('termination_reason', 'N/A')}"
                )
        if fea_out:
            lines.append(f"     * FEA Validation    : {fea_out.get('engine', 'SfePy FEA')} ({fea_out.get('status', 'unknown')})")
            lines.append(f"       Model Evaluated   : {fea_out.get('model_evaluated', 'N/A')}")
            lines.append(
                f"       Max von Mises     : {_format_num(fea_out.get('max_von_mises_stress_mpa'))} MPa "
                f"(Avg: {_format_num(fea_out.get('avg_von_mises_stress_mpa'))} MPa)"
            )
            lines.append(f"       Max Displacement  : {_format_num(fea_out.get('max_displacement_mm'))} mm")
            lines.append(
                f"       Factor of Safety  : {_format_num(fea_out.get('factor_of_safety'))} "
                f"(Target: {_format_num(fea_out.get('target_fos'))}, Margin: {_format_num(fea_out.get('safety_margin'))})"
            )
            mesh_stats = fea_out.get("mesh_stats") or {}
            if mesh_stats:
                lines.append(f"       Mesh Stats        : {mesh_stats.get('nodes', 0)} nodes, {mesh_stats.get('elements', 0)} elements")
            lines.append(f"       Verdict           : {fea_out.get('verdict', 'N/A')}")
            artifacts = fea_out.get("artifacts") or {}
            if artifacts.get("result_json"):
                lines.append(f"       result.json       : {artifacts['result_json']}")

    # 4. Auto-Orientation
    lines.append("")
    lines.append("3. Auto-Orientation (auto_orient_stl)")
    orient = state.get("orientation") or {}
    orient_out = orient.get("output") or {}
    if orient_out:
        lines.append(f"   - Status       : {orient_out.get('status', 'unknown')}")
        lines.append(f"   - Input        : {orient_out.get('input_filepath', 'N/A')}")
        lines.append(f"   - Output STL   : {orient_out.get('output_filepath', 'N/A')}")
        lines.append(
            f"   - Z-Height     : {_format_num(orient_out.get('original_z_height_mm'))} mm -> "
            f"{_format_num(orient_out.get('minimized_z_height_mm'))} mm "
            f"({_format_num(orient_out.get('z_height_reduction_pct'))}% reduction)"
        )
        if orient_out.get("oriented_dimensions_xyz_mm"):
            lines.append(f"   - Oriented XYZ : {orient_out.get('oriented_dimensions_xyz_mm')} mm")
    else:
        lines.append("   - Not executed")

    # 5. Slicing & G-Code Generation
    lines.append("")
    lines.append("4. Slicing & G-Code Generation (slice_stl_to_gcode)")
    slicing = state.get("slicing") or {}
    slice_out = slicing.get("output") or {}
    if slice_out:
        lines.append(f"   - Status       : {slice_out.get('status', 'unknown')}")
        lines.append(f"   - Slicer Mode  : {slice_out.get('mode', 'N/A')}")
        lines.append(f"   - Input STL    : {slice_out.get('stl_input', 'N/A')}")
        lines.append(f"   - Output GCode : {slice_out.get('output_gcode_path', slice_out.get('gcode_output', 'N/A'))}")
        lines.append(
            f"   - Layer / Fill : {_format_num(slice_out.get('layer_height_mm'))} mm / {slice_out.get('fill_density', 'N/A')}"
        )
        if slice_out.get("total_layers") is not None:
            lines.append(
                f"   - Layers/Lines : {slice_out.get('total_layers')} layers, {slice_out.get('total_lines', 'N/A')} lines"
            )
        if slice_out.get("file_size_kb") is not None:
            lines.append(f"   - File Size    : {slice_out.get('file_size_kb')} KB")
        if slice_out.get("estimated_printing_time"):
            lines.append(
                f"   - Print Est.   : {slice_out.get('estimated_printing_time')} "
                f"(Filament: {slice_out.get('filament_used_m', 'N/A')} m / {slice_out.get('filament_weight_g', 'N/A')} g)"
            )
    else:
        lines.append("   - Not executed")

    # 6. Non-blocking Warnings
    warnings = state.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("5. Warnings (Non-Blocking)")
        for w in warnings:
            lines.append(f"   - [WARNING] {w}")

    return "\n".join(lines)


class PipelineState:
    """Lightweight singleton state holder for standalone tool invocations."""

    def __init__(
        self,
        cad_path: str = "models/endcap_tool.step",
        mode: str = "full",
        target_volfrac: float = 0.35,
    ) -> None:
        self.cad_path = cad_path
        self.mode = mode
        self.target_volfrac = target_volfrac


_CURRENT_STATE: Optional[PipelineState] = None


def get_current_pipeline_state() -> PipelineState:
    global _CURRENT_STATE
    if _CURRENT_STATE is None:
        _CURRENT_STATE = PipelineState()
    return _CURRENT_STATE


def reset_pipeline_state(
    cad_path: str = "models/endcap_tool.step",
    mode: str = "full",
    target_volfrac: float = 0.35,
    **_: Any,
) -> PipelineState:
    global _CURRENT_STATE
    _CURRENT_STATE = PipelineState(cad_path=cad_path, mode=mode, target_volfrac=target_volfrac)
    return _CURRENT_STATE
