"""Autonomous Manufacturing Agent with Trimesh Auto-Orientation and Headless Slicing."""

from .config import AgentSettings, LLMConfig
from .prompts import DEFAULT_PIPELINE_QUERY, ENGINEERING_AGENT_SYSTEM_PROMPT, SYSTEM_PROMPT

__all__ = [
    "AgentSettings",
    "LLMConfig",
    "load_cad_model",
    "inspect_cad_file",
    "run_ntop_topology_optimization",
    "auto_orient_stl",
    "compute_optimal_orientation",
    "slice_stl_to_gcode",
    "create_agent",
    "get_llm",
    "run_agent",
    "SYSTEM_PROMPT",
    "ENGINEERING_AGENT_SYSTEM_PROMPT",
    "DEFAULT_PIPELINE_QUERY",
]


def __getattr__(name: str):
    if name in ("create_agent", "get_llm", "run_agent"):
        from . import agent as agent_module

        return getattr(agent_module, name)
    if name in ("load_cad_model", "inspect_cad_file"):
        from .tools import cad as cad_tool

        return getattr(cad_tool, name)
    if name == "run_ntop_topology_optimization":
        from .tools import ntop as ntop_tool

        return getattr(ntop_tool, name)
    if name in ("auto_orient_stl", "compute_optimal_orientation"):
        from .tools import orientation as orient_tool

        return getattr(orient_tool, name)
    if name == "slice_stl_to_gcode":
        from .tools import slicer as slicer_tool

        return getattr(slicer_tool, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
