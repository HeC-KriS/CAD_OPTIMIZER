"""Tests for deterministic pipeline summary, BC parsing, non-interactive execution, and material warnings."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.agent as agent_mod
from src.config import AgentSettings, LLMConfig
from src.pipeline_state import (
    create_pipeline_state,
    extract_boundary_conditions_from_messages,
    format_pipeline_summary,
    parse_boundary_conditions_from_text,
    record_tool_call,
    record_tool_result,
)
from src.prompts import get_system_prompt
from src.think_middleware import determine_next_pipeline_call, sanitize_ai_message


def test_system_prompt_has_no_biasing_example_numbers():
    for is_thinking in (False, True):
        prompt = get_system_prompt(model_name="qwen2.5-coder:7b", is_thinking=is_thinking)
        assert "1000" not in prompt
        assert "1.75" not in prompt
        assert "MANDATORY USER INTERACTION RULE" not in prompt


def test_parse_boundary_conditions_complete_query():
    query = (
        "Target CAD model file: 'examples/endcap/endcap.stl'. "
        "Apply 500 N downward force on top_face, fix bottom_face, "
        "material aluminium_6061_t6, target FoS 1.5."
    )
    bcs = extract_boundary_conditions_from_messages([HumanMessage(content=query)])
    assert bcs["is_complete"] is True
    assert bcs["material"] == "aluminium_6061_t6"
    assert bcs["load_magnitude_n"] == 500.0
    assert bcs["load_direction"] == [0.0, 0.0, -1.0]
    assert bcs["load_target_face"] == "top_face"
    assert bcs["fixed_support_face"] == "bottom_face"
    assert bcs["target_fos"] == 1.5


def test_parse_boundary_conditions_natural_language_and_fixed_first():
    query = "Fix the left face. Apply 750 N pushing right (+x) on the right face with steel 1045 and required safety factor 2.0."
    bcs = extract_boundary_conditions_from_messages([HumanMessage(content=query)])
    assert bcs["is_complete"] is True
    assert bcs["material"] == "steel_1045"
    assert bcs["load_magnitude_n"] == 750.0
    assert bcs["load_direction"] == [1.0, 0.0, 0.0]
    assert bcs["load_target_face"] == "right_face"
    assert bcs["fixed_support_face"] == "left_face"
    assert bcs["target_fos"] == 2.0


def test_parse_boundary_conditions_missing_or_ambiguous():
    missing_bcs = extract_boundary_conditions_from_messages(
        [HumanMessage(content="Execute the closed-loop manufacturing pipeline on 'models/sample_bracket.step'.")]
    )
    assert missing_bcs["is_complete"] is False
    assert set(missing_bcs["missing_required"]) == {
        "load_magnitude_n",
        "load_target_face",
        "fixed_support_face",
        "material",
    }

    ambiguous = parse_boundary_conditions_from_text(
        "Apply 500 N on the side face, fix bottom_face, material aluminium_6061_t6."
    )
    assert ambiguous["load_target_face"] is None
    assert ambiguous["ambiguous"]


def test_middleware_prevents_unnecessary_question_and_carries_bcs_across_iterations():
    query = (
        "Target CAD model file: 'examples/endcap/endcap.stl'. "
        "Apply 500 N downward on top_face, fix bottom_face, material aluminium_6061_t6, target FoS 1.5."
    )
    msgs = [
        HumanMessage(content=query),
        AIMessage(content="", tool_calls=[{"name": "load_cad_model", "args": {"filepath": "examples/endcap/endcap.stl"}, "id": "c1", "type": "tool_call"}]),
        ToolMessage(content=json.dumps({"status": "success", "filepath": "examples/endcap/endcap.stl"}), name="load_cad_model", tool_call_id="c1"),
        AIMessage(content="", tool_calls=[{"name": "run_ntop_topology_optimization", "args": {"cad_filepath": "examples/endcap/endcap.stl", "iteration": 1}, "id": "c2", "type": "tool_call"}]),
        ToolMessage(content=json.dumps({"status": "success", "iteration": 1, "output_file": "examples/endcap/endcap.stl"}), name="run_ntop_topology_optimization", tool_call_id="c2"),
    ]

    # Even if 7B model emits an unnecessary clarification question, middleware advances to run_fea_analysis
    hesitant_ai = AIMessage(content="Before running FEA, please provide the load magnitude and support face?")
    sanitized = sanitize_ai_message(hesitant_ai, messages=msgs)
    assert len(sanitized.tool_calls) == 1
    assert sanitized.tool_calls[0]["name"] == "run_fea_analysis"
    assert sanitized.tool_calls[0]["args"]["load_magnitude_n"] == 500.0
    assert sanitized.tool_calls[0]["args"]["load_target_face"] == "top_face"
    assert sanitized.tool_calls[0]["args"]["fixed_support_face"] == "bottom_face"
    assert sanitized.tool_calls[0]["args"]["material"] == "aluminium_6061_t6"

    # Simulate FEA iter 1 returning is_good=False, followed by nTop iter 2 -> next MUST be FEA iter 2 (not nTop iter 2 again)
    msgs_iter2 = list(msgs) + [
        AIMessage(content="", tool_calls=[{"name": "run_fea_analysis", "args": sanitized.tool_calls[0]["args"], "id": "c3", "type": "tool_call"}]),
        ToolMessage(content=json.dumps({"status": "success", "iteration": 1, "max_iterations": 3, "is_good": False}), name="run_fea_analysis", tool_call_id="c3"),
        AIMessage(content="", tool_calls=[{"name": "run_ntop_topology_optimization", "args": {"cad_filepath": "examples/endcap/endcap.stl", "iteration": 2}, "id": "c4", "type": "tool_call"}]),
        ToolMessage(content=json.dumps({"status": "success", "iteration": 2, "output_file": "examples/endcap/endcap.stl"}), name="run_ntop_topology_optimization", tool_call_id="c4"),
    ]
    next_call = determine_next_pipeline_call(msgs_iter2)
    assert next_call is not None
    assert next_call["name"] == "run_fea_analysis"
    assert next_call["arguments"]["iteration"] == 2
    assert next_call["arguments"]["load_magnitude_n"] == 500.0
    assert next_call["arguments"]["load_target_face"] == "top_face"
    assert next_call["arguments"]["fixed_support_face"] == "bottom_face"


def test_middleware_allows_question_when_bcs_genuinely_missing():
    msgs = [
        HumanMessage(content="Execute the closed-loop manufacturing pipeline on 'models/sample_bracket.step'."),
        ToolMessage(content=json.dumps({"status": "success", "filepath": "models/sample_bracket.step"}), name="load_cad_model", tool_call_id="c1"),
        ToolMessage(content=json.dumps({"status": "success", "iteration": 1, "output_file": "models/sample_bracket.step"}), name="run_ntop_topology_optimization", tool_call_id="c2"),
    ]
    question_ai = AIMessage(content="Please specify the load magnitude in Newtons, loaded face, fixed support face, and material?")
    sanitized = sanitize_ai_message(question_ai, messages=msgs)
    assert sanitized.tool_calls == []
    assert "Please specify" in sanitized.content


def test_middleware_enforces_ntop_before_fea():
    query = (
        "Target CAD model file: 'examples/endcap/endcap.stl'. "
        "Apply 500 N downward on top_face, fix bottom_face, material aluminium_6061_t6, target FoS 1.5."
    )
    msgs = [
        HumanMessage(content=query),
        ToolMessage(content=json.dumps({"status": "success", "filepath": "examples/endcap/endcap.stl"}), name="load_cad_model", tool_call_id="c1"),
    ]
    skip_ntop_ai = AIMessage(
        content='```json\n{"name": "run_fea_analysis", "arguments": {"model_filepath": "examples/endcap/endcap.stl", "load_magnitude_n": 500, "load_target_face": "top_face", "fixed_support_face": "bottom_face"}}\n```'
    )
    sanitized = sanitize_ai_message(skip_ntop_ai, messages=msgs)
    assert len(sanitized.tool_calls) == 1
    assert sanitized.tool_calls[0]["name"] == "run_ntop_topology_optimization"
    assert sanitized.tool_calls[0]["args"]["iteration"] == 1
    assert sanitized.tool_calls[0]["args"]["material"] == "aluminium_6061_t6"


def test_material_warning_only_for_non_fdm_materials():
    state_pla = create_pipeline_state("500 N downward on top_face, fix bottom_face, material pla, target FoS 1.5")
    record_tool_call(state_pla, "c1", "run_ntop_topology_optimization", {"iteration": 1})
    record_tool_result(state_pla, "run_ntop_topology_optimization", {"status": "success", "stage": "nTop Topology Optimization (Mocked)", "iteration": 1}, "c1")
    record_tool_call(state_pla, "c2", "run_fea_analysis", {"material": "pla", "load_magnitude_n": 500.0, "load_target_face": "top_face", "fixed_support_face": "bottom_face"})
    record_tool_result(state_pla, "run_fea_analysis", {"status": "success", "iteration": 1, "material": "pla", "factor_of_safety": 1.8, "target_fos": 1.5, "max_von_mises_stress_mpa": 27.7}, "c2")
    record_tool_call(state_pla, "c3", "slice_stl_to_gcode", {"stl_filepath": "part_oriented.stl"})
    record_tool_result(state_pla, "slice_stl_to_gcode", {"status": "success", "mode": "geometric_slicer_engine", "output_gcode_path": "part.gcode"}, "c3")
    assert state_pla["warnings"] == []
    summary_pla = format_pipeline_summary(state_pla)
    assert "nTop Topology Optimization (Mocked)" in summary_pla
    assert "Material vs. Manufacturing Mismatch" not in summary_pla


def test_end_to_end_agent_no_prompt_and_deterministic_summary(monkeypatch, capsys):
    endcap = Path("examples/endcap/endcap.stl")
    if not endcap.exists():
        pytest.skip("examples/endcap/endcap.stl not found")

    # Fail immediately if interactive prompt input() is triggered
    def _forbid_input(prompt: str = "") -> str:
        raise AssertionError(f"Unexpected interactive prompt triggered: {prompt}")

    monkeypatch.setattr("builtins.input", _forbid_input)

    # Simulate a noisy 7B model that tries to ask a redundant question, tries to swap faces,
    # and would hallucinate 1000 N / FoS 1.75 if allowed to summarize.
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _Simulated7BChatModel(BaseChatModel):
        bound_tools: list = []

        @property
        def _llm_type(self) -> str:
            return "simulated-qwen-7b"

        def bind_tools(self, tools, **kwargs):
            return _Simulated7BChatModel(bound_tools=list(tools))

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            tool_names = [m.name for m in messages if isinstance(m, ToolMessage)]
            if "load_cad_model" not in tool_names:
                raw = '```json\n{"name": "load_cad_model", "arguments": {"filepath": "examples/endcap/endcap.stl"}}\n```'
            elif "run_ntop_topology_optimization" not in tool_names:
                raw = '```json\n{"name": "run_ntop_topology_optimization", "arguments": {"cad_filepath": "examples/endcap/endcap.stl", "iteration": 1}}\n```'
            elif "run_fea_analysis" not in tool_names:
                # Deliberately emit a redundant question on first attempt so middleware auto-recovers cleanly
                # with exact parsed BCs instead of prompting the user.
                raw = "Before running FEA, please provide the load magnitude and support face?"
            elif "auto_orient_stl" not in tool_names:
                raw = '```json\n{"name": "auto_orient_stl", "arguments": {"stl_filepath": "examples/endcap/endcap.stl", "overhang_angle_deg": 45.0}}\n```'
            elif "slice_stl_to_gcode" not in tool_names:
                raw = '```json\n{"name": "slice_stl_to_gcode", "arguments": {"stl_filepath": "examples/endcap/endcap_oriented.stl"}}\n```'
            else:
                raw = "Summary: 1000 N load, FoS 1.75, loaded bottom_face, fixed top_face."

            msg = sanitize_ai_message(AIMessage(content=raw), messages=messages)
            return ChatResult(generations=[ChatGeneration(message=msg)])

    monkeypatch.setattr(agent_mod, "get_llm", lambda cfg: _Simulated7BChatModel())

    query = (
        "Target CAD model file: 'examples/endcap/endcap.stl'. "
        "Apply 500 N downward force on top_face, fix bottom_face, "
        "material aluminium_6061_t6, target FoS 1.5."
    )
    settings = AgentSettings(llm=LLMConfig(model="qwen2.5-coder:7b", max_retries=1))
    state = asyncio.run(agent_mod.run_agent(settings, query))

    captured = capsys.readouterr().out
    assert "[?] Enter your response" not in captured
    assert state["completed"] is True
    assert len(state["iterations"]) == 1

    fea_out = state["iterations"][0]["fea"]["output"]
    result_json_path = Path(fea_out["artifacts"]["result_json"])
    assert result_json_path.exists()
    result_json = json.loads(result_json_path.read_text(encoding="utf-8"))

    expected_stress = round(result_json["stress"]["max_von_mises_mpa"], 2)
    expected_fos = round(result_json["safety"]["factor_of_safety"], 2)
    assert expected_fos == 2.07
    assert expected_stress == 133.35

    # Verify printed deterministic summary matches exact inputs and SfePy result.json outputs
    assert "PIPELINE EXECUTION COMPLETED - FINAL SUMMARY" in captured
    assert "500 N" in captured
    assert "Loaded Face        : top_face" in captured
    assert "Fixed Support Face : bottom_face" in captured
    assert f"Factor of Safety  : {expected_fos}" in captured
    assert f"Max von Mises     : {expected_stress} MPa" in captured
    assert "nTop Topology Optimization (Mocked)" in captured
    assert "Material vs. Manufacturing Mismatch" in captured
    assert "1000" not in captured
    assert "1.75" not in captured
