"""Autonomous Manufacturing Agent Pipeline.

Orchestrates:
1. CAD Ingestion & Inspection
2. FEA Structural Analysis (SfePy + Gmsh)
3. Mocked nTop Topology Optimization Step
4. Trimesh Convex Hull Auto-Orientation (Converts STEP to STL)
5. Headless PrusaSlicer G-Code Generation
"""

import time
from typing import Any, Dict, List
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from .config import AgentSettings, LLMConfig
from .logger import TerminalLogger
from .pipeline_state import (
    create_pipeline_state,
    format_pipeline_summary,
    record_tool_call,
    record_tool_result,
)
from .prompts import SYSTEM_PROMPT, get_system_prompt
from .think_middleware import DeepSeekR1ChatOllama, LocalLLMChatOllama, strip_think_tags
from .tools.cad import load_cad_model
from .tools.fea import run_fea_analysis
from .tools.ntop import run_ntop_topology_optimization
from .tools.orientation import auto_orient_stl
from .tools.pymoto_optimizer import run_pymoto_topology_optimization
from .tools.slicer import slice_stl_to_gcode


def get_llm(config: LLMConfig) -> Any:
    """Initializes local ChatOllama LLM configured with dynamic thinking middleware flag."""
    is_thinking = config.resolve_is_thinking_model()
    return LocalLLMChatOllama(
        model=config.model,
        base_url=config.base_url,
        temperature=config.temperature,
        num_ctx=config.num_ctx,
        max_retries=config.max_retries,
        is_thinking_model=is_thinking,
    )


def make_retryable_tool(tool: BaseTool, max_retries: int = 3) -> BaseTool:
    """Wraps a BaseTool with automatic retry execution and CLI spinner animation."""
    original_func = getattr(tool, "func", None)
    if not original_func:
        return tool

    def retry_wrapper(*args: Any, **kwargs: Any) -> Any:
        last_res = None
        for attempt in range(1, max_retries + 1):
            attempt_str = f" (attempt {attempt}/{max_retries})" if attempt > 1 else ""
            with TerminalLogger.spinner(f"Executing {tool.name}{attempt_str}..."):
                try:
                    res = original_func(*args, **kwargs)
                    if isinstance(res, dict) and res.get("status") == "error":
                        if res.get("retryable") is False:
                            return res
                        last_res = res
                        if attempt < max_retries:
                            TerminalLogger.warn(
                                f"Tool {tool.name} returned error: {res.get('message')}. "
                                f"Retrying attempt {attempt + 1}/{max_retries}..."
                            )
                            time.sleep(1.0)
                            continue
                    return res
                except Exception as exc:
                    last_res = {"status": "error", "message": str(exc)}
                    if attempt < max_retries:
                        TerminalLogger.warn(
                            f"Tool {tool.name} encountered exception: {exc}. "
                            f"Retrying attempt {attempt + 1}/{max_retries}..."
                        )
                        time.sleep(1.0)
                    else:
                        TerminalLogger.error(f"Tool {tool.name} failed after {max_retries} attempts.")
                        raise exc
        return last_res

    tool.func = retry_wrapper
    return tool


def get_manufacturing_tools(max_retries: int = 3) -> List[BaseTool]:
    """Returns the manufacturing pipeline tools wrapped with retry support."""
    raw_tools = [
        load_cad_model,                      # Stage 1: CAD Ingest (STEP/DXF/STL)
        run_pymoto_topology_optimization,    # Stage 2: pyMOTO 3D Topology Optimization
        run_fea_analysis,                    # Stage 3: SfePy + Gmsh FEA Validation
        auto_orient_stl,                     # Stage 4: Build Orientation Optimization
        slice_stl_to_gcode,                  # Stage 5: Headless & Geometric Slicing -> G-Code
        run_ntop_topology_optimization,      # Legacy mock adapter retained for test compatibility
    ]
    return [make_retryable_tool(t, max_retries=max_retries) for t in raw_tools]


def create_manufacturing_agent(llm: Any, tools: List[BaseTool], system_prompt: str = SYSTEM_PROMPT) -> Any:
    """Builds a LangChain / LangGraph ReAct agent equipped with manufacturing tools."""
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )


async def run_agent(settings: AgentSettings, user_query: str) -> Dict[str, Any]:
    """Runs the manufacturing pipeline agent with continuous, formatted terminal logs."""
    is_thinking = settings.llm.resolve_is_thinking_model()
    model_name = settings.llm.model
    system_prompt = get_system_prompt(model_name=model_name, is_thinking=is_thinking)

    TerminalLogger.header(f"Autonomous Manufacturing Agent ({model_name})")
    TerminalLogger.info(f"LLM Endpoint : {settings.llm.base_url}")
    mode_str = "Thinking / Reasoning Model (<think> enabled)" if is_thinking else "Standard Model (Normal Mode)"
    TerminalLogger.info(f"Model Engine : {model_name} [Mode: {mode_str}]")

    llm = get_llm(settings.llm)
    tools = get_manufacturing_tools(max_retries=settings.llm.max_retries)

    TerminalLogger.info(f"Active Pipeline Tools ({len(tools)}):")
    for idx, t in enumerate(tools, 1):
        TerminalLogger.info(f"  [{idx}] {t.name:<30} -> {t.description[:60]}...")

    agent = create_manufacturing_agent(llm=llm, tools=tools, system_prompt=system_prompt)

    TerminalLogger.header(f"Query: {user_query}")
    TerminalLogger.info(f"Starting ReAct agent execution loop with {model_name}...")

    message_history = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query),
    ]
    pipeline_state = create_pipeline_state(user_query)

    while True:
        last_ai_content = ""

        stream = agent.astream({"messages": message_history}, stream_mode="updates")
        try:
            async for chunk in stream:
                for _, node_output in chunk.items():
                    node_messages = node_output.get("messages", [])
                    for msg in node_messages:
                        message_history.append(msg)
                        if isinstance(msg, AIMessage):
                            if is_thinking and isinstance(msg.content, str) and "<think>" in msg.content:
                                clean_text, thought_text = strip_think_tags(msg.content)
                                if thought_text:
                                    TerminalLogger.thought(thought_text)
                                msg.content = clean_text

                            if msg.tool_calls:
                                for tc in msg.tool_calls:
                                    tc_name = tc["name"]
                                    tc_args = tc.get("args") or {}
                                    record_tool_call(pipeline_state, tc.get("id"), tc_name, tc_args)
                                    TerminalLogger.tool_call(tc_name, tc_args)
                            elif msg.content:
                                last_ai_content = msg.content
                        elif isinstance(msg, ToolMessage):
                            tool_name = msg.name or "Tool"
                            record_tool_result(
                                pipeline_state,
                                tool_name=tool_name,
                                raw_output=msg.content,
                                call_id=getattr(msg, "tool_call_id", None),
                            )
                            TerminalLogger.tool_result(tool_name, msg.content)
                            if pipeline_state["completed"]:
                                break
                    if pipeline_state["completed"]:
                        break
                if pipeline_state["completed"]:
                    break
        finally:
            await stream.aclose()

        if pipeline_state["completed"]:
            for warning in pipeline_state["warnings"]:
                TerminalLogger.warn(warning)
            TerminalLogger.final_answer(format_pipeline_summary(pipeline_state))
            break

        if not last_ai_content:
            break

        # If pipeline not completed and model provided text without a tool call,
        # it is asking the user for required inputs / clarifications.
        TerminalLogger.header("Agent Question / User Input Required")
        print(f"\n{last_ai_content}\n")
        try:
            user_input = input("[?] Enter your response: ").strip()
        except (EOFError, KeyboardInterrupt):
            TerminalLogger.info("\nInteractive session terminated by user.")
            break

        if not user_input:
            TerminalLogger.info("No response provided. Resuming with standard defaults...")
            user_input = "Proceed with standard defaults: Aluminium 6061-T6, 500 N downward force on top_face, fixed bottom_face, target FoS 1.5."

        message_history.append(HumanMessage(content=user_input))

    return pipeline_state
