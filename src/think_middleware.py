"""Middleware for handling DeepSeek-R1 reasoning models in LangChain.

Strips `<think>...</think>` Chain-of-Thought tags from model responses,
logs reasoning to the terminal, and isolates the JSON tool-calling payload
before it hits LangChain's tool execution framework to prevent parsing crashes.
Enforces single-tool-call per turn so DeepSeek-R1 can observe real outputs
from preceding steps before issuing subsequent actions.
"""

import asyncio
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from pydantic import Field
from src.logger import TerminalLogger
from src.pipeline_state import extract_boundary_conditions_from_messages, parse_tool_payload

# Regex matching <think>...</think> blocks across multiple lines
THINK_REGEX = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_REGEX = re.compile(r"<think>(.*)", flags=re.DOTALL | re.IGNORECASE)

# Regex matching markdown json blocks: ```json ... ```
JSON_BLOCK_REGEX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


def strip_think_tags(raw_text: str) -> Tuple[str, str]:
    """Strips <think>...</think> blocks from raw text.

    Returns:
        (clean_text, thought_content)
    """
    if not isinstance(raw_text, str):
        return "", ""

    thought_parts: List[str] = []

    def _replace_match(match: re.Match) -> str:
        thought_parts.append(match.group(1).strip())
        return ""

    clean_text = THINK_REGEX.sub(_replace_match, raw_text)

    if "<think>" in clean_text.lower():
        match_unclosed = UNCLOSED_THINK_REGEX.search(clean_text)
        if match_unclosed:
            unclosed_content = match_unclosed.group(1)
            json_search = re.search(r"(\{.*\})", unclosed_content, flags=re.DOTALL)
            if json_search:
                thought_parts.append(unclosed_content[: json_search.start()].strip())
                clean_text = json_search.group(1)
            else:
                thought_parts.append(unclosed_content.strip())
                clean_text = ""

    thought_content = "\n".join(thought_parts).strip()
    return clean_text.strip(), thought_content


def extract_all_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extracts tool calls from text (supporting single JSON, markdown blocks,

    or multiple JSON lines).
    """
    if not text:
        return []

    tool_calls: List[Dict[str, Any]] = []

    # 1. Check for markdown blocks
    for match in JSON_BLOCK_REGEX.finditer(text):
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, dict) and any(k in parsed for k in ("name", "tool", "action")):
                tool_calls.append(parsed)
        except Exception:
            pass

    # 2. Match individual JSON objects on lines: {"name": ...}
    json_candidates = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)
    for cand in json_candidates:
        try:
            parsed = json.loads(cand.strip())
            if isinstance(parsed, dict) and any(k in parsed for k in ("name", "tool", "action")):
                if parsed not in tool_calls:
                    tool_calls.append(parsed)
        except Exception:
            pass

    # 3. Fallback: try raw JSON substring if no candidates found
    if not tool_calls:
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                parsed = json.loads(text[start_idx : end_idx + 1])
                if isinstance(parsed, dict):
                    tool_calls.append(parsed)
            except Exception:
                pass

    return tool_calls


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Legacy helper to extract first tool call payload from text."""
    calls = extract_all_tool_calls(text)
    return calls[0] if calls else None


def _is_derived_mesh_path(val: str) -> bool:
    norm = val.replace("\\", "/").lower()
    return (
        norm.endswith("_oriented.stl")
        or norm.endswith("_optimized.stl")
        or norm.endswith("optimized_model.stl")
        or "/optimized_iter" in norm
    )


def extract_target_file(messages: Optional[List[BaseMessage]]) -> str:
    """Finds the original CAD target file from conversation messages."""
    if not messages:
        return "models/sample_bracket.step"

    # 1. Prioritize explicit file paths already passed to tools in message history
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                args = tc.get("args") or {}
                for k in ("filepath", "cad_filepath", "cad_path", "model_filepath", "stl_filepath", "input_file"):
                    val = args.get(k)
                    if val and isinstance(val, str) and not _is_derived_mesh_path(val):
                        return val
        if hasattr(msg, "name") and msg.name in ("load_cad_model", "run_ntop_topology_optimization", "run_pymoto_topology_optimization", "run_fea_analysis"):
            if isinstance(getattr(msg, "content", None), str):
                try:
                    data = json.loads(msg.content)
                    if isinstance(data, dict):
                        for k in ("filepath", "input_file", "model_evaluated"):
                            val = data.get(k)
                            if val and isinstance(val, str) and not _is_derived_mesh_path(val):
                                return val
                except Exception:
                    pass

    # 2. Extract from human messages
    for msg in messages:
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            match = re.search(r"'([^']+\.(?:step|stp|stl|dxf))'", msg.content, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip("'\"")
            match = re.search(r"((?:models/|examples/|[a-zA-Z0-9_\-\./]+)[^\s'\"]*\.(?:step|stp|stl|dxf))", msg.content, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip("'\"")

    return "models/sample_bracket.step"


def extract_latest_optimized_stl(messages: Optional[List[BaseMessage]], fallback: str) -> str:
    """Returns the latest optimized STL generated by topology optimization, or fallback."""
    if not messages:
        return fallback
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name in ("run_pymoto_topology_optimization", "run_ntop_topology_optimization"):
            parsed = parse_tool_payload(getattr(msg, "content", None))
            if parsed.get("status", "success") == "success":
                cand = parsed.get("optimized_stl_path") or parsed.get("output_file")
                if cand and isinstance(cand, str):
                    return cand
    return fallback


def determine_next_pipeline_call(
    messages: Optional[List[BaseMessage]],
) -> Optional[Dict[str, Any]]:
    """Determines the required next manufacturing tool if the LLM outputted
    conversational text instead of a JSON tool call before finishing the pipeline.
    """
    if not messages:
        return None

    target_file = extract_target_file(messages)
    latest_opt_stl = extract_latest_optimized_stl(messages, fallback=target_file)
    target_dir = os.path.dirname(latest_opt_stl) or os.path.dirname(target_file) or "models"
    base_name = os.path.splitext(os.path.basename(latest_opt_stl))[0]
    oriented_stl = os.path.join(target_dir, f"{base_name}_oriented.stl")

    success_counts: Dict[str, int] = {}
    last_fea_data: Dict[str, Any] = {}
    last_opt_tool: Optional[str] = None
    last_opt_vol: float = 0.35

    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name:
            parsed = parse_tool_payload(getattr(msg, "content", None))
            is_ok = parsed.get("status", "success") == "success"
            if is_ok:
                success_counts[msg.name] = success_counts.get(msg.name, 0) + 1
            if msg.name == "auto_orient_stl" and is_ok and parsed.get("output_filepath"):
                oriented_stl = parsed["output_filepath"]
            elif msg.name in ("run_fea_analysis", "run_fea_pinn_analysis") and is_ok:
                last_fea_data = parsed
            elif msg.name in ("run_pymoto_topology_optimization", "run_ntop_topology_optimization") and is_ok:
                last_opt_tool = msg.name
                vf = parsed.get("achieved_volume_fraction") or parsed.get("target_volume_fraction")
                if vf is not None:
                    last_opt_vol = float(vf)

    # 1. If slicing already succeeded, the manufacturing pipeline is finished.
    if success_counts.get("slice_stl_to_gcode", 0) > 0:
        return None

    # 2. If auto_orient_stl succeeded, next MUST be slice_stl_to_gcode.
    if success_counts.get("auto_orient_stl", 0) > 0:
        return {
            "name": "slice_stl_to_gcode",
            "arguments": {
                "stl_filepath": oriented_stl,
                "layer_height_mm": 0.2,
                "fill_density": "20%",
            },
        }

    bcs = extract_boundary_conditions_from_messages(messages)
    opt_count = success_counts.get("run_pymoto_topology_optimization", 0) + success_counts.get("run_ntop_topology_optimization", 0)
    fea_count = success_counts.get("run_fea_analysis", 0) + success_counts.get("run_fea_pinn_analysis", 0)

    # 3. If a topology optimization step completed more recently than FEA, run FEA on the optimized geometry.
    if opt_count > fea_count:
        if not bcs["is_complete"] or not bcs.get("load_direction"):
            # Genuinely missing or ambiguous boundary conditions: let agent ask user.
            return None

        return {
            "name": "run_fea_analysis",
            "arguments": {
                "model_filepath": latest_opt_stl,
                "material": bcs["material"],
                "load_magnitude_n": bcs["load_magnitude_n"],
                "load_direction": bcs["load_direction"],
                "load_target_face": bcs["load_target_face"],
                "fixed_support_face": bcs["fixed_support_face"],
                "target_fos": bcs["target_fos"] if bcs["target_fos"] is not None else 1.5,
                "iteration": opt_count,
                "max_iterations": 3,
            },
        }

    # 4. If FEA ran and completed for the current iteration, loop back to topology opt ONLY if cap not reached.
    if fea_count > 0:
        fea_good = last_fea_data.get("is_good", False)
        fea_iter = int(last_fea_data.get("iteration", fea_count))
        max_iter = int(last_fea_data.get("max_iterations", 3))

        if not fea_good and fea_iter < max_iter and opt_count < max_iter:
            next_iter = max(fea_iter + 1, opt_count + 1)
            new_vol = min(0.85, round(max(0.30, last_opt_vol) + 0.10, 2))
            opt_tool = last_opt_tool or "run_pymoto_topology_optimization"
            if opt_tool == "run_pymoto_topology_optimization":
                opt_args: Dict[str, Any] = {
                    "cad_path": target_file,
                    "volume_fraction": new_vol,
                    "iteration": next_iter,
                    "max_iterations": max_iter,
                }
                if bcs.get("material"):
                    opt_args["material"] = bcs["material"]
                if bcs.get("load_magnitude_n") is not None:
                    opt_args["applied_load_n"] = bcs["load_magnitude_n"]
                if bcs.get("load_direction"):
                    opt_args["load_direction"] = bcs["load_direction"]
                if bcs.get("load_target_face"):
                    opt_args["load_target_face"] = bcs["load_target_face"]
                if bcs.get("fixed_support_face"):
                    opt_args["fixed_support_face"] = bcs["fixed_support_face"]
                return {"name": "run_pymoto_topology_optimization", "arguments": opt_args}
            ntop_args: Dict[str, Any] = {
                "cad_filepath": target_file,
                "target_volume_fraction": new_vol,
                "iteration": next_iter,
                "max_iterations": max_iter,
            }
            if bcs.get("material"):
                ntop_args["material"] = bcs["material"]
            return {"name": "run_ntop_topology_optimization", "arguments": ntop_args}
        return {
            "name": "auto_orient_stl",
            "arguments": {
                "stl_filepath": latest_opt_stl,
                "overhang_angle_deg": 45.0,
            },
        }

    # 5. If load_cad_model ran, next is topology optimization iteration 1 ONLY when required BCs exist.
    if success_counts.get("load_cad_model", 0) > 0:
        if not bcs["is_complete"] or not bcs.get("load_direction"):
            return None
        opt_args = {
            "cad_path": target_file,
            "volume_fraction": 0.35,
            "iteration": 1,
            "max_iterations": 3,
            "material": bcs["material"],
            "applied_load_n": bcs["load_magnitude_n"],
            "load_direction": bcs["load_direction"],
            "load_target_face": bcs["load_target_face"],
            "fixed_support_face": bcs["fixed_support_face"],
        }
        if bcs.get("target_fos") is not None:
            opt_args["target_fos"] = bcs["target_fos"]
        return {
            "name": "run_pymoto_topology_optimization",
            "arguments": opt_args,
        }

    # 6. Initial step: load_cad_model.
    return {
        "name": "load_cad_model",
        "arguments": {
            "filepath": target_file,
        },
    }


def sanitize_ai_message(
    message: AIMessage,
    messages: Optional[List[BaseMessage]] = None,
    is_thinking_model: bool = False,
) -> AIMessage:
    """Sanitizes an AIMessage by optionally stripping <think> tags (if a thinking model),
    logging the reasoning trace, and parsing raw JSON tool calls.
    Enforces sequential single-step tool execution per turn and auto-recovers
    from premature conversational text exits before pipeline completion.
    """
    raw_content = message.content if isinstance(message.content, str) else ""

    if is_thinking_model or "<think>" in raw_content:
        clean_content, thought_content = strip_think_tags(raw_content)
        if thought_content:
            TerminalLogger.thought(thought_content)
    else:
        # Standard model mode: no think tags
        clean_content = raw_content

    message.content = clean_content

    # If the model emitted tool calls in text rather than message.tool_calls
    if not message.tool_calls and clean_content:
        extracted = extract_all_tool_calls(clean_content)
        parsed_calls = []

        for json_obj in extracted:
            tool_name = (
                json_obj.get("name")
                or json_obj.get("tool")
                or json_obj.get("action")
            )
            tool_args = (
                json_obj.get("arguments")
                or json_obj.get("args")
                or json_obj.get("parameters")
                or json_obj.get("tool_input")
                or json_obj.get("action_input")
            )
            # If arguments are not nested under 'arguments' or 'args', collect all other keys
            if tool_args is None:
                tool_args = {
                    k: v
                    for k, v in json_obj.items()
                    if k not in ("name", "tool", "action", "type", "thought", "reasoning")
                }

            if isinstance(tool_args, dict):
                # Clean quotes from string values: e.g. "'models/endcap_tool.step'" -> "models/endcap_tool.step"
                tool_args = {
                    k: v.strip("'\"") if isinstance(v, str) else v
                    for k, v in tool_args.items()
                }

            if tool_name and isinstance(tool_name, str):
                if isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:
                        tool_args = {"input": tool_args}

                call_id = f"call_{uuid.uuid4().hex[:8]}"
                parsed_calls.append(
                    {
                        "name": tool_name.strip(),
                        "args": tool_args if isinstance(tool_args, dict) else {},
                        "id": call_id,
                        "type": "tool_call",
                    }
                )

        if not parsed_calls and messages:
            bcs = extract_boundary_conditions_from_messages(messages)
            fea_done = any(
                (isinstance(m, ToolMessage) and m.name in ("run_fea_analysis", "run_fea_pinn_analysis"))
                or (isinstance(m, AIMessage) and any(tc.get("name") in ("run_fea_analysis", "run_fea_pinn_analysis") for tc in (m.tool_calls or [])))
                for m in messages
            )

            # Only pause for user clarification when FEA has not run yet AND required BCs
            # are genuinely missing or ambiguous in the conversation.
            raw_text = getattr(message, "content", "") or ""
            is_asking_question = (
                not fea_done
                and not bcs["is_complete"]
                and (
                    "?" in raw_text
                    or any(
                        k in raw_text.lower()
                        for k in (
                            "please provide",
                            "please specify",
                            "what load",
                            "which face",
                            "what material",
                            "what is the target",
                            "clarify",
                            "could you provide",
                            "enter your",
                            "load magnitude",
                            "support face",
                            "boundary condition",
                            "applied load",
                            "specify the",
                            "operating force",
                        )
                    )
                )
            )
            if not is_asking_question:
                fallback = determine_next_pipeline_call(messages)
                if fallback:
                    call_id = f"call_{uuid.uuid4().hex[:8]}"
                    parsed_calls.append(
                        {
                            "name": fallback["name"],
                            "args": fallback["arguments"],
                            "id": call_id,
                            "type": "tool_call",
                        }
                    )
                    TerminalLogger.info(
                        f"[Auto-Recovery] Advancing pipeline to active stage '{fallback['name']}'..."
                    )

        if parsed_calls:
            # Enforce single tool execution per turn so subsequent steps observe real file paths
            message.tool_calls = [parsed_calls[0]]
            message.content = ""

    if message.tool_calls and messages:
        first_call = dict(message.tool_calls[0])
        bcs = extract_boundary_conditions_from_messages(messages)
        args = dict(first_call.get("args") or {})
        if first_call.get("name") in ("run_fea_analysis", "run_fea_pinn_analysis"):
            opt_count = sum(
                1 for m in messages
                if isinstance(m, ToolMessage)
                and m.name in ("run_ntop_topology_optimization", "run_pymoto_topology_optimization")
                and parse_tool_payload(getattr(m, "content", None)).get("status", "success") == "success"
            )
            fea_count = sum(
                1 for m in messages
                if isinstance(m, ToolMessage)
                and m.name in ("run_fea_analysis", "run_fea_pinn_analysis")
                and parse_tool_payload(getattr(m, "content", None)).get("status", "success") == "success"
            )
            if opt_count <= fea_count:
                next_iter = fea_count + 1
                target_file = extract_target_file(messages)
                ntop_args: Dict[str, Any] = {
                    "cad_filepath": target_file,
                    "target_volume_fraction": round(0.3 if next_iter == 1 else 0.22 + 0.08 * (next_iter - 1), 2),
                    "iteration": next_iter,
                    "max_iterations": 3,
                }
                if bcs.get("material"):
                    ntop_args["material"] = bcs["material"]
                first_call = {
                    "name": "run_ntop_topology_optimization",
                    "args": ntop_args,
                    "id": first_call.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
                TerminalLogger.info(
                    f"[Pipeline Order] Enforcing topology optimization (iteration {next_iter}) before FEA..."
                )
            else:
                target_file = extract_target_file(messages)
                latest_opt_stl = extract_latest_optimized_stl(messages, fallback=target_file)
                # Ensure FEA evaluates the optimized STL geometry when available
                if not args.get("model_filepath") or args.get("model_filepath") == target_file:
                    args["model_filepath"] = latest_opt_stl
                # Carry user-specified BCs across topology -> FEA iterations so 7B models cannot drop or swap them
                for k in ("material", "load_magnitude_n", "load_direction", "load_target_face", "fixed_support_face", "target_fos"):
                    if bcs.get(k) is not None:
                        args[k] = bcs[k]
                if args.get("load_direction") is None:
                    args["load_direction"] = [0.0, 0.0, -1.0]
                if args.get("target_fos") is None:
                    args["target_fos"] = 1.5
                args.setdefault("iteration", opt_count)
                first_call["args"] = args
        elif first_call.get("name") in ("run_ntop_topology_optimization", "run_pymoto_topology_optimization"):
            target_file = extract_target_file(messages)
            if first_call["name"] == "run_pymoto_topology_optimization":
                args["cad_path"] = target_file
                if bcs.get("material"):
                    args.setdefault("material", bcs["material"])
                if bcs.get("load_magnitude_n") is not None:
                    args.setdefault("applied_load_n", bcs["load_magnitude_n"])
                if bcs.get("load_direction"):
                    args.setdefault("load_direction", bcs["load_direction"])
                if bcs.get("load_target_face"):
                    args.setdefault("load_target_face", bcs["load_target_face"])
                if bcs.get("fixed_support_face"):
                    args.setdefault("fixed_support_face", bcs["fixed_support_face"])
            else:
                if bcs.get("material") and (not args.get("material") or args.get("material") == "Ti-6Al-4V"):
                    args["material"] = bcs["material"]
            first_call["args"] = args
        message.tool_calls = [first_call]

    return message


def format_tool_instructions(tools: Sequence[Any], is_thinking: bool = False) -> str:
    """Formats concise tool signatures for fast Ollama prompt evaluation."""
    if is_thinking:
        header_lines = [
            "\n### Available Tools:",
            "Reason briefly in <think>...</think> (under 40 words, max 2 sentences).",
            "CRITICAL: First check the user query for boundary conditions (material, load magnitude, direction, loaded face, fixed support face, target FoS). If already specified, pass them directly to run_fea_analysis without asking the user. ONLY output a plain-text question outside <think> (with no JSON) if required parameters are genuinely missing or ambiguous.",
            "When ready to execute a tool, output EXACTLY ONE JSON tool command:",
            '```json\n{"name": "<tool_name>", "arguments": {<args>}}\n```',
            "Tools available for invocation:",
        ]
    else:
        header_lines = [
            "\n### Available Tools:",
            "CRITICAL: First check the user query for boundary conditions (material, load magnitude, direction, loaded face, fixed support face, target FoS). If already specified, pass them directly to run_fea_analysis without asking the user. ONLY output a plain-text question (with no JSON) if required parameters are genuinely missing or ambiguous.",
            "In each step where a tool is ready to execute, output EXACTLY ONE JSON tool command:",
            '```json\n{"name": "<tool_name>", "arguments": {<args>}}\n```',
            "Tools available for invocation:",
        ]

    lines = list(header_lines)
    for t in tools:
        name = getattr(t, "name", str(t))
        desc = getattr(t, "description", "").strip().split("\n")[0][:80]
        args_keys = []
        if hasattr(t, "args") and isinstance(t.args, dict):
            args_keys = list(t.args.keys())
        elif hasattr(t, "args_schema") and t.args_schema:
            try:
                props = t.args_schema.model_json_schema().get("properties", {})
                for k, v in props.items():
                    if "enum" in v:
                        args_keys.append(f"{k} [enum: {'/'.join(v['enum'])}]")
                    else:
                        args_keys.append(k)
            except Exception:
                pass
        lines.append(f"• {name}({', '.join(args_keys)}): {desc}")

    lines.append("Stop immediately after outputting one JSON command or asking your question.")
    return "\n".join(lines)


class LocalLLMChatOllama(ChatOllama):
    """Subclasses ChatOllama to transparently intercept local model responses,
    optionally handling <think> tags if in thinking mode, isolating JSON tool-calls,
    showing live CLI animation, and retrying on transient errors up to 3 attempts.
    """

    bound_tool_defs: List[Any] = Field(default_factory=list)
    max_retries: int = Field(default=3)
    num_ctx: int = Field(default=4096)
    is_thinking_model: bool = Field(default=False)

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], type, Any]],
        **kwargs: Any,
    ) -> Any:
        return LocalLLMChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=self.temperature,
            num_ctx=getattr(self, "num_ctx", 4096),
            max_retries=getattr(self, "max_retries", 3),
            is_thinking_model=getattr(self, "is_thinking_model", False),
            bound_tool_defs=list(tools),
        )

    def _inject_tool_prompt(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if not self.bound_tool_defs:
            return messages

        tool_prompt = format_tool_instructions(self.bound_tool_defs, is_thinking=self.is_thinking_model)
        new_messages = list(messages)

        for i, msg in enumerate(new_messages):
            if isinstance(msg, SystemMessage):
                new_messages[i] = SystemMessage(content=msg.content + "\n" + tool_prompt)
                return new_messages

        new_messages.insert(0, SystemMessage(content=tool_prompt))
        return new_messages

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        kwargs.pop("tools", None)
        if isinstance(input, list):
            input = self._inject_tool_prompt(input)

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            attempt_label = f" (attempt {attempt}/{self.max_retries})" if attempt > 1 else ""
            with TerminalLogger.spinner(f"{self.model} reasoning & planning{attempt_label}..."):
                try:
                    res = super().invoke(input, config=config, **kwargs)
                    if isinstance(res, AIMessage):
                        res = sanitize_ai_message(
                            res,
                            messages=input if isinstance(input, list) else None,
                            is_thinking_model=self.is_thinking_model,
                        )
                    return res
                except Exception as err:
                    last_err = err
                    if attempt < self.max_retries:
                        TerminalLogger.warn(f"LLM call attempt {attempt}/{self.max_retries} failed: {err}. Retrying in 1.5s...")
                        time.sleep(1.5)
                    else:
                        TerminalLogger.error(f"LLM call failed after {self.max_retries} attempts: {err}")
                        raise last_err

    async def ainvoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        kwargs.pop("tools", None)
        if isinstance(input, list):
            input = self._inject_tool_prompt(input)

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            attempt_label = f" (attempt {attempt}/{self.max_retries})" if attempt > 1 else ""
            with TerminalLogger.spinner(f"{self.model} reasoning & planning{attempt_label}..."):
                try:
                    res = await super().ainvoke(input, config=config, **kwargs)
                    if isinstance(res, AIMessage):
                        res = sanitize_ai_message(
                            res,
                            messages=input if isinstance(input, list) else None,
                            is_thinking_model=self.is_thinking_model,
                        )
                    return res
                except Exception as err:
                    last_err = err
                    if attempt < self.max_retries:
                        TerminalLogger.warn(f"LLM call attempt {attempt}/{self.max_retries} failed: {err}. Retrying in 1.5s...")
                        await asyncio.sleep(1.5)
                    else:
                        TerminalLogger.error(f"LLM call failed after {self.max_retries} attempts: {err}")
                        raise last_err

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        kwargs.pop("tools", None)
        messages = self._inject_tool_prompt(messages)

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            attempt_label = f" (attempt {attempt}/{self.max_retries})" if attempt > 1 else ""
            with TerminalLogger.spinner(f"{self.model} reasoning & planning{attempt_label}..."):
                try:
                    result: ChatResult = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    for gen in result.generations:
                        if isinstance(gen.message, AIMessage):
                            gen.message = sanitize_ai_message(
                                gen.message,
                                messages=messages,
                                is_thinking_model=self.is_thinking_model,
                            )
                    return result
                except Exception as err:
                    last_err = err
                    if attempt < self.max_retries:
                        TerminalLogger.warn(f"LLM generation attempt {attempt}/{self.max_retries} failed: {err}. Retrying in 1.5s...")
                        time.sleep(1.5)
                    else:
                        TerminalLogger.error(f"LLM generation failed after {self.max_retries} attempts: {err}")
                        raise last_err

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        kwargs.pop("tools", None)
        messages = self._inject_tool_prompt(messages)

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            attempt_label = f" (attempt {attempt}/{self.max_retries})" if attempt > 1 else ""
            with TerminalLogger.spinner(f"{self.model} reasoning & planning{attempt_label}..."):
                try:
                    result: ChatResult = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    for gen in result.generations:
                        if isinstance(gen.message, AIMessage):
                            gen.message = sanitize_ai_message(
                                gen.message,
                                messages=messages,
                                is_thinking_model=self.is_thinking_model,
                            )
                    return result
                except Exception as err:
                    last_err = err
                    if attempt < self.max_retries:
                        TerminalLogger.warn(f"LLM generation attempt {attempt}/{self.max_retries} failed: {err}. Retrying in 1.5s...")
                        await asyncio.sleep(1.5)
                    else:
                        TerminalLogger.error(f"LLM generation failed after {self.max_retries} attempts: {err}")
                        raise last_err


# Aliases for backwards compatibility
DeepSeekR1ChatOllama = LocalLLMChatOllama
DeepSeekR1ChatWrapper = LocalLLMChatOllama
