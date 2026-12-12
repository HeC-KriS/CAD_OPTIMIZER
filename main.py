"""CLI entrypoint for Autonomous Manufacturing Agent."""

import argparse
import asyncio
import os
import sys
from src.config import AgentSettings, LLMConfig
from src.prompts import DEFAULT_PIPELINE_QUERY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Manufacturing Agent: Ingest -> [nTop <-> FEA] -> Auto-Orient -> Slicer."
    )
    parser.add_argument(
        "--file_path",
        "--file-path",
        "--file",
        type=str,
        default="models/endcap_tool.step",
        help="Path to the target CAD model file (.step, .dxf, .stl). Defaults to 'models/endcap_tool.step'",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Ollama model override (defaults strictly to OLLAMA_MODEL from .env)",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=None,
        help="Optional Ollama API base URL override (defaults to OLLAMA_BASE_URL from .env or http://localhost:11434)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Max retry attempts for LLM generation and tool executions (limit 2-3, defaults to 3)",
    )
    parser.add_argument(
        "--thinking",
        dest="thinking",
        action="store_true",
        default=None,
        help="Explicitly enable thinking/reasoning model middleware (<think> tags). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        help="Explicitly disable thinking model middleware (normal mode for Qwen Coder, Llama, etc.).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Custom pipeline instruction for the agent. If omitted, uses default closed-loop query for --file_path.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="agent",
        choices=("agent", "intelligent", "topology-only", "CAD_ANALYSIS_ONLY"),
        help="Execution mode: 'agent' (LLM ReAct), 'intelligent' (full closed-loop pyMOTO+SfePy), 'topology-only', or 'CAD_ANALYSIS_ONLY'.",
    )
    parser.add_argument("--volfrac", type=float, default=0.88, help="Designable region target volume fraction.")
    parser.add_argument("--total-retention", type=float, default=0.95, help="Total component volume retention target (0.85..0.98).")
    parser.add_argument("--target-fos", type=float, default=2.0, help="Required Factor of Safety.")
    parser.add_argument("--voxel-size", type=float, default=1.4, help="pyMOTO voxel resolution in mm.")
    parser.add_argument("--radial-expansion", type=float, default=0.0, help="Expanded radial envelope allowance in mm (0.0 for conservative).")
    parser.add_argument("--max-cycles", type=int, default=3, help="Maximum outer optimization-FEA feedback cycles.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "CAD_ANALYSIS_ONLY":
        from src.services.cad_analysis.run_analysis import run_cad_analysis

        res = run_cad_analysis(input_path=args.file_path)
        print(f"\n[CAD_ANALYSIS_ONLY] Completed: {res['reports']['cad_analysis_report_md']}")
        print(f"                    Validation: {res['validation']['all_checks_passed']}")
        return

    if args.mode in ("intelligent", "topology-only"):
        from src.tools.closed_loop_pipeline import run_intelligent_topology_pipeline

        res = run_intelligent_topology_pipeline(
            cad_path=args.file_path,
            target_fos=args.target_fos,
            initial_volfrac=args.volfrac,
            total_retention_target=args.total_retention if args.radial_expansion <= 0.0 else None,
            voxel_size_mm=args.voxel_size,
            radial_expansion_mm=args.radial_expansion,
            max_outer_cycles=1 if args.mode == "topology-only" else args.max_cycles,
        )
        print(f"\n[Done] Run Directory: {res['run_dir']}")
        print(f"       Gate Status  : {res['final_acceptance_gate']['status']} (Termination: {res['outer_termination_reason']})")
        return

    try:
        from src.agent import run_agent
    except ModuleNotFoundError as e:
        print(
            f"[!] Missing required dependency: {e.name}.\n"
            f"[!] Please install dependencies first using:\n\n"
            f"    pip install -r requirements.txt\n",
            file=sys.stderr,
        )
        sys.exit(1)

    llm_kwargs = {}
    if args.model:
        llm_kwargs["model"] = args.model
    if args.ollama_url:
        llm_kwargs["base_url"] = args.ollama_url

    if args.retries:
        llm_kwargs["max_retries"] = min(max(args.retries, 1), 5)
    if args.thinking is not None:
        llm_kwargs["is_thinking_model"] = args.thinking

    try:
        settings = AgentSettings(
            llm=LLMConfig(**llm_kwargs),
        )
    except ValueError as val_err:
        print(f"[!] Configuration error: {val_err}", file=sys.stderr)
        sys.exit(1)

    # Determine execution query based on --file_path
    file_target = args.file_path
    if args.query:
        query = f"Target CAD model file: '{file_target}'. {args.query}"
    else:
        query = (
            f"Execute the closed-loop manufacturing pipeline on '{file_target}'. "
            f"Do not just explain the steps: actively invoke the tools starting with 'load_cad_model'."
        )

    try:
        asyncio.run(run_agent(settings, query))
    except KeyboardInterrupt:
        print("\n[!] Execution cancelled by user.")
        sys.exit(0)
    except Exception as err:
        print(f"\n[!] Failed to execute agent: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
