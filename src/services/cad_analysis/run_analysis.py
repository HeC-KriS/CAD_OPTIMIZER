"""Isolated CLI Entry Point for the CAD Understanding Agent (`CAD_ANALYSIS_ONLY`).

Usage:
    python -m src.services.cad_analysis.run_analysis --input models/endcap_tool.step

Strictly executes:
1. Original STEP ingestion & OpenCASCADE B-Rep extraction
2. 8-view PyVista CAD rendering (with cross-section)
3. Ollama multimodal vision analysis (default: qwen3-vl:4b; degrades gracefully)
4. Feature protection mapping (PROTECTED / POTENTIALLY_DESIGNABLE / UNKNOWN)
5. Visual protection map generation (PNGs, VTP, interactive HTML)
6. Independent validation (face IDs, dimensions, UNKNOWN safety, SHA-256, isolation)
7. JSON + Markdown analysis reports

Never imports or executes pyMOTO, SfePy FEA, orientation, or slicing.
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Optional

from src.services.cad_analysis.cad_geometry_extractor import (
    compute_file_sha256,
    extract_cad_geometry,
)
from src.services.cad_analysis.cad_renderer import render_cad_views
from src.services.cad_analysis.feature_protection import (
    build_feature_protection_map,
    render_protection_map_visuals,
)
from src.services.cad_analysis.geometry_validator import validate_cad_analysis_outputs
from src.services.cad_analysis.report_generator import generate_cad_analysis_reports
from src.services.cad_analysis.vision_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_VISION_MODEL,
    analyze_cad_with_vision,
)


def run_cad_analysis(
    input_path: str = "models/endcap_tool.step",
    output_dir: Optional[str] = None,
    vision_model: str = DEFAULT_VISION_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_BASE_URL,
    skip_vision: bool = False,
    vision_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Runs the complete isolated CAD understanding & protection-map workflow."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input CAD file does not exist: {input_path}")

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    out_dir = output_dir or os.path.join("models", "output", base_name, "cad_analysis")
    os.makedirs(out_dir, exist_ok=True)

    # Load prior protection map snapshot (if present) BEFORE overwriting so comparison diff can be recorded
    prev_map_snapshot: Optional[Dict[str, Any]] = None
    prev_map_file = os.path.join(out_dir, "feature_protection_map.json")
    if os.path.exists(prev_map_file):
        try:
            import json
            with open(prev_map_file, "r", encoding="utf-8") as pf:
                prev_map_snapshot = json.load(pf)
        except Exception:
            prev_map_snapshot = None

    sha_before = compute_file_sha256(input_path)

    # 1. Extract B-Rep geometry via OpenCASCADE (Gmsh OCC)
    extraction = extract_cad_geometry(input_path)

    # 2. Render 8 CAD views (Iso, Front, Rear, Top, Bottom, Left, Right, Cross-Section)
    render_info = render_cad_views(input_path, extraction, out_dir)

    # 3. Run Ollama multimodal vision analysis (graceful fallback if unavailable; saves raw response separately)
    raw_vision_path = os.path.join(out_dir, "vision_raw_response.json")
    if skip_vision:
        vision_result = {
            "status": "skipped",
            "model": vision_model,
            "base_url": ollama_url,
            "images_sent": [],
            "reason": "Skipped explicitly via --skip-vision flag.",
            "parsed": None,
            "validation_warnings": [],
        }
    else:
        vision_result = analyze_cad_with_vision(
            extraction=extraction,
            view_paths=render_info.get("views", {}),
            model=vision_model,
            base_url=ollama_url,
            client=vision_client,
            raw_output_path=raw_vision_path,
        )

    # 4. Build functional feature protection map
    protection_map = build_feature_protection_map(extraction=extraction, vision_result=vision_result)

    # 5. Export color-coded protection visuals + interactive HTML + VTP + JSON map
    visual_map_info = render_protection_map_visuals(
        cad_path=input_path,
        extraction=extraction,
        protection_map=protection_map,
        output_dir=out_dir,
    )

    # 6. Independently validate all outputs & isolation invariants
    validation_report = validate_cad_analysis_outputs(
        cad_path=input_path,
        sha256_before=sha_before,
        extraction=extraction,
        protection_map=protection_map,
        output_dir=out_dir,
        rendered_views=render_info.get("views", {}),
        vision_result=vision_result,
    )

    # 7. Generate structured JSON + Markdown reports
    report_paths = generate_cad_analysis_reports(
        extraction=extraction,
        render_info=render_info,
        vision_result=vision_result,
        protection_map=protection_map,
        visual_map_info=visual_map_info,
        validation_report=validation_report,
        output_dir=out_dir,
        previous_protection_map=prev_map_snapshot,
    )

    return {
        "status": "success" if validation_report["all_checks_passed"] else "validation_warning",
        "execution_mode": "CAD_ANALYSIS_ONLY",
        "output_dir": out_dir,
        "extraction_summary": {
            "solids": extraction.solids_count,
            "faces": extraction.faces_count,
            "edges": extraction.edges_count,
            "volume_mm3": extraction.total_volume_mm3,
            "dimensions_mm": extraction.dimensions_mm,
        },
        "render_info": render_info,
        "vision_result": {
            "status": vision_result.get("status"),
            "model": vision_result.get("model"),
            "images_sent_count": len(vision_result.get("images_sent", [])),
            "reason": vision_result.get("reason"),
            "validation_warnings": vision_result.get("validation_warnings", []),
        },
        "protection_summary": protection_map.summary_counts,
        "volumetric_summary": protection_map.volumetric_summary.model_dump() if protection_map.volumetric_summary else None,
        "visual_map_info": visual_map_info,
        "validation": validation_report,
        "reports": report_paths,
    }


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated CAD Understanding & Feature Protection Analysis (CAD_ANALYSIS_ONLY)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="models/endcap_tool.step",
        help="Path to input STEP CAD file (default: models/endcap_tool.step)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to models/output/<model_name>/cad_analysis/)",
    )
    parser.add_argument(
        "--vision-model",
        type=str,
        default=DEFAULT_VISION_MODEL,
        help=f"Ollama multimodal vision model tag (default: {DEFAULT_VISION_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_BASE_URL,
        help="Ollama base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip querying Ollama vision model and produce deterministic B-Rep + visual protection map only.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_cli_args()
    res = run_cad_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        vision_model=args.vision_model,
        ollama_url=args.ollama_url,
        skip_vision=args.skip_vision,
    )
    print(f"\n[CAD_ANALYSIS_ONLY] Status: {res['status']}")
    print(f"  Output Dir   : {res['output_dir']}")
    print(f"  Geometry     : {res['extraction_summary']}")
    print(f"  Views        : {res['render_info']['view_count']} PNG views generated")
    print(f"  Vision LLM   : {res['vision_result']['status']} ({res['vision_result']['model']})")
    if res["vision_result"].get("reason"):
        print(f"  Vision Note  : {res['vision_result']['reason']}")
    print(f"  Protection   : {res['protection_summary']}")
    if res.get("volumetric_summary"):
        vs = res["volumetric_summary"]
        print(
            f"  Volumetric   : Protected={vs['protected_volume_mm3']}mm3 ({vs['protected_volume_pct']}%), "
            f"Attach={vs['local_attachment_volume_mm3']}mm3 ({vs['local_attachment_volume_pct']}%), "
            f"Designable={vs['designable_volume_mm3']}mm3 ({vs['designable_volume_pct']}%), "
            f"Unknown={vs['unknown_volume_mm3']}mm3 ({vs['unknown_volume_pct']}%)"
        )
    print(f"  Validation   : all_checks_passed={res['validation']['all_checks_passed']}")
    print(f"  JSON Report  : {res['reports']['cad_analysis_report_json']}")
    print(f"  MD Report    : {res['reports']['cad_analysis_report_md']}")


if __name__ == "__main__":
    main()
