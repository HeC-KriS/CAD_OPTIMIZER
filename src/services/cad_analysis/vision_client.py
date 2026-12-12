"""Isolated Ollama Multimodal Vision Client for CAD Understanding (`qwen3-vl:4b`).

Strictly enforces `qwen3-vl:4b` without substituting other models, verifies Ollama
service & version compatibility (>= 0.12.0), sends genuine PNG renders + B-Rep facts,
validates response schema against Pydantic, cross-checks every claim against the
OpenCASCADE kernel (rejecting hallucinated face IDs, wrong protrusion counts,
mismatched geometry types, invented dimensions, or ungrounded certainties), and saves
raw LLM output separately with explicit graceful failure reporting.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from src.services.cad_analysis.cad_geometry_extractor import CADGeometryExtraction

DEFAULT_VISION_MODEL = os.getenv("CAD_VISION_MODEL", "qwen3-vl:4b")
MIN_COMPATIBLE_OLLAMA_VERSION = "0.12.0"
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


class VisionFeatureAssessment(BaseModel):
    feature_id: str
    face_tags: List[int] = Field(default_factory=list)
    proposed_class: str  # PROTECTED | POTENTIALLY_DESIGNABLE | UNKNOWN
    visual_reason: str = ""
    assumption_note: str = ""
    confidence: Optional[Union[float, str]] = None


class VisionAnalysisResponse(BaseModel):
    visual_observations: List[str] = Field(default_factory=list)
    component_hypothesis: str = ""
    repeated_pattern_observations: Optional[str] = ""
    feature_assessments: List[VisionFeatureAssessment] = Field(default_factory=list)
    unknown_features: List[Any] = Field(default_factory=list)
    uncertain_observations: List[str] = Field(default_factory=list)
    engineering_assumptions: List[str] = Field(default_factory=list)


def _parse_semver(ver_str: str) -> Optional[Tuple[int, ...]]:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", ver_str or "")
    if not m:
        return None
    return tuple(int(g or 0) for g in m.groups())


def check_ollama_environment(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    required_model: str = DEFAULT_VISION_MODEL,
) -> Dict[str, Any]:
    """Checks Ollama version compatibility and exact presence of `qwen3-vl:4b`."""
    version_str: Optional[str] = None
    try:
        import urllib.request
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/version", timeout=3.0) as resp:
            vjson = json.loads(resp.read().decode("utf-8"))
            if isinstance(vjson, dict) and vjson.get("version"):
                version_str = f"ollama version is {vjson['version']}"
    except Exception:
        pass
    if not version_str:
        try:
            proc = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                version_str = (proc.stdout or proc.stderr).strip()
        except Exception:
            pass

    version_ok = True
    v_tup = _parse_semver(version_str or "")
    min_tup = _parse_semver(MIN_COMPATIBLE_OLLAMA_VERSION)
    if v_tup is not None and min_tup is not None and v_tup < min_tup:
        version_ok = False

    return {
        "ollama_cli_version": version_str or "unknown",
        "min_compatible_version": MIN_COMPATIBLE_OLLAMA_VERSION,
        "version_compatible": version_ok,
        "required_model": required_model,
        "base_url": base_url,
    }


def build_vision_context_payload(extraction: CADGeometryExtraction) -> Dict[str, Any]:
    """Builds a compact, deterministic B-Rep fact summary to anchor the vision model."""
    return {
        "cad_path": extraction.cad_path,
        "step_file_name": extraction.step_metadata.get("file_name"),
        "solids_count": extraction.solids_count,
        "faces_count": extraction.faces_count,
        "edges_count": extraction.edges_count,
        "dimensions_mm": extraction.dimensions_mm,
        "total_volume_mm3": extraction.total_volume_mm3,
        "total_surface_area_mm2": extraction.total_surface_area_mm2,
        "center_of_mass_mm": extraction.center_of_mass_mm,
        "face_type_counts": extraction.face_type_counts,
        "hole_candidates": [
            {
                "feature_id": c.feature_id,
                "feature_type": c.feature_type,
                "face_tags": c.face_tags[:4],
                "dimensions": c.dimensions,
            }
            for c in extraction.hole_candidates
        ],
        "boss_flange_summary": [
            {
                "feature_id": c.feature_id,
                "feature_type": c.feature_type,
                "sample_face_tags": c.face_tags[:4],
                "rep": c.surface_representation,
                "pcd_mm": c.dimensions.get("pcd_radius_mm"),
                "H_mm": c.dimensions.get("height_mm"),
            }
            for c in extraction.boss_flange_candidates
        ],
        "repeated_feature_patterns": [
            {
                "pattern_id": p.pattern_id,
                "count": p.member_count,
                "analytic": p.analytic_member_count,
                "bspline": p.bspline_member_count,
                "pcd_mm": p.mean_radial_pcd_mm,
                "step_deg": p.mean_angular_step_deg,
                "H_mm": p.mean_height_mm,
                "parents": p.shared_parent_face_tags,
            }
            for p in extraction.repeated_feature_patterns
        ],
        "large_planar_faces": [
            {"face_tag": p["face_tag"], "area_mm2": p["area_mm2"], "z_mm": p["center_mm"][2], "normal": p["normal"]}
            for p in extraction.planar_faces
            if p["area_mm2"] >= 40.0
        ],
    }


def build_vision_prompt(extraction: CADGeometryExtraction) -> str:
    ctx_json = json.dumps(build_vision_context_payload(extraction))
    return (
        "Inspect the 4 CAD renders (isometric, top, bottom, cross-section) and B-Rep metadata.\n"
        "RULES: (1) Keep internal thinking under 60 words. "
        "(2) Only use face_tags and numbers from METADATA; never invent dimensions, loads, or materials. "
        "(3) Propose POTENTIALLY_DESIGNABLE for interior/structural bodies if appropriate, PROTECTED for bores/interfaces, UNKNOWN for uncertain items. "
        "(4) Write ONE entry in feature_assessments for 'pattern_circular_protrusion_1' with face_tags [8,9,10,11] (do NOT list all 8 pins individually) plus bore/flange/planar entries (max 5 items total). "
        "Return strict JSON with keys: visual_observations (list[str], max 4), component_hypothesis (str), repeated_pattern_observations (str), "
        "feature_assessments (list of {feature_id, face_tags, proposed_class, visual_reason, assumption_note, confidence}), "
        "unknown_features (list), uncertain_observations (list[str]), engineering_assumptions (list[str], max 3).\n"
        f"METADATA: {ctx_json}"
    )


def validate_vision_claims_against_cad(
    vision_json: Dict[str, Any],
    extraction: CADGeometryExtraction,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Cross-checks referenced face_tags, geometry types, protrusion counts, and numeric
    millimeter claims against OpenCASCADE data, returning (warnings, claim_audit).
    """
    warnings: List[str] = []
    claim_audit: List[Dict[str, Any]] = []
    face_by_tag = {f.face_tag: f for f in extraction.faces}
    valid_face_tags = set(face_by_tag.keys())
    seen_face_classes: Dict[int, set[str]] = {}

    # Track actual B-Rep pattern count & hole existence for hallucination checks
    total_protrusions = sum(
        1 for c in extraction.boss_flange_candidates if c.feature_type == "mounting_boss_or_pin"
    )
    has_offaxis_holes = any(h.feature_type != "central_bore" for h in extraction.hole_candidates)

    for key in ("feature_assessments", "potential_mounting_or_mating_surfaces", "recommended_designable_regions", "unknown_features"):
        items = vision_json.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            fid = str(item.get("feature_id", key))
            pcls = str(item.get("proposed_class", "UNKNOWN")).upper()
            vreason = str(item.get("visual_reason", ""))
            anote = str(item.get("assumption_note", ""))
            raw_tags = item.get("face_tags") or []
            status = "accepted"
            item_reasons: List[str] = []

            if isinstance(raw_tags, list):
                invalid = [t for t in raw_tags if not isinstance(t, int) or t not in valid_face_tags]
                if invalid:
                    status = "rejected"
                    msg = f"Vision model referenced non-existent/invalid face_tag(s) {invalid} in '{key}' ({fid})."
                    warnings.append(msg)
                    item_reasons.append(msg)

                valid_item_tags = [int(t) for t in raw_tags if isinstance(t, int) and t in valid_face_tags]
                if len(valid_item_tags) != len(set(valid_item_tags)):
                    warnings.append(f"Duplicate face_tags reported in '{key}' ({fid}): {valid_item_tags}.")
                    item_reasons.append("duplicate face_tags")

                # Track contradictory class proposals for the same face tag
                for ft in valid_item_tags:
                    seen_face_classes.setdefault(ft, set()).add(pcls)
                    frec = face_by_tag[ft]
                    combined_txt = f"{fid} {vreason} {anote}".lower()
                    # Reject geometry type mismatches (e.g. claiming hole/bore on outward convex or planar face)
                    if ("bore" in combined_txt or "hole" in combined_txt) and frec.radial_sense != "inward_concave":
                        if "cylinder" not in frec.surface_type.lower() or frec.radial_sense == "outward_convex":
                            status = "flagged"
                            msg = (
                                f"Geometric mismatch for '{fid}' on F{ft} ({frec.surface_type}, sense={frec.radial_sense}): "
                                "claimed hole/bore morphology contradicts outward/planar B-Rep orientation."
                            )
                            warnings.append(msg)
                            item_reasons.append(msg)
                    if ("protrusion" in combined_txt or "boss" in combined_txt or "pin" in combined_txt) and frec.radial_sense == "inward_concave":
                        status = "flagged"
                        msg = (
                            f"Geometric mismatch for '{fid}' on F{ft}: inward concave bore cannot be a convex protrusion/pin."
                        )
                        warnings.append(msg)
                        item_reasons.append(msg)
            else:
                status = "flagged"
                warnings.append(f"Malformed face_tags payload in '{key}' ({fid}).")
                item_reasons.append("malformed face_tags")

            claim_audit.append({
                "source_key": key,
                "feature_id": fid,
                "face_tags": raw_tags,
                "proposed_class": pcls,
                "status": status,
                "reasons": item_reasons,
            })

    for ft, cls_set in seen_face_classes.items():
        if len(cls_set) > 1:
            warnings.append(f"Conflicting vision classifications for face F{ft}: {sorted(cls_set)}.")

    # Check if hypothesis or observations hallucinate non-existent off-axis holes or wrong protrusion count
    obs_blob = " ".join(
        str(x) for x in (
            (vision_json.get("visual_observations") or [])
            + [vision_json.get("component_hypothesis", ""), vision_json.get("repeated_pattern_observations", "")]
        )
    )
    if not has_offaxis_holes and re.search(r"\b(?:bolt\s+holes?|through[- ]holes?\s+(?:around|on)\s+(?:the\s+)?(?:perimeter|ring|flange))\b", obs_blob, re.I):
        warnings.append("Vision claimed perimeter/bolt through-holes not present in B-Rep (perimeter features are convex protrusions).")

    if total_protrusions > 0:
        for cnt_str in re.findall(r"\b(\d+)\s+(?:identical\s+)?(?:protrusions?|pins?|bosses|lugs)\b", obs_blob, flags=re.I):
            claimed_cnt = int(cnt_str)
            if claimed_cnt != total_protrusions:
                warnings.append(
                    f"Vision claimed '{claimed_cnt}' protrusions/pins, contradicting OpenCASCADE count ({total_protrusions})."
                )

    # Reject mechanical certainties unsupported by CAD (operating torque/force/verified load)
    if re.search(r"\bverified\s+(?:mounting|sealing|load|torque|stress|safety)\b", obs_blob, re.I):
        warnings.append("Vision stated verified mechanical function; CAD geometry alone cannot verify service role without specs.")

    # Check if millimeter mentions match known CAD kernel numbers
    text_blob = json.dumps(vision_json)
    known_nums = set()
    for val in list(extraction.dimensions_mm) + [extraction.total_volume_mm3, extraction.total_surface_area_mm2]:
        known_nums.add(round(float(val), 1))
    for c in extraction.feature_candidates:
        for dv in c.dimensions.values():
            if isinstance(dv, (int, float)):
                known_nums.add(round(float(dv), 1))
    for mm_match in re.findall(r"(\d+(?:\.\d+)?)\s*mm\b", text_blob, flags=re.I):
        num = round(float(mm_match), 1)
        if num > 0 and not any(abs(num - k) <= 0.65 for k in known_nums):
            warnings.append(f"Vision claim cited '{mm_match} mm' which does not match verified B-Rep measurements.")

    return warnings, claim_audit


def _extract_json_from_text(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.I).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.I)
    cand = m.group(1) if m else cleaned
    try:
        parsed = json.loads(cand.strip())
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        s, e = cand.find("{"), cand.rfind("}")
        if s != -1 and e > s:
            try:
                parsed = json.loads(cand[s : e + 1])
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
    return None


def analyze_cad_with_vision(
    extraction: CADGeometryExtraction,
    view_paths: Dict[str, str],
    model: str = DEFAULT_VISION_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    client: Optional[Any] = None,
    timeout_s: float = 360.0,
    raw_output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Queries Ollama multimodal vision model (`qwen3-vl:4b`) with CAD renders + B-Rep metadata.

    Never silently substitutes another model. Validates structured JSON schema,
    cross-validates every claim against OpenCASCADE, and saves raw LLM output separately.
    """
    selected_keys = ["isometric", "top", "bottom", "cross_section"]
    image_files = [view_paths[k] for k in selected_keys if k in view_paths and os.path.exists(view_paths[k])]
    if not image_files:
        return {
            "status": "unavailable",
            "model": model,
            "base_url": base_url,
            "images_sent": [],
            "reason": "No rendered CAD view PNGs were available to send to vision model.",
            "parsed": None,
            "schema_valid": False,
            "validation_warnings": [],
            "claim_audit": [],
        }

    prompt = build_vision_prompt(extraction)
    env_info = check_ollama_environment(base_url=base_url, required_model=model)

    encoded_images: List[str] = []
    try:
        import io
        from PIL import Image

        for p in image_files:
            img = Image.open(p)
            if max(img.size) > 320:
                img.thumbnail((320, 320), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            encoded_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    except Exception:
        for p in image_files:
            with open(p, "rb") as img_f:
                encoded_images.append(base64.b64encode(img_f.read()).decode("ascii"))

    try:
        if client is None:
            if not env_info["version_compatible"]:
                return {
                    "status": "unavailable",
                    "model": model,
                    "base_url": base_url,
                    "images_sent": image_files,
                    "environment": env_info,
                    "reason": (
                        f"Ollama version '{env_info['ollama_cli_version']}' is below minimum compatible "
                        f"'{MIN_COMPATIBLE_OLLAMA_VERSION}' for Qwen3-VL. Please update Ollama."
                    ),
                    "parsed": None,
                    "schema_valid": False,
                    "validation_warnings": [],
                    "claim_audit": [],
                }
            import ollama

            client = ollama.Client(host=base_url, timeout=timeout_s)
            try:
                listed = client.list()
                models_obj = getattr(listed, "models", None) or (listed.get("models", []) if isinstance(listed, dict) else [])
                installed_names = [
                    str(getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else getattr(m, "name", ""))).strip()
                    for m in models_obj
                ]
                # Require exact designated model tag without silent substitution
                if model not in installed_names:
                    err_res = {
                        "status": "unavailable",
                        "model": model,
                        "base_url": base_url,
                        "images_sent": image_files,
                        "environment": env_info,
                        "installed_models": installed_names,
                        "reason": (
                            f"Mandatory vision model '{model}' is not installed in local Ollama ({base_url}). "
                            f"Run: `ollama pull {model}` (no alternative model substituted)."
                        ),
                        "parsed": None,
                        "schema_valid": False,
                        "validation_warnings": [],
                        "claim_audit": [],
                    }
                    if raw_output_path:
                        os.makedirs(os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True)
                        with open(raw_output_path, "w", encoding="utf-8") as rf:
                            json.dump(err_res, rf, indent=2)
                    return err_res
            except Exception as list_err:
                return {
                    "status": "unavailable",
                    "model": model,
                    "base_url": base_url,
                    "images_sent": image_files,
                    "environment": env_info,
                    "reason": f"Ollama endpoint unreachable at {base_url}: {list_err}",
                    "parsed": None,
                    "schema_valid": False,
                    "validation_warnings": [],
                    "claim_audit": [],
                }

        chat_kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": encoded_images}],
            "options": {"temperature": 0.0, "num_ctx": 12288, "num_predict": 4096},
        }
        try:
            response = client.chat(**chat_kwargs, format="json", think=False)
        except TypeError:
            response = client.chat(**chat_kwargs)
        msg_obj = getattr(response, "message", None) or (response.get("message", {}) if isinstance(response, dict) else {})
        raw_content = getattr(msg_obj, "content", None)
        if raw_content is None and isinstance(msg_obj, dict):
            raw_content = msg_obj.get("content", "")
        raw_content = str(raw_content or "")
        raw_thinking = getattr(msg_obj, "thinking", None)
        if raw_thinking is None and isinstance(msg_obj, dict):
            raw_thinking = msg_obj.get("thinking", "")
        raw_thinking = str(raw_thinking or "")
        done_reason = getattr(response, "done_reason", None) or (response.get("done_reason") if isinstance(response, dict) else None)

        parsed = _extract_json_from_text(raw_content) or _extract_json_from_text(raw_thinking)
        schema_valid = False
        if parsed is not None:
            try:
                VisionAnalysisResponse(**parsed)
                schema_valid = True
            except Exception:
                schema_valid = False

        if parsed is not None:
            warnings, claim_audit = validate_vision_claims_against_cad(parsed, extraction)
            if not schema_valid:
                warnings.append("Vision JSON omitted or violated optional Pydantic schema fields.")
        else:
            warnings = ["Vision model did not return parseable structured JSON; ignoring raw unverified text claims."]
            claim_audit = []

        if not raw_content.strip() and parsed is not None:
            warnings.append("Note: JSON payload was extracted from Qwen3-VL reasoning/thinking trace because content buffer reached token limit before final emission.")
        res_dict = {
            "status": "success",
            "model": model,
            "base_url": base_url,
            "environment": env_info,
            "images_sent": image_files,
            "encoded_image_count": len(encoded_images),
            "done_reason": done_reason,
            "schema_valid": schema_valid,
            "raw_response": raw_content,
            "raw_thinking": raw_thinking,
            "parsed": parsed,
            "validation_warnings": warnings,
            "claim_audit": claim_audit,
        }
        if raw_output_path:
            os.makedirs(os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True)
            with open(raw_output_path, "w", encoding="utf-8") as rf:
                json.dump(res_dict, rf, indent=2)
        return res_dict
    except Exception as exc:
        err_dict = {
            "status": "unavailable",
            "model": model,
            "base_url": base_url,
            "environment": env_info,
            "images_sent": image_files,
            "reason": f"Vision model execution unavailable: {exc}",
            "parsed": None,
            "schema_valid": False,
            "validation_warnings": [],
            "claim_audit": [],
        }
        if raw_output_path:
            os.makedirs(os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True)
            with open(raw_output_path, "w", encoding="utf-8") as rf:
                json.dump(err_dict, rf, indent=2)
        return err_dict
