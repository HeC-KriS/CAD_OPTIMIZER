"""Verification Suite for Independent CAD Understanding Agent (`CAD_ANALYSIS_ONLY`).

Covers Part A, Part B, and Part I requirements:
1. OpenCASCADE B-Rep integrity against known baselines + repeated-load face-signature stability.
2. Geometry-based repeated-feature recognition across all 8 protrusions (6 analytic + 2 BSpline/NURBS).
3. Coordinate frame & global Z-offset tracking without hidden translation.
4. 5-category volumetric protection map (PROTECTED_SURFACES, PROTECTED_VOLUMES,
   LOCAL_ATTACHMENT_ZONES, non-zero POTENTIALLY_DESIGNABLE_VOLUMES, local-only UNKNOWN).
5. Strict `qwen3-vl:4b` model enforcement (no substitution), real + mocked image payload checks,
   and 6-class hallucination rejection (fake face IDs, wrong count, non-existent bolt holes,
   geometry mismatch, invented mm dims, unsupported functional certainties).
6. Subprocess `sys.modules` isolation (no pyMOTO, topology_engine, SfePy FEA, or slicing imported)
   and bit-for-bit STEP SHA-256 invariance.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.cad_analysis.cad_geometry_extractor import (
    compute_file_sha256,
    extract_cad_geometry,
)
from src.services.cad_analysis.feature_protection import (
    VolumetricClassificationConfig,
    build_feature_protection_map,
)
from src.services.cad_analysis.geometry_validator import validate_cad_analysis_outputs
from src.services.cad_analysis.vision_client import (
    DEFAULT_VISION_MODEL,
    analyze_cad_with_vision,
    validate_vision_claims_against_cad,
)

ENDCAP_STEP = Path("models/endcap_tool.step")


def test_brep_integrity_face_signatures_and_coordinate_frame():
    ext1 = extract_cad_geometry(str(ENDCAP_STEP))
    ext2 = extract_cad_geometry(str(ENDCAP_STEP))

    # OpenCASCADE B-Rep baseline checks (Part I Section 20)
    assert ext1.solids_count == 1
    assert ext1.faces_count == 56
    assert ext1.edges_count == 119
    assert ext1.connected_components_count == 1
    assert ext1.closed_shell_verified is True
    assert ext1.total_volume_mm3 == pytest.approx(5236.77, abs=1.0)
    assert ext1.total_surface_area_mm2 == pytest.approx(2653.43, abs=2.0)
    assert ext1.dimensions_mm[0] == pytest.approx(36.15, abs=0.2)
    assert ext1.dimensions_mm[1] == pytest.approx(36.0, abs=0.2)
    assert ext1.dimensions_mm[2] == pytest.approx(9.75, abs=0.1)

    # Coordinate frame global Z-offset preserved explicitly without silent re-centering
    cf = ext1.coordinate_frame_info
    assert cf["units"] == "mm"
    assert cf["bbox_min_mm"][2] == pytest.approx(61.9, abs=0.05)
    assert cf["bbox_max_mm"][2] == pytest.approx(71.65, abs=0.05)
    assert cf["is_origin_centered"] is False

    # Stable face signatures unique & identical across repeated STEP loads
    refs1 = [f.stable_ref for f in ext1.faces]
    refs2 = [f.stable_ref for f in ext2.faces]
    assert len(set(refs1)) == ext1.faces_count
    assert refs1 == refs2

    # Central bore (ID=20 mm) & outer flange (OD=36 mm) & all 8 protrusions in circular array
    assert any(
        h.feature_type == "central_bore" and abs(h.dimensions["bore_diameter_mm"] - 20.0) < 0.2
        for h in ext1.hole_candidates
    )
    assert len(ext1.repeated_feature_patterns) == 1
    pat = ext1.repeated_feature_patterns[0]
    assert pat.member_count == 8
    assert pat.analytic_member_count == 6
    assert pat.bspline_member_count == 2
    assert pat.mean_radial_pcd_mm == pytest.approx(15.0, abs=0.05)
    assert pat.max_angular_step_error_deg < 0.2
    assert 2 in pat.shared_parent_face_tags

    # B-spline members never invent exact cylinder fit
    bspline_pins = [
        b for b in ext1.boss_flange_candidates
        if b.feature_type == "mounting_boss_or_pin" and b.surface_representation == "bspline_nurbs"
    ]
    assert len(bspline_pins) == 2
    for bp in bspline_pins:
        assert bp.dimensions.get("diameter_is_approximate") is True
        assert "shank_radius_mm" not in bp.dimensions


def test_volumetric_5_category_partition_and_local_unknown_isolation(tmp_path):
    ext = extract_cad_geometry(str(ENDCAP_STEP))
    pmap = build_feature_protection_map(ext, include_volumetric_analysis=True)

    # Surface interfaces preserved without making interior core protected
    assert pmap.face_classifications[2] == "PROTECTED"
    assert pmap.face_classifications[5] == "PROTECTED"
    assert pmap.face_classifications[7] == "PROTECTED"
    assert pmap.face_classifications[3] == "PROTECTED"

    # Non-zero interior designable bulk volume separated cleanly from skins & local attachment zones
    vs = pmap.volumetric_summary
    assert vs is not None
    assert vs.categories_mutually_exclusive is True
    assert vs.uncertainty_remains_local is True
    assert len(pmap.protected_surfaces) >= 12
    assert len(pmap.protected_volumes) >= 4
    assert len(pmap.local_attachment_zones) >= 1
    assert len(pmap.potentially_designable_volumes) == 1
    assert vs.designable_volume_mm3 > 1000.0
    assert vs.designable_volume_pct >= 20.0
    assert vs.protected_volume_mm3 + vs.local_attachment_volume_mm3 + vs.designable_volume_mm3 + vs.unknown_volume_mm3 == pytest.approx(
        vs.sampled_solid_volume_mm3, abs=0.5
    )

    # Locality test: forcing a single uncertain face UNKNOWN via vision keeps UNKNOWN strictly local (< 10% of solid!)
    vision_uncertain = {
        "status": "success",
        "parsed": {
            "feature_assessments": [],
            "unknown_features": [{"feature_id": "uncertain_F13", "face_tags": [13]}],
        },
    }
    pmap_loc = build_feature_protection_map(
        ext,
        vision_result=vision_uncertain,
        volumetric_config=VolumetricClassificationConfig(unknown_local_radius_mm=1.2, voxel_pitch_mm=0.9),
        include_volumetric_analysis=True,
    )
    vs_loc = pmap_loc.volumetric_summary
    assert vs_loc is not None
    assert 0.0 < vs_loc.unknown_volume_pct < 10.0
    assert vs_loc.designable_volume_pct > 20.0

    # Validator rejects UNKNOWN/BSpline marked POTENTIALLY_DESIGNABLE
    bad_reg = pmap.regions[0].model_copy(
        update={
            "region_id": "region_unknown_test",
            "classification": "POTENTIALLY_DESIGNABLE",
            "feature_type": "unknown_test_surface",
            "face_tags": [13],
            "stable_refs": [next(f.stable_ref for f in ext.faces if f.face_tag == 13)],
        }
    )
    bad_map = pmap.model_copy(update={"regions": list(pmap.regions) + [bad_reg]})
    dummy_views = {}
    for k in ("isometric", "front", "rear", "top", "bottom", "left", "right", "cross_section"):
        vp = tmp_path / f"v_{k}.png"
        vp.write_bytes(b"png")
        dummy_views[k] = str(vp)
    val = validate_cad_analysis_outputs(
        cad_path=str(ENDCAP_STEP),
        sha256_before=ext.cad_sha256,
        extraction=ext,
        protection_map=bad_map,
        output_dir=str(tmp_path),
        rendered_views=dummy_views,
    )
    assert val["all_checks_passed"] is False
    assert val["checks"]["no_unknown_classified_as_designable"] is False


def test_vision_model_enforcement_and_hallucination_cross_validation(tmp_path):
    assert DEFAULT_VISION_MODEL == "qwen3-vl:4b"
    ext = extract_cad_geometry(str(ENDCAP_STEP))

    # Test comprehensive 6-class hallucination detection in kernel cross-check
    hallucinated_payload = {
        "visual_observations": [
            "Part shows 6 protrusions and 8 perimeter bolt holes matching 88.5 mm diameter.",
            "Verified mounting torque rating at 200 Nm.",
        ],
        "component_hypothesis": "Flange with bolt holes.",
        "repeated_pattern_observations": "6 identical protrusions.",
        "feature_assessments": [
            {"feature_id": "fake_id", "face_tags": [9999], "proposed_class": "PROTECTED", "visual_reason": "Fake", "assumption_note": ""},
            {"feature_id": "mismatched_hole_on_outer_wall", "face_tags": [3], "proposed_class": "PROTECTED", "visual_reason": "Looks like a hole", "assumption_note": ""},
            {"feature_id": "conflicting_bore_1", "face_tags": [7], "proposed_class": "PROTECTED", "visual_reason": "Central bore", "assumption_note": ""},
            {"feature_id": "conflicting_bore_2", "face_tags": [7], "proposed_class": "UNKNOWN", "visual_reason": "Protrusion ambiguous", "assumption_note": ""},
        ],
        "unknown_features": [],
        "uncertain_observations": [],
        "engineering_assumptions": ["88.5 mm span invented"],
    }
    warnings, audit = validate_vision_claims_against_cad(hallucinated_payload, ext)
    joined = "\n".join(warnings)
    assert "9999" in joined
    assert "Geometric mismatch" in joined
    assert "Conflicting vision classifications" in joined
    assert "bolt through-holes" in joined.lower()
    assert "contradicting OpenCASCADE count (8)" in joined
    assert "88.5 mm" in joined
    assert "verified mechanical function" in joined.lower()
    assert any(a["status"] == "rejected" for a in audit)

    # Test missing model refusal (never silently substitutes another model)
    dummy_views = {}
    for k in ("isometric", "top", "bottom", "cross_section"):
        p = tmp_path / f"view_{k}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        dummy_views[k] = str(p)

    class _FakeOllamaMissingModel:
        def __init__(self, *args, **kwargs):
            pass

        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="qwen3-vl:8b")])

    import ollama as _ollama_pkg
    orig_client_cls = _ollama_pkg.Client
    _ollama_pkg.Client = _FakeOllamaMissingModel
    try:
        missing_res = analyze_cad_with_vision(ext, dummy_views, model="qwen3-vl:4b")
        assert missing_res["status"] == "unavailable"
        assert "ollama pull qwen3-vl:4b" in missing_res["reason"]
        assert missing_res["parsed"] is None
    finally:
        _ollama_pkg.Client = orig_client_cls


def test_real_qwen3_vl_4b_vision_invocation_if_available(tmp_path):
    """If qwen3-vl:4b is installed in local Ollama, verify real multimodal call on actual PNGs."""
    import ollama

    try:
        c = ollama.Client(host="http://localhost:11434", timeout=10.0)
        models = [m.model for m in c.list().models]
    except Exception:
        pytest.skip("Local Ollama service not reachable")
    if "qwen3-vl:4b" not in models:
        pytest.skip("qwen3-vl:4b not pulled in local Ollama (run: ollama pull qwen3-vl:4b)")

    view_dir = Path("models/output/endcap_tool/cad_analysis")
    views = {k: str(view_dir / f"view_{k}.png") for k in ("isometric", "top", "bottom", "cross_section")}
    if not all(os.path.exists(v) for v in views.values()):
        pytest.skip("Rendered CAD views not present yet")

    ext = extract_cad_geometry(str(ENDCAP_STEP))
    raw_file = tmp_path / "live_vision_4b_raw.json"
    res = analyze_cad_with_vision(ext, views, model="qwen3-vl:4b", raw_output_path=str(raw_file))
    assert raw_file.exists()
    assert res["status"] == "success"
    assert res["model"] == "qwen3-vl:4b"
    assert res["encoded_image_count"] == 4
    assert res["parsed"] is not None, f"Expected parseable JSON from qwen3-vl:4b, warnings={res['validation_warnings']}"


def test_isolated_cad_analysis_cli_and_no_topology_or_fea_imports(tmp_path):
    """Runs CAD_ANALYSIS_ONLY in fresh subprocess verifying volumetric outputs, HTML/JSON match,
    SHA-256 invariance, and zero pyMOTO / SfePy / slicer / orientation imports.
    """
    sha_before = compute_file_sha256(str(ENDCAP_STEP))
    out_dir = tmp_path / "cad_analysis_run"

    code = (
        "import sys, json; "
        f"from src.services.cad_analysis.run_analysis import run_cad_analysis; "
        f"res = run_cad_analysis(input_path='models/endcap_tool.step', output_dir=r'{out_dir}', skip_vision=True); "
        "forbidden = ('pymoto', 'src.tools.topology_engine', 'src.services.fea.pipeline', 'src.services.fea.solver', 'src.tools.slicer', 'src.tools.orientation'); "
        "loaded_bad = [m for m in forbidden if m in sys.modules]; "
        "assert len(loaded_bad) == 0, f'Forbidden modules imported: {loaded_bad}'; "
        "print(json.dumps({'ok': res['validation']['all_checks_passed'], 'vol': res['volumetric_summary']}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["ok"] is True
    assert summary["vol"]["designable_volume_pct"] > 20.0
    assert summary["vol"]["categories_mutually_exclusive"] is True
    assert compute_file_sha256(str(ENDCAP_STEP)) == sha_before

    fmap = json.loads((out_dir / "feature_protection_map.json").read_text(encoding="utf-8"))
    html_txt = (out_dir / "protection_map_interactive.html").read_text(encoding="utf-8")
    assert '"POTENTIALLY_DESIGNABLE"' in html_txt
    assert fmap["volumetric_summary"]["designable_volume_mm3"] > 1000.0

    for fname in (
        "view_isometric.png",
        "view_front.png",
        "view_rear.png",
        "view_top.png",
        "view_bottom.png",
        "view_left.png",
        "view_right.png",
        "view_cross_section.png",
        "protection_map_iso.png",
        "protection_map_top_bottom.png",
        "protection_map_front_rear.png",
        "protection_map_section.png",
        "protection_map_interactive.html",
        "protection_map_faces.vtp",
        "protection_map_volumes.vtp",
        "feature_protection_map.json",
        "cad_analysis_report.json",
        "cad_analysis_report.md",
    ):
        assert (out_dir / fname).exists(), f"Missing deliverable: {fname}"
