from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from spbce.baselines.direct_probability_llm import DirectProbabilityLlmBaseline
from spbce.inference.comparison import compare_project_to_reference
from spbce.inference.mvp import MvpInferenceEngine
from spbce.operator.deliverables import assess_delivery_readiness
from spbce.operator.workflow import build_project_input_from_operator_form
from spbce.schema.project import ProjectInput


def _stub_distribution(request, few_shot=False):  # type: ignore[no-untyped-def]
    del few_shot
    question = request.question_text.lower()
    population = request.population_text.lower()
    if "sharing client or internal calls" in question and "small agency founders" in population:
        raise RuntimeError("OpenAI-compatible request timed out")

    option_count = len(request.options)
    if "team monthly" in question and "small agency founders" in population:
        base = [0.18, 0.34, 0.28, 0.20][:option_count]
    elif "pro monthly" in question and "startup ops leads" in population:
        base = [0.46, 0.30, 0.16, 0.08][:option_count]
    elif "startup ops leads" in population:
        base = [0.38, 0.31, 0.19, 0.12][:option_count]
    else:
        base = [0.27, 0.33, 0.24, 0.16][:option_count]
    total = float(sum(base))
    distribution = [value / total for value in base]
    return {
        "distribution": distribution,
        "scorable": True,
        "json_compliance_rate": 1.0,
        "invalid_output_rate": 0.0,
        "parser_failure_rate": 0.0,
        "final_text_present_rate": 1.0,
        "total_input_tokens": 120,
        "total_output_tokens": 35,
        "estimated_api_cost_usd": 0.0012,
        "request_latencies_ms": [120.0],
    }


def test_project_schema_enforces_question_bounds() -> None:
    with pytest.raises(ValueError):
        ProjectInput.model_validate(
            {
                "project_id": "bad_project",
                "product_name": "Example",
                "product_brief": "Too few questions",
                "target_segments": [
                    {
                        "segment_id": "s1",
                        "segment_name": "Segment 1",
                        "demographic_description": "Adults",
                    }
                ],
                "survey_questions": [
                    {
                        "question_id": "q1",
                        "question_text": "Would you buy it?",
                        "question_type": "single_choice",
                        "options": ["Yes", "No"],
                    }
                ],
            }
        )


def test_run_project_exports_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        DirectProbabilityLlmBaseline,
        "sample_distribution",
        _stub_distribution,
    )
    monkeypatch.setattr(MvpInferenceEngine, "_deepseek_provider_available", lambda self: True)
    engine = MvpInferenceEngine()
    input_path = Path("configs/pilot_mvp_sample.yaml")
    output_dir = Path("data/processed/test_pilot_output")
    if output_dir.exists():
        shutil.rmtree(output_dir)

    run_result = engine.run_project_file(
        input_path=input_path,
        output_dir=output_dir,
        synthetic_respondent_count=120,
    )

    assert run_result.project_output.fallback_summary.fallback_count > 0
    assert len(run_result.synthetic_respondents) == 120
    assert (output_dir / "project_result.json").exists()
    assert (output_dir / "synthetic_respondents.csv").exists()
    assert (output_dir / "executive_summary.md").exists()
    assert (output_dir / "internal" / "diagnostics.json").exists()
    assert (output_dir / "client" / "client_summary.md").exists()
    assert (output_dir / "client" / "questionnaire_summary.md").exists()
    assert (output_dir / "client" / "questionnaire_summary.html").exists()
    assert (output_dir / "client" / "client_results.csv").exists()

    project_result = json.loads((output_dir / "project_result.json").read_text(encoding="utf-8"))
    assert project_result["project_id"] == "pilot_nimbusnotes_q1"
    assert project_result["model_route_used"] == "agent_direct -> heuristic fallback"
    assert "Most promising segment" in project_result["executive_summary"]
    questionnaire_summary = (output_dir / "client" / "questionnaire_summary.md").read_text(encoding="utf-8")
    assert "Questionnaire Summary" in questionnaire_summary
    assert "How To Read This" in questionnaire_summary
    questionnaire_html = (output_dir / "client" / "questionnaire_summary.html").read_text(encoding="utf-8")
    assert "<html" in questionnaire_html
    assert "Questionnaire Summary" in questionnaire_html
    assert "Product Context" in questionnaire_html
    assert "NimbusNotes is an AI meeting assistant" in questionnaire_html
    assert "Pro monthly" in questionnaire_html


def test_run_project_populates_question_level_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        DirectProbabilityLlmBaseline,
        "sample_distribution",
        _stub_distribution,
    )
    monkeypatch.setattr(MvpInferenceEngine, "_deepseek_provider_available", lambda self: True)
    engine = MvpInferenceEngine()
    project = engine.load_project_input("configs/pilot_mvp_sample.yaml")

    run_result = engine.run_project(project)

    assert run_result.project_output.diagnostics.question_level_results
    assert run_result.project_output.recommendations
    assert run_result.project_output.diagnostics.generator_notes


def test_compare_project_to_reference_smoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        DirectProbabilityLlmBaseline,
        "sample_distribution",
        _stub_distribution,
    )
    monkeypatch.setattr(MvpInferenceEngine, "_deepseek_provider_available", lambda self: True)
    engine = MvpInferenceEngine()
    project = engine.load_project_input(
        "configs/samples/sample_en_pew_policy_topline.yaml"
    )
    run_result = engine.run_project(project)
    reference_payload = json.loads(
        Path(
            "data/reference_results/sample_en_pew_policy_topline_reference.json"
        ).read_text(encoding="utf-8")
    )

    comparison_report = compare_project_to_reference(
        project=project,
        project_output=run_result.project_output,
        reference_payload=reference_payload,
    )

    assert comparison_report["summary"]["matched_question_count"] > 0
    assert comparison_report["question_comparisons"]


def test_operator_form_builder_smoke() -> None:
    project = build_project_input_from_operator_form(
        client_name="Acme",
        project_name="Pricing exploration",
        product_name="NimbusNotes",
        product_brief="AI meeting notes for small teams.",
        category="productivity software",
        category_hints="saas, note taking",
        questions=[
            {
                "question_id": f"q{i}",
                "question_text": f"Question {i}",
                "question_type": "single_choice",
                "options": "Yes, Maybe, No",
                "tags": "demo",
                "theme": "adoption",
                "scoring_direction": "positive_high",
                "decision_weight": 1.0,
            }
            for i in range(1, 8)
        ],
        segments=[
            {
                "segment_id": "s1",
                "segment_name": "Ops leads",
                "demographic_description": "Operations leads at startups",
                "psychographic_description": "Care about workflow speed",
                "behavioral_description": "Already use automation tools",
                "estimated_weight": 0.6,
                "region": "United States",
                "ideology": "",
            },
            {
                "segment_id": "s2",
                "segment_name": "Agency founders",
                "demographic_description": "Small agency owners",
                "psychographic_description": "",
                "behavioral_description": "Budget sensitive",
                "estimated_weight": 0.4,
                "region": "United States",
                "ideology": "",
            },
        ],
        variants=[],
        synthetic_respondent_count=200,
        random_seed=42,
        latent_profile_strength=0.85,
        max_retry_attempts=1,
        fallback_min_confidence=None,
        operator_notes="internal note",
    )

    assert project.client_name == "Acme"
    assert project.project_name == "Pricing exploration"
    assert len(project.survey_questions) == 7
    assert project.target_segments[0].population_struct.region == "United States"


def test_delivery_readiness_flags_review_on_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        DirectProbabilityLlmBaseline,
        "sample_distribution",
        _stub_distribution,
    )
    monkeypatch.setattr(MvpInferenceEngine, "_deepseek_provider_available", lambda self: True)
    engine = MvpInferenceEngine()
    project = engine.load_project_input("configs/pilot_mvp_sample.yaml")
    run_result = engine.run_project(project)

    readiness = assess_delivery_readiness(run_result.project_output)

    assert readiness["status"] == "not_recommended"
