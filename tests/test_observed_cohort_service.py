from __future__ import annotations

import pandas as pd
import pytest

from spbce.ui.observed_cohort_service import (
    build_cohort,
    build_evidence_rows,
    compute_top_differences,
    compute_weighted_baseline_distribution,
    compute_weighted_cohort_distribution,
    get_dimension_values,
    get_supported_dimensions,
    load_pack_analytics_frame,
    pack_summary,
    sample_warning_level,
)


def _synthetic_frame() -> pd.DataFrame:
    rows = []
    base_payload = {
        "pack_id": "Gno-2.5-GSS",
        "survey_family": "GSS",
        "survey_wave": "2020",
        "survey_year": "2020",
        "country": "United States",
        "research_only": False,
        "is_supported_dimension": True,
        "supported_dimensions": ("survey_year", "age_band", "gender", "education"),
        "dimension_supported_survey_year": True,
        "dimension_supported_survey_wave": False,
        "dimension_supported_country": False,
        "dimension_supported_age_band": True,
        "dimension_supported_gender": True,
        "dimension_supported_education": True,
    }
    for index in range(30):
        respondent_id = f"d_{index}"
        rows.append(
            {
                **base_payload,
                "respondent_id": respondent_id,
                "question_key": "partyid",
                "question_family": "partyid",
                "canonical_question_label": "partyid",
                "original_question_text": "Party identification",
                "option_value": "Democrat",
                "canonical_option_label": "Democrat",
                "original_option_label": "Democrat",
                "answer_bucket": "Democrat",
                "option_rank": 0,
                "raw_weight": 2.0,
                "age_band": "30-44",
                "gender": "female",
                "education": "college",
            }
        )
        rows.append(
            {
                **base_payload,
                "respondent_id": respondent_id,
                "question_key": "ideology",
                "question_family": "ideology",
                "canonical_question_label": "ideology",
                "original_question_text": "Ideology",
                "option_value": "liberal",
                "canonical_option_label": "liberal",
                "original_option_label": "liberal",
                "answer_bucket": "liberal",
                "option_rank": 0,
                "raw_weight": 2.0,
                "age_band": "30-44",
                "gender": "female",
                "education": "college",
            }
        )
    for index in range(15):
        respondent_id = f"r_{index}"
        rows.append(
            {
                **base_payload,
                "respondent_id": respondent_id,
                "question_key": "partyid",
                "question_family": "partyid",
                "canonical_question_label": "partyid",
                "original_question_text": "Party identification",
                "option_value": "Republican",
                "canonical_option_label": "Republican",
                "original_option_label": "Republican",
                "answer_bucket": "Republican",
                "option_rank": 1,
                "raw_weight": 1.0,
                "age_band": "45-59",
                "gender": "male",
                "education": "high_school",
            }
        )
        rows.append(
            {
                **base_payload,
                "respondent_id": respondent_id,
                "question_key": "ideology",
                "question_family": "ideology",
                "canonical_question_label": "ideology",
                "original_question_text": "Ideology",
                "option_value": "conservative",
                "canonical_option_label": "conservative",
                "original_option_label": "conservative",
                "answer_bucket": "conservative",
                "option_rank": 1,
                "raw_weight": 1.0,
                "age_band": "45-59",
                "gender": "male",
                "education": "high_school",
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("pack_id", ["Gno-2.5-GSS", "Gno-2.5-ANES", "Gno-2.5-ESS"])
@pytest.mark.external_data
def test_pack_analytics_frame_loads(pack_id: str) -> None:
    frame = load_pack_analytics_frame(pack_id)

    assert not frame.empty
    assert {
        "pack_id",
        "survey_family",
        "survey_wave",
        "country",
        "respondent_id",
        "question_key",
        "question_family",
        "canonical_question_label",
        "original_question_text",
        "option_value",
        "canonical_option_label",
        "original_option_label",
        "answer_bucket",
        "raw_weight",
        "research_only",
        "is_supported_dimension",
    }.issubset(frame.columns)
    assert set(frame["pack_id"]) == {pack_id}


@pytest.mark.external_data
def test_supported_dimension_whitelist_and_ess_status() -> None:
    gss_dimensions = {item["key"] for item in get_supported_dimensions("Gno-2.5-GSS")}
    ess_dimensions = {item["key"] for item in get_supported_dimensions("Gno-2.5-ESS")}
    ess_summary = pack_summary("Gno-2.5-ESS")

    assert gss_dimensions == {"survey_year", "age_band", "gender", "education"}
    assert ess_dimensions == {"survey_wave", "survey_year", "country", "age_band", "gender", "education"}
    assert bool(ess_summary["research_only"]) is True


def test_cohort_filter_and_weighted_distributions_are_correct() -> None:
    frame = _synthetic_frame()
    cohort = build_cohort(frame, "partyid", "Democrat")
    baseline = compute_weighted_baseline_distribution(frame, "ideology")
    cohort_distribution = compute_weighted_cohort_distribution(frame, cohort["respondent_id"], "ideology")

    assert cohort["respondent_id"].nunique() == 30
    assert baseline["raw_n"] == 45
    assert baseline["top_option"] == "liberal"
    assert [round(entry["probability"], 4) for entry in baseline["distribution"]] == [0.8, 0.2]
    assert cohort_distribution["raw_n"] == 30
    assert [round(entry["probability"], 4) for entry in cohort_distribution["distribution"]] == [1.0, 0.0]


def test_sample_warning_thresholds_are_enforced() -> None:
    assert sample_warning_level(19) == "too_small"
    assert sample_warning_level(20) == "directional_only"
    assert sample_warning_level(49) == "directional_only"
    assert sample_warning_level(50) == "interpret_with_caution"
    assert sample_warning_level(99) == "interpret_with_caution"
    assert sample_warning_level(100) == "ok"


@pytest.mark.external_data
def test_unsupported_dimensions_cannot_be_queried() -> None:
    with pytest.raises(ValueError, match="Unsupported dimension"):
        get_dimension_values("Gno-2.5-GSS", "country")


def test_within_pack_only_guardrail_is_enforced() -> None:
    frame = _synthetic_frame()
    mixed = pd.concat(
        [
            frame,
            frame.assign(pack_id="Gno-2.5-ANES", survey_family="ANES", respondent_id=lambda item: item["respondent_id"] + "_a"),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="within-pack only"):
        compute_top_differences(
            mixed,
            pack_id="Gno-2.5-GSS",
            question_family="partyid",
            answer_bucket="Democrat",
        )


def test_build_evidence_rows_returns_downstream_question_details() -> None:
    frame = _synthetic_frame()
    evidence_rows = build_evidence_rows(
        frame,
        pack_id="Gno-2.5-GSS",
        question_family="partyid",
        answer_bucket="Democrat",
    )

    assert len(evidence_rows) == 1
    assert evidence_rows[0]["question_family"] == "ideology"
    assert evidence_rows[0]["original_options"] == ["liberal", "conservative"]
