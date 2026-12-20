from __future__ import annotations

import pytest

from spbce.ui.questionnaire_summary_service import (
    build_questionnaire_summary,
    get_question_detail,
    list_pack_scenarios,
    list_supported_packs,
)


def test_list_supported_packs_returns_three_runnable_packs() -> None:
    packs = list_supported_packs()
    pack_ids = {pack["pack_id"] for pack in packs}

    assert pack_ids == {"Gno-2.5-GSS", "Gno-2.5-ANES", "Gno-2.5-ESS"}


@pytest.mark.external_data
def test_each_pack_exposes_ten_demo_scenarios() -> None:
    for pack_id in ("Gno-2.5-GSS", "Gno-2.5-ANES", "Gno-2.5-ESS"):
        scenarios = list_pack_scenarios(pack_id)

        assert len(scenarios) == 10
        assert len({scenario["scenario_id"] for scenario in scenarios}) == 10
        assert all(scenario["pack_id"] == pack_id for scenario in scenarios)
        assert all(int(scenario["question_family_count"]) >= 3 for scenario in scenarios)
        assert all(int(scenario["raw_n"]) > 0 for scenario in scenarios)


@pytest.mark.external_data
def test_scenarios_prefer_latest_available_waves() -> None:
    latest_expected = {
        "Gno-2.5-GSS": "2024",
        "Gno-2.5-ANES": "2024",
        "Gno-2.5-ESS": "11",
    }

    for pack_id, expected_wave in latest_expected.items():
        scenarios = list_pack_scenarios(pack_id)
        assert scenarios[0]["survey_wave"] == expected_wave


@pytest.mark.external_data
def test_questionnaire_summary_builds_for_first_scenario_of_each_pack() -> None:
    for pack_id in ("Gno-2.5-GSS", "Gno-2.5-ANES", "Gno-2.5-ESS"):
        scenario_id = list_pack_scenarios(pack_id)[0]["scenario_id"]
        summary = build_questionnaire_summary(pack_id, scenario_id)

        assert summary["pack_id"] == pack_id
        assert summary["scenario_id"] == scenario_id
        assert summary["question_count"] >= 3
        assert summary["supported_question_count"] == summary["has_observed_comparison_count"]
        assert summary["mean_js"] >= 0.0
        assert summary["questions"]
        assert all(question["chart_type"] == "bar" for question in summary["questions"])


@pytest.mark.external_data
def test_question_detail_matches_summary_question() -> None:
    pack_id = "Gno-2.5-GSS"
    scenario_id = list_pack_scenarios(pack_id)[0]["scenario_id"]
    summary = build_questionnaire_summary(pack_id, scenario_id)
    first_question = summary["questions"][0]
    detail = get_question_detail(pack_id, scenario_id, str(first_question["record_id"]))

    assert detail["record_id"] == first_question["record_id"]
    assert detail["question_text"] == first_question["question_text"]
    assert len(detail["option_rows"]) == len(detail["options"])
    assert detail["divergence"] >= 0.0


@pytest.mark.external_data
def test_pack_scenarios_are_present_and_research_only_retained() -> None:
    ess_scenarios = list_pack_scenarios("Gno-2.5-ESS")
    ess_summary = build_questionnaire_summary("Gno-2.5-ESS", ess_scenarios[0]["scenario_id"])

    assert ess_scenarios
    assert ess_summary["research_only"] is True
