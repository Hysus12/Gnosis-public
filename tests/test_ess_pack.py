from __future__ import annotations

import pytest

import shutil
from pathlib import Path

import pandas as pd

from spbce.packs import load_pack_config, load_pack_registry
from spbce.packs.splits import load_or_build_pack_split_manifests
from spbce.preprocessing.ess import (
    EssSourceConfig,
    build_ess_records_from_frame,
    prepare_ess_frame,
)
from spbce.utils.io import read_json, read_jsonl


def _local_tmp_path(name: str) -> Path:
    path = Path("artifacts") / "pytest_tmp" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ess_config() -> EssSourceConfig:
    return EssSourceConfig.from_yaml("configs/data/ess.yaml")


def _synthetic_ess_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    countries = ["Austria", "Belgium", "Sweden"]
    waves = [("10", "2020-10-05"), ("11", "2022-10-05"), ("12", "2024-10-05")]
    education_values = [
        "ES-ISCED II, lower secondary",
        "ES-ISCED IIIa, upper tier upper secondary",
        "ES-ISCED V1, lower tertiary education, BA level",
    ]
    genders = ["Male", "Female"]
    ages = [28, 43, 61]
    for country_index, country in enumerate(countries):
        for wave_index, (wave, date_value) in enumerate(waves):
            for group_index, (gender, age, education) in enumerate(
                zip(genders * 2, ages, education_values, strict=False)
            ):
                for respondent_index in range(60):
                    rows.append(
                        {
                            "cntry": country,
                            "essround": wave,
                            "inwds": date_value,
                            "gndr": gender,
                            "agea": age,
                            "eisced": education,
                            "anweight": 1.0,
                            "ppltrst": (respondent_index + country_index + wave_index) % 11,
                            "pplfair": (respondent_index + group_index) % 11,
                            "pplhlp": (respondent_index + 2 * wave_index) % 11,
                            "lrscale": (respondent_index + country_index + group_index) % 11,
                        }
                    )
    return pd.DataFrame(rows)


def test_ess_pack_config_and_registry_load() -> None:
    pack = load_pack_config("configs/packs/ess.yaml")
    registry = load_pack_registry("configs/packs/registry.yaml")

    assert pack.pack_id == "Gno-2.5-ESS"
    assert pack.task_family == "survey_prior"
    assert pack.task_type == "opinion_distribution_prediction"
    assert "leave_one_country_out" in pack.split_strategies
    assert pack.raw_payload["default_status"] == "research_only"
    assert pack.raw_payload["family"] == "ESS"
    assert "Gno-2.5-ESS" in {entry.pack_id for entry in registry}


def test_ess_ingestion_builds_canonical_records() -> None:
    frame = pd.DataFrame(
        [
            {
                "cntry": "Austria",
                "essround": "10",
                "inwds": "2020-09-15",
                "gndr": "Female",
                "agea": 31,
                "eisced": "ES-ISCED IIIa, upper tier upper secondary",
                "anweight": 1.0,
                "ppltrst": 8,
                "pplfair": 7,
                "pplhlp": 6,
                "lrscale": 4,
            },
            {
                "cntry": "Belgium",
                "essround": "10",
                "inwds": "2020-09-15",
                "gndr": "Male",
                "agea": 47,
                "eisced": "Other",
                "anweight": 1.0,
                "ppltrst": 77,
                "pplfair": 88,
                "pplhlp": 99,
                "lrscale": 11,
            },
        ]
    )

    prepared = prepare_ess_frame(frame)
    assert prepared["survey_wave"].tolist() == ["10", "10"]
    assert prepared["survey_year"].tolist() == ["2020", "2020"]
    assert prepared["gender"].tolist() == ["female", "male"]
    assert prepared["education"].tolist() == ["upper_secondary", None]
    assert prepared["ppltrst"].tolist() == ["8", None]
    assert prepared["lrscale"].tolist() == ["4", None]

    records = build_ess_records_from_frame(_synthetic_ess_frame(), config=_ess_config())
    assert records
    assert {record.question_family for record in records} == {"trust", "fairness", "helpfulness", "ideology"}
    assert all(record.survey_family == "ESS" for record in records)
    assert all(record.source_language == "not_available_in_selected_release" for record in records)
    assert all(record.options == [str(value) for value in range(11)] for record in records)


def test_ess_split_construction_supports_pack_strategies() -> None:
    tmp_path = _local_tmp_path("ess_pack_splits")
    records = build_ess_records_from_frame(_synthetic_ess_frame(), config=_ess_config())

    payloads = load_or_build_pack_split_manifests(
        task_family="survey_prior",
        records=records,
        strategies=[
            "group_aware",
            "temporal",
            "held_out_question_family",
            "held_out_population",
            "leave_one_country_out",
        ],
        output_dir=tmp_path / "splits",
    )

    assert set(payloads) == {
        "group_aware",
        "temporal",
        "held_out_question_family",
        "held_out_population",
        "leave_one_country_out",
    }
    assert (
        payloads["temporal"]["resolved_record_ids"]["validation"]
        or payloads["temporal"]["resolved_record_ids"]["test"]
    )
    assert payloads["held_out_question_family"]["resolved_record_ids"]["test"]
    assert payloads["held_out_population"]["resolved_record_ids"]["test"]
    assert payloads["leave_one_country_out"]["resolved_record_ids"]["test"]


@pytest.mark.external_data
def test_ess_benchmark_reports_are_present_and_consistent() -> None:
    records = read_jsonl("data/interim/ess_survey_records.jsonl")
    summary = read_json("reports/packs/ess/benchmark_summary.json")
    selection = read_json("reports/packs/ess/best_model_selection.json")
    markdown = Path("reports/packs/ess/benchmark_summary.md").read_text(encoding="utf-8")

    assert len(records) == 1923
    assert summary["pack_id"] == "Gno-2.5-ESS"
    assert selection["research_best"]["variant_id"] == "embedding_catboost_calibrated"
    assert selection["shippable_best"]["variant_id"] == "simple_supervised"
    assert summary["candidate_summary"][0]["variant_id"] == "embedding_catboost_calibrated"
    assert "leave_one_country_out" in markdown
