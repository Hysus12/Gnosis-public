from __future__ import annotations

import pytest

import shutil
from pathlib import Path

import pandas as pd

from spbce.packs import load_pack_config, load_pack_registry
from spbce.packs.splits import load_or_build_pack_split_manifests
from spbce.preprocessing.anes import build_anes_records_from_frame, prepare_anes_frame
from spbce.preprocessing.tabular_survey import TabularSurveySourceConfig
from spbce.utils.io import read_json, read_jsonl


def _local_tmp_path(name: str) -> Path:
    path = Path("artifacts") / "pytest_tmp" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _anes_config() -> TabularSurveySourceConfig:
    return TabularSurveySourceConfig.from_yaml("configs/data/anes.yaml")


def _synthetic_anes_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    populations = [
        ("25 - 34", "1. Male", "2. High school (12 grades or fewer, incl. non-college; 2020: high school credential or equivalent)"),
        ("25 - 34", "2. Female", "4. College or advanced degree (no cases 1948)"),
        ("45 - 54", "1. Male", "3. Some college (13 grades or more but no degree; 2020: some college, no bachelor's degree)"),
        ("45 - 54", "2. Female", "4. College or advanced degree (no cases 1948)"),
    ]
    year_offsets = {"2012.0": 0, "2016.0": 1, "2020.0": 2}
    for year, year_offset in year_offsets.items():
        for population_index, (age_band, gender, education) in enumerate(populations):
            for respondent_index in range(80):
                leaning = (respondent_index + population_index + year_offset) % 4
                partyid = [
                    "1. Strong Democrat",
                    "2. Weak Democrat",
                    "5. Independent - Republican",
                    "7. Strong Republican",
                ][leaning]
                ideology = [
                    "2. Liberal",
                    "3. Slightly liberal",
                    "5. Slightly conservative",
                    "6. Conservative",
                ][(respondent_index + year_offset) % 4]
                trust = [
                    "1. Just about always",
                    "2. Most of the time",
                    "3. Only some of the time",
                    "4. Never",
                ][(respondent_index + population_index) % 4]
                rows.append(
                    {
                        "VCF0004": year,
                        "VCF0009z": 1.0,
                        "VCF0018a": "1. English",
                        "VCF0102": age_band,
                        "VCF0104": gender,
                        "VCF0110": education,
                        "VCF0301": partyid,
                        "VCF0803": ideology,
                        "VCF0606": trust,
                    }
                )
    return pd.DataFrame(rows)


def test_anes_pack_config_and_registry_load() -> None:
    pack = load_pack_config("configs/packs/anes.yaml")
    registry = load_pack_registry("configs/packs/registry.yaml")

    assert pack.pack_id == "Gno-2.5-ANES"
    assert pack.task_family == "survey_prior"
    assert pack.task_type == "opinion_distribution_prediction"
    assert set(pack.split_strategies) == {
        "group_aware",
        "temporal",
        "held_out_question_family",
        "held_out_population",
    }
    assert any(variant.variant_id == "embedding_catboost_calibrated" for variant in pack.enabled_variants)
    assert "Gno-2.5-ANES" in {entry.pack_id for entry in registry}


def test_anes_ingestion_builds_canonical_records() -> None:
    frame = pd.DataFrame(
        [
            {
                "VCF0004": "2020.0",
                "VCF0018a": "1. English",
                "VCF0102": "25 - 34",
                "VCF0104": "1. Male",
                "VCF0110": "2. High school (12 grades or fewer, incl. non-college; 2020: high school credential or equivalent)",
                "VCF0301": "1. Strong Democrat",
                "VCF0606": "2. Most of the time",
                "VCF0803": "3. Slightly liberal",
            },
            {
                "VCF0004": "2020.0",
                "VCF0018a": "2. Spanish",
                "VCF0102": "45 - 54",
                "VCF0104": "2. Female",
                "VCF0110": "4. College or advanced degree (no cases 1948)",
                "VCF0301": "7. Strong Republican",
                "VCF0606": "4. Never",
                "VCF0803": "6. Conservative",
            },
        ]
    )

    prepared = prepare_anes_frame(frame)
    assert prepared["VCF0004"].tolist() == ["2020"]
    assert prepared["VCF0018a"].tolist() == ["en"]
    assert prepared["VCF0102"].tolist() == ["25-34"]
    assert prepared["VCF0104"].tolist() == ["male"]
    assert prepared["VCF0301"].tolist() == ["Strong Democrat"]
    assert prepared["VCF0606"].tolist() == ["Most of the time"]

    records = build_anes_records_from_frame(_synthetic_anes_frame(), config=_anes_config())
    assert records
    assert {record.question_family for record in records} == {"partyid", "ideology", "trust_gov"}
    assert all(record.survey_family == "ANES" for record in records)
    assert all(record.survey_wave in {"2012", "2016", "2020"} for record in records)
    assert all(record.time_start in {"2012-01-01", "2016-01-01", "2020-01-01"} for record in records)
    assert all(record.population_signature_text.startswith("country=United States|") for record in records)


def test_anes_split_construction_supports_all_pack_strategies() -> None:
    tmp_path = _local_tmp_path("anes_pack_splits")
    records = build_anes_records_from_frame(_synthetic_anes_frame(), config=_anes_config())

    payloads = load_or_build_pack_split_manifests(
        task_family="survey_prior",
        records=records,
        strategies=["group_aware", "temporal", "held_out_question_family", "held_out_population"],
        output_dir=tmp_path / "splits",
    )

    assert set(payloads) == {
        "group_aware",
        "temporal",
        "held_out_question_family",
        "held_out_population",
    }
    assert (
        payloads["temporal"]["resolved_record_ids"]["validation"]
        or payloads["temporal"]["resolved_record_ids"]["test"]
    )
    assert payloads["held_out_question_family"]["resolved_record_ids"]["test"]
    assert payloads["held_out_population"]["resolved_record_ids"]["test"]


@pytest.mark.external_data
def test_anes_benchmark_reports_are_present_and_consistent() -> None:
    records = read_jsonl("data/interim/anes_survey_records.jsonl")
    summary = read_json("reports/packs/anes/benchmark_summary.json")
    selection = read_json("reports/packs/anes/best_model_selection.json")
    markdown = Path("reports/packs/anes/benchmark_summary.md").read_text(encoding="utf-8")

    assert len(records) == 510
    assert summary["pack_id"] == "Gno-2.5-ANES"
    assert selection["research_best"]["variant_id"] == "embedding_catboost_calibrated"
    assert selection["shippable_best"]["variant_id"] == "embedding_catboost_hashing"
    assert summary["candidate_summary"][0]["variant_id"] == "embedding_catboost_calibrated"
    assert "held_out_question_family" in markdown
