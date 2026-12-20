from __future__ import annotations

import shutil
from pathlib import Path

from spbce.packs.splits import load_or_build_pack_split_manifests
from spbce.schema.canonical import PairedSurveyBehaviorRecord


def _local_tmp_path(name: str) -> Path:
    path = Path("artifacts") / "pytest_tmp" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_pack_survey_splits_build(survey_records) -> None:  # type: ignore[no-untyped-def]
    tmp_path = _local_tmp_path("pack_survey_splits")
    temporal_records = [
        record.model_copy(update={"time_start": f"{2020 + index}-01-01"})
        for index, record in enumerate(survey_records)
    ]
    payloads = load_or_build_pack_split_manifests(
        task_family="survey_prior",
        records=temporal_records,
        strategies=["group_aware", "temporal", "held_out_question_family"],
        output_dir=tmp_path / "survey_splits",
    )
    assert set(payloads) == {"group_aware", "temporal", "held_out_question_family"}
    assert payloads["group_aware"]["resolved_record_ids"]["train"]
    assert payloads["held_out_question_family"]["resolved_record_ids"]["test"]


def test_pack_behavior_splits_build(behavior_fixture) -> None:  # type: ignore[no-untyped-def]
    tmp_path = _local_tmp_path("pack_behavior_splits")
    behavior_records: list[PairedSurveyBehaviorRecord] = []
    for index, record in enumerate(behavior_fixture["behavior_records"]):
        behavior_records.append(
            record.model_copy(
                update={
                    "metadata": {
                        "merchant_category": "cat_a" if index % 2 == 0 else "cat_b",
                        "product_family": "pf_a" if index < 2 else "pf_b",
                    }
                }
            )
        )
    payloads = load_or_build_pack_split_manifests(
        task_family="behavior_outcome",
        records=behavior_records,
        strategies=["temporal", "held_out_category", "held_out_population", "held_out_product_family"],
        output_dir=tmp_path / "behavior_splits",
    )
    assert set(payloads) == {
        "temporal",
        "held_out_category",
        "held_out_population",
        "held_out_product_family",
    }
    assert "resolved_record_ids" in payloads["held_out_category"]
    assert payloads["held_out_product_family"]["resolved_record_ids"]["test"]
