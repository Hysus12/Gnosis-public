from __future__ import annotations

from spbce.data.audits import audit_split_manifest
from spbce.data.splits import (
    build_group_aware_split,
    build_held_out_question_family_split,
    build_leave_one_language_out_split,
    build_leave_one_country_out_family,
    build_leave_one_survey_out_split,
    build_leave_one_wave_out_split,
    build_temporal_split,
    resolve_record_ids_for_split,
)
from spbce.schema.canonical import SurveyRecord


def test_group_split_has_no_group_leakage(survey_records: list[SurveyRecord]) -> None:
    manifest = build_group_aware_split(survey_records, random_state=7)
    resolved = resolve_record_ids_for_split(survey_records, manifest)
    train_ids = set(resolved["train"])
    validation_ids = set(resolved["validation"])
    test_ids = set(resolved["test"])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_question_family_split_holds_out_entire_families(
    survey_records: list[SurveyRecord],
) -> None:
    manifest = build_held_out_question_family_split(survey_records, random_state=7)
    resolved = resolve_record_ids_for_split(survey_records, manifest)
    train_families = {
        record.question_family
        for record in survey_records
        if record.record_id in set(resolved["train"])
    }
    test_families = {
        record.question_family
        for record in survey_records
        if record.record_id in set(resolved["test"])
    }
    assert train_families.isdisjoint(test_families)


def test_leave_one_survey_out_resolves_by_survey_family(
    survey_records: list[SurveyRecord],
) -> None:
    mixed_records = [
        record.model_copy(update={"survey_family": "survey_a" if index < 4 else "survey_b"})
        for index, record in enumerate(survey_records)
    ]
    manifest = build_leave_one_survey_out_split(mixed_records)
    resolved = resolve_record_ids_for_split(mixed_records, manifest)
    train_surveys = {
        record.survey_family
        for record in mixed_records
        if record.record_id in set(resolved["train"])
    }
    test_surveys = {
        record.survey_family
        for record in mixed_records
        if record.record_id in set(resolved["test"])
    }
    assert train_surveys.isdisjoint(test_surveys)


def test_split_audit_passes_for_question_family_holdout(
    survey_records: list[SurveyRecord],
) -> None:
    manifest = build_held_out_question_family_split(survey_records, random_state=7)
    payload = manifest.to_dict() | {"resolved_record_ids": resolve_record_ids_for_split(survey_records, manifest)}
    audit = audit_split_manifest(survey_records, payload)
    assert audit.status == "pass"
    assert audit.record_overlap["train_test"] == 0
    assert audit.target_unit_overlap["train_test"] == 0


def test_split_audit_fails_on_record_overlap(survey_records: list[SurveyRecord]) -> None:
    manifest = build_group_aware_split(survey_records, random_state=7)
    payload = manifest.to_dict() | {"resolved_record_ids": resolve_record_ids_for_split(survey_records, manifest)}
    overlapped_id = payload["resolved_record_ids"]["train"][0]
    payload["resolved_record_ids"]["test"].append(overlapped_id)
    audit = audit_split_manifest(survey_records, payload)
    assert audit.status == "fail"
    assert audit.record_overlap["train_test"] == 1


def test_temporal_split_resolves_by_year_without_overlap(survey_records: list[SurveyRecord]) -> None:
    temporal_records = [
        record.model_copy(update={"time_start": f"{2020 + index}-01-01"})
        for index, record in enumerate(survey_records)
    ]
    manifest = build_temporal_split(temporal_records)
    resolved = resolve_record_ids_for_split(temporal_records, manifest)
    train_years = {
        record.time_start[:4]
        for record in temporal_records
        if record.record_id in set(resolved["train"])
    }
    test_years = {
        record.time_start[:4]
        for record in temporal_records
        if record.record_id in set(resolved["test"])
    }
    assert train_years.isdisjoint(test_years)


def test_leave_one_country_out_family_requires_multi_survey_overlap(
    survey_records: list[SurveyRecord],
) -> None:
    mixed_records = [
        record.model_copy(
            update={
                "country": "country_a" if index < 6 else "country_b",
                "survey_family": "survey_a" if index < 3 or index >= 6 else "survey_b",
            }
        )
        for index, record in enumerate(survey_records)
    ]
    manifests = build_leave_one_country_out_family(
        mixed_records,
        min_records=1,
        min_survey_families=2,
    )
    assert "country_a" in manifests
    assert "country_b" not in manifests


def test_leave_one_language_out_resolves_distinct_languages(survey_records: list[SurveyRecord]) -> None:
    language_records = [
        record.model_copy(update={"source_language": "ja" if index % 2 else "en"})
        for index, record in enumerate(survey_records)
    ]
    manifest = build_leave_one_language_out_split(language_records)
    resolved = resolve_record_ids_for_split(language_records, manifest)
    train_languages = {
        record.source_language
        for record in language_records
        if record.record_id in set(resolved["train"])
    }
    test_languages = {
        record.source_language
        for record in language_records
        if record.record_id in set(resolved["test"])
    }
    assert train_languages.isdisjoint(test_languages)


def test_leave_one_wave_out_resolves_distinct_waves(survey_records: list[SurveyRecord]) -> None:
    wave_records = [
        record.model_copy(update={"survey_wave": "2024" if index < 4 else "2025"})
        for index, record in enumerate(survey_records)
    ]
    manifest = build_leave_one_wave_out_split(wave_records)
    resolved = resolve_record_ids_for_split(wave_records, manifest)
    train_waves = {
        record.survey_wave
        for record in wave_records
        if record.record_id in set(resolved["train"])
    }
    test_waves = {
        record.survey_wave
        for record in wave_records
        if record.record_id in set(resolved["test"])
    }
    assert train_waves.isdisjoint(test_waves)
