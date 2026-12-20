from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spbce.schema.canonical import SurveyRecord


@dataclass(slots=True)
class SplitAuditResult:
    status: str
    strategy: str
    split_unit: str
    record_overlap: dict[str, int]
    target_unit_overlap: dict[str, int]
    attribute_overlap: dict[str, dict[str, int]]
    attribute_policy: dict[str, str]
    counts: dict[str, int]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "strategy": self.strategy,
            "split_unit": self.split_unit,
            "record_overlap": self.record_overlap,
            "target_unit_overlap": self.target_unit_overlap,
            "attribute_overlap": self.attribute_overlap,
            "attribute_policy": self.attribute_policy,
            "counts": self.counts,
            "notes": self.notes,
        }


def _record_value(record: SurveyRecord, unit: str) -> str:
    if unit == "group_id":
        return record.group_id
    if unit == "question_id":
        return record.question_id
    if unit == "question_family":
        return record.question_family or record.question_id
    if unit == "population_signature":
        return record.population_signature()
    if unit == "country":
        return record.country or "unknown"
    if unit == "survey_family":
        return record.survey_family or record.dataset_id
    if unit == "source_language":
        return record.source_language or record.language or "unknown"
    if unit == "survey_wave":
        return record.survey_wave or record.wave_id or "unknown"
    if unit == "time_start_year":
        return (record.time_start or "")[:4]
    return getattr(record, unit, "") or ""


def _split_records(
    records: list[SurveyRecord],
    resolved_record_ids: dict[str, list[str]],
) -> dict[str, list[SurveyRecord]]:
    resolved_sets = {
        split_name: set(record_ids) for split_name, record_ids in resolved_record_ids.items()
    }
    return {
        split_name: [record for record in records if record.record_id in resolved_sets[split_name]]
        for split_name in ["train", "validation", "test"]
    }


def audit_split_manifest(
    records: list[SurveyRecord],
    manifest_payload: dict[str, Any],
) -> SplitAuditResult:
    resolved_record_ids = manifest_payload["resolved_record_ids"]
    split_records = _split_records(records, resolved_record_ids)
    split_unit = str(manifest_payload.get("metadata", {}).get("unit", "group_id"))

    train_record_ids = set(resolved_record_ids["train"])
    validation_record_ids = set(resolved_record_ids["validation"])
    test_record_ids = set(resolved_record_ids["test"])

    record_overlap = {
        "train_validation": len(train_record_ids.intersection(validation_record_ids)),
        "train_test": len(train_record_ids.intersection(test_record_ids)),
        "validation_test": len(validation_record_ids.intersection(test_record_ids)),
    }
    target_values = {
        split_name: {_record_value(record, split_unit) for record in records_for_split}
        for split_name, records_for_split in split_records.items()
    }
    target_unit_overlap = {
        "train_validation": len(target_values["train"].intersection(target_values["validation"])),
        "train_test": len(target_values["train"].intersection(target_values["test"])),
        "validation_test": len(target_values["validation"].intersection(target_values["test"])),
    }

    tracked_attributes = {
        "group_id": lambda record: record.group_id,
        "question_family": lambda record: record.question_family or record.question_id,
        "population_signature": lambda record: record.population_signature(),
        "country": lambda record: record.country or "unknown",
        "survey_family": lambda record: record.survey_family or record.dataset_id,
        "source_language": lambda record: record.source_language or record.language or "unknown",
        "survey_wave": lambda record: record.survey_wave or record.wave_id or "unknown",
    }
    attribute_overlap: dict[str, dict[str, int]] = {}
    for name, fn in tracked_attributes.items():
        values = {
            split_name: {fn(record) for record in records_for_split}
            for split_name, records_for_split in split_records.items()
        }
        attribute_overlap[name] = {
            "train_validation": len(values["train"].intersection(values["validation"])),
            "train_test": len(values["train"].intersection(values["test"])),
            "validation_test": len(values["validation"].intersection(values["test"])),
        }

    strategy = str(manifest_payload["strategy"])
    attribute_policy = {
        "group_id": "must_not_overlap" if split_unit == "group_id" else "may_overlap",
        "question_family": (
            "must_not_overlap" if strategy == "held_out_question_family" else "may_overlap"
        ),
        "population_signature": (
            "must_not_overlap" if strategy == "held_out_population" else "may_overlap"
        ),
        "country": "must_not_overlap" if strategy == "leave_one_country_out" else "may_overlap",
        "survey_family": (
            "must_not_overlap" if strategy == "leave_one_survey_out" else "may_overlap"
        ),
        "source_language": (
            "must_not_overlap" if strategy == "leave_one_language_out" else "may_overlap"
        ),
        "survey_wave": "must_not_overlap" if strategy == "leave_one_wave_out" else "may_overlap",
    }

    notes: list[str] = []
    status = "pass"
    if any(value > 0 for value in record_overlap.values()):
        status = "fail"
        notes.append("Record-id leakage detected across splits.")
    if any(value > 0 for value in target_unit_overlap.values()):
        status = "fail"
        notes.append(f"Split-unit leakage detected for unit={split_unit}.")
    for attribute_name, policy in attribute_policy.items():
        if policy != "must_not_overlap":
            continue
        if any(value > 0 for value in attribute_overlap[attribute_name].values()):
            status = "fail"
            notes.append(f"{attribute_name} leakage detected despite holdout policy.")
    if not notes:
        notes.append("Record ids and primary split unit are leakage-safe.")
    return SplitAuditResult(
        status=status,
        strategy=strategy,
        split_unit=split_unit,
        record_overlap=record_overlap,
        target_unit_overlap=target_unit_overlap,
        attribute_overlap=attribute_overlap,
        attribute_policy=attribute_policy,
        counts={
            "train": len(split_records["train"]),
            "validation": len(split_records["validation"]),
            "test": len(split_records["test"]),
        },
        notes=notes,
    )
