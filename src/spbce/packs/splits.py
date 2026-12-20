from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from spbce.data.splits import (
    SplitManifest,
    _split_group_ids,
    build_group_aware_split,
    build_held_out_population_split,
    build_held_out_question_family_split,
    build_leave_one_country_out_split,
    build_leave_one_language_out_split,
    build_temporal_split,
    resolve_record_ids_for_split,
)
from spbce.schema.canonical import PairedSurveyBehaviorRecord, SurveyRecord
from spbce.utils.io import read_json, write_json


def _build_behavior_attribute_split(
    *,
    records: list[PairedSurveyBehaviorRecord],
    strategy: str,
    value_fn: Callable[[PairedSurveyBehaviorRecord], str],
    unit_name: str,
    count_key: str,
    random_state: int = 42,
) -> SplitManifest:
    values = sorted({value_fn(record) for record in records})
    train_ids, validation_ids, test_ids = _split_group_ids(
        group_ids=values,
        random_state=random_state,
        train_size=2 / 3,
        validation_size=1 / 6,
    )
    metadata: dict[str, object] = {
        "unit": unit_name,
        count_key: len(values),
        "random_state": random_state,
    }
    if len(values) <= 1:
        metadata["note"] = f"fewer than two unique {unit_name} values"
    return SplitManifest(
        strategy=strategy,
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
        metadata=metadata,
    )


def build_behavior_group_aware_split(
    records: list[PairedSurveyBehaviorRecord],
    random_state: int = 42,
) -> SplitManifest:
    group_ids = sorted({record.group_id for record in records})
    train_ids, validation_ids, test_ids = _split_group_ids(
        group_ids=group_ids,
        random_state=random_state,
        train_size=2 / 3,
        validation_size=1 / 6,
    )
    return SplitManifest(
        strategy="group_aware",
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
        metadata={"unit": "group_id", "num_groups": len(group_ids), "random_state": random_state},
    )


def build_behavior_temporal_split(records: list[PairedSurveyBehaviorRecord]) -> SplitManifest:
    by_group: dict[str, int] = {}
    for record in records:
        if record.time_start:
            by_group[record.group_id] = min(
                by_group.get(record.group_id, 9999), int(record.time_start[:4])
            )
    ordered_groups = sorted(by_group, key=lambda group_id: by_group[group_id])
    if len(ordered_groups) < 3:
        return SplitManifest(
            strategy="temporal",
            train_ids=ordered_groups[:-1],
            validation_ids=[],
            test_ids=ordered_groups[-1:],
            metadata={"unit": "time_start_year", "note": "fewer than three temporal groups"},
        )
    train_cut = max(1, int(len(ordered_groups) * 0.7))
    validation_cut = max(train_cut + 1, int(len(ordered_groups) * 0.85))
    return SplitManifest(
        strategy="temporal",
        train_ids=ordered_groups[:train_cut],
        validation_ids=ordered_groups[train_cut:validation_cut],
        test_ids=ordered_groups[validation_cut:],
        metadata={
            "unit": "time_start_year",
            "min_year": by_group[ordered_groups[0]],
            "max_year": by_group[ordered_groups[-1]],
        },
    )


def build_behavior_population_split(
    records: list[PairedSurveyBehaviorRecord],
    random_state: int = 42,
) -> SplitManifest:
    return _build_behavior_attribute_split(
        records=records,
        strategy="held_out_population",
        value_fn=lambda record: record.population_signature(),
        unit_name="population_signature",
        count_key="num_populations",
        random_state=random_state,
    )


def build_behavior_category_split(
    records: list[PairedSurveyBehaviorRecord],
    random_state: int = 42,
) -> SplitManifest:
    return _build_behavior_attribute_split(
        records=records,
        strategy="held_out_category",
        value_fn=lambda record: str(
            record.metadata.get("merchant_category")
            or record.metadata.get("category")
            or record.domain
            or "unknown"
        ),
        unit_name="category",
        count_key="num_categories",
        random_state=random_state,
    )


def build_behavior_product_family_split(
    records: list[PairedSurveyBehaviorRecord],
    random_state: int = 42,
) -> SplitManifest:
    return _build_behavior_attribute_split(
        records=records,
        strategy="held_out_product_family",
        value_fn=lambda record: str(
            record.metadata.get("product_family")
            or record.metadata.get("merchant_category")
            or record.domain
            or "unknown"
        ),
        unit_name="product_family",
        count_key="num_product_families",
        random_state=random_state,
    )


def resolve_behavior_record_ids_for_split(
    records: list[PairedSurveyBehaviorRecord],
    manifest: SplitManifest,
) -> dict[str, list[str]]:
    if manifest.strategy == "held_out_population":
        value_fn = lambda record: record.population_signature()
    elif manifest.strategy == "held_out_category":
        value_fn = lambda record: str(
            record.metadata.get("merchant_category")
            or record.metadata.get("category")
            or record.domain
            or "unknown"
        )
    elif manifest.strategy == "held_out_product_family":
        value_fn = lambda record: str(
            record.metadata.get("product_family")
            or record.metadata.get("merchant_category")
            or record.domain
            or "unknown"
        )
    elif manifest.strategy == "temporal":
        value_fn = lambda record: record.time_start[:4] if record.time_start else "unknown"
    else:
        value_fn = lambda record: record.group_id

    train_values = set(manifest.train_ids)
    validation_values = set(manifest.validation_ids)
    test_values = set(manifest.test_ids)
    return {
        "train": [record.record_id for record in records if value_fn(record) in train_values],
        "validation": [
            record.record_id for record in records if value_fn(record) in validation_values
        ],
        "test": [record.record_id for record in records if value_fn(record) in test_values],
    }


def load_or_build_pack_split_manifests(
    *,
    task_family: str,
    records: list[SurveyRecord] | list[PairedSurveyBehaviorRecord],
    strategies: list[str],
    output_dir: str | Path,
) -> dict[str, dict[str, Any]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    serialized: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        manifest_path = output_path / f"{strategy}.json"
        if manifest_path.exists():
            serialized[strategy] = read_json(manifest_path)
            continue
        if task_family == "survey_prior":
            survey_records = list(records)
            builder_map = {
                "group_aware": build_group_aware_split,
                "temporal": build_temporal_split,
                "held_out_question_family": build_held_out_question_family_split,
                "held_out_population": build_held_out_population_split,
                "leave_one_country_out": build_leave_one_country_out_split,
                "leave_one_language_out": build_leave_one_language_out_split,
            }
            manifest = builder_map[strategy](survey_records)  # type: ignore[arg-type]
            payload = manifest.to_dict() | {
                "resolved_record_ids": resolve_record_ids_for_split(survey_records, manifest)
            }
        else:
            behavior_records = list(records)
            builder_map = {
                "group_aware": build_behavior_group_aware_split,
                "temporal": build_behavior_temporal_split,
                "held_out_population": build_behavior_population_split,
                "held_out_category": build_behavior_category_split,
                "held_out_product_family": build_behavior_product_family_split,
            }
            manifest = builder_map[strategy](behavior_records)  # type: ignore[arg-type]
            payload = manifest.to_dict() | {
                "resolved_record_ids": resolve_behavior_record_ids_for_split(
                    behavior_records, manifest
                )
            }
        write_json(manifest_path, payload)
        serialized[strategy] = payload
    return serialized
