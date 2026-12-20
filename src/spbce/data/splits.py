from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re

from sklearn.model_selection import GroupShuffleSplit

from spbce.schema.canonical import SurveyRecord
from spbce.utils.io import write_json


@dataclass(slots=True)
class SplitManifest:
    strategy: str
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]
    metadata: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "train_ids": self.train_ids,
            "validation_ids": self.validation_ids,
            "test_ids": self.test_ids,
            "metadata": self.metadata,
        }


def _split_group_ids(
    group_ids: list[str], random_state: int, train_size: float, validation_size: float
) -> tuple[list[str], list[str], list[str]]:
    if len(group_ids) <= 1:
        return list(group_ids), [], []
    index = list(range(len(group_ids)))
    first_split = GroupShuffleSplit(n_splits=1, train_size=train_size, random_state=random_state)
    train_idx, held_out_idx = next(first_split.split(index, groups=group_ids))
    train_groups = [group_ids[idx] for idx in train_idx]
    held_out_groups = [group_ids[idx] for idx in held_out_idx]

    if len(held_out_groups) == 1:
        return train_groups, [], held_out_groups
    if len(held_out_groups) == 2:
        return train_groups, [held_out_groups[0]], [held_out_groups[1]]

    remaining_fraction = validation_size / max(1e-8, 1.0 - train_size)
    second_split = GroupShuffleSplit(
        n_splits=1, train_size=remaining_fraction, random_state=random_state
    )
    held_out_positions = list(range(len(held_out_groups)))
    validation_idx, test_idx = next(second_split.split(held_out_positions, groups=held_out_groups))
    validation_groups = [held_out_groups[idx] for idx in validation_idx]
    test_groups = [held_out_groups[idx] for idx in test_idx]
    return train_groups, validation_groups, test_groups


def _build_attribute_split(
    *,
    records: list[SurveyRecord],
    strategy: str,
    value_fn: Callable[[SurveyRecord], str],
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


def build_group_aware_split(
    records: list[SurveyRecord],
    random_state: int = 42,
    train_size: float = 2 / 3,
    validation_size: float = 1 / 6,
) -> SplitManifest:
    group_ids = sorted({record.group_id for record in records})
    train_groups, validation_groups, test_groups = _split_group_ids(
        group_ids=group_ids,
        random_state=random_state,
        train_size=train_size,
        validation_size=validation_size,
    )
    return SplitManifest(
        strategy="group_aware",
        train_ids=train_groups,
        validation_ids=validation_groups,
        test_ids=test_groups,
        metadata={"unit": "group_id", "num_groups": len(group_ids), "random_state": random_state},
    )


def build_held_out_question_split(
    records: list[SurveyRecord], random_state: int = 42
) -> SplitManifest:
    return _build_attribute_split(
        records=records,
        strategy="held_out_question",
        value_fn=lambda record: record.question_id,
        unit_name="question_id",
        count_key="num_questions",
        random_state=random_state,
    )


def build_held_out_question_family_split(
    records: list[SurveyRecord], random_state: int = 42
) -> SplitManifest:
    return _build_attribute_split(
        records=records,
        strategy="held_out_question_family",
        value_fn=lambda record: record.question_family or record.question_id,
        unit_name="question_family",
        count_key="num_question_families",
        random_state=random_state,
    )


def build_held_out_population_split(
    records: list[SurveyRecord], random_state: int = 42
) -> SplitManifest:
    return _build_attribute_split(
        records=records,
        strategy="held_out_population",
        value_fn=lambda record: record.population_signature(),
        unit_name="population_signature",
        count_key="num_populations",
        random_state=random_state,
    )


def build_leave_one_domain_out_split(records: list[SurveyRecord]) -> SplitManifest:
    by_domain: dict[str, list[SurveyRecord]] = defaultdict(list)
    for record in records:
        by_domain[record.domain or "unknown"].append(record)
    held_out_domain = min(by_domain.items(), key=lambda item: len(item[1]))[0]
    train_ids = sorted(
        {
            record.group_id
            for domain, group in by_domain.items()
            if domain != held_out_domain
            for record in group
        }
    )
    test_ids = sorted({record.group_id for record in by_domain[held_out_domain]})
    validation_cut = max(1, len(train_ids) // 5) if train_ids else 0
    validation_ids = train_ids[:validation_cut]
    train_ids = train_ids[validation_cut:]
    return SplitManifest(
        strategy="leave_one_domain_out",
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
        metadata={"held_out_domain": held_out_domain, "unit": "domain"},
    )


def _country_survey_family_counts(records: list[SurveyRecord]) -> dict[str, set[str]]:
    counts: dict[str, set[str]] = defaultdict(set)
    for record in records:
        counts[record.country or "unknown"].add(record.survey_family or record.dataset_id)
    return counts


def build_leave_one_country_out_split(records: list[SurveyRecord]) -> SplitManifest:
    countries = sorted({record.country or "unknown" for record in records})
    survey_family_counts = _country_survey_family_counts(records)
    if len(countries) <= 1:
        country = countries[0] if countries else "unknown"
        return SplitManifest(
            strategy="leave_one_country_out",
            train_ids=countries,
            validation_ids=[],
            test_ids=[],
            metadata={
                "unit": "country",
                "held_out_country": country,
                "note": "fewer than two unique countries",
            },
        )
    eligible_countries = [
        country for country in countries if len(survey_family_counts[country]) >= 2
    ] or countries
    held_out_country = min(
        eligible_countries,
        key=lambda country: sum(1 for record in records if (record.country or "unknown") == country),
    )
    train_ids = [country for country in countries if country != held_out_country]
    validation_ids = train_ids[:1]
    resolved_train = train_ids[1:] if len(train_ids) > 1 else train_ids
    return SplitManifest(
        strategy="leave_one_country_out",
        train_ids=resolved_train,
        validation_ids=validation_ids,
        test_ids=[held_out_country],
        metadata={
            "unit": "country",
            "held_out_country": held_out_country,
            "held_out_survey_family_count": len(survey_family_counts[held_out_country]),
        },
    )


def build_leave_one_language_out_split(records: list[SurveyRecord]) -> SplitManifest:
    languages = sorted(
        {
            record.source_language or record.language or "unknown"
            for record in records
        }
    )
    if len(languages) <= 1:
        language = languages[0] if languages else "unknown"
        return SplitManifest(
            strategy="leave_one_language_out",
            train_ids=languages,
            validation_ids=[],
            test_ids=[],
            metadata={
                "unit": "source_language",
                "held_out_language": language,
                "note": "fewer than two unique languages",
            },
        )
    held_out_language = min(
        languages,
        key=lambda language: sum(
            1
            for record in records
            if (record.source_language or record.language or "unknown") == language
        ),
    )
    train_ids = [language for language in languages if language != held_out_language]
    validation_ids = train_ids[:1]
    resolved_train = train_ids[1:] if len(train_ids) > 1 else train_ids
    return SplitManifest(
        strategy="leave_one_language_out",
        train_ids=resolved_train,
        validation_ids=validation_ids,
        test_ids=[held_out_language],
        metadata={"unit": "source_language", "held_out_language": held_out_language},
    )


def build_leave_one_wave_out_split(records: list[SurveyRecord]) -> SplitManifest:
    waves = sorted({record.survey_wave or record.wave_id or "unknown" for record in records})
    if len(waves) <= 1:
        wave = waves[0] if waves else "unknown"
        return SplitManifest(
            strategy="leave_one_wave_out",
            train_ids=waves,
            validation_ids=[],
            test_ids=[],
            metadata={
                "unit": "survey_wave",
                "held_out_wave": wave,
                "note": "fewer than two unique waves",
            },
        )
    held_out_wave = min(
        waves,
        key=lambda wave: sum(
            1 for record in records if (record.survey_wave or record.wave_id or "unknown") == wave
        ),
    )
    train_ids = [wave for wave in waves if wave != held_out_wave]
    validation_ids = train_ids[:1]
    resolved_train = train_ids[1:] if len(train_ids) > 1 else train_ids
    return SplitManifest(
        strategy="leave_one_wave_out",
        train_ids=resolved_train,
        validation_ids=validation_ids,
        test_ids=[held_out_wave],
        metadata={"unit": "survey_wave", "held_out_wave": held_out_wave},
    )


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _build_explicit_leave_out_split(
    *,
    records: list[SurveyRecord],
    strategy: str,
    unit_name: str,
    value_fn: Callable[[SurveyRecord], str],
    held_out_value: str,
    metadata_key: str,
) -> SplitManifest:
    values = sorted({value_fn(record) for record in records})
    train_ids = [value for value in values if value != held_out_value]
    validation_ids = train_ids[:1]
    resolved_train = train_ids[1:] if len(train_ids) > 1 else train_ids
    return SplitManifest(
        strategy=strategy,
        train_ids=resolved_train,
        validation_ids=validation_ids,
        test_ids=[held_out_value],
        metadata={"unit": unit_name, metadata_key: held_out_value},
    )


def build_leave_one_country_out_family(
    records: list[SurveyRecord],
    *,
    min_records: int = 40,
    min_survey_families: int = 2,
) -> dict[str, SplitManifest]:
    countries = sorted({record.country or "unknown" for record in records})
    survey_family_counts = _country_survey_family_counts(records)
    manifests: dict[str, SplitManifest] = {}
    for country in countries:
        record_count = sum(1 for record in records if (record.country or "unknown") == country)
        if record_count < min_records:
            continue
        if len(survey_family_counts[country]) < min_survey_families:
            continue
        slug = _slugify(country)
        manifests[slug] = _build_explicit_leave_out_split(
            records=records,
            strategy="leave_one_country_out",
            unit_name="country",
            value_fn=lambda record: record.country or "unknown",
            held_out_value=country,
            metadata_key="held_out_country",
        )
        manifests[slug].metadata["held_out_record_count"] = record_count
        manifests[slug].metadata["held_out_survey_family_count"] = len(
            survey_family_counts[country]
        )
    return manifests


def build_leave_one_survey_out_split(records: list[SurveyRecord]) -> SplitManifest:
    survey_families = sorted({record.survey_family or record.dataset_id for record in records})
    if len(survey_families) <= 1:
        survey_family = survey_families[0] if survey_families else "unknown"
        return SplitManifest(
            strategy="leave_one_survey_out",
            train_ids=survey_families,
            validation_ids=[],
            test_ids=[],
            metadata={
                "unit": "survey_family",
                "held_out_survey_family": survey_family,
                "note": "fewer than two unique survey families",
            },
        )
    held_out_survey_family = min(
        survey_families,
        key=lambda family: sum(
            1 for record in records if (record.survey_family or record.dataset_id) == family
        ),
    )
    train_ids = [family for family in survey_families if family != held_out_survey_family]
    validation_ids = train_ids[:1]
    resolved_train = train_ids[1:] if len(train_ids) > 1 else train_ids
    return SplitManifest(
        strategy="leave_one_survey_out",
        train_ids=resolved_train,
        validation_ids=validation_ids,
        test_ids=[held_out_survey_family],
        metadata={
            "unit": "survey_family",
            "held_out_survey_family": held_out_survey_family,
        },
    )


def build_leave_one_survey_out_family(records: list[SurveyRecord]) -> dict[str, SplitManifest]:
    survey_families = sorted({record.survey_family or record.dataset_id for record in records})
    manifests: dict[str, SplitManifest] = {}
    for survey_family in survey_families:
        manifests[_slugify(survey_family)] = _build_explicit_leave_out_split(
            records=records,
            strategy="leave_one_survey_out",
            unit_name="survey_family",
            value_fn=lambda record: record.survey_family or record.dataset_id,
            held_out_value=survey_family,
            metadata_key="held_out_survey_family",
        )
    return manifests


def build_temporal_split(
    records: list[SurveyRecord],
    key_fn: Callable[[SurveyRecord], str] | None = None,
) -> SplitManifest:
    if key_fn is not None:
        group_year: dict[str, int] = {}
        for record in records:
            if not record.time_start:
                continue
            group_identifier = key_fn(record)
            group_year[group_identifier] = min(
                group_year.get(group_identifier, 9999),
                int(record.time_start[:4]),
            )
        ordered_groups = sorted(group_year, key=lambda group_id: group_year[group_id])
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
                "min_year": group_year[ordered_groups[0]],
                "max_year": group_year[ordered_groups[-1]],
            },
        )

    years = sorted({record.time_start[:4] for record in records if record.time_start})
    if len(years) < 3:
        return SplitManifest(
            strategy="temporal",
            train_ids=years[:-1],
            validation_ids=[],
            test_ids=years[-1:],
            metadata={"unit": "time_start_year", "note": "fewer than three temporal groups"},
        )
    train_cut = max(1, int(len(years) * 0.7))
    validation_cut = max(train_cut + 1, int(len(years) * 0.85))
    return SplitManifest(
        strategy="temporal",
        train_ids=years[:train_cut],
        validation_ids=years[train_cut:validation_cut],
        test_ids=years[validation_cut:],
        metadata={
            "unit": "time_start_year",
            "min_year": int(years[0]),
            "max_year": int(years[-1]),
        },
    )


def _resolve_record_ids_for_attribute(
    records: list[SurveyRecord],
    manifest: SplitManifest,
    value_fn: Callable[[SurveyRecord], str],
) -> dict[str, list[str]]:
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


def resolve_record_ids_for_split(
    records: list[SurveyRecord], manifest: SplitManifest
) -> dict[str, list[str]]:
    if manifest.strategy == "held_out_question":
        return _resolve_record_ids_for_attribute(records, manifest, lambda record: record.question_id)
    if manifest.strategy == "held_out_question_family":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.question_family or record.question_id,
        )
    if manifest.strategy == "held_out_population":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.population_signature(),
        )
    if manifest.strategy == "leave_one_country_out":
        return _resolve_record_ids_for_attribute(
            records, manifest, lambda record: record.country or "unknown"
        )
    if manifest.strategy == "leave_one_survey_out":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.survey_family or record.dataset_id,
        )
    if manifest.strategy == "leave_one_language_out":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.source_language or record.language or "unknown",
        )
    if manifest.strategy == "leave_one_wave_out":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.survey_wave or record.wave_id or "unknown",
        )
    if manifest.strategy == "temporal":
        return _resolve_record_ids_for_attribute(
            records,
            manifest,
            lambda record: record.time_start[:4] if record.time_start else "unknown",
        )
    train_values = set(manifest.train_ids)
    validation_values = set(manifest.validation_ids)
    test_values = set(manifest.test_ids)
    return {
        "train": [record.record_id for record in records if record.group_id in train_values],
        "validation": [
            record.record_id for record in records if record.group_id in validation_values
        ],
        "test": [record.record_id for record in records if record.group_id in test_values],
    }


def write_split_manifests(
    records: list[SurveyRecord], output_dir: str | Path
) -> dict[str, dict[str, object]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifests = [
        build_group_aware_split(records),
        build_temporal_split(records),
        build_held_out_question_split(records),
        build_held_out_question_family_split(records),
        build_held_out_population_split(records),
        build_leave_one_domain_out_split(records),
        build_leave_one_country_out_split(records),
        build_leave_one_survey_out_split(records),
        build_leave_one_language_out_split(records),
        build_leave_one_wave_out_split(records),
    ]
    serialized: dict[str, dict[str, object]] = {}
    for manifest in manifests:
        payload = manifest.to_dict() | {
            "resolved_record_ids": resolve_record_ids_for_split(records, manifest)
        }
        write_json(output_path / f"{manifest.strategy}.json", payload)
        serialized[manifest.strategy] = payload
    return serialized
