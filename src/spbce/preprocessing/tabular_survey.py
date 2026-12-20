from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spbce.schema.canonical import PopulationStruct, SurveyRecord, stable_hash
from spbce.utils.text import infer_question_topic

INVALID_LABEL_SNIPPETS = {
    "dk",
    "don't know",
    "dont know",
    "no answer",
    "not applicable",
    "refused",
    "missing",
    "na",
    "other",
}


@dataclass(slots=True)
class TabularQuestionSpec:
    question_id: str
    column: str
    question_text: str
    question_family: str | None = None
    question_type: str = "single_choice"
    option_allowlist: list[str] | None = None


@dataclass(slots=True)
class TabularSurveySourceConfig:
    dataset_id: str
    study_id: str
    survey_family: str
    source_path: str
    file_format: str | None = None
    country: str | None = None
    country_column: str | None = None
    source_language: str | None = None
    language_column: str | None = None
    translation_source: str | None = None
    survey_mode: str | None = None
    survey_mode_column: str | None = None
    year_column: str | None = None
    wave_column: str | None = None
    weight_column: str | None = None
    min_sample_size: int = 40
    group_keys: list[str] = field(default_factory=list)
    population_mapping: dict[str, str] = field(default_factory=dict)
    question_specs: list[TabularQuestionSpec] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TabularSurveySourceConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            dataset_id=str(payload["dataset_id"]),
            study_id=str(payload["study_id"]),
            survey_family=str(payload["survey_family"]),
            source_path=str(payload["source_path"]),
            file_format=payload.get("file_format"),
            country=payload.get("country"),
            country_column=payload.get("country_column"),
            source_language=payload.get("source_language"),
            language_column=payload.get("language_column"),
            translation_source=payload.get("translation_source"),
            survey_mode=payload.get("survey_mode"),
            survey_mode_column=payload.get("survey_mode_column"),
            year_column=payload.get("year_column"),
            wave_column=payload.get("wave_column"),
            weight_column=payload.get("weight_column"),
            min_sample_size=int(payload.get("min_sample_size", 40)),
            group_keys=[str(value) for value in payload.get("group_keys", [])],
            population_mapping={
                str(key): str(value) for key, value in payload.get("population_mapping", {}).items()
            },
            question_specs=[
                TabularQuestionSpec(
                    question_id=str(spec["question_id"]),
                    column=str(spec["column"]),
                    question_text=str(spec["question_text"]),
                    question_family=spec.get("question_family"),
                    question_type=str(spec.get("question_type", "single_choice")),
                    option_allowlist=[str(value) for value in spec.get("option_allowlist", [])]
                    or None,
                )
                for spec in payload.get("question_specs", [])
            ],
        )


def load_tabular_frame(
    path: str | Path,
    *,
    file_format: str | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    resolved_path = Path(path)
    resolved_format = (file_format or resolved_path.suffix.lstrip(".")).lower()
    if resolved_format in {"csv"}:
        return pd.read_csv(resolved_path, usecols=columns)
    if resolved_format in {"parquet"}:
        frame = pd.read_parquet(resolved_path)
        return frame[columns] if columns else frame
    if resolved_format in {"sav", "zsav"}:
        frame = pd.read_spss(resolved_path)
        return frame[columns] if columns else frame
    if resolved_format in {"dta"}:
        frame = pd.read_stata(resolved_path, columns=columns, convert_categoricals=True)
        return frame
    raise ValueError(f"Unsupported tabular survey format: {resolved_format}")


def _is_valid_label(value: object, option_allowlist: set[str] | None = None) -> bool:
    if value is None or pd.isna(value):
        return False
    normalized = str(value).strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if any(snippet in lowered for snippet in INVALID_LABEL_SNIPPETS):
        return False
    if option_allowlist is not None and normalized not in option_allowlist:
        return False
    return True


def _weighted_distribution(
    series: pd.Series,
    weights: pd.Series,
    *,
    option_allowlist: list[str] | None = None,
) -> tuple[list[str], list[float], int, float]:
    allowlist = set(option_allowlist or [])
    valid_mask = series.map(lambda value: _is_valid_label(value, allowlist or None))
    valid_values = series.loc[valid_mask]
    valid_weights = weights.loc[valid_mask].fillna(1.0).astype(float)
    if valid_values.empty:
        return [], [], 0, 0.0

    option_order: list[str] = option_allowlist or []
    if not option_order:
        if hasattr(valid_values.dtype, "categories"):
            categories = [
                str(category)
                for category in valid_values.dtype.categories
                if _is_valid_label(category, allowlist or None)
            ]
            option_order = categories
    if not option_order:
        option_order = sorted({str(value) for value in valid_values.astype(str)})

    weighted_counts = (
        pd.DataFrame({"value": valid_values.astype(str), "weight": valid_weights})
        .groupby("value", observed=True)["weight"]
        .sum()
    )
    total_weight = float(weighted_counts.sum())
    if total_weight <= 0:
        return [], [], 0, 0.0
    distribution = [float(weighted_counts.get(option, 0.0) / total_weight) for option in option_order]
    return option_order, distribution, int(valid_values.shape[0]), total_weight


def _population_struct_from_row(row: dict[str, Any], mapping: dict[str, str]) -> PopulationStruct:
    kwargs: dict[str, Any] = {}
    other: dict[str, Any] = {}
    for field_name, column_name in mapping.items():
        value = row.get(column_name)
        if value is None or pd.isna(value):
            continue
        if field_name in {"age_band", "gender", "education", "occupation", "income_band", "region", "ideology"}:
            kwargs[field_name] = str(value)
        else:
            other[field_name] = str(value)
    kwargs["other"] = other
    return PopulationStruct(**kwargs)


def _population_text(population_struct: PopulationStruct, country: str | None) -> str:
    parts = [
        "Adults",
        population_struct.gender,
        population_struct.age_band,
        population_struct.education,
        population_struct.occupation,
        population_struct.income_band,
        f"in {country}" if country else None,
    ]
    return " ".join(part for part in parts if part)


def _resolve_group_value(
    group_dict: dict[str, Any],
    group_frame: pd.DataFrame,
    column_name: str | None,
    fallback: str | None = None,
) -> str | None:
    if not column_name:
        return fallback
    if column_name in group_dict:
        value = group_dict.get(column_name)
        if value is not None and not pd.isna(value):
            return str(value)
    if column_name in group_frame.columns:
        candidates = [
            str(value)
            for value in group_frame[column_name].dropna().astype(str).tolist()
            if str(value).strip()
        ]
        unique_candidates = sorted(set(candidates))
        if len(unique_candidates) == 1:
            return unique_candidates[0]
        if len(unique_candidates) > 1:
            return fallback or "multi"
    return fallback


def build_grouped_survey_records(
    frame: pd.DataFrame,
    *,
    config: TabularSurveySourceConfig,
) -> list[SurveyRecord]:
    weights = (
        pd.to_numeric(frame[config.weight_column], errors="coerce").fillna(1.0)
        if config.weight_column
        else pd.Series([1.0] * len(frame), index=frame.index)
    )
    keyed_frame = frame.copy()
    keyed_frame["_weight"] = weights
    records: list[SurveyRecord] = []

    for group_values, group_frame in keyed_frame.groupby(config.group_keys, observed=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        group_dict = dict(zip(config.group_keys, group_values, strict=True))
        country = _resolve_group_value(group_dict, group_frame, config.country_column, config.country)
        population_struct = _population_struct_from_row(group_dict, config.population_mapping)
        if country and not population_struct.region:
            population_struct = population_struct.model_copy(update={"region": country})
        population_text = _population_text(population_struct, country)
        year_value = _resolve_group_value(group_dict, group_frame, config.year_column)
        wave_value = _resolve_group_value(group_dict, group_frame, config.wave_column, year_value)
        language_value = _resolve_group_value(
            group_dict, group_frame, config.language_column, config.source_language
        )
        survey_mode_value = _resolve_group_value(
            group_dict, group_frame, config.survey_mode_column, config.survey_mode
        )

        for question_spec in config.question_specs:
            options, distribution, sample_size, sample_weight_sum = _weighted_distribution(
                group_frame[question_spec.column],
                group_frame["_weight"],
                option_allowlist=question_spec.option_allowlist,
            )
            if sample_size < config.min_sample_size or len(options) < 2:
                continue
            records.append(
                SurveyRecord(
                    record_id=stable_hash(
                        config.dataset_id,
                        question_spec.question_id,
                        population_text,
                        year_value or "",
                        wave_value or "",
                    ),
                    dataset_id=config.dataset_id,
                    study_id=config.study_id,
                    group_id=stable_hash(
                        config.survey_family,
                        question_spec.question_family or question_spec.question_id,
                        country or "",
                        population_struct.signature(),
                        year_value or "",
                        wave_value or "",
                    ),
                    wave_id=wave_value,
                    time_start=f"{year_value}-01-01" if year_value else None,
                    time_end=f"{year_value}-12-31" if year_value else None,
                    domain=config.survey_family,
                    country=country,
                    language=language_value,
                    population_text=population_text,
                    population_struct=population_struct,
                    question_id=question_spec.question_id,
                    question_text=question_spec.question_text,
                    question_topic=infer_question_topic(question_spec.question_text),
                    question_type=question_spec.question_type,
                    survey_mode=survey_mode_value,
                    options=options,
                    option_order=list(range(len(options))),
                    observed_distribution=distribution,
                    sample_size=sample_size,
                    weights_available=bool(config.weight_column),
                    survey_family=config.survey_family,
                    survey_wave=wave_value,
                    question_family=question_spec.question_family or question_spec.question_id,
                    source_language=language_value,
                    translation_source=config.translation_source,
                    sample_weight_sum=sample_weight_sum,
                    metadata={},
                )
            )
    return records
