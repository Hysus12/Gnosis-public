from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyreadstat
import yaml

from spbce.preprocessing.gss import age_to_band
from spbce.preprocessing.tabular_survey import (
    TabularQuestionSpec,
    TabularSurveySourceConfig,
    build_grouped_survey_records,
)
from spbce.schema.canonical import SurveyRecord

ESS_CORE_COLUMNS = [
    "cntry",
    "essround",
    "inwds",
    "gndr",
    "agea",
    "eisced",
    "anweight",
    "ppltrst",
    "pplfair",
    "pplhlp",
    "lrscale",
]
ESS_SCALE_ALLOWLIST = [str(value) for value in range(11)]
ESS_LANGUAGE_FALLBACK = "not_available_in_selected_release"
ESS_TRANSLATION_SOURCE = (
    "ess_official_country_specific_translations_questionnaire_language_not_exposed"
)
ESS_EDUCATION_MAP = {
    "ES-ISCED I , less than lower secondary": "lower_secondary_or_less",
    "ES-ISCED II, lower secondary": "lower_secondary_or_less",
    "ES-ISCED IIIa, upper tier upper secondary": "upper_secondary",
    "ES-ISCED IIIb, lower tier upper secondary": "upper_secondary",
    "ES-ISCED IV, advanced vocational, sub-degree": "upper_secondary",
    "ES-ISCED V1, lower tertiary education, BA level": "tertiary",
    "ES-ISCED V2, higher tertiary education, >= MA level": "tertiary",
}


@dataclass(slots=True)
class EssSourceConfig:
    dataset_id: str
    study_id: str
    survey_family: str
    source_paths: list[str]
    country_column: str
    source_language: str
    translation_source: str | None
    survey_mode: str | None
    wave_column: str
    weight_column: str
    min_sample_size: int
    group_keys: list[str]
    population_mapping: dict[str, str]
    question_specs: list[TabularQuestionSpec]
    construct_alignment: dict[str, list[str]]

    @classmethod
    def from_yaml(cls, path: str | Path) -> EssSourceConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            dataset_id=str(payload["dataset_id"]),
            study_id=str(payload["study_id"]),
            survey_family=str(payload["survey_family"]),
            source_paths=[str(value) for value in payload.get("source_paths", [])],
            country_column=str(payload.get("country_column", "cntry")),
            source_language=str(payload.get("source_language", ESS_LANGUAGE_FALLBACK)),
            translation_source=payload.get("translation_source"),
            survey_mode=payload.get("survey_mode"),
            wave_column=str(payload.get("wave_column", "essround")),
            weight_column=str(payload.get("weight_column", "anweight")),
            min_sample_size=int(payload.get("min_sample_size", 60)),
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
                    question_type=str(spec.get("question_type", "ordinal_scale")),
                    option_allowlist=[str(value) for value in spec.get("option_allowlist", [])]
                    or None,
                )
                for spec in payload.get("question_specs", [])
            ],
            construct_alignment={
                str(key): [str(value) for value in values]
                for key, values in payload.get("construct_alignment", {}).items()
            },
        )


@dataclass(slots=True)
class EssIngestionSummary:
    source_paths: list[str]
    raw_rows: int
    canonical_records: int
    question_family_count: int
    country_count: int
    language_count: int
    source_language_status: str
    construct_alignment: dict[str, list[str]]


def _normalize_int_string(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = int(float(text))
    except ValueError:
        return text
    return str(numeric)


def _normalize_ess_scale(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = int(float(text))
    except ValueError:
        return None
    if 0 <= numeric <= 10:
        return str(numeric)
    return None


def _normalize_gender(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip().lower()
    if not normalized:
        return None
    if normalized in {"male", "man"}:
        return "male"
    if normalized in {"female", "woman"}:
        return "female"
    return normalized


def _normalize_education(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip()
    if not normalized or normalized.lower() == "other":
        return None
    return ESS_EDUCATION_MAP.get(normalized)


def _apply_value_labels(
    frame: pd.DataFrame,
    meta: pyreadstat.metadata_container,
    columns: list[str],
) -> pd.DataFrame:
    labeled = frame.copy()
    for column in columns:
        labelset = meta.variable_to_label.get(column)
        mapping = meta.value_labels.get(labelset, {})
        if not mapping:
            continue
        labeled[column] = labeled[column].map(lambda value: mapping.get(value, value))
    return labeled


def _tabular_config_from_ess(config: EssSourceConfig) -> TabularSurveySourceConfig:
    return TabularSurveySourceConfig(
        dataset_id=config.dataset_id,
        study_id=config.study_id,
        survey_family=config.survey_family,
        source_path=config.source_paths[0],
        country_column="country",
        source_language=config.source_language,
        translation_source=config.translation_source,
        survey_mode=config.survey_mode,
        year_column="survey_year",
        wave_column="survey_wave",
        weight_column=config.weight_column,
        min_sample_size=config.min_sample_size,
        group_keys=config.group_keys,
        population_mapping=config.population_mapping,
        question_specs=config.question_specs,
    )


def load_ess_frame(
    config_path: str | Path = "configs/data/ess.yaml",
    *,
    source_paths: list[str] | None = None,
) -> tuple[pd.DataFrame, EssSourceConfig]:
    config = EssSourceConfig.from_yaml(config_path)
    paths = source_paths or config.source_paths
    frames: list[pd.DataFrame] = []
    for source_path in paths:
        path = Path(source_path)
        if not path.exists():
            raise RuntimeError(f"ESS source file does not exist: {path}")
        usecols = sorted({*ESS_CORE_COLUMNS, *(spec.column for spec in config.question_specs)})
        frame, meta = pyreadstat.read_sav(
            str(path),
            usecols=usecols,
            apply_value_formats=False,
        )
        frame = _apply_value_labels(frame, meta, columns=["cntry", "gndr", "eisced"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), config


def prepare_ess_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["country"] = prepared["cntry"].astype(str).str.strip()
    prepared["gender"] = prepared["gndr"].map(_normalize_gender)
    prepared["age_band"] = pd.to_numeric(prepared["agea"], errors="coerce").map(age_to_band)
    prepared["education"] = prepared["eisced"].map(_normalize_education)
    prepared["survey_wave"] = prepared["essround"].map(_normalize_int_string)
    interview_date = pd.to_datetime(prepared["inwds"], errors="coerce")
    prepared["survey_year"] = (
        interview_date.dt.year.astype("Int64").map(_normalize_int_string)
    )
    prepared["survey_year"] = prepared["survey_year"].fillna(prepared["survey_wave"])
    prepared["anweight"] = pd.to_numeric(prepared["anweight"], errors="coerce").fillna(1.0)
    for column in ["ppltrst", "pplfair", "pplhlp", "lrscale"]:
        if column in prepared.columns:
            prepared[column] = prepared[column].map(_normalize_ess_scale)
    return prepared


def build_ess_records_from_frame(
    frame: pd.DataFrame,
    *,
    config: EssSourceConfig,
) -> list[SurveyRecord]:
    prepared = prepare_ess_frame(frame)
    tabular_config = _tabular_config_from_ess(config)
    return build_grouped_survey_records(prepared, config=tabular_config)


def build_ess_survey_records(
    config_path: str | Path = "configs/data/ess.yaml",
    *,
    source_paths: list[str] | None = None,
    min_sample_size: int | None = None,
) -> tuple[list[SurveyRecord], EssIngestionSummary]:
    frame, config = load_ess_frame(config_path, source_paths=source_paths)
    if min_sample_size is not None:
        config = EssSourceConfig(
            dataset_id=config.dataset_id,
            study_id=config.study_id,
            survey_family=config.survey_family,
            source_paths=source_paths or config.source_paths,
            country_column=config.country_column,
            source_language=config.source_language,
            translation_source=config.translation_source,
            survey_mode=config.survey_mode,
            wave_column=config.wave_column,
            weight_column=config.weight_column,
            min_sample_size=min_sample_size,
            group_keys=config.group_keys,
            population_mapping=config.population_mapping,
            question_specs=config.question_specs,
            construct_alignment=config.construct_alignment,
        )
    records = build_ess_records_from_frame(frame, config=config)
    summary = EssIngestionSummary(
        source_paths=source_paths or config.source_paths,
        raw_rows=int(len(frame)),
        canonical_records=len(records),
        question_family_count=len({record.question_family for record in records}),
        country_count=len({record.country for record in records if record.country}),
        language_count=len({record.source_language for record in records if record.source_language}),
        source_language_status=config.source_language,
        construct_alignment=config.construct_alignment,
    )
    return records, summary
