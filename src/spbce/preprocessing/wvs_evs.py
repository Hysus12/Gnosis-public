from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyreadstat

from spbce.preprocessing.tabular_survey import (
    TabularQuestionSpec,
    TabularSurveySourceConfig,
    build_grouped_survey_records,
)
from spbce.schema.canonical import SurveyRecord

DEFAULT_WVS_EVS_PATH = "data/raw/wvs_evs_joint/extracted/EVS_WVS_Joint_Stata_v5_0.dta"
WVS_EVS_USECOLS = [
    "cntry",
    "year",
    "mode",
    "lnge_iso",
    "gwght",
    "X001",
    "X003R",
    "E033",
    "A165",
]
WVS_EVS_QUESTION_SPECS = [
    TabularQuestionSpec(
        question_id="A165",
        column="A165",
        question_text="Most people can be trusted",
        question_family="trust",
        question_type="single_choice",
    ),
    TabularQuestionSpec(
        question_id="E033",
        column="E033",
        question_text="Self positioning in political scale",
        question_family="ideology",
        question_type="ordinal_scale",
    ),
]


@dataclass(slots=True)
class WvsEvsIngestionSummary:
    source_path: str
    raw_rows: int
    canonical_records: int
    question_family_count: int
    country_count: int
    language_count: int


def _clean_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    return (
        value.replace("Â´t", "'t")
        .replace("Â", "")
        .replace("Don´t", "Don't")
        .strip()
    )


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
        labeled[column] = labeled[column].map(lambda value: _clean_text(mapping.get(value, value)))
    return labeled


def load_wvs_evs_frame(path: str | None = None) -> pd.DataFrame:
    source_path = Path(path or DEFAULT_WVS_EVS_PATH)
    if not source_path.exists():
        raise RuntimeError(f"WVS/EVS source file does not exist: {source_path}")
    frame, meta = pyreadstat.read_dta(
        str(source_path),
        usecols=WVS_EVS_USECOLS,
        apply_value_formats=False,
        encoding="latin1",
    )
    frame = _apply_value_labels(
        frame,
        meta,
        columns=["cntry", "mode", "X001", "X003R", "E033", "A165", "lnge_iso"],
    )
    frame["country"] = frame["cntry"].astype(str)
    frame["survey_wave"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
    frame["survey_mode"] = frame["mode"].astype(str)
    frame["gender"] = frame["X001"].astype(str)
    frame["age_band"] = frame["X003R"].astype(str)
    frame["source_language"] = frame["lnge_iso"].astype(str).replace({"nan": "multi"})
    frame["gwght"] = pd.to_numeric(frame["gwght"], errors="coerce").fillna(1.0)
    return frame


def build_wvs_evs_survey_records(
    path: str | None = None,
    *,
    min_sample_size: int = 80,
) -> tuple[list[SurveyRecord], WvsEvsIngestionSummary]:
    frame = load_wvs_evs_frame(path=path)
    source_path = path or DEFAULT_WVS_EVS_PATH
    config = TabularSurveySourceConfig(
        dataset_id="wvs_evs_joint_2017_2022_v5",
        study_id="wvs_evs_joint_release",
        survey_family="WVSEVS",
        source_path=source_path,
        country_column="country",
        language_column="source_language",
        translation_source="official_english_label_release",
        survey_mode_column="survey_mode",
        year_column="survey_wave",
        wave_column="survey_wave",
        weight_column="gwght",
        min_sample_size=min_sample_size,
        group_keys=["survey_wave", "country", "gender", "age_band"],
        population_mapping={"gender": "gender", "age_band": "age_band"},
        question_specs=WVS_EVS_QUESTION_SPECS,
    )
    records = build_grouped_survey_records(frame, config=config)
    summary = WvsEvsIngestionSummary(
        source_path=str(source_path),
        raw_rows=int(len(frame)),
        canonical_records=len(records),
        question_family_count=len({record.question_family for record in records}),
        country_count=len({record.country for record in records if record.country}),
        language_count=len({record.source_language for record in records if record.source_language}),
    )
    return records, summary
