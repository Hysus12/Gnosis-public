from __future__ import annotations

from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd
import pyreadstat

from spbce.preprocessing.tabular_survey import (
    TabularSurveySourceConfig,
    build_grouped_survey_records,
)
from spbce.utils.io import write_jsonl

ANES_OFFICIAL_STATA_URL = (
    "https://electionstudies.org/wp-content/uploads/2026/02/"
    "anes_timeseries_cdf_stata_20260205.zip"
)
ANES_OFFICIAL_CODEBOOK_URL = (
    "https://electionstudies.org/wp-content/uploads/2026/02/"
    "anes_timeseries_cdf_codebook_var_20260205.pdf"
)
ANES_STATA_MEMBER = "anes_timeseries_cdf_stata_20260205.dta"

ANES_LABEL_MAPS = {
    "VCF0102": {
        "17 - 24": "18-24",
        "25 - 34": "25-34",
        "35 - 44": "35-44",
        "45 - 54": "45-54",
        "55 - 64": "55-64",
        "65 - 74": "65-74",
        "75 - 99 and over (except 1954)": "75+",
    },
    "VCF0104": {
        "Male": "male",
        "Female": "female",
        "Other (2016)": "other",
    },
    "VCF0110": {
        "Grade school or less (0-8 grades)": "grade_school_or_less",
        "High school (12 grades or fewer, incl. non-college": "high_school_or_less",
        "Some college (13 grades or more but no degree": "some_college",
        "College or advanced degree (no cases 1948)": "college_or_advanced_degree",
    },
}

_NUMERIC_PREFIX = re.compile(r"^\d+\.\s*")


def _normalize_year_or_wave(value: object) -> object:
    if value is None or pd.isna(value):
        return value
    text = str(value).strip()
    if not text:
        return value
    if re.fullmatch(r"\d+\.0", text):
        return text.split(".", 1)[0]
    return text


def _download_with_cloudscraper(url: str, destination: Path) -> None:
    try:
        import cloudscraper
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "cloudscraper is required to download the official ANES files from electionstudies.org."
        ) from exc
    scraper = cloudscraper.create_scraper(
        browser={"browser": "chrome", "platform": "windows", "mobile": False}
    )
    response = scraper.get(url, timeout=120)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)


def ensure_anes_cumulative_download(source_path: str | Path) -> Path:
    resolved = Path(source_path)
    if resolved.exists():
        return resolved
    _download_with_cloudscraper(ANES_OFFICIAL_STATA_URL, resolved)
    codebook_path = resolved.with_name("anes_timeseries_cdf_codebook_20260205.pdf")
    if not codebook_path.exists():
        _download_with_cloudscraper(ANES_OFFICIAL_CODEBOOK_URL, codebook_path)
    return resolved


def _strip_numeric_prefix(value: object) -> object:
    if value is None or pd.isna(value):
        return value
    text = _NUMERIC_PREFIX.sub("", str(value).strip())
    return text.split(";")[0].strip()


def _apply_label_map(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    cleaned = series.map(_strip_numeric_prefix)
    return cleaned.map(lambda value: mapping.get(str(value), value) if value is not None else value)


def load_anes_cumulative_frame(
    source_path: str | Path,
    *,
    columns: list[str],
) -> pd.DataFrame:
    resolved = ensure_anes_cumulative_download(source_path)
    if resolved.suffix.lower() == ".zip":
        with ZipFile(resolved) as archive, archive.open(ANES_STATA_MEMBER) as handle:
            frame, _ = pyreadstat.read_dta(handle, usecols=columns, apply_value_formats=True)
            return frame
    frame, _ = pyreadstat.read_dta(
        str(resolved),
        usecols=columns,
        apply_value_formats=True,
    )
    return frame


def prepare_anes_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for column in ["VCF0004"]:
        if column in prepared.columns:
            prepared[column] = prepared[column].map(_normalize_year_or_wave)
    for column, mapping in ANES_LABEL_MAPS.items():
        if column in prepared.columns:
            prepared[column] = _apply_label_map(prepared[column], mapping)
    for column in ["VCF0301", "VCF0606", "VCF0803"]:
        if column in prepared.columns:
            prepared[column] = prepared[column].map(_strip_numeric_prefix)
    if "VCF0018a" in prepared.columns:
        language_labels = prepared["VCF0018a"].map(_strip_numeric_prefix)
        english_mask = language_labels.isna() | language_labels.astype(str).str.contains(
            "English", case=False, na=False
        )
        prepared = prepared.loc[english_mask].copy()
        prepared["VCF0018a"] = "en"
    return prepared


def build_anes_records_from_frame(
    frame: pd.DataFrame,
    *,
    config: TabularSurveySourceConfig,
) -> list:
    prepared = prepare_anes_frame(frame)
    return build_grouped_survey_records(prepared, config=config)


def ingest_anes_survey_records(
    config_path: str | Path = "configs/data/anes.yaml",
    output_path: str | Path = "data/interim/anes_survey_records.jsonl",
) -> list:
    config = TabularSurveySourceConfig.from_yaml(config_path)
    columns = sorted(
        {
            *config.group_keys,
            *(config.population_mapping.values()),
            *(spec.column for spec in config.question_specs),
            *([config.country_column] if config.country_column else []),
            *([config.language_column] if config.language_column else []),
            *([config.year_column] if config.year_column else []),
            *([config.wave_column] if config.wave_column else []),
            *([config.weight_column] if config.weight_column else []),
            *([config.survey_mode_column] if config.survey_mode_column else []),
        }
    )
    frame = load_anes_cumulative_frame(config.source_path, columns=columns)
    records = build_anes_records_from_frame(frame, config=config)
    write_jsonl(output_path, [record.model_dump(mode="json") for record in records])
    return records
