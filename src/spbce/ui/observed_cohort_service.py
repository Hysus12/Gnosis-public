from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spbce.metrics.distributions import js_divergence
from spbce.packs import load_pack_config, load_pack_registry
from spbce.preprocessing.anes import load_anes_cumulative_frame, prepare_anes_frame
from spbce.preprocessing.ess import load_ess_frame, prepare_ess_frame
from spbce.preprocessing.gss import (
    CANONICAL_GSS_QUESTION_FAMILIES,
    DEFAULT_GSS_SURVEY_VARS,
    GssMetadata,
    age_to_band,
    is_valid_label as is_valid_gss_label,
    load_gss_frame,
)
from spbce.preprocessing.tabular_survey import TabularSurveySourceConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
UI_CONFIG_PATH = REPO_ROOT / "configs" / "ui" / "demo_v1.yaml"
GSS_DTA_PATH = REPO_ROOT / "data" / "raw" / "gss" / "extracted" / "gss7224_r3.dta"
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
MIN_MAIN_INSIGHT_RAW_N = 20


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping payload in {path}")
    return payload


@lru_cache(maxsize=1)
def load_demo_ui_config() -> dict[str, Any]:
    return _load_yaml(UI_CONFIG_PATH)


@lru_cache(maxsize=1)
def _pack_lookup() -> dict[str, dict[str, Any]]:
    registry = load_pack_registry(REPO_ROOT / "configs" / "packs" / "registry.yaml")
    lookup: dict[str, dict[str, Any]] = {}
    for entry in registry:
        config = load_pack_config(REPO_ROOT / entry.config_path)
        lookup[entry.pack_id] = {"registry": entry, "config": config}
    return lookup


def _require_pack(pack_id: str) -> dict[str, Any]:
    try:
        return _pack_lookup()[pack_id]
    except KeyError as exc:
        raise ValueError(f"Unknown pack_id: {pack_id}") from exc


def _sanitize_label(value: object, allowlist: set[str] | None = None) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if any(snippet in lowered for snippet in INVALID_LABEL_SNIPPETS):
        return None
    if allowlist is not None and text not in allowlist:
        return None
    return text


def _ordered_options(series: pd.Series, allowlist: list[str] | None = None) -> list[str]:
    if allowlist:
        return [str(value) for value in allowlist]
    if hasattr(series.dtype, "categories"):
        return [str(value) for value in series.dtype.categories if _sanitize_label(value)]
    return sorted({_sanitize_label(value) for value in series if _sanitize_label(value)})


def bucket_answer(question_type: str, option_value: str) -> str:
    if question_type == "ordinal_scale":
        try:
            numeric = int(float(option_value))
        except ValueError:
            return option_value
        if 0 <= numeric <= 3:
            return "low (0-3)"
        if 4 <= numeric <= 6:
            return "mid (4-6)"
        if 7 <= numeric <= 10:
            return "high (7-10)"
    return option_value


def sample_warning_level(raw_n: int) -> str:
    if raw_n < 20:
        return "too_small"
    if raw_n < 50:
        return "directional_only"
    if raw_n < 100:
        return "interpret_with_caution"
    return "ok"


def sample_warning_message(raw_n: int) -> str | None:
    level = sample_warning_level(raw_n)
    if level == "too_small":
        return "Sample too small for main insight display."
    if level == "directional_only":
        return "Directional only."
    if level == "interpret_with_caution":
        return "Interpret with caution."
    return None


def get_supported_dimensions(pack_id: str) -> list[dict[str, str]]:
    ui_config = load_demo_ui_config()
    pack_config = ui_config["packs"].get(pack_id)
    if pack_config is None:
        raise ValueError(f"No demo UI config for {pack_id}")
    dimensions = ui_config["dimensions"]
    return [
        {"key": key, "label": str(dimensions[key]["label"])}
        for key in pack_config.get("supported_dimensions", [])
    ]


def _attach_supported_dimensions(frame: pd.DataFrame, supported_keys: list[str]) -> pd.DataFrame:
    supported = set(supported_keys)
    enriched = frame.copy()
    enriched["is_supported_dimension"] = True
    enriched["supported_dimensions"] = [tuple(supported_keys)] * len(enriched)
    for key in ["survey_year", "survey_wave", "country", "age_band", "gender", "education"]:
        column = f"dimension_supported_{key}"
        enriched[column] = key in supported
    return enriched


def _normalize_gss_gender(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text == "male":
        return "male"
    if text == "female":
        return "female"
    return text or None


def _normalize_gss_education(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _gss_question_text(metadata: GssMetadata, question_var: str) -> str:
    return metadata.variable_labels.get(question_var, question_var)


def _build_gss_analytics_frame() -> pd.DataFrame:
    frame, metadata = load_gss_frame(
        dta_path=GSS_DTA_PATH,
        survey_vars=DEFAULT_GSS_SURVEY_VARS,
        outcome_vars=[],
    )
    frame = frame.copy()
    frame["respondent_id"] = [f"Gno-2.5-GSS:{index}" for index in frame.index]
    rows: list[dict[str, Any]] = []
    for question_var in DEFAULT_GSS_SURVEY_VARS:
        question_family = CANONICAL_GSS_QUESTION_FAMILIES.get(question_var, question_var)
        question_text = _gss_question_text(metadata, question_var)
        option_order = _ordered_options(frame[question_var])
        option_rank = {value: index for index, value in enumerate(option_order)}
        valid_values = frame[question_var].map(_sanitize_label)
        valid_mask = valid_values.notna()
        subset = frame.loc[valid_mask].copy()
        if subset.empty:
            continue
        subset["option_value"] = valid_values.loc[valid_mask].astype(str)
        for row in subset.itertuples(index=False):
            option_value = str(row.option_value)
            rows.append(
                {
                    "pack_id": "Gno-2.5-GSS",
                    "survey_family": "GSS",
                    "survey_wave": str(int(row.year)),
                    "survey_year": str(int(row.year)),
                    "country": "United States",
                    "respondent_id": row.respondent_id,
                    "question_key": question_var,
                    "question_family": question_family,
                    "canonical_question_label": question_family,
                    "original_question_text": question_text,
                    "option_value": option_value,
                    "canonical_option_label": option_value,
                    "original_option_label": option_value,
                    "answer_bucket": bucket_answer("single_choice", option_value),
                    "option_rank": option_rank.get(option_value, len(option_rank)),
                    "raw_weight": float(row.wtssall),
                    "research_only": False,
                    "age_band": age_to_band(row.age),
                    "gender": _normalize_gss_gender(row.sex),
                    "education": _normalize_gss_education(row.degree),
                }
            )
    return pd.DataFrame(rows)


def _build_tabular_analytics_frame(
    *,
    pack_id: str,
    survey_family: str,
    frame: pd.DataFrame,
    question_specs: list[Any],
    weight_column: str,
    country_column: str | None,
    country_fallback: str | None,
    year_column: str | None,
    wave_column: str | None,
    age_column: str,
    gender_column: str,
    education_column: str,
    research_only: bool,
) -> pd.DataFrame:
    working = frame.copy()
    working["respondent_id"] = [f"{pack_id}:{index}" for index in range(len(working))]
    rows: list[dict[str, Any]] = []
    for spec in question_specs:
        option_order = _ordered_options(working[spec.column], spec.option_allowlist)
        option_rank = {value: index for index, value in enumerate(option_order)}
        allowlist = set(spec.option_allowlist or [])
        valid_values = working[spec.column].map(
            lambda value: _sanitize_label(value, allowlist if allowlist else None)
        )
        valid_mask = valid_values.notna()
        subset = working.loc[valid_mask].copy()
        if subset.empty:
            continue
        subset["option_value"] = valid_values.loc[valid_mask].astype(str)
        for row in subset.itertuples(index=False):
            option_value = str(row.option_value)
            country_value = country_fallback
            if country_column:
                raw_country = getattr(row, country_column)
                if raw_country is not None and not pd.isna(raw_country):
                    country_value = str(raw_country)
            survey_year = None
            if year_column:
                value = getattr(row, year_column)
                if value is not None and not pd.isna(value):
                    survey_year = str(value)
            survey_wave = survey_year
            if wave_column:
                value = getattr(row, wave_column)
                if value is not None and not pd.isna(value):
                    survey_wave = str(value)
            rows.append(
                {
                    "pack_id": pack_id,
                    "survey_family": survey_family,
                    "survey_wave": survey_wave,
                    "survey_year": survey_year,
                    "country": country_value,
                    "respondent_id": row.respondent_id,
                    "question_key": spec.question_id,
                    "question_family": spec.question_family or spec.question_id,
                    "canonical_question_label": spec.question_family or spec.question_id,
                    "original_question_text": spec.question_text,
                    "option_value": option_value,
                    "canonical_option_label": option_value,
                    "original_option_label": option_value,
                    "answer_bucket": bucket_answer(spec.question_type, option_value),
                    "option_rank": option_rank.get(option_value, len(option_rank)),
                    "raw_weight": float(getattr(row, weight_column)),
                    "research_only": research_only,
                    "age_band": getattr(row, age_column),
                    "gender": getattr(row, gender_column),
                    "education": getattr(row, education_column),
                }
            )
    return pd.DataFrame(rows)


def _build_anes_analytics_frame() -> pd.DataFrame:
    config = TabularSurveySourceConfig.from_yaml(REPO_ROOT / "configs" / "data" / "anes.yaml")
    columns = sorted(
        {
            *config.group_keys,
            *(config.population_mapping.values()),
            *(spec.column for spec in config.question_specs),
            *([config.year_column] if config.year_column else []),
            *([config.wave_column] if config.wave_column else []),
            *([config.weight_column] if config.weight_column else []),
            *([config.language_column] if config.language_column else []),
        }
    )
    frame = load_anes_cumulative_frame(config.source_path, columns=columns)
    prepared = prepare_anes_frame(frame)
    return _build_tabular_analytics_frame(
        pack_id="Gno-2.5-ANES",
        survey_family="ANES",
        frame=prepared,
        question_specs=config.question_specs,
        weight_column=config.weight_column or "weight",
        country_column=None,
        country_fallback=str(config.country or "United States"),
        year_column=config.year_column,
        wave_column=config.wave_column,
        age_column=config.population_mapping["age_band"],
        gender_column=config.population_mapping["gender"],
        education_column=config.population_mapping["education"],
        research_only=False,
    )


def _build_ess_analytics_frame() -> pd.DataFrame:
    frame, config = load_ess_frame(REPO_ROOT / "configs" / "data" / "ess.yaml")
    prepared = prepare_ess_frame(frame)
    return _build_tabular_analytics_frame(
        pack_id="Gno-2.5-ESS",
        survey_family="ESS",
        frame=prepared,
        question_specs=config.question_specs,
        weight_column=config.weight_column,
        country_column="country",
        country_fallback=None,
        year_column="survey_year",
        wave_column="survey_wave",
        age_column="age_band",
        gender_column="gender",
        education_column="education",
        research_only=True,
    )


@lru_cache(maxsize=8)
def load_pack_analytics_frame(pack_id: str) -> pd.DataFrame:
    pack_meta = _require_pack(pack_id)
    ui_config = load_demo_ui_config()
    supported_dimensions = ui_config["packs"][pack_id]["supported_dimensions"]
    if pack_id == "Gno-2.5-GSS":
        frame = _build_gss_analytics_frame()
    elif pack_id == "Gno-2.5-ANES":
        frame = _build_anes_analytics_frame()
    elif pack_id == "Gno-2.5-ESS":
        frame = _build_ess_analytics_frame()
    else:
        raise ValueError(f"Pack is not enabled for demo UI v1: {pack_id}")
    frame = _attach_supported_dimensions(frame, supported_dimensions)
    frame["research_only"] = bool(pack_meta["registry"].pack_status == "research_only")
    return frame


def _ensure_single_pack(frame: pd.DataFrame, pack_id: str) -> None:
    pack_ids = {str(value) for value in frame["pack_id"].dropna().unique()}
    if pack_ids != {pack_id}:
        raise ValueError("within-pack only analytics are required for demo UI v1")


def _filter_by_supported_dimension(frame: pd.DataFrame, dimension_key: str) -> pd.DataFrame:
    if f"dimension_supported_{dimension_key}" not in frame.columns:
        raise ValueError(f"Unknown dimension key: {dimension_key}")
    if not bool(frame[f"dimension_supported_{dimension_key}"].iloc[0]):
        raise ValueError(f"Unsupported dimension for pack: {dimension_key}")
    return frame


def get_dimension_values(pack_id: str, dimension_key: str) -> list[str]:
    frame = _filter_by_supported_dimension(load_pack_analytics_frame(pack_id), dimension_key)
    return sorted(
        {
            str(value)
            for value in frame[dimension_key].dropna().tolist()
            if str(value).strip()
        }
    )


def question_family_options(frame: pd.DataFrame, question_family: str) -> list[str]:
    subset = frame.loc[frame["question_family"] == question_family, ["answer_bucket", "option_rank"]]
    if subset.empty:
        return []
    return (
        subset.sort_values(["option_rank", "answer_bucket"], kind="stable")["answer_bucket"]
        .drop_duplicates()
        .tolist()
    )


def build_cohort(frame: pd.DataFrame, question_family: str, answer_bucket: str) -> pd.DataFrame:
    subset = frame.loc[
        (frame["question_family"] == question_family) & (frame["answer_bucket"] == answer_bucket)
    ].copy()
    return subset


def _ordered_question_options(frame: pd.DataFrame, question_family: str) -> list[tuple[str, int]]:
    subset = frame.loc[frame["question_family"] == question_family, ["option_value", "option_rank"]]
    ordered = subset.drop_duplicates().sort_values(["option_rank", "option_value"], kind="stable")
    return [(str(row.option_value), int(row.option_rank)) for row in ordered.itertuples(index=False)]


def _distribution(frame: pd.DataFrame, ordered_options: list[tuple[str, int]]) -> dict[str, Any]:
    if not ordered_options:
        return {
            "distribution": [],
            "raw_n": 0,
            "weighted_n": 0.0,
            "top_option": None,
        }
    counts = (
        frame.groupby(["option_value", "option_rank"], observed=True)["raw_weight"].sum().to_dict()
        if not frame.empty
        else {}
    )
    weighted_total = float(sum(float(value) for value in counts.values()))
    distribution = [
        {
            "option": option,
            "weight": float(counts.get((option, rank), 0.0)),
            "probability": float(counts.get((option, rank), 0.0) / weighted_total)
            if weighted_total > 0
            else 0.0,
        }
        for option, rank in ordered_options
    ]
    top_option = max(distribution, key=lambda entry: entry["probability"])["option"]
    return {
        "distribution": distribution,
        "raw_n": int(frame["respondent_id"].nunique()),
        "weighted_n": float(frame["raw_weight"].sum()),
        "top_option": top_option,
    }


def compute_weighted_baseline_distribution(frame: pd.DataFrame, question_family: str) -> dict[str, Any]:
    ordered_options = _ordered_question_options(frame, question_family)
    return _distribution(frame.loc[frame["question_family"] == question_family].copy(), ordered_options)


def compute_weighted_cohort_distribution(
    frame: pd.DataFrame,
    cohort_respondent_ids: pd.Series | list[str],
    question_family: str,
) -> dict[str, Any]:
    cohort_ids = set(str(value) for value in cohort_respondent_ids)
    ordered_options = _ordered_question_options(frame, question_family)
    subset = frame.loc[
        frame["respondent_id"].astype(str).isin(cohort_ids) & (frame["question_family"] == question_family)
    ].copy()
    return _distribution(subset, ordered_options)


def _natural_language_summary(
    cohort_top_option: str | None,
    baseline_top_option: str | None,
    absolute_gap: float,
    divergence: float,
) -> str:
    if cohort_top_option is None or baseline_top_option is None:
        return "No stable comparison is available for this question."
    if divergence < 0.03:
        return "This cohort looks similar to the pack baseline on this question."
    if cohort_top_option == baseline_top_option and absolute_gap >= 0.1:
        return f"This cohort leans more strongly toward {cohort_top_option} than the pack baseline."
    if cohort_top_option != baseline_top_option:
        return f"This cohort shifts from baseline {baseline_top_option} toward {cohort_top_option}."
    return "This cohort differs from the pack baseline, but not by a large margin."


def compute_top_differences(
    frame: pd.DataFrame,
    *,
    pack_id: str,
    question_family: str,
    answer_bucket: str,
) -> list[dict[str, Any]]:
    _ensure_single_pack(frame, pack_id)
    cohort = build_cohort(frame, question_family, answer_bucket)
    cohort_ids = cohort["respondent_id"].drop_duplicates()
    cohort_raw_n = int(cohort_ids.shape[0])
    if sample_warning_level(cohort_raw_n) == "too_small":
        return []
    rows: list[dict[str, Any]] = []
    for candidate_family in sorted(frame["question_family"].dropna().unique()):
        if candidate_family == question_family:
            continue
        baseline = compute_weighted_baseline_distribution(frame, candidate_family)
        cohort_distribution = compute_weighted_cohort_distribution(frame, cohort_ids, candidate_family)
        if not baseline["distribution"] or not cohort_distribution["distribution"]:
            continue
        baseline_probs = [entry["probability"] for entry in baseline["distribution"]]
        cohort_probs = [entry["probability"] for entry in cohort_distribution["distribution"]]
        top_option = str(cohort_distribution["top_option"])
        baseline_prob_by_option = {
            entry["option"]: entry["probability"] for entry in baseline["distribution"]
        }
        cohort_prob_by_option = {
            entry["option"]: entry["probability"] for entry in cohort_distribution["distribution"]
        }
        absolute_gap = abs(
            float(cohort_prob_by_option.get(top_option, 0.0))
            - float(baseline_prob_by_option.get(top_option, 0.0))
        )
        divergence = float(js_divergence(cohort_probs, baseline_probs))
        question_rows = frame.loc[frame["question_family"] == candidate_family]
        rows.append(
            {
                "question_family": candidate_family,
                "question": str(question_rows["original_question_text"].iloc[0]),
                "cohort_top_option": top_option,
                "baseline_top_option": baseline["top_option"],
                "absolute_gap": absolute_gap,
                "divergence": divergence,
                "summary": _natural_language_summary(
                    top_option,
                    baseline["top_option"],
                    absolute_gap,
                    divergence,
                ),
            }
        )
    return sorted(rows, key=lambda row: row["divergence"], reverse=True)


def build_evidence_rows(
    frame: pd.DataFrame,
    *,
    pack_id: str,
    question_family: str,
    answer_bucket: str,
) -> list[dict[str, Any]]:
    _ensure_single_pack(frame, pack_id)
    cohort = build_cohort(frame, question_family, answer_bucket)
    cohort_ids = cohort["respondent_id"].drop_duplicates()
    evidence_rows: list[dict[str, Any]] = []
    for difference in compute_top_differences(
        frame,
        pack_id=pack_id,
        question_family=question_family,
        answer_bucket=answer_bucket,
    ):
        candidate_family = str(difference["question_family"])
        baseline = compute_weighted_baseline_distribution(frame, candidate_family)
        cohort_distribution = compute_weighted_cohort_distribution(frame, cohort_ids, candidate_family)
        question_rows = frame.loc[frame["question_family"] == candidate_family]
        metadata = {
            "pack_id": pack_id,
            "survey_year_range": _value_range(question_rows["survey_year"]),
            "survey_wave_range": _value_range(question_rows["survey_wave"]),
            "country_scope": _country_scope(question_rows["country"]),
            "question_family": candidate_family,
        }
        evidence_rows.append(
            {
                **difference,
                "original_question": str(question_rows["original_question_text"].iloc[0]),
                "original_options": [entry["option"] for entry in baseline["distribution"]],
                "cohort_distribution": cohort_distribution["distribution"],
                "baseline_distribution": baseline["distribution"],
                "raw_n": int(cohort_distribution["raw_n"]),
                "weighted_n": float(cohort_distribution["weighted_n"]),
                "source_metadata": metadata,
            }
        )
    return evidence_rows


def _value_range(series: pd.Series) -> str:
    values = [str(value) for value in series.dropna().tolist() if str(value).strip()]
    if not values:
        return "n/a"
    ordered = sorted(set(values))
    if len(ordered) == 1:
        return ordered[0]
    return f"{ordered[0]}-{ordered[-1]}"


def _country_scope(series: pd.Series) -> str:
    values = [str(value) for value in series.dropna().tolist() if str(value).strip()]
    unique_values = sorted(set(values))
    if not unique_values:
        return "n/a"
    if len(unique_values) == 1:
        return unique_values[0]
    return f"{len(unique_values)} countries"


def pack_summary(pack_id: str) -> dict[str, Any]:
    pack_meta = _require_pack(pack_id)
    frame = load_pack_analytics_frame(pack_id)
    respondent_frame = frame.drop_duplicates("respondent_id")
    return {
        "pack_id": pack_id,
        "name": pack_meta["config"].name,
        "survey_family": pack_meta["config"].family_label,
        "survey_year_range": _value_range(respondent_frame["survey_year"]),
        "country_range": _country_scope(respondent_frame["country"]),
        "total_available_sample_size": int(respondent_frame["respondent_id"].nunique()),
        "question_family_count": int(frame["question_family"].nunique()),
        "available_dimensions": get_supported_dimensions(pack_id),
        "research_only": bool(pack_meta["registry"].pack_status == "research_only"),
        "support_boundary": list(pack_meta["config"].support_boundary),
    }


def preset_scenarios(pack_id: str) -> list[dict[str, str]]:
    return list(load_demo_ui_config()["packs"][pack_id].get("presets", []))
