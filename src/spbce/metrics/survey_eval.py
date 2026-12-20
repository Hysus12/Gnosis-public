from __future__ import annotations

from collections import defaultdict
from math import floor
from typing import Any

import numpy as np

from spbce.metrics.distributions import (
    bootstrap_confidence_interval,
    classwise_expected_calibration_error,
    expected_calibration_error,
    js_divergence,
    multiclass_brier_score,
    negative_log_likelihood,
    probability_mae,
    probability_rmse,
    safe_kl_divergence,
    top_option_accuracy,
)
from spbce.ood.heuristics import SupportScoreOodDetector, TfidfOodDetector
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord


def request_from_record(record: SurveyRecord) -> PredictSurveyRequest:
    return PredictSurveyRequest(
        question_text=record.question_text,
        options=record.options,
        population_text=record.population_text,
        population_struct=record.population_struct,
        context={
            "product_category": record.domain,
            "market_metadata": {
                "survey_family": record.survey_family,
                "question_family": record.question_family,
                "survey_wave": record.survey_wave,
                "source_language": record.source_language,
                "translation_source": record.translation_source,
            },
        },
    )


def _pearson_correlation(x_values: list[float], y_values: list[float]) -> float:
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return 0.0
    x_array = np.asarray(x_values, dtype=float)
    y_array = np.asarray(y_values, dtype=float)
    x_std = float(x_array.std())
    y_std = float(y_array.std())
    if x_std <= 0 or y_std <= 0:
        return 0.0
    return float(np.corrcoef(x_array, y_array)[0, 1])


def _rank(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(ordered):
        end = position + 1
        while end < len(ordered) and ordered[end][1] == ordered[position][1]:
            end += 1
        average_rank = (position + end - 1) / 2.0
        for index in range(position, end):
            ranks[ordered[index][0]] = average_rank
        position = end
    return ranks


def uncertainty_summary(
    js_values: list[float],
    uncertainty_scores: list[float],
) -> dict[str, float]:
    if not js_values:
        return {
            "spearman_like": 0.0,
            "pearson": 0.0,
            "lowest_decile_js": 0.0,
            "highest_decile_js": 0.0,
            "high_low_ratio": 0.0,
        }
    ordered_pairs = sorted(zip(uncertainty_scores, js_values, strict=True), key=lambda item: item[0])
    bucket_size = max(1, floor(len(ordered_pairs) * 0.1))
    lowest_decile = [value for _, value in ordered_pairs[:bucket_size]]
    highest_decile = [value for _, value in ordered_pairs[-bucket_size:]]
    lowest_decile_js = float(sum(lowest_decile) / len(lowest_decile))
    highest_decile_js = float(sum(highest_decile) / len(highest_decile))
    ratio = highest_decile_js / max(lowest_decile_js, 1e-8)
    return {
        "spearman_like": _pearson_correlation(_rank(uncertainty_scores), _rank(js_values)),
        "pearson": _pearson_correlation(uncertainty_scores, js_values),
        "lowest_decile_js": lowest_decile_js,
        "highest_decile_js": highest_decile_js,
        "high_low_ratio": float(ratio),
    }


def _worst_slice_summary(records: list[SurveyRecord], js_values: list[float]) -> dict[str, float | str]:
    grouped_scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record, value in zip(records, js_values, strict=True):
        grouped_scores[("question_family", record.question_family or record.question_id)].append(value)
        grouped_scores[("population_signature", record.population_signature())].append(value)
        grouped_scores[("country", record.country or "unknown")].append(value)
        grouped_scores[("survey_family", record.survey_family or record.dataset_id)].append(value)
        grouped_scores[("source_language", record.source_language or record.language or "unknown")].append(value)
    if not grouped_scores:
        return {"value": 0.0, "slice_name": "none", "slice_value": "none"}
    slice_name, slice_value = max(
        grouped_scores,
        key=lambda key: sum(grouped_scores[key]) / len(grouped_scores[key]),
    )
    values = grouped_scores[(slice_name, slice_value)]
    return {
        "value": float(sum(values) / len(values)),
        "slice_name": slice_name,
        "slice_value": slice_value,
    }


def _per_slice_results(records: list[SurveyRecord], js_values: list[float]) -> dict[str, dict[str, float]]:
    grouped_scores: dict[str, dict[str, list[float]]] = {
        "question_family": defaultdict(list),
        "country": defaultdict(list),
        "source_language": defaultdict(list),
        "survey_family": defaultdict(list),
    }
    for record, value in zip(records, js_values, strict=True):
        grouped_scores["question_family"][record.question_family or record.question_id].append(value)
        grouped_scores["country"][record.country or "unknown"].append(value)
        grouped_scores["source_language"][record.source_language or record.language or "unknown"].append(value)
        grouped_scores["survey_family"][record.survey_family or record.dataset_id].append(value)
    return {
        grouping: {
            key: float(sum(values) / len(values))
            for key, values in sorted(groups.items())
        }
        for grouping, groups in grouped_scores.items()
    }


def _coverage_vs_risk(
    js_values: list[float],
    risk_scores: list[float],
) -> list[dict[str, float]]:
    if not js_values:
        return []
    thresholds = [0.25, 0.5, 0.75, 0.9]
    rows = []
    for threshold in thresholds:
        selected = [value for value, risk in zip(js_values, risk_scores, strict=True) if risk <= threshold]
        coverage = len(selected) / len(js_values)
        rows.append(
            {
                "risk_threshold": threshold,
                "coverage": float(coverage),
                "mean_js": float(sum(selected) / len(selected)) if selected else 0.0,
            }
        )
    return rows


def evaluate_predictions(
    records: list[SurveyRecord],
    predictor_name: str,
    predictor: Any,
    *,
    support_detector: SupportScoreOodDetector | TfidfOodDetector | None = None,
) -> dict[str, Any]:
    per_metric: dict[str, list[float]] = {
        "js_divergence": [],
        "safe_kl_divergence": [],
        "probability_mae": [],
        "probability_rmse": [],
        "top_option_accuracy": [],
        "nll": [],
        "brier": [],
        "ece": [],
        "classwise_ece": [],
    }
    uncertainty_scores: list[float] = []
    risk_scores: list[float] = []
    support_tier_counts: dict[str, int] = defaultdict(int)
    calibration_bucket_counts: dict[str, int] = defaultdict(int)
    ood_count = 0
    batch_predictions = (
        predictor.predict_records(records)
        if hasattr(predictor, "predict_records")
        else {}
    )
    for record in records:
        request = request_from_record(record)
        predicted = (
            batch_predictions.get(record.record_id)
            if batch_predictions
            else predictor.predict_proba(request)
        )
        if predicted is None:
            predicted = predictor.predict_proba(request)
        observed = record.observed_distribution
        per_metric["js_divergence"].append(js_divergence(predicted, observed))
        per_metric["safe_kl_divergence"].append(safe_kl_divergence(predicted, observed))
        per_metric["probability_mae"].append(probability_mae(predicted, observed))
        per_metric["probability_rmse"].append(probability_rmse(predicted, observed))
        per_metric["top_option_accuracy"].append(top_option_accuracy(predicted, observed))
        per_metric["nll"].append(negative_log_likelihood(predicted, observed))
        per_metric["brier"].append(multiclass_brier_score(predicted, observed))
        per_metric["ece"].append(expected_calibration_error(predicted, observed))
        per_metric["classwise_ece"].append(classwise_expected_calibration_error(predicted, observed))
        model_uncertainty = float(1.0 - max(predicted))
        risk_score = model_uncertainty
        if support_detector is not None:
            if isinstance(support_detector, SupportScoreOodDetector):
                assessment = support_detector.assess(request, model_uncertainty=model_uncertainty)
            else:
                assessment = support_detector.assess(request)
            uncertainty_scores.append(float(assessment.uncertainty_percentile))
            risk_score = float(assessment.score)
            risk_scores.append(risk_score)
            support_tier_counts[assessment.support_tier] += 1
            calibration_bucket_counts[assessment.calibration_bucket] += 1
            ood_count += int(assessment.ood_flag)
        else:
            uncertainty_scores.append(model_uncertainty)
            risk_scores.append(model_uncertainty)
    worst_slice = _worst_slice_summary(records, per_metric["js_divergence"])
    support_summary = {
        "ood_rate": float(ood_count / len(records)) if records else 0.0,
        "abstain_candidate_rate": float(support_tier_counts["low_support"] / len(records))
        if records
        else 0.0,
    }
    return {
        "predictor": predictor_name,
        **{
            metric_name: float(sum(values) / len(values)) if values else 0.0
            for metric_name, values in per_metric.items()
        },
        "worst_slice_js": worst_slice["value"],
        "worst_slice_name": worst_slice["slice_name"],
        "worst_slice_value": worst_slice["slice_value"],
        "bootstrap_ci": {
            metric_name: bootstrap_confidence_interval(values)
            for metric_name, values in per_metric.items()
        },
        "uncertainty_ranking": uncertainty_summary(
            per_metric["js_divergence"],
            uncertainty_scores,
        ),
        "support_summary": support_summary,
        "support_tier_counts": dict(support_tier_counts),
        "calibration_bucket_counts": dict(calibration_bucket_counts),
        "coverage_vs_risk": _coverage_vs_risk(per_metric["js_divergence"], risk_scores),
        "per_slice_results": _per_slice_results(records, per_metric["js_divergence"]),
    }
