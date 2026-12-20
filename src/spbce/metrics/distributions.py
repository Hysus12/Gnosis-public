from __future__ import annotations

import math

import numpy as np

EPSILON = 1e-8


def normalize_distribution(values: list[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    array = np.clip(array, 0.0, None)
    total = float(array.sum())
    if total <= 0:
        return np.full_like(array, 1.0 / max(len(array), 1), dtype=float)
    return array / total


def safe_kl_divergence(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(np.sum(p_array * np.log((p_array + EPSILON) / (q_array + EPSILON))))


def js_divergence(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    midpoint = 0.5 * (p_array + q_array)
    return 0.5 * safe_kl_divergence(p_array, midpoint) + 0.5 * safe_kl_divergence(q_array, midpoint)


def probability_mae(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(np.mean(np.abs(p_array - q_array)))


def probability_rmse(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(math.sqrt(np.mean((p_array - q_array) ** 2)))


def top_option_accuracy(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(int(np.argmax(p_array) == np.argmax(q_array)))


def negative_log_likelihood(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(-np.sum(q_array * np.log(p_array + EPSILON)))


def multiclass_brier_score(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    return float(np.mean((p_array - q_array) ** 2))


def expected_calibration_error(
    p: list[float] | np.ndarray,
    q: list[float] | np.ndarray,
    num_bins: int = 10,
) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    confidence = float(np.max(p_array))
    observed = float(q_array[int(np.argmax(p_array))])
    bin_index = min(num_bins - 1, int(confidence * num_bins))
    bin_totals = np.zeros(num_bins, dtype=float)
    bin_gaps = np.zeros(num_bins, dtype=float)
    bin_totals[bin_index] += 1.0
    bin_gaps[bin_index] += abs(confidence - observed)
    return float(bin_gaps.sum() / max(bin_totals.sum(), 1.0))


def classwise_expected_calibration_error(
    p: list[float] | np.ndarray,
    q: list[float] | np.ndarray,
    num_bins: int = 10,
) -> float:
    p_array = normalize_distribution(p)
    q_array = normalize_distribution(q)
    class_errors: list[float] = []
    for predicted_probability, observed_probability in zip(p_array, q_array, strict=True):
        bin_index = min(num_bins - 1, int(float(predicted_probability) * num_bins))
        del bin_index
        class_errors.append(abs(float(predicted_probability) - float(observed_probability)))
    return float(sum(class_errors) / len(class_errors)) if class_errors else 0.0


def bootstrap_confidence_interval(
    values: list[float],
    num_bootstrap: int = 200,
    random_state: int = 42,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0}
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(random_state)
    samples = []
    for _ in range(num_bootstrap):
        indices = rng.integers(0, len(array), size=len(array))
        samples.append(float(array[indices].mean()))
    return {
        "mean": float(array.mean()),
        "lower": float(np.quantile(samples, lower_quantile)),
        "upper": float(np.quantile(samples, upper_quantile)),
    }
