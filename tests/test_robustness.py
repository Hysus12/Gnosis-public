from __future__ import annotations

from spbce.metrics.robustness import (
    aligned_option_distribution,
    light_paraphrase_question,
    option_permutation_drift,
    stable_option_wording,
    summarize_js_drifts,
)


def test_light_paraphrase_question_changes_supported_patterns() -> None:
    question = "How important is low price?"
    assert light_paraphrase_question(question) == "how much does low price?"


def test_stable_option_wording_normalizes_symbolic_variants() -> None:
    assert stable_option_wording("Agree/Disagree & unsure") == "Agree / Disagree and unsure"


def test_aligned_option_distribution_restores_original_order() -> None:
    aligned = aligned_option_distribution(
        ["Yes", "No", "Maybe"],
        ["Maybe", "Yes", "No"],
        [0.2, 0.5, 0.3],
    )
    assert aligned == [0.5, 0.3, 0.2]


def test_summarize_js_drifts_reports_median_and_mean() -> None:
    summary = summarize_js_drifts([0.02, 0.01, 0.03])
    assert summary.median_js_drift == 0.02
    assert summary.mean_js_drift == 0.02
    assert summary.example_count == 3


def test_option_permutation_drift_is_zero_for_identical_distributions() -> None:
    assert option_permutation_drift([0.7, 0.3], [0.7, 0.3]) == 0.0
