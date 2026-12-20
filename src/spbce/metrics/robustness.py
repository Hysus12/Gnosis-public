from __future__ import annotations

import re
from dataclasses import dataclass

from spbce.metrics.distributions import js_divergence


PARAPHRASE_REPLACEMENTS = [
    (re.compile(r"\bdo you\b", flags=re.IGNORECASE), "would you"),
    (re.compile(r"\bhow important is\b", flags=re.IGNORECASE), "how much does"),
    (re.compile(r"\bcan people\b", flags=re.IGNORECASE), "would you say people"),
    (re.compile(r"\bmost people\b", flags=re.IGNORECASE), "people in general"),
]


def light_paraphrase_question(question_text: str) -> str:
    paraphrased = question_text
    for pattern, replacement in PARAPHRASE_REPLACEMENTS:
        updated = pattern.sub(replacement, paraphrased, count=1)
        if updated != paraphrased:
            return updated
    return f"In your view, {question_text[0].lower() + question_text[1:]}" if question_text else question_text


def stable_option_wording(option_text: str) -> str:
    if not option_text:
        return option_text
    return option_text.replace("&", "and").replace("/", " / ").strip()


def aligned_option_distribution(
    original_options: list[str],
    perturbed_options: list[str],
    perturbed_distribution: list[float],
) -> list[float]:
    return [
        perturbed_distribution[perturbed_options.index(option)]
        for option in original_options
    ]


@dataclass(slots=True)
class RobustnessSummary:
    median_js_drift: float
    mean_js_drift: float
    example_count: int


def summarize_js_drifts(values: list[float]) -> RobustnessSummary:
    if not values:
        return RobustnessSummary(median_js_drift=0.0, mean_js_drift=0.0, example_count=0)
    ordered = sorted(values)
    return RobustnessSummary(
        median_js_drift=float(ordered[len(ordered) // 2]),
        mean_js_drift=float(sum(values) / len(values)),
        example_count=len(values),
    )


def option_permutation_drift(
    original_distribution: list[float],
    permuted_distribution_aligned: list[float],
) -> float:
    return js_divergence(original_distribution, permuted_distribution_aligned)
