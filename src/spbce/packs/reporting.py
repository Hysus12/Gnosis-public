from __future__ import annotations

from pathlib import Path
from typing import Any

from spbce.packs.config import PackConfig


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def summarize_pack_benchmark(
    pack: PackConfig,
    split_reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidate_rows: list[dict[str, Any]] = []
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for split_name, payload in split_reports.items():
        for row in payload.get("results", []):
            predictor = str(row["predictor"])
            by_variant.setdefault(predictor, []).append({"split": split_name, **row})

    for variant in pack.enabled_variants:
        rows = by_variant.get(variant.variant_id, [])
        if not rows:
            continue
        mean_js = _mean([float(row["js_divergence"]) for row in rows])
        mean_worst_slice = _mean([float(row["worst_slice_js"]) for row in rows])
        mean_nll = _mean([float(row["nll"]) for row in rows])
        mean_ece = _mean([float(row["ece"]) for row in rows])
        worst_split = max(rows, key=lambda row: float(row["js_divergence"]))
        score = mean_js + (0.4 * float(worst_split["js_divergence"])) + (0.3 * mean_worst_slice) + (0.1 * mean_ece) + (0.05 * mean_nll)
        candidate_rows.append(
            {
                "variant_id": variant.variant_id,
                "display_name": variant.resolved_name,
                "trainer": variant.trainer,
                "backend": variant.backend,
                "calibrated": variant.calibrated,
                "shippable_candidate": variant.shippable_candidate,
                "research_candidate": variant.research_candidate,
                "split_count": len(rows),
                "mean_js_divergence": mean_js,
                "worst_split_js_divergence": float(worst_split["js_divergence"]),
                "worst_split_name": worst_split["split"],
                "mean_worst_slice_js": mean_worst_slice,
                "mean_nll": mean_nll,
                "mean_ece": mean_ece,
                "mean_top_option_accuracy": _mean(
                    [float(row["top_option_accuracy"]) for row in rows]
                ),
                "mean_abstain_candidate_rate": _mean(
                    [
                        float(row.get("support_summary", {}).get("abstain_candidate_rate", 0.0))
                        for row in rows
                    ]
                ),
                "selection_score": float(score),
                "per_split": [
                    {
                        "split": row["split"],
                        "js_divergence": float(row["js_divergence"]),
                        "worst_slice_js": float(row["worst_slice_js"]),
                        "ece": float(row["ece"]),
                        "nll": float(row["nll"]),
                    }
                    for row in rows
                ],
            }
        )

    calibration_pairs = []
    for variant in candidate_rows:
        if not variant["calibrated"]:
            continue
        raw_variant = next(
            (
                row
                for row in candidate_rows
                if row["trainer"] == variant["trainer"]
                and row["backend"] == variant["backend"]
                and not row["calibrated"]
            ),
            None,
        )
        calibration_pairs.append(
            {
                "variant_id": variant["variant_id"],
                "raw_variant_id": raw_variant["variant_id"] if raw_variant else None,
                "js_delta": (
                    float(variant["mean_js_divergence"]) - float(raw_variant["mean_js_divergence"])
                    if raw_variant
                    else 0.0
                ),
            }
        )

    return {
        "pack_id": pack.pack_id,
        "pack_slug": pack.pack_slug,
        "status": "benchmarked",
        "benchmark_status": "benchmarked",
        "task_type": pack.task_type,
        "task_family": pack.task_family,
        "split_count": len(split_reports),
        "splits": split_reports,
        "candidate_summary": sorted(candidate_rows, key=lambda row: row["selection_score"]),
        "calibration_pairs": calibration_pairs,
    }


def build_pack_benchmark_markdown(pack: PackConfig, summary: dict[str, Any]) -> str:
    lines = [
        f"# {pack.pack_id} benchmark summary",
        "",
        f"- Task type: `{pack.task_type}`",
        f"- Benchmark status: `{summary['benchmark_status']}`",
        f"- Split count: `{summary['split_count']}`",
        f"- Geography: `{', '.join(pack.geography)}`",
        f"- Language: `{', '.join(pack.language)}`",
        "",
        "| variant | mean JS | worst split JS | mean worst-slice JS | mean ECE | mean top-option acc | shippable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary.get("candidate_summary", []):
        lines.append(
            "| {variant_id} | {mean_js_divergence:.4f} | {worst_split_js_divergence:.4f} | {mean_worst_slice_js:.4f} | {mean_ece:.4f} | {mean_top_option_accuracy:.4f} | {shippable_candidate} |".format(
                **row
            )
        )
    lines.extend(["", "## Split winners", ""])
    for split_name, payload in summary.get("splits", {}).items():
        results = payload.get("results", [])
        if not results:
            continue
        winner = min(results, key=lambda row: float(row["js_divergence"]))
        lines.append(
            f"- `{split_name}`: `{winner['predictor']}` won with JS `{float(winner['js_divergence']):.4f}` and worst-slice JS `{float(winner['worst_slice_js']):.4f}`"
        )
    return "\n".join(lines)


def build_pack_scaffold_markdown(pack: PackConfig, reason: str) -> str:
    lines = [
        f"# {pack.pack_id} scaffold status",
        "",
        f"- Availability: `{pack.availability_status}`",
        f"- Benchmark status: `{pack.benchmark_status}`",
        f"- Task type: `{pack.task_type}`",
        f"- Reason: {reason}",
        "",
    ]
    if pack.data_access_notes:
        lines.append("## Data access notes")
        lines.append("")
        lines.extend(f"- {note}" for note in pack.data_access_notes)
        lines.append("")
    if pack.todos:
        lines.append("## TODO")
        lines.append("")
        lines.extend(f"- {note}" for note in pack.todos)
    return "\n".join(lines)


def build_family_packs_status_markdown(status_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Family packs status report v1",
        "",
        "| pack | runnable now | benchmark status | research best | shippable best | recommendation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in status_rows:
        lines.append(
            "| {pack_id} | {runnable_now} | {benchmark_status} | {research_best} | {shippable_best} | {recommendation} |".format(
                **row
            )
        )
    return "\n".join(lines)


def write_markdown(path: str | Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
