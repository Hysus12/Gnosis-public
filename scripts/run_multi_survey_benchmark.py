from __future__ import annotations

import argparse
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from spbce.utils.io import read_json, write_json

PRIMARY_PREDICTORS = [
    "majority_distribution",
    "simple_supervised_calibrated",
    "embedding_catboost",
    "embedding_catboost_calibrated",
]
STANDARD_SPLITS = [
    "group_aware",
    "temporal",
    "held_out_question_family",
    "held_out_population",
]


def _run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _bootstrap_ci(values: list[float], *, seed: int = 42, num_samples: int = 2000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    if len(array) == 1:
        return [float(array[0]), float(array[0])]
    samples = [
        float(rng.choice(array, size=len(array), replace=True).mean()) for _ in range(num_samples)
    ]
    return [float(np.quantile(samples, 0.05)), float(np.quantile(samples, 0.95))]


def _row_by_predictor(report_path: Path) -> dict[str, dict[str, object]]:
    payload = read_json(report_path)
    return {str(row["predictor"]): row for row in payload["results"]}


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _collect_family_manifest_paths(
    bundle_manifest: dict[str, object],
    family_name: str,
) -> dict[str, Path]:
    family_paths = bundle_manifest["split_family_paths"][family_name]
    return {slug: Path(path) for slug, path in family_paths.items()}


def _collect_standard_manifest_paths(bundle_manifest: dict[str, object]) -> dict[str, Path]:
    return {
        strategy: Path(bundle_manifest["split_manifest_paths"][strategy]) for strategy in STANDARD_SPLITS
    }


def _family_summary(
    family_name: str,
    reports: dict[str, Path],
) -> dict[str, object]:
    predictor_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    holdout_rows: dict[str, dict[str, object]] = {}
    for slug, report_path in reports.items():
        rows = _row_by_predictor(report_path)
        holdout_rows[slug] = rows
        for predictor, row in rows.items():
            predictor_rows[predictor].append(row)

    summary_rows: list[dict[str, object]] = []
    for predictor, rows in sorted(predictor_rows.items()):
        js_values = [float(row["js_divergence"]) for row in rows]
        worst_slice_values = [float(row["worst_slice_js"]) for row in rows]
        nll_values = [float(row["nll"]) for row in rows]
        brier_values = [float(row["brier"]) for row in rows]
        ece_values = [float(row["ece"]) for row in rows]
        ratios = [
            float(row["uncertainty_ranking"]["high_low_ratio"])
            for row in rows
            if isinstance(row.get("uncertainty_ranking"), dict)
        ]
        support_rates = [
            float(row["support_summary"]["abstain_candidate_rate"])
            for row in rows
            if isinstance(row.get("support_summary"), dict)
        ]
        worst_holdout = max(rows, key=lambda row: float(row["js_divergence"]))
        summary_rows.append(
            {
                "predictor": predictor,
                "holdout_count": len(rows),
                "mean_js": _mean(js_values),
                "mean_js_ci_90": _bootstrap_ci(js_values),
                "max_holdout_js": float(worst_holdout["js_divergence"]),
                "max_holdout_slug": next(
                    slug for slug, slug_rows in holdout_rows.items() if slug_rows[predictor] is worst_holdout
                ),
                "mean_worst_slice_js": _mean(worst_slice_values),
                "max_worst_slice_js": max(worst_slice_values) if worst_slice_values else 0.0,
                "mean_nll": _mean(nll_values),
                "mean_brier": _mean(brier_values),
                "mean_ece": _mean(ece_values),
                "median_uncertainty_ratio": float(statistics.median(ratios)) if ratios else 0.0,
                "mean_abstain_candidate_rate": _mean(support_rates),
            }
        )
    return {
        "family": family_name,
        "holdout_reports": {slug: str(path) for slug, path in reports.items()},
        "summary_rows": summary_rows,
    }


def _write_markdown_summary(path: Path, payload: dict[str, object]) -> None:
    lines = [
        "# Multi-survey benchmark summary",
        "",
        f"- Bundle: `{payload['bundle_name']}`",
        f"- Corpus records: `{payload['record_count']}`",
        f"- Survey families: `{payload['survey_family_count']}`",
        f"- Countries: `{payload['country_count']}`",
        "",
    ]
    for family_summary in payload["family_summaries"]:
        lines.append(f"## {family_summary['family']}")
        lines.append("")
        lines.append("| predictor | mean JS | 90% CI | mean worst-slice JS | mean NLL | mean Brier | mean ECE | abstain rate |")
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
        for row in family_summary["summary_rows"]:
            ci = row["mean_js_ci_90"]
            lines.append(
                "| {predictor} | {mean_js:.4f} | [{ci_low:.4f}, {ci_high:.4f}] | {mean_worst_slice_js:.4f} | {mean_nll:.4f} | {mean_brier:.4f} | {mean_ece:.4f} | {mean_abstain_candidate_rate:.4f} |".format(
                    predictor=row["predictor"],
                    mean_js=row["mean_js"],
                    ci_low=ci[0],
                    ci_high=ci[1],
                    mean_worst_slice_js=row["mean_worst_slice_js"],
                    mean_nll=row["mean_nll"],
                    mean_brier=row["mean_brier"],
                    mean_ece=row["mean_ece"],
                    mean_abstain_candidate_rate=row["mean_abstain_candidate_rate"],
                )
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--summary-markdown", required=True)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--cleanup-artifacts", action="store_true")
    parser.add_argument(
        "--text-embedder-backend",
        choices=["hashing", "transformers"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    args = parser.parse_args()

    cwd = Path.cwd()
    bundle_manifest = read_json(Path(args.bundle_dir) / "frozen_bundle_manifest.json")
    report_root = Path(args.report_root)
    artifact_root = Path(args.artifact_root)

    all_manifest_groups: dict[str, dict[str, Path]] = {
        "standard": _collect_standard_manifest_paths(bundle_manifest),
        "leave_one_survey_out": _collect_family_manifest_paths(bundle_manifest, "leave_one_survey_out"),
        "leave_one_country_out": _collect_family_manifest_paths(bundle_manifest, "leave_one_country_out"),
    }

    generated_reports: dict[str, dict[str, Path]] = defaultdict(dict)
    for family_name, manifest_paths in all_manifest_groups.items():
        for slug, split_path in manifest_paths.items():
            run_key = f"{family_name}/{slug}"
            artifact_dir = artifact_root / family_name / slug
            report_path = report_root / family_name / f"{slug}.json"
            if report_path.exists() and not args.force_rerun:
                generated_reports[family_name][slug] = report_path
                print(f"Skipping existing report for {run_key}")
                continue
            if artifact_dir.exists():
                shutil.rmtree(artifact_dir, ignore_errors=True)
            simple_artifact_path = artifact_dir / "simple_survey_model.joblib"
            _run(
                [
                    sys.executable,
                    "scripts/train_baselines.py",
                    "--input",
                    args.input,
                    "--splits",
                    str(split_path),
                    "--output-dir",
                    str(artifact_dir),
                ],
                cwd,
            )
            _run(
                [
                    sys.executable,
                    "scripts/train_simple_survey_prior.py",
                    "--input",
                    args.input,
                    "--splits",
                    str(split_path),
                    "--output",
                    str(simple_artifact_path),
                ],
                cwd,
            )
            _run(
                [
                    sys.executable,
                    "scripts/train_survey_prior.py",
                    "--input",
                    args.input,
                    "--splits",
                    str(split_path),
                    "--output",
                    str(artifact_dir / "demo_survey_model.joblib"),
                    "--ood-output",
                    str(artifact_dir / "demo_ood.joblib"),
                    "--text-embedder-backend",
                    args.text_embedder_backend,
                    "--text-embedder-model-name",
                    args.text_embedder_model_name,
                    "--hashing-n-features",
                    str(args.hashing_n_features),
                ],
                cwd,
            )
            _run(
                [
                    sys.executable,
                    "scripts/evaluate_survey.py",
                    "--input",
                    args.input,
                    "--splits",
                    str(split_path),
                    "--output",
                    str(report_path),
                    "--artifact-dir",
                    str(artifact_dir),
                    "--ood-artifact",
                    str(artifact_dir / "demo_ood.joblib"),
                    "--simple-artifact",
                    str(simple_artifact_path),
                ],
                cwd,
            )
            generated_reports[family_name][slug] = report_path
            if args.cleanup_artifacts:
                shutil.rmtree(artifact_dir, ignore_errors=True)
            print(f"Finished {run_key}")

    family_summaries = [
        _family_summary(family_name, generated_reports[family_name])
        for family_name in ["standard", "leave_one_survey_out", "leave_one_country_out"]
    ]
    summary_payload = {
        "bundle_name": bundle_manifest["bundle_name"],
        "record_count": bundle_manifest["record_count"],
        "survey_family_count": len(bundle_manifest["survey_family_counts"]),
        "country_count": len(bundle_manifest["country_counts"]),
        "family_summaries": family_summaries,
        "primary_predictors": PRIMARY_PREDICTORS,
    }
    write_json(args.summary_output, summary_payload)
    _write_markdown_summary(Path(args.summary_markdown), summary_payload)


if __name__ == "__main__":
    main()
