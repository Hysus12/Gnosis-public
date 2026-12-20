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

PREDICTORS = [
    "majority_distribution",
    "simple_supervised",
    "simple_supervised_calibrated",
    "embedding_catboost",
    "embedding_catboost_calibrated",
]


def _run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _bootstrap_ci(values: list[float], *, seed: int = 42, num_samples: int = 2000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    samples = [float(rng.choice(array, size=len(array), replace=True).mean()) for _ in range(num_samples)]
    return [float(np.quantile(samples, 0.05)), float(np.quantile(samples, 0.95))]


def _rows_by_predictor(report_path: Path) -> dict[str, dict[str, object]]:
    payload = read_json(report_path)
    return {str(row["predictor"]): row for row in payload["results"]}


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _family_summary(family_name: str, reports: dict[str, Path]) -> dict[str, object]:
    summary_rows: list[dict[str, object]] = []
    row_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    worst_slug: dict[str, str] = {}
    max_js_by_predictor: dict[str, float] = {}
    for slug, path in reports.items():
        for predictor, row in _rows_by_predictor(path).items():
            row_groups[predictor].append(row)
            js = float(row["js_divergence"])
            if predictor not in max_js_by_predictor or js > max_js_by_predictor[predictor]:
                max_js_by_predictor[predictor] = js
                worst_slug[predictor] = slug

    for predictor in PREDICTORS:
        rows = row_groups.get(predictor, [])
        if not rows:
            continue
        js_values = [float(row["js_divergence"]) for row in rows]
        worst_slice_values = [float(row["worst_slice_js"]) for row in rows]
        nll_values = [float(row["nll"]) for row in rows]
        ece_values = [float(row["ece"]) for row in rows]
        abstain_values = [
            float(row["support_summary"]["abstain_candidate_rate"])
            for row in rows
            if isinstance(row.get("support_summary"), dict)
        ]
        summary_rows.append(
            {
                "predictor": predictor,
                "holdout_count": len(rows),
                "mean_js": _mean(js_values),
                "mean_js_ci_90": _bootstrap_ci(js_values),
                "mean_worst_slice_js": _mean(worst_slice_values),
                "mean_nll": _mean(nll_values),
                "mean_ece": _mean(ece_values),
                "mean_abstain_candidate_rate": _mean(abstain_values),
                "worst_holdout_slug": worst_slug.get(predictor),
                "max_holdout_js": max_js_by_predictor.get(predictor, 0.0),
            }
        )
    return {
        "family": family_name,
        "holdout_reports": {slug: str(path) for slug, path in reports.items()},
        "summary_rows": summary_rows,
    }


def _write_markdown(path: Path, payload: dict[str, object]) -> None:
    lines = [
        "# Transfer Benchmark Summary",
        "",
        f"- Bundle: `{payload['bundle_name']}`",
        f"- Corpus: `{payload['input_path']}`",
        "",
    ]
    for family in payload["family_summaries"]:
        lines.extend(
            [
                f"## {family['family']}",
                "",
                "| predictor | mean JS | 90% CI | mean worst-slice JS | mean NLL | mean ECE | abstain rate |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in family["summary_rows"]:
            ci = row["mean_js_ci_90"]
            lines.append(
                "| {predictor} | {mean_js:.4f} | [{ci_low:.4f}, {ci_high:.4f}] | {mean_worst_slice_js:.4f} | {mean_nll:.4f} | {mean_ece:.4f} | {mean_abstain_candidate_rate:.4f} |".format(
                    predictor=row["predictor"],
                    mean_js=row["mean_js"],
                    ci_low=ci[0],
                    ci_high=ci[1],
                    mean_worst_slice_js=row["mean_worst_slice_js"],
                    mean_nll=row["mean_nll"],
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
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-markdown", required=True)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--cleanup-artifacts", action="store_true")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    parser.add_argument(
        "--calibration-residual-modes",
        nargs="*",
        default=["question_family"],
    )
    args = parser.parse_args()

    cwd = Path.cwd()
    bundle_manifest = read_json(Path(args.bundle_dir) / "frozen_bundle_manifest.json")
    artifact_root = Path(args.artifact_root)
    report_root = Path(args.report_root)

    run_groups: dict[str, dict[str, Path]] = {
        "leave_one_survey_out": {
            slug: Path(path)
            for slug, path in bundle_manifest["split_family_paths"]["leave_one_survey_out"].items()
        },
        "leave_one_country_out": {
            slug: Path(path)
            for slug, path in bundle_manifest["split_family_paths"]["leave_one_country_out"].items()
        },
        "leave_one_language_out": {
            "global": Path(bundle_manifest["split_manifest_paths"]["leave_one_language_out"])
        },
    }

    generated_reports: dict[str, dict[str, Path]] = defaultdict(dict)
    for family_name, manifest_paths in run_groups.items():
        for slug, split_path in manifest_paths.items():
            artifact_dir = artifact_root / family_name / slug
            report_path = report_root / family_name / f"{slug}.json"
            if report_path.exists() and not args.force_rerun:
                generated_reports[family_name][slug] = report_path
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
                    "--calibration-residual-modes",
                    *args.calibration_residual_modes,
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
                    "hashing",
                    "--hashing-n-features",
                    str(args.hashing_n_features),
                    "--calibration-residual-modes",
                    *args.calibration_residual_modes,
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

    payload = {
        "bundle_name": bundle_manifest["bundle_name"],
        "input_path": args.input,
        "family_summaries": [
            _family_summary(family_name, generated_reports[family_name])
            for family_name in [
                "leave_one_survey_out",
                "leave_one_country_out",
                "leave_one_language_out",
            ]
        ],
    }
    write_json(args.output, payload)
    _write_markdown(Path(args.summary_markdown), payload)


if __name__ == "__main__":
    main()
