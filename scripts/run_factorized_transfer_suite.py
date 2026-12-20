from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from spbce.utils.io import read_json, write_json


VARIANTS = [
    ("embedding_baseline", None, None),
    ("factorized_erm", "erm", "survey_family"),
    ("factorized_dann_survey_family", "dann", "survey_family"),
    ("factorized_dann_survey_country", "dann", "survey_family_x_country"),
    ("factorized_dann_survey_language", "dann", "survey_family_x_language"),
    ("factorized_fishr_survey_family", "fishr", "survey_family"),
    ("factorized_fishr_survey_country", "fishr", "survey_family_x_country"),
    ("factorized_fishr_survey_language", "fishr", "survey_family_x_language"),
    ("factorized_mldg_survey_family", "mldg", "survey_family"),
    ("factorized_mldg_survey_country", "mldg", "survey_family_x_country"),
    ("factorized_mldg_survey_language", "mldg", "survey_family_x_language"),
]


def _run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _aggregate(report_paths: list[Path], predictor_name: str) -> dict[str, float]:
    rows = []
    for report_path in report_paths:
        payload = read_json(report_path)
        rows.append(next(row for row in payload["results"] if row["predictor"] == predictor_name))
    return {
        "mean_js": float(sum(float(row["js_divergence"]) for row in rows) / len(rows)),
        "mean_worst_slice_js": float(sum(float(row["worst_slice_js"]) for row in rows) / len(rows)),
        "mean_nll": float(sum(float(row["nll"]) for row in rows) / len(rows)),
        "mean_ece": float(sum(float(row["ece"]) for row in rows) / len(rows)),
        "mean_abstain_candidate_rate": float(
            sum(float(row["support_summary"]["abstain_candidate_rate"]) for row in rows) / len(rows)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-markdown", required=True)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variant labels to run.",
    )
    parser.add_argument(
        "--calibration-residual-modes",
        nargs="*",
        default=["question_family"],
    )
    args = parser.parse_args()

    cwd = Path.cwd()
    bundle_manifest = read_json(Path(args.bundle_dir) / "frozen_bundle_manifest.json")
    split_paths = {
        slug: Path(path)
        for slug, path in bundle_manifest["split_family_paths"]["leave_one_survey_out"].items()
    }
    selected_variants = [
        (label, variant, environment_definition)
        for label, variant, environment_definition in VARIANTS
        if args.variants is None or label in set(args.variants)
    ]
    if not selected_variants:
        raise ValueError("No variants selected.")

    aggregated: dict[str, dict[str, float]] = {}
    lines = [
        "# Factorized transfer suite",
        "",
        "| variant | mean JS | mean worst-slice JS | mean NLL | mean ECE | abstain rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, variant, environment_definition in selected_variants:
        report_paths: list[Path] = []
        for slug, split_path in split_paths.items():
            artifact_dir = Path(args.artifact_root) / label / slug
            report_path = Path(args.report_root) / label / f"{slug}.json"
            if report_path.exists() and not args.force_rerun:
                report_paths.append(report_path)
                continue
            if artifact_dir.exists():
                shutil.rmtree(artifact_dir, ignore_errors=True)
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
            if label == "embedding_baseline":
                _run(
                    [
                        sys.executable,
                        "scripts/train_experimental_survey_prior.py",
                        "--input",
                        args.input,
                        "--splits",
                        str(split_path),
                        "--output",
                        str(artifact_dir / "demo_survey_model.joblib"),
                        "--ood-output",
                        str(artifact_dir / "demo_ood.joblib"),
                        "--model-family",
                        "embedding_catboost",
                        "--text-embedder-backend",
                        "hashing",
                        "--hashing-n-features",
                        "128",
                        "--calibration-residual-modes",
                        *args.calibration_residual_modes,
                    ],
                    cwd,
                )
            else:
                _run(
                    [
                        sys.executable,
                        "scripts/train_experimental_survey_prior.py",
                        "--input",
                        args.input,
                        "--splits",
                        str(split_path),
                        "--output",
                        str(artifact_dir / "demo_survey_model.joblib"),
                        "--ood-output",
                        str(artifact_dir / "demo_ood.joblib"),
                        "--model-family",
                        "factorized",
                        "--factorized-variant",
                        str(variant),
                        "--environment-definition",
                        str(environment_definition),
                        "--text-embedder-backend",
                        "hashing",
                        "--hashing-n-features",
                        "128",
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
                ],
                cwd,
            )
            report_paths.append(report_path)
            shutil.rmtree(artifact_dir, ignore_errors=True)

        predictor_name = (
            "embedding_catboost_calibrated"
            if label == "embedding_baseline"
            else "factorized_transfer_calibrated"
        )
        aggregated[label] = _aggregate(report_paths, predictor_name=predictor_name)
        lines.append(
            "| {label} | {mean_js:.4f} | {mean_worst_slice_js:.4f} | {mean_nll:.4f} | {mean_ece:.4f} | {mean_abstain_candidate_rate:.4f} |".format(
                label=label,
                **aggregated[label],
            )
        )

    write_json(args.output, aggregated)
    Path(args.summary_markdown).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
