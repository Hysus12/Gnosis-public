from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from spbce.utils.io import read_json, write_json

VARIANTS = [
    ("embedding_catboost", "embedding_catboost", "embedding_catboost_calibrated"),
    ("prototype_aligned", "prototype_aligned", "prototype_aligned_calibrated"),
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
    parser.add_argument("--embedding-cache-dir", default=None)
    args = parser.parse_args()

    cwd = Path.cwd()
    bundle_manifest = read_json(Path(args.bundle_dir) / "frozen_bundle_manifest.json")
    split_paths = {
        slug: Path(path)
        for slug, path in bundle_manifest["split_family_paths"]["leave_one_survey_out"].items()
    }

    aggregated: dict[str, dict[str, float]] = {}
    lines = [
        "# Construct Alignment Model Compare",
        "",
        "| variant | mean JS | mean worst-slice JS | mean NLL | mean ECE | abstain rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, model_family, predictor_name in VARIANTS:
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
                    model_family,
                    "--text-embedder-backend",
                    "hashing",
                    "--hashing-n-features",
                    "128",
                    "--embedding-cache-dir",
                    str(args.embedding_cache_dir or ""),
                    "--calibration-residual-modes",
                    "question_family",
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
        aggregated[label] = _aggregate(report_paths, predictor_name)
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
