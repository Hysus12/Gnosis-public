from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from spbce.utils.io import read_json, write_json


BACKENDS = [
    {
        "label": "hashing",
        "backend": "hashing",
        "model_name": "intfloat/multilingual-e5-base",
        "hashing_n_features": "128",
    },
    {
        "label": "e5_large_instruct",
        "backend": "transformers",
        "model_name": "intfloat/multilingual-e5-large-instruct",
        "hashing_n_features": "128",
    },
    {
        "label": "labse",
        "backend": "transformers",
        "model_name": "sentence-transformers/LaBSE",
        "hashing_n_features": "128",
    },
]

STANDARD_SPLITS = [
    "group_aware",
    "temporal",
    "held_out_question_family",
    "held_out_population",
    "leave_one_country_out",
]


def _run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _summary_rows(report_paths: list[Path], predictor_name: str) -> dict[str, float]:
    rows = []
    for report_path in report_paths:
        payload = read_json(report_path)
        rows.append(next(row for row in payload["results"] if row["predictor"] == predictor_name))
    return {
        "mean_js": float(sum(float(row["js_divergence"]) for row in rows) / len(rows)),
        "mean_worst_slice_js": float(sum(float(row["worst_slice_js"]) for row in rows) / len(rows)),
        "mean_nll": float(sum(float(row["nll"]) for row in rows) / len(rows)),
        "mean_ece": float(sum(float(row["ece"]) for row in rows) / len(rows)),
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
        "--backend-labels",
        nargs="*",
        default=None,
        help="Optional subset of backend labels to run.",
    )
    parser.add_argument(
        "--standard-splits",
        nargs="*",
        default=STANDARD_SPLITS,
        help="Optional subset of standard split strategies to run.",
    )
    parser.add_argument(
        "--leave-one-survey-slugs",
        nargs="*",
        default=None,
        help="Optional subset of leave-one-survey-out family members to run.",
    )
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
    selected_backends = {
        backend["label"]: backend
        for backend in BACKENDS
        if args.backend_labels is None or backend["label"] in set(args.backend_labels)
    }
    if not selected_backends:
        raise ValueError("No backend labels selected.")

    reports_by_backend: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    split_paths = {
        strategy: Path(bundle_manifest["split_manifest_paths"][strategy])
        for strategy in args.standard_splits
    }
    split_paths |= {
        f"leave_one_survey_out::{slug}": Path(path)
        for slug, path in bundle_manifest["split_family_paths"]["leave_one_survey_out"].items()
        if args.leave_one_survey_slugs is None or slug in set(args.leave_one_survey_slugs)
    }

    for backend in selected_backends.values():
        for split_name, split_path in split_paths.items():
            artifact_dir = artifact_root / backend["label"] / split_name.replace("::", "_")
            report_path = report_root / backend["label"] / f"{split_name.replace('::', '_')}.json"
            if report_path.exists() and not args.force_rerun:
                reports_by_backend[backend["label"]]["all"].append(str(report_path))
                if split_name.startswith("leave_one_survey_out::"):
                    reports_by_backend[backend["label"]]["leave_one_survey_out"].append(str(report_path))
                else:
                    reports_by_backend[backend["label"]]["standard"].append(str(report_path))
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
                    "embedding_catboost",
                    "--text-embedder-backend",
                    backend["backend"],
                    "--text-embedder-model-name",
                    backend["model_name"],
                    "--hashing-n-features",
                    backend["hashing_n_features"],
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
            reports_by_backend[backend["label"]]["all"].append(str(report_path))
            if split_name.startswith("leave_one_survey_out::"):
                reports_by_backend[backend["label"]]["leave_one_survey_out"].append(str(report_path))
            else:
                reports_by_backend[backend["label"]]["standard"].append(str(report_path))
            shutil.rmtree(artifact_dir, ignore_errors=True)

    summary_payload: dict[str, object] = {"backends": {}}
    lines = [
        "# Backend comparison",
        "",
        "| backend | family | mean JS | mean worst-slice JS | mean NLL | mean ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for backend in selected_backends.values():
        backend_summary: dict[str, object] = {}
        for family_name, report_paths in reports_by_backend[backend["label"]].items():
            if not report_paths:
                continue
            summary = _summary_rows(
                [Path(path) for path in report_paths],
                predictor_name="embedding_catboost_calibrated",
            )
            backend_summary[family_name] = summary
            lines.append(
                "| {backend} | {family} | {mean_js:.4f} | {mean_worst_slice_js:.4f} | {mean_nll:.4f} | {mean_ece:.4f} |".format(
                    backend=backend["label"],
                    family=family_name,
                    **summary,
                )
            )
        summary_payload["backends"][backend["label"]] = backend_summary
    write_json(args.output, summary_payload)
    Path(args.summary_markdown).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
