from __future__ import annotations

import argparse
from pathlib import Path

from spbce.calibration.dirichlet import build_calibration_stack
from spbce.data.datasets import load_survey_records
from spbce.metrics.survey_eval import evaluate_predictions
from spbce.ood.heuristics import SupportScoreOodDetector
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import (
    EmbeddingCatBoostSurveyPrior,
    cross_fit_predict_records,
)
from spbce.utils.io import read_json, write_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


class CalibratedPredictor:
    def __init__(self, model, stack) -> None:
        self.model = model
        self.stack = stack

    def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
        return self.stack.apply(self.model.predict_proba(request), request=request)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-markdown", required=True)
    parser.add_argument(
        "--text-embedder-backend",
        choices=["hashing", "transformers"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    bundle_manifest = read_json(Path(args.bundle_dir) / "frozen_bundle_manifest.json")
    model_kwargs = {
        "text_embedder_backend": args.text_embedder_backend,
        "text_embedder_model_name": args.text_embedder_model_name,
        "hashing_n_features": args.hashing_n_features,
    }

    calibration_variants = [
        ("embedding_catboost", None),
        ("embedding_catboost_global", []),
        ("embedding_catboost_question_family", ["question_family"]),
        ("embedding_catboost_survey_family", ["survey_family"]),
        ("embedding_catboost_survey_then_question_backoff", ["survey_family", "question_family"]),
    ]

    holdout_results: dict[str, dict[str, object]] = {}
    for slug, split_path in bundle_manifest["split_family_paths"]["leave_one_survey_out"].items():
        split_manifest = read_json(split_path)
        train_records = filter_records(records, split_manifest["resolved_record_ids"]["train"])
        validation_records = filter_records(records, split_manifest["resolved_record_ids"]["validation"])
        test_records = filter_records(records, split_manifest["resolved_record_ids"]["test"])
        calibration_records = train_records + validation_records

        model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(calibration_records)
        oof_predictions = cross_fit_predict_records(calibration_records, model_kwargs=model_kwargs)
        split_rows: list[dict[str, object]] = []
        raw_support_detector = SupportScoreOodDetector(**model_kwargs).fit(
            calibration_records,
            calibration_scores=[
                1.0 - max(oof_predictions[record.record_id])
                for record in calibration_records
                if record.record_id in oof_predictions
            ],
        )
        split_rows.append(
            evaluate_predictions(
                test_records,
                "embedding_catboost",
                model,
                support_detector=raw_support_detector,
            )
        )
        for predictor_name, residual_modes in calibration_variants[1:]:
            stack = build_calibration_stack(residual_modes=list(residual_modes)).fit(
                calibration_records,
                oof_predictions,
            )
            support_detector = SupportScoreOodDetector(**model_kwargs).fit(
                calibration_records,
                calibration_scores=[
                    1.0
                    - max(stack.apply(oof_predictions[record.record_id], record=record))
                    for record in calibration_records
                    if record.record_id in oof_predictions
                ],
            )
            split_rows.append(
                evaluate_predictions(
                    test_records,
                    predictor_name,
                    CalibratedPredictor(model, stack),
                    support_detector=support_detector,
                )
            )
        holdout_results[slug] = {
            "held_out_survey": split_manifest["metadata"]["held_out_survey_family"],
            "results": split_rows,
        }

    comparison_rows: list[dict[str, object]] = []
    predictor_names = [name for name, _ in calibration_variants]
    for predictor_name in predictor_names:
        rows = [
            next(row for row in payload["results"] if row["predictor"] == predictor_name)
            for payload in holdout_results.values()
        ]
        comparison_rows.append(
            {
                "predictor": predictor_name,
                "mean_js": float(sum(float(row["js_divergence"]) for row in rows) / len(rows)),
                "mean_worst_slice_js": float(
                    sum(float(row["worst_slice_js"]) for row in rows) / len(rows)
                ),
                "mean_nll": float(sum(float(row["nll"]) for row in rows) / len(rows)),
                "mean_ece": float(sum(float(row["ece"]) for row in rows) / len(rows)),
                "mean_abstain_candidate_rate": float(
                    sum(float(row["support_summary"]["abstain_candidate_rate"]) for row in rows)
                    / len(rows)
                ),
            }
        )

    payload = {
        "holdout_results": holdout_results,
        "comparison_rows": comparison_rows,
    }
    write_json(args.output, payload)

    lines = [
        "# Leave-one-survey-out calibration ablation",
        "",
        "| predictor | mean JS | worst-slice JS | NLL | ECE | abstain rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison_rows:
        lines.append(
            "| {predictor} | {mean_js:.4f} | {mean_worst_slice_js:.4f} | {mean_nll:.4f} | {mean_ece:.4f} | {mean_abstain_candidate_rate:.4f} |".format(
                **row
            )
        )
    Path(args.summary_markdown).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
