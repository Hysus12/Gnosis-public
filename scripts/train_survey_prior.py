from __future__ import annotations

import argparse

import joblib

from spbce.baselines.prompt_only import PromptOnlyPersonaBaseline
from spbce.calibration.dirichlet import build_calibration_stack
from spbce.data.datasets import load_survey_records
from spbce.ood.heuristics import SupportScoreOodDetector
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import (
    EmbeddingCatBoostSurveyPrior,
    cross_fit_predict_records,
)
from spbce.utils.io import ensure_parent, read_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", default="data/processed/artifacts/demo_survey_model.joblib")
    parser.add_argument("--ood-output", default="data/processed/artifacts/demo_ood.joblib")
    parser.add_argument(
        "--text-embedder-backend",
        choices=["transformers", "hashing"],
        default="transformers",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=256)
    parser.add_argument("--embedding-cache-dir", default=None)
    parser.add_argument(
        "--calibration-residual-modes",
        nargs="*",
        default=["survey_family"],
        help="Residual calibration levels in backoff order. Example: survey_family question_family",
    )
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.splits)
    train_records = filter_records(records, split_manifest["resolved_record_ids"]["train"])
    validation_records = filter_records(
        records, split_manifest["resolved_record_ids"]["validation"]
    )
    calibration_records = train_records + validation_records
    if not (calibration_records or train_records):
        raise RuntimeError(
            "No records matched the requested split. Check that --input and --splits refer to the same dataset."
        )
    model_kwargs = {
        "text_embedder_backend": args.text_embedder_backend,
        "text_embedder_model_name": args.text_embedder_model_name,
        "hashing_n_features": args.hashing_n_features,
        "embedding_cache_dir": args.embedding_cache_dir,
    }

    model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(calibration_records or train_records)
    calibration_stack = None
    if calibration_records:
        oof_predictions = cross_fit_predict_records(calibration_records, model_kwargs=model_kwargs)
        calibration_stack = build_calibration_stack(
            residual_modes=list(args.calibration_residual_modes),
        ).fit(calibration_records, oof_predictions)
        calibration_scores = [
            1.0 - max(calibration_stack.apply(oof_predictions[record.record_id], record=record))
            for record in calibration_records
            if record.record_id in oof_predictions
        ]
    else:
        calibration_scores = []
    support_detector = SupportScoreOodDetector(
        text_embedder_backend=args.text_embedder_backend,
        text_embedder_model_name=args.text_embedder_model_name,
        hashing_n_features=args.hashing_n_features,
        embedding_cache_dir=args.embedding_cache_dir,
    ).fit(calibration_records or train_records, calibration_scores=calibration_scores)
    prompt = PromptOnlyPersonaBaseline(backend="heuristic")

    ensure_parent(args.output)
    ensure_parent(args.ood_output)
    joblib.dump(
        {
            "survey_model": model,
            "calibration_stack": calibration_stack,
            "prompt_baseline": prompt,
        },
        args.output,
    )
    support_detector.save(args.ood_output)
    print(f"Saved survey prior artifact to {args.output}")


if __name__ == "__main__":
    main()
