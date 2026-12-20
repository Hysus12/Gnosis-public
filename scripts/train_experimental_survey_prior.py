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
    cross_fit_predict_records as cross_fit_embedding_predictions,
)
from spbce.survey_prior.factorized import (
    FactorizedTransferSurveyPrior,
    cross_fit_predict_records as cross_fit_factorized_predictions,
)
from spbce.survey_prior.prototype_aligned import (
    PrototypeAlignedSurveyPrior,
    cross_fit_predict_records as cross_fit_prototype_predictions,
)
from spbce.utils.io import ensure_parent, read_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ood-output", required=True)
    parser.add_argument(
        "--model-family",
        choices=["embedding_catboost", "factorized", "prototype_aligned"],
        default="embedding_catboost",
    )
    parser.add_argument(
        "--text-embedder-backend",
        choices=["transformers", "hashing"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=256)
    parser.add_argument("--embedding-cache-dir", default=None)
    parser.add_argument(
        "--calibration-residual-modes",
        nargs="*",
        default=["survey_family"],
    )
    parser.add_argument(
        "--factorized-variant",
        choices=["erm", "dann", "fishr", "mldg"],
        default="erm",
    )
    parser.add_argument(
        "--environment-definition",
        choices=["survey_family", "survey_family_x_country", "survey_family_x_language"],
        default="survey_family",
    )
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.splits)
    train_records = filter_records(records, split_manifest["resolved_record_ids"]["train"])
    validation_records = filter_records(
        records, split_manifest["resolved_record_ids"]["validation"]
    )
    calibration_records = train_records + validation_records
    if not calibration_records:
        raise RuntimeError("No records matched the requested split.")

    common_kwargs = {
        "text_embedder_backend": args.text_embedder_backend,
        "text_embedder_model_name": args.text_embedder_model_name,
        "hashing_n_features": args.hashing_n_features,
        "embedding_cache_dir": args.embedding_cache_dir,
    }
    if args.model_family == "embedding_catboost":
        model_kwargs = common_kwargs
        model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(calibration_records)
        oof_predictions = cross_fit_embedding_predictions(
            calibration_records,
            model_kwargs=model_kwargs,
        )
    elif args.model_family == "prototype_aligned":
        model_kwargs = common_kwargs
        model = PrototypeAlignedSurveyPrior(**model_kwargs).fit(calibration_records)
        oof_predictions = cross_fit_prototype_predictions(
            calibration_records,
            model_kwargs=model_kwargs,
        )
    else:
        model_kwargs = common_kwargs | {
            "variant": args.factorized_variant,
            "environment_definition": args.environment_definition,
        }
        model = FactorizedTransferSurveyPrior(**model_kwargs).fit(calibration_records)
        oof_predictions = cross_fit_factorized_predictions(
            calibration_records,
            model_kwargs=model_kwargs,
        )

    calibration_stack = build_calibration_stack(
        residual_modes=list(args.calibration_residual_modes),
    ).fit(calibration_records, oof_predictions)
    calibration_scores = [
        1.0 - max(calibration_stack.apply(oof_predictions[record.record_id], record=record))
        for record in calibration_records
        if record.record_id in oof_predictions
    ]
    support_detector = SupportScoreOodDetector(
        text_embedder_backend=args.text_embedder_backend,
        text_embedder_model_name=args.text_embedder_model_name,
        hashing_n_features=args.hashing_n_features,
        embedding_cache_dir=args.embedding_cache_dir,
    ).fit(calibration_records, calibration_scores=calibration_scores)
    prompt = PromptOnlyPersonaBaseline(backend="heuristic")

    ensure_parent(args.output)
    ensure_parent(args.ood_output)
    joblib.dump(
        {
            "survey_model": model,
            "calibration_stack": calibration_stack,
            "prompt_baseline": prompt,
            "model_family": args.model_family,
            "variant": args.factorized_variant if args.model_family == "factorized" else "baseline",
            "environment_definition": args.environment_definition,
            "calibration_residual_modes": list(args.calibration_residual_modes),
            "report_predictor_name_raw": (
                "factorized_transfer"
                if args.model_family == "factorized"
                else "prototype_aligned"
                if args.model_family == "prototype_aligned"
                else "embedding_catboost"
            ),
            "report_predictor_name_calibrated": (
                "factorized_transfer_calibrated"
                if args.model_family == "factorized"
                else "prototype_aligned_calibrated"
                if args.model_family == "prototype_aligned"
                else "embedding_catboost_calibrated"
            ),
        },
        args.output,
    )
    support_detector.save(args.ood_output)
    print(f"Saved {args.model_family} artifact to {args.output}")


if __name__ == "__main__":
    main()
