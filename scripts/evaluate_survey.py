from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from spbce.baselines.majority import MajorityDistributionBaseline
from spbce.baselines.prompt_only import PromptOnlyPersonaBaseline
from spbce.baselines.subgroup import SubgroupMarginalBaseline
from spbce.baselines.topic import TopicOnlyBaseline
from spbce.calibration.dirichlet import CalibrationStack
from spbce.data.datasets import load_survey_records
from spbce.metrics.survey_eval import evaluate_predictions
from spbce.ood.heuristics import SupportScoreOodDetector, TfidfOodDetector
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.utils.io import read_json, write_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", default="reports/benchmarks/survey_eval.json")
    parser.add_argument("--artifact-dir", default="data/processed/artifacts")
    parser.add_argument("--ood-artifact", default=None)
    parser.add_argument("--simple-artifact", default=None)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.splits)
    test_records = filter_records(records, split_manifest["resolved_record_ids"]["test"])

    majority: MajorityDistributionBaseline = joblib.load(
        f"{args.artifact_dir}/majority_baseline.joblib"
    )
    subgroup: SubgroupMarginalBaseline = joblib.load(
        f"{args.artifact_dir}/subgroup_baseline.joblib"
    )
    topic: TopicOnlyBaseline = joblib.load(f"{args.artifact_dir}/topic_baseline.joblib")
    prompt: PromptOnlyPersonaBaseline = joblib.load(
        f"{args.artifact_dir}/demo_prompt_baseline.joblib"
    )
    survey_artifact = joblib.load(f"{args.artifact_dir}/demo_survey_model.joblib")
    survey_model = (
        survey_artifact["survey_model"] if isinstance(survey_artifact, dict) else survey_artifact
    )
    raw_predictor_name = (
        survey_artifact.get("report_predictor_name_raw")
        if isinstance(survey_artifact, dict)
        else "embedding_catboost"
    ) or "embedding_catboost"
    calibrated_predictor_name = (
        survey_artifact.get("report_predictor_name_calibrated")
        if isinstance(survey_artifact, dict)
        else "embedding_catboost_calibrated"
    ) or "embedding_catboost_calibrated"
    calibration_stack = (
        survey_artifact.get("calibration_stack") if isinstance(survey_artifact, dict) else None
    )
    legacy_temperature_scaler = (
        survey_artifact.get("temperature_scaler") if isinstance(survey_artifact, dict) else None
    )
    simple_artifact_path = args.simple_artifact or f"{args.artifact_dir}/simple_survey_model.joblib"
    simple_artifact = joblib.load(simple_artifact_path) if Path(simple_artifact_path).exists() else None
    ood_artifact_path = args.ood_artifact or f"{args.artifact_dir}/demo_ood.joblib"
    support_detector = joblib.load(ood_artifact_path) if Path(ood_artifact_path).exists() else None

    rows = [
        evaluate_predictions(test_records, "majority_distribution", majority),
        evaluate_predictions(test_records, "subgroup_marginal", subgroup),
        evaluate_predictions(test_records, "topic_only", topic),
        evaluate_predictions(test_records, "prompt_only", prompt),
    ]
    if simple_artifact is not None:
        simple_model = (
            simple_artifact["survey_model"] if isinstance(simple_artifact, dict) else simple_artifact
        )
        simple_calibration_stack = (
            simple_artifact.get("calibration_stack") if isinstance(simple_artifact, dict) else None
        )
        rows.append(evaluate_predictions(test_records, "simple_supervised", simple_model))
        if simple_calibration_stack is not None:

            class CalibratedSimplePredictor:
                def __init__(self, model, stack: CalibrationStack) -> None:
                    self.model = model
                    self.stack = stack

                def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
                    return self.stack.apply(self.model.predict_proba(request), request=request)

                def predict_records(self, records: list[SurveyRecord]) -> dict[str, list[float]]:
                    base_predictions = self.model.predict_records(records)
                    return {
                        record.record_id: self.stack.apply(
                            base_predictions[record.record_id],
                            record=record,
                        )
                        for record in records
                        if record.record_id in base_predictions
                    }

            rows.append(
                evaluate_predictions(
                    test_records,
                    "simple_supervised_calibrated",
                    CalibratedSimplePredictor(simple_model, simple_calibration_stack),
                )
            )
    raw_row = evaluate_predictions(
        test_records,
        raw_predictor_name,
        survey_model,
        support_detector=support_detector,
    )
    if calibration_stack is not None:

        class CalibratedPredictor:
            def __init__(self, model, calibration_stack: CalibrationStack) -> None:
                self.model = model
                self.calibration_stack = calibration_stack

            def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
                return self.calibration_stack.apply(
                    self.model.predict_proba(request),
                    request=request,
                )

            def predict_records(self, records: list[SurveyRecord]) -> dict[str, list[float]]:
                base_predictions = self.model.predict_records(records)
                return {
                    record.record_id: self.calibration_stack.apply(
                        base_predictions[record.record_id],
                        record=record,
                    )
                    for record in records
                    if record.record_id in base_predictions
                }

        rows.append(raw_row)
        rows.append(
            evaluate_predictions(
                test_records,
                calibrated_predictor_name,
                CalibratedPredictor(survey_model, calibration_stack),
                support_detector=support_detector,
            )
        )
    elif legacy_temperature_scaler is not None:

        class LegacyCalibratedPredictor:
            def __init__(self, model, scaler) -> None:
                self.model = model
                self.scaler = scaler

            def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
                return self.scaler.apply(self.model.predict_proba(request))

            def predict_records(self, records: list[SurveyRecord]) -> dict[str, list[float]]:
                base_predictions = self.model.predict_records(records)
                return {
                    record_id: self.scaler.apply(prediction)
                    for record_id, prediction in base_predictions.items()
                }

        rows.append(raw_row)
        rows.append(
            evaluate_predictions(
                test_records,
                "embedding_catboost_legacy_calibrated",
                LegacyCalibratedPredictor(survey_model, legacy_temperature_scaler),
                support_detector=support_detector,
            )
        )
    else:
        rows.append(raw_row)

    write_json(args.output, {"split": split_manifest["strategy"], "results": rows})
    print(f"Wrote survey evaluation report to {args.output}")


if __name__ == "__main__":
    main()
