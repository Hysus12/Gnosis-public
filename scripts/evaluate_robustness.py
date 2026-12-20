from __future__ import annotations

import argparse
from dataclasses import asdict

import joblib

from spbce.calibration.dirichlet import CalibrationStack
from spbce.data.datasets import load_survey_records
from spbce.metrics.robustness import (
    aligned_option_distribution,
    light_paraphrase_question,
    option_permutation_drift,
    stable_option_wording,
    summarize_js_drifts,
)
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.utils.io import read_json, write_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


class CalibratedPredictor:
    def __init__(self, model, calibration_stack: CalibrationStack | None) -> None:
        self.model = model
        self.calibration_stack = calibration_stack

    def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
        distribution = self.model.predict_proba(request)
        if self.calibration_stack is not None:
            return self.calibration_stack.apply(distribution, request=request)
        return distribution


def _request_from_record(
    record: SurveyRecord,
    *,
    question_text: str | None = None,
    options: list[str] | None = None,
) -> PredictSurveyRequest:
    return PredictSurveyRequest(
        question_text=question_text or record.question_text,
        options=options or record.options,
        population_text=record.population_text,
        population_struct=record.population_struct,
        context={
            "product_category": record.domain,
            "market_metadata": {
                "survey_family": record.survey_family,
                "question_family": record.question_family,
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--artifact-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-records", type=int, default=250)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.splits)
    test_records = filter_records(records, split_manifest["resolved_record_ids"]["test"])[: args.max_records]
    artifact = joblib.load(args.artifact_path)
    model = artifact["survey_model"] if isinstance(artifact, dict) else artifact
    calibration_stack = artifact.get("calibration_stack") if isinstance(artifact, dict) else None
    predictor = CalibratedPredictor(model, calibration_stack)

    permutation_drifts: list[float] = []
    paraphrase_drifts: list[float] = []
    wording_drifts: list[float] = []
    for record in test_records:
        baseline = predictor.predict_proba(_request_from_record(record))
        reversed_options = list(reversed(record.options))
        reversed_distribution = predictor.predict_proba(
            _request_from_record(record, options=reversed_options)
        )
        permutation_drifts.append(
            option_permutation_drift(
                baseline,
                aligned_option_distribution(record.options, reversed_options, reversed_distribution),
            )
        )
        paraphrase_distribution = predictor.predict_proba(
            _request_from_record(record, question_text=light_paraphrase_question(record.question_text))
        )
        paraphrase_drifts.append(option_permutation_drift(baseline, paraphrase_distribution))
        wording_distribution = predictor.predict_proba(
            _request_from_record(
                record,
                options=[stable_option_wording(option) for option in record.options],
            )
        )
        wording_drifts.append(option_permutation_drift(baseline, wording_distribution))

    write_json(
        args.output,
        {
            "split": split_manifest["strategy"],
            "num_records": len(test_records),
            "answer_order_permutation": asdict(summarize_js_drifts(permutation_drifts)),
            "light_paraphrase": asdict(summarize_js_drifts(paraphrase_drifts)),
            "option_wording_stability": asdict(summarize_js_drifts(wording_drifts)),
        },
    )
    print(f"Wrote robustness report to {args.output}")


if __name__ == "__main__":
    main()
