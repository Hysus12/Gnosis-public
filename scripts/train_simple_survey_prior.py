from __future__ import annotations

import argparse

import joblib
from sklearn.model_selection import GroupKFold

from spbce.calibration.dirichlet import build_calibration_stack
from spbce.data.datasets import load_survey_records
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.simple_supervised import SimpleSupervisedSurveyPrior
from spbce.utils.io import ensure_parent, read_json


def filter_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


def cross_fit_predict_records(
    records: list[SurveyRecord],
    num_folds: int = 5,
) -> dict[str, list[float]]:
    if not records:
        return {}
    groups = [record.group_id for record in records]
    unique_groups = sorted(set(groups))
    if len(unique_groups) <= 1:
        model = SimpleSupervisedSurveyPrior().fit(records)
        return model.predict_records(records)
    splitter = GroupKFold(n_splits=min(num_folds, len(unique_groups)))
    predictions: dict[str, list[float]] = {}
    for train_indices, test_indices in splitter.split(records, groups=groups):
        train_records = [records[index] for index in train_indices]
        test_records = [records[index] for index in test_indices]
        model = SimpleSupervisedSurveyPrior().fit(train_records)
        predictions.update(model.predict_records(test_records))
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--calibration-residual-modes",
        nargs="*",
        default=["survey_family"],
    )
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.splits)
    train_records = filter_records(records, split_manifest["resolved_record_ids"]["train"])
    validation_records = filter_records(records, split_manifest["resolved_record_ids"]["validation"])
    calibration_records = train_records + validation_records
    if not calibration_records:
        raise RuntimeError("No train/validation records matched the requested split.")

    model = SimpleSupervisedSurveyPrior().fit(calibration_records)
    oof_predictions = cross_fit_predict_records(calibration_records)
    calibration_stack = build_calibration_stack(
        residual_modes=list(args.calibration_residual_modes),
    ).fit(calibration_records, oof_predictions)

    ensure_parent(args.output)
    joblib.dump(
        {
            "survey_model": model,
            "calibration_stack": calibration_stack,
        },
        args.output,
    )
    print(f"Saved simple supervised survey prior artifact to {args.output}")


if __name__ == "__main__":
    main()
