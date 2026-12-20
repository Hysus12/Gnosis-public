"""Recompute group and temporal GSS metrics without API keys or pre-trained weights."""

import argparse
import json
from pathlib import Path

from spbce.baselines.prompt_only import PromptOnlyPersonaBaseline
from spbce.data.datasets import load_survey_records
from spbce.data.splits import (
    build_group_aware_split,
    build_temporal_split,
    resolve_record_ids_for_split,
)
from spbce.schema.canonical import stable_hash
from spbce.metrics.survey_eval import evaluate_predictions
from spbce.survey_prior.simple_supervised import SimpleSupervisedSurveyPrior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/interim/gss_survey_records.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = load_survey_records(args.input)
    results = {}
    by_question_year = [
        row.model_copy(update={
            "group_id": stable_hash("gss_survey_group", row.question_id, str(row.wave_id))
        })
        for row in records
    ]
    for label, records, splitter in (
        ("question_year", by_question_year, build_group_aware_split),
        ("group_aware", records, build_group_aware_split),
        ("temporal", records, build_temporal_split),
    ):
        manifest = splitter(records)
        ids = resolve_record_ids_for_split(records, manifest)
        train_ids, test_ids = set(ids["train"]), set(ids["test"])
        if not train_ids or not test_ids or train_ids & test_ids:
            raise ValueError("Expected disjoint nonempty training and test sets")
        train = [r for r in records if r.record_id in train_ids]
        test = [r for r in records if r.record_id in test_ids]
        models = {
            "heuristic": PromptOnlyPersonaBaseline(backend="heuristic"),
            "ridge": SimpleSupervisedSurveyPrior().fit(train),
        }
        metrics = {}
        for name, predictor in models.items():
            row = evaluate_predictions(test, name, predictor)
            metrics[name] = {
                k: row[k] for k in ("probability_mae", "top_option_accuracy", "js_divergence")
            }
        results[label] = {
            "train": len(train),
            "validation": len(ids["validation"]),
            "test": len(test),
            "metrics": metrics,
        }
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
