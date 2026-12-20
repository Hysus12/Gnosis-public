from __future__ import annotations

import joblib

from spbce.baselines.prompt_only import PromptOnlyPersonaBaseline
from spbce.calibration.dirichlet import CalibrationStack, SliceResidualCalibrator
from spbce.ood.heuristics import SupportScoreOodDetector
from spbce.schema.canonical import PopulationStruct, SurveyRecord, stable_hash
from spbce.survey_prior.embedding_catboost import (
    EmbeddingCatBoostSurveyPrior,
    cross_fit_predict_records,
)
from spbce.utils.io import ensure_parent, write_jsonl


def demo_records() -> list[SurveyRecord]:
    raw = [
        (
            "Do you support renewable energy subsidies?",
            ["Strongly support", "Support", "Oppose"],
            "Taiwan",
            [0.42, 0.38, 0.20],
            "policy",
        ),
        (
            "Do you support renewable energy subsidies?",
            ["Strongly support", "Support", "Oppose"],
            "Japan",
            [0.31, 0.41, 0.28],
            "policy",
        ),
        (
            "How important is affordable pricing when choosing a phone?",
            ["Very important", "Somewhat important", "Not important"],
            "Taiwan",
            [0.55, 0.31, 0.14],
            "consumer",
        ),
        (
            "How important is affordable pricing when choosing a phone?",
            ["Very important", "Somewhat important", "Not important"],
            "Japan",
            [0.48, 0.34, 0.18],
            "consumer",
        ),
        (
            "Would you attend a free community technology event this month?",
            ["Definitely", "Maybe", "No"],
            "Taiwan",
            [0.36, 0.44, 0.20],
            "events",
        ),
        (
            "Would you attend a free community technology event this month?",
            ["Definitely", "Maybe", "No"],
            "Japan",
            [0.27, 0.46, 0.27],
            "events",
        ),
    ]
    records: list[SurveyRecord] = []
    for question_text, options, country, distribution, domain in raw:
        population_text = f"Adults in {country}"
        records.append(
            SurveyRecord(
                record_id=stable_hash(question_text, country),
                dataset_id="demo",
                study_id=domain,
                group_id=stable_hash(question_text, domain),
                domain=domain,
                country=country,
                language="en",
                population_text=population_text,
                population_struct=PopulationStruct(region=country),
                question_id=stable_hash(question_text),
                question_text=question_text,
                question_topic=domain,
                question_type="single_choice",
                options=options,
                option_order=list(range(len(options))),
                observed_distribution=distribution,
                metadata={"seed_demo": True},
            )
        )
    return records


def main() -> None:
    records = demo_records()
    model_kwargs = {
        "text_embedder_backend": "hashing",
        "hashing_n_features": 128,
    }
    model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(records)
    calibration_stack = CalibrationStack(
        slice_calibrator=SliceResidualCalibrator(min_examples_per_slice=2)
    ).fit(records, cross_fit_predict_records(records, model_kwargs=model_kwargs, num_folds=2))
    prompt = PromptOnlyPersonaBaseline(backend="heuristic")
    support_detector = SupportScoreOodDetector(**model_kwargs).fit(
        records,
        calibration_scores=[
            1.0 - max(calibration_stack.apply(model.predict_records(records)[record.record_id], record=record))
            for record in records
        ],
    )

    ensure_parent("data/processed/artifacts/demo_survey_model.joblib")
    joblib.dump(
        {
            "survey_model": model,
            "calibration_stack": calibration_stack,
            "prompt_baseline": prompt,
        },
        "data/processed/artifacts/demo_survey_model.joblib",
    )
    joblib.dump(prompt, "data/processed/artifacts/demo_prompt_baseline.joblib")
    support_detector.save("data/processed/artifacts/demo_ood.joblib")
    write_jsonl(
        "data/interim/demo_records.jsonl",
        [record.model_dump(mode="json") for record in records],
    )
    print("Seeded demo artifacts and records.")


if __name__ == "__main__":
    main()
