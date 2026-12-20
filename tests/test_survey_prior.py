from __future__ import annotations

from spbce.calibration.dirichlet import CalibrationStack, SliceResidualCalibrator
from spbce.schema.api import PredictSurveyRequest
from spbce.survey_prior.factorized import FactorizedTransferSurveyPrior
from spbce.survey_prior.embedding_catboost import (
    EmbeddingCatBoostSurveyPrior,
    cross_fit_predict_records,
)
from spbce.survey_prior.prototype_aligned import PrototypeAlignedSurveyPrior


def test_embedding_survey_prior_is_nearly_order_invariant(survey_records) -> None:  # type: ignore[no-untyped-def]
    model_kwargs = {"text_embedder_backend": "hashing", "hashing_n_features": 128}
    model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(survey_records)
    record = survey_records[2]
    baseline = model.predict_proba(
        PredictSurveyRequest(
            question_text=record.question_text,
            options=record.options,
            population_text=record.population_text,
            population_struct=record.population_struct,
            context={"product_category": record.domain},
        )
    )
    permuted = record.model_copy(
        update={
            "options": list(reversed(record.options)),
            "option_order": list(range(len(record.options))),
        }
    )
    permuted_prediction = model.predict_proba(
        PredictSurveyRequest(
            question_text=permuted.question_text,
            options=permuted.options,
            population_text=permuted.population_text,
            population_struct=permuted.population_struct,
            context={"product_category": permuted.domain},
        )
    )
    reordered = [
        permuted_prediction[permuted.options.index(option)]
        for option in record.options
    ]
    drift = sum(abs(first - second) for first, second in zip(baseline, reordered, strict=True))
    assert drift < 0.25


def test_calibration_stack_returns_valid_distribution(survey_records) -> None:  # type: ignore[no-untyped-def]
    model_kwargs = {"text_embedder_backend": "hashing", "hashing_n_features": 128}
    oof_predictions = cross_fit_predict_records(survey_records, model_kwargs=model_kwargs, num_folds=2)
    stack = CalibrationStack(
        slice_calibrator=SliceResidualCalibrator(min_examples_per_slice=2)
    ).fit(survey_records, oof_predictions)
    calibrated = stack.apply(oof_predictions[survey_records[0].record_id], record=survey_records[0])
    assert len(calibrated) == len(survey_records[0].options)
    assert abs(sum(calibrated) - 1.0) < 1e-6


def test_factorized_survey_prior_returns_valid_distribution(survey_records) -> None:  # type: ignore[no-untyped-def]
    model = FactorizedTransferSurveyPrior(
        text_embedder_backend="hashing",
        hashing_n_features=128,
        num_epochs=20,
    ).fit(survey_records)
    record = survey_records[0]
    predicted = model.predict_proba(
        PredictSurveyRequest(
            question_text=record.question_text,
            options=record.options,
            population_text=record.population_text,
            population_struct=record.population_struct,
            context={
                "product_category": record.domain,
                "market_metadata": {
                    "survey_family": record.survey_family,
                    "question_family": record.question_family,
                    "source_language": record.source_language,
                },
            },
        )
    )
    assert len(predicted) == len(record.options)
    assert abs(sum(predicted) - 1.0) < 1e-6


def test_prototype_aligned_survey_prior_returns_valid_distribution(survey_records) -> None:  # type: ignore[no-untyped-def]
    model = PrototypeAlignedSurveyPrior(
        text_embedder_backend="hashing",
        hashing_n_features=64,
        order_augmentation_samples=1,
        iterations=50,
    ).fit(survey_records)
    record = survey_records[0]
    predicted = model.predict_proba(
        PredictSurveyRequest(
            question_text=record.question_text,
            options=record.options,
            population_text=record.population_text,
            population_struct=record.population_struct,
            context={
                "product_category": record.domain,
                "market_metadata": {
                    "survey_family": record.survey_family,
                    "question_family": record.question_family,
                    "source_language": record.source_language,
                },
            },
        )
    )
    assert len(predicted) == len(record.options)
    assert abs(sum(predicted) - 1.0) < 1e-6
