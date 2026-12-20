from __future__ import annotations

from spbce.ood.heuristics import SupportScoreOodDetector
from spbce.schema.api import PredictSurveyRequest, SurveyContext
from spbce.schema.canonical import PopulationStruct, SurveyRecord


def test_ood_detector_flags_unsupported_population(survey_records: list[SurveyRecord]) -> None:
    detector = SupportScoreOodDetector(
        text_embedder_backend="hashing",
        hashing_n_features=128,
    ).fit(
        survey_records,
        calibration_scores=[0.2, 0.3, 0.4, 0.5],
    )
    assessment = detector.assess(
        PredictSurveyRequest(
            question_text="What is your opinion about asteroid mining regulations?",
            options=["Support", "Oppose"],
            population_text="Adults in Mars Colony One",
            population_struct=PopulationStruct(region="Mars"),
            context=SurveyContext(
                product_category="space_policy",
                market_metadata={"survey_family": "mars_colony"},
            ),
        ),
        model_uncertainty=0.6,
    )
    assert assessment.ood_flag is True
    assert assessment.score >= 0.7
    assert assessment.support_tier in {"low_support", "unsupported"}
