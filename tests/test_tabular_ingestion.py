from __future__ import annotations

import pandas as pd

from spbce.preprocessing.tabular_survey import (
    TabularQuestionSpec,
    TabularSurveySourceConfig,
    build_grouped_survey_records,
)


def test_build_grouped_survey_records_emits_structured_multi_survey_fields() -> None:
    frame = pd.DataFrame(
        [
            {
                "country_code": "TW",
                "wave": "2024",
                "gender": "female",
                "age_band": "18-29",
                "language": "zh",
                "mode": "online",
                "weight": 1.0,
                "trust": "Trust",
            },
            {
                "country_code": "TW",
                "wave": "2024",
                "gender": "female",
                "age_band": "18-29",
                "language": "zh",
                "mode": "online",
                "weight": 2.0,
                "trust": "Distrust",
            },
            {
                "country_code": "TW",
                "wave": "2024",
                "gender": "female",
                "age_band": "18-29",
                "language": "zh",
                "mode": "online",
                "weight": 3.0,
                "trust": "Trust",
            },
        ]
    )
    config = TabularSurveySourceConfig(
        dataset_id="ess_fixture",
        study_id="ess_fixture",
        survey_family="ESS",
        source_path="unused.csv",
        country_column="country_code",
        language_column="language",
        survey_mode_column="mode",
        wave_column="wave",
        weight_column="weight",
        min_sample_size=2,
        group_keys=["country_code", "wave", "gender", "age_band", "language", "mode"],
        population_mapping={"gender": "gender", "age_band": "age_band"},
        question_specs=[
            TabularQuestionSpec(
                question_id="trust_people",
                column="trust",
                question_text="Generally speaking, would you say most people can be trusted?",
                question_family="social_trust",
                option_allowlist=["Distrust", "Trust"],
            )
        ],
    )

    records = build_grouped_survey_records(frame, config=config)

    assert len(records) == 1
    record = records[0]
    assert record.survey_family == "ESS"
    assert record.survey_wave == "2024"
    assert record.question_family == "social_trust"
    assert record.source_language == "zh"
    assert record.translation_source is None
    assert record.survey_mode == "online"
    assert record.country == "TW"
    assert record.option_count == 2
    assert record.sample_size == 3
    assert record.sample_weight_sum == 6.0
    assert record.population_struct.gender == "female"
    assert record.population_struct.age_band == "18-29"
    assert record.population_struct.region == "TW"
    assert record.observed_distribution == [2.0 / 6.0, 4.0 / 6.0]


def test_build_grouped_survey_records_filters_invalid_labels() -> None:
    frame = pd.DataFrame(
        [
            {"country_code": "US", "wave": "2024", "gender": "male", "age_band": "30-44", "weight": 1.0, "trust": "Trust"},
            {"country_code": "US", "wave": "2024", "gender": "male", "age_band": "30-44", "weight": 1.0, "trust": "Don't know"},
            {"country_code": "US", "wave": "2024", "gender": "male", "age_band": "30-44", "weight": 1.0, "trust": "Distrust"},
        ]
    )
    config = TabularSurveySourceConfig(
        dataset_id="wvs_fixture",
        study_id="wvs_fixture",
        survey_family="WVS",
        source_path="unused.csv",
        country_column="country_code",
        wave_column="wave",
        weight_column="weight",
        min_sample_size=2,
        group_keys=["country_code", "wave", "gender", "age_band"],
        population_mapping={"gender": "gender", "age_band": "age_band"},
        question_specs=[
            TabularQuestionSpec(
                question_id="trust_people",
                column="trust",
                question_text="Most people can be trusted.",
                option_allowlist=["Distrust", "Trust"],
            )
        ],
    )

    records = build_grouped_survey_records(frame, config=config)

    assert len(records) == 1
    assert records[0].sample_size == 2
    assert records[0].sample_weight_sum == 2.0


def test_build_grouped_survey_records_resolves_language_and_mode_from_group_frame() -> None:
    frame = pd.DataFrame(
        [
            {
                "country_code": "AR",
                "wave": "2017",
                "gender": "Female",
                "age_band": "25-34",
                "language": "es",
                "mode": "PAPI",
                "weight": 1.0,
                "trust": "Distrust",
            },
            {
                "country_code": "AR",
                "wave": "2017",
                "gender": "Female",
                "age_band": "25-34",
                "language": "es",
                "mode": "PAPI",
                "weight": 2.0,
                "trust": "Trust",
            },
        ]
    )
    config = TabularSurveySourceConfig(
        dataset_id="wvsevs_fixture",
        study_id="wvsevs_fixture",
        survey_family="WVSEVS",
        source_path="unused.csv",
        country_column="country_code",
        language_column="language",
        survey_mode_column="mode",
        wave_column="wave",
        weight_column="weight",
        min_sample_size=2,
        group_keys=["country_code", "wave", "gender", "age_band"],
        population_mapping={"gender": "gender", "age_band": "age_band"},
        question_specs=[
            TabularQuestionSpec(
                question_id="trust_people",
                column="trust",
                question_text="Most people can be trusted.",
                option_allowlist=["Distrust", "Trust"],
            )
        ],
    )

    records = build_grouped_survey_records(frame, config=config)

    assert len(records) == 1
    assert records[0].source_language == "es"
    assert records[0].survey_mode == "PAPI"
