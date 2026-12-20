from __future__ import annotations

import pandas as pd

from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord

OPTION_ROW_COLUMNS = [
    "record_id",
    "option_text",
    "option_index",
    "combined_text",
    "question_option_population_text",
    "encoder_text",
    "population_signature",
    "domain",
    "country",
    "question_topic",
    "question_type",
    "question_family",
    "survey_family",
    "survey_wave",
    "source_language",
    "translation_source",
    "option_count",
    "sample_size",
    "target_probability",
]


def build_option_rows(records: list[SurveyRecord]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        for option_index, (option_text, probability) in enumerate(
            zip(record.options, record.observed_distribution, strict=True)
        ):
            normalized_question = record.normalized_question_text or record.question_text
            normalized_option = (record.normalized_option_text or record.options)[option_index]
            population_signature_text = record.population_signature_text or record.population_signature()
            rows.append(
                {
                    "record_id": record.record_id,
                    "option_text": option_text,
                    "option_index": option_index,
                    "combined_text": " ".join(
                        [
                            normalized_question,
                            f"Population: {record.population_text}",
                            f"Option: {normalized_option}",
                        ]
                    ),
                    "question_option_population_text": " ".join(
                        [
                            f"Question: {normalized_question}",
                            f"Option: {normalized_option}",
                            f"Population: {record.population_text}",
                        ]
                    ),
                    "encoder_text": " [SEP] ".join(
                        [
                            f"question_family={record.question_family or record.question_id}",
                            f"question={normalized_question}",
                            f"option={normalized_option}",
                            f"population_signature={population_signature_text}",
                        ]
                    ),
                    "population_signature": record.population_signature(),
                    "domain": record.domain or "unknown",
                    "country": record.country or "unknown",
                    "question_topic": record.question_topic or "unknown",
                    "question_type": record.question_type,
                    "question_family": record.question_family or record.question_id,
                    "survey_family": record.survey_family or record.dataset_id,
                    "survey_wave": record.survey_wave or record.wave_id or "unknown",
                    "source_language": record.source_language or record.language or "unknown",
                    "translation_source": record.translation_source or "unknown",
                    "option_count": record.option_count or len(record.options),
                    "sample_size": record.sample_size or 1,
                    "target_probability": probability,
                }
            )
    return pd.DataFrame(rows, columns=OPTION_ROW_COLUMNS)


def build_request_frame(request: PredictSurveyRequest) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    population_signature = request.population_struct.signature() or request.population_text
    for option_index, option_text in enumerate(request.options):
        question_family = str(
            request.context.market_metadata.get("question_family") or "inference_request"
        )
        source_language = str(request.context.market_metadata.get("source_language") or "unknown")
        translation_source = str(
            request.context.market_metadata.get("translation_source") or "unknown"
        )
        rows.append(
            {
                "record_id": "inference_request",
                "option_text": option_text,
                "option_index": option_index,
                "combined_text": " ".join(
                    [
                        request.question_text,
                        f"Population: {request.population_text}",
                        f"Option: {option_text}",
                    ]
                ),
                "question_option_population_text": " ".join(
                    [
                        f"Question: {request.question_text}",
                        f"Option: {option_text}",
                        f"Population: {request.population_text}",
                    ]
                ),
                "encoder_text": " [SEP] ".join(
                    [
                        f"question_family={question_family}",
                        f"question={request.question_text}",
                        f"option={option_text}",
                        f"population_signature={population_signature}",
                    ]
                ),
                "population_signature": population_signature,
                "domain": request.context.product_category or "unknown",
                "country": request.population_struct.region or "unknown",
                "question_topic": request.context.campaign_type or "unknown",
                "question_type": "single_choice",
                "question_family": question_family,
                "survey_family": str(
                    request.context.market_metadata.get("survey_family") or "runtime_request"
                ),
                "survey_wave": str(
                    request.context.market_metadata.get("survey_wave") or "runtime_request"
                ),
                "source_language": source_language,
                "translation_source": translation_source,
                "option_count": len(request.options),
                "sample_size": 1,
            }
        )
    columns = [column for column in OPTION_ROW_COLUMNS if column != "target_probability"]
    return pd.DataFrame(rows, columns=columns)
