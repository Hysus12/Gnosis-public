from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from spbce.schema.canonical import PopulationStruct
from spbce.schema.project import (
    GenerationSettings,
    InferenceSettings,
    ProjectInput,
    SegmentSpec,
    SurveyQuestion,
    VariantSpec,
)


def slugify(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return normalized or "project"


def _split_list_field(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _coerce_float(value: Any) -> float | None:
    if value in (None, "", "null"):
        return None
    return float(value)


def build_project_input_from_operator_form(
    *,
    client_name: str,
    project_name: str,
    product_name: str,
    product_brief: str,
    category: str | None,
    category_hints: str | list[str] | None,
    questions: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    synthetic_respondent_count: int,
    random_seed: int,
    latent_profile_strength: float,
    max_retry_attempts: int,
    fallback_min_confidence: float | None,
    operator_notes: str | None = None,
) -> ProjectInput:
    project_slug = slugify(project_name or product_name)
    survey_questions = [
        SurveyQuestion(
            question_id=str(row.get("question_id") or f"q{index + 1}"),
            question_text=str(row.get("question_text") or "").strip(),
            question_type=str(row.get("question_type") or "single_choice"),
            options=_split_list_field(row.get("options")),
            tags=_split_list_field(row.get("tags")),
            theme=str(row.get("theme") or "").strip() or None,
            scoring_direction=str(row.get("scoring_direction") or "positive_high"),
            decision_weight=float(row.get("decision_weight") or 1.0),
        )
        for index, row in enumerate(questions)
        if str(row.get("question_text") or "").strip()
    ]
    target_segments = [
        SegmentSpec(
            segment_id=str(row.get("segment_id") or f"segment_{index + 1}"),
            segment_name=str(row.get("segment_name") or f"Segment {index + 1}").strip(),
            demographic_description=str(row.get("demographic_description") or "").strip(),
            psychographic_description=str(row.get("psychographic_description") or "").strip()
            or None,
            behavioral_description=str(row.get("behavioral_description") or "").strip() or None,
            population_struct=PopulationStruct(
                region=str(row.get("region") or "").strip() or None,
                ideology=str(row.get("ideology") or "").strip() or None,
            ),
            estimated_weight=_coerce_float(row.get("estimated_weight")),
            attrs={
                key: value
                for key, value in {
                    "region": row.get("region"),
                    "ideology": row.get("ideology"),
                }.items()
                if value not in (None, "")
            },
        )
        for index, row in enumerate(segments)
        if str(row.get("segment_name") or "").strip()
    ]
    variant_specs = [
        VariantSpec(
            variant_id=str(row.get("variant_id") or f"variant_{index + 1}"),
            variant_name=str(row.get("variant_name") or f"Variant {index + 1}").strip(),
            variant_description=str(row.get("variant_description") or "").strip() or None,
            price=_coerce_float(row.get("price")),
            message=str(row.get("message") or "").strip() or None,
            feature=str(row.get("feature") or "").strip() or None,
        )
        for index, row in enumerate(variants)
        if str(row.get("variant_name") or "").strip()
    ]
    return ProjectInput(
        project_id=project_slug,
        client_name=client_name.strip() or None,
        project_name=project_name.strip() or None,
        product_name=product_name.strip(),
        product_brief=product_brief.strip(),
        category=(category or "").strip() or None,
        category_hints=_split_list_field(category_hints),
        target_segments=target_segments,
        survey_questions=survey_questions,
        variants=variant_specs,
        generation_settings=GenerationSettings(
            synthetic_respondent_count=synthetic_respondent_count,
            random_seed=random_seed,
            latent_profile_strength=latent_profile_strength,
        ),
        inference_settings=InferenceSettings(
            primary_strategy="agent_direct",
            fallback_strategy="heuristic",
            max_retry_attempts=max_retry_attempts,
            fallback_min_confidence=fallback_min_confidence,
        ),
        operator_notes=operator_notes.strip() if operator_notes else None,
    )


def dump_project_input_yaml(project: ProjectInput) -> str:
    return yaml.safe_dump(
        project.model_dump(mode="python", exclude_none=True),
        allow_unicode=True,
        sort_keys=False,
    )


def load_project_input_file(path: str | Path) -> ProjectInput:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ProjectInput.model_validate(payload)


def project_input_to_operator_state(project: ProjectInput) -> dict[str, Any]:
    return {
        "client_name": project.client_name or "",
        "project_name": project.project_name or "",
        "product_name": project.product_name,
        "product_brief": project.product_brief,
        "category": project.category or "",
        "category_hints": ", ".join(project.category_hints),
        "questions": [
            {
                "question_id": question.question_id,
                "question_text": question.question_text,
                "question_type": question.question_type,
                "options": ", ".join(question.options),
                "tags": ", ".join(question.tags),
                "theme": question.theme or "",
                "scoring_direction": question.scoring_direction,
                "decision_weight": question.decision_weight,
            }
            for question in project.survey_questions
        ],
        "segments": [
            {
                "segment_id": segment.segment_id,
                "segment_name": segment.segment_name,
                "demographic_description": segment.demographic_description,
                "psychographic_description": segment.psychographic_description or "",
                "behavioral_description": segment.behavioral_description or "",
                "estimated_weight": segment.estimated_weight or "",
                "region": getattr(segment.population_struct, "region", None) or "",
                "ideology": getattr(segment.population_struct, "ideology", None) or "",
            }
            for segment in project.target_segments
        ],
        "variants": [
            {
                "variant_id": variant.variant_id,
                "variant_name": variant.variant_name,
                "variant_description": variant.variant_description or "",
                "price": variant.price or "",
                "message": variant.message or "",
                "feature": variant.feature or "",
            }
            for variant in project.variants
        ],
        "synthetic_respondent_count": project.generation_settings.synthetic_respondent_count,
        "random_seed": project.generation_settings.random_seed,
        "latent_profile_strength": project.generation_settings.latent_profile_strength,
        "max_retry_attempts": project.inference_settings.max_retry_attempts,
        "fallback_min_confidence": project.inference_settings.fallback_min_confidence,
        "operator_notes": project.operator_notes or "",
    }
