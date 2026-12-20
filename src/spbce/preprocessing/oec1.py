from __future__ import annotations

from pathlib import Path


OEC1_SCHEMA_PLACEHOLDER = {
    "canonical_record": "PairedSurveyBehaviorRecord",
    "parallel_pack_task_format": "oec1_behavior_pack_record_v1",
    "required_raw_fields": [
        "event_time",
        "merchant_category",
        "product_family",
        "population_segment",
        "behavior_outcome",
        "survey_or_preference_context",
    ],
    "todo": [
        "Provide OEC1 raw export path.",
        "Validate merchant category and product family fields.",
        "Confirm whether preference prompts and outcomes can be aligned in one pack record.",
    ],
}


def ingest_oec1_placeholder(raw_path: str | Path, output_path: str | Path) -> None:
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            "Open e-commerce 1.0 raw data is not available locally. Provide the dataset path before ingestion."
        )
    raise NotImplementedError(
        f"OEC1 ingestion is scaffolded only. Raw file exists at {raw_path}, but schema alignment remains TODO."
    )
