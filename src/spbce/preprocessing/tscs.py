from __future__ import annotations

from pathlib import Path


TSCS_SCHEMA_PLACEHOLDER = {
    "canonical_record": "SurveyRecord",
    "required_raw_fields": [
        "wave_id",
        "question_id",
        "question_text",
        "response_options",
        "response_weights",
        "population_fields",
    ],
    "todo": [
        "Provide licensed TSCS raw path.",
        "Validate geography/language fields.",
        "Map TSCS variables to stable question families.",
    ],
}


def ingest_tscs_placeholder(raw_path: str | Path, output_path: str | Path) -> None:
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            "TSCS raw data is not available locally. Provide the licensed path before ingestion."
        )
    raise NotImplementedError(
        f"TSCS ingestion is scaffolded only. Raw file exists at {raw_path}, but variable mapping remains TODO."
    )
