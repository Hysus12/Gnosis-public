from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class ConstructEntry:
    survey_family: str
    source_variable: str
    current_question_family: str
    proposed_family: str
    tier: str
    mapping_quality_label: str
    benchmark_action: str
    scale_direction: str
    polarity: str
    reverse_coded: bool
    mapping_confidence: float
    notes: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.survey_family, self.source_variable)


def load_construct_entries(path: str | Path) -> list[ConstructEntry]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        ConstructEntry(
            survey_family=str(item["survey_family"]),
            source_variable=str(item["source_variable"]),
            current_question_family=str(item["current_question_family"]),
            proposed_family=str(item["proposed_family"]),
            tier=str(item["tier"]),
            mapping_quality_label=str(item["mapping_quality_label"]),
            benchmark_action=str(item["benchmark_action"]),
            scale_direction=str(item["scale_direction"]),
            polarity=str(item["polarity"]),
            reverse_coded=bool(item["reverse_coded"]),
            mapping_confidence=float(item["mapping_confidence"]),
            notes=str(item.get("notes", "")),
        )
        for item in payload.get("entries", [])
    ]


def load_construct_entry_index(path: str | Path) -> dict[tuple[str, str], ConstructEntry]:
    return {entry.key: entry for entry in load_construct_entries(path)}
