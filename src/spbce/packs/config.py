from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _dict(value: Any) -> dict[str, Any]:
    return dict(value or {})


@dataclass(slots=True)
class PackVariantConfig:
    variant_id: str
    trainer: str
    backend: str | None = None
    artifact_group: str | None = None
    calibrated: bool = False
    enabled: bool = True
    display_name: str | None = None
    shippable_candidate: bool = False
    research_candidate: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_name(self) -> str:
        return self.display_name or self.variant_id

    @property
    def resolved_artifact_group(self) -> str:
        return self.artifact_group or self.variant_id


@dataclass(slots=True)
class PackOutputConfig:
    split_dir: str
    artifact_root: str
    report_root: str
    training_summary: str
    benchmark_summary_json: str
    benchmark_summary_markdown: str
    selection_summary_json: str
    selection_summary_markdown: str
    failure_mode_notes: str
    support_notes: str


@dataclass(slots=True)
class PackConfig:
    pack_id: str
    pack_slug: str
    name: str
    family_label: str
    availability_status: str
    benchmark_status: str
    task_family: str
    task_type: str
    target_format: str
    source_paths: list[str]
    primary_input: str | None
    secondary_input: str | None
    dataset_card: str
    pack_card: str
    ingestion_entrypoint: str
    preprocessing_entrypoint: str
    geography: list[str]
    language: list[str]
    question_families: list[str]
    target_families: list[str]
    supported_input_schema: str
    schema_mapping: dict[str, Any]
    split_strategies: list[str]
    calibration_residual_modes: list[str]
    metrics: list[str]
    construct_coverage: list[str]
    support_boundary: list[str]
    unsupported_claims: list[str]
    data_access_notes: list[str]
    todos: list[str]
    candidate_variants: list[PackVariantConfig]
    outputs: PackOutputConfig
    notes: dict[str, Any] = field(default_factory=dict)
    raw_payload: dict[str, Any] = field(default_factory=dict, repr=False)

    def resolve_path(self, value: str | None, repo_root: Path) -> Path | None:
        if value is None:
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        return repo_root / path

    def resolve_paths(self, values: list[str], repo_root: Path) -> list[Path]:
        return [self.resolve_path(value, repo_root) for value in values if value]  # type: ignore[list-item]

    @property
    def enabled_variants(self) -> list[PackVariantConfig]:
        return [variant for variant in self.candidate_variants if variant.enabled]

    @property
    def runnable(self) -> bool:
        return self.availability_status == "runnable"


@dataclass(slots=True)
class PackRegistryEntry:
    pack_id: str
    config_path: str
    task_type: str
    geography: list[str]
    language: list[str]
    construct_coverage: list[str]
    supported_input_schema: str
    model_artifact_path: str
    benchmark_status: str
    pack_status: str


def _load_yaml(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping payload in {path}")
    return payload


def load_pack_config(path: str | Path) -> PackConfig:
    payload = _load_yaml(path)
    dataset = _dict(payload.get("dataset"))
    task = _dict(payload.get("task"))
    outputs_payload = _dict(payload.get("outputs"))
    calibration = _dict(payload.get("calibration"))
    docs = _dict(payload.get("docs"))

    variants = [
        PackVariantConfig(
            variant_id=str(entry["variant_id"]),
            trainer=str(entry["trainer"]),
            backend=entry.get("backend"),
            artifact_group=entry.get("artifact_group"),
            calibrated=bool(entry.get("calibrated", False)),
            enabled=bool(entry.get("enabled", True)),
            display_name=entry.get("display_name"),
            shippable_candidate=bool(entry.get("shippable_candidate", False)),
            research_candidate=bool(entry.get("research_candidate", True)),
            params=_dict(entry.get("params")),
        )
        for entry in payload.get("candidate_variants", [])
    ]

    outputs = PackOutputConfig(
        split_dir=str(outputs_payload["split_dir"]),
        artifact_root=str(outputs_payload["artifact_root"]),
        report_root=str(outputs_payload["report_root"]),
        training_summary=str(outputs_payload["training_summary"]),
        benchmark_summary_json=str(outputs_payload["benchmark_summary_json"]),
        benchmark_summary_markdown=str(outputs_payload["benchmark_summary_markdown"]),
        selection_summary_json=str(outputs_payload["selection_summary_json"]),
        selection_summary_markdown=str(outputs_payload["selection_summary_markdown"]),
        failure_mode_notes=str(outputs_payload["failure_mode_notes"]),
        support_notes=str(outputs_payload["support_notes"]),
    )

    return PackConfig(
        pack_id=str(payload["pack_id"]),
        pack_slug=str(payload["pack_slug"]),
        name=str(payload.get("name", payload["pack_id"])),
        family_label=str(payload.get("family_label", payload.get("name", payload["pack_id"]))),
        availability_status=str(payload.get("availability_status", "scaffold_only")),
        benchmark_status=str(payload.get("benchmark_status", "not_benchmarked")),
        task_family=str(task["family"]),
        task_type=str(task["task_type"]),
        target_format=str(task["target_format"]),
        source_paths=_string_list(dataset.get("sources")),
        primary_input=dataset.get("primary_input"),
        secondary_input=dataset.get("secondary_input"),
        dataset_card=str(docs["dataset_card"]),
        pack_card=str(docs["pack_card"]),
        ingestion_entrypoint=str(dataset["ingestion_entrypoint"]),
        preprocessing_entrypoint=str(dataset["preprocessing_entrypoint"]),
        geography=_string_list(payload.get("geography")),
        language=_string_list(payload.get("language")),
        question_families=_string_list(task.get("question_families")),
        target_families=_string_list(task.get("target_families")),
        supported_input_schema=str(task["supported_input_schema"]),
        schema_mapping=_dict(payload.get("schema_mapping")),
        split_strategies=_string_list(payload.get("split_strategies")),
        calibration_residual_modes=_string_list(calibration.get("residual_modes")),
        metrics=_string_list(payload.get("metrics")),
        construct_coverage=_string_list(payload.get("construct_coverage")),
        support_boundary=_string_list(payload.get("support_boundary")),
        unsupported_claims=_string_list(payload.get("unsupported_claims")),
        data_access_notes=_string_list(payload.get("data_access_notes")),
        todos=_string_list(payload.get("todos")),
        candidate_variants=variants,
        outputs=outputs,
        notes=_dict(payload.get("notes")),
        raw_payload=payload,
    )


def load_pack_registry(path: str | Path) -> list[PackRegistryEntry]:
    payload = _load_yaml(path)
    return [
        PackRegistryEntry(
            pack_id=str(entry["pack_id"]),
            config_path=str(entry["config_path"]),
            task_type=str(entry["task_type"]),
            geography=_string_list(entry.get("geography")),
            language=_string_list(entry.get("language")),
            construct_coverage=_string_list(entry.get("construct_coverage")),
            supported_input_schema=str(entry["supported_input_schema"]),
            model_artifact_path=str(entry["model_artifact_path"]),
            benchmark_status=str(entry["benchmark_status"]),
            pack_status=str(entry["pack_status"]),
        )
        for entry in payload.get("packs", [])
    ]
