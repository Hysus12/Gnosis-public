from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from spbce.baselines.majority import MajorityDistributionBaseline
from spbce.calibration.dirichlet import CalibrationStack, build_calibration_stack
from spbce.data.datasets import load_behavior_records, load_survey_records
from spbce.metrics.survey_eval import evaluate_predictions
from spbce.ood.heuristics import SupportScoreOodDetector
from spbce.packs.config import PackConfig, PackVariantConfig
from spbce.packs.reporting import (
    build_pack_benchmark_markdown,
    build_pack_scaffold_markdown,
    summarize_pack_benchmark,
    write_markdown,
)
from spbce.packs.splits import load_or_build_pack_split_manifests
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import (
    EmbeddingCatBoostSurveyPrior,
    cross_fit_predict_records as embedding_cross_fit_predict_records,
)
from spbce.survey_prior.simple_supervised import SimpleSupervisedSurveyPrior
from spbce.utils.io import read_json, write_json


@dataclass(slots=True)
class CalibratedPredictor:
    model: Any
    calibration_stack: CalibrationStack

    def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
        return self.calibration_stack.apply(self.model.predict_proba(request), request=request)


def _variant_by_id(pack: PackConfig, variant_id: str) -> PackVariantConfig:
    return next(variant for variant in pack.enabled_variants if variant.variant_id == variant_id)


def _resolve_output_dir(path: str, repo_root: Path) -> Path:
    target = Path(path)
    if target.is_absolute():
        return target
    return repo_root / target


def _filter_survey_records(records: list[SurveyRecord], record_ids: list[str]) -> list[SurveyRecord]:
    allowed = set(record_ids)
    return [record for record in records if record.record_id in allowed]


def _split_dirs(pack: PackConfig, split_name: str, repo_root: Path) -> tuple[Path, Path]:
    artifact_dir = _resolve_output_dir(pack.outputs.artifact_root, repo_root) / split_name
    report_dir = _resolve_output_dir(pack.outputs.report_root, repo_root)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir, report_dir


def _load_pack_records(pack: PackConfig, repo_root: Path) -> list[SurveyRecord] | None:
    primary_input = pack.resolve_path(pack.primary_input, repo_root)
    if primary_input is None or not primary_input.exists():
        return None
    if pack.task_family == "survey_prior":
        return load_survey_records(primary_input)
    load_behavior_records(primary_input)
    return None


def _embedding_bundle_path(artifact_dir: Path, artifact_group: str) -> Path:
    return artifact_dir / f"{artifact_group}.joblib"


def _fit_simple_model(
    calibration_records: list[SurveyRecord],
) -> dict[str, Any]:
    model = SimpleSupervisedSurveyPrior().fit(calibration_records)
    return {"survey_model": model}


def _fit_embedding_model(
    calibration_records: list[SurveyRecord],
    variant: PackVariantConfig,
    residual_modes: list[str],
) -> dict[str, Any]:
    model_kwargs = dict(variant.params)
    calibration_num_folds = int(model_kwargs.pop("calibration_num_folds", 3))
    if variant.backend is not None:
        model_kwargs["text_embedder_backend"] = variant.backend
    if variant.backend == "hashing":
        model_kwargs.setdefault("hashing_n_features", 256)
    else:
        model_kwargs.setdefault("text_embedder_model_name", "intfloat/multilingual-e5-base")
    model = EmbeddingCatBoostSurveyPrior(**model_kwargs).fit(calibration_records)
    calibration_stack = None
    calibration_scores: list[float] = []
    if variant.calibrated:
        oof_predictions = embedding_cross_fit_predict_records(
            calibration_records,
            model_kwargs=model_kwargs,
            num_folds=calibration_num_folds,
        )
        calibration_stack = build_calibration_stack(
            residual_modes=residual_modes,
        ).fit(calibration_records, oof_predictions)
        calibration_scores = [
            1.0 - max(calibration_stack.apply(oof_predictions[record.record_id], record=record))
            for record in calibration_records
            if record.record_id in oof_predictions
        ]
    support_detector = SupportScoreOodDetector(
        text_embedder_backend=str(model_kwargs.get("text_embedder_backend", "transformers")),
        text_embedder_model_name=str(
            model_kwargs.get("text_embedder_model_name", "intfloat/multilingual-e5-base")
        ),
        hashing_n_features=int(model_kwargs.get("hashing_n_features", 256)),
    ).fit(calibration_records, calibration_scores=calibration_scores or None)
    return {
        "survey_model": model,
        "calibration_stack": calibration_stack,
        "support_detector": support_detector,
        "model_kwargs": model_kwargs,
    }


def _materialize_selected_artifact(
    pack: PackConfig,
    variant_id: str,
    repo_root: Path,
    target_name: str,
) -> Path | None:
    if pack.task_family != "survey_prior":
        return None
    records = _load_pack_records(pack, repo_root)
    if not records:
        return None
    variant = _variant_by_id(pack, variant_id)
    selected_dir = _resolve_output_dir(pack.outputs.artifact_root, repo_root) / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    target_path = selected_dir / f"{target_name}.joblib"
    if variant.trainer == "survey_majority":
        artifact = MajorityDistributionBaseline().fit(records)
    elif variant.trainer == "survey_simple":
        artifact = _fit_simple_model(records)
    else:
        artifact = _fit_embedding_model(records, variant, pack.calibration_residual_modes)
    joblib.dump(artifact, target_path)
    return target_path


def _scaffold_outputs(pack: PackConfig, repo_root: Path, reason: str) -> dict[str, Any]:
    report_root = _resolve_output_dir(pack.outputs.report_root, repo_root)
    report_root.mkdir(parents=True, exist_ok=True)
    training_summary_path = _resolve_output_dir(pack.outputs.training_summary, repo_root)
    benchmark_summary_path = _resolve_output_dir(pack.outputs.benchmark_summary_json, repo_root)
    selection_summary_path = _resolve_output_dir(pack.outputs.selection_summary_json, repo_root)
    payload = {
        "pack_id": pack.pack_id,
        "pack_slug": pack.pack_slug,
        "status": pack.availability_status,
        "benchmark_status": pack.benchmark_status,
        "reason": reason,
        "task_type": pack.task_type,
        "task_family": pack.task_family,
        "data_access_notes": pack.data_access_notes,
        "todos": pack.todos,
    }
    write_json(training_summary_path, payload)
    write_json(benchmark_summary_path, payload)
    write_json(selection_summary_path, payload)
    markdown = build_pack_scaffold_markdown(pack, reason)
    write_markdown(_resolve_output_dir(pack.outputs.benchmark_summary_markdown, repo_root), markdown)
    write_markdown(_resolve_output_dir(pack.outputs.selection_summary_markdown, repo_root), markdown)
    write_markdown(_resolve_output_dir(pack.outputs.failure_mode_notes, repo_root), markdown)
    write_markdown(_resolve_output_dir(pack.outputs.support_notes, repo_root), markdown)
    return payload


def train_pack_split(
    pack: PackConfig,
    split_name: str,
    repo_root: Path | str = ".",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    records = _load_pack_records(pack, repo_root)
    if not pack.runnable or records is None:
        return _scaffold_outputs(
            pack,
            repo_root,
            reason="primary pack input is unavailable or pack is scaffold-only",
        )
    split_payloads = load_or_build_pack_split_manifests(
        task_family=pack.task_family,
        records=records,
        strategies=pack.split_strategies,
        output_dir=_resolve_output_dir(pack.outputs.split_dir, repo_root),
    )
    manifest = split_payloads[split_name]
    train_records = _filter_survey_records(records, manifest["resolved_record_ids"]["train"])
    validation_records = _filter_survey_records(records, manifest["resolved_record_ids"]["validation"])
    calibration_records = train_records + validation_records or train_records
    artifact_dir, _ = _split_dirs(pack, split_name, repo_root)
    manifest_path = artifact_dir / "training_manifest.json"
    if manifest_path.exists() and not force_retrain:
        return read_json(manifest_path)

    for variant in pack.enabled_variants:
        target_path: Path
        artifact: Any
        if variant.trainer == "survey_majority":
            target_path = artifact_dir / f"{variant.variant_id}.joblib"
            artifact = MajorityDistributionBaseline().fit(train_records)
        elif variant.trainer == "survey_simple":
            target_path = artifact_dir / f"{variant.variant_id}.joblib"
            artifact = _fit_simple_model(calibration_records)
        elif variant.trainer == "survey_embedding":
            target_path = _embedding_bundle_path(artifact_dir, variant.resolved_artifact_group)
            if target_path.exists() and not force_retrain:
                continue
            backend_variants = [
                candidate
                for candidate in pack.enabled_variants
                if candidate.trainer == "survey_embedding"
                and candidate.resolved_artifact_group == variant.resolved_artifact_group
                and candidate.calibrated
            ]
            source_variant = backend_variants[0] if backend_variants else variant
            artifact = _fit_embedding_model(
                calibration_records,
                source_variant,
                pack.calibration_residual_modes,
            )
        else:
            continue
        joblib.dump(artifact, target_path)

    payload = {
        "pack_id": pack.pack_id,
        "split": split_name,
        "strategy": manifest["strategy"],
        "num_train_records": len(train_records),
        "num_validation_records": len(validation_records),
        "num_test_records": len(manifest["resolved_record_ids"]["test"]),
        "artifact_dir": str(artifact_dir),
        "variants": [variant.variant_id for variant in pack.enabled_variants],
    }
    write_json(manifest_path, payload)
    return payload


def evaluate_pack_split(
    pack: PackConfig,
    split_name: str,
    repo_root: Path | str = ".",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    records = _load_pack_records(pack, repo_root)
    if not pack.runnable or records is None:
        return _scaffold_outputs(
            pack,
            repo_root,
            reason="primary pack input is unavailable or pack is scaffold-only",
        )
    train_pack_split(pack, split_name, repo_root, force_retrain=force_retrain)
    split_payloads = load_or_build_pack_split_manifests(
        task_family=pack.task_family,
        records=records,
        strategies=pack.split_strategies,
        output_dir=_resolve_output_dir(pack.outputs.split_dir, repo_root),
    )
    manifest = split_payloads[split_name]
    test_records = _filter_survey_records(records, manifest["resolved_record_ids"]["test"])
    artifact_dir, report_dir = _split_dirs(pack, split_name, repo_root)
    results: list[dict[str, Any]] = []

    majority_path = artifact_dir / "majority_distribution.joblib"
    if majority_path.exists():
        majority = joblib.load(majority_path)
        results.append(evaluate_predictions(test_records, "majority_distribution", majority))

    simple_path = artifact_dir / "simple_supervised.joblib"
    if simple_path.exists():
        simple_artifact = joblib.load(simple_path)
        simple_model = (
            simple_artifact["survey_model"] if isinstance(simple_artifact, dict) else simple_artifact
        )
        results.append(evaluate_predictions(test_records, "simple_supervised", simple_model))

    for variant in pack.enabled_variants:
        if variant.trainer != "survey_embedding":
            continue
        bundle_path = _embedding_bundle_path(artifact_dir, variant.resolved_artifact_group)
        if not bundle_path.exists():
            continue
        bundle = joblib.load(bundle_path)
        calibration_stack = bundle.get("calibration_stack")
        predictor: Any = bundle["survey_model"]
        if variant.calibrated and calibration_stack is not None:
            predictor = CalibratedPredictor(bundle["survey_model"], calibration_stack)
        results.append(
            evaluate_predictions(
                test_records,
                variant.variant_id,
                predictor,
                support_detector=bundle.get("support_detector"),
            )
        )

    payload = {
        "pack_id": pack.pack_id,
        "split": split_name,
        "strategy": manifest["strategy"],
        "results": results,
    }
    write_json(report_dir / f"{split_name}.json", payload)
    return payload


def select_best_pack_model(
    pack: PackConfig,
    benchmark_summary: dict[str, Any],
    repo_root: Path | str = ".",
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    candidate_rows = benchmark_summary.get("candidate_summary", [])
    research_rows = [
        row for row in candidate_rows if bool(row.get("research_candidate", True))
    ]
    shippable_rows = [
        row
        for row in candidate_rows
        if bool(row.get("research_candidate", True)) and bool(row.get("shippable_candidate"))
    ]
    research_best = min(research_rows, key=lambda row: float(row["selection_score"])) if research_rows else None
    shippable_best = min(shippable_rows, key=lambda row: float(row["selection_score"])) if shippable_rows else research_best

    payload: dict[str, Any] = {
        "pack_id": pack.pack_id,
        "benchmark_status": benchmark_summary.get("benchmark_status", pack.benchmark_status),
        "research_best": research_best,
        "shippable_best": shippable_best,
    }
    if research_best is not None and pack.runnable:
        payload["research_artifact_path"] = str(
            _materialize_selected_artifact(
                pack,
                str(research_best["variant_id"]),
                repo_root,
                "research_best",
            )
        )
    if shippable_best is not None and pack.runnable:
        payload["shippable_artifact_path"] = str(
            _materialize_selected_artifact(
                pack,
                str(shippable_best["variant_id"]),
                repo_root,
                "shippable_best",
            )
        )
    selection_markdown = [
        f"# {pack.pack_id} best-model selection",
        "",
        f"- Research best: `{research_best['variant_id']}`" if research_best else "- Research best: `none`",
        f"- Shippable best: `{shippable_best['variant_id']}`" if shippable_best else "- Shippable best: `none`",
        "",
        "- Selection score balances mean JS, worst split JS, worst-slice JS, calibration, and risk quality.",
        "- No cross-family generalization claim is supported by these pack-specific results.",
    ]
    write_json(_resolve_output_dir(pack.outputs.selection_summary_json, repo_root), payload)
    write_markdown(
        _resolve_output_dir(pack.outputs.selection_summary_markdown, repo_root),
        "\n".join(selection_markdown),
    )
    return payload


def run_pack_benchmark(
    pack: PackConfig,
    repo_root: Path | str = ".",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    records = _load_pack_records(pack, repo_root)
    if not pack.runnable or records is None:
        return _scaffold_outputs(
            pack,
            repo_root,
            reason="primary pack input is unavailable or pack is scaffold-only",
        )

    split_payloads = load_or_build_pack_split_manifests(
        task_family=pack.task_family,
        records=records,
        strategies=pack.split_strategies,
        output_dir=_resolve_output_dir(pack.outputs.split_dir, repo_root),
    )
    training_summary = {
        "pack_id": pack.pack_id,
        "task_type": pack.task_type,
        "split_strategies": pack.split_strategies,
        "record_count": len(records),
        "variants": [variant.variant_id for variant in pack.enabled_variants],
        "splits": [],
    }
    split_reports: dict[str, dict[str, Any]] = {}
    for split_name in pack.split_strategies:
        training_summary["splits"].append(
            train_pack_split(pack, split_name, repo_root, force_retrain=force_retrain)
        )
        split_reports[split_name] = evaluate_pack_split(
            pack,
            split_name,
            repo_root,
            force_retrain=force_retrain,
        )

    write_json(_resolve_output_dir(pack.outputs.training_summary, repo_root), training_summary)
    summary = summarize_pack_benchmark(pack, split_reports)
    write_json(_resolve_output_dir(pack.outputs.benchmark_summary_json, repo_root), summary)
    write_markdown(
        _resolve_output_dir(pack.outputs.benchmark_summary_markdown, repo_root),
        build_pack_benchmark_markdown(pack, summary),
    )
    selection = select_best_pack_model(pack, summary, repo_root)

    research_best = selection.get("research_best") or {}
    support_lines = [
        f"# {pack.pack_id} support and uncertainty notes",
        "",
        *[f"- {note}" for note in pack.support_boundary],
        "",
        f"- Research winner mean abstain-candidate rate: `{float(research_best.get('mean_abstain_candidate_rate', 0.0)):.4f}`",
        "- Benchmark evidence is limited to within-pack splits only.",
    ]
    failure_lines = [
        f"# {pack.pack_id} failure modes",
        "",
        f"- Worst split for research winner: `{research_best.get('worst_split_name', 'n/a')}`",
        f"- Worst split JS for research winner: `{float(research_best.get('worst_split_js_divergence', 0.0)):.4f}`",
        *[f"- {note}" for note in pack.unsupported_claims],
    ]
    write_markdown(_resolve_output_dir(pack.outputs.support_notes, repo_root), "\n".join(support_lines))
    write_markdown(
        _resolve_output_dir(pack.outputs.failure_mode_notes, repo_root),
        "\n".join(failure_lines),
    )
    return summary
