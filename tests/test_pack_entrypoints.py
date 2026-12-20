from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from spbce.packs import load_pack_config, run_pack_benchmark
from spbce.utils.io import read_json, write_jsonl


def _local_tmp_path(name: str) -> Path:
    path = Path("artifacts") / "pytest_tmp" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_run_pack_benchmark_generates_reports(survey_records) -> None:  # type: ignore[no-untyped-def]
    tmp_path = _local_tmp_path("pack_benchmark")
    temporal_records = [
        record.model_copy(
            update={
                "time_start": f"{2020 + index}-01-01",
                "survey_wave": str(2020 + index),
            }
        )
        for index, record in enumerate(survey_records)
    ]
    input_path = tmp_path / "survey_records.jsonl"
    write_jsonl(input_path, [record.model_dump(mode="json") for record in temporal_records])

    config_path = tmp_path / "pack.yaml"
    config_payload = {
        "pack_id": "Test-GSS-Pack",
        "pack_slug": "test_gss",
        "name": "Test-GSS-Pack",
        "family_label": "Test pack",
        "availability_status": "runnable",
        "benchmark_status": "benchmarked",
        "geography": ["test"],
        "language": ["en"],
        "construct_coverage": ["test"],
        "support_boundary": ["test-only within-pack evidence"],
        "unsupported_claims": ["no cross-family claim"],
        "data_access_notes": ["test fixture"],
        "todos": [],
        "dataset": {
            "sources": ["fixture"],
            "primary_input": str(input_path),
            "ingestion_entrypoint": "tests",
            "preprocessing_entrypoint": "tests",
        },
        "task": {
            "family": "survey_prior",
            "task_type": "opinion_distribution_prediction",
            "target_format": "categorical response distribution",
            "supported_input_schema": "SurveyRecord",
            "question_families": ["test"],
            "target_families": ["observed_distribution"],
        },
        "schema_mapping": {"canonical_record": "SurveyRecord"},
        "split_strategies": ["group_aware", "held_out_question_family"],
        "candidate_variants": [
            {
                "variant_id": "majority_distribution",
                "trainer": "survey_majority",
                "display_name": "Majority",
            },
            {
                "variant_id": "simple_supervised",
                "trainer": "survey_simple",
                "display_name": "Simple",
                "shippable_candidate": True,
            },
            {
                "variant_id": "embedding_catboost_hashing",
                "trainer": "survey_embedding",
                "backend": "hashing",
                "display_name": "Hashing",
                "shippable_candidate": True,
                "params": {"hashing_n_features": 64},
            },
        ],
        "calibration": {"residual_modes": ["question_family"]},
        "metrics": ["js_divergence", "worst_slice_js", "ece"],
        "docs": {
            "dataset_card": "docs/dataset_cards/gss.md",
            "pack_card": "docs/pack_cards/gno_2_5_gss.md",
        },
        "outputs": {
            "split_dir": str(tmp_path / "splits"),
            "artifact_root": str(tmp_path / "artifacts"),
            "report_root": str(tmp_path / "reports"),
            "training_summary": str(tmp_path / "reports" / "training_summary.json"),
            "benchmark_summary_json": str(tmp_path / "reports" / "benchmark_summary.json"),
            "benchmark_summary_markdown": str(tmp_path / "reports" / "benchmark_summary.md"),
            "selection_summary_json": str(tmp_path / "reports" / "best_model_selection.json"),
            "selection_summary_markdown": str(tmp_path / "reports" / "best_model_selection.md"),
            "failure_mode_notes": str(tmp_path / "reports" / "failure_modes.md"),
            "support_notes": str(tmp_path / "reports" / "support_uncertainty.md"),
        },
    }
    config_path.write_text(yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8")

    pack = load_pack_config(config_path)
    summary = run_pack_benchmark(pack, Path.cwd(), force_retrain=True)

    benchmark_summary = read_json(tmp_path / "reports" / "benchmark_summary.json")
    selection_summary = read_json(tmp_path / "reports" / "best_model_selection.json")
    benchmark_markdown = (tmp_path / "reports" / "benchmark_summary.md").read_text(encoding="utf-8")
    assert summary["pack_id"] == "Test-GSS-Pack"
    assert benchmark_summary["candidate_summary"]
    assert selection_summary["research_best"]["variant_id"] in {
        "majority_distribution",
        "simple_supervised",
        "embedding_catboost_hashing",
    }
    assert "Split winners" in benchmark_markdown
