from __future__ import annotations

import pytest

import json
from pathlib import Path

from spbce.data.datasets import load_survey_records
from spbce.packs.config import load_pack_registry

from scripts.build_family_pack_analysis_report import (
    DEFAULT_SEED,
    PACK_ORDER,
    _load_pack_bundle,
    build_family_pack_analysis_report,
    select_example_record,
)


@pytest.mark.external_data
def test_analysis_bundle_loading_matches_expected_artifacts() -> None:
    repo_root = Path.cwd()
    registry = load_pack_registry(repo_root / "configs" / "packs" / "registry.yaml")
    bundles = [_load_pack_bundle(repo_root, slug, registry) for slug in PACK_ORDER]

    assert [bundle["pack"].pack_id for bundle in bundles] == [
        "Gno-2.5-GSS",
        "Gno-2.5-ANES",
        "Gno-2.5-ESS",
    ]
    assert bundles[0]["selection_summary"]["research_best"]["variant_id"] == "embedding_catboost_calibrated"
    assert bundles[1]["selection_summary"]["shippable_best"]["variant_id"] == "embedding_catboost_hashing"
    assert bundles[2]["benchmark_summary"]["candidate_summary"][0]["variant_id"] == "embedding_catboost_calibrated"
    assert all(bundle["selection_summary"]["research_best"]["worst_split_name"] == "held_out_question_family" for bundle in bundles)


@pytest.mark.external_data
def test_analysis_example_selection_is_reproducible() -> None:
    expected_record_ids = {
        "Gno-2.5-GSS": "b9f82afee20e387915ccac505c2381365d4be1d4",
        "Gno-2.5-ANES": "1617b4cd9dad69d7d84dfb1fca8689ac383f6193",
        "Gno-2.5-ESS": "98c4e22515d9e2205ec3a3cc0b6fd39ed069c785",
    }

    for slug, pack_id in zip(PACK_ORDER, expected_record_ids, strict=True):
        records = load_survey_records(Path("data/interim") / f"{slug}_survey_records.jsonl")
        selected_once = select_example_record(records, pack_id, DEFAULT_SEED)
        selected_twice = select_example_record(records, pack_id, DEFAULT_SEED)

        assert selected_once.record_id == selected_twice.record_id
        assert selected_once.record_id == expected_record_ids[pack_id]


@pytest.mark.external_data
def test_analysis_report_pipeline_outputs_are_created(tmp_path: Path) -> None:
    payload = build_family_pack_analysis_report(
        repo_root=Path.cwd(),
        output_root=tmp_path,
        seed=DEFAULT_SEED,
        worked_model_kind="research_best",
        write_pdf=False,
    )

    comparison_csv = Path(payload["comparison_csv"])
    comparison_json = Path(payload["comparison_json"])
    markdown_report = Path(payload["markdown_report"])

    assert comparison_csv.exists()
    assert comparison_json.exists()
    assert markdown_report.exists()
    assert not Path(payload["pdf_report"]).exists()
    assert all(Path(path).exists() for path in payload["figure_paths"].values())

    rows = json.loads(comparison_json.read_text(encoding="utf-8"))
    assert [row["pack_id"] for row in rows] == [
        "Gno-2.5-GSS",
        "Gno-2.5-ANES",
        "Gno-2.5-ESS",
    ]
    assert "within-family benchmark evidence" in markdown_report.read_text(encoding="utf-8")
    assert any("ESS remains research-only" in note for note in payload["consistency_notes"])
