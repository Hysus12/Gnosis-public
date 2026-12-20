from __future__ import annotations

from pathlib import Path

from spbce.constructs.catalog import load_construct_entries, load_construct_entry_index
from spbce.survey_prior.embedding_catboost import build_text_embedder


def test_construct_catalog_loads_expected_entries() -> None:
    config_path = Path("configs/data/construct_tiers_v1.yaml")
    entries = load_construct_entries(config_path)
    entry_index = load_construct_entry_index(config_path)
    assert len(entries) == 14
    assert ("GSS", "trust") in entry_index
    assert entry_index[("GSS", "partyid")].benchmark_action == "split"
    assert entry_index[("WVSEVS", "A165")].tier == "tier1_exact"


def test_hashing_embedder_disk_cache_round_trip(tmp_path: Path) -> None:
    embedder = build_text_embedder(
        text_embedder_backend="hashing",
        text_embedder_model_name="intfloat/multilingual-e5-base",
        hashing_n_features=32,
        cache_dir=str(tmp_path / "embed_cache"),
    )
    first = embedder.embed_texts(["alpha", "beta"])
    second = build_text_embedder(
        text_embedder_backend="hashing",
        text_embedder_model_name="intfloat/multilingual-e5-base",
        hashing_n_features=32,
        cache_dir=str(tmp_path / "embed_cache"),
    ).embed_texts(["alpha", "beta"])
    assert first.shape == second.shape
    assert (first == second).all()
