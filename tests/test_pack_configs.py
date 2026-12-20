from __future__ import annotations

from spbce.packs import load_pack_config, load_pack_registry


def test_gss_pack_config_loads() -> None:
    pack = load_pack_config("configs/packs/gss.yaml")
    assert pack.pack_id == "Gno-2.5-GSS"
    assert pack.task_family == "survey_prior"
    assert "group_aware" in pack.split_strategies
    assert any(variant.variant_id == "embedding_catboost_hashing" for variant in pack.enabled_variants)


def test_pack_registry_includes_expected_packs() -> None:
    registry = load_pack_registry("configs/packs/registry.yaml")
    pack_ids = {entry.pack_id for entry in registry}
    assert {"Gno-2.5-GSS", "Gno-2.5-TSCS", "Gno-2.5-OEC1"}.issubset(pack_ids)
    assert all(entry.config_path.endswith(".yaml") for entry in registry)
