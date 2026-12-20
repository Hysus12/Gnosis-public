from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from spbce.data.audits import audit_split_manifest
from spbce.data.datasets import load_survey_records
from spbce.data.splits import (
    build_leave_one_country_out_family,
    build_leave_one_survey_out_family,
    resolve_record_ids_for_split,
    write_split_manifests,
)
from spbce.schema.canonical import stable_hash
from spbce.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bundle-name", default="frozen_benchmark_v1")
    args = parser.parse_args()

    records = load_survey_records(args.input)
    output_dir = Path(args.output_dir)
    split_dir = output_dir / "splits"
    audit_dir = output_dir / "audits"
    manifests = write_split_manifests(records, split_dir)
    audit_payloads: dict[str, object] = {}
    for strategy, payload in manifests.items():
        audit = audit_split_manifest(records, payload)
        audit_payloads[strategy] = audit.to_dict()
        write_json(audit_dir / f"{strategy}_audit.json", audit.to_dict())

    family_split_paths: dict[str, dict[str, str]] = {
        "leave_one_survey_out": {},
        "leave_one_country_out": {},
    }
    family_audit_paths: dict[str, dict[str, str]] = {
        "leave_one_survey_out": {},
        "leave_one_country_out": {},
    }
    survey_family_dir = split_dir / "leave_one_survey_out_family"
    survey_audit_dir = audit_dir / "leave_one_survey_out_family"
    for slug, manifest in build_leave_one_survey_out_family(records).items():
        payload = manifest.to_dict() | {"resolved_record_ids": resolve_record_ids_for_split(records, manifest)}
        write_json(survey_family_dir / f"{slug}.json", payload)
        audit = audit_split_manifest(records, payload)
        write_json(survey_audit_dir / f"{slug}_audit.json", audit.to_dict())
        family_split_paths["leave_one_survey_out"][slug] = str(survey_family_dir / f"{slug}.json")
        family_audit_paths["leave_one_survey_out"][slug] = str(survey_audit_dir / f"{slug}_audit.json")

    country_family_dir = split_dir / "leave_one_country_out_family"
    country_audit_dir = audit_dir / "leave_one_country_out_family"
    for slug, manifest in build_leave_one_country_out_family(records).items():
        payload = manifest.to_dict() | {"resolved_record_ids": resolve_record_ids_for_split(records, manifest)}
        write_json(country_family_dir / f"{slug}.json", payload)
        audit = audit_split_manifest(records, payload)
        write_json(country_audit_dir / f"{slug}_audit.json", audit.to_dict())
        family_split_paths["leave_one_country_out"][slug] = str(country_family_dir / f"{slug}.json")
        family_audit_paths["leave_one_country_out"][slug] = str(country_audit_dir / f"{slug}_audit.json")

    bundle_manifest = {
        "bundle_name": args.bundle_name,
        "source_input": args.input,
        "dataset_fingerprint": stable_hash(*(record.record_id for record in records[:500])),
        "record_count": len(records),
        "survey_family_counts": dict(
            sorted(Counter(record.survey_family or record.dataset_id for record in records).items())
        ),
        "country_counts": dict(
            sorted(Counter(record.country or "unknown" for record in records).items())
        ),
        "split_manifest_paths": {
            strategy: str(split_dir / f"{strategy}.json") for strategy in manifests
        },
        "audit_paths": {
            strategy: str(audit_dir / f"{strategy}_audit.json") for strategy in manifests
        },
        "split_family_paths": family_split_paths,
        "split_family_audit_paths": family_audit_paths,
    }
    write_json(output_dir / "frozen_bundle_manifest.json", bundle_manifest)
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                f"# Frozen Benchmark Bundle: {args.bundle_name}",
                "",
                f"- Source input: `{args.input}`",
                f"- Record count: `{len(records)}`",
                f"- Survey families: `{len(bundle_manifest['survey_family_counts'])}`",
                f"- Countries: `{len(bundle_manifest['country_counts'])}`",
                "- Standard splits: group_aware, temporal, held_out_question_family, held_out_population, leave_one_survey_out, leave_one_country_out, leave_one_language_out, leave_one_wave_out",
                "- Enumerated split families:",
                f"  - leave_one_survey_out_family: `{len(family_split_paths['leave_one_survey_out'])}` manifests",
                f"  - leave_one_country_out_family: `{len(family_split_paths['leave_one_country_out'])}` manifests",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote frozen benchmark bundle to {output_dir}")


if __name__ == "__main__":
    main()
