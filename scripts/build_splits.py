from __future__ import annotations

import argparse

from spbce.data.audits import audit_split_manifest
from spbce.data.datasets import load_survey_records
from spbce.data.splits import write_split_manifests
from spbce.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/processed/splits")
    parser.add_argument("--audit-output-dir")
    args = parser.parse_args()

    records = load_survey_records(args.input)
    manifests = write_split_manifests(records, args.output_dir)
    audit_output_dir = args.audit_output_dir or f"{args.output_dir}/audits"
    audit_summary: dict[str, object] = {}
    for strategy, payload in manifests.items():
        audit = audit_split_manifest(records, payload)
        write_json(f"{audit_output_dir}/{strategy}_audit.json", audit.to_dict())
        audit_summary[strategy] = audit.to_dict()
    write_json(f"{audit_output_dir}/summary.json", audit_summary)
    print(f"Wrote {len(manifests)} split manifests to {args.output_dir}")


if __name__ == "__main__":
    main()
