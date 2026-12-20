from __future__ import annotations

import argparse
from dataclasses import asdict

from spbce.preprocessing.ess import build_ess_survey_records
from spbce.utils.io import write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/ess.yaml")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="One or more ESS integrated .sav files. Overrides the source_paths declared in the config.",
    )
    parser.add_argument("--output", default="data/interim/ess_survey_records.jsonl")
    parser.add_argument("--summary-output", default="reports/data/ess_ingestion_summary.json")
    parser.add_argument("--min-sample-size", type=int, default=60)
    args = parser.parse_args()

    records, summary = build_ess_survey_records(
        config_path=args.config,
        source_paths=args.inputs,
        min_sample_size=args.min_sample_size,
    )
    write_jsonl(args.output, [record.model_dump(mode="json") for record in records])
    write_json(
        args.summary_output,
        {
            **asdict(summary),
            "question_families": sorted({record.question_family for record in records}),
            "countries": sorted({record.country for record in records if record.country}),
            "languages": sorted({record.source_language for record in records if record.source_language}),
        },
    )
    print(f"Wrote {len(records)} ESS survey records to {args.output}")


if __name__ == "__main__":
    main()
