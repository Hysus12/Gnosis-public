from __future__ import annotations

import argparse
from collections import Counter

from spbce.data.datasets import load_survey_records
from spbce.utils.io import write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    args = parser.parse_args()

    records = []
    for path in args.inputs:
        records.extend(load_survey_records(path))

    write_jsonl(args.output, [record.model_dump(mode="json") for record in records])
    write_json(
        args.summary_output,
        {
            "record_count": len(records),
            "survey_family_count": len({record.survey_family for record in records if record.survey_family}),
            "country_count": len({record.country for record in records if record.country}),
            "question_family_count": len(
                {record.question_family for record in records if record.question_family}
            ),
            "language_count": len(
                {record.source_language for record in records if record.source_language}
            ),
            "survey_family_counts": dict(
                sorted(Counter(record.survey_family or "unknown" for record in records).items())
            ),
            "country_counts": dict(
                sorted(Counter(record.country or "unknown" for record in records).items())
            ),
            "question_family_counts": dict(
                sorted(Counter(record.question_family or "unknown" for record in records).items())
            ),
            "sources": args.inputs,
        },
    )
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
