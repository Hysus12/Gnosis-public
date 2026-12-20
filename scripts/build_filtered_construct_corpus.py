from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from spbce.constructs.catalog import load_construct_entry_index
from spbce.data.datasets import load_survey_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--construct-config", required=True)
    parser.add_argument("--include-tiers", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    entry_index = load_construct_entry_index(args.construct_config)
    include_tiers = set(args.include_tiers)

    filtered = [
        record
        for record in records
        if (entry := entry_index.get((str(record.survey_family), str(record.question_id))))
        and entry.tier in include_tiers
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in filtered:
            handle.write(record.model_dump_json() + "\n")

    summary = {
        "input_record_count": len(records),
        "output_record_count": len(filtered),
        "included_tiers": sorted(include_tiers),
        "survey_family_counts": dict(sorted(Counter(str(record.survey_family) for record in filtered).items())),
        "question_family_counts": dict(sorted(Counter(str(record.question_family) for record in filtered).items())),
        "question_id_counts": dict(
            sorted(Counter(f"{record.survey_family}:{record.question_id}" for record in filtered).items())
        ),
    }
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
