from __future__ import annotations

import argparse

from spbce.preprocessing.anes import ingest_anes_survey_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/anes.yaml")
    parser.add_argument("--output", default="data/interim/anes_survey_records.jsonl")
    args = parser.parse_args()
    records = ingest_anes_survey_records(args.config, args.output)
    print(f"Wrote {len(records)} ANES survey records to {args.output}")


if __name__ == "__main__":
    main()
