from __future__ import annotations

import argparse
from pathlib import Path

from spbce.preprocessing.tabular_survey import (
    TabularSurveySourceConfig,
    build_grouped_survey_records,
    load_tabular_frame,
)
from spbce.utils.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = TabularSurveySourceConfig.from_yaml(args.config)
    source_path = Path(config.source_path)
    if not source_path.exists():
        raise RuntimeError(
            f"Configured source file does not exist: {source_path}. "
            "Update the config to point at your local downloaded dataset file."
        )
    columns = sorted(
        {
            *config.group_keys,
            *(config.population_mapping.values()),
            *(spec.column for spec in config.question_specs),
            *( [config.country_column] if config.country_column else [] ),
            *( [config.language_column] if config.language_column else [] ),
            *( [config.year_column] if config.year_column else [] ),
            *( [config.wave_column] if config.wave_column else [] ),
            *( [config.weight_column] if config.weight_column else [] ),
            *( [config.survey_mode_column] if config.survey_mode_column else [] ),
        }
    )
    frame = load_tabular_frame(
        source_path,
        file_format=config.file_format,
        columns=columns,
    )
    records = build_grouped_survey_records(frame, config=config)
    write_jsonl(args.output, [record.model_dump(mode="json") for record in records])
    print(f"Wrote {len(records)} survey records to {args.output}")


if __name__ == "__main__":
    main()
