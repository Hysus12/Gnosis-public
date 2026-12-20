from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from spbce.constructs.catalog import load_construct_entries
from spbce.data.datasets import load_survey_records


def _joined(values: set[str]) -> str:
    return "; ".join(sorted(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--construct-config", required=True)
    parser.add_argument("--csv-output", required=True)
    parser.add_argument("--markdown-output", required=True)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    entries = load_construct_entries(args.construct_config)
    aggregate: dict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {
            "survey_waves": set(),
            "countries": set(),
            "languages": set(),
            "sample_count": 0,
            "record_count": 0,
            "options": set(),
            "question_text": None,
            "normalized_question_text": None,
            "normalized_option_text": set(),
            "question_family": None,
        }
    )
    for record in records:
        key = (str(record.survey_family), str(record.question_id))
        if key not in {(entry.survey_family, entry.source_variable) for entry in entries}:
            continue
        item = aggregate[key]
        if record.survey_wave:
            item["survey_waves"].add(str(record.survey_wave))
        if record.country:
            item["countries"].add(str(record.country))
        if record.source_language:
            item["languages"].add(str(record.source_language))
        item["sample_count"] = int(item["sample_count"]) + int(record.sample_size or 0)
        item["record_count"] = int(item["record_count"]) + 1
        item["options"].update(str(option) for option in record.options)
        item["normalized_option_text"].update(
            str(option) for option in (record.normalized_option_text or [])
        )
        item["question_text"] = item["question_text"] or record.question_text
        item["normalized_question_text"] = (
            item["normalized_question_text"] or record.normalized_question_text
        )
        item["question_family"] = item["question_family"] or record.question_family

    rows: list[dict[str, object]] = []
    for entry in entries:
        stats = aggregate[entry.key]
        rows.append(
            {
                "survey_family": entry.survey_family,
                "survey_wave": _joined(stats["survey_waves"]),
                "source_variable_name": entry.source_variable,
                "original_question_text": stats["question_text"] or "",
                "original_option_text": _joined(stats["options"]),
                "current_question_family": stats["question_family"] or entry.current_question_family,
                "normalized_question_text": stats["normalized_question_text"] or "",
                "normalized_option_text": _joined(stats["normalized_option_text"]),
                "scale_direction": entry.scale_direction,
                "polarity": entry.polarity,
                "reverse_coded": entry.reverse_coded,
                "country_coverage": _joined(stats["countries"]),
                "country_coverage_count": len(stats["countries"]),
                "language_coverage": _joined(stats["languages"]),
                "language_coverage_count": len(stats["languages"]),
                "sample_count": int(stats["sample_count"]),
                "record_count": int(stats["record_count"]),
                "mapping_confidence": entry.mapping_confidence,
                "mapping_quality_label": entry.mapping_quality_label,
                "tier": entry.tier,
                "benchmark_action": entry.benchmark_action,
                "notes": entry.notes,
            }
        )

    frame = pd.DataFrame(rows).sort_values(
        ["tier", "survey_family", "source_variable_name"],
        kind="stable",
    )
    csv_path = Path(args.csv_output)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)

    tier_counts = frame["tier"].value_counts().to_dict()
    action_counts = frame["benchmark_action"].value_counts().to_dict()
    lines = [
        "# Construct Audit",
        "",
        f"- Source records: `{len(records)}`",
        f"- Audited source variables: `{len(frame)}`",
        f"- Tier counts: `{tier_counts}`",
        f"- Action counts: `{action_counts}`",
        "",
        "| survey | source variable | current family | tier | quality | action | countries | languages | records | sample count |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in frame.to_dict(orient="records"):
        lines.append(
            "| {survey_family} | {source_variable_name} | {current_question_family} | {tier} | {mapping_quality_label} | {benchmark_action} | {country_coverage_count} | {language_coverage_count} | {record_count} | {sample_count} |".format(
                **row
            )
        )
    markdown_path = Path(args.markdown_output)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
