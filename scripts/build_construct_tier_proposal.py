from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from spbce.constructs.catalog import load_construct_entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--construct-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    entries = load_construct_entries(args.construct_config)
    by_action: dict[str, list[object]] = defaultdict(list)
    by_tier: dict[str, list[object]] = defaultdict(list)
    for entry in entries:
        by_action[entry.benchmark_action].append(entry)
        by_tier[entry.tier].append(entry)

    lines = [
        "# Construct Tier Proposal",
        "",
        "## Tier Summary",
        "",
    ]
    for tier in ["tier1_exact", "tier2_approximate", "tier3_noisy"]:
        tier_entries = by_tier.get(tier, [])
        lines.append(f"- `{tier}`: `{len(tier_entries)}` source variables")
    lines.extend(
        [
            "",
            "## Proposed Actions",
            "",
            "| action | survey | source variable | current family | proposed family | quality | confidence |",
            "| --- | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for action in [
        "keep",
        "move_to_approximate_only_bucket",
        "split",
        "drop_from_main_benchmark",
    ]:
        for entry in sorted(
            by_action.get(action, []),
            key=lambda item: (item.survey_family, item.source_variable),
        ):
            lines.append(
                "| {action} | {survey} | {source} | {current} | {proposed} | {quality} | {confidence:.2f} |".format(
                    action=action,
                    survey=entry.survey_family,
                    source=entry.source_variable,
                    current=entry.current_question_family,
                    proposed=entry.proposed_family,
                    quality=entry.mapping_quality_label,
                    confidence=entry.mapping_confidence,
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Tier 1 should define the strict anchor-only benchmark.",
            "- Tier 2 can be used for auxiliary retrieval or training, but should stay out of the strict held-out transfer scorecard.",
            "- Tier 3 should be split or dropped before claiming construct-level cross-survey generalization.",
        ]
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
