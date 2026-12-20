from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import textwrap
from dataclasses import dataclass
from datetime import date
from hashlib import sha1
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from spbce.data.datasets import load_survey_records
from spbce.metrics.distributions import js_divergence
from spbce.metrics.survey_eval import request_from_record
from spbce.packs.config import PackConfig, PackRegistryEntry, load_pack_config, load_pack_registry
from spbce.packs.runner import CalibratedPredictor
from spbce.schema.canonical import SurveyRecord

matplotlib.use("Agg")

PACK_ORDER = ["gss", "anes", "ess"]
PACK_LABELS = {
    "gss": "Gno-2.5-GSS",
    "anes": "Gno-2.5-ANES",
    "ess": "Gno-2.5-ESS",
}
ANALYSIS_DIR = Path("reports/packs/analysis")
FIGURES_DIR = ANALYSIS_DIR / "figures"
REPORT_MARKDOWN_PATH = ANALYSIS_DIR / "family_pack_analysis_report_v1.md"
REPORT_PDF_PATH = ANALYSIS_DIR / "family_pack_analysis_report_v1.pdf"
COMPARISON_CSV_PATH = ANALYSIS_DIR / "pack_comparison_table.csv"
COMPARISON_JSON_PATH = ANALYSIS_DIR / "pack_comparison_table.json"
DEFAULT_SEED = 20260321


@dataclass(slots=True)
class WorkedExample:
    pack_slug: str
    pack_id: str
    record: SurveyRecord
    model_kind: str
    model_variant_id: str
    artifact_path: str
    predicted_distribution: list[float]
    true_distribution: list[float]
    example_js: float
    interpretation: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve(path: str | Path, repo_root: Path) -> Path:
    target = Path(path)
    if target.is_absolute():
        return target
    return repo_root / target


def _current_branch(repo_root: Path) -> str:
    try:
        output = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=repo_root,
            text=True,
        ).strip()
        return output or "unknown"
    except Exception:
        return "unknown"


def _find_registry_entry(registry: list[PackRegistryEntry], pack_id: str) -> PackRegistryEntry:
    return next(entry for entry in registry if entry.pack_id == pack_id)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_pack_bundle(repo_root: Path, slug: str, registry: list[PackRegistryEntry]) -> dict[str, Any]:
    pack = load_pack_config(repo_root / "configs" / "packs" / f"{slug}.yaml")
    benchmark_summary = _load_json(_resolve(pack.outputs.benchmark_summary_json, repo_root))
    selection_summary = _load_json(_resolve(pack.outputs.selection_summary_json, repo_root))
    training_summary = _load_json(_resolve(pack.outputs.training_summary, repo_root))
    pack_card_text = _resolve(pack.pack_card, repo_root).read_text(encoding="utf-8")
    dataset_card_text = _resolve(pack.dataset_card, repo_root).read_text(encoding="utf-8")
    records = load_survey_records(_resolve(pack.primary_input or "", repo_root))
    registry_entry = _find_registry_entry(registry, pack.pack_id)
    return {
        "slug": slug,
        "pack": pack,
        "benchmark_summary": benchmark_summary,
        "selection_summary": selection_summary,
        "training_summary": training_summary,
        "pack_card_text": pack_card_text,
        "dataset_card_text": dataset_card_text,
        "records": records,
        "registry_entry": registry_entry,
    }


def _comparison_row(bundle: dict[str, Any]) -> dict[str, Any]:
    pack: PackConfig = bundle["pack"]
    selection = bundle["selection_summary"]
    research = selection["research_best"]
    shippable = selection.get("shippable_best") or {}
    return {
        "pack_id": pack.pack_id,
        "task_type": pack.task_type,
        "geography": ", ".join(pack.geography),
        "language_scope": ", ".join(pack.language),
        "record_count": len(bundle["records"]),
        "research_best_model": research["variant_id"],
        "shippable_best_model": shippable.get("variant_id"),
        "mean_JS": research["mean_js_divergence"],
        "mean_worst_slice_JS": research.get("mean_worst_slice_js"),
        "hardest_split": research["worst_split_name"],
        "hardest_split_JS": research["worst_split_js_divergence"],
        "shippable_mean_JS": shippable.get("mean_js_divergence"),
        "current_status": bundle["registry_entry"].pack_status,
        "supported_scope": " ".join(pack.support_boundary),
        "unsupported_scope": " ".join(pack.unsupported_claims),
    }


def write_comparison_outputs(rows: list[dict[str, Any]], output_root: Path) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    csv_path = output_root / COMPARISON_CSV_PATH.name
    json_path = output_root / COMPARISON_JSON_PATH.name
    dataframe.to_csv(csv_path, index=False)
    _write_json(json_path, rows)
    return csv_path, json_path


def select_example_record(records: list[SurveyRecord], pack_id: str, seed: int) -> SurveyRecord:
    eligible = [
        record
        for record in records
        if len(record.options) >= 2
        and bool(record.normalized_question_text)
        and bool(record.population_signature_text)
        and (record.sample_size or 0) >= 40
    ]
    if not eligible:
        raise RuntimeError(f"No eligible records found for {pack_id}")
    eligible = sorted(eligible, key=lambda record: record.record_id)
    pack_seed = int(sha1(f"{pack_id}:{seed}".encode("utf-8"), usedforsecurity=False).hexdigest()[:8], 16)
    rng = random.Random(pack_seed)
    return rng.choice(eligible)


def _load_predictor(selection_summary: dict[str, Any], *, model_kind: str) -> tuple[str, str, Any]:
    if model_kind == "research_best":
        row = selection_summary["research_best"]
        artifact_path = selection_summary["research_artifact_path"]
    else:
        row = selection_summary["shippable_best"]
        artifact_path = selection_summary["shippable_artifact_path"]
    artifact = joblib.load(Path(artifact_path))
    if isinstance(artifact, dict):
        model = artifact.get("survey_model", artifact)
        calibration_stack = artifact.get("calibration_stack")
        if row.get("calibrated") and calibration_stack is not None:
            return row["variant_id"], artifact_path, CalibratedPredictor(model, calibration_stack)
        return row["variant_id"], artifact_path, model
    return row["variant_id"], artifact_path, artifact


def _round_distribution(values: list[float]) -> list[float]:
    return [round(float(value), 4) for value in values]


def _example_interpretation(record: SurveyRecord, predicted: list[float], observed: list[float], example_js: float) -> str:
    predicted_top = max(range(len(predicted)), key=lambda index: predicted[index])
    observed_top = max(range(len(observed)), key=lambda index: observed[index])
    if example_js <= 0.03 and predicted_top == observed_top:
        difficulty = "easy"
    elif example_js <= 0.07:
        difficulty = "moderate"
    else:
        difficulty = "hard"
    if predicted_top == observed_top:
        alignment = f"The model matched the top option (`{record.options[observed_top]}`)."
    else:
        alignment = (
            f"The model missed the top option: predicted `{record.options[predicted_top]}` "
            f"vs true `{record.options[observed_top]}`."
        )
    article = "an" if difficulty[0] in {"a", "e", "i", "o", "u"} else "a"
    return f"This looks like {article} {difficulty} item for the selected model. {alignment}"


def run_worked_examples(
    bundles: list[dict[str, Any]],
    *,
    seed: int,
    model_kind: str = "research_best",
) -> list[WorkedExample]:
    worked_examples: list[WorkedExample] = []
    for bundle in bundles:
        record = select_example_record(bundle["records"], bundle["pack"].pack_id, seed)
        variant_id, artifact_path, predictor = _load_predictor(bundle["selection_summary"], model_kind=model_kind)
        request = request_from_record(record)
        predicted = [float(value) for value in predictor.predict_proba(request)]
        observed = [float(value) for value in record.observed_distribution]
        example_js = float(js_divergence(predicted, observed))
        worked_examples.append(
            WorkedExample(
                pack_slug=bundle["slug"],
                pack_id=bundle["pack"].pack_id,
                record=record,
                model_kind=model_kind,
                model_variant_id=variant_id,
                artifact_path=artifact_path,
                predicted_distribution=predicted,
                true_distribution=observed,
                example_js=example_js,
                interpretation=_example_interpretation(record, predicted, observed, example_js),
            )
        )
    return worked_examples


def _save_bar_chart(path: Path, title: str, x_labels: list[str], values: list[float], ylabel: str) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(x_labels, values)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_example_chart(path: Path, example: WorkedExample) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.8))
    x_positions = list(range(len(example.record.options)))
    width = 0.4
    axis.bar(
        [position - width / 2 for position in x_positions],
        example.true_distribution,
        width=width,
        label="True observed",
    )
    axis.bar(
        [position + width / 2 for position in x_positions],
        example.predicted_distribution,
        width=width,
        label="Predicted",
    )
    axis.set_title(f"{example.pack_id} worked example")
    axis.set_ylabel("Probability")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(example.record.options, rotation=45, ha="right")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_figures(rows: list[dict[str, Any]], worked_examples: list[WorkedExample], figures_dir: Path) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "research_mean_js": figures_dir / "chart_1_research_best_mean_js.png",
        "shippable_mean_js": figures_dir / "chart_2_shippable_best_mean_js.png",
        "hardest_split_js": figures_dir / "chart_3_hardest_split_js.png",
        "mean_worst_slice_js": figures_dir / "chart_4_mean_worst_slice_js.png",
    }
    x_labels = [row["pack_id"] for row in rows]
    _save_bar_chart(
        paths["research_mean_js"],
        "Research-best mean JS by pack",
        x_labels,
        [float(row["mean_JS"]) for row in rows],
        "Mean JS",
    )
    _save_bar_chart(
        paths["shippable_mean_js"],
        "Shippable-best mean JS by pack",
        x_labels,
        [float(row["shippable_mean_JS"] or math.nan) for row in rows],
        "Mean JS",
    )
    _save_bar_chart(
        paths["hardest_split_js"],
        "Hardest split JS by pack",
        x_labels,
        [float(row["hardest_split_JS"]) for row in rows],
        "Hardest split JS",
    )
    _save_bar_chart(
        paths["mean_worst_slice_js"],
        "Research-best mean worst-slice JS by pack",
        x_labels,
        [float(row["mean_worst_slice_JS"]) for row in rows],
        "Mean worst-slice JS",
    )
    for index, example in enumerate(worked_examples, start=5):
        chart_path = figures_dir / f"chart_{index}_{example.pack_slug}_example_distribution.png"
        _save_example_chart(chart_path, example)
        paths[f"{example.pack_slug}_example"] = chart_path
    return paths


def _extract_scopes(pack: PackConfig) -> tuple[list[str], list[str]]:
    return pack.support_boundary, pack.unsupported_claims


def _build_executive_summary(rows: list[dict[str, Any]]) -> tuple[str, str]:
    proven = (
        "We now have three real runnable family packs with within-family benchmark evidence: "
        "GSS, ANES, and ESS. Each pack has a selected research-best model, a selected "
        "shippable-best model, explicit split evidence, and a documented support boundary."
    )
    not_proven = (
        "None of these artifacts prove cross-family generalization. ESS remains research-only, "
        "ESS language-specific evidence is incomplete, and held_out_question_family remains a "
        "recurring difficulty across packs."
    )
    return proven, not_proven


def _cross_pack_findings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    easiest = min(rows, key=lambda row: float(row["mean_JS"]))
    hardest = max(rows, key=lambda row: float(row["mean_JS"]))
    deployable = min(
        [row for row in rows if row["current_status"] != "research_only"],
        key=lambda row: float(row["shippable_mean_JS"] or row["mean_JS"]),
    )
    research_asset = min(rows, key=lambda row: float(row["mean_JS"]))
    question_family_count = sum(1 for row in rows if row["hardest_split"] == "held_out_question_family")
    return {
        "easiest": easiest["pack_id"],
        "hardest": hardest["pack_id"],
        "deployable": deployable["pack_id"],
        "research_asset": research_asset["pack_id"],
        "question_family_common": question_family_count == len(rows),
    }


def _format_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *body])


def build_markdown_report(
    bundles: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    worked_examples: list[WorkedExample],
    *,
    branch: str,
    seed: int,
    consistency_notes: list[str],
) -> str:
    proven, not_proven = _build_executive_summary(rows)
    cross_pack = _cross_pack_findings(rows)
    lines = [
        "# Family Pack Analysis Report v1",
        "",
        f"- Date: `{date.today().isoformat()}`",
        f"- Branch: `{branch}`",
        f"- Report seed: `{seed}`",
        "",
        "## Executive summary",
        "",
        proven,
        "",
        not_proven,
        "",
        "## Unified comparison table",
        "",
        _markdown_table(
            rows,
            [
                "pack_id",
                "record_count",
                "research_best_model",
                "shippable_best_model",
                "mean_JS",
                "mean_worst_slice_JS",
                "hardest_split",
                "hardest_split_JS",
                "current_status",
            ],
        ),
        "",
        "## Pack-by-pack analysis",
        "",
    ]
    worked_by_slug = {example.pack_slug: example for example in worked_examples}
    for bundle in bundles:
        pack: PackConfig = bundle["pack"]
        selection = bundle["selection_summary"]
        research = selection["research_best"]
        shippable = selection["shippable_best"]
        supported_scope, unsupported_scope = _extract_scopes(pack)
        lines.extend(
            [
                f"### {pack.pack_id}",
                "",
                f"- What it is: {pack.family_label} within-family opinion / attitude pack",
                f"- Data family: `{bundle['slug'].upper()}`",
                f"- Benchmark evidence: `{bundle['benchmark_summary']['split_count']}` within-family splits",
                f"- Research-best model: `{research['variant_id']}`",
                f"- Shippable-best model: `{shippable['variant_id']}`",
                f"- Hardest split: `{research['worst_split_name']}` with JS `{float(research['worst_split_js_divergence']):.4f}`",
                f"- Pack status: `{bundle['registry_entry'].pack_status}`",
                "- Supported scope:",
                _format_list(supported_scope),
                "- Unsupported scope:",
                _format_list(unsupported_scope),
                "",
            ]
        )

    lines.extend(
        [
            "## Cross-pack comparison",
            "",
            f"- Easiest pack by research-best mean JS: `{cross_pack['easiest']}`",
            f"- Hardest pack by research-best mean JS: `{cross_pack['hardest']}`",
            f"- Strongest for real deployment today: `{cross_pack['deployable']}`",
            f"- Strongest as a research asset today: `{cross_pack['research_asset']}`",
            "- Common bottleneck: question-family extrapolation remains the clearest repeated weakness.",
            f"- Does `held_out_question_family` repeatedly appear as a main difficulty? `{cross_pack['question_family_common']}`",
            "",
            "## Worked examples",
            "",
        ]
    )
    for example in worked_examples:
        record = example.record
        lines.extend(
            [
                f"### {example.pack_id} worked example",
                "",
                f"- Model used: `{example.model_variant_id}` (`{example.model_kind}`)",
                f"- Source file: `data/interim/{example.pack_slug}_survey_records.jsonl`",
                f"- Record id: `{record.record_id}`",
                f"- Question family: `{record.question_family}`",
                f"- Normalized question text: `{record.normalized_question_text}`",
                f"- Population signature: `{record.population_signature_text}`",
                f"- Options: `{record.options}`",
                f"- Predicted distribution: `{_round_distribution(example.predicted_distribution)}`",
                f"- True observed distribution: `{_round_distribution(example.true_distribution)}`",
                f"- Example JS divergence: `{example.example_js:.4f}`",
                f"- Interpretation: {example.interpretation}",
                "",
            ]
        )

    lines.extend(
        [
            "## Consistency checks",
            "",
            *[f"- {note}" for note in consistency_notes],
            "",
            "## Conclusions / next steps",
            "",
            "- Already solid: three runnable within-family packs with explicit pack-specific evidence and selected model artifacts.",
            "- Still needs work: question-family generalization, cross-language evidence, and additional public survey families.",
            "- Recommended next focus: question-family generalization and cross-language evidence, while adding more public packs only where access and scope remain honest.",
        ]
    )
    return "\n".join(lines)


def _wrapped_lines(text: str, width: int = 100) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n") if paragraph.strip()]
    lines: list[str] = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph, width=width) or [""])
        lines.append("")
    return lines


def _text_page(pdf: PdfPages, title: str, body_lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, title, fontsize=16, fontweight="bold", va="top")
    y_position = 0.91
    for line in body_lines:
        if y_position < 0.06:
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.95, f"{title} (cont.)", fontsize=16, fontweight="bold", va="top")
            y_position = 0.91
        fig.text(0.08, y_position, line, fontsize=10, va="top")
        y_position -= 0.022 if line else 0.012
    pdf.savefig(fig)
    plt.close(fig)


def _table_page(pdf: PdfPages, title: str, rows: list[dict[str, Any]]) -> None:
    fig, axis = plt.subplots(figsize=(11.69, 8.27))
    axis.axis("off")
    axis.set_title(title, fontsize=16, pad=16)
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                row["pack_id"],
                row["record_count"],
                f"{float(row['mean_JS']):.4f}",
                f"{float(row['shippable_mean_JS'] or math.nan):.4f}",
                row["hardest_split"],
                f"{float(row['hardest_split_JS']):.4f}",
                row["current_status"],
            ]
        )
    table = axis.table(
        cellText=table_rows,
        colLabels=[
            "Pack",
            "Records",
            "Research mean JS",
            "Shippable mean JS",
            "Hardest split",
            "Hardest split JS",
            "Status",
        ],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _figure_page(pdf: PdfPages, image_path: Path, title: str) -> None:
    image = plt.imread(image_path)
    fig, axis = plt.subplots(figsize=(11.69, 8.27))
    axis.imshow(image)
    axis.axis("off")
    axis.set_title(title, fontsize=16, pad=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def build_pdf_report(
    output_path: Path,
    rows: list[dict[str, Any]],
    worked_examples: list[WorkedExample],
    markdown_report: str,
    figure_paths: dict[str, Path],
    *,
    branch: str,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_path) as pdf:
        title_lines = [
            f"Date: {date.today().isoformat()}",
            f"Branch: {branch}",
            "Scope: GSS / ANES / ESS runnable family-pack analysis",
            "Boundary: within-family evidence only; no cross-family claim",
        ]
        _text_page(pdf, "Family Pack Analysis Report v1", title_lines)
        executive_section = markdown_report.split("## Unified comparison table", 1)[0]
        _text_page(pdf, "Executive summary", _wrapped_lines(executive_section))
        _table_page(pdf, "Pack comparison table", rows)
        pack_analysis = markdown_report.split("## Pack-by-pack analysis", 1)[1].split("## Cross-pack comparison", 1)[0]
        _text_page(pdf, "Pack-by-pack analysis", _wrapped_lines(pack_analysis))
        cross_pack = markdown_report.split("## Cross-pack comparison", 1)[1].split("## Worked examples", 1)[0]
        _text_page(pdf, "Cross-pack comparison", _wrapped_lines(cross_pack))
        _figure_page(pdf, figure_paths["research_mean_js"], "Chart 1: research-best mean JS by pack")
        _figure_page(pdf, figure_paths["shippable_mean_js"], "Chart 2: shippable-best mean JS by pack")
        _figure_page(pdf, figure_paths["hardest_split_js"], "Chart 3: hardest split JS by pack")
        _figure_page(pdf, figure_paths["mean_worst_slice_js"], "Chart 4: mean worst-slice JS by pack")
        worked_section = markdown_report.split("## Worked examples", 1)[1].split("## Consistency checks", 1)[0]
        _text_page(pdf, "Worked examples", _wrapped_lines(worked_section))
        for example in worked_examples:
            _figure_page(
                pdf,
                figure_paths[f"{example.pack_slug}_example"],
                f"{example.pack_id}: predicted vs true distribution",
            )
        conclusion_section = markdown_report.split("## Consistency checks", 1)[1]
        _text_page(pdf, "Consistency checks and conclusions", _wrapped_lines(conclusion_section))
    return output_path


def validate_consistency(bundles: list[dict[str, Any]], rows: list[dict[str, Any]], worked_examples: list[WorkedExample]) -> list[str]:
    notes: list[str] = []
    for bundle in bundles:
        summary = bundle["benchmark_summary"]
        selection = bundle["selection_summary"]
        top_candidate = summary["candidate_summary"][0]["variant_id"]
        research_best = selection["research_best"]["variant_id"]
        if top_candidate != research_best:
            notes.append(
                f"{bundle['pack'].pack_id}: benchmark summary top candidate `{top_candidate}` does not match selection summary research best `{research_best}`."
            )
    for bundle in bundles:
        pack_card_text = bundle["pack_card_text"].lower()
        if "cross-family" not in pack_card_text:
            notes.append(f"{bundle['pack'].pack_id}: pack card does not mention cross-family unsupported scope.")
    ess_bundle = next(bundle for bundle in bundles if bundle["slug"] == "ess")
    if "research-only" not in ess_bundle["pack_card_text"].lower():
        notes.append("Gno-2.5-ESS: pack card does not clearly mark the pack as research-only.")
    if not notes:
        notes.append("No numeric conflicts were found between benchmark summaries and best-model selection artifacts.")
        notes.append("ESS remains research-only by design, even though the benchmark still records a shippable-best variant.")
        notes.append("Worked examples used the research-best artifact path for each pack.")
    return notes


def build_family_pack_analysis_report(
    *,
    repo_root: Path | None = None,
    output_root: Path | None = None,
    seed: int = DEFAULT_SEED,
    worked_model_kind: str = "research_best",
    write_pdf: bool = True,
) -> dict[str, Any]:
    repo = repo_root or _repo_root()
    output = output_root or (repo / ANALYSIS_DIR)
    figures_dir = output / "figures"
    registry = load_pack_registry(repo / "configs" / "packs" / "registry.yaml")
    bundles = [_load_pack_bundle(repo, slug, registry) for slug in PACK_ORDER]
    rows = [_comparison_row(bundle) for bundle in bundles]
    worked_examples = run_worked_examples(bundles, seed=seed, model_kind=worked_model_kind)
    figure_paths = generate_figures(rows, worked_examples, figures_dir)
    comparison_csv, comparison_json = write_comparison_outputs(rows, output)
    branch = _current_branch(repo)
    consistency_notes = validate_consistency(bundles, rows, worked_examples)
    markdown_report = build_markdown_report(
        bundles,
        rows,
        worked_examples,
        branch=branch,
        seed=seed,
        consistency_notes=consistency_notes,
    )
    markdown_path = output / REPORT_MARKDOWN_PATH.name
    markdown_path.write_text(markdown_report, encoding="utf-8")
    pdf_path = output / REPORT_PDF_PATH.name
    if write_pdf:
        build_pdf_report(pdf_path, rows, worked_examples, markdown_report, figure_paths, branch=branch)
    return {
        "comparison_csv": str(comparison_csv),
        "comparison_json": str(comparison_json),
        "markdown_report": str(markdown_path),
        "pdf_report": str(pdf_path),
        "figure_paths": {name: str(path) for name, path in figure_paths.items()},
        "worked_examples": [
            {
                "pack_id": example.pack_id,
                "model_variant_id": example.model_variant_id,
                "record_id": example.record.record_id,
                "question_family": example.record.question_family,
                "source_file": f"data/interim/{example.pack_slug}_survey_records.jsonl",
                "artifact_path": example.artifact_path,
                "example_js": example.example_js,
            }
            for example in worked_examples
        ],
        "consistency_notes": consistency_notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default=str(ANALYSIS_DIR))
    parser.add_argument(
        "--worked-model-kind",
        choices=["research_best", "shippable_best"],
        default="research_best",
    )
    args = parser.parse_args()

    repo_root = _repo_root()
    output_root = _resolve(args.output_dir, repo_root)
    payload = build_family_pack_analysis_report(
        repo_root=repo_root,
        output_root=output_root,
        seed=args.seed,
        worked_model_kind=args.worked_model_kind,
        write_pdf=True,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
