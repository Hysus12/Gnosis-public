from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from spbce.operator.deliverables import (
    build_client_results_rows,
    build_diagnostics_payload,
    build_internal_run_log,
    render_client_questionnaire_html,
    render_client_questionnaire_summary,
    render_client_summary,
    render_key_findings,
    render_segment_comparison,
)
from spbce.schema.project import ProjectInput, ProjectRunResult


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _render_live_run_summary(run_result: ProjectRunResult) -> str:
    diagnostics = run_result.project_output.diagnostics
    api_usage = diagnostics.api_usage
    latency = diagnostics.latency
    output_quality = diagnostics.output_quality
    lines = [
        f"# Live Run Summary: {run_result.project_output.project_id}",
        "",
        "## Route Status",
        (
            f"- Direct success: {output_quality.direct_success_count}/"
            f"{output_quality.total_predictions} "
            f"({output_quality.direct_success_rate:.1%})"
        ),
        f"- Fallback rate: {output_quality.fallback_rate:.1%}",
        f"- Final text present rate: {output_quality.final_text_present_rate:.1%}",
        f"- Invalid output rate: {output_quality.invalid_output_rate:.1%}",
        f"- Parse failure rate: {output_quality.parse_failure_rate:.1%}",
        f"- Response schema compliance: {output_quality.response_schema_compliance:.1%}",
        "",
        "## Usage And Cost",
        f"- Total input tokens: {api_usage.total_input_tokens}",
        f"- Total output tokens: {api_usage.total_output_tokens}",
        f"- Estimated API cost (USD): {api_usage.estimated_api_cost_usd:.6f}",
        (
            f"- Estimated cost per valid direct question (USD): "
            f"{api_usage.estimated_cost_per_valid_question_usd:.6f}"
        ),
        "",
        "## Latency",
        f"- Total runtime seconds: {latency.total_runtime_seconds:.2f}",
        f"- Total request count: {latency.total_request_count}",
        f"- Average latency per request (ms): {latency.average_latency_ms_per_request:.1f}",
        f"- P50 latency (ms): {latency.p50_latency_ms:.1f}",
        f"- P95 latency (ms): {latency.p95_latency_ms:.1f}",
    ]
    if api_usage.usage_notes:
        lines.extend(["", "## Usage Notes"])
        lines.extend(f"- {note}" for note in api_usage.usage_notes)
    if output_quality.fallback_events:
        lines.extend(["", "## Fallback Events"])
        for event in output_quality.fallback_events:
            lines.append(
                "- "
                f"{event['segment_id']} / {event['question_id']} -> "
                f"{event.get('fallback_reason') or 'unspecified'} "
                f"(actual={event.get('actual_strategy_used')})"
            )
    if latency.slowest_requests:
        lines.extend(["", "## Slowest Requests"])
        for record in latency.slowest_requests:
            lines.append(
                "- "
                f"{record['segment_id']} / {record['question_id']}: "
                f"{record['total_latency_ms']:.1f} ms total over {record['request_count']} calls"
            )
    return "\n".join(lines).strip() + "\n"


def export_project_run(
    run_result: ProjectRunResult,
    output_dir: str | Path,
    project_input: ProjectInput | None = None,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    internal_dir = destination / "internal"
    client_dir = destination / "client"
    internal_dir.mkdir(parents=True, exist_ok=True)
    client_dir.mkdir(parents=True, exist_ok=True)

    project_result_path = destination / "project_result.json"
    synthetic_csv_path = destination / "synthetic_respondents.csv"
    synthetic_jsonl_path = destination / "synthetic_respondents.jsonl"
    executive_summary_path = destination / "executive_summary.md"
    live_run_summary_path = destination / "live_run_summary.md"
    segment_report_path = destination / "segment_report.json"
    recommendations_path = destination / "recommendations.json"
    question_results_path = destination / "question_level_results.json"
    diagnostics_path = internal_dir / "diagnostics.json"
    internal_project_result_path = internal_dir / "project_result.json"
    internal_question_results_path = internal_dir / "question_level_results.json"
    internal_segment_report_path = internal_dir / "segment_report.json"
    internal_recommendations_path = internal_dir / "recommendations.json"
    internal_synthetic_csv_path = internal_dir / "synthetic_respondents.csv"
    internal_synthetic_jsonl_path = internal_dir / "synthetic_respondents.jsonl"
    internal_run_log_path = internal_dir / "internal_run_log.json"
    client_summary_path = client_dir / "client_summary.md"
    client_questionnaire_summary_path = client_dir / "questionnaire_summary.md"
    client_questionnaire_html_path = client_dir / "questionnaire_summary.html"
    key_findings_path = client_dir / "key_findings.md"
    client_results_path = client_dir / "client_results.csv"
    segment_comparison_path = client_dir / "segment_comparison.md"
    project_input_yaml_path = internal_dir / "project_input.yaml"

    run_result.project_output.synthetic_respondents_path = str(synthetic_csv_path)
    _write_json(project_result_path, run_result.project_output.model_dump(mode="json"))
    _write_json(internal_project_result_path, run_result.project_output.model_dump(mode="json"))
    _write_json(
        segment_report_path,
        [
            segment.model_dump(mode="json")
            for segment in run_result.project_output.per_segment_results
        ],
    )
    _write_json(
        internal_segment_report_path,
        [
            segment.model_dump(mode="json")
            for segment in run_result.project_output.per_segment_results
        ],
    )
    _write_json(
        recommendations_path,
        [
            recommendation.model_dump(mode="json")
            for recommendation in run_result.project_output.recommendations
        ],
    )
    _write_json(
        internal_recommendations_path,
        [
            recommendation.model_dump(mode="json")
            for recommendation in run_result.project_output.recommendations
        ],
    )
    _write_json(
        question_results_path,
        [
            insight.model_dump(mode="json")
            for insight in run_result.project_output.diagnostics.question_level_results
        ],
    )
    _write_json(
        internal_question_results_path,
        [
            insight.model_dump(mode="json")
            for insight in run_result.project_output.diagnostics.question_level_results
        ],
    )
    executive_summary_path.write_text(
        run_result.project_output.executive_summary,
        encoding="utf-8",
    )
    live_run_summary_path.write_text(
        _render_live_run_summary(run_result),
        encoding="utf-8",
    )

    question_ids: list[str] = []
    if run_result.synthetic_respondents:
        question_ids = sorted(run_result.synthetic_respondents[0].answers)
    fieldnames = [
        "respondent_id",
        "segment_id",
        "segment_name",
        "variant_id",
        "variant_name",
        "latent_profile",
        *question_ids,
    ]
    with synthetic_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for respondent in run_result.synthetic_respondents:
            row = {
                "respondent_id": respondent.respondent_id,
                "segment_id": respondent.segment_id,
                "segment_name": respondent.segment_name,
                "variant_id": respondent.variant_id or "",
                "variant_name": respondent.variant_name or "",
                "latent_profile": respondent.latent_profile,
            }
            row.update(respondent.answers)
            writer.writerow(row)
    with internal_synthetic_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for respondent in run_result.synthetic_respondents:
            row = {
                "respondent_id": respondent.respondent_id,
                "segment_id": respondent.segment_id,
                "segment_name": respondent.segment_name,
                "variant_id": respondent.variant_id or "",
                "variant_name": respondent.variant_name or "",
                "latent_profile": respondent.latent_profile,
            }
            row.update(respondent.answers)
            writer.writerow(row)

    with synthetic_jsonl_path.open("w", encoding="utf-8") as handle:
        for respondent in run_result.synthetic_respondents:
            handle.write(
                json.dumps(respondent.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )
    with internal_synthetic_jsonl_path.open("w", encoding="utf-8") as handle:
        for respondent in run_result.synthetic_respondents:
            handle.write(
                json.dumps(respondent.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )

    _write_json(diagnostics_path, build_diagnostics_payload(run_result))
    _write_json(internal_run_log_path, build_internal_run_log(run_result))
    client_summary_path.write_text(render_client_summary(run_result), encoding="utf-8")
    client_questionnaire_summary_path.write_text(
        render_client_questionnaire_summary(run_result, project_input=project_input),
        encoding="utf-8",
    )
    client_questionnaire_html_path.write_text(
        render_client_questionnaire_html(run_result, project_input=project_input),
        encoding="utf-8",
    )
    key_findings_path.write_text(render_key_findings(run_result), encoding="utf-8")
    segment_comparison_path.write_text(
        render_segment_comparison(run_result),
        encoding="utf-8",
    )
    _write_csv(client_results_path, build_client_results_rows(run_result))
    if project_input is not None:
        project_input_yaml_path.write_text(
            yaml.safe_dump(
                project_input.model_dump(mode="python", exclude_none=True),
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    manifest = {
        "project_result": str(project_result_path),
        "synthetic_csv": str(synthetic_csv_path),
        "synthetic_jsonl": str(synthetic_jsonl_path),
        "executive_summary": str(executive_summary_path),
        "live_run_summary": str(live_run_summary_path),
        "segment_report": str(segment_report_path),
        "recommendations": str(recommendations_path),
        "question_level_results": str(question_results_path),
        "internal_project_result": str(internal_project_result_path),
        "internal_diagnostics": str(diagnostics_path),
        "internal_question_level_results": str(internal_question_results_path),
        "internal_segment_report": str(internal_segment_report_path),
        "internal_recommendations": str(internal_recommendations_path),
        "internal_synthetic_csv": str(internal_synthetic_csv_path),
        "internal_synthetic_jsonl": str(internal_synthetic_jsonl_path),
        "internal_run_log": str(internal_run_log_path),
        "client_summary": str(client_summary_path),
        "client_questionnaire_summary": str(client_questionnaire_summary_path),
        "client_questionnaire_html": str(client_questionnaire_html_path),
        "client_key_findings": str(key_findings_path),
        "client_results": str(client_results_path),
        "client_segment_comparison": str(segment_comparison_path),
    }
    if project_input is not None:
        manifest["project_input_yaml"] = str(project_input_yaml_path)
    run_result.export_manifest = manifest
    _write_json(project_result_path, run_result.project_output.model_dump(mode="json"))
    return manifest
