from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from typing import Any

from spbce.schema.project import ProjectOutput, ProjectRunResult, QuestionInsight


def assess_delivery_readiness(output: ProjectOutput) -> dict[str, Any]:
    quality = output.diagnostics.output_quality
    unstable_questions = [
        insight.question_id
        for insight in output.diagnostics.question_level_results
        if insight.stability_label == "unstable"
    ]
    review_reasons: list[str] = []
    block_reasons: list[str] = []

    if quality.fallback_rate > 0.25:
        block_reasons.append(
            f"Fallback rate is {quality.fallback_rate:.1%}, above the 25% delivery threshold."
        )
    elif quality.fallback_rate > 0.10:
        review_reasons.append(
            f"Fallback rate is {quality.fallback_rate:.1%}; "
            "review fallback questions before delivery."
        )

    if quality.invalid_output_rate > 0.05:
        block_reasons.append(
            f"Invalid output rate is {quality.invalid_output_rate:.1%}, above the 5% threshold."
        )
    elif quality.invalid_output_rate > 0:
        review_reasons.append(
            f"Invalid output rate is {quality.invalid_output_rate:.1%}; "
            "inspect affected questions."
        )

    if quality.final_text_present_rate < 0.90:
        block_reasons.append(
            f"Final text present rate is {quality.final_text_present_rate:.1%}, "
            "below the 90% threshold."
        )
    elif quality.final_text_present_rate < 0.98:
        review_reasons.append(
            f"Final text present rate is {quality.final_text_present_rate:.1%}; "
            "inspect missing outputs."
        )

    if quality.response_schema_compliance < 0.90:
        block_reasons.append(
            "Response schema compliance is below 90%; "
            "project is not ready for client delivery."
        )
    elif quality.response_schema_compliance < 0.98:
        review_reasons.append(
            "Response schema compliance is below 98%; "
            "review direct outputs before delivery."
        )

    if len(unstable_questions) >= 4:
        review_reasons.append(
            f"{len(unstable_questions)} questions are marked unstable; "
            "flag insights as directional."
        )

    if block_reasons:
        status = "not_recommended"
    elif review_reasons:
        status = "needs_review"
    else:
        status = "deliverable"

    return {
        "status": status,
        "label": {
            "deliverable": "Deliverable",
            "needs_review": "Needs review",
            "not_recommended": "Not recommended",
        }[status],
        "review_reasons": review_reasons,
        "block_reasons": block_reasons,
        "unstable_questions": unstable_questions,
    }


def build_diagnostics_payload(run_result: ProjectRunResult) -> dict[str, Any]:
    output = run_result.project_output
    readiness = assess_delivery_readiness(output)
    return {
        "project_id": output.project_id,
        "client_name": output.client_name,
        "project_name": output.project_name,
        "product_name": output.product_name,
        "delivery_readiness": readiness,
        "fallback_summary": output.fallback_summary.model_dump(mode="json"),
        "api_usage": output.diagnostics.api_usage.model_dump(mode="json"),
        "latency": output.diagnostics.latency.model_dump(mode="json"),
        "output_quality": output.diagnostics.output_quality.model_dump(mode="json"),
        "question_stability": [
            insight.model_dump(mode="json")
            for insight in output.diagnostics.question_level_results
        ],
    }


def build_internal_run_log(run_result: ProjectRunResult) -> dict[str, Any]:
    output = run_result.project_output
    return {
        "project_id": output.project_id,
        "client_name": output.client_name,
        "project_name": output.project_name,
        "model_route_used": output.model_route_used,
        "fallback_summary": output.fallback_summary.model_dump(mode="json"),
        "api_usage": output.diagnostics.api_usage.model_dump(mode="json"),
        "latency": output.diagnostics.latency.model_dump(mode="json"),
        "output_quality": output.diagnostics.output_quality.model_dump(mode="json"),
        "recommendation_titles": [
            recommendation.title for recommendation in output.recommendations
        ],
    }


def render_client_summary(run_result: ProjectRunResult) -> str:
    output = run_result.project_output
    readiness = assess_delivery_readiness(output)
    lines = [
        f"# Client Summary: {output.project_name or output.project_id}",
        "",
    ]
    if output.client_name:
        lines.append(f"- Client: {output.client_name}")
    lines.extend(
        [
            f"- Product / service: {output.product_name}",
            f"- Delivery status: **{readiness['label']}**",
            "",
            "## Decision Snapshot",
        ]
    )
    lines.extend(
        [
            f"- {recommendation.title}: {recommendation.rationale}"
            for recommendation in output.recommendations[:4]
        ]
    )
    lines.extend(["", "## Executive Summary", output.executive_summary.strip(), ""])
    lines.extend(["## Delivery Notes"])
    lines.append(
        "- This package is intended for early-stage decision support and segment comparison."
    )
    lines.append(
        "- It is not a claim of superiority over human-run surveys "
        "or field outcome prediction."
    )
    return "\n".join(lines).strip() + "\n"


def render_key_findings(run_result: ProjectRunResult) -> str:
    output = run_result.project_output
    insights = output.diagnostics.question_level_results
    stable = [insight for insight in insights if insight.stability_label == "stable"][:3]
    unstable = [insight for insight in insights if insight.stability_label == "unstable"][:3]
    lines = [
        f"# Key Findings: {output.project_name or output.project_id}",
        "",
        "## Recommended Actions",
    ]
    lines.extend(
        [
            f"- {recommendation.title}: {recommendation.rationale}"
            for recommendation in output.recommendations[:5]
        ]
    )
    lines.extend(["", "## Stable Signals"])
    if stable:
        lines.extend(
            [
                (
                    f"- {insight.question_id}: dominant option "
                    f"`{insight.dominant_option}` with mean confidence "
                    f"{insight.mean_confidence:.2f}."
                )
                for insight in stable
            ]
        )
    else:
        lines.append("- No questions currently meet the stable threshold.")
    lines.extend(["", "## Watch Items"])
    if unstable:
        lines.extend(
            [
                (
                    f"- {insight.question_id}: stability "
                    f"`{insight.stability_label}` with average pairwise JS "
                    f"{insight.average_pairwise_js:.3f}."
                )
                for insight in unstable
            ]
        )
    else:
        lines.append("- No unstable questions were flagged.")
    return "\n".join(lines).strip() + "\n"


def render_segment_comparison(run_result: ProjectRunResult) -> str:
    output = run_result.project_output
    lines = [
        f"# Segment Comparison: {output.project_name or output.project_id}",
        "",
    ]
    for segment in output.per_segment_results:
        weighted_score = segment.aggregate_signals.weighted_score
        lines.extend(
            [
                f"## {segment.segment_name}",
                f"- Weighted score: {weighted_score if weighted_score is not None else 'n/a'}",
                f"- Mean confidence: {segment.aggregate_signals.mean_confidence:.3f}",
                f"- Fallback rate: {segment.aggregate_signals.fallback_rate:.1%}",
            ]
        )
        top_questions = [
            variant_result.question_results[0]
            for variant_result in segment.variant_results
            if variant_result.question_results
        ]
        if top_questions:
            lines.append("- Example leading signals:")
            for question in top_questions[:2]:
                lines.append(
                    f"- {question.question_id}: top option `{question.top_option}` "
                    f"at {question.confidence:.2f} confidence."
                )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_client_questionnaire_summary(
    run_result: ProjectRunResult,
    project_input: Any | None = None,
) -> str:
    output = run_result.project_output
    respondents = run_result.synthetic_respondents
    question_specs: list[dict[str, Any]] = []
    product_brief = None
    category = None
    segments: list[str] = []
    variants: list[str] = []

    if project_input is not None:
        product_brief = getattr(project_input, "product_brief", None)
        category = getattr(project_input, "category", None)
        segments = [segment.segment_name for segment in project_input.target_segments]
        variants = [
            f"{variant.variant_name}"
            + (f" (${variant.price:.0f})" if variant.price is not None else "")
            + (f": {variant.feature}" if variant.feature else "")
            for variant in project_input.variants
        ]
        question_specs = [
            {
                "question_id": question.question_id,
                "question_text": question.question_text,
                "options": question.options,
            }
            for question in project_input.survey_questions
        ]
    else:
        seen: set[str] = set()
        for segment in output.per_segment_results:
            for variant in segment.variant_results:
                for question in variant.question_results:
                    if question.question_id in seen:
                        continue
                    seen.add(question.question_id)
                    question_specs.append(
                        {
                            "question_id": question.question_id,
                            "question_text": question.question_text,
                            "options": question.options,
                        }
                    )

    lines = [
        f"# Questionnaire Summary: {output.project_name or output.project_id}",
        "",
    ]
    if output.client_name:
        lines.append(f"- Client: {output.client_name}")
    lines.extend(
        [
            f"- Product / service: {output.product_name}",
            f"- Category: {category or 'n/a'}",
            f"- Simulated respondent count: {len(respondents)}",
            f"- Segment count: {len(output.per_segment_results)}",
            "",
            "## Product Context",
            f"- Product description: {product_brief or 'n/a'}",
            f"- Target segments: {', '.join(segments) if segments else 'n/a'}",
            f"- Variants shown in this run: {', '.join(variants) if variants else 'base concept only'}",
            "",
            "## How To Read This",
            "- This is a client-readable questionnaire summary, designed to feel closer to a Google Forms response summary than an internal research log.",
            "- Percentages below are calculated from the simulated respondent set generated for this run.",
            "- Use this page for a quick read on the overall answer pattern by question.",
            "",
        ]
    )

    for index, spec in enumerate(question_specs, start=1):
        question_id = str(spec["question_id"])
        question_text = str(spec["question_text"])
        options = [str(option) for option in spec["options"]]
        counts = Counter(
            respondent.answers.get(question_id)
            for respondent in respondents
            if respondent.answers.get(question_id) is not None
        )
        total = sum(counts.values())
        top_option = counts.most_common(1)[0][0] if counts else "n/a"

        lines.extend(
            [
                f"## Q{index}. {question_text}",
                f"- Question id: `{question_id}`",
                f"- Top response: **{top_option}**",
                f"- Response count: {total}",
                "",
                "| Option | Count | Percent |",
                "| --- | ---: | ---: |",
            ]
        )
        for option in options:
            count = counts.get(option, 0)
            percent = (count / total * 100.0) if total else 0.0
            lines.append(f"| {option} | {count} | {percent:.1f}% |")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_client_questionnaire_html(
    run_result: ProjectRunResult,
    project_input: Any | None = None,
) -> str:
    output = run_result.project_output
    respondents = run_result.synthetic_respondents
    question_specs: list[dict[str, Any]] = []
    product_brief = ""
    category = ""
    segments: list[str] = []
    variant_cards: list[str] = []

    if project_input is not None:
        product_brief = str(getattr(project_input, "product_brief", "") or "")
        category = str(getattr(project_input, "category", "") or "")
        segments = [str(segment.segment_name) for segment in project_input.target_segments]
        variant_cards = [
            f"""
            <div class="variant-card">
              <div class="variant-name">{escape(variant.variant_name)}</div>
              <div class="variant-price">{f"${variant.price:.0f}/mo" if variant.price is not None else "Price not specified"}</div>
              <div class="variant-copy">{escape(variant.variant_description or "")}</div>
              <div class="variant-feature">{escape(variant.feature or "")}</div>
            </div>
            """
            for variant in project_input.variants
        ]
        question_specs = [
            {
                "question_id": question.question_id,
                "question_text": question.question_text,
                "options": question.options,
            }
            for question in project_input.survey_questions
        ]
    else:
        seen: set[str] = set()
        for segment in output.per_segment_results:
            for variant in segment.variant_results:
                for question in variant.question_results:
                    if question.question_id in seen:
                        continue
                    seen.add(question.question_id)
                    question_specs.append(
                        {
                            "question_id": question.question_id,
                            "question_text": question.question_text,
                            "options": question.options,
                        }
                    )

    cards: list[str] = []
    for index, spec in enumerate(question_specs, start=1):
        question_id = str(spec["question_id"])
        question_text = str(spec["question_text"])
        options = [str(option) for option in spec["options"]]
        counts = Counter(
            respondent.answers.get(question_id)
            for respondent in respondents
            if respondent.answers.get(question_id) is not None
        )
        total = sum(counts.values())
        top_option = counts.most_common(1)[0][0] if counts else "n/a"
        rows: list[str] = []
        for option in options:
            count = counts.get(option, 0)
            percent = (count / total * 100.0) if total else 0.0
            rows.append(
                f"""
                <tr>
                  <td>{option}</td>
                  <td>{count}</td>
                  <td>{percent:.1f}%</td>
                </tr>
                """
            )
        bars = "\n".join(
            f"""
            <div class="bar-row">
              <div class="bar-label">{option}</div>
              <div class="bar-track"><div class="bar-fill" style="width: {((counts.get(option, 0) / total * 100.0) if total else 0.0):.1f}%"></div></div>
              <div class="bar-value">{((counts.get(option, 0) / total * 100.0) if total else 0.0):.1f}%</div>
            </div>
            """
            for option in options
        )
        cards.append(
            f"""
            <section class="question-card">
              <div class="question-kicker">Q{index} | {escape(question_id)}</div>
              <h2>{escape(question_text)}</h2>
              <p class="question-meta">Top response: <strong>{escape(top_option)}</strong> | Response count: {total}</p>
              <div class="bars">
                {bars}
              </div>
              <table>
                <thead>
                  <tr><th>Option</th><th>Count</th><th>Percent</th></tr>
                </thead>
                <tbody>
                  {''.join(rows)}
                </tbody>
              </table>
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Questionnaire Summary - {output.project_name or output.project_id}</title>
  <style>
    :root {{
      --bg: #f5f1e8;
      --card: #fffdf8;
      --text: #1e1e1a;
      --muted: #696658;
      --line: rgba(30, 30, 26, 0.12);
      --accent: #6f8ef6;
      --accent-soft: rgba(111, 142, 246, 0.18);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: linear-gradient(180deg, #f6f2ea 0%, #efe7db 100%);
      color: var(--text);
    }}
    .container {{
      max-width: 980px;
      margin: 0 auto;
      padding: 40px 24px 80px;
    }}
    .hero {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 28px 28px 24px;
      box-shadow: 0 16px 40px rgba(30, 30, 26, 0.06);
      margin-bottom: 24px;
    }}
    .hero-kicker {{
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    h1 {{
      font-size: 34px;
      line-height: 1.15;
      margin: 0 0 10px;
    }}
    .hero p {{
      margin: 8px 0;
      color: var(--muted);
      font-size: 16px;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    .stat {{
      background: #faf7f0;
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px 16px;
    }}
    .stat-label {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .stat-value {{
      font-size: 24px;
      margin-top: 6px;
    }}
    .context-grid {{
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 18px;
      margin-top: 20px;
    }}
    .context-card {{
      background: #faf7f0;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
    }}
    .context-card h3 {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    .variant-grid {{
      display: grid;
      gap: 10px;
    }}
    .variant-card {{
      padding: 12px 14px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
    }}
    .variant-name {{
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .variant-price {{
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 6px;
    }}
    .variant-copy, .variant-feature {{
      font-size: 14px;
      color: var(--muted);
      line-height: 1.4;
    }}
    .question-card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 22px 22px 18px;
      margin-bottom: 18px;
      box-shadow: 0 8px 24px rgba(30, 30, 26, 0.05);
    }}
    .question-kicker {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 22px;
      line-height: 1.3;
    }}
    .question-meta {{
      color: var(--muted);
      margin-bottom: 18px;
    }}
    .bars {{
      margin-bottom: 16px;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 220px 1fr 70px;
      gap: 12px;
      align-items: center;
      margin-bottom: 10px;
    }}
    .bar-label {{
      font-size: 14px;
    }}
    .bar-track {{
      width: 100%;
      height: 12px;
      background: var(--accent-soft);
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: linear-gradient(90deg, #6f8ef6 0%, #8ca5f8 100%);
      border-radius: 999px;
    }}
    .bar-value {{
      text-align: right;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 8px;
      border-top: 1px solid var(--line);
      text-align: left;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
    }}
    @media (max-width: 760px) {{
      .context-grid {{
        grid-template-columns: 1fr;
      }}
      .bar-row {{
        grid-template-columns: 1fr;
      }}
      .bar-value {{
        text-align: left;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <section class="hero">
      <div class="hero-kicker">Questionnaire Summary</div>
      <h1>{escape(output.project_name or output.project_id)}</h1>
      <p>Product / service: {escape(output.product_name)}</p>
      <p>This page is designed as a client-readable questionnaire summary, with one section per question and simple percentage bars.</p>
      <div class="stats">
        <div class="stat"><div class="stat-label">Simulated Respondents</div><div class="stat-value">{len(respondents)}</div></div>
        <div class="stat"><div class="stat-label">Segments</div><div class="stat-value">{len(output.per_segment_results)}</div></div>
        <div class="stat"><div class="stat-label">Questions</div><div class="stat-value">{len(question_specs)}</div></div>
      </div>
      <div class="context-grid">
        <div class="context-card">
          <h3>Product Context</h3>
          <p><strong>Category:</strong> {escape(category or "n/a")}</p>
          <p><strong>What respondents were asked to imagine:</strong></p>
          <p>{escape(product_brief or "No product description was provided for this run.")}</p>
          <p><strong>Target audience:</strong> {escape(", ".join(segments) if segments else "n/a")}</p>
        </div>
        <div class="context-card">
          <h3>Offer / Plan Context</h3>
          <div class="variant-grid">
            {''.join(variant_cards) if variant_cards else '<div class="variant-card"><div class="variant-name">Base concept only</div><div class="variant-copy">No separate pricing or feature variants were defined for this run.</div></div>'}
          </div>
        </div>
      </div>
    </section>
    {''.join(cards)}
  </div>
</body>
</html>
"""


def build_client_results_rows(run_result: ProjectRunResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for segment in run_result.project_output.per_segment_results:
        for variant in segment.variant_results:
            for question in variant.question_results:
                row = {
                    "segment_id": segment.segment_id,
                    "segment_name": segment.segment_name,
                    "variant_id": variant.variant_id or "",
                    "variant_name": variant.variant_name,
                    "question_id": question.question_id,
                    "question_text": question.question_text,
                    "top_option": question.top_option,
                    "confidence": question.confidence,
                    "fallback_happened": question.fallback_happened,
                }
                for option, probability in question.distribution.items():
                    row[f"option__{option}"] = probability
                rows.append(row)
    return rows


def summarize_problem_questions(output: ProjectOutput) -> list[dict[str, Any]]:
    flagged: list[dict[str, Any]] = []
    insight_lookup = {
        insight.question_id: insight for insight in output.diagnostics.question_level_results
    }
    for segment in output.per_segment_results:
        for variant in segment.variant_results:
            for question in variant.question_results:
                reasons: list[str] = []
                if question.fallback_happened:
                    reasons.append(f"fallback:{question.fallback_reason}")
                if question.diagnostics.get("invalid_flag"):
                    reasons.append("invalid_output")
                insight = insight_lookup.get(question.question_id)
                if insight and insight.stability_label == "unstable":
                    reasons.append("unstable_signal")
                if reasons:
                    flagged.append(
                        {
                            "segment_id": segment.segment_id,
                            "segment_name": segment.segment_name,
                            "variant_id": variant.variant_id,
                            "variant_name": variant.variant_name,
                            "question_id": question.question_id,
                            "question_text": question.question_text,
                            "reasons": reasons,
                        }
                    )
    return flagged


def grouped_question_insights(output: ProjectOutput) -> dict[str, list[QuestionInsight]]:
    buckets: dict[str, list[QuestionInsight]] = defaultdict(list)
    for insight in output.diagnostics.question_level_results:
        buckets[insight.stability_label].append(insight)
    return dict(buckets)
