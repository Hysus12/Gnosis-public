from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console

from spbce.inference.comparison import compare_project_to_reference, export_comparison_report
from spbce.inference.mvp import MvpInferenceEngine
from spbce.operator.cli_ux import OperatorUX
from spbce.operator.questionnaire_runtime import (
    build_observed_summary,
    build_questionnaire_summary,
    export_payload,
    find_question,
    list_supported_packs,
    load_predictor,
    pack_lookup,
    render_question_detail_markdown,
    render_questionnaire_markdown,
    resolve_pack_identifier,
    resolve_scenario,
)
from spbce.schema.project import ProjectOutput

OutputFormat = Literal["text", "json"]

app = typer.Typer(
    help="Priora Operator CLI",
    no_args_is_help=False,
    add_completion=False,
    rich_markup_mode="markdown",
)
inspect_app = typer.Typer(help="Inspect registry, packs, and scenario availability.")
observed_app = typer.Typer(help="Inspect observed questionnaire availability and scope.")
simulate_app = typer.Typer(help="Run simulation-only questionnaire or single-question workflows.")
compare_app = typer.Typer(help="Run simulated-vs-observed comparison workflows.")
export_app = typer.Typer(help="Export questionnaire summaries, detail views, and demo bundles.")
utility_app = typer.Typer(help="Diagnostics, validation, cache inspection, and UI launchers.")
legacy_app = typer.Typer(help="Legacy MVP project-oriented commands.")

app.add_typer(inspect_app, name="inspect")
app.add_typer(observed_app, name="observed")
app.add_typer(simulate_app, name="simulate")
app.add_typer(compare_app, name="compare")
app.add_typer(export_app, name="export")
app.add_typer(utility_app, name="utility")
app.add_typer(legacy_app, name="legacy")


def _console() -> Console:
    return Console()


def _emit_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


def _build_ux(verbose: bool, output_format: OutputFormat) -> OperatorUX:
    ux = OperatorUX(console=_console(), verbose=verbose, output_format=output_format)
    if os.getenv("PRIORA_SUPPRESS_BANNER") != "1":
        ux.banner()
    return ux


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _resolve_console_port(requested_port: int, search_limit: int = 10) -> int:
    for candidate in range(requested_port, requested_port + search_limit):
        if _port_available(candidate):
            return candidate
    raise ValueError(f"No available port found in range {requested_port}-{requested_port + search_limit - 1}.")


@app.callback(invoke_without_command=True)
def app_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is not None:
        return
    ux = _build_ux(verbose=False, output_format="text")
    ux.intro(repo_path=Path.cwd())
    raise typer.Exit()


def _run_command(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except StopIteration as exc:
        typer.echo("ERROR: Requested question or scenario was not found.", err=True)
        raise typer.Exit(code=2) from exc
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _pack_snapshot(pack_id: str) -> dict[str, Any]:
    payload = pack_lookup()[pack_id]
    config = payload["config"]
    registry = payload["registry"]
    return {
        "pack_id": pack_id,
        "pack_slug": config.pack_slug,
        "name": config.name,
        "family_label": config.family_label,
        "task_type": config.task_type,
        "task_family": config.task_family,
        "availability_status": config.availability_status,
        "benchmark_status": config.benchmark_status,
        "pack_status": registry.pack_status,
        "geography": config.geography,
        "language": config.language,
        "question_families": config.question_families,
        "construct_coverage": config.construct_coverage,
        "supported_input_schema": config.supported_input_schema,
        "primary_input": config.primary_input,
        "selection_summary_json": config.outputs.selection_summary_json,
        "benchmark_summary_json": config.outputs.benchmark_summary_json,
        "dataset_card": config.dataset_card,
        "pack_card": config.pack_card,
        "candidate_variants": [
            {
                "variant_id": variant.variant_id,
                "trainer": variant.trainer,
                "backend": variant.backend,
                "calibrated": variant.calibrated,
                "shippable_candidate": variant.shippable_candidate,
                "research_candidate": variant.research_candidate,
            }
            for variant in config.enabled_variants
        ],
        "support_boundary": config.support_boundary,
        "unsupported_claims": config.unsupported_claims,
        "data_access_notes": config.data_access_notes,
    }


def _resolve_pack_and_scenario(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
) -> tuple[str, dict[str, Any]]:
    pack_id = resolve_pack_identifier(pack)
    scenario = resolve_scenario(pack_id, scenario_id=scenario_id, survey_wave=wave, country=country)
    return pack_id, scenario


def _write_export(path: Path, text_payload: str | None = None, json_payload: Any | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        if json_payload is None:
            raise ValueError("JSON export requested without a JSON payload.")
        export_payload(path, json_payload)
        return path
    if text_payload is None:
        raise ValueError("Text export requested without a text payload.")
    path.write_text(text_payload, encoding="utf-8")
    return path


def _question_rows(question: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in question["option_rows"]:
        rows.append(
            [
                str(row["option"]),
                f"{float(row['simulated_pct']):.1f}",
                f"{float(row['observed_pct']):.1f}",
                f"{float(row['gap_pct']):+.1f}",
            ]
        )
    return rows


def _run_questionnaire(
    *,
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    verbose: bool,
    output_format: OutputFormat,
) -> tuple[OperatorUX, dict[str, Any], dict[str, Any]]:
    ux = _build_ux(verbose, output_format)
    with ux.stage("resolving pack"):
        pack_id, scenario = _resolve_pack_and_scenario(pack, scenario_id, wave, country)
        ux.info(f"pack={pack_id}")
        ux.verbose_log(f"scenario_id={scenario['scenario_id']}")

    with ux.stage("loading observed distribution"):
        observed = build_observed_summary(pack_id, str(scenario["scenario_id"]))
        ux.metric(
            f"questions={observed['question_count']} raw_n={observed['raw_n']} weighted_n={observed['weighted_n']:.1f}"
        )

    with ux.stage("building simulation context"):
        _, predictor_name, artifact_path = load_predictor(pack_id)
        ux.cache(f"selected model artifact resolved at {artifact_path}")
        ux.info(f"model={predictor_name}")

    with ux.stage("running inference"):
        progress = ux.progress("questionnaire inference")
        task_id: int | None = None
        if ux.enabled:
            progress.start()
            task_id = progress.add_task("questions", total=int(observed["question_count"]))

        def progress_callback(payload: dict[str, Any]) -> None:
            if task_id is not None:
                description = (
                    f"{payload['question_family']} | avg_js={float(payload['running_avg_divergence']):.4f}"
                )
                progress.update(task_id, completed=int(payload["completed"]), description=description)
            if verbose and int(payload["completed"]) % 3 == 0:
                ux.metric(
                    "completed="
                    f"{payload['completed']}/{payload['total']} "
                    f"running_avg_js={float(payload['running_avg_divergence']):.4f} "
                    f"worst={float(payload['current_worst_divergence']):.4f}"
                )

        summary = build_questionnaire_summary(
            pack_id,
            str(scenario["scenario_id"]),
            progress_callback=progress_callback,
        )
        if ux.enabled:
            progress.stop()

    return ux, summary, scenario


def _show_questionnaire_summary(ux: OperatorUX, summary: dict[str, Any]) -> None:
    ux.summary_panel(
        "Run Summary",
        [
            ("pack", str(summary["pack_id"])),
            ("survey", str(summary["survey_family"])),
            ("wave", str(summary["survey_wave"])),
            ("country", str(summary["country"])),
            ("model", str(summary["predictor_name"])),
            ("questions", str(summary["question_count"])),
            ("raw_n", str(summary["raw_n"])),
            ("weighted_n", f"{float(summary['weighted_n']):.1f}"),
            ("mean_js", f"{float(summary['mean_js']):.4f}"),
            ("quality", str(summary["match_quality_label"])),
        ],
    )
    mismatch_rows = [
        [item["question_text"], f"{float(item['divergence']):.4f}"] for item in summary["farthest_questions"]
    ]
    if mismatch_rows:
        ux.table("Top mismatched questions", ["question", "js"], mismatch_rows)


def _show_question_detail(ux: OperatorUX, summary: dict[str, Any], question: dict[str, Any]) -> None:
    ux.summary_panel(
        "Question Summary",
        [
            ("pack", str(summary["pack_id"])),
            ("scenario", str(summary["scenario_id"])),
            ("question_family", str(question["question_family"])),
            ("raw_n", str(question["raw_n"])),
            ("weighted_n", f"{float(question['weighted_n']):.1f}"),
            ("divergence", f"{float(question['divergence']):.4f}"),
        ],
    )
    ux.table("Option comparison", ["option", "simulated %", "observed %", "gap %"], _question_rows(question))
    ux.info(str(question["summary"]))


def _list_packs_impl(verbose: bool, output_format: OutputFormat) -> list[dict[str, Any]]:
    ux = _build_ux(verbose, output_format)
    with ux.stage("loading pack registry"):
        payload = list_supported_packs()
        ux.metric(f"pack_count={len(payload)}")
    if output_format == "json":
        _emit_json(payload)
        return payload
    rows = [
        [
            str(pack["pack_id"]),
            str(pack["survey_family"]),
            str(pack["pack_status"]),
            str(pack["benchmark_status"]),
            "yes" if bool(pack["research_only"]) else "no",
        ]
        for pack in payload
    ]
    ux.table("Available Packs", ["pack", "family", "status", "benchmark", "research_only"], rows)
    return payload


def _show_pack_impl(pack: str, verbose: bool, output_format: OutputFormat) -> dict[str, Any]:
    ux = _build_ux(verbose, output_format)
    with ux.stage("resolving pack"):
        pack_id = resolve_pack_identifier(pack)
        payload = _pack_snapshot(pack_id)
        ux.info(f"pack={pack_id}")
    if output_format == "json":
        _emit_json(payload)
        return payload
    ux.summary_panel(
        "Pack Snapshot",
        [
            ("pack", str(payload["pack_id"])),
            ("family", str(payload["family_label"])),
            ("task_type", str(payload["task_type"])),
            ("status", str(payload["pack_status"])),
            ("benchmark", str(payload["benchmark_status"])),
            ("schema", str(payload["supported_input_schema"])),
        ],
    )
    ux.table(
        "Candidate variants",
        ["variant", "trainer", "backend", "calibrated", "shippable"],
        [
            [
                str(variant["variant_id"]),
                str(variant["trainer"]),
                str(variant["backend"] or "-"),
                "yes" if bool(variant["calibrated"]) else "no",
                "yes" if bool(variant["shippable_candidate"]) else "no",
            ]
            for variant in payload["candidate_variants"]
        ],
    )
    return payload


def _observed_summary_impl(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux = _build_ux(verbose, output_format)
    with ux.stage("resolving observed slice"):
        pack_id, scenario = _resolve_pack_and_scenario(pack, scenario_id, wave, country)
    with ux.stage("loading observed distribution"):
        payload = build_observed_summary(pack_id, str(scenario["scenario_id"]))
        payload["scenario_hint"] = scenario["narrative_hint"]
    if output_format == "json":
        _emit_json(payload)
        return payload
    ux.summary_panel(
        "Observed Summary",
        [
            ("pack", str(payload["pack_id"])),
            ("scenario", str(payload["scenario_id"])),
            ("wave", str(payload["survey_wave"])),
            ("country", str(payload["country"])),
            ("questions", str(payload["question_count"])),
            ("raw_n", str(payload["raw_n"])),
            ("weighted_n", f"{float(payload['weighted_n']):.1f}"),
        ],
    )
    rows = [[family] for family in payload["question_families"]]
    ux.table("Question families", ["question_family"], rows)
    return payload


def _simulate_questionnaire_impl(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    output: Path | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux, summary, _ = _run_questionnaire(
        pack=pack,
        scenario_id=scenario_id,
        wave=wave,
        country=country,
        verbose=verbose,
        output_format=output_format,
    )
    payload = {
        key: value
        for key, value in summary.items()
        if key != "questions"
    } | {
        "questions": [
            {
                "record_id": question["record_id"],
                "question_family": question["question_family"],
                "question_text": question["question_text"],
                "simulated_distribution": question["simulated_distribution"],
                "options": question["options"],
            }
            for question in summary["questions"]
        ]
    }
    if output is not None:
        with ux.stage("exporting artifacts"):
            written = _write_export(output, render_questionnaire_markdown(summary), payload)
            ux.export(f"wrote {written}")
    if output_format == "json":
        _emit_json(payload)
        return payload
    _show_questionnaire_summary(ux, summary)
    return payload


def _compare_questionnaire_impl(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    output: Path | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux, summary, _ = _run_questionnaire(
        pack=pack,
        scenario_id=scenario_id,
        wave=wave,
        country=country,
        verbose=verbose,
        output_format=output_format,
    )
    if output is not None:
        with ux.stage("exporting artifacts"):
            written = _write_export(output, render_questionnaire_markdown(summary), summary)
            ux.export(f"wrote {written}")
    if output_format == "json":
        _emit_json(summary)
        return summary
    with ux.stage("computing comparison metrics"):
        ux.metric(f"mean_js={float(summary['mean_js']):.4f}")
        ux.metric(f"quality={summary['match_quality_label']}")
    _show_questionnaire_summary(ux, summary)
    return summary


def _simulate_question_impl(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    record_id: str | None,
    question_family: str | None,
    output: Path | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux, summary, _ = _run_questionnaire(
        pack=pack,
        scenario_id=scenario_id,
        wave=wave,
        country=country,
        verbose=verbose,
        output_format=output_format,
    )
    question = find_question(
        str(summary["pack_id"]),
        str(summary["scenario_id"]),
        record_id=record_id,
        question_family=question_family,
    )
    payload = {
        "pack_id": summary["pack_id"],
        "scenario_id": summary["scenario_id"],
        "predictor_name": summary["predictor_name"],
        "question": {
            "record_id": question["record_id"],
            "question_family": question["question_family"],
            "question_text": question["question_text"],
            "options": question["options"],
            "simulated_distribution": question["simulated_distribution"],
        },
    }
    if output is not None:
        with ux.stage("exporting artifacts"):
            written = _write_export(output, render_question_detail_markdown(summary, question), payload)
            ux.export(f"wrote {written}")
    if output_format == "json":
        _emit_json(payload)
        return payload
    _show_question_detail(ux, summary, question)
    return payload


def _compare_question_impl(
    pack: str,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    record_id: str | None,
    question_family: str | None,
    output: Path | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux, summary, _ = _run_questionnaire(
        pack=pack,
        scenario_id=scenario_id,
        wave=wave,
        country=country,
        verbose=verbose,
        output_format=output_format,
    )
    question = find_question(
        str(summary["pack_id"]),
        str(summary["scenario_id"]),
        record_id=record_id,
        question_family=question_family,
    )
    payload = {
        "pack_id": summary["pack_id"],
        "scenario_id": summary["scenario_id"],
        "predictor_name": summary["predictor_name"],
        "question": question,
    }
    if output is not None:
        with ux.stage("exporting artifacts"):
            written = _write_export(output, render_question_detail_markdown(summary, question), payload)
            ux.export(f"wrote {written}")
    if output_format == "json":
        _emit_json(payload)
        return payload
    _show_question_detail(ux, summary, question)
    return payload


def _export_summary_impl(
    pack: str,
    output: Path,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    return _compare_questionnaire_impl(pack, scenario_id, wave, country, output, verbose, output_format)


def _export_question_detail_impl(
    pack: str,
    output: Path,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    record_id: str | None,
    question_family: str | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    return _compare_question_impl(
        pack,
        scenario_id,
        wave,
        country,
        record_id,
        question_family,
        output,
        verbose,
        output_format,
    )


def _export_demo_bundle_impl(
    pack: str,
    output_dir: Path,
    scenario_id: str | None,
    wave: str | None,
    country: str | None,
    verbose: bool,
    output_format: OutputFormat,
) -> dict[str, Any]:
    ux, summary, _ = _run_questionnaire(
        pack=pack,
        scenario_id=scenario_id,
        wave=wave,
        country=country,
        verbose=verbose,
        output_format=output_format,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with ux.stage("exporting artifacts"):
        summary_json = _write_export(output_dir / "questionnaire_summary.json", json_payload=summary)
        summary_md = _write_export(
            output_dir / "questionnaire_summary.md",
            text_payload=render_questionnaire_markdown(summary),
        )
        detail_question = (
            max(summary["questions"], key=lambda question: float(question["divergence"]))
            if summary["questions"]
            else None
        )
        if detail_question is None:
            raise ValueError("No questions available for export.")
        detail_json = _write_export(
            output_dir / "question_detail.json",
            json_payload={"summary": summary, "question": detail_question},
        )
        detail_md = _write_export(
            output_dir / "question_detail.md",
            text_payload=render_question_detail_markdown(summary, detail_question),
        )
        manifest = {
            "pack_id": summary["pack_id"],
            "scenario_id": summary["scenario_id"],
            "summary_json": str(summary_json),
            "summary_markdown": str(summary_md),
            "question_detail_json": str(detail_json),
            "question_detail_markdown": str(detail_md),
        }
        export_payload(output_dir / "bundle_manifest.json", manifest)
        ux.export(f"wrote {output_dir}")
    if output_format == "json":
        _emit_json(manifest)
    else:
        ux.summary_panel(
            "Export Bundle",
            [
                ("pack", str(summary["pack_id"])),
                ("scenario", str(summary["scenario_id"])),
                ("output_dir", str(output_dir)),
                ("quality", str(summary["match_quality_label"])),
            ],
        )
    return manifest


def _validate_pack_impl(pack: str, verbose: bool, output_format: OutputFormat) -> dict[str, Any]:
    ux = _build_ux(verbose, output_format)
    with ux.stage("validating pack"):
        pack_id = resolve_pack_identifier(pack)
        snapshot = _pack_snapshot(pack_id)
        primary_input = Path(snapshot["primary_input"]) if snapshot["primary_input"] else None
        primary_input_exists = primary_input.exists() if primary_input is not None else False
        selection_summary = Path(snapshot["selection_summary_json"])
        benchmark_summary = Path(snapshot["benchmark_summary_json"])
        payload = {
            "pack_id": pack_id,
            "primary_input_exists": primary_input_exists,
            "benchmark_summary_exists": benchmark_summary.exists(),
            "selection_summary_exists": selection_summary.exists(),
            "runnable": snapshot["availability_status"] == "runnable",
            "benchmark_status": snapshot["benchmark_status"],
            "pack_status": snapshot["pack_status"],
        }
    if output_format == "json":
        _emit_json(payload)
        return payload
    ux.summary_panel(
        "Validation",
        [
            ("pack", str(payload["pack_id"])),
            ("runnable", "yes" if bool(payload["runnable"]) else "no"),
            ("primary_input", "present" if bool(payload["primary_input_exists"]) else "missing"),
            ("benchmark_summary", "present" if bool(payload["benchmark_summary_exists"]) else "missing"),
            ("selection_summary", "present" if bool(payload["selection_summary_exists"]) else "missing"),
            ("pack_status", str(payload["pack_status"])),
        ],
    )
    return payload


def _cache_status_impl(verbose: bool, output_format: OutputFormat) -> dict[str, Any]:
    from spbce.operator import questionnaire_runtime as runtime

    ux = _build_ux(verbose, output_format)
    with ux.stage("inspecting cache state"):
        payload = {
            "config_cache": runtime.load_questionnaire_runtime_config.cache_info()._asdict(),
            "pack_lookup_cache": runtime.pack_lookup.cache_info()._asdict(),
            "predictor_cache": runtime.load_predictor.cache_info()._asdict(),
            "records_cache": runtime.records_for_pack.cache_info()._asdict(),
        }
    if output_format == "json":
        _emit_json(payload)
        return payload
    for cache_name, info in payload.items():
        ux.cache(
            f"{cache_name}: hits={info['hits']} misses={info['misses']} current={info['currsize']} max={info['maxsize']}"
        )
    return payload


def _scenario_option() -> Any:
    return typer.Option("--scenario-id", help="Resolved scenario id. Defaults to the latest ranked scenario.")


def _wave_option() -> Any:
    return typer.Option("--wave", help="Survey wave or `latest`.")


def _country_option() -> Any:
    return typer.Option("--country", help="Country filter when resolving a scenario.")


def _record_option() -> Any:
    return typer.Option("--record-id", help="Explicit record id for single-question commands.")


def _question_family_option() -> Any:
    return typer.Option("--question-family", help="Question family for single-question commands.")


def _output_option() -> Any:
    return typer.Option("--output", "-o", help="Artifact path. `.json` writes machine-readable payload.")


def _output_dir_option() -> Any:
    return typer.Option("--output-dir", help="Output directory for multi-file exports.")


def _verbose_option() -> Any:
    return typer.Option("--verbose", "-v", help="Enable detailed pipeline output.")


def _format_option() -> Any:
    return typer.Option("--format", help="Output mode: `text` or `json`.")


@inspect_app.command("list-packs")
@app.command("list-packs")
def list_packs_command(
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_list_packs_impl, verbose, output_format)


@inspect_app.command("show-pack")
@app.command("show-pack")
def show_pack_command(
    pack: Annotated[str, typer.Argument(help="Pack id, pack slug, or family label.")],
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_show_pack_impl, pack, verbose, output_format)


@observed_app.command("summary")
@app.command("observed-summary")
def observed_summary_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = None,
    country: Annotated[str | None, _country_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_observed_summary_impl, pack, scenario_id, wave, country, verbose, output_format)


@simulate_app.command("questionnaire")
@app.command("simulate-questionnaire")
def simulate_questionnaire_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = None,
    country: Annotated[str | None, _country_option()] = None,
    output: Annotated[Path | None, _output_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_simulate_questionnaire_impl, pack, scenario_id, wave, country, output, verbose, output_format)


@simulate_app.command("question")
@app.command("simulate-question")
def simulate_question_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = None,
    country: Annotated[str | None, _country_option()] = None,
    record_id: Annotated[str | None, _record_option()] = None,
    question_family: Annotated[str | None, _question_family_option()] = None,
    output: Annotated[Path | None, _output_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(
        _simulate_question_impl,
        pack,
        scenario_id,
        wave,
        country,
        record_id,
        question_family,
        output,
        verbose,
        output_format,
    )


@compare_app.command("questionnaire")
@app.command("compare-questionnaire")
def compare_questionnaire_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = "latest",
    country: Annotated[str | None, _country_option()] = None,
    output: Annotated[Path | None, _output_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_compare_questionnaire_impl, pack, scenario_id, wave, country, output, verbose, output_format)


@compare_app.command("question")
@app.command("compare-question")
def compare_question_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = "latest",
    country: Annotated[str | None, _country_option()] = None,
    record_id: Annotated[str | None, _record_option()] = None,
    question_family: Annotated[str | None, _question_family_option()] = None,
    output: Annotated[Path | None, _output_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(
        _compare_question_impl,
        pack,
        scenario_id,
        wave,
        country,
        record_id,
        question_family,
        output,
        verbose,
        output_format,
    )


@export_app.command("summary")
@app.command("export-summary")
def export_summary_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    output: Annotated[Path, _output_option()],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = "latest",
    country: Annotated[str | None, _country_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_export_summary_impl, pack, output, scenario_id, wave, country, verbose, output_format)


@export_app.command("question-detail")
@app.command("export-question-detail")
def export_question_detail_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    output: Annotated[Path, _output_option()],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = "latest",
    country: Annotated[str | None, _country_option()] = None,
    record_id: Annotated[str | None, _record_option()] = None,
    question_family: Annotated[str | None, _question_family_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(
        _export_question_detail_impl,
        pack,
        output,
        scenario_id,
        wave,
        country,
        record_id,
        question_family,
        verbose,
        output_format,
    )


@export_app.command("demo-bundle")
@app.command("export-demo-bundle")
def export_demo_bundle_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    output_dir: Annotated[Path, _output_dir_option()],
    scenario_id: Annotated[str | None, _scenario_option()] = None,
    wave: Annotated[str | None, _wave_option()] = "latest",
    country: Annotated[str | None, _country_option()] = None,
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_export_demo_bundle_impl, pack, output_dir, scenario_id, wave, country, verbose, output_format)


@utility_app.command("validate-pack")
@app.command("validate-pack")
def validate_pack_command(
    pack: Annotated[str, typer.Option("--pack", help="Pack id or short slug.")],
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_validate_pack_impl, pack, verbose, output_format)


@utility_app.command("cache-status")
@app.command("cache-status")
def cache_status_command(
    verbose: Annotated[bool, _verbose_option()] = False,
    output_format: Annotated[OutputFormat, _format_option()] = "text",
) -> None:
    _run_command(_cache_status_impl, verbose, output_format)


@utility_app.command("ops-console")
@app.command("ops-console")
def ops_console(
    port: Annotated[
        int,
        typer.Option("--port", help="Streamlit server port for the investor/demo console."),
    ] = 8501,
) -> None:
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    resolved_port = _resolve_console_port(port)
    if resolved_port != port:
        typer.echo(f"INFO: Port {port} is busy; using {resolved_port} instead.")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(resolved_port),
    ]
    raise typer.Exit(subprocess.call(command))


@legacy_app.command("run-project")
@app.command("run-project")
def run_project(
    input_path: Annotated[Path, typer.Argument(exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    synthetic_count: Annotated[
        int | None,
        typer.Option(
            "--synthetic-count",
            help="Override synthetic respondent count from the project spec.",
        ),
    ] = None,
    env_file: Annotated[
        str | None,
        typer.Option(
            "--env-file",
            help="Optional dotenv file for agent-direct / OpenAI-compatible credentials.",
        ),
    ] = None,
    disable_remote_llm: Annotated[
        bool,
        typer.Option(
            "--disable-remote-llm",
            help="Skip remote agent-direct calls and force immediate heuristic fallback.",
        ),
    ] = False,
) -> None:
    engine = MvpInferenceEngine(env_file=env_file, disable_remote_llm=disable_remote_llm)
    run_result = engine.run_project_file(
        input_path=input_path,
        output_dir=output_dir,
        synthetic_respondent_count=synthetic_count,
    )
    typer.echo(f"project_id={run_result.project_output.project_id}")
    for artifact_name, artifact_path in sorted(run_result.export_manifest.items()):
        typer.echo(f"{artifact_name}={artifact_path}")


@legacy_app.command("compare-project")
@app.command("compare-project")
def compare_project(
    project_spec: Annotated[Path, typer.Argument(exists=True, readable=True)],
    project_result: Annotated[Path, typer.Argument(exists=True, readable=True)],
    reference_result: Annotated[Path, typer.Argument(exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
) -> None:
    engine = MvpInferenceEngine()
    project = engine.load_project_input(project_spec)
    project_output = ProjectOutput.model_validate_json(project_result.read_text(encoding="utf-8"))
    reference_payload = json.loads(reference_result.read_text(encoding="utf-8"))
    comparison_report = compare_project_to_reference(
        project=project,
        project_output=project_output,
        reference_payload=reference_payload,
    )
    manifest = export_comparison_report(comparison_report, output_dir=output_dir)
    for artifact_name, artifact_path in sorted(manifest.items()):
        typer.echo(f"{artifact_name}={artifact_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
