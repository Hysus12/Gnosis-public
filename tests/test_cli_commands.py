from __future__ import annotations

import pytest

import json
import sys
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from spbce.cli import app

runner = CliRunner()


def test_no_args_shows_operator_intro() -> None:
    result = runner.invoke(app, [])

    assert result.exit_code == 0
    assert "PRIORA Operator CLI" in result.output
    assert "Survey Prior Simulation & Comparison System" in result.output
    assert "[info ] runtime=windows-cmd" in result.output
    assert "Type `priora --help` to see available commands." in result.output


def test_list_packs_json_returns_runnable_packs() -> None:
    result = runner.invoke(app, ["list-packs", "--format", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert {item["pack_id"] for item in payload} == {
        "Gno-2.5-GSS",
        "Gno-2.5-ANES",
        "Gno-2.5-ESS",
    }


@pytest.mark.external_data
def test_compare_questionnaire_json_uses_latest_gss_wave() -> None:
    result = runner.invoke(
        app,
        ["compare-questionnaire", "--pack", "gss", "--wave", "latest", "--format", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["pack_id"] == "Gno-2.5-GSS"
    assert payload["survey_wave"] == "2024"
    assert payload["question_count"] >= 3
    assert payload["mean_js"] >= 0.0


@pytest.mark.external_data
def test_export_summary_writes_markdown(tmp_path: Path) -> None:
    output_path = tmp_path / "gss_summary.md"

    result = runner.invoke(
        app,
        [
            "export-summary",
            "--pack",
            "gss",
            "--wave",
            "latest",
            "--output",
            str(output_path),
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    assert "Questionnaire Comparison" in output_path.read_text(encoding="utf-8")


def test_invalid_pack_reports_clear_error() -> None:
    result = runner.invoke(app, ["show-pack", "not_a_pack"])

    assert result.exit_code != 0
    assert "Unknown pack" in result.output


def test_ops_console_uses_python_module_streamlit() -> None:
    with patch("spbce.cli.subprocess.call", return_value=0) as call_mock:
        result = runner.invoke(app, ["ops-console"])

    assert result.exit_code == 0
    command = call_mock.call_args.args[0]
    assert command[:3] == [sys.executable, "-m", "streamlit"]


def test_ops_console_falls_back_to_next_port() -> None:
    with (
        patch("spbce.cli._port_available", side_effect=[False, True]),
        patch("spbce.cli.subprocess.call", return_value=0) as call_mock,
    ):
        result = runner.invoke(app, ["ops-console", "--port", "8501"])

    assert result.exit_code == 0
    assert "using 8502 instead" in result.output
    command = call_mock.call_args.args[0]
    assert command[-1] == "8502"
