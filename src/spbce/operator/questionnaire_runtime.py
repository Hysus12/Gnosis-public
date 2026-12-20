from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import joblib
import yaml

from spbce.data.datasets import load_survey_records
from spbce.metrics.distributions import js_divergence
from spbce.metrics.survey_eval import request_from_record
from spbce.packs import load_pack_config, load_pack_registry
from spbce.packs.runner import CalibratedPredictor
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.utils.io import write_json

REPO_ROOT = Path(__file__).resolve().parents[3]
QUESTIONNAIRE_CONFIG_PATH = REPO_ROOT / "configs" / "ui" / "questionnaire_demo_v1.yaml"
DEFAULT_SUPPORTED_PACKS = ["Gno-2.5-GSS", "Gno-2.5-ANES", "Gno-2.5-ESS"]
DEFAULT_MAX_SCENARIOS_PER_PACK = 10
DEFAULT_PREFER_LATEST_DATA = True

ProgressCallback = Callable[[dict[str, Any]], None]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping payload in {path}")
    return payload


def _resolve(path: str | Path) -> Path:
    target = Path(path)
    if target.is_absolute():
        return target
    return REPO_ROOT / target


@lru_cache(maxsize=1)
def load_questionnaire_runtime_config() -> dict[str, Any]:
    return _load_yaml(QUESTIONNAIRE_CONFIG_PATH)


@lru_cache(maxsize=1)
def pack_lookup() -> dict[str, dict[str, Any]]:
    registry = load_pack_registry(REPO_ROOT / "configs" / "packs" / "registry.yaml")
    lookup: dict[str, dict[str, Any]] = {}
    for entry in registry:
        config = load_pack_config(REPO_ROOT / entry.config_path)
        lookup[entry.pack_id] = {"registry": entry, "config": config}
    return lookup


def resolve_pack_identifier(value: str) -> str:
    normalized = value.strip().lower()
    for pack_id, payload in pack_lookup().items():
        config = payload["config"]
        candidates = {
            pack_id.lower(),
            config.pack_slug.lower(),
            config.family_label.lower(),
            config.name.lower(),
        }
        if normalized in candidates:
            return pack_id
    raise ValueError(f"Unknown pack `{value}`. Use `list-packs` to inspect available pack ids.")


@lru_cache(maxsize=None)
def load_predictor(pack_id: str) -> tuple[Any, str, Path]:
    pack = pack_lookup()[pack_id]["config"]
    selection = _load_json(_resolve(pack.outputs.selection_summary_json))
    artifact_path = Path(selection["research_artifact_path"])
    artifact = joblib.load(artifact_path)
    variant_id = str(selection["research_best"]["variant_id"])
    if isinstance(artifact, dict):
        model = artifact.get("survey_model", artifact)
        calibration_stack = artifact.get("calibration_stack")
        if calibration_stack is not None:
            return CalibratedPredictor(model, calibration_stack), variant_id, artifact_path
        return model, variant_id, artifact_path
    return artifact, variant_id, artifact_path


def supported_pack_ids() -> list[str]:
    config = load_questionnaire_runtime_config()
    pack_ids = config.get("supported_packs", DEFAULT_SUPPORTED_PACKS)
    if not isinstance(pack_ids, list):
        raise ValueError("supported_packs must be a list")
    return [str(item) for item in pack_ids]


def max_scenarios_per_pack() -> int:
    value = load_questionnaire_runtime_config().get("max_scenarios_per_pack", DEFAULT_MAX_SCENARIOS_PER_PACK)
    return max(1, int(value))


def prefer_latest_data() -> bool:
    value = load_questionnaire_runtime_config().get("prefer_latest_data", DEFAULT_PREFER_LATEST_DATA)
    return bool(value)


def scenario_overrides() -> dict[str, dict[str, Any]]:
    overrides = load_questionnaire_runtime_config().get("scenario_overrides", {})
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ValueError("scenario_overrides must be a mapping")
    return {str(key): value for key, value in overrides.items() if isinstance(value, dict)}


@lru_cache(maxsize=None)
def records_for_pack(pack_id: str) -> list[SurveyRecord]:
    pack = pack_lookup()[pack_id]["config"]
    if pack.primary_input is None:
        raise ValueError(f"Pack has no primary input: {pack_id}")
    return load_survey_records(_resolve(pack.primary_input))


def _signature_parts(population_signature_text: str) -> dict[str, str]:
    text = population_signature_text
    if text.startswith("country="):
        text = text.split("=", 1)[1]
    parts = text.split("|")
    age_band = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "unspecified_age"
    gender = parts[2].strip() if len(parts) > 2 and parts[2].strip() else "unspecified_gender"
    education = parts[3].strip() if len(parts) > 3 and parts[3].strip() else "unspecified_education"
    return {
        "age_band": age_band,
        "gender": gender,
        "education": education,
    }


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "scenario"


def _scenario_id(pack_id: str, survey_wave: str, country: str, population_signature_text: str) -> str:
    short_pack = pack_id.split("-")[-1].lower()
    signature = _signature_parts(population_signature_text)
    return _slugify(
        f"{short_pack}_{survey_wave}_{country}_{signature['age_band']}_{signature['gender']}_{signature['education']}"
    )


def _scenario_label(pack_id: str, survey_wave: str, country: str, population_signature_text: str) -> str:
    signature = _signature_parts(population_signature_text)
    family = pack_lookup()[pack_id]["config"].family_label
    return (
        f"{family}: wave {survey_wave} / {country} / "
        f"{signature['age_band']} / {signature['gender']} / {signature['education']}"
    )


def _scenario_hint(question_family_count: int, raw_n: int) -> str:
    if raw_n >= 200 and question_family_count >= 4:
        return "Large enough sample and broad enough question coverage for a stable questionnaire-level comparison."
    if raw_n >= 100:
        return "Reasonable sample size for a concise simulated-vs-observed questionnaire demo."
    return "Usable for inspection, but sample size should be kept visible during interpretation."


def _wave_sort_value(survey_wave: str) -> tuple[int, str]:
    try:
        return (int(survey_wave), survey_wave)
    except ValueError:
        digits = "".join(character for character in survey_wave if character.isdigit())
        if digits:
            return (int(digits), survey_wave)
    return (-1, survey_wave)


@lru_cache(maxsize=None)
def list_supported_packs() -> list[dict[str, Any]]:
    lookup = pack_lookup()
    packs: list[dict[str, Any]] = []
    for pack_id in supported_pack_ids():
        meta = lookup[pack_id]
        packs.append(
            {
                "pack_id": pack_id,
                "pack_slug": meta["config"].pack_slug,
                "name": meta["config"].name,
                "survey_family": meta["config"].family_label,
                "research_only": meta["registry"].pack_status == "research_only",
                "benchmark_status": meta["registry"].benchmark_status,
                "pack_status": meta["registry"].pack_status,
            }
        )
    return packs


@lru_cache(maxsize=None)
def list_pack_scenarios(pack_id: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[SurveyRecord]] = defaultdict(list)
    for record in records_for_pack(pack_id):
        key = (
            str(record.survey_wave or ""),
            str(record.country or ""),
            str(record.population_signature_text or ""),
        )
        grouped[key].append(record)

    ranked: list[dict[str, Any]] = []
    for (survey_wave, country, population_signature_text), rows in grouped.items():
        question_family_count = len({str(row.question_family or "") for row in rows})
        raw_n = min(int(row.sample_size or 0) for row in rows)
        weighted_n = min(float(row.sample_weight_sum or 0.0) for row in rows)
        ranked.append(
            {
                "survey_wave": survey_wave,
                "country": country,
                "population_signature_text": population_signature_text,
                "question_family_count": question_family_count,
                "raw_n": raw_n,
                "weighted_n": weighted_n,
            }
        )

    if prefer_latest_data():
        ranked.sort(
            key=lambda item: (
                _wave_sort_value(str(item["survey_wave"])),
                int(item["question_family_count"]),
                int(item["raw_n"]),
                float(item["weighted_n"]),
                str(item["country"]),
                str(item["population_signature_text"]),
            ),
            reverse=True,
        )
    else:
        ranked.sort(
            key=lambda item: (
                int(item["question_family_count"]),
                int(item["raw_n"]),
                float(item["weighted_n"]),
                _wave_sort_value(str(item["survey_wave"])),
                str(item["country"]),
                str(item["population_signature_text"]),
            ),
            reverse=True,
        )

    overrides = scenario_overrides()
    scenarios: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in ranked:
        scenario_id = _scenario_id(
            pack_id,
            str(item["survey_wave"]),
            str(item["country"]),
            str(item["population_signature_text"]),
        )
        if scenario_id in seen_ids:
            continue
        override = overrides.get(scenario_id, {})
        label = str(
            override.get(
                "label",
                _scenario_label(
                    pack_id,
                    str(item["survey_wave"]),
                    str(item["country"]),
                    str(item["population_signature_text"]),
                ),
            )
        )
        narrative_hint = str(
            override.get(
                "narrative_hint",
                _scenario_hint(int(item["question_family_count"]), int(item["raw_n"])),
            )
        )
        scenarios.append(
            {
                "scenario_id": scenario_id,
                "pack_id": pack_id,
                "label": label,
                "survey_wave": str(item["survey_wave"]),
                "country": str(item["country"]),
                "population_signature_text": str(item["population_signature_text"]),
                "narrative_hint": narrative_hint,
                "question_family_count": int(item["question_family_count"]),
                "raw_n": int(item["raw_n"]),
                "weighted_n": float(item["weighted_n"]),
            }
        )
        seen_ids.add(scenario_id)
        if len(scenarios) >= max_scenarios_per_pack():
            break
    return scenarios


def resolve_scenario(
    pack_id: str,
    *,
    scenario_id: str | None = None,
    survey_wave: str | None = None,
    country: str | None = None,
) -> dict[str, Any]:
    scenarios = list_pack_scenarios(pack_id)
    if scenario_id:
        for scenario in scenarios:
            if scenario["scenario_id"] == scenario_id:
                return scenario
        raise ValueError(f"Unknown scenario `{scenario_id}` for pack `{pack_id}`.")

    filtered = scenarios
    if survey_wave and survey_wave.lower() != "latest":
        filtered = [scenario for scenario in filtered if str(scenario["survey_wave"]) == survey_wave]
    if country:
        filtered = [scenario for scenario in filtered if str(scenario["country"]).lower() == country.lower()]
    if not filtered:
        raise ValueError(
            f"No scenario found for pack `{pack_id}` with wave `{survey_wave or 'latest'}` "
            f"and country `{country or 'any'}`."
        )
    return filtered[0]


def scenario_records(scenario: dict[str, Any]) -> list[SurveyRecord]:
    records = records_for_pack(str(scenario["pack_id"]))
    selected = [
        record
        for record in records
        if str(record.survey_wave or "") == str(scenario["survey_wave"])
        and str(record.country or "") == str(scenario["country"])
        and str(record.population_signature_text or "") == str(scenario["population_signature_text"])
    ]
    return sorted(selected, key=lambda record: (str(record.question_family), str(record.question_id)))


def match_quality_label(mean_js: float) -> str:
    if mean_js <= 0.03:
        return "Very close to observed distributions"
    if mean_js <= 0.06:
        return "Close to observed distributions"
    if mean_js <= 0.09:
        return "Usable, with visible mismatch on some questions"
    return "Mismatch is material; interpret conservatively"


def question_comparison_summary(simulated: list[float], observed: list[float], options: list[str]) -> str:
    simulated_top = max(range(len(simulated)), key=lambda index: simulated[index])
    observed_top = max(range(len(observed)), key=lambda index: observed[index])
    divergence = float(js_divergence(simulated, observed))
    if divergence <= 0.03:
        return "Simulated and observed distributions are closely aligned on this question."
    if simulated_top == observed_top:
        return f"The model preserves the leading option `{options[simulated_top]}`."
    if simulated[simulated_top] > observed[simulated_top]:
        return f"The model overestimates `{options[simulated_top]}`."
    return f"The model underestimates the observed leading option `{options[observed_top]}`."


def _question_card(record: SurveyRecord, predictor: Any) -> dict[str, Any]:
    request: PredictSurveyRequest = request_from_record(record)
    simulated = [float(value) for value in predictor.predict_proba(request)]
    observed = [float(value) for value in record.observed_distribution]
    option_rows = []
    for option, simulated_value, observed_value in zip(record.options, simulated, observed, strict=True):
        option_rows.append(
            {
                "option": option,
                "simulated_pct": float(simulated_value * 100.0),
                "observed_pct": float(observed_value * 100.0),
                "gap_pct": float((simulated_value - observed_value) * 100.0),
            }
        )
    divergence = float(js_divergence(simulated, observed))
    return {
        "record_id": record.record_id,
        "question_family": record.question_family,
        "question_id": record.question_id,
        "question_text": record.question_text,
        "question_label": record.normalized_question_text or record.question_text,
        "question_type": record.question_type,
        "survey_wave": record.survey_wave,
        "country": record.country,
        "raw_n": int(record.sample_size or 0),
        "weighted_n": float(record.sample_weight_sum or 0.0),
        "options": list(record.options),
        "simulated_distribution": simulated,
        "observed_distribution": observed,
        "option_rows": option_rows,
        "divergence": divergence,
        "summary": question_comparison_summary(simulated, observed, list(record.options)),
        "chart_type": "bar",
        "supported": True,
        "unsupported_reason": None,
        "source_metadata": {
            "survey_family": record.survey_family,
            "survey_wave": record.survey_wave,
            "country": record.country,
            "population_signature_text": record.population_signature_text,
            "source_language": record.source_language,
        },
    }


def build_questionnaire_summary(
    pack_id: str,
    scenario_id: str,
    *,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    scenario = next(item for item in list_pack_scenarios(pack_id) if item["scenario_id"] == scenario_id)
    lookup = pack_lookup()[pack_id]
    predictor, predictor_name, artifact_path = load_predictor(pack_id)
    records = scenario_records(scenario)
    if not records:
        raise ValueError(f"No questionnaire records available for {pack_id}:{scenario_id}")
    questions: list[dict[str, Any]] = []
    running_divergence = 0.0
    worst_question: dict[str, Any] | None = None
    total = len(records)
    for index, record in enumerate(records, start=1):
        question = _question_card(record, predictor)
        questions.append(question)
        running_divergence += float(question["divergence"])
        if worst_question is None or float(question["divergence"]) > float(worst_question["divergence"]):
            worst_question = question
        if progress_callback is not None:
            progress_callback(
                {
                    "completed": index,
                    "total": total,
                    "record_id": record.record_id,
                    "question_family": record.question_family,
                    "running_avg_divergence": running_divergence / index,
                    "current_worst_question": worst_question["question_text"] if worst_question else None,
                    "current_worst_divergence": float(worst_question["divergence"]) if worst_question else 0.0,
                }
            )

    supported_questions = [question for question in questions if question["supported"]]
    mean_js = (
        float(sum(question["divergence"] for question in supported_questions) / len(supported_questions))
        if supported_questions
        else 0.0
    )
    closest = sorted(supported_questions, key=lambda question: question["divergence"])[:3]
    farthest = sorted(supported_questions, key=lambda question: question["divergence"], reverse=True)[:3]
    pack = lookup["config"]
    research_only = lookup["registry"].pack_status == "research_only"
    total_raw_n = min(question["raw_n"] for question in supported_questions) if supported_questions else 0
    total_weighted_n = min(question["weighted_n"] for question in supported_questions) if supported_questions else 0.0
    return {
        "scenario_id": scenario_id,
        "scenario_label": scenario["label"],
        "pack_id": pack_id,
        "pack_slug": pack.pack_slug,
        "pack_name": pack.name,
        "survey_family": pack.family_label,
        "survey_wave": scenario["survey_wave"],
        "country": scenario["country"],
        "population_signature_text": scenario["population_signature_text"],
        "narrative_hint": scenario["narrative_hint"],
        "research_only": research_only,
        "predictor_name": predictor_name,
        "predictor_artifact_path": str(artifact_path),
        "question_count": len(questions),
        "supported_question_count": len(supported_questions),
        "has_observed_comparison_count": len(supported_questions),
        "raw_n": int(total_raw_n),
        "weighted_n": float(total_weighted_n),
        "mean_js": mean_js,
        "match_quality_label": match_quality_label(mean_js),
        "closest_questions": [
            {"question_text": question["question_text"], "divergence": question["divergence"]}
            for question in closest
        ],
        "farthest_questions": [
            {"question_text": question["question_text"], "divergence": question["divergence"]}
            for question in farthest
        ],
        "questions": questions,
    }


def get_question_detail(pack_id: str, scenario_id: str, record_id: str) -> dict[str, Any]:
    summary = build_questionnaire_summary(pack_id, scenario_id)
    return next(question for question in summary["questions"] if question["record_id"] == record_id)


def find_question(
    pack_id: str,
    scenario_id: str,
    *,
    record_id: str | None = None,
    question_family: str | None = None,
) -> dict[str, Any]:
    summary = build_questionnaire_summary(pack_id, scenario_id)
    if record_id:
        return next(question for question in summary["questions"] if question["record_id"] == record_id)
    if question_family:
        normalized = question_family.strip().lower()
        return next(
            question
            for question in summary["questions"]
            if str(question["question_family"]).lower() == normalized
        )
    raise ValueError("Either record_id or question_family must be provided.")


def build_observed_summary(pack_id: str, scenario_id: str) -> dict[str, Any]:
    scenario = next(item for item in list_pack_scenarios(pack_id) if item["scenario_id"] == scenario_id)
    records = scenario_records(scenario)
    question_families = sorted({str(record.question_family or record.question_id) for record in records})
    return {
        "pack_id": pack_id,
        "scenario_id": scenario_id,
        "scenario_label": scenario["label"],
        "survey_wave": scenario["survey_wave"],
        "country": scenario["country"],
        "question_count": len(records),
        "question_families": question_families,
        "raw_n": min((int(record.sample_size or 0) for record in records), default=0),
        "weighted_n": min((float(record.sample_weight_sum or 0.0) for record in records), default=0.0),
    }


def render_questionnaire_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Questionnaire Comparison: {summary['scenario_label']}",
        "",
        f"- Pack: `{summary['pack_id']}`",
        f"- Survey family: `{summary['survey_family']}`",
        f"- Wave: `{summary['survey_wave']}`",
        f"- Country: `{summary['country']}`",
        f"- Model: `{summary['predictor_name']}`",
        f"- Questions processed: `{summary['question_count']}`",
        f"- Mean JS divergence: `{float(summary['mean_js']):.4f}`",
        f"- Match quality: `{summary['match_quality_label']}`",
        "",
        "## Question Summary",
    ]
    for question in summary["questions"]:
        lines.extend(
            [
                f"### {question['question_text']}",
                f"- Question family: `{question['question_family']}`",
                f"- Divergence: `{float(question['divergence']):.4f}`",
                f"- Summary: {question['summary']}",
                "",
                "| Option | Simulated % | Observed % | Gap % |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in question["option_rows"]:
            lines.append(
                f"| {row['option']} | {float(row['simulated_pct']):.1f} | "
                f"{float(row['observed_pct']):.1f} | {float(row['gap_pct']):.1f} |"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_question_detail_markdown(summary: dict[str, Any], question: dict[str, Any]) -> str:
    lines = [
        f"# Question Detail: {question['question_text']}",
        "",
        f"- Pack: `{summary['pack_id']}`",
        f"- Scenario: `{summary['scenario_id']}`",
        f"- Survey family: `{summary['survey_family']}`",
        f"- Wave: `{summary['survey_wave']}`",
        f"- Country: `{summary['country']}`",
        f"- Question family: `{question['question_family']}`",
        f"- Divergence: `{float(question['divergence']):.4f}`",
        f"- Raw n: `{int(question['raw_n'])}`",
        f"- Weighted n: `{float(question['weighted_n']):.1f}`",
        "",
        "| Option | Simulated % | Observed % | Gap % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in question["option_rows"]:
        lines.append(
            f"| {row['option']} | {float(row['simulated_pct']):.1f} | "
            f"{float(row['observed_pct']):.1f} | {float(row['gap_pct']):.1f} |"
        )
    lines.append("")
    lines.append(f"Summary: {question['summary']}")
    lines.append("")
    return "\n".join(lines)


def export_payload(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> Path:
    write_json(path, payload)
    return path
