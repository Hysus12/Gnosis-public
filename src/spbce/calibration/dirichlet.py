from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from spbce.metrics.distributions import EPSILON, normalize_distribution
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord


def _slice_key(*parts: str) -> str:
    return "::".join(parts)


def _record_field_value(record: SurveyRecord, field_name: str) -> str:
    if field_name == "survey_family":
        return record.survey_family or record.dataset_id
    if field_name == "question_family":
        return record.question_family or record.question_id
    if field_name == "country":
        return record.country or "unknown"
    if field_name == "source_language":
        return record.source_language or record.language or "unknown"
    if field_name == "option_count":
        return str(len(record.options))
    if field_name == "survey_wave":
        return record.survey_wave or record.wave_id or "unknown"
    value = getattr(record, field_name, None)
    return str(value or "unknown")


def _request_field_value(
    request: PredictSurveyRequest,
    *,
    field_name: str,
    option_count: int,
) -> str:
    metadata = request.context.market_metadata
    if field_name == "survey_family":
        return str(metadata.get("survey_family") or "runtime_request")
    if field_name == "question_family":
        return str(metadata.get("question_family") or "runtime_request")
    if field_name == "country":
        return str(request.population_struct.region or "unknown")
    if field_name == "source_language":
        return str(metadata.get("source_language") or "unknown")
    if field_name == "option_count":
        return str(option_count)
    if field_name == "survey_wave":
        return str(metadata.get("survey_wave") or "runtime_request")
    return str(metadata.get(field_name) or "unknown")


@dataclass(slots=True)
class _OptionCountDirichletCalibrator:
    option_count: int
    matrix: list[list[float]] | None = None
    bias: list[float] | None = None
    learning_rate: float = 0.05
    num_steps: int = 300

    def fit(
        self,
        predicted_distributions: list[list[float]],
        true_distributions: list[list[float]],
    ) -> _OptionCountDirichletCalibrator:
        predicted_array = np.asarray(
            [normalize_distribution(row) for row in predicted_distributions],
            dtype=np.float32,
        )
        observed_array = np.asarray(
            [normalize_distribution(row) for row in true_distributions],
            dtype=np.float32,
        )
        predicted = torch.tensor(predicted_array, dtype=torch.float32)
        observed = torch.tensor(observed_array, dtype=torch.float32)
        matrix = torch.nn.Parameter(torch.eye(self.option_count, dtype=torch.float32))
        bias = torch.nn.Parameter(torch.zeros(self.option_count, dtype=torch.float32))
        optimizer = torch.optim.Adam([matrix, bias], lr=self.learning_rate)
        for _ in range(self.num_steps):
            logits = torch.log(predicted + EPSILON) @ matrix + bias
            calibrated = torch.softmax(logits, dim=1)
            loss = -(observed * torch.log(calibrated + EPSILON)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.matrix = matrix.detach().cpu().numpy().tolist()
        self.bias = bias.detach().cpu().numpy().tolist()
        return self

    def apply(self, distribution: list[float]) -> list[float]:
        if self.matrix is None or self.bias is None:
            return normalize_distribution(distribution).tolist()
        vector = np.log(normalize_distribution(distribution) + EPSILON)
        transformed = vector @ np.asarray(self.matrix, dtype=float) + np.asarray(self.bias, dtype=float)
        shifted = transformed - transformed.max()
        scores = np.exp(shifted)
        return normalize_distribution(scores).tolist()


@dataclass(slots=True)
class DirichletCalibrator:
    calibrators_by_option_count: dict[int, _OptionCountDirichletCalibrator] = field(
        default_factory=dict
    )

    def fit(
        self,
        predicted_distributions: list[list[float]],
        true_distributions: list[list[float]],
    ) -> DirichletCalibrator:
        grouped_predictions: dict[int, list[list[float]]] = {}
        grouped_truth: dict[int, list[list[float]]] = {}
        for predicted, observed in zip(predicted_distributions, true_distributions, strict=True):
            option_count = len(predicted)
            grouped_predictions.setdefault(option_count, []).append(predicted)
            grouped_truth.setdefault(option_count, []).append(observed)
        self.calibrators_by_option_count = {
            option_count: _OptionCountDirichletCalibrator(option_count=option_count).fit(
                grouped_predictions[option_count], grouped_truth[option_count]
            )
            for option_count in grouped_predictions
        }
        return self

    def apply(self, distribution: list[float]) -> list[float]:
        calibrator = self.calibrators_by_option_count.get(len(distribution))
        if calibrator is None:
            return normalize_distribution(distribution).tolist()
        return calibrator.apply(distribution)


@dataclass(slots=True)
class SliceResidualCalibrator:
    slice_fields: tuple[str, ...] = ("survey_family", "option_count")
    min_examples_per_slice: int = 25
    residuals_by_slice: dict[str, list[float]] = field(default_factory=dict)
    counts_by_slice: dict[str, int] = field(default_factory=dict)

    def label(self) -> str:
        return " x ".join(self.slice_fields)

    def _slice_key_for_record(self, record: SurveyRecord) -> str:
        return _slice_key(*[_record_field_value(record, field_name) for field_name in self.slice_fields])

    def _slice_key_for_request(self, request: PredictSurveyRequest, option_count: int) -> str:
        return _slice_key(
            *[
                _request_field_value(
                    request,
                    field_name=field_name,
                    option_count=option_count,
                )
                for field_name in self.slice_fields
            ]
        )

    def fit(
        self,
        records: list[SurveyRecord],
        predicted_by_record_id: dict[str, list[float]],
    ) -> SliceResidualCalibrator:
        slice_residuals: dict[str, list[np.ndarray]] = {}
        for record in records:
            predicted = predicted_by_record_id.get(record.record_id)
            if predicted is None:
                continue
            key = self._slice_key_for_record(record)
            slice_residuals.setdefault(key, []).append(
                np.asarray(record.observed_distribution, dtype=float)
                - np.asarray(predicted, dtype=float)
            )
        self.residuals_by_slice = {}
        self.counts_by_slice = {}
        for key, residuals in slice_residuals.items():
            self.counts_by_slice[key] = len(residuals)
            if len(residuals) < self.min_examples_per_slice:
                continue
            self.residuals_by_slice[key] = np.mean(np.asarray(residuals, dtype=float), axis=0).tolist()
        return self

    def has_slice(
        self,
        *,
        request: PredictSurveyRequest | None = None,
        record: SurveyRecord | None = None,
        option_count: int,
    ) -> bool:
        if record is not None:
            key = self._slice_key_for_record(record)
        elif request is not None:
            key = self._slice_key_for_request(request, option_count)
        else:
            return False
        return key in self.residuals_by_slice

    def apply(
        self,
        distribution: list[float],
        *,
        request: PredictSurveyRequest | None = None,
        record: SurveyRecord | None = None,
        option_count: int,
    ) -> list[float]:
        if record is not None:
            key = self._slice_key_for_record(record)
        elif request is not None:
            key = self._slice_key_for_request(request, option_count)
        else:
            return normalize_distribution(distribution).tolist()
        residual = self.residuals_by_slice.get(key)
        if residual is None:
            return normalize_distribution(distribution).tolist()
        adjusted = np.asarray(distribution, dtype=float) + np.asarray(residual, dtype=float)
        return normalize_distribution(np.clip(adjusted, 0.0, None)).tolist()


@dataclass(slots=True)
class CalibrationStack:
    global_calibrator: DirichletCalibrator = field(default_factory=DirichletCalibrator)
    slice_calibrator: SliceResidualCalibrator | None = None
    residual_calibrators: list[SliceResidualCalibrator] = field(default_factory=list)

    def _resolved_residual_calibrators(self) -> list[SliceResidualCalibrator]:
        if self.residual_calibrators:
            return self.residual_calibrators
        if self.slice_calibrator is not None:
            return [self.slice_calibrator]
        return [SliceResidualCalibrator()]

    def fit(
        self,
        records: list[SurveyRecord],
        predicted_by_record_id: dict[str, list[float]],
    ) -> CalibrationStack:
        ordered_records = [record for record in records if record.record_id in predicted_by_record_id]
        if not ordered_records:
            return self
        predicted = [predicted_by_record_id[record.record_id] for record in ordered_records]
        observed = [record.observed_distribution for record in ordered_records]
        self.global_calibrator.fit(predicted, observed)
        globally_calibrated = {
            record.record_id: self.global_calibrator.apply(predicted_by_record_id[record.record_id])
            for record in ordered_records
        }
        resolved = self._resolved_residual_calibrators()
        for calibrator in resolved:
            calibrator.fit(ordered_records, globally_calibrated)
        self.residual_calibrators = resolved
        if self.residual_calibrators and self.slice_calibrator is None:
            self.slice_calibrator = self.residual_calibrators[0]
        return self

    def apply(
        self,
        distribution: list[float],
        *,
        request: PredictSurveyRequest | None = None,
        record: SurveyRecord | None = None,
    ) -> list[float]:
        calibrated = self.global_calibrator.apply(distribution)
        option_count = len(distribution)
        for calibrator in self._resolved_residual_calibrators():
            if not calibrator.has_slice(request=request, record=record, option_count=option_count):
                continue
            return calibrator.apply(
                calibrated,
                request=request,
                record=record,
                option_count=option_count,
            )
        return calibrated

    def notes(self, *, request: PredictSurveyRequest | None = None) -> list[str]:
        labels = [calibrator.label() for calibrator in self._resolved_residual_calibrators()]
        notes = ["Applied option-count-aware Dirichlet calibration."]
        if labels:
            notes.append(
                "Configured residual calibration backoff order: " + " -> ".join(labels) + "."
            )
        return notes


def build_calibration_stack(
    *,
    residual_modes: list[str],
    min_examples_per_slice: int = 25,
) -> CalibrationStack:
    mapping = {
        "survey_family": ("survey_family", "option_count"),
        "question_family": ("question_family", "option_count"),
        "country": ("country", "option_count"),
        "source_language": ("source_language", "option_count"),
        "survey_wave": ("survey_wave", "option_count"),
    }
    residual_calibrators = [
        SliceResidualCalibrator(
            slice_fields=mapping[mode],
            min_examples_per_slice=min_examples_per_slice,
        )
        for mode in residual_modes
        if mode in mapping
    ]
    return CalibrationStack(residual_calibrators=residual_calibrators)
