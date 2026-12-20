from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from spbce.features.survey_features import build_option_rows, build_request_frame
from spbce.metrics.distributions import EPSILON, normalize_distribution
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import TextEmbedder, build_text_embedder


def _build_index(values: list[str]) -> dict[str, int]:
    ordered = ["__unknown__"] + sorted({value for value in values if value})
    return {value: index for index, value in enumerate(ordered)}


def _environment_value(frame: pd.DataFrame, definition: str) -> pd.Series:
    if definition == "survey_family":
        return frame["survey_family"].astype(str)
    if definition == "survey_family_x_country":
        return frame["survey_family"].astype(str) + "::" + frame["country"].astype(str)
    if definition == "survey_family_x_language":
        return frame["survey_family"].astype(str) + "::" + frame["source_language"].astype(str)
    raise ValueError(f"Unsupported environment definition: {definition}")


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (-ctx.lambd * grad_output), None


class _FactorizedNet(torch.nn.Module):
    def __init__(
        self,
        *,
        text_dim: int,
        question_family_count: int,
        language_count: int,
        survey_count: int,
        country_count: int,
        hidden_dim: int,
        embedding_dim: int,
        num_environments: int,
    ) -> None:
        super().__init__()
        self.question_family_embedding = torch.nn.Embedding(question_family_count, embedding_dim)
        self.language_embedding = torch.nn.Embedding(language_count, embedding_dim)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(text_dim + (2 * embedding_dim) + 1, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
        )
        self.shared_head = torch.nn.Linear(hidden_dim, 1)
        self.survey_bias = torch.nn.Embedding(survey_count, 1)
        self.country_bias = torch.nn.Embedding(country_count, 1)
        self.domain_classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            torch.nn.ReLU(),
            torch.nn.Linear(max(8, hidden_dim // 2), max(1, num_environments)),
        )

    def forward(
        self,
        *,
        text_features: torch.Tensor,
        question_family_id: torch.Tensor,
        language_id: torch.Tensor,
        survey_id: torch.Tensor,
        country_id: torch.Tensor,
        option_count: torch.Tensor,
        grl_lambda: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        question_embedding = self.question_family_embedding(question_family_id)
        language_embedding = self.language_embedding(language_id)
        features = torch.cat(
            [
                text_features,
                question_embedding,
                language_embedding,
                option_count.unsqueeze(1),
            ],
            dim=1,
        )
        hidden = self.trunk(features)
        score = self.shared_head(hidden).squeeze(1)
        score = (
            score
            + self.survey_bias(survey_id).squeeze(1)
            + self.country_bias(country_id).squeeze(1)
        )
        domain_hidden = _GradientReversal.apply(hidden, grl_lambda)
        domain_logits = self.domain_classifier(domain_hidden)
        return score, domain_logits


@dataclass(slots=True)
class FactorizedTransferSurveyPrior:
    random_state: int = 42
    text_embedder_backend: str = "hashing"
    text_embedder_model_name: str = "intfloat/multilingual-e5-base"
    hashing_n_features: int = 256
    embedding_cache_dir: str | None = None
    variant: str = "erm"
    environment_definition: str = "survey_family"
    hidden_dim: int = 96
    embedding_dim: int = 16
    num_epochs: int = 80
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dann_lambda: float = 0.2
    fishr_lambda: float = 0.1
    mldg_lambda: float = 0.2
    text_embedder: TextEmbedder = field(init=False, repr=False)
    model: _FactorizedNet | None = field(init=False, default=None, repr=False)
    question_family_index: dict[str, int] = field(init=False, default_factory=dict)
    language_index: dict[str, int] = field(init=False, default_factory=dict)
    survey_index: dict[str, int] = field(init=False, default_factory=dict)
    country_index: dict[str, int] = field(init=False, default_factory=dict)
    environment_index: dict[str, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.text_embedder = build_text_embedder(
            text_embedder_backend=self.text_embedder_backend,
            text_embedder_model_name=self.text_embedder_model_name,
            hashing_n_features=self.hashing_n_features,
            cache_dir=self.embedding_cache_dir,
        )

    def _row_frame(self, records: list[SurveyRecord]) -> pd.DataFrame:
        return build_option_rows(records)

    def _prepare_frame(self, frame: pd.DataFrame, *, fit: bool) -> dict[str, torch.Tensor]:
        text_features = self.text_embedder.embed_texts(frame["encoder_text"].astype(str).tolist())
        question_values = frame["question_family"].astype(str).tolist()
        language_values = frame["source_language"].astype(str).tolist()
        survey_values = frame["survey_family"].astype(str).tolist()
        country_values = frame["country"].astype(str).tolist()
        environment_values = _environment_value(frame, self.environment_definition).astype(str).tolist()

        if fit:
            self.question_family_index = _build_index(question_values)
            self.language_index = _build_index(language_values)
            self.survey_index = _build_index(survey_values)
            self.country_index = _build_index(country_values)
            self.environment_index = _build_index(environment_values)

        def map_ids(values: list[str], index: dict[str, int]) -> list[int]:
            unknown = index["__unknown__"]
            return [index.get(value, unknown) for value in values]

        tensors = {
            "text_features": torch.tensor(text_features, dtype=torch.float32),
            "question_family_id": torch.tensor(
                map_ids(question_values, self.question_family_index), dtype=torch.long
            ),
            "language_id": torch.tensor(map_ids(language_values, self.language_index), dtype=torch.long),
            "survey_id": torch.tensor(map_ids(survey_values, self.survey_index), dtype=torch.long),
            "country_id": torch.tensor(map_ids(country_values, self.country_index), dtype=torch.long),
            "environment_id": torch.tensor(
                map_ids(environment_values, self.environment_index),
                dtype=torch.long,
            ),
            "option_count": torch.tensor(
                frame["option_count"].astype(float).to_numpy(dtype=np.float32),
                dtype=torch.float32,
            ),
            "sample_weight": torch.tensor(
                frame["sample_size"].astype(float).to_numpy(dtype=np.float32),
                dtype=torch.float32,
            ),
        }
        if "target_probability" in frame.columns:
            tensors["target"] = torch.tensor(
                np.log(frame["target_probability"].to_numpy(dtype=np.float32) + EPSILON),
                dtype=torch.float32,
            )
        return tensors

    def _new_model(self, *, text_dim: int) -> _FactorizedNet:
        torch.manual_seed(self.random_state)
        return _FactorizedNet(
            text_dim=text_dim,
            question_family_count=len(self.question_family_index),
            language_count=len(self.language_index),
            survey_count=len(self.survey_index),
            country_count=len(self.country_index),
            hidden_dim=self.hidden_dim,
            embedding_dim=self.embedding_dim,
            num_environments=len(self.environment_index),
        )

    @staticmethod
    def _weighted_mse(
        prediction: torch.Tensor,
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        weighted = sample_weight * torch.square(prediction - target)
        return weighted.sum() / torch.clamp(sample_weight.sum(), min=1.0)

    def _fishr_penalty(
        self,
        loss_by_example: torch.Tensor,
        environment_id: torch.Tensor,
        shared_head_weight: torch.nn.Parameter,
    ) -> torch.Tensor:
        unique_envs = torch.unique(environment_id)
        if unique_envs.numel() <= 1:
            return torch.tensor(0.0, dtype=torch.float32)
        env_grads = []
        for env in unique_envs:
            mask = environment_id == env
            env_loss = loss_by_example[mask].mean()
            grad = torch.autograd.grad(env_loss, shared_head_weight, retain_graph=True)[0]
            env_grads.append(grad.reshape(-1))
        stacked = torch.stack(env_grads)
        variance = torch.var(stacked, dim=0, unbiased=False).mean()
        return variance

    def _mldg_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        sample_weight: torch.Tensor,
        environment_id: torch.Tensor,
    ) -> torch.Tensor:
        unique_envs = torch.unique(environment_id)
        if unique_envs.numel() <= 1:
            return self._weighted_mse(prediction, target, sample_weight)
        meta_env = unique_envs[len(unique_envs) // 2]
        meta_mask = environment_id == meta_env
        train_mask = ~meta_mask
        train_loss = self._weighted_mse(prediction[train_mask], target[train_mask], sample_weight[train_mask])
        meta_loss = self._weighted_mse(prediction[meta_mask], target[meta_mask], sample_weight[meta_mask])
        return train_loss + (self.mldg_lambda * meta_loss)

    def fit(self, records: list[SurveyRecord]) -> FactorizedTransferSurveyPrior:
        if not records:
            raise ValueError("records cannot be empty")
        frame = self._row_frame(records)
        tensors = self._prepare_frame(frame, fit=True)
        self.model = self._new_model(text_dim=tensors["text_features"].shape[1])
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        target = tensors["target"]
        sample_weight = tensors["sample_weight"]
        for _ in range(self.num_epochs):
            assert self.model is not None
            score, domain_logits = self.model(
                text_features=tensors["text_features"],
                question_family_id=tensors["question_family_id"],
                language_id=tensors["language_id"],
                survey_id=tensors["survey_id"],
                country_id=tensors["country_id"],
                option_count=tensors["option_count"],
                grl_lambda=self.dann_lambda if self.variant == "dann" else 0.0,
            )
            regression_loss = self._weighted_mse(score, target, sample_weight)
            loss = regression_loss
            if self.variant == "dann" and len(self.environment_index) > 1:
                domain_loss = torch.nn.functional.cross_entropy(
                    domain_logits,
                    tensors["environment_id"],
                )
                loss = loss + (self.dann_lambda * domain_loss)
            elif self.variant == "fishr":
                loss_by_example = sample_weight * torch.square(score - target)
                fishr_penalty = self._fishr_penalty(
                    loss_by_example,
                    tensors["environment_id"],
                    self.model.shared_head.weight,
                )
                loss = loss + (self.fishr_lambda * fishr_penalty)
            elif self.variant == "mldg":
                loss = self._mldg_loss(
                    score,
                    target,
                    sample_weight,
                    tensors["environment_id"],
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return self

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("factorized survey prior is not fitted")
        tensors = self._prepare_frame(frame, fit=False)
        with torch.no_grad():
            score, _ = self.model(
                text_features=tensors["text_features"],
                question_family_id=tensors["question_family_id"],
                language_id=tensors["language_id"],
                survey_id=tensors["survey_id"],
                country_id=tensors["country_id"],
                option_count=tensors["option_count"],
            )
        return np.clip(np.exp(score.cpu().numpy()), EPSILON, None)

    def predict_proba(self, request: PredictSurveyRequest) -> list[float]:
        frame = build_request_frame(request)
        scores = self.predict_scores(frame)
        return normalize_distribution(scores).tolist()

    def predict_records(self, records: list[SurveyRecord]) -> dict[str, list[float]]:
        frame = build_option_rows(records)
        scores = self.predict_scores(frame.drop(columns=["target_probability"]))
        scored_frame = frame.copy()
        scored_frame["score"] = scores
        predictions: dict[str, list[float]] = {}
        for record_id, group in scored_frame.groupby("record_id", sort=False):
            ordered = group.sort_values("option_index")
            predictions[str(record_id)] = normalize_distribution(
                ordered["score"].to_numpy(dtype=float)
            ).tolist()
        return predictions

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> FactorizedTransferSurveyPrior:
        return joblib.load(path)


def cross_fit_predict_records(
    records: list[SurveyRecord],
    *,
    model_kwargs: dict[str, Any] | None = None,
    num_folds: int = 5,
) -> dict[str, list[float]]:
    if not records:
        return {}
    groups = [record.group_id for record in records]
    unique_groups = sorted(set(groups))
    if len(unique_groups) <= 1:
        model = FactorizedTransferSurveyPrior(**(model_kwargs or {})).fit(records)
        return model.predict_records(records)

    splitter = GroupKFold(n_splits=min(num_folds, len(unique_groups)))
    predictions: dict[str, list[float]] = {}
    for train_indices, test_indices in splitter.split(records, groups=groups):
        train_records = [records[index] for index in train_indices]
        test_records = [records[index] for index in test_indices]
        model = FactorizedTransferSurveyPrior(**(model_kwargs or {})).fit(train_records)
        predictions.update(model.predict_records(test_records))
    return predictions
