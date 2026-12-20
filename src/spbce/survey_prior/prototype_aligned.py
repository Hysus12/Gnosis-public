from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold

from spbce.features.survey_features import build_option_rows, build_request_frame
from spbce.metrics.distributions import EPSILON, normalize_distribution
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import build_text_embedder

try:
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostRegressor = None


@dataclass(slots=True)
class PrototypeAlignedSurveyPrior:
    random_state: int = 42
    text_embedder_backend: str = "hashing"
    text_embedder_model_name: str = "intfloat/multilingual-e5-base"
    hashing_n_features: int = 256
    embedding_cache_dir: str | None = None
    order_augmentation_samples: int = 2
    iterations: int = 250
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    text_feature_column: str = "encoder_text"
    model: Any | None = field(init=False, default=None, repr=False)
    text_embedder: Any = field(init=False, repr=False)
    prototype_families: list[str] = field(init=False, default_factory=list)
    prototype_matrix: np.ndarray | None = field(init=False, default=None, repr=False)
    categorical_columns: list[str] = field(init=False, repr=False)
    numeric_columns: list[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.text_embedder = build_text_embedder(
            text_embedder_backend=self.text_embedder_backend,
            text_embedder_model_name=self.text_embedder_model_name,
            hashing_n_features=self.hashing_n_features,
            cache_dir=self.embedding_cache_dir,
        )
        self.categorical_columns = [
            "population_signature",
            "domain",
            "country",
            "question_topic",
            "question_type",
            "question_family",
            "survey_family",
            "survey_wave",
            "source_language",
            "translation_source",
        ]
        self.numeric_columns = ["option_count", "proto_self_similarity", "proto_best_negative_similarity", "proto_margin"]

    def _new_model(self) -> Any:
        if CatBoostRegressor is None:
            raise RuntimeError("catboost is required to train PrototypeAlignedSurveyPrior")
        return CatBoostRegressor(
            loss_function="RMSE",
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_seed=self.random_state,
            allow_writing_files=False,
            verbose=False,
        )

    def _permute_record(self, record: SurveyRecord, offset: int) -> SurveyRecord:
        if len(record.options) <= 2:
            return record
        seed = abs(hash((record.record_id, offset, self.random_state))) % (2**32)
        rng = np.random.default_rng(seed)
        indices = list(range(len(record.options)))
        rng.shuffle(indices)
        return record.model_copy(
            update={
                "options": [record.options[index] for index in indices],
                "option_order": list(range(len(indices))),
                "observed_distribution": [record.observed_distribution[index] for index in indices],
            }
        )

    def _augment_records(self, records: list[SurveyRecord]) -> list[SurveyRecord]:
        augmented = list(records)
        for offset in range(1, self.order_augmentation_samples + 1):
            augmented.extend(self._permute_record(record, offset) for record in records)
        return augmented

    def _compute_prototypes(self, frame: pd.DataFrame, text_embeddings: np.ndarray) -> None:
        families = sorted(frame["question_family"].astype(str).unique().tolist())
        matrix = []
        for family in families:
            mask = frame["question_family"].astype(str) == family
            matrix.append(text_embeddings[mask.to_numpy()].mean(axis=0))
        self.prototype_families = families
        self.prototype_matrix = np.asarray(matrix, dtype=np.float32)

    def _prototype_features(self, frame: pd.DataFrame, text_embeddings: np.ndarray) -> pd.DataFrame:
        if self.prototype_matrix is None or not self.prototype_families:
            raise RuntimeError("prototype matrix is not fitted")
        similarity = cosine_similarity(text_embeddings, self.prototype_matrix)
        prototype_frame = pd.DataFrame(
            similarity,
            columns=[f"proto_sim__{family}" for family in self.prototype_families],
        )
        family_to_index = {family: index for index, family in enumerate(self.prototype_families)}
        self_similarity: list[float] = []
        best_negative: list[float] = []
        margins: list[float] = []
        for row_index, family in enumerate(frame["question_family"].astype(str).tolist()):
            family_index = family_to_index.get(family)
            row_similarity = similarity[row_index]
            if family_index is None:
                own = float(np.max(row_similarity))
                negative = float(np.partition(row_similarity, -2)[-2]) if len(row_similarity) > 1 else own
            else:
                own = float(row_similarity[family_index])
                negative_candidates = np.delete(row_similarity, family_index)
                negative = float(np.max(negative_candidates)) if negative_candidates.size else own
            self_similarity.append(own)
            best_negative.append(negative)
            margins.append(own - negative)
        prototype_frame["proto_self_similarity"] = self_similarity
        prototype_frame["proto_best_negative_similarity"] = best_negative
        prototype_frame["proto_margin"] = margins
        return prototype_frame

    def _build_model_frame(self, frame: pd.DataFrame, *, fit: bool) -> pd.DataFrame:
        text_embeddings = self.text_embedder.embed_texts(frame[self.text_feature_column].astype(str).tolist())
        if fit:
            self._compute_prototypes(frame, text_embeddings)
        prototype_frame = self._prototype_features(frame, text_embeddings)
        text_frame = pd.DataFrame(
            text_embeddings,
            columns=[f"text_emb_{index:03d}" for index in range(text_embeddings.shape[1])],
        )
        structured = frame[self.categorical_columns + ["option_count"]].reset_index(drop=True)
        for column in self.categorical_columns:
            structured[column] = structured[column].fillna("unknown").astype(str)
        structured["option_count"] = structured["option_count"].fillna(0.0).astype(float)
        return pd.concat([structured, prototype_frame.reset_index(drop=True), text_frame], axis=1)

    def fit(self, records: list[SurveyRecord]) -> PrototypeAlignedSurveyPrior:
        if not records:
            raise ValueError("records cannot be empty")
        frame = build_option_rows(self._augment_records(records))
        x_frame = self._build_model_frame(frame, fit=True)
        y = np.log(frame["target_probability"].to_numpy(dtype=float) + EPSILON)
        sample_weight = frame["sample_size"].to_numpy(dtype=float)
        self.model = self._new_model()
        self.model.fit(
            x_frame,
            y,
            cat_features=self.categorical_columns,
            sample_weight=sample_weight,
        )
        return self

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("prototype aligned model is not fitted")
        raw_scores = np.asarray(self.model.predict(self._build_model_frame(frame, fit=False)), dtype=float)
        return np.clip(np.exp(raw_scores), EPSILON, None)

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
            predictions[str(record_id)] = normalize_distribution(
                group["score"].to_numpy(dtype=float)
            ).tolist()
        return predictions

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> PrototypeAlignedSurveyPrior:
        return joblib.load(path)


def cross_fit_predict_records(
    records: list[SurveyRecord],
    model_kwargs: dict[str, Any] | None = None,
    num_folds: int = 5,
) -> dict[str, list[float]]:
    if not records:
        return {}
    groups = [record.group_id for record in records]
    unique_groups = sorted(set(groups))
    if len(unique_groups) <= 1:
        model = PrototypeAlignedSurveyPrior(**(model_kwargs or {})).fit(records)
        return model.predict_records(records)

    resolved_num_folds = min(num_folds, len(unique_groups))
    splitter = GroupKFold(n_splits=resolved_num_folds)
    predictions: dict[str, list[float]] = {}
    for train_indices, test_indices in splitter.split(records, groups=groups):
        train_records = [records[index] for index in train_indices]
        test_records = [records[index] for index in test_indices]
        model = PrototypeAlignedSurveyPrior(**(model_kwargs or {})).fit(train_records)
        predictions.update(model.predict_records(test_records))
    return predictions
