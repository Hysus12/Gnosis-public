from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
import os
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupKFold

from spbce.features.survey_features import build_option_rows, build_request_frame
from spbce.metrics.distributions import EPSILON, normalize_distribution
from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord

try:
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostRegressor = None

try:
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover
    AutoModel = None
    AutoTokenizer = None


_TRANSFORMER_COMPONENT_CACHE: dict[str, tuple[Any, Any]] = {}
_TRANSFORMER_EMBEDDING_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _cache_file_path(cache_dir: str | None, namespace: str) -> Path | None:
    if not cache_dir:
        return None
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha1(namespace.encode("utf-8"), usedforsecurity=False).hexdigest()
    return directory / f"{digest}.joblib"


def _load_disk_cache(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.exists():
        return {}
    try:
        payload = joblib.load(path)
    except Exception:
        return {}
    return {str(key): np.asarray(value, dtype=np.float32) for key, value in payload.items()}


def _persist_disk_cache(path: Path | None, cache: dict[str, np.ndarray]) -> None:
    if path is None:
        return
    temp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    joblib.dump(cache, temp_path)
    temp_path.replace(path)


class TextEmbedder(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...


@dataclass(slots=True)
class HashingTextEmbedder:
    n_features: int = 256
    cache_dir: str | None = None
    _vectorizer: HashingVectorizer = field(init=False, repr=False)
    _cache: dict[str, np.ndarray] = field(init=False, default_factory=dict, repr=False)
    _cache_path: Path | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._vectorizer = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )
        self._cache_path = _cache_file_path(
            self.cache_dir,
            f"hashing::{self.n_features}",
        )
        self._cache = _load_disk_cache(self._cache_path)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        uncached = [text for text in texts if text not in self._cache]
        if uncached:
            vectors = self._vectorizer.transform(uncached).toarray().astype(np.float32)
            for text, vector in zip(uncached, vectors, strict=True):
                self._cache[text] = vector
            _persist_disk_cache(self._cache_path, self._cache)
        return np.asarray([self._cache[text] for text in texts], dtype=np.float32)


@dataclass(slots=True)
class TransformersTextEmbedder:
    model_name: str = "intfloat/multilingual-e5-base"
    batch_size: int = 16
    device: str = "cpu"
    cache_dir: str | None = None
    _tokenizer: Any | None = field(init=False, default=None, repr=False)
    _model: Any | None = field(init=False, default=None, repr=False)
    _cache: dict[str, np.ndarray] = field(init=False, default_factory=dict, repr=False)
    _cache_path: Path | None = field(init=False, default=None, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "batch_size": self.batch_size,
            "device": self.device,
            "cache_dir": self.cache_dir,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.model_name = str(state["model_name"])
        self.batch_size = int(state["batch_size"])
        self.device = str(state["device"])
        self.cache_dir = state.get("cache_dir")
        self._tokenizer = None
        self._model = None
        self._cache_path = _cache_file_path(self.cache_dir, f"transformers::{self.model_name}")
        loaded = _load_disk_cache(self._cache_path)
        shared = _TRANSFORMER_EMBEDDING_CACHE.setdefault(self.model_name, {})
        shared.update(loaded)
        self._cache = shared

    def __post_init__(self) -> None:
        self._cache_path = _cache_file_path(self.cache_dir, f"transformers::{self.model_name}")
        loaded = _load_disk_cache(self._cache_path)
        shared = _TRANSFORMER_EMBEDDING_CACHE.setdefault(self.model_name, {})
        shared.update(loaded)
        self._cache = shared

    def _lazy_components(self) -> tuple[Any, Any]:
        if AutoModel is None or AutoTokenizer is None:
            raise RuntimeError("transformers encoder classes are unavailable")
        if self._tokenizer is None or self._model is None:
            cached = _TRANSFORMER_COMPONENT_CACHE.get(self.model_name)
            if cached is None:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModel.from_pretrained(self.model_name)
                model.eval()
                cached = (tokenizer, model)
                _TRANSFORMER_COMPONENT_CACHE[self.model_name] = cached
            self._tokenizer, self._model = cached
        return self._tokenizer, self._model

    def _format_text(self, text: str) -> str:
        lowered = self.model_name.lower()
        if "e5" in lowered:
            return f"query: {text}"
        return text

    @staticmethod
    def _mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        summed = torch.sum(hidden_states * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-6)
        return summed / counts

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        tokenizer, model = self._lazy_components()
        if not self._cache:
            self._cache = _TRANSFORMER_EMBEDDING_CACHE.setdefault(self.model_name, {})
        uncached = [text for text in texts if text not in self._cache]
        for start in range(0, len(uncached), self.batch_size):
            batch = uncached[start : start + self.batch_size]
            if not batch:
                continue
            encoded = tokenizer(
                [self._format_text(text) for text in batch],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = model(**encoded)
                pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for text, vector in zip(batch, normalized.cpu().numpy(), strict=True):
                self._cache[text] = vector.astype(np.float32)
        if uncached:
            _persist_disk_cache(self._cache_path, self._cache)
        return np.asarray([self._cache[text] for text in texts], dtype=np.float32)


def build_text_embedder(
    *,
    text_embedder_backend: str,
    text_embedder_model_name: str,
    hashing_n_features: int = 256,
    cache_dir: str | None = None,
) -> TextEmbedder:
    if text_embedder_backend == "hashing":
        return HashingTextEmbedder(n_features=hashing_n_features, cache_dir=cache_dir)
    return TransformersTextEmbedder(model_name=text_embedder_model_name, cache_dir=cache_dir)


@dataclass(slots=True)
class EmbeddingCatBoostSurveyPrior:
    random_state: int = 42
    text_embedder_backend: str = "transformers"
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
    text_embedder: TextEmbedder = field(init=False, repr=False)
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
        self.numeric_columns = ["option_count"]

    def _new_model(self) -> Any:
        if CatBoostRegressor is None:
            raise RuntimeError("catboost is required to train EmbeddingCatBoostSurveyPrior")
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

    def _build_model_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        text_embeddings = self.text_embedder.embed_texts(
            frame[self.text_feature_column].astype(str).tolist()
        )
        text_frame = pd.DataFrame(
            text_embeddings,
            columns=[f"text_emb_{index:03d}" for index in range(text_embeddings.shape[1])],
        )
        structured = frame[self.categorical_columns + self.numeric_columns].reset_index(drop=True)
        for column in self.categorical_columns:
            structured[column] = structured[column].fillna("unknown").astype(str)
        for column in self.numeric_columns:
            structured[column] = structured[column].fillna(0.0).astype(float)
        return pd.concat([structured, text_frame], axis=1)

    def fit(self, records: list[SurveyRecord]) -> EmbeddingCatBoostSurveyPrior:
        if not records:
            raise ValueError("records cannot be empty")
        frame = build_option_rows(self._augment_records(records))
        x_frame = self._build_model_frame(frame)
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
            raise RuntimeError("survey prior model is not fitted")
        raw_scores = np.asarray(self.model.predict(self._build_model_frame(frame)), dtype=float)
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
    def load(cls, path: str) -> EmbeddingCatBoostSurveyPrior:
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
        model = EmbeddingCatBoostSurveyPrior(**(model_kwargs or {})).fit(records)
        return model.predict_records(records)

    resolved_num_folds = min(num_folds, len(unique_groups))
    splitter = GroupKFold(n_splits=resolved_num_folds)
    predictions: dict[str, list[float]] = {}
    for train_indices, test_indices in splitter.split(records, groups=groups):
        train_records = [records[index] for index in train_indices]
        test_records = [records[index] for index in test_indices]
        model = EmbeddingCatBoostSurveyPrior(**(model_kwargs or {})).fit(train_records)
        predictions.update(model.predict_records(test_records))
    return predictions
