from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from spbce.schema.api import PredictSurveyRequest
from spbce.schema.canonical import SurveyRecord
from spbce.survey_prior.embedding_catboost import TextEmbedder, build_text_embedder


@dataclass(slots=True)
class OodAssessment:
    score: float
    ood_flag: bool
    notes: list[str]
    support_tier: str = "high_support"
    uncertainty_percentile: float = 0.0
    calibration_bucket: str = "low"
    distance_to_training_support: float = 0.0


class TfidfOodDetector:
    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
        self.matrix = None
        self.population_signatures: set[str] = set()
        self.domains: set[str] = set()

    def fit(self, records: list[SurveyRecord]) -> TfidfOodDetector:
        corpus = [record.question_text for record in records]
        self.matrix = self.vectorizer.fit_transform(corpus)
        self.population_signatures = {record.population_signature() for record in records}
        self.domains = {record.domain or "unknown" for record in records}
        return self

    @staticmethod
    def _request_population_signature(request: PredictSurveyRequest) -> str:
        signature = request.population_struct.signature() or request.population_text
        country = request.population_struct.region
        return f"country={country}|{signature}" if country else signature

    def assess(self, request: PredictSurveyRequest) -> OodAssessment:
        if self.matrix is None:
            return OodAssessment(score=1.0, ood_flag=True, notes=["OOD detector is not fitted."])
        vector = self.vectorizer.transform([request.question_text])
        max_similarity = float(cosine_similarity(vector, self.matrix).max())
        score = 1.0 - max_similarity
        notes: list[str] = []
        if score >= self.threshold:
            notes.append("Question wording is weakly supported by training data.")
        population_signature = self._request_population_signature(request)
        if population_signature not in self.population_signatures:
            score = max(score, 0.75)
            notes.append("Population signature is not covered in training data.")
        domain = request.context.product_category or "unknown"
        if domain not in self.domains:
            score = max(score, 0.7)
            notes.append("Requested domain is not present in training support.")
        if request.context.price is None and request.context.channel is None:
            score = min(1.0, score + 0.05)
            notes.append("Context is sparse; uncertainty increased.")
        support_tier = "low_support" if score >= self.threshold else "medium_support"
        return OodAssessment(
            score=score,
            ood_flag=score >= self.threshold,
            notes=notes,
            support_tier=support_tier,
            uncertainty_percentile=score,
            calibration_bucket="high" if score >= self.threshold else "medium",
            distance_to_training_support=score,
        )

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> TfidfOodDetector:
        return joblib.load(path)


@dataclass(slots=True)
class SupportScoreOodDetector:
    text_embedder_backend: str = "transformers"
    text_embedder_model_name: str = "intfloat/multilingual-e5-base"
    hashing_n_features: int = 256
    embedding_cache_dir: str | None = None
    calibration_scores: list[float] = field(default_factory=list)
    train_embeddings: list[list[float]] = field(default_factory=list)
    population_signatures: set[str] = field(default_factory=set)
    survey_families: set[str] = field(default_factory=set)
    countries: set[str] = field(default_factory=set)
    languages: set[str] = field(default_factory=set)
    top_k: int = 5
    medium_support_quantile: float = 0.7
    low_support_quantile: float = 0.9
    _text_embedder: TextEmbedder | None = field(init=False, default=None, repr=False)

    def __getstate__(self) -> dict[str, object]:
        return {
            "text_embedder_backend": self.text_embedder_backend,
            "text_embedder_model_name": self.text_embedder_model_name,
            "hashing_n_features": self.hashing_n_features,
            "embedding_cache_dir": self.embedding_cache_dir,
            "calibration_scores": self.calibration_scores,
            "train_embeddings": self.train_embeddings,
            "population_signatures": self.population_signatures,
            "survey_families": self.survey_families,
            "countries": self.countries,
            "languages": self.languages,
            "top_k": self.top_k,
            "medium_support_quantile": self.medium_support_quantile,
            "low_support_quantile": self.low_support_quantile,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.text_embedder_backend = str(state["text_embedder_backend"])
        self.text_embedder_model_name = str(state["text_embedder_model_name"])
        self.hashing_n_features = int(state["hashing_n_features"])
        self.embedding_cache_dir = state.get("embedding_cache_dir")
        self.calibration_scores = list(state["calibration_scores"])
        self.train_embeddings = list(state["train_embeddings"])
        self.population_signatures = set(state["population_signatures"])
        self.survey_families = set(state["survey_families"])
        self.countries = set(state["countries"])
        self.languages = set(state.get("languages", []))
        self.top_k = int(state.get("top_k", 5))
        self.medium_support_quantile = float(state.get("medium_support_quantile", 0.7))
        self.low_support_quantile = float(state.get("low_support_quantile", 0.9))
        self._text_embedder = None

    def _embedder(self) -> TextEmbedder:
        if self._text_embedder is None:
            self._text_embedder = build_text_embedder(
                text_embedder_backend=self.text_embedder_backend,
                text_embedder_model_name=self.text_embedder_model_name,
                hashing_n_features=self.hashing_n_features,
                cache_dir=self.embedding_cache_dir,
            )
        return self._text_embedder

    def _text_for_record(self, record: SurveyRecord) -> str:
        return " [SEP] ".join(
            [
                f"question_family={record.question_family or record.question_id}",
                f"question={record.normalized_question_text or record.question_text}",
                f"population_signature={record.population_signature_text or record.population_signature()}",
            ]
        )

    def _text_for_request(self, request: PredictSurveyRequest) -> str:
        metadata = request.context.market_metadata
        return " [SEP] ".join(
            [
                f"question_family={metadata.get('question_family') or 'runtime_request'}",
                f"question={request.question_text}",
                f"population_signature={request.population_struct.signature() or request.population_text}",
            ]
        )

    @staticmethod
    def _request_population_signature(request: PredictSurveyRequest) -> str:
        signature = request.population_struct.signature() or request.population_text
        country = request.population_struct.region
        return f"country={country}|{signature}" if country else signature

    @staticmethod
    def _nearest_neighbor_distance(
        request_vector: np.ndarray,
        train_matrix: np.ndarray,
        *,
        top_k: int,
    ) -> float:
        similarity = cosine_similarity(request_vector.reshape(1, -1), train_matrix)[0]
        resolved_k = min(max(1, top_k), similarity.shape[0])
        nearest = np.partition(similarity, -resolved_k)[-resolved_k:]
        return float(1.0 - np.mean(nearest))

    def fit(
        self,
        records: list[SurveyRecord],
        *,
        calibration_scores: list[float] | None = None,
    ) -> SupportScoreOodDetector:
        if not records:
            return self
        embeddings = self._embedder().embed_texts([self._text_for_record(record) for record in records])
        train_matrix = embeddings.astype(np.float32)
        self.train_embeddings = train_matrix.tolist()
        self.population_signatures = {record.population_signature() for record in records}
        self.survey_families = {record.survey_family or record.dataset_id for record in records}
        self.countries = {record.country or "unknown" for record in records}
        self.languages = {
            record.source_language or record.language or "unknown" for record in records
        }
        resolved_scores = list(calibration_scores or [])
        if len(resolved_scores) != len(records):
            distances = []
            for index in range(len(records)):
                neighbor_matrix = np.delete(train_matrix, index, axis=0)
                distances.append(
                    self._nearest_neighbor_distance(
                        train_matrix[index],
                        neighbor_matrix if len(neighbor_matrix) else train_matrix[index : index + 1],
                        top_k=self.top_k,
                    )
                )
            resolved_scores = distances
        self.calibration_scores = sorted(float(score) for score in resolved_scores)
        return self

    def assess(
        self,
        request: PredictSurveyRequest,
        *,
        model_uncertainty: float = 0.0,
    ) -> OodAssessment:
        if not self.train_embeddings:
            return OodAssessment(
                score=1.0,
                ood_flag=True,
                notes=["Support detector is not fitted."],
                support_tier="low_support",
                uncertainty_percentile=1.0,
                calibration_bucket="high",
                distance_to_training_support=1.0,
            )
        request_embedding = self._embedder().embed_texts([self._text_for_request(request)])[0]
        train_matrix = np.asarray(self.train_embeddings, dtype=np.float32)
        distance = self._nearest_neighbor_distance(
            request_embedding,
            train_matrix,
            top_k=self.top_k,
        )
        notes: list[str] = []
        score = (0.6 * distance) + (0.25 * float(model_uncertainty))

        population_signature = self._request_population_signature(request)
        if population_signature not in self.population_signatures:
            score += 0.08
            notes.append("Population signature is novel relative to training support.")

        metadata = request.context.market_metadata
        survey_family = str(metadata.get("survey_family") or "runtime_request")
        if survey_family not in self.survey_families:
            score += 0.06
            notes.append("Survey family is novel relative to training support.")

        country = request.population_struct.region or "unknown"
        if country not in self.countries:
            score += 0.05
            notes.append("Country is novel relative to training support.")

        source_language = str(metadata.get("source_language") or "unknown")
        if source_language not in self.languages:
            score += 0.05
            notes.append("Source language is novel relative to training support.")

        if request.context.channel is None and request.context.price is None:
            score += 0.02
            notes.append("Context is sparse; risk score increased.")
        score = float(min(1.0, max(0.0, score)))

        calibration_array = np.asarray(self.calibration_scores or [score], dtype=np.float32)
        percentile = float(
            np.searchsorted(calibration_array, score, side="right") / len(calibration_array)
        )
        if percentile >= self.low_support_quantile:
            support_tier = "low_support"
            calibration_bucket = "high"
        elif percentile >= self.medium_support_quantile:
            support_tier = "medium_support"
            calibration_bucket = "medium"
        else:
            support_tier = "high_support"
            calibration_bucket = "low"

        if not notes:
            notes.append("Risk score computed from support distance and novelty features.")
        return OodAssessment(
            score=score,
            ood_flag=percentile >= self.low_support_quantile,
            notes=notes,
            support_tier=support_tier,
            uncertainty_percentile=float(min(1.0, percentile)),
            calibration_bucket=calibration_bucket,
            distance_to_training_support=distance,
        )

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> SupportScoreOodDetector:
        return joblib.load(path)
