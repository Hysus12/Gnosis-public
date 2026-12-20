from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from spbce.data.datasets import load_survey_records
from spbce.features.survey_features import build_option_rows
from spbce.survey_prior.embedding_catboost import build_text_embedder


def _sample_coordinates(
    frame,
    embeddings: np.ndarray,
    *,
    max_points: int = 500,
) -> list[dict[str, object]]:
    if len(frame) == 0:
        return []
    indices = list(range(len(frame)))
    if len(indices) > max_points:
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(indices, size=max_points, replace=False).tolist())
    sampled_embeddings = embeddings[indices]
    coords = PCA(n_components=2, random_state=42).fit_transform(sampled_embeddings)
    sampled = frame.reset_index(drop=True).iloc[indices]
    output: list[dict[str, object]] = []
    for row, coord in zip(sampled.to_dict(orient="records"), coords, strict=True):
        output.append(
            {
                "record_id": row["record_id"],
                "question_family": row["question_family"],
                "survey_family": row["survey_family"],
                "source_language": row["source_language"],
                "x": float(coord[0]),
                "y": float(coord[1]),
            }
        )
    return output


def _top_k_purity(
    frame,
    similarity: np.ndarray,
    *,
    k: int,
) -> dict[str, float]:
    families = frame["question_family"].astype(str).tolist()
    survey_families = frame["survey_family"].astype(str).tolist()
    purity_by_family: dict[str, list[float]] = defaultdict(list)
    for index, family in enumerate(families):
        ranked = np.argsort(-similarity[index])
        neighbors = [
            neighbor
            for neighbor in ranked
            if neighbor != index and survey_families[neighbor] != survey_families[index]
        ][:k]
        if not neighbors:
            continue
        purity = sum(1 for neighbor in neighbors if families[neighbor] == family) / len(neighbors)
        purity_by_family[family].append(float(purity))
    return {
        family: float(sum(values) / len(values))
        for family, values in sorted(purity_by_family.items())
        if values
    }


def _prototype_metrics(frame, embeddings: np.ndarray) -> dict[str, dict[str, object]]:
    families = sorted(frame["question_family"].astype(str).unique().tolist())
    prototype_vectors = {}
    for family in families:
        mask = frame["question_family"].astype(str) == family
        prototype_vectors[family] = embeddings[mask.to_numpy()].mean(axis=0)
    family_names = list(prototype_vectors)
    prototype_matrix = np.asarray([prototype_vectors[family] for family in family_names], dtype=np.float32)
    proto_similarity = cosine_similarity(prototype_matrix, prototype_matrix)
    metrics: dict[str, dict[str, object]] = {}
    for family in family_names:
        mask = frame["question_family"].astype(str) == family
        family_embeddings = embeddings[mask.to_numpy()]
        prototype = prototype_vectors[family].reshape(1, -1)
        intra = cosine_similarity(family_embeddings, prototype).reshape(-1)
        family_index = family_names.index(family)
        negatives = np.delete(proto_similarity[family_index], family_index)
        negative_families = [name for name in family_names if name != family]
        nearest_negative_index = int(np.argmax(negatives)) if len(negatives) else 0
        nearest_negative_family = negative_families[nearest_negative_index] if negative_families else family
        survey_distribution = Counter(frame.loc[mask, "survey_family"].astype(str).tolist())
        language_distribution = Counter(frame.loc[mask, "source_language"].astype(str).tolist())
        metrics[family] = {
            "record_count": int(mask.sum()),
            "within_family_mean_cosine": float(np.mean(intra)),
            "within_family_std_cosine": float(np.std(intra)),
            "nearest_negative_family": nearest_negative_family,
            "nearest_negative_similarity": float(np.max(negatives)) if len(negatives) else 0.0,
            "survey_family_counts": dict(sorted(survey_distribution.items())),
            "source_language_counts": dict(sorted(language_distribution.items())),
        }
    prototype_coords = PCA(n_components=2, random_state=42).fit_transform(prototype_matrix)
    for family, coords in zip(family_names, prototype_coords, strict=True):
        metrics[family]["prototype_x"] = float(coords[0])
        metrics[family]["prototype_y"] = float(coords[1])
    return metrics


def _nearest_neighbor_confusion(frame, similarity: np.ndarray) -> tuple[float, dict[str, dict[str, int]], list[dict[str, object]]]:
    families = frame["question_family"].astype(str).tolist()
    survey_families = frame["survey_family"].astype(str).tolist()
    records = frame.reset_index(drop=True).to_dict(orient="records")
    hits = 0
    total = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    hard_negatives: list[dict[str, object]] = []
    for index, family in enumerate(families):
        ranked = np.argsort(-similarity[index])
        neighbor = next(
            (
                candidate
                for candidate in ranked
                if candidate != index and survey_families[candidate] != survey_families[index]
            ),
            None,
        )
        if neighbor is None:
            continue
        total += 1
        neighbor_family = families[neighbor]
        confusion[family][neighbor_family] += 1
        if family == neighbor_family:
            hits += 1
        else:
            hard_negatives.append(
                {
                    "record_id": records[index]["record_id"],
                    "source_family": family,
                    "neighbor_family": neighbor_family,
                    "source_survey_family": survey_families[index],
                    "neighbor_survey_family": survey_families[neighbor],
                    "cosine_similarity": float(similarity[index, neighbor]),
                }
            )
    hard_negatives.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    return (
        float(hits / total) if total else 0.0,
        {source: dict(sorted(targets.items())) for source, targets in sorted(confusion.items())},
        hard_negatives,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Label and path in the form label=path/to/records.jsonl",
    )
    parser.add_argument("--retrieval-output", required=True)
    parser.add_argument("--prototype-output", required=True)
    parser.add_argument("--report-output", required=True)
    parser.add_argument(
        "--text-embedder-backend",
        choices=["hashing", "transformers"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    parser.add_argument("--embedding-cache-dir", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    embedder = build_text_embedder(
        text_embedder_backend=args.text_embedder_backend,
        text_embedder_model_name=args.text_embedder_model_name,
        hashing_n_features=args.hashing_n_features,
        cache_dir=args.embedding_cache_dir,
    )

    retrieval_payload: dict[str, object] = {"datasets": {}}
    prototype_payload: dict[str, object] = {"datasets": {}}
    report_lines = [
        "# Construct Confusion Report",
        "",
    ]
    for dataset_arg in args.dataset:
        label, _, path = dataset_arg.partition("=")
        records = load_survey_records(path)
        frame = build_option_rows(records).drop_duplicates("record_id").reset_index(drop=True)
        embeddings = embedder.embed_texts(frame["encoder_text"].astype(str).tolist())
        similarity = cosine_similarity(embeddings, embeddings)

        match_rate, confusion, hard_negatives = _nearest_neighbor_confusion(frame, similarity)
        retrieval_payload["datasets"][label] = {
            "record_count": int(len(frame)),
            "nearest_neighbor_construct_match_rate": match_rate,
            "top_k_retrieval_purity_by_question_family": _top_k_purity(
                frame,
                similarity,
                k=args.top_k,
            ),
            "cross_survey_construct_confusion": confusion,
            "hard_negatives": hard_negatives[:200],
            "sampled_pca_coordinates": _sample_coordinates(frame, embeddings),
        }
        prototype_payload["datasets"][label] = {
            "record_count": int(len(frame)),
            "prototype_metrics_by_question_family": _prototype_metrics(frame, embeddings),
        }

        report_lines.extend(
            [
                f"## {label}",
                "",
                f"- Records: `{len(frame)}`",
                f"- Cross-survey nearest-neighbor construct match rate: `{match_rate:.3f}`",
                f"- Top recurring hard negatives: `{[(item['source_family'], item['neighbor_family']) for item in hard_negatives[:10]]}`",
                "",
            ]
        )

    retrieval_path = Path(args.retrieval_output)
    retrieval_path.parent.mkdir(parents=True, exist_ok=True)
    retrieval_path.write_text(json.dumps(retrieval_payload, indent=2), encoding="utf-8")

    prototype_path = Path(args.prototype_output)
    prototype_path.parent.mkdir(parents=True, exist_ok=True)
    prototype_path.write_text(json.dumps(prototype_payload, indent=2), encoding="utf-8")

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
