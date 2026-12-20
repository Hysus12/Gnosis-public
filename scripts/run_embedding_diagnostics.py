from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from spbce.data.datasets import load_survey_records
from spbce.features.survey_features import build_option_rows
from spbce.survey_prior.embedding_catboost import build_text_embedder
from spbce.utils.io import read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--text-embedder-backend",
        choices=["hashing", "transformers"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    split_manifest = read_json(args.split)
    train_ids = set(split_manifest["resolved_record_ids"]["train"])
    test_ids = set(split_manifest["resolved_record_ids"]["test"])
    train_records = [record for record in records if record.record_id in train_ids]
    test_records = [record for record in records if record.record_id in test_ids]

    train_frame = build_option_rows(train_records).drop_duplicates("record_id")
    test_frame = build_option_rows(test_records).drop_duplicates("record_id")
    embedder = build_text_embedder(
        text_embedder_backend=args.text_embedder_backend,
        text_embedder_model_name=args.text_embedder_model_name,
        hashing_n_features=args.hashing_n_features,
    )
    train_embeddings = embedder.embed_texts(train_frame["encoder_text"].astype(str).tolist())
    test_embeddings = embedder.embed_texts(test_frame["encoder_text"].astype(str).tolist())
    similarity = cosine_similarity(test_embeddings, train_embeddings)

    sanity_hits = 0
    diagnostics: list[dict[str, object]] = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for test_index, test_row in test_frame.reset_index(drop=True).iterrows():
        neighbor_index = int(np.argmax(similarity[test_index]))
        neighbor_row = train_frame.reset_index(drop=True).iloc[neighbor_index]
        true_family = str(test_row["question_family"])
        neighbor_family = str(neighbor_row["question_family"])
        if true_family == neighbor_family:
            sanity_hits += 1
        confusion[true_family][neighbor_family] += 1
        diagnostics.append(
            {
                "record_id": str(test_row["record_id"]),
                "true_question_family": true_family,
                "neighbor_question_family": neighbor_family,
                "neighbor_survey_family": str(neighbor_row["survey_family"]),
                "neighbor_country": str(neighbor_row["country"]),
                "cosine_similarity": float(similarity[test_index, neighbor_index]),
            }
        )

    payload = {
        "split": split_manifest["strategy"],
        "retrieval_family_match_rate": float(sanity_hits / max(1, len(test_frame))),
        "nearest_neighbors": diagnostics,
        "construct_confusion": {
            source: dict(sorted(targets.items())) for source, targets in sorted(confusion.items())
        },
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
