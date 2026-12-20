from __future__ import annotations

import argparse

from spbce.data.datasets import load_survey_records
from spbce.features.survey_features import build_option_rows
from spbce.survey_prior.embedding_catboost import build_text_embedder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--text-embedder-backend",
        choices=["hashing", "transformers"],
        default="hashing",
    )
    parser.add_argument("--text-embedder-model-name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--hashing-n-features", type=int, default=128)
    parser.add_argument("--embedding-cache-dir", required=True)
    args = parser.parse_args()

    records = load_survey_records(args.input)
    frame = build_option_rows(records)
    texts = sorted(set(frame["encoder_text"].astype(str).tolist()))
    embedder = build_text_embedder(
        text_embedder_backend=args.text_embedder_backend,
        text_embedder_model_name=args.text_embedder_model_name,
        hashing_n_features=args.hashing_n_features,
        cache_dir=args.embedding_cache_dir,
    )
    embedder.embed_texts(texts)
    print(f"Precomputed {len(texts)} unique encoder texts into {args.embedding_cache_dir}")


if __name__ == "__main__":
    main()
