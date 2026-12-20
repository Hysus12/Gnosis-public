from __future__ import annotations

import argparse
from pathlib import Path

from spbce.packs import load_pack_config, train_pack_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    pack = load_pack_config(args.config)
    payload = train_pack_split(
        pack,
        args.split,
        Path.cwd(),
        force_retrain=args.force_retrain,
    )
    print(payload)


if __name__ == "__main__":
    main()
