from __future__ import annotations

import argparse
from pathlib import Path

from spbce.packs import load_pack_config, select_best_pack_model
from spbce.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-summary", default=None)
    args = parser.parse_args()

    pack = load_pack_config(args.config)
    benchmark_summary_path = (
        Path(args.benchmark_summary)
        if args.benchmark_summary is not None
        else Path(pack.outputs.benchmark_summary_json)
    )
    payload = select_best_pack_model(
        pack,
        read_json(benchmark_summary_path),
        Path.cwd(),
    )
    print(payload)


if __name__ == "__main__":
    main()
