from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.pipeline.evaluate import aggregate_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    summary = aggregate_metrics(args.metrics_dir, args.output)
    print(summary)


if __name__ == "__main__":
    main()
