from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.pipeline.run_attack import load_yaml_config, run_attack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    config["dataset"]["limit"] = args.limit
    config["attack"]["steps"] = args.steps
    if args.output_root is not None:
        config["output_root"] = args.output_root
    summary = run_attack(config)
    print(summary)


if __name__ == "__main__":
    main()
