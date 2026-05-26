from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.models.detectors import supported_detectors, warmup_detector_weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--model", nargs="+", default=["all"])
    args = parser.parse_args()

    requested = supported_detectors() if "all" in {item.lower() for item in args.model} else [item.lower() for item in args.model]
    cache_root = Path(args.root).expanduser().resolve()
    for model_name in requested:
        warmup_detector_weights(model_name, cache_root)
        print(f"Detector cached: {model_name}")


if __name__ == "__main__":
    main()
