from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.pipeline.run_attack import run_attack_from_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            str(ROOT / "configs" / "coco_fasterrcnn_min1000.yaml"),
            str(ROOT / "configs" / "voc_fasterrcnn.yaml"),
            str(ROOT / "configs" / "kitti_fasterrcnn.yaml"),
        ],
    )
    parser.add_argument(
        "--attack-configs",
        nargs="+",
        default=[str(ROOT / "configs" / "tura_u.yaml"), str(ROOT / "configs" / "tura_t.yaml")],
    )
    args = parser.parse_args()
    for dataset_config in args.configs:
        for attack_config in args.attack_configs:
            print(f"Running {dataset_config} with {attack_config}")
            print(run_attack_from_paths(dataset_config, attack_override_path=attack_config))


if __name__ == "__main__":
    main()

