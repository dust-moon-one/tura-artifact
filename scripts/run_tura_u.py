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
    parser.add_argument("--config", required=True)
    parser.add_argument("--attack-config", default=str(ROOT / "configs" / "tura_u.yaml"))
    args = parser.parse_args()
    summary = run_attack_from_paths(args.config, attack_override_path=args.attack_config, attack_type="untargeted")
    print(summary)


if __name__ == "__main__":
    main()
