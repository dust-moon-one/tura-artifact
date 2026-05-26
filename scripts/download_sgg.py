from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.models.sgg_oracle import download_sgtr_assets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint-url", default=None)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--checkpoint-name", default="sgtr_vg_new.pth")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    download_sgtr_assets(root, checkpoint_url=args.checkpoint_url, repo_id=args.repo_id, checkpoint_filename=args.checkpoint_name)
    checkpoint_path = root / args.checkpoint_name
    if not checkpoint_path.exists():
        print(f"VG statistics downloaded to {root}, but checkpoint is still missing: {checkpoint_path}")
        print("Provide --checkpoint-url or --repo-id, or copy the SGTR checkpoint manually.")
        return
    print(f"SGG assets ready: {root}")


if __name__ == "__main__":
    main()
