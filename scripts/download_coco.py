from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.data.dataset_paths import ensure_dataset_layout, write_dataset_info


COCO_VAL_URLS = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
    return destination


def extract_zip(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument(
        "--include-train",
        action="store_true",
        help="Also download train2017. By default this script only downloads val2017 for evaluation.",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    raw_dir = Path(args.raw_dir).expanduser().resolve() if args.raw_dir else root / "raw"
    ensure_dataset_layout("coco", root)
    urls = dict(COCO_VAL_URLS)
    if args.include_train:
        urls["train2017.zip"] = "http://images.cocodataset.org/zips/train2017.zip"
    for filename, url in urls.items():
        archive_path = raw_dir / filename
        if not archive_path.exists():
            download_file(url, archive_path)
        extract_zip(archive_path, raw_dir)

    (root / "images").mkdir(parents=True, exist_ok=True)
    folder_names = ["val2017"]
    if args.include_train:
        folder_names.insert(0, "train2017")
    for folder_name in folder_names:
        source = raw_dir / folder_name
        target = root / "images" / folder_name
        if source.exists() and not target.exists():
            shutil.move(str(source), str(target))
    annotations_source = raw_dir / "annotations"
    annotations_target = root / "annotations"
    if annotations_source.exists():
        annotations_target.mkdir(parents=True, exist_ok=True)
        for item in annotations_source.iterdir():
            target = annotations_target / item.name
            if not target.exists():
                shutil.move(str(item), str(target))

    info_path = write_dataset_info(
        "coco",
        root,
        extra={
            "source_urls": urls,
            "raw_dir": str(raw_dir),
            "download_mode": "trainval" if args.include_train else "val-only",
        },
    )
    print(f"COCO ready: {info_path}")


if __name__ == "__main__":
    main()
