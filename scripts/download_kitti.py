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


KITTI_URLS = {
    "data_object_image_2.zip": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip",
    "data_object_label_2.zip": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip",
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


def generate_split_files(root: Path) -> None:
    label_dir = root / "labels" / "training" / "label_2"
    image_ids = sorted(path.stem for path in label_dir.glob("*.txt"))
    split_index = int(len(image_ids) * 0.8)
    train_ids = image_ids[:split_index]
    val_ids = image_ids[split_index:]
    imagesets = root / "ImageSets"
    imagesets.mkdir(parents=True, exist_ok=True)
    (imagesets / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (imagesets / "val.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--raw-dir", default=None)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    raw_dir = Path(args.raw_dir).expanduser().resolve() if args.raw_dir else root / "raw"
    ensure_dataset_layout("kitti", root)
    for filename, url in KITTI_URLS.items():
        archive_path = raw_dir / filename
        if not archive_path.exists():
            download_file(url, archive_path)
        extract_zip(archive_path, raw_dir)

    source_image_dir = raw_dir / "training" / "image_2"
    source_label_dir = raw_dir / "training" / "label_2"
    target_image_dir = root / "images" / "training" / "image_2"
    target_label_dir = root / "labels" / "training" / "label_2"
    target_image_dir.mkdir(parents=True, exist_ok=True)
    target_label_dir.mkdir(parents=True, exist_ok=True)
    for item in source_image_dir.glob("*"):
        destination = target_image_dir / item.name
        if not destination.exists():
            shutil.copy2(item, destination)
    for item in source_label_dir.glob("*"):
        destination = target_label_dir / item.name
        if not destination.exists():
            shutil.copy2(item, destination)
    generate_split_files(root)
    info_path = write_dataset_info("kitti", root, extra={"source_urls": KITTI_URLS, "raw_dir": str(raw_dir)})
    print(f"KITTI ready: {info_path}")


if __name__ == "__main__":
    main()
