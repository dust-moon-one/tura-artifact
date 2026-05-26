from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tura.data.dataset_paths import ensure_dataset_layout, write_dataset_info


VOC_TEST_URLS = {
    "VOCtest_06-Nov-2007.tar": "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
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


def extract_tar(archive_path: Path, destination: Path) -> None:
    with tarfile.open(archive_path, "r") as archive:
        archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument(
        "--include-trainval",
        action="store_true",
        help="Also download VOC2007/VOC2012 trainval archives. By default this script only downloads VOC2007 test.",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    raw_dir = Path(args.raw_dir).expanduser().resolve() if args.raw_dir else root / "raw"
    ensure_dataset_layout("voc", root)
    urls = dict(VOC_TEST_URLS)
    if args.include_trainval:
        urls.update(
            {
                "VOCtrainval_06-Nov-2007.tar": "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
                "VOCtrainval_11-May-2012.tar": "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
            }
        )
    for filename, url in urls.items():
        archive_path = raw_dir / filename
        if not archive_path.exists():
            download_file(url, archive_path)
        extract_tar(archive_path, root)
    info_path = write_dataset_info(
        "voc",
        root,
        extra={"source_urls": urls, "raw_dir": str(raw_dir), "download_mode": "test-only" if not args.include_trainval else "trainval+test"},
    )
    print(f"VOC ready: {info_path}")


if __name__ == "__main__":
    main()
