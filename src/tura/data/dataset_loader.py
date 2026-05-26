from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from tura.data.dataset_paths import resolve_path
from tura.data.preprocess import load_image_tensor


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass(slots=True)
class ImageSample:
    dataset: str
    split: str
    image_path: Path


def infer_image_root(dataset_name: str, dataset_root: str | Path, split: str) -> Path:
    root = resolve_path(dataset_root)
    dataset_key = dataset_name.lower()
    if dataset_key == "coco":
        return root / "images" / split
    if dataset_key == "voc":
        year = "VOC2012" if "2012" in split else "VOC2007"
        return root / "VOCdevkit" / year / "JPEGImages"
    if dataset_key == "kitti":
        if split in {"train", "val"}:
            return root / "images" / "training" / "image_2"
        return root / "images" / split / "image_2"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def resolve_split_image_paths(dataset_name: str, image_root: Path, dataset_root: Path, split: str) -> list[Path]:
    dataset_key = dataset_name.lower()
    if dataset_key == "voc" and "_" in split:
        year, subset = split.split("_", 1)
        year_dir = "VOC2012" if "2012" in year else "VOC2007"
        split_file = dataset_root / "VOCdevkit" / year_dir / "ImageSets" / "Main" / f"{subset}.txt"
        image_ids = [line.strip().split()[0] for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [image_root / f"{image_id}.jpg" for image_id in image_ids]
    if dataset_key == "kitti" and split in {"train", "val"}:
        split_file = dataset_root / "ImageSets" / f"{split}.txt"
        image_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [image_root / f"{image_id}.png" for image_id in image_ids]
    return sorted(image_root.iterdir())


def iter_image_samples(
    dataset_name: str,
    dataset_root: str | Path,
    split: str,
    limit: int | None = None,
) -> Iterator[ImageSample]:
    dataset_root_path = resolve_path(dataset_root)
    image_root = infer_image_root(dataset_name, dataset_root_path, split)
    image_paths = resolve_split_image_paths(dataset_name, image_root, dataset_root_path, split)
    count = 0
    for image_path in image_paths:
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        yield ImageSample(dataset=dataset_name.lower(), split=split, image_path=image_path)
        count += 1
        if limit is not None and count >= limit:
            break


def load_sample_tensor(
    sample: ImageSample,
    min_size: int = 800,
    max_size: int = 1333,
    device=None,
):
    return load_image_tensor(sample.image_path, min_size=min_size, max_size=max_size, device=device)
