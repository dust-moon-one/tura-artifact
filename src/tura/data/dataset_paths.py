from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


DATASET_LAYOUTS: dict[str, dict[str, list[str]]] = {
    "coco": {
        "dirs": ["images/val2017", "annotations"],
        "files": [
            "annotations/instances_val2017.json",
        ],
    },
    "voc": {
        "dirs": [
            "VOCdevkit",
            "VOCdevkit/VOC2007",
            "VOCdevkit/VOC2007/Annotations",
            "VOCdevkit/VOC2007/JPEGImages",
            "VOCdevkit/VOC2007/ImageSets/Main",
        ],
        "files": ["VOCdevkit/VOC2007/ImageSets/Main/test.txt"],
    },
    "kitti": {
        "dirs": ["images/training/image_2", "labels/training/label_2", "ImageSets"],
        "files": ["ImageSets/train.txt", "ImageSets/val.txt"],
    },
}


OUTPUT_LAYOUT = [
    "tables",
]


def resolve_path(path_like: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.fspath(path_like))).expanduser().resolve()


def ensure_directory(path_like: str | os.PathLike[str]) -> Path:
    path = resolve_path(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dataset_layout(dataset_name: str, root: str | os.PathLike[str]) -> dict[str, Any]:
    dataset_key = dataset_name.lower()
    if dataset_key not in DATASET_LAYOUTS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    root_path = ensure_directory(root)
    layout = DATASET_LAYOUTS[dataset_key]
    for rel_dir in layout["dirs"]:
        (root_path / rel_dir).mkdir(parents=True, exist_ok=True)
    return {
        "dataset": dataset_key,
        "root": str(root_path),
        "required_dirs": layout["dirs"],
        "required_files": layout["files"],
    }


def verify_dataset_layout(dataset_name: str, root: str | os.PathLike[str]) -> dict[str, list[str]]:
    dataset_key = dataset_name.lower()
    root_path = resolve_path(root)
    layout = DATASET_LAYOUTS[dataset_key]
    missing_dirs = [rel for rel in layout["dirs"] if not (root_path / rel).exists()]
    missing_files = [rel for rel in layout["files"] if not (root_path / rel).exists()]
    return {"missing_dirs": missing_dirs, "missing_files": missing_files}


def write_dataset_info(
    dataset_name: str,
    root: str | os.PathLike[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    info = ensure_dataset_layout(dataset_name, root)
    info.update(extra or {})
    info["verification"] = verify_dataset_layout(dataset_name, root)
    output_path = resolve_path(root) / "dataset_info.json"
    output_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return output_path


def ensure_output_layout(root: str | os.PathLike[str]) -> dict[str, Path]:
    base_dir = ensure_directory(root)
    paths = {item: ensure_directory(base_dir / item) for item in OUTPUT_LAYOUT}
    paths["root"] = base_dir
    return paths

