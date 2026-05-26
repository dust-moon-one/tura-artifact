from __future__ import annotations

import contextlib
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image

from tura.metrics.coco_map import compute_run_coco_map


COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table",
    "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "N/A", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


COCO_CATEGORY_NAME_TO_ID = {
    name: category_id
    for category_id, name in enumerate(COCO_INSTANCE_CATEGORY_NAMES)
    if name != "N/A"
}
COCO_CATEGORIES = [
    {"id": category_id, "name": name}
    for category_id, name in enumerate(COCO_INSTANCE_CATEGORY_NAMES)
    if category_id > 0 and name != "N/A"
]

VOC_TO_COCO_NAME = {
    "aeroplane": "airplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "diningtable": "dining table",
    "dog": "dog",
    "horse": "horse",
    "motorbike": "motorcycle",
    "person": "person",
    "pottedplant": "potted plant",
    "sheep": "sheep",
    "sofa": "couch",
    "train": "train",
    "tvmonitor": "tv",
}
KITTI_TO_COCO_NAME = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Pedestrian": "person",
    "Person_sitting": "person",
    "Cyclist": "bicycle",
    "Tram": "train",
}


def _load_pycocotools():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError(
            "pycocotools is required for detection mAP export. "
            "Install it in the experiment environment with `pip install pycocotools`."
        ) from exc
    return COCO, COCOeval


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _scale_xyxy_box(
    box: list[float],
    original_size: list[int] | None = None,
    tensor_size: list[int] | None = None,
) -> list[float]:
    if not original_size or not tensor_size:
        return [float(value) for value in box]
    original_width, original_height = [float(value) for value in original_size]
    tensor_width, tensor_height = [float(value) for value in tensor_size]
    if tensor_width <= 0.0 or tensor_height <= 0.0:
        return [float(value) for value in box]
    x_scale = original_width / tensor_width
    y_scale = original_height / tensor_height
    x0, y0, x1, y1 = [float(value) for value in box]
    return [x0 * x_scale, y0 * y_scale, x1 * x_scale, y1 * y_scale]


def _xyxy_to_xywh(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = [float(value) for value in box]
    return [x0, y0, max(x1 - x0, 0.0), max(y1 - y0, 0.0)]


def _iter_relation_payloads(source: str | Path):
    path = Path(source).expanduser().resolve()
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "images" in payload:
            for image_id, item in payload.get("images", {}).items():
                relations = item.get("relations", {})
                if "image_id" not in relations:
                    relations = {"image_id": image_id, **relations}
                yield relations
        else:
            yield payload
        return
    for item_path in sorted(path.glob("*.json")):
        yield json.loads(item_path.read_text(encoding="utf-8"))


def _coco_category_id(name: str) -> int | None:
    return COCO_CATEGORY_NAME_TO_ID.get(name)


def _voc_split(dataset_root: Path, split: str) -> tuple[Path, Path, list[str]]:
    if "_" in split:
        year, subset = split.split("_", 1)
    else:
        year, subset = "VOC2007", split
    year_dir = "VOC2012" if "2012" in year else "VOC2007"
    voc_root = dataset_root / "VOCdevkit" / year_dir
    split_file = voc_root / "ImageSets" / "Main" / f"{subset}.txt"
    image_ids = [
        line.strip().split()[0]
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return voc_root, voc_root / "Annotations", image_ids


def build_voc_coco_gt(dataset_root: str | Path, split: str) -> tuple[dict[str, Any], dict[str, int]]:
    root = Path(dataset_root).expanduser().resolve()
    voc_root, annotation_root, image_stems = _voc_split(root, split)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_id_map: dict[str, int] = {}
    annotation_id = 1
    for numeric_id, image_stem in enumerate(image_stems, start=1):
        annotation_path = annotation_root / f"{image_stem}.xml"
        if not annotation_path.exists():
            continue
        tree = ET.parse(annotation_path)
        root_element = tree.getroot()
        size = root_element.find("size")
        width = int(_safe_float(size.findtext("width") if size is not None else 0))
        height = int(_safe_float(size.findtext("height") if size is not None else 0))
        image_id_map[image_stem] = numeric_id
        images.append(
            {
                "id": numeric_id,
                "file_name": str((voc_root / "JPEGImages" / f"{image_stem}.jpg").name),
                "width": width,
                "height": height,
            }
        )
        for obj in root_element.findall("object"):
            if obj.findtext("difficult", default="0") == "1":
                continue
            voc_name = obj.findtext("name", default="").strip()
            coco_name = VOC_TO_COCO_NAME.get(voc_name)
            category_id = _coco_category_id(coco_name) if coco_name else None
            bndbox = obj.find("bndbox")
            if category_id is None or bndbox is None:
                continue
            xmin = _safe_float(bndbox.findtext("xmin")) - 1.0
            ymin = _safe_float(bndbox.findtext("ymin")) - 1.0
            xmax = _safe_float(bndbox.findtext("xmax")) - 1.0
            ymax = _safe_float(bndbox.findtext("ymax")) - 1.0
            bbox = [max(xmin, 0.0), max(ymin, 0.0), max(xmax - xmin, 0.0), max(ymax - ymin, 0.0)]
            if bbox[2] <= 0.0 or bbox[3] <= 0.0:
                continue
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": numeric_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
    return _build_coco_dataset(images, annotations), image_id_map


def _kitti_split(dataset_root: Path, split: str) -> list[str]:
    split_file = dataset_root / "ImageSets" / f"{split}.txt"
    return [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def _image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except FileNotFoundError:
        return 0, 0


def build_kitti_coco_gt(dataset_root: str | Path, split: str) -> tuple[dict[str, Any], dict[str, int]]:
    root = Path(dataset_root).expanduser().resolve()
    image_root = root / "images" / "training" / "image_2"
    label_root = root / "labels" / "training" / "label_2"
    image_stems = _kitti_split(root, split)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_id_map: dict[str, int] = {}
    annotation_id = 1
    for numeric_id, image_stem in enumerate(image_stems, start=1):
        image_path = image_root / f"{image_stem}.png"
        width, height = _image_size(image_path)
        image_id_map[image_stem] = numeric_id
        images.append(
            {
                "id": numeric_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )
        label_path = label_root / f"{image_stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 8:
                continue
            coco_name = KITTI_TO_COCO_NAME.get(parts[0])
            category_id = _coco_category_id(coco_name) if coco_name else None
            if category_id is None:
                continue
            x0, y0, x1, y1 = [_safe_float(value) for value in parts[4:8]]
            bbox = [x0, y0, max(x1 - x0, 0.0), max(y1 - y0, 0.0)]
            if bbox[2] <= 0.0 or bbox[3] <= 0.0:
                continue
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": numeric_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
    return _build_coco_dataset(images, annotations), image_id_map


def _build_coco_dataset(images: list[dict[str, Any]], annotations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": COCO_CATEGORIES,
    }


def collect_dataset_detections(
    source: str | Path,
    image_id_map: dict[str, int],
) -> tuple[list[int], list[dict[str, Any]], list[dict[str, Any]]]:
    image_ids: list[int] = []
    clean_detections: list[dict[str, Any]] = []
    adv_detections: list[dict[str, Any]] = []
    valid_categories = {category["id"] for category in COCO_CATEGORIES}
    for payload in _iter_relation_payloads(source):
        image_stem = str(payload.get("image_id", ""))
        image_id = image_id_map.get(image_stem)
        if image_id is None:
            continue
        image_ids.append(image_id)
        original_size = payload.get("original_size")
        tensor_size = payload.get("tensor_size")
        clean_prediction = payload.get("clean_eval_prediction") or payload.get("clean_prediction", {})
        adv_prediction = payload.get("adv_eval_prediction") or payload.get("adv_prediction", {})
        clean_detections.extend(
            _prediction_to_detections(
                image_id,
                clean_prediction,
                valid_categories,
                original_size=original_size,
                tensor_size=tensor_size,
            )
        )
        adv_detections.extend(
            _prediction_to_detections(
                image_id,
                adv_prediction,
                valid_categories,
                original_size=original_size,
                tensor_size=tensor_size,
            )
        )
    return sorted(set(image_ids)), clean_detections, adv_detections


def _prediction_to_detections(
    image_id: int,
    prediction: dict[str, Any],
    valid_categories: set[int],
    original_size: list[int] | None = None,
    tensor_size: list[int] | None = None,
) -> list[dict[str, Any]]:
    boxes = prediction.get("boxes", [])
    labels = prediction.get("labels", [])
    scores = prediction.get("scores", [])
    detections: list[dict[str, Any]] = []
    for box, label, score in zip(boxes, labels, scores):
        category_id = int(label)
        if category_id not in valid_categories:
            continue
        xywh = _xyxy_to_xywh(_scale_xyxy_box(box, original_size=original_size, tensor_size=tensor_size))
        if xywh[2] <= 0.0 or xywh[3] <= 0.0:
            continue
        detections.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "bbox": xywh,
                "score": float(score),
            }
        )
    return detections


def evaluate_coco_style_bbox_map(
    coco_dataset: dict[str, Any],
    image_ids: list[int],
    detections: list[dict[str, Any]],
) -> dict[str, float]:
    if not image_ids or not detections:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
    COCO, COCOeval = _load_pycocotools()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = coco_dataset
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(detections)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {
        "AP": float(max(evaluator.stats[0], 0.0)),
        "AP50": float(max(evaluator.stats[1], 0.0)),
        "AP75": float(max(evaluator.stats[2], 0.0)),
    }


def compute_run_dataset_map(
    dataset_name: str,
    source: str | Path,
    dataset_root: str | Path,
    split: str,
) -> dict[str, float]:
    dataset_key = dataset_name.lower()
    root = Path(dataset_root).expanduser().resolve()
    if dataset_key == "coco":
        annotation_path = root / "annotations" / "instances_val2017.json"
        return compute_run_coco_map(source, annotation_path)
    if dataset_key == "voc":
        coco_dataset, image_id_map = build_voc_coco_gt(root, split)
    elif dataset_key == "kitti":
        coco_dataset, image_id_map = build_kitti_coco_gt(root, split)
    else:
        raise ValueError(f"Unsupported dataset for mAP export: {dataset_name}")
    image_ids, clean_detections, adv_detections = collect_dataset_detections(source, image_id_map)
    clean = evaluate_coco_style_bbox_map(coco_dataset, image_ids, clean_detections)
    adv = evaluate_coco_style_bbox_map(coco_dataset, image_ids, adv_detections)
    return {
        "map_image_count": float(len(image_ids)),
        "clean_AP": clean["AP"],
        "clean_AP50": clean["AP50"],
        "clean_AP75": clean["AP75"],
        "adv_AP": adv["AP"],
        "adv_AP50": adv["AP50"],
        "adv_AP75": adv["AP75"],
        "AP_drop": clean["AP"] - adv["AP"],
        "AP50_drop": clean["AP50"] - adv["AP50"],
        "AP75_drop": clean["AP75"] - adv["AP75"],
    }
