from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any


def _load_pycocotools():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError(
            "pycocotools is required for strict COCO mAP export. "
            "Install it in the experiment environment with `pip install pycocotools`."
        ) from exc
    return COCO, COCOeval


def _image_id_to_int(image_id: str | int) -> int | None:
    try:
        return int(str(image_id))
    except ValueError:
        return None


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


def prediction_to_coco_detections(
    image_id: int,
    prediction: dict[str, Any],
    original_size: list[int] | None = None,
    tensor_size: list[int] | None = None,
) -> list[dict[str, Any]]:
    boxes = prediction.get("boxes", [])
    labels = prediction.get("labels", [])
    scores = prediction.get("scores", [])
    detections: list[dict[str, Any]] = []
    for box, label, score in zip(boxes, labels, scores):
        category_id = int(label)
        if category_id <= 0:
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


def collect_run_coco_detections(source: str | Path) -> tuple[list[int], list[dict[str, Any]], list[dict[str, Any]]]:
    image_ids: list[int] = []
    clean_detections: list[dict[str, Any]] = []
    adv_detections: list[dict[str, Any]] = []
    for payload in _iter_relation_payloads(source):
        image_id = _image_id_to_int(payload.get("image_id"))
        if image_id is None:
            continue
        image_ids.append(image_id)
        original_size = payload.get("original_size")
        tensor_size = payload.get("tensor_size")
        clean_prediction = payload.get("clean_eval_prediction") or payload.get("clean_prediction", {})
        adv_prediction = payload.get("adv_eval_prediction") or payload.get("adv_prediction", {})
        clean_detections.extend(
            prediction_to_coco_detections(image_id, clean_prediction, original_size=original_size, tensor_size=tensor_size)
        )
        adv_detections.extend(
            prediction_to_coco_detections(image_id, adv_prediction, original_size=original_size, tensor_size=tensor_size)
        )
    return sorted(set(image_ids)), clean_detections, adv_detections


def evaluate_coco_bbox_map(
    annotation_path: str | Path,
    image_ids: list[int],
    detections: list[dict[str, Any]],
) -> dict[str, float]:
    if not image_ids:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
    if not detections:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
    COCO, COCOeval = _load_pycocotools()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(Path(annotation_path).expanduser().resolve()))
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


def compute_run_coco_map(source: str | Path, annotation_path: str | Path) -> dict[str, float]:
    image_ids, clean_detections, adv_detections = collect_run_coco_detections(source)
    clean = evaluate_coco_bbox_map(annotation_path, image_ids, clean_detections)
    adv = evaluate_coco_bbox_map(annotation_path, image_ids, adv_detections)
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
