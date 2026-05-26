from __future__ import annotations

from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou


def compute_object_metrics(clean_prediction, adv_prediction) -> dict[str, Any]:
    clean_count = int(clean_prediction.labels.numel())
    adv_count = int(adv_prediction.labels.numel())
    if clean_count == 0 or adv_count == 0:
        return {
            "clean_objects": clean_count,
            "adv_objects": adv_count,
            "matched_objects": 0,
            "missing_objects": clean_count,
            "extra_objects": adv_count,
            "class_agreement": 0.0,
            "box_iou_consistency": 0.0,
            "confidence_retention": 0.0,
        }

    iou_matrix = box_iou(clean_prediction.boxes, adv_prediction.boxes)
    label_cost = (clean_prediction.labels[:, None] != adv_prediction.labels[None, :]).to(dtype=iou_matrix.dtype)
    score_cost = (clean_prediction.scores[:, None] - adv_prediction.scores[None, :]).abs()
    total_cost = (1.0 - iou_matrix) + 0.5 * label_cost + 0.25 * score_cost
    clean_indices_np, adv_indices_np = linear_sum_assignment(total_cost.detach().cpu().numpy())
    if len(clean_indices_np) == 0:
        return {
            "clean_objects": clean_count,
            "adv_objects": adv_count,
            "matched_objects": 0,
            "missing_objects": clean_count,
            "extra_objects": adv_count,
            "class_agreement": 0.0,
            "box_iou_consistency": 0.0,
            "confidence_retention": 0.0,
        }

    clean_indices = torch.tensor(clean_indices_np, device=clean_prediction.labels.device, dtype=torch.long)
    adv_indices = torch.tensor(adv_indices_np, device=adv_prediction.labels.device, dtype=torch.long)
    matched_iou = iou_matrix[clean_indices, adv_indices]
    class_agreement = float(
        (clean_prediction.labels[clean_indices] == adv_prediction.labels[adv_indices]).float().mean().item()
    )
    box_iou_consistency = float(matched_iou.mean().item()) if matched_iou.numel() else 0.0
    clean_scores = clean_prediction.scores[clean_indices]
    adv_scores = adv_prediction.scores[adv_indices]
    confidence_retention = float((adv_scores / clean_scores.clamp_min(1e-6)).mean().item())
    return {
        "clean_objects": clean_count,
        "adv_objects": adv_count,
        "matched_objects": int(len(clean_indices_np)),
        "missing_objects": max(clean_count - len(clean_indices_np), 0),
        "extra_objects": max(adv_count - len(adv_indices_np), 0),
        "class_agreement": class_agreement,
        "box_iou_consistency": box_iou_consistency,
        "confidence_retention": confidence_retention,
    }
