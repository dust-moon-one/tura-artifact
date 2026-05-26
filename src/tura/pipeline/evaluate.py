from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from tura.pipeline.export_results import save_json


def aggregate_metric_rows(rows: list[dict[str, Any]], output_path: str | Path | None = None) -> dict[str, Any]:
    if not rows:
        summary = {"count": 0}
        if output_path is not None:
            save_json(output_path, summary)
        return summary
    summary = {
        "count": len(rows),
        "mean_relation_divergence": mean(row.get("relation_divergence", 0.0) for row in rows),
        "mean_graph_edit_distance": mean(row.get("graph_edit_distance", 0.0) for row in rows),
        "mean_u_rasr": mean(row.get("u_rasr", 0.0) for row in rows),
        "mean_ris_clean": mean(row.get("ris_clean", 0.0) for row in rows),
        "mean_ris_adv": mean(row.get("ris_adv", 0.0) for row in rows),
        "mean_ris_drop": mean(row.get("ris_drop", 0.0) for row in rows),
        "mean_target_predicate_hit_rate": mean(row.get("target_predicate_hit_rate", 0.0) for row in rows),
        "mean_targeted_graph_rewrite_success": mean(row.get("targeted_graph_rewrite_success", 0.0) for row in rows),
        "mean_top1_predicate_accuracy": mean(row.get("top1_predicate_accuracy", 0.0) for row in rows),
        "mean_non_target_preservation_rate": mean(row.get("non_target_preservation_rate", 0.0) for row in rows),
        "mean_adv_objects": mean(row.get("adv_objects", 0.0) for row in rows),
        "mean_extra_objects": mean(row.get("extra_objects", 0.0) for row in rows),
        "mean_missing_objects": mean(row.get("missing_objects", 0.0) for row in rows),
        "mean_class_agreement": mean(row.get("class_agreement", 0.0) for row in rows),
        "mean_box_iou_consistency": mean(row.get("box_iou_consistency", 0.0) for row in rows),
        "mean_confidence_retention": mean(row.get("confidence_retention", 0.0) for row in rows),
        "mean_lpips": mean(row.get("lpips", 0.0) for row in rows),
        "mean_linf": mean(row.get("linf", 0.0) for row in rows),
        "mean_visual_inspection_required": mean(
            1.0 if row.get("visual_inspection_required", False) else 0.0 for row in rows
        ),
    }
    if output_path is not None:
        save_json(output_path, summary)
    return summary


def aggregate_metrics(metrics_dir: str | Path, output_path: str | Path | None = None) -> dict[str, Any]:
    metrics_root = Path(metrics_dir).expanduser().resolve()
    metric_files = sorted(metrics_root.glob("*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in metric_files]
    return aggregate_metric_rows(rows, output_path)
