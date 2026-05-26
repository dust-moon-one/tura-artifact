from __future__ import annotations

from typing import Any


def relation_signature(relations: list[dict]) -> set[tuple[int, int, str]]:
    return {(item["subject_idx"], item["object_idx"], item["predicate"]) for item in relations}


def compute_untargeted_relation_metrics(clean_relations: list[dict], adv_relations: list[dict]) -> dict[str, Any]:
    clean_sig = relation_signature(clean_relations)
    adv_sig = relation_signature(adv_relations)
    union = clean_sig | adv_sig
    intersection = clean_sig & adv_sig
    graph_edit_distance = len(union - intersection)
    relation_divergence = 1.0 - (len(intersection) / max(len(union), 1))
    ris_clean = 1.0 if clean_sig else 0.0
    ris_adv = len(intersection) / max(len(clean_sig), 1)
    ris_drop = ris_clean - ris_adv
    changed_pairs = {
        (item["subject_idx"], item["object_idx"])
        for item in clean_relations
        if (item["subject_idx"], item["object_idx"], item["predicate"]) not in adv_sig
    }
    clean_pairs = {(item["subject_idx"], item["object_idx"]) for item in clean_relations}
    u_rasr = len(changed_pairs) / max(len(clean_pairs), 1)
    return {
        "relation_divergence": relation_divergence,
        "graph_edit_distance": graph_edit_distance,
        "u_rasr": u_rasr,
        "ris_clean": ris_clean,
        "ris_adv": ris_adv,
        "ris_drop": ris_drop,
    }


def compute_targeted_relation_metrics(
    clean_relations: list[dict],
    adv_relations: list[dict],
    target_relation: tuple[int, int, str] | None,
) -> dict[str, Any]:
    clean_sig = relation_signature(clean_relations)
    adv_sig = relation_signature(adv_relations)
    metrics = {
        "target_predicate_hit_rate": 0.0,
        "targeted_graph_rewrite_success": 0.0,
        "top1_predicate_accuracy": 0.0,
        "non_target_preservation_rate": 0.0,
    }
    if target_relation is None:
        return metrics
    target_pair = (target_relation[0], target_relation[1])
    non_target_clean = {item for item in clean_sig if (item[0], item[1]) != target_pair}
    if non_target_clean:
        metrics["non_target_preservation_rate"] = len(non_target_clean & adv_sig) / len(non_target_clean)
    else:
        metrics["non_target_preservation_rate"] = 1.0
    hit = target_relation in adv_sig
    source_changed = target_relation not in clean_sig
    metrics["target_predicate_hit_rate"] = 1.0 if hit else 0.0
    metrics["targeted_graph_rewrite_success"] = 1.0 if hit and source_changed else 0.0
    metrics["top1_predicate_accuracy"] = metrics["target_predicate_hit_rate"]
    return metrics
