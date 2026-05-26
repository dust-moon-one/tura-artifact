from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from tura.attacks.targeted_tura import TargetedTURAAttack
from tura.attacks.untargeted_tura import UntargetedTURAAttack
from tura.data.dataset_loader import iter_image_samples, load_sample_tensor
from tura.data.dataset_paths import ensure_output_layout
from tura.metrics.object_metrics import compute_object_metrics
from tura.metrics.relation_metrics import compute_targeted_relation_metrics, compute_untargeted_relation_metrics
from tura.metrics.stealth_metrics import compute_stealth_metrics
from tura.models.detectors import StandardPrediction, build_detector
from tura.models.lpips_wrapper import LPIPSConstraint
from tura.models.sgg_oracle import SceneGraphOracle
from tura.pipeline.evaluate import aggregate_metric_rows
from tura.pipeline.export_results import sanitize_filename_component, save_json, write_summary_csv


def expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


def resolve_output_root(output_root: str | Path, attack_type: str | None = None) -> str:
    base_root = Path(os.path.expandvars(os.fspath(output_root))).expanduser()
    resolved = base_root
    if attack_type:
        if resolved.name != attack_type:
            resolved = resolved / attack_type
    run_tag = os.environ.get("TURA_RUN_TAG")
    if run_tag:
        resolved = resolved / run_tag
    return str(resolved)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        return expand_env(yaml.safe_load(handle) or {})


def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


def select_target_relation(clean_relations: list[dict], target_predicate: str) -> tuple[list[tuple[int, int, int]], tuple[int, int, str] | None]:
    if not clean_relations:
        return [], None
    anchor = max(clean_relations, key=lambda item: item["confidence"])
    return (
        [(anchor["subject_idx"], anchor["object_idx"], -1)],
        (anchor["subject_idx"], anchor["object_idx"], target_predicate),
    )


def resolve_target_indices(target_relations: list[tuple[int, int, int]], oracle: SceneGraphOracle, target_predicate: str) -> list[tuple[int, int, int]]:
    predicate_idx = None
    for key, value in oracle.vocab["predicates"].items():
        if value == target_predicate:
            predicate_idx = int(key)
            break
    if predicate_idx is None:
        raise ValueError(f"Target predicate not found in VG vocabulary: {target_predicate}")
    return [(subject_idx, object_idx, predicate_idx) for subject_idx, object_idx, _ in target_relations]


def build_attack(config: dict[str, Any], detector, oracle: SceneGraphOracle, device: torch.device):
    attack_cfg = config["attack"]
    lpips_constraint = LPIPSConstraint(device=device, threshold=float(attack_cfg["lpips_threshold"]))
    kwargs = dict(
        detector=detector,
        oracle=oracle,
        lpips_constraint=lpips_constraint,
        epsilon=float(attack_cfg["epsilon"]),
        alpha=float(attack_cfg["alpha"]),
        steps=int(attack_cfg["steps"]),
        detection_weight=float(attack_cfg["detection_weight"]),
        context_weight=float(attack_cfg["context_weight"]),
        device=device,
    )
    if attack_cfg["type"] == "targeted":
        return TargetedTURAAttack(**kwargs, target_weight=float(attack_cfg["target_weight"]))
    return UntargetedTURAAttack(**kwargs)


def to_serializable_prediction(prediction: StandardPrediction) -> dict[str, Any]:
    return {
        "boxes": prediction.boxes.detach().cpu().tolist(),
        "labels": prediction.labels.detach().cpu().tolist(),
        "scores": prediction.scores.detach().cpu().tolist(),
    }


def filter_prediction_by_score(prediction: StandardPrediction, score_threshold: float) -> StandardPrediction:
    keep = prediction.scores >= score_threshold
    return StandardPrediction(
        boxes=prediction.boxes[keep],
        labels=prediction.labels[keep],
        scores=prediction.scores[keep],
        masks=prediction.masks[keep] if prediction.masks is not None else None,
    )


def build_aggregate_filename(config: dict[str, Any]) -> str:
    attack_cfg = config["attack"]
    components = [
        attack_cfg["type"],
        f"eps-{sanitize_filename_component(attack_cfg['epsilon'])}",
        f"alpha-{sanitize_filename_component(attack_cfg['alpha'])}",
        f"steps-{sanitize_filename_component(attack_cfg['steps'])}",
        f"dw-{sanitize_filename_component(attack_cfg['detection_weight'])}",
        f"cw-{sanitize_filename_component(attack_cfg['context_weight'])}",
        f"lpips-{sanitize_filename_component(attack_cfg['lpips_threshold'])}",
    ]
    if attack_cfg["type"] == "targeted":
        components.extend(
            [
                f"tw-{sanitize_filename_component(attack_cfg['target_weight'])}",
                f"tp-{sanitize_filename_component(attack_cfg['target_predicate'])}",
            ]
        )
    return "_".join(components) + ".json"


def run_attack(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config.setdefault("evaluation", {})
    config["evaluation"].setdefault("map_score_threshold", 0.001)
    config["output_root"] = resolve_output_root(config["output_root"], config.get("attack", {}).get("type"))
    output_dirs = ensure_output_layout(config["output_root"])
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    detector = build_detector(config["detector"]["name"], device=device)
    oracle = SceneGraphOracle(device=device, model_root=config["sgg"]["root"], checkpoint_name=config["sgg"]["checkpoint_name"])
    attack = build_attack(config, detector, oracle, device)
    limit = config["dataset"].get("limit")
    score_threshold = float(config["detector"].get("score_threshold", 0.4))
    map_score_threshold = min(score_threshold, float(config["evaluation"].get("map_score_threshold", 0.001)))
    top_n = int(config["sgg"].get("top_n", 30))
    aggregate_payload: dict[str, Any] = {
        "config": config,
        "images": {},
    }
    metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for sample in iter_image_samples(config["dataset"]["name"], config["dataset"]["root"], config["dataset"]["split"], limit=limit):
        original_pil, clean_tensor = load_sample_tensor(sample, device=device)
        tensor_height, tensor_width = clean_tensor.shape[-2:]
        clean_eval_prediction = detector.predict(clean_tensor, score_threshold=map_score_threshold)
        clean_prediction = filter_prediction_by_score(clean_eval_prediction, score_threshold)
        if clean_prediction.labels.numel() < 2:
            continue
        clean_graph = oracle.get_scene_graph(clean_prediction, clean_tensor, top_n=top_n)
        target_triplets: list[tuple[int, int, int]] = []
        target_signature: tuple[int, int, str] | None = None
        if config["attack"]["type"] == "targeted":
            target_triplets, target_signature = select_target_relation(clean_graph["relations"], config["attack"]["target_predicate"])
            if not target_triplets:
                continue
            target_triplets = resolve_target_indices(target_triplets, oracle, config["attack"]["target_predicate"])
        artifacts = attack.run(clean_tensor, clean_prediction, target_relations=target_triplets)
        adv_eval_prediction = detector.predict(artifacts.adv_image, score_threshold=map_score_threshold)
        adv_prediction = filter_prediction_by_score(adv_eval_prediction, score_threshold)
        adv_graph = oracle.get_scene_graph(clean_prediction, artifacts.adv_image, top_n=top_n)
        adv_detector_graph = oracle.get_scene_graph(adv_prediction, artifacts.adv_image, top_n=top_n)
        metric_row = {}
        metric_row.update(compute_object_metrics(clean_prediction, adv_prediction))
        metric_row.update(compute_untargeted_relation_metrics(clean_graph["relations"], adv_graph["relations"]))
        metric_row.update(compute_targeted_relation_metrics(clean_graph["relations"], adv_graph["relations"], target_signature))
        metric_row.update(compute_stealth_metrics(clean_tensor, artifacts.adv_image, artifacts.lpips_value))
        image_stem = sample.image_path.stem
        relations_payload = {
            "image_id": image_stem,
            "original_size": [original_pil.size[0], original_pil.size[1]],
            "tensor_size": [int(tensor_width), int(tensor_height)],
            "clean_prediction": to_serializable_prediction(clean_prediction),
            "adv_prediction": to_serializable_prediction(adv_prediction),
            "clean_eval_prediction": to_serializable_prediction(clean_eval_prediction),
            "adv_eval_prediction": to_serializable_prediction(adv_eval_prediction),
            "clean_relations": clean_graph["relations"],
            "adv_relations": adv_graph["relations"],
            "adv_detector_relations": adv_detector_graph["relations"],
            "target_relation": target_signature,
        }
        attack_log = {
            "image_id": image_stem,
            "loss_history": artifacts.loss_history,
            "stopped_early": artifacts.stopped_early,
            "lpips_value": artifacts.lpips_value,
            "attack_type": config["attack"]["type"],
            "target_triplets": target_triplets,
        }
        aggregate_payload["images"][image_stem] = {
            "metrics": metric_row,
            "relations": relations_payload,
            "attack_log": attack_log,
        }
        metric_rows.append(metric_row)
        summary_rows.append(
            {
                "image_id": image_stem,
                "dataset": config["dataset"]["name"],
                "detector": config["detector"]["name"],
                "attack_type": config["attack"]["type"],
                **metric_row,
            }
        )
    write_summary_csv(output_dirs["tables"] / "summary.csv", summary_rows)
    summary = aggregate_metric_rows(metric_rows, output_dirs["tables"] / "summary_metrics.json")
    aggregate_payload["summary"] = summary
    save_json(output_dirs["root"] / build_aggregate_filename(config), aggregate_payload)
    save_json(output_dirs["root"] / "run_config.json", config)
    return summary


def run_attack_from_paths(base_config_path: str | Path, attack_override_path: str | Path | None = None, attack_type: str | None = None) -> dict[str, Any]:
    config = load_yaml_config(base_config_path)
    if attack_override_path is not None:
        config = merge_configs(config, load_yaml_config(attack_override_path))
    if attack_type is not None:
        config.setdefault("attack", {})["type"] = attack_type
    return run_attack(config)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Base dataset/detector YAML config")
    parser.add_argument("--attack-config", default=None, help="Optional attack override YAML")
    parser.add_argument("--attack-type", choices=["untargeted", "targeted"], default=None)
    args = parser.parse_args()
    summary = run_attack_from_paths(args.config, attack_override_path=args.attack_config, attack_type=args.attack_type)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


