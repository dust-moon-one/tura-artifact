from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as torch_f
import torchvision
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou

from tura.models.sgg_oracle import COCO_INSTANCE_CATEGORY_NAMES


DEFAULT_YOLO_WEIGHTS = "yolov8m.pt"
DEFAULT_RTDETR_WEIGHTS = "rtdetr-l.pt"
DEFAULT_DETR_MODEL_ID = "facebook/detr-resnet-50"


@dataclass(slots=True)
class StandardPrediction:
    boxes: torch.Tensor
    labels: torch.Tensor
    scores: torch.Tensor
    masks: torch.Tensor | None = None


@dataclass(slots=True)
class AttackForwardOutput:
    detection_loss: torch.Tensor
    prediction: StandardPrediction | None = None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


class DetectorAdapter:
    def __init__(self, name: str, model, device: torch.device):
        self.name = name.lower()
        self.model = model
        self.device = device

    @staticmethod
    def _pad_to_stride(image: torch.Tensor, stride: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, height, width = image.shape
        pad_h = (stride - height % stride) % stride
        pad_w = (stride - width % stride) % stride
        if pad_h == 0 and pad_w == 0:
            return image, (height, width)
        padded = torch_f.pad(image, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        return padded, (height, width)

    @staticmethod
    def _clip_boxes(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        height, width = size
        if boxes.numel() == 0:
            return boxes
        clipped = boxes.clone()
        clipped[:, [0, 2]] = clipped[:, [0, 2]].clamp_(0, width)
        clipped[:, [1, 3]] = clipped[:, [1, 3]].clamp_(0, height)
        return clipped

    @staticmethod
    def _xyxy_to_cxcywh_normalized(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        height, width = size
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 4))
        x0, y0, x1, y1 = boxes.unbind(dim=-1)
        cx = ((x0 + x1) * 0.5) / width
        cy = ((y0 + y1) * 0.5) / height
        w = (x1 - x0) / width
        h = (y1 - y0) / height
        return torch.stack((cx, cy, w, h), dim=-1).clamp_(0.0, 1.0)

    @staticmethod
    def _cxcywh_to_xyxy_absolute(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        height, width = size
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 4))
        cx, cy, w, h = boxes.unbind(dim=-1)
        half_w = w * width * 0.5
        half_h = h * height * 0.5
        abs_cx = cx * width
        abs_cy = cy * height
        x0 = abs_cx - half_w
        y0 = abs_cy - half_h
        x1 = abs_cx + half_w
        y1 = abs_cy + half_h
        return torch.stack((x0, y0, x1, y1), dim=-1)

    @staticmethod
    def _xywh_to_xyxy_absolute(boxes: torch.Tensor) -> torch.Tensor:
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 4))
        cx, cy, w, h = boxes.unbind(dim=-1)
        half_w = w * 0.5
        half_h = h * 0.5
        return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)

    @staticmethod
    def _prob_to_logit(prob: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(prob.dtype).eps
        prob = prob.clamp(min=eps, max=1.0 - eps)
        return torch.log(prob / (1.0 - prob))

    @staticmethod
    def _zero_loss(image: torch.Tensor) -> torch.Tensor:
        return image.sum() * 0.0

    @staticmethod
    def _hard_negative_loss(scores: torch.Tensor, image: torch.Tensor, topk: int = 50) -> torch.Tensor:
        if scores.numel() == 0:
            return DetectorAdapter._zero_loss(image)
        hard_scores = torch.topk(scores, k=min(topk, scores.numel())).values
        return torch_f.binary_cross_entropy(
            hard_scores.clamp(1e-6, 1.0 - 1e-6),
            torch.zeros_like(hard_scores),
        )

    @staticmethod
    def _label_margin_loss(class_probs: torch.Tensor, target_classes: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if class_probs.numel() == 0 or target_classes.numel() == 0 or class_probs.shape[-1] <= 1:
            return DetectorAdapter._zero_loss(image)
        target_classes = target_classes.long().clamp(min=0, max=class_probs.shape[-1] - 1)
        target_scores = class_probs.gather(1, target_classes[:, None]).squeeze(1)
        other_probs = class_probs.clone()
        other_probs.scatter_(1, target_classes[:, None], 0.0)
        strongest_other = other_probs.max(dim=-1).values
        return torch_f.relu(strongest_other + 0.05 - target_scores).pow(2).mean()

    @staticmethod
    def _unpack_ultralytics_output(raw_output):
        if isinstance(raw_output, tuple):
            decoded = raw_output[0] if raw_output else None
            meta = raw_output[1] if len(raw_output) > 1 else None
            return decoded, meta
        if isinstance(raw_output, dict):
            return None, raw_output
        return raw_output, None

    def predict(self, image: torch.Tensor, score_threshold: float = 0.4) -> StandardPrediction:
        with torch.no_grad():
            return self._predict_without_grad(image, score_threshold)

    def attack_forward(self, image: torch.Tensor, clean_prediction: StandardPrediction) -> AttackForwardOutput:
        if self.name == "detr":
            return self._attack_forward_detr(image, clean_prediction)
        if self.name == "yolo":
            return self._attack_forward_yolo(image, clean_prediction)
        if self.name == "rtdetr":
            return self._attack_forward_rtdetr(image, clean_prediction)
        if self.name not in {"fasterrcnn", "maskrcnn", "ssd", "retinanet", "fcos"}:
            raise NotImplementedError(
                f"Detector '{self.name}' does not yet implement a differentiable attack-time path. "
                "Per README_ATTACK_PATH_MIGRATION.md, this backend must fail loudly until a backend-native "
                "attack_forward() implementation is added."
            )
        return self._attack_forward_torchvision(image, clean_prediction)

    def _predict_without_grad(self, image: torch.Tensor, score_threshold: float) -> StandardPrediction:
        if self.name in {"yolo", "rtdetr"}:
            padded_image, original_size = self._pad_to_stride(image, stride=self._ultralytics_stride())
            raw_result = self.model.predict(
                padded_image,
                verbose=False,
                device=str(self.device),
                conf=max(min(float(score_threshold), 1.0), 0.001),
                max_det=300,
            )[0]
            if raw_result.boxes is None or raw_result.boxes.xyxy.numel() == 0:
                return self._empty_prediction(image)
            boxes = self._clip_boxes(raw_result.boxes.xyxy.detach().to(self.device).clone(), original_size)
            class_indices = raw_result.boxes.cls.detach().to(self.device).long().clone()
            labels = self._ultralytics_classes_to_coco_labels(class_indices)
            scores = raw_result.boxes.conf.detach().to(self.device).clone()
            keep = scores >= score_threshold
            return StandardPrediction(
                boxes=boxes[keep].clone(),
                labels=labels[keep].clone(),
                scores=scores[keep].clone(),
            )
        if self.name == "detr":
            return self._predict_detr(image, score_threshold)
        return self._predict_torchvision(image, score_threshold)

    def _empty_prediction(self, image: torch.Tensor) -> StandardPrediction:
        return StandardPrediction(
            boxes=image.new_zeros((0, 4)),
            labels=torch.zeros((0,), dtype=torch.long, device=image.device),
            scores=image.new_zeros((0,)),
        )

    def _predict_torchvision(self, image: torch.Tensor, score_threshold: float) -> StandardPrediction:
        raw_output = self.model(image)[0]
        scores = raw_output["scores"]
        keep = scores >= score_threshold
        return StandardPrediction(
            boxes=raw_output["boxes"][keep],
            labels=raw_output["labels"][keep],
            scores=scores[keep],
            masks=raw_output.get("masks")[keep] if "masks" in raw_output else None,
        )

    def _match_standard_predictions(
        self,
        prediction: StandardPrediction,
        clean_prediction: StandardPrediction,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if clean_prediction.labels.numel() == 0 or prediction.labels.numel() == 0:
            empty = clean_prediction.labels.new_zeros((0,), dtype=torch.long)
            return empty, empty
        iou = torchvision.ops.box_iou(prediction.boxes.detach(), clean_prediction.boxes.detach())
        label_cost = (prediction.labels[:, None] != clean_prediction.labels[None, :]).to(dtype=iou.dtype)
        score_cost = (prediction.scores[:, None].detach() - clean_prediction.scores[None, :].detach()).abs()
        total_cost = (1.0 - iou) + 0.5 * label_cost + 0.25 * score_cost
        pred_indices_np, target_indices_np = linear_sum_assignment(total_cost.detach().cpu().numpy())
        if len(pred_indices_np) == 0:
            empty = clean_prediction.labels.new_zeros((0,), dtype=torch.long)
            return empty, empty
        return (
            torch.tensor(pred_indices_np, device=prediction.labels.device, dtype=torch.long),
            torch.tensor(target_indices_np, device=prediction.labels.device, dtype=torch.long),
        )

    def _attack_forward_torchvision(self, image: torch.Tensor, clean_prediction: StandardPrediction) -> AttackForwardOutput:
        prediction = self._predict_torchvision(image, score_threshold=0.0)
        matched_predictions, matched_targets = self._match_standard_predictions(prediction, clean_prediction)
        if matched_predictions.numel() == 0:
            detection_loss = self._hard_negative_loss(prediction.scores, image)
            return AttackForwardOutput(
                detection_loss=detection_loss,
                prediction=prediction,
                aux={"matched": self._zero_loss(image).detach(), "false_positive_loss": detection_loss.detach()},
            )

        matched_scores = prediction.scores[matched_predictions]
        matched_clean_scores = clean_prediction.scores[matched_targets].detach()
        score_loss = torch_f.mse_loss(matched_scores, matched_clean_scores)
        pred_cxcywh = self._xyxy_to_cxcywh_normalized(prediction.boxes[matched_predictions], size=image.shape[-2:])
        clean_cxcywh = self._xyxy_to_cxcywh_normalized(clean_prediction.boxes[matched_targets].detach(), size=image.shape[-2:])
        l1_loss = torch_f.l1_loss(pred_cxcywh, clean_cxcywh)
        giou = generalized_box_iou(prediction.boxes[matched_predictions], clean_prediction.boxes[matched_targets].detach())
        giou_loss = 1.0 - torch.diag(giou).mean()

        unmatched_mask = torch.ones(prediction.scores.shape[0], device=prediction.scores.device, dtype=torch.bool)
        unmatched_mask[matched_predictions] = False
        false_positive_loss = self._hard_negative_loss(prediction.scores[unmatched_mask], image)
        detection_loss = score_loss + 5.0 * l1_loss + 2.0 * giou_loss + 2.0 * false_positive_loss
        return AttackForwardOutput(
            detection_loss=detection_loss,
            prediction=prediction,
            aux={
                "matched": matched_predictions.to(dtype=torch.float32).detach(),
                "score_loss": score_loss.detach(),
                "l1_loss": l1_loss.detach(),
                "giou_loss": giou_loss.detach(),
                "false_positive_loss": false_positive_loss.detach(),
            },
        )

    def _ultralytics_torch_model(self) -> torch.nn.Module:
        model = getattr(self.model, "model", self.model)
        model.to(self.device)
        model.eval()
        return model

    @staticmethod
    def _tensor_is_inference(tensor: torch.Tensor) -> bool:
        is_inference = getattr(tensor, "is_inference", None)
        return bool(is_inference()) if callable(is_inference) else False

    @classmethod
    def _clone_inference_value(cls, value):
        if isinstance(value, torch.Tensor):
            if cls._tensor_is_inference(value):
                return value.detach().clone(memory_format=torch.preserve_format)
            return value
        if isinstance(value, list):
            cloned = [cls._clone_inference_value(item) for item in value]
            return cloned if any(new_item is not item for new_item, item in zip(cloned, value)) else value
        if type(value) is tuple:
            cloned = tuple(cls._clone_inference_value(item) for item in value)
            return cloned if any(new_item is not item for new_item, item in zip(cloned, value)) else value
        if isinstance(value, dict):
            cloned = {key: cls._clone_inference_value(item) for key, item in value.items()}
            return cloned if any(cloned[key] is not item for key, item in value.items()) else value
        return value

    def _prepare_ultralytics_for_attack(self) -> torch.nn.Module:
        model = self._ultralytics_torch_model()
        with torch.inference_mode(False), torch.no_grad():
            for module in model.modules():
                for name, parameter in list(module._parameters.items()):
                    if parameter is None or not self._tensor_is_inference(parameter):
                        continue
                    module._parameters[name] = torch.nn.Parameter(
                        parameter.detach().clone(memory_format=torch.preserve_format),
                        requires_grad=parameter.requires_grad,
                    )
                for name, buffer in list(module._buffers.items()):
                    if buffer is None or not self._tensor_is_inference(buffer):
                        continue
                    module._buffers[name] = buffer.detach().clone(memory_format=torch.preserve_format)
                for name, value in list(vars(module).items()):
                    if name in {"_parameters", "_buffers", "_modules"} or name.startswith("_"):
                        continue
                    cloned_value = self._clone_inference_value(value)
                    if cloned_value is not value:
                        setattr(module, name, cloned_value)
        model.eval()
        return model

    def _ultralytics_stride(self) -> int:
        model = self._ultralytics_torch_model()
        stride = getattr(model, "stride", None)
        if isinstance(stride, torch.Tensor) and stride.numel() > 0:
            return max(int(stride.max().item()), 1)
        if isinstance(stride, (list, tuple)) and stride:
            return max(int(max(stride)), 1)
        return 32

    def _ultralytics_num_classes(self) -> int:
        names = getattr(self.model, "names", None) or getattr(self._ultralytics_torch_model(), "names", None)
        if isinstance(names, dict) and names:
            return len(names)
        if isinstance(names, (list, tuple)) and names:
            return len(names)
        head = getattr(self._ultralytics_torch_model(), "model", [None])[-1]
        return int(getattr(head, "nc", 80))

    def _ultralytics_names(self) -> dict[int, str]:
        names = getattr(self.model, "names", None) or getattr(self._ultralytics_torch_model(), "names", None) or {}
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, (list, tuple)):
            return {idx: str(value) for idx, value in enumerate(names)}
        return {}

    def _ultralytics_coco_label_map(self, device: torch.device, num_classes: int | None = None) -> torch.Tensor:
        if num_classes is None:
            num_classes = self._ultralytics_num_classes()
        mapping = torch.arange(num_classes, dtype=torch.long, device=device) + 1
        name_to_coco_idx = {
            name: idx
            for idx, name in enumerate(COCO_INSTANCE_CATEGORY_NAMES)
            if name != "N/A"
        }
        for class_idx, name in self._ultralytics_names().items():
            if 0 <= class_idx < num_classes and name in name_to_coco_idx:
                mapping[class_idx] = name_to_coco_idx[name]
        return mapping

    def _ultralytics_classes_to_coco_labels(self, class_indices: torch.Tensor, num_classes: int | None = None) -> torch.Tensor:
        if class_indices.numel() == 0:
            return class_indices.to(dtype=torch.long)
        mapping = self._ultralytics_coco_label_map(class_indices.device, num_classes)
        class_indices = class_indices.long().clamp(min=0, max=mapping.numel() - 1)
        return mapping[class_indices]

    def _coco_labels_to_ultralytics_classes(self, labels: torch.Tensor, num_classes: int | None = None) -> torch.Tensor:
        if labels.numel() == 0:
            return labels.to(dtype=torch.long)
        if num_classes is None:
            num_classes = self._ultralytics_num_classes()
        mapping = self._ultralytics_coco_label_map(labels.device, num_classes)
        fallback = (labels.long() - 1).clamp(min=0, max=num_classes - 1)
        class_indices = fallback.clone()
        for label in labels.detach().long().unique():
            matches = torch.nonzero(mapping == label, as_tuple=False).flatten()
            if matches.numel() > 0:
                class_indices[labels.long() == label] = matches[0]
        return class_indices

    def _match_ultralytics_predictions(
        self,
        class_probs: torch.Tensor,
        pred_boxes_xyxy: torch.Tensor,
        clean_labels: torch.Tensor,
        clean_boxes_xyxy: torch.Tensor,
        size: tuple[int, int],
        candidate_limit: int = 2000,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if clean_labels.numel() == 0 or pred_boxes_xyxy.numel() == 0 or class_probs.numel() == 0:
            empty = clean_labels.new_zeros((0,), dtype=torch.long)
            return empty, empty

        num_classes = class_probs.shape[-1]
        clean_classes = self._coco_labels_to_ultralytics_classes(clean_labels.long(), num_classes)
        max_scores = class_probs.max(dim=-1).values
        topk = min(max(candidate_limit, clean_labels.numel() * 50), pred_boxes_xyxy.shape[0])
        candidate_indices = torch.topk(max_scores, k=topk).indices
        candidate_boxes = pred_boxes_xyxy[candidate_indices]
        candidate_probs = class_probs[candidate_indices]

        query_scores = candidate_probs[:, clean_classes]
        l1_cost = torch.cdist(candidate_boxes, clean_boxes_xyxy, p=1) / max(float(max(size)), 1.0)
        iou_cost = 1.0 - generalized_box_iou(candidate_boxes, clean_boxes_xyxy)
        class_cost = 1.0 - query_scores
        total_cost = class_cost + 0.25 * l1_cost + iou_cost

        pred_indices_np, target_indices_np = linear_sum_assignment(total_cost.detach().cpu().numpy())
        if len(pred_indices_np) == 0:
            empty = clean_labels.new_zeros((0,), dtype=torch.long)
            return empty, empty
        return (
            candidate_indices[torch.tensor(pred_indices_np, device=total_cost.device, dtype=torch.long)],
            torch.tensor(target_indices_np, device=total_cost.device, dtype=torch.long),
        )

    def _ultralytics_preservation_loss(
        self,
        image: torch.Tensor,
        clean_prediction: StandardPrediction,
        pred_boxes_xyxy: torch.Tensor,
        class_logits: torch.Tensor,
        class_probs: torch.Tensor,
        size: tuple[int, int],
        prefix: str,
    ) -> AttackForwardOutput:
        clean_labels = clean_prediction.labels.long()
        clean_boxes_xyxy = clean_prediction.boxes
        matched_predictions, matched_targets = self._match_ultralytics_predictions(
            class_probs,
            pred_boxes_xyxy.detach(),
            clean_labels,
            clean_boxes_xyxy.detach(),
            size=size,
        )

        if matched_predictions.numel() == 0:
            false_positive_loss = self._hard_negative_loss(class_probs.max(dim=-1).values, image, topk=300)
            return AttackForwardOutput(
                detection_loss=false_positive_loss,
                prediction=None,
                aux={f"{prefix}_matched": self._zero_loss(image).detach(), f"{prefix}_no_object_loss": false_positive_loss.detach()},
            )

        num_classes = class_logits.shape[-1]
        matched_clean_labels = clean_labels[matched_targets]
        matched_clean_classes = self._coco_labels_to_ultralytics_classes(matched_clean_labels, num_classes)
        matched_probs = class_probs[matched_predictions]
        matched_pred_boxes_xyxy = pred_boxes_xyxy[matched_predictions]
        matched_clean_boxes_xyxy = clean_boxes_xyxy[matched_targets]

        object_scores = matched_probs.gather(1, matched_clean_classes[:, None]).squeeze(1)
        clean_scores = clean_prediction.scores[matched_targets].detach()
        confidence_loss = torch_f.mse_loss(object_scores, clean_scores)
        class_margin_loss = self._label_margin_loss(matched_probs, matched_clean_classes, image)
        pred_cxcywh = self._xyxy_to_cxcywh_normalized(matched_pred_boxes_xyxy, size=size)
        clean_cxcywh = self._xyxy_to_cxcywh_normalized(matched_clean_boxes_xyxy, size=size)
        l1_loss = torch_f.l1_loss(pred_cxcywh, clean_cxcywh)
        giou = generalized_box_iou(matched_pred_boxes_xyxy, matched_clean_boxes_xyxy)
        giou_loss = 1.0 - torch.diag(giou).mean()

        all_indices = torch.arange(pred_boxes_xyxy.shape[0], device=pred_boxes_xyxy.device, dtype=torch.long)
        unmatched_mask = torch.ones_like(all_indices, dtype=torch.bool)
        unmatched_mask[matched_predictions] = False
        unmatched_scores = class_probs[unmatched_mask].max(dim=-1).values
        no_object_loss = self._hard_negative_loss(unmatched_scores, image, topk=300)

        detection_loss = confidence_loss + 0.5 * class_margin_loss + 5.0 * l1_loss + 2.0 * giou_loss + no_object_loss
        return AttackForwardOutput(
            detection_loss=detection_loss,
            prediction=None,
            aux={
                f"{prefix}_matched": matched_predictions.to(dtype=torch.float32).detach(),
                f"{prefix}_confidence_loss": confidence_loss.detach(),
                f"{prefix}_class_margin_loss": class_margin_loss.detach(),
                f"{prefix}_l1_loss": l1_loss.detach(),
                f"{prefix}_giou_loss": giou_loss.detach(),
                f"{prefix}_no_object_loss": no_object_loss.detach(),
            },
        )

    def _extract_yolo_dense_outputs(
        self,
        raw_output,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decoded, meta = self._unpack_ultralytics_output(raw_output)
        if isinstance(meta, dict) and "one2many" in meta:
            meta = meta["one2many"]

        raw_class_logits = None
        if isinstance(meta, dict) and "scores" in meta:
            raw_class_logits = meta["scores"][0].transpose(0, 1)

        if not isinstance(decoded, torch.Tensor) or decoded.ndim != 3:
            raise RuntimeError(
                "YOLO attack_forward expected raw model output shaped [B, 4+nc, N] or [B, N, 4+nc]. "
                "Run a local smoke test and inspect the traceback if this Ultralytics version differs."
            )

        decoded_0 = decoded[0]
        if decoded_0.shape[0] <= decoded_0.shape[1] and decoded_0.shape[0] >= 5:
            decoded_0 = decoded_0.transpose(0, 1)
        boxes_xywh = decoded_0[:, :4]
        class_probs = decoded_0[:, 4:]
        if raw_class_logits is None:
            raw_class_logits = self._prob_to_logit(class_probs)
        if raw_class_logits.shape[0] != class_probs.shape[0]:
            raw_class_logits = raw_class_logits.transpose(0, 1)

        boxes_xyxy = self._clip_boxes(self._xywh_to_xyxy_absolute(boxes_xywh), size=size)
        return boxes_xyxy, raw_class_logits, class_probs.clamp(0.0, 1.0)

    def _attack_forward_yolo(self, image: torch.Tensor, clean_prediction: StandardPrediction) -> AttackForwardOutput:
        raw_model = self._prepare_ultralytics_for_attack()
        padded_image, original_size = self._pad_to_stride(image, stride=self._ultralytics_stride())
        padded_image = padded_image.clone()
        with torch.inference_mode(False), torch.enable_grad():
            raw_output = raw_model(padded_image)
        pred_boxes_xyxy, class_logits, class_probs = self._extract_yolo_dense_outputs(raw_output, original_size)
        return self._ultralytics_preservation_loss(
            image=image,
            clean_prediction=clean_prediction,
            pred_boxes_xyxy=pred_boxes_xyxy,
            class_logits=class_logits,
            class_probs=class_probs,
            size=original_size,
            prefix="yolo",
        )

    def _extract_rtdetr_query_outputs(
        self,
        raw_output,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decoded, meta = self._unpack_ultralytics_output(raw_output)
        if isinstance(meta, tuple) and len(meta) >= 2:
            dec_bboxes, dec_scores = meta[0], meta[1]
        elif isinstance(raw_output, tuple) and len(raw_output) >= 2 and isinstance(raw_output[0], torch.Tensor):
            dec_bboxes, dec_scores = raw_output[0], raw_output[1]
        else:
            raise RuntimeError(
                "RT-DETR attack_forward expected raw decoder outputs from the Ultralytics torch model. "
                "Run a local smoke test and inspect the traceback if this Ultralytics version differs."
            )

        if dec_bboxes.ndim == 4:
            pred_boxes_cxcywh = dec_bboxes[-1, 0]
        elif dec_bboxes.ndim == 3:
            pred_boxes_cxcywh = dec_bboxes[0]
        else:
            raise RuntimeError(f"Unsupported RT-DETR box output shape: {tuple(dec_bboxes.shape)}")

        if dec_scores.ndim == 4:
            class_logits = dec_scores[-1, 0]
        elif dec_scores.ndim == 3:
            class_logits = dec_scores[0]
        else:
            raise RuntimeError(f"Unsupported RT-DETR class output shape: {tuple(dec_scores.shape)}")

        if pred_boxes_cxcywh.max().detach() > 2.0:
            pred_boxes_xyxy = self._clip_boxes(self._xywh_to_xyxy_absolute(pred_boxes_cxcywh), size=size)
        else:
            pred_boxes_xyxy = self._clip_boxes(self._cxcywh_to_xyxy_absolute(pred_boxes_cxcywh, size=size), size=size)
        class_probs = class_logits.sigmoid()
        return pred_boxes_xyxy, class_logits, class_probs

    def _attack_forward_rtdetr(self, image: torch.Tensor, clean_prediction: StandardPrediction) -> AttackForwardOutput:
        raw_model = self._prepare_ultralytics_for_attack()
        padded_image, original_size = self._pad_to_stride(image, stride=self._ultralytics_stride())
        padded_image = padded_image.clone()
        with torch.inference_mode(False), torch.enable_grad():
            raw_output = raw_model(padded_image)
        pred_boxes_xyxy, class_logits, class_probs = self._extract_rtdetr_query_outputs(raw_output, original_size)
        return self._ultralytics_preservation_loss(
            image=image,
            clean_prediction=clean_prediction,
            pred_boxes_xyxy=pred_boxes_xyxy,
            class_logits=class_logits,
            class_probs=class_probs,
            size=original_size,
            prefix="rtdetr",
        )

    def _preprocess_detr_tensor(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError(f"DETR expects BCHW image input with shape [1, 3, H, W], got {tuple(image.shape)}")
        if image.min().item() < -1e-6 or image.max().item() > 1.0 + 1e-6:
            raise ValueError("DETR attack-time path expects image tensors already rescaled to [0, 1].")

        height, width = image.shape[-2:]
        shortest_edge = int(min(height, width))
        longest_edge = int(max(height, width))
        expected_min_size = int(self.model["expected_min_size"])
        expected_max_size = int(self.model["expected_max_size"])
        if longest_edge > expected_max_size:
            raise ValueError(
                f"DETR input long edge {longest_edge} exceeds expected max size {expected_max_size}. "
                "Upstream preprocessing contract has diverged."
            )
        if shortest_edge > expected_min_size:
            raise ValueError(
                f"DETR input short edge {shortest_edge} exceeds expected min size {expected_min_size}. "
                "Upstream preprocessing contract has diverged."
            )

        image_mean = self.model["image_mean"].to(device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        image_std = self.model["image_std"].to(device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        pixel_values = (image - image_mean) / image_std
        pixel_mask = torch.ones((image.shape[0], image.shape[2], image.shape[3]), device=image.device, dtype=torch.bool)
        return pixel_values, pixel_mask

    def _predict_detr(self, image: torch.Tensor, score_threshold: float) -> StandardPrediction:
        detector = self.model["model"]
        processor = self.model["processor"]
        pixel_values, pixel_mask = self._preprocess_detr_tensor(image)
        outputs = detector(pixel_values=pixel_values, pixel_mask=pixel_mask)
        target_sizes = torch.tensor([image.shape[-2:]], device=self.device)
        processed = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=score_threshold)[0]
        return StandardPrediction(
            boxes=processed["boxes"],
            labels=processed["labels"].long(),
            scores=processed["scores"],
        )

    def _match_detr_queries(
        self,
        class_logits: torch.Tensor,
        pred_boxes_xyxy: torch.Tensor,
        clean_labels: torch.Tensor,
        clean_boxes_xyxy: torch.Tensor,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if clean_labels.numel() == 0 or pred_boxes_xyxy.numel() == 0:
            empty = clean_labels.new_zeros((0,), dtype=torch.long)
            return empty, empty

        probs = class_logits.softmax(dim=-1)
        query_scores = probs[:, clean_labels.clamp_min(0)]
        l1_cost = torch.cdist(pred_boxes_xyxy, clean_boxes_xyxy, p=1) / max(float(max(size)), 1.0)
        iou_cost = 1.0 - generalized_box_iou(pred_boxes_xyxy, clean_boxes_xyxy)
        class_cost = 1.0 - query_scores
        total_cost = class_cost + 0.25 * l1_cost + iou_cost

        query_indices_np, target_indices_np = linear_sum_assignment(total_cost.detach().cpu().numpy())
        if len(query_indices_np) == 0:
            empty = clean_labels.new_zeros((0,), dtype=torch.long)
            return empty, empty
        return (
            torch.tensor(query_indices_np, device=total_cost.device, dtype=torch.long),
            torch.tensor(target_indices_np, device=total_cost.device, dtype=torch.long),
        )

    def _attack_forward_detr(self, image: torch.Tensor, clean_prediction: StandardPrediction) -> AttackForwardOutput:
        detector = self.model["model"]
        pixel_values, pixel_mask = self._preprocess_detr_tensor(image)
        outputs = detector(pixel_values=pixel_values, pixel_mask=pixel_mask)

        class_logits = outputs.logits[0]
        no_object_idx = class_logits.shape[-1] - 1
        pred_boxes_cxcywh = outputs.pred_boxes[0]
        pred_boxes_xyxy = self._clip_boxes(
            self._cxcywh_to_xyxy_absolute(pred_boxes_cxcywh, size=(image.shape[-2], image.shape[-1])),
            size=(image.shape[-2], image.shape[-1]),
        )

        clean_labels = clean_prediction.labels.long()
        clean_boxes_xyxy = clean_prediction.boxes
        matched_queries, matched_targets = self._match_detr_queries(
            class_logits,
            pred_boxes_xyxy.detach(),
            clean_labels,
            clean_boxes_xyxy.detach(),
            size=(image.shape[-2], image.shape[-1]),
        )

        if matched_queries.numel() == 0:
            object_probs = class_logits.softmax(dim=-1)[:, :no_object_idx].max(dim=-1).values
            zero = self._hard_negative_loss(object_probs, image)
            return AttackForwardOutput(detection_loss=zero, prediction=None, aux={"matched_queries": zero})

        class_probs = class_logits.softmax(dim=-1)
        matched_probs = class_probs[matched_queries]
        matched_pred_boxes_xyxy = pred_boxes_xyxy[matched_queries]
        matched_pred_boxes_cxcywh = pred_boxes_cxcywh[matched_queries]
        matched_clean_labels = clean_labels[matched_targets]
        matched_clean_boxes_xyxy = clean_boxes_xyxy[matched_targets]
        matched_clean_boxes_cxcywh = self._xyxy_to_cxcywh_normalized(
            matched_clean_boxes_xyxy,
            size=(image.shape[-2], image.shape[-1]),
        )

        matched_clean_labels = matched_clean_labels.clamp(min=0, max=no_object_idx - 1)
        matched_target_scores = matched_probs.gather(1, matched_clean_labels[:, None]).squeeze(1)
        clean_scores = clean_prediction.scores[matched_targets].detach()
        confidence_loss = torch_f.mse_loss(matched_target_scores, clean_scores)
        class_margin_loss = self._label_margin_loss(matched_probs[:, :no_object_idx], matched_clean_labels, image)
        l1_loss = torch_f.l1_loss(matched_pred_boxes_cxcywh, matched_clean_boxes_cxcywh)
        giou = generalized_box_iou(matched_pred_boxes_xyxy, matched_clean_boxes_xyxy)
        giou_loss = 1.0 - torch.diag(giou).mean()

        all_query_indices = torch.arange(class_logits.shape[0], device=class_logits.device, dtype=torch.long)
        unmatched_mask = torch.ones_like(all_query_indices, dtype=torch.bool)
        unmatched_mask[matched_queries] = False
        unmatched_queries = all_query_indices[unmatched_mask]
        if unmatched_queries.numel() == 0:
            no_object_loss = self._zero_loss(image)
        else:
            unmatched_object_scores = class_probs[unmatched_queries, :no_object_idx].max(dim=-1).values
            no_object_loss = self._hard_negative_loss(unmatched_object_scores, image)

        detection_loss = confidence_loss + 0.5 * class_margin_loss + 5.0 * l1_loss + 2.0 * giou_loss + 2.0 * no_object_loss

        return AttackForwardOutput(
            detection_loss=detection_loss,
            prediction=None,
            aux={
                "matched_queries": matched_queries.to(dtype=torch.float32),
                "unmatched_queries": unmatched_queries.to(dtype=torch.float32),
                "confidence_loss": confidence_loss.detach(),
                "class_margin_loss": class_margin_loss.detach(),
                "l1_loss": l1_loss.detach(),
                "giou_loss": giou_loss.detach(),
                "no_object_loss": no_object_loss.detach(),
            },
        )


def _torchvision_builder(factory: Callable[[], torch.nn.Module], device: torch.device):
    model = factory().to(device).eval()
    return model


def _build_fasterrcnn(device: torch.device):
    return _torchvision_builder(
        lambda: torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT"),
        device,
    )


def _build_maskrcnn(device: torch.device):
    return _torchvision_builder(
        lambda: torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT"),
        device,
    )


def _build_ssd(device: torch.device):
    return _torchvision_builder(
        lambda: torchvision.models.detection.ssd300_vgg16(weights="DEFAULT"),
        device,
    )


def _build_retinanet(device: torch.device):
    return _torchvision_builder(
        lambda: torchvision.models.detection.retinanet_resnet50_fpn(weights="DEFAULT"),
        device,
    )


def _build_fcos(device: torch.device):
    return _torchvision_builder(
        lambda: torchvision.models.detection.fcos_resnet50_fpn(weights="DEFAULT"),
        device,
    )


def _build_yolo(device: torch.device):
    from ultralytics import YOLO

    model = YOLO(DEFAULT_YOLO_WEIGHTS)
    model.model.to(device).eval()
    return model


def _build_rtdetr(device: torch.device):
    from ultralytics import RTDETR

    model = RTDETR(DEFAULT_RTDETR_WEIGHTS)
    model.model.to(device).eval()
    return model


def _build_detr(device: torch.device):
    from transformers import AutoImageProcessor, DetrForObjectDetection

    processor = AutoImageProcessor.from_pretrained(DEFAULT_DETR_MODEL_ID)
    model = DetrForObjectDetection.from_pretrained(DEFAULT_DETR_MODEL_ID).to(device).eval()
    processor_size = getattr(processor, "size", {}) or {}
    expected_min_size = int(processor_size.get("shortest_edge", 800))
    expected_max_size = int(processor_size.get("longest_edge", 1333))
    return {
        "processor": processor,
        "model": model,
        "image_mean": torch.tensor(getattr(processor, "image_mean", [0.485, 0.456, 0.406]), dtype=torch.float32),
        "image_std": torch.tensor(getattr(processor, "image_std", [0.229, 0.224, 0.225]), dtype=torch.float32),
        "expected_min_size": expected_min_size,
        "expected_max_size": expected_max_size,
    }


DETECTOR_BUILDERS: dict[str, Callable[[torch.device], object]] = {
    "fasterrcnn": _build_fasterrcnn,
    "maskrcnn": _build_maskrcnn,
    "ssd": _build_ssd,
    "retinanet": _build_retinanet,
    "fcos": _build_fcos,
    "yolo": _build_yolo,
    "detr": _build_detr,
    "rtdetr": _build_rtdetr,
}


def supported_detectors() -> list[str]:
    return sorted(DETECTOR_BUILDERS)


def build_detector(name: str, device: torch.device) -> DetectorAdapter:
    normalized = name.lower()
    if normalized not in DETECTOR_BUILDERS:
        raise ValueError(f"Unsupported detector: {name}. Available: {supported_detectors()}")
    model = DETECTOR_BUILDERS[normalized](device)
    return DetectorAdapter(normalized, model, device)


def warmup_detector_weights(name: str, cache_root: str | os.PathLike[str]) -> None:
    cache_path = Path(cache_root).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    original_torch_home = os.environ.get("TORCH_HOME")
    os.environ["TORCH_HOME"] = str(cache_path)
    try:
        device = torch.device("cpu")
        _ = build_detector(name, device)
    finally:
        if original_torch_home is None:
            os.environ.pop("TORCH_HOME", None)
        else:
            os.environ["TORCH_HOME"] = original_torch_home

