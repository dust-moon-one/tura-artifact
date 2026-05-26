from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as torch_f

from tura.models.lpips_wrapper import LPIPSConstraint
from tura.models.sgg_oracle import SceneGraphOracle


@dataclass(slots=True)
class AttackArtifacts:
    adv_image: torch.Tensor
    clean_relation_logits: torch.Tensor
    adv_relation_logits: torch.Tensor
    lpips_value: float
    stopped_early: bool
    loss_history: list[float] = field(default_factory=list)


class BaseTURAAttack:
    def __init__(
        self,
        detector,
        oracle: SceneGraphOracle,
        lpips_constraint: LPIPSConstraint,
        epsilon: float,
        alpha: float,
        steps: int,
        detection_weight: float,
        context_weight: float,
        device: torch.device,
    ):
        self.detector = detector
        self.oracle = oracle
        self.lpips_constraint = lpips_constraint
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.detection_weight = detection_weight
        self.context_weight = context_weight
        self.device = device
        self.ce_loss = nn.CrossEntropyLoss()

    @staticmethod
    def pair_index(subject_idx: int, object_idx: int, num_entities: int) -> int:
        return subject_idx * (num_entities - 1) + (object_idx if object_idx < subject_idx else object_idx - 1)

    def detector_attack_forward(self, adv_image: torch.Tensor, clean_prediction):
        attack_terms = self.detector.attack_forward(adv_image, clean_prediction)
        if attack_terms.detection_loss.ndim != 0:
            raise ValueError("detector.attack_forward() must return a scalar detection_loss.")
        return attack_terms

    def context_maintenance_loss(
        self,
        adv_relation_logits: torch.Tensor,
        clean_relation_logits: torch.Tensor,
        target_relations: list[tuple[int, int, int]],
        num_entities: int,
    ) -> torch.Tensor:
        if not target_relations:
            return torch_f.mse_loss(adv_relation_logits, clean_relation_logits)
        mask = torch.ones(adv_relation_logits.shape[0], dtype=torch.bool, device=self.device)
        for subject_idx, object_idx, _ in target_relations:
            mask[self.pair_index(subject_idx, object_idx, num_entities)] = False
        if not mask.any():
            return torch.tensor(0.0, device=self.device)
        return torch_f.mse_loss(adv_relation_logits[mask], clean_relation_logits[mask])

    def run(self, image: torch.Tensor, clean_prediction, target_relations: list[tuple[int, int, int]] | None = None) -> AttackArtifacts:
        original = image.detach().clone()
        adv_image = image.detach().clone()
        adv_image.requires_grad_(True)
        clean_logits = self.oracle.get_relation_logits(
            original,
            clean_prediction.labels,
            clean_prediction.boxes,
        ).detach()
        loss_history: list[float] = []
        stopped_early = False
        lpips_value = 0.0
        for _ in range(self.steps):
            lpips_value = self.lpips_constraint.score(original, adv_image.detach())
            if lpips_value > self.lpips_constraint.threshold:
                stopped_early = True
                break
            total_loss, adv_relation_logits = self.step_loss(adv_image, clean_prediction, clean_logits, target_relations or [])
            loss_history.append(float(total_loss.detach().item()))
            total_loss.backward()
            with torch.no_grad():
                gradient = adv_image.grad.sign() if adv_image.grad is not None else torch.zeros_like(adv_image)
                adv_image.sub_(self.alpha * gradient)
                eta = torch.clamp(adv_image - original, min=-self.epsilon, max=self.epsilon)
                adv_image.copy_(torch.clamp(original + eta, min=0.0, max=1.0))
                if adv_image.grad is not None:
                    adv_image.grad.zero_()
        final_logits = self.oracle.get_relation_logits(adv_image.detach(), clean_prediction.labels, clean_prediction.boxes)
        return AttackArtifacts(
            adv_image=adv_image.detach(),
            clean_relation_logits=clean_logits.detach(),
            adv_relation_logits=final_logits.detach(),
            lpips_value=lpips_value,
            stopped_early=stopped_early,
            loss_history=loss_history,
        )

    def step_loss(self, adv_image, clean_prediction, clean_logits, target_relations: list[tuple[int, int, int]]):
        raise NotImplementedError
