from __future__ import annotations

import torch

from tura.attacks.base_attack import BaseTURAAttack


class TargetedTURAAttack(BaseTURAAttack):
    def __init__(self, *args, target_weight: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_weight = target_weight

    def targeted_relation_loss(
        self,
        adv_relation_logits: torch.Tensor,
        target_relations: list[tuple[int, int, int]],
        num_entities: int,
    ) -> torch.Tensor:
        if not target_relations:
            return torch.tensor(0.0, device=self.device)
        loss = torch.tensor(0.0, device=self.device)
        for subject_idx, object_idx, target_predicate_idx in target_relations:
            pair_idx = self.pair_index(subject_idx, object_idx, num_entities)
            if pair_idx >= adv_relation_logits.shape[0]:
                continue
            logits = adv_relation_logits[pair_idx : pair_idx + 1]
            target = torch.tensor([target_predicate_idx], dtype=torch.long, device=self.device)
            loss = loss + self.ce_loss(logits, target)
        return loss / max(len(target_relations), 1)

    def step_loss(self, adv_image, clean_prediction, clean_logits, target_relations):
        attack_terms = self.detector_attack_forward(adv_image, clean_prediction)
        adv_relation_logits = self.oracle.get_relation_logits(adv_image, clean_prediction.labels, clean_prediction.boxes)
        num_entities = len(clean_prediction.labels)
        detection_loss = attack_terms.detection_loss
        target_loss = self.targeted_relation_loss(adv_relation_logits, target_relations, num_entities)
        context_loss = self.context_maintenance_loss(adv_relation_logits, clean_logits, target_relations, num_entities)
        total_loss = (
            self.detection_weight * detection_loss
            + self.target_weight * target_loss
            + self.context_weight * context_loss
        )
        return total_loss, adv_relation_logits
