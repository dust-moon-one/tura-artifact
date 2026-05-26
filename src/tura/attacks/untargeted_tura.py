from __future__ import annotations

import torch
import torch.nn.functional as torch_f

from tura.attacks.base_attack import BaseTURAAttack


class UntargetedTURAAttack(BaseTURAAttack):
    def step_loss(self, adv_image, clean_prediction, clean_logits, target_relations):
        del target_relations
        attack_terms = self.detector_attack_forward(adv_image, clean_prediction)
        adv_relation_logits = self.oracle.get_relation_logits(adv_image, clean_prediction.labels, clean_prediction.boxes)
        detection_loss = attack_terms.detection_loss
        relation_divergence = torch_f.mse_loss(adv_relation_logits, clean_logits)
        total_loss = self.detection_weight * detection_loss - self.context_weight * relation_divergence
        return total_loss, adv_relation_logits
