from __future__ import annotations

from typing import Any

import torch


def compute_stealth_metrics(clean_image: torch.Tensor, adv_image: torch.Tensor, lpips_value: float) -> dict[str, Any]:
    linf = float((adv_image - clean_image).abs().max().item())
    return {
        "lpips": lpips_value,
        "linf": linf,
        "visual_inspection_required": lpips_value > 0.25 or linf > (16.0 / 255.0),
    }
