from __future__ import annotations

import os
from pathlib import Path

import lpips
import torch


class LPIPSConstraint:
    def __init__(self, device: torch.device, threshold: float = 0.3, net: str = "alex"):
        self.device = device
        self.threshold = threshold
        self.model = lpips.LPIPS(net=net).to(device).eval()

    def score(self, clean: torch.Tensor, adv: torch.Tensor) -> float:
        clean_norm = clean * 2.0 - 1.0
        adv_norm = adv * 2.0 - 1.0
        with torch.inference_mode():
            return float(self.model(clean_norm, adv_norm).item())

    def exceeded(self, clean: torch.Tensor, adv: torch.Tensor) -> bool:
        return self.score(clean, adv) > self.threshold


def warmup_lpips_weights(cache_root: str | os.PathLike[str]) -> Path:
    cache_path = Path(cache_root).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    original_home = os.environ.get("TORCH_HOME")
    os.environ["TORCH_HOME"] = str(cache_path)
    try:
        model = lpips.LPIPS(net="alex")
        del model
    finally:
        if original_home is None:
            os.environ.pop("TORCH_HOME", None)
        else:
            os.environ["TORCH_HOME"] = original_home
    return cache_path
