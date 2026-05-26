from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as tvf


def resize_preserving_aspect(
    image: Image.Image,
    min_size: int = 800,
    max_size: int = 1333,
) -> Image.Image:
    width, height = image.size
    scale = min_size / min(width, height)
    resized_width, resized_height = int(width * scale), int(height * scale)
    if max(resized_width, resized_height) > max_size:
        clamp_scale = max_size / max(resized_width, resized_height)
        resized_width = int(resized_width * clamp_scale)
        resized_height = int(resized_height * clamp_scale)
    return image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)


def preprocess_image(
    image: Image.Image,
    min_size: int = 800,
    max_size: int = 1333,
    device: torch.device | None = None,
) -> torch.Tensor:
    resized = resize_preserving_aspect(image, min_size=min_size, max_size=max_size)
    tensor = tvf.to_tensor(resized).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def load_image_tensor(
    image_path: str | Path,
    min_size: int = 800,
    max_size: int = 1333,
    device: torch.device | None = None,
) -> tuple[Image.Image, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    return image, preprocess_image(image, min_size=min_size, max_size=max_size, device=device)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return tvf.to_pil_image(tensor.detach().squeeze(0).cpu())
