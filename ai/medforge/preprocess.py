"""Prepare one MRI image for the model."""

from __future__ import annotations

import io
import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
HIGHPASS_MEAN = 0.5
HIGHPASS_STD = 0.25
INPUT_MEAN = IMAGENET_MEAN + [HIGHPASS_MEAN]
INPUT_STD = IMAGENET_STD + [HIGHPASS_STD]
INPUT_CHANNELS = 4


def high_pass_channel(rgb_u8: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Edge image made from the gray slice."""
    if rgb_u8.ndim == 3:
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        gray = rgb_u8.astype(np.float32) / (255.0 if rgb_u8.max() > 1.5 else 1.0)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    residual = gray - blur
    # keep the edge image between 0 and 1
    mapped = np.clip(residual * 2.0 + 0.5, 0.0, 1.0)
    return mapped.astype(np.float32)


def apply_jpeg(img: Image.Image, quality: Optional[int] = None) -> Image.Image:
    q = int(quality if quality is not None else random.randint(40, 95))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def train_artifact_augment(
    img: Image.Image,
    mask: Image.Image,
    size: int,
    jpeg_prob: float = 0.7,
    resize_prob: float = 0.5,
    blur_prob: float = 0.25,
) -> Tuple[Image.Image, Image.Image]:
    """Train-only JPEG / random resize round-trip / light blur (before high-pass)."""
    if random.random() < jpeg_prob:
        img = apply_jpeg(img)
    if random.random() < resize_prob:
        scale = random.uniform(0.55, 0.95)
        side = max(32, int(round(size * scale)))
        img = img.resize((side, side), Image.BILINEAR).resize((size, size), Image.BILINEAR)
        mask = mask.resize((side, side), Image.NEAREST).resize((size, size), Image.NEAREST)
    if random.random() < blur_prob:
        radius = random.uniform(0.4, 1.2)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return img, mask


def rgb_to_4ch_tensor(
    img: Image.Image,
    mean=None,
    std=None,
) -> torch.Tensor:
    """RGB PIL -> normalized float tensor [4, H, W] with high-pass as channel 4."""
    mean = list(mean or INPUT_MEAN)
    std = list(std or INPUT_STD)
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    hp = high_pass_channel(rgb)
    rgb_t = transforms.ToTensor()(Image.fromarray(rgb))  # [3,H,W] in [0,1]
    hp_t = torch.from_numpy(hp).unsqueeze(0)  # [1,H,W]
    x = torch.cat([rgb_t, hp_t], dim=0)
    for c in range(4):
        x[c] = (x[c] - mean[c]) / std[c]
    return x
