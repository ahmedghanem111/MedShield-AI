"""Run the trained texture-aware detector on MRI slices."""

from __future__ import annotations

import io
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from train_texture_aware_detector import (  # noqa: E402
    IMG_SIZE,
    OUT_CKPT,
    TextureAwareDetector,
    to_tensors,
)

MIN_MASK_PIXELS = 32


def _decision(has_tumor: bool, is_fake: bool) -> str:
    if has_tumor and not is_fake:
        return "Likely real tumor"
    if has_tumor and is_fake:
        return "Likely synthetic or edited tumor"
    if not has_tumor and is_fake:
        return "Suspicious authenticity"
    return "Likely healthy real scan"


def _png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _overlay_heatmap(rgb: np.ndarray, heat: np.ndarray) -> np.ndarray:
    heat = np.clip(heat.astype(np.float32), 0.0, 1.0)
    color = np.zeros((*heat.shape, 3), dtype=np.float32)
    color[..., 0] = heat
    color[..., 1] = heat * 0.35
    color[..., 2] = 1.0 - heat
    base = rgb.astype(np.float32) / 255.0
    out = 0.55 * base + 0.45 * color
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
    out = rgb.copy()
    tint = out.astype(np.float32)
    region = mask.astype(bool)
    tint[region] = tint[region] * 0.45 + np.array([220, 40, 40], dtype=np.float32) * 0.55
    out = np.clip(tint, 0, 255).astype(np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), (34, 211, 238), 2)
    return out


class TextureScanPredictor:
    def __init__(self, checkpoint: str | Path | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = Path(checkpoint) if checkpoint else OUT_CKPT
        if not ckpt.exists():
            raise FileNotFoundError(f"Texture detector checkpoint not found: {ckpt}")
        self.checkpoint_path = ckpt
        self.model = self._load_model(ckpt)
        self.img_size = IMG_SIZE

    def _load_model(self, ckpt: Path) -> TextureAwareDetector:
        payload = torch.load(ckpt, map_location=self.device, weights_only=False)
        model = TextureAwareDetector().to(self.device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return model

    @torch.inference_mode()
    def predict_slice(self, image: Image.Image) -> dict:
        rgb_image = image.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        tensor, texture = to_tensors(rgb_image)
        image_t = tensor[None].to(self.device)
        texture_t = texture[None].to(self.device)
        tumor, fake, seg, _ = self.model(image_t, texture_t, use_texture=True)
        prob_tumor = float(torch.sigmoid(tumor).item())
        prob_fake = float(torch.sigmoid(fake).item())
        heat = torch.sigmoid(seg)[0, 0].detach().cpu().numpy()
        mask = (heat >= 0.5).astype(np.uint8)
        mask_pixels = int(mask.sum())
        boxes = []
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num):
            x, y, w, h, area = stats[i]
            if area < 20:
                continue
            boxes.append([int(x), int(y), int(x + w), int(y + h)])

        has_tumor = prob_tumor >= 0.5 or mask_pixels >= MIN_MASK_PIXELS
        is_fake = prob_fake >= 0.5
        if is_fake and boxes:
            reason = "Texture inside the marked region does not match a normal slice."
        elif is_fake:
            reason = "The slice looks edited, but the changed region is weak."
        elif has_tumor:
            reason = "A tumor region was found and the slice looks real."
        else:
            reason = "No strong fake texture was found."

        rgb = np.asarray(rgb_image, dtype=np.uint8)
        preview = rgb
        overlay = _overlay_mask(rgb, mask, boxes)
        heatmap = _overlay_heatmap(rgb, heat)
        return {
            "prob_tumor": round(prob_tumor, 4),
            "prob_fake": round(prob_fake, 4),
            "has_tumor": bool(has_tumor),
            "is_fake": bool(is_fake),
            "mask_pixels": mask_pixels,
            "heatmap_mean": round(float(heat.mean()), 4),
            "bboxes": boxes,
            "reason": reason,
            "decision": _decision(has_tumor, is_fake),
            "preview_png": _png_bytes(preview),
            "overlay_png": _png_bytes(overlay),
            "heatmap_png": _png_bytes(heatmap),
        }


@lru_cache(maxsize=1)
def get_texture_predictor() -> TextureScanPredictor:
    return TextureScanPredictor()
