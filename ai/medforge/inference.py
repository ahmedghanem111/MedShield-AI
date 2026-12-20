"""Load the model and run it on one image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import MedForgeMultiTask
from .preprocess import INPUT_MEAN, INPUT_STD, rgb_to_4ch_tensor

IMAGENET_MEAN = INPUT_MEAN[:3]
IMAGENET_STD = INPUT_STD[:3]

DEFAULT_CKPT_CANDIDATES = (
    "medforge_multitask_best.pth",
    "checkpoints/medforge_multitask_best.pth",
)

# smallest mask area that counts as a tumor
MIN_SEG_PIXELS = 32


@dataclass
class PredictionResult:
    p_tumor: float
    p_fake: float
    has_tumor: bool
    is_fake: bool
    decision: str
    original: np.ndarray
    tumor_overlay: np.ndarray
    authenticity_overlay: np.ndarray
    segmentation_overlay: np.ndarray


class GradCAM:
    """Spatial explanation only — do not use its logits for final decisions."""

    def __init__(self, model: MedForgeMultiTask, target_layer: torch.nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def heatmap(self, x: torch.Tensor, head: str = "tumor") -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        tumor_logit, fake_logit, _ = self.model(x)
        score = tumor_logit if head == "tumor" else fake_logit
        score.sum().backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return cam.detach()


def resolve_checkpoint(path: Optional[Union[str, Path]] = None) -> Path:
    if path is not None and str(path).strip():
        ckpt = Path(str(path).strip())
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return ckpt

    root = Path(__file__).resolve().parents[1]
    for rel in DEFAULT_CKPT_CANDIDATES:
        candidate = root / rel
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find medforge_multitask_best.pth. "
        "Place it under ai/ or ai/checkpoints/."
    )


def _decision(has_tumor: bool, is_fake: bool) -> str:
    if has_tumor and not is_fake:
        return "Likely real tumor"
    if has_tumor and is_fake:
        return "Likely synthetic / AI-generated tumor"
    if not has_tumor and is_fake:
        return "Suspicious authenticity (no clear tumor)"
    return "Likely healthy real scan"


def _overlay_heatmap(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = np.clip(heat.astype(np.float32), 0.0, 1.0)
    cmap = np.zeros((*heat.shape, 3), dtype=np.float32)
    cmap[..., 0] = heat
    cmap[..., 1] = heat * 0.35
    cmap[..., 2] = 1.0 - heat
    base = rgb.astype(np.float32)
    if base.max() > 1.5:
        base = base / 255.0
    out = (1.0 - alpha) * base + alpha * cmap
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    tint = np.zeros((*mask.shape, 3), dtype=np.float32)
    tint[..., 0] = mask
    base = rgb.astype(np.float32)
    if base.max() > 1.5:
        base = base / 255.0
    out = (1.0 - alpha * mask[..., None]) * base + (alpha * mask[..., None]) * tint
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def _to_pil(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 1) if arr.max() <= 1.5 else np.clip(arr, 0, 255)
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.5 else arr.astype(np.uint8)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _scalar_prob(t: torch.Tensor) -> float:
    """Extract a single probability from a [B,1] or [B] logit/prob tensor."""
    return float(torch.sigmoid(t).reshape(-1)[0].detach().cpu().item())


class MedForgePredictor:
    def __init__(
        self,
        checkpoint: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt_path = resolve_checkpoint(checkpoint)
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.img_size = int(payload.get("img_size", 256))
        self.mean = list(payload.get("mean", INPUT_MEAN))
        self.std = list(payload.get("std", INPUT_STD))
        if len(self.mean) == 3:
            self.mean = self.mean + [INPUT_MEAN[3]]
            self.std = self.std + [INPUT_STD[3]]
        thresholds = payload.get("thresholds") or {}
        self.thr_tumor = float(thresholds.get("tumor", 0.5))
        self.thr_fake = float(thresholds.get("fake", 0.5))
        self.checkpoint_path = ckpt_path
        self.metrics = payload.get("metrics")

        self.model = MedForgeMultiTask(pretrained=False).to(self.device)
        missing, unexpected = self.model.load_state_dict(payload["model_state"], strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch missing={missing} unexpected={unexpected}")
        self.model.eval()

        self.cam = GradCAM(self.model, self.model.layer4)

    def _denorm(self, tensor: torch.Tensor) -> np.ndarray:
        img = tensor.detach().cpu().float().numpy()
        # show the color image only
        for c in range(3):
            img[c] = img[c] * self.std[c] + self.mean[c]
        return np.clip(img[:3].transpose(1, 2, 0), 0.0, 1.0)

    def _forward_scores(self, x: torch.Tensor):
        """Get the tumor, fake, and mask scores."""
        with torch.inference_mode():
            tumor_logit, fake_logit, seg_logit = self.model(x)
            p_tumor_cls = _scalar_prob(tumor_logit)
            p_fake = _scalar_prob(fake_logit)
            seg_prob = torch.sigmoid(seg_logit)[0, 0].detach().cpu().numpy()
        return p_tumor_cls, p_fake, seg_prob

    def _fuse_tumor_decision(self, p_tumor_cls: float, seg_prob: np.ndarray):
        """A tumor is present if the classifier or the mask says so."""
        binary = seg_prob >= 0.5
        seg_pixels = int(binary.sum())
        p_seg = float(seg_prob.max()) if seg_prob.size else 0.0
        seg_positive = seg_pixels >= MIN_SEG_PIXELS
        classifier_positive = p_tumor_cls >= self.thr_tumor

        has_tumor = classifier_positive or seg_positive
        p_tumor = max(p_tumor_cls, p_seg) if has_tumor else p_tumor_cls
        return p_tumor, has_tumor, p_seg, seg_pixels

    def predict(self, image: Union[str, Path, Image.Image, np.ndarray]) -> PredictionResult:
        pil = _to_pil(image).resize((self.img_size, self.img_size), Image.BILINEAR)
        tensor = rgb_to_4ch_tensor(pil, mean=self.mean, std=self.std)
        x = tensor.unsqueeze(0).to(self.device)

        # scores first
        p_tumor_cls, p_fake, seg_prob = self._forward_scores(x)
        p_tumor, has_tumor, p_seg, seg_pixels = self._fuse_tumor_decision(p_tumor_cls, seg_prob)
        is_fake = p_fake >= self.thr_fake

        # heatmaps after the scores
        x_cam = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            heat_t = self.cam.heatmap(x_cam, head="tumor")[0, 0].cpu().numpy()
            heat_f = self.cam.heatmap(x_cam, head="fake")[0, 0].cpu().numpy()

        rgb = self._denorm(tensor)
        decision = _decision(has_tumor, is_fake)

        return PredictionResult(
            p_tumor=float(p_tumor),
            p_fake=float(p_fake),
            has_tumor=bool(has_tumor),
            is_fake=bool(is_fake),
            decision=decision,
            original=(rgb * 255).astype(np.uint8),
            tumor_overlay=_overlay_heatmap(rgb, heat_t),
            authenticity_overlay=_overlay_heatmap(rgb, heat_f),
            segmentation_overlay=_overlay_mask(rgb, seg_prob),
        )
