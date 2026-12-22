"""4-class tumor classifier inference. Called only after the authenticity gate."""

from __future__ import annotations

import base64
import json
import sys
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from app.core.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AI_ROOT = PROJECT_ROOT / "ai"
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from tumor_classifier.gradcam import GradCAM, overlay_cam, png_bytes, preprocess_rgb  # noqa: E402
from tumor_classifier.model import build_model  # noqa: E402


def _resolve(raw: str, default: Path) -> Path:
    value = (raw or "").strip()
    if not value:
        return default
    path = Path(value)
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[2] / path).resolve()
    return path


def classifier_ckpt() -> Path:
    return _resolve(settings.CLASSIFIER_CKPT, AI_ROOT / "tumor_classifier_artifacts" / "model.pt")


def classifier_labels() -> Path:
    return _resolve(settings.CLASSIFIER_LABELS, AI_ROOT / "tumor_classifier_artifacts" / "labels.json")


def _b64_png(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=1)
def load_classifier():
    ckpt = classifier_ckpt()
    if not ckpt.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found: {ckpt}")
    labels = json.loads(classifier_labels().read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    cam = GradCAM(model)
    return {
        "model": model,
        "device": device,
        "cam": cam,
        "class_names": labels["class_names"],
        "display_names": labels["display_names"],
        "checkpoint": ckpt.name,
    }


def classify_tumor(image: Image.Image) -> dict:
    bundle = load_classifier()
    tensor, rgb = preprocess_rgb(image)
    tensor = tensor.to(bundle["device"])
    with torch.inference_mode():
        logits = bundle["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    class_name = bundle["class_names"][pred_idx]
    cam_input = tensor.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        heat = bundle["cam"].heatmap(cam_input, class_idx=pred_idx)
    overlay = overlay_cam(rgb, heat)
    probabilities = {
        name: round(float(probs[i]), 4) for i, name in enumerate(bundle["class_names"])
    }
    return {
        "tumor_type": class_name,
        "tumor_type_label": bundle["display_names"].get(class_name, class_name),
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": probabilities,
        "gradcam": _b64_png(png_bytes(overlay)),
        "preprocessed_preview": _b64_png(png_bytes(rgb)),
        "classifier_checkpoint": bundle["checkpoint"],
    }


DISCLAIMER = (
    "Research prototype only. This output is not a clinical diagnosis and must not "
    "be used for patient care. Tumor-type labels are withheld whenever authenticity "
    "checks fail."
)
