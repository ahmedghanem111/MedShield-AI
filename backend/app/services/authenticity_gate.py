"""Authenticity gate using the existing texture detector and optional sidecar."""

from __future__ import annotations

import base64
import io
import sys
from functools import lru_cache
from pathlib import Path

import requests
from PIL import Image

from app.core.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AI_ROOT = PROJECT_ROOT / "ai"
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))


def _resolve_ckpt() -> Path:
    raw = (settings.TEXTURE_DETECTOR_CKPT or "").strip()
    if raw:
        path = Path(raw)
        if not path.is_absolute():
            path = (Path(__file__).resolve().parents[2] / path).resolve()
        return path
    return AI_ROOT / "texture_detector_best.pth"


def _b64_png(data: bytes | None) -> str | None:
    if not data:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _pil_png_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return _b64_png(buffer.getvalue()) or ""


@lru_cache(maxsize=1)
def get_detector():
    from medforge.texture_inference import TextureScanPredictor

    return TextureScanPredictor(checkpoint=_resolve_ckpt())


def _sidecar_check(image_bytes: bytes, filename: str) -> dict | None:
    sidecar_url = (settings.FORENSIC_SIDECAR_URL or "").strip()
    if not sidecar_url:
        return None
    response = requests.post(
        sidecar_url,
        files={"file": (filename, image_bytes, "application/octet-stream")},
        timeout=settings.FORENSIC_SIDECAR_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    is_fake = bool(payload.get("is_fake"))
    authenticity = payload.get("authenticity_score")
    if authenticity is None and payload.get("prob_fake") is not None:
        authenticity = 1.0 - float(payload["prob_fake"])
    return {
        "source": "forensic_sidecar",
        "is_fake": is_fake,
        "prob_fake": payload.get("prob_fake"),
        "authenticity_score": authenticity,
        "reason": payload.get("reason") or "Forensic sidecar flagged this slice.",
        "heatmap": payload.get("heatmap"),
        "mask": payload.get("mask"),
        "bboxes": payload.get("bboxes") or [],
        "overlay": payload.get("overlay") or payload.get("heatmap"),
    }


def assess_authenticity(image: Image.Image, image_bytes: bytes, filename: str) -> dict:
    sidecar = None
    sidecar_error = None
    if (settings.FORENSIC_SIDECAR_URL or "").strip():
        try:
            sidecar = _sidecar_check(image_bytes, filename)
        except Exception as exc:  # noqa: BLE001
            sidecar_error = str(exc)

    detector = get_detector()
    prediction = detector.predict_slice(image)
    prob_fake = float(prediction["prob_fake"])
    authenticity_score = round(1.0 - prob_fake, 4)
    detector_fake = bool(prediction["is_fake"]) or prob_fake >= settings.FAKE_PROB_THRESHOLD
    below_threshold = authenticity_score < settings.AUTHENTICITY_THRESHOLD
    sidecar_fake = bool(sidecar and sidecar.get("is_fake"))
    sidecar_low = bool(
        sidecar
        and sidecar.get("authenticity_score") is not None
        and float(sidecar["authenticity_score"]) < settings.AUTHENTICITY_THRESHOLD
    )
    blocked = detector_fake or below_threshold or sidecar_fake or sidecar_low

    reasons = []
    if detector_fake:
        reasons.append(prediction.get("reason") or "The texture detector marked this slice as fake.")
    if below_threshold:
        reasons.append(
            f"Authenticity score {authenticity_score:.2f} is below the safe threshold "
            f"{settings.AUTHENTICITY_THRESHOLD:.2f}."
        )
    if sidecar_fake or sidecar_low:
        reasons.append(sidecar.get("reason") or "The forensic sidecar rejected this slice.")
    if sidecar_error:
        reasons.append(f"Forensic sidecar was configured but failed: {sidecar_error}")
        blocked = True

    return {
        "blocked": blocked,
        "is_fake": bool(detector_fake or sidecar_fake or below_threshold or sidecar_low),
        "prob_fake": round(prob_fake, 4),
        "prob_tumor": prediction.get("prob_tumor"),
        "has_tumor": prediction.get("has_tumor"),
        "authenticity_score": authenticity_score,
        "threshold": settings.AUTHENTICITY_THRESHOLD,
        "reason": " ".join(reasons) if reasons else prediction.get("reason"),
        "bboxes": prediction.get("bboxes") or [],
        "heatmap": _b64_png(prediction.get("heatmap_png")),
        "mask": _b64_png(prediction.get("overlay_png")),
        "overlay": _b64_png(prediction.get("overlay_png")),
        "preview": _b64_png(prediction.get("preview_png")),
        "original": _pil_png_b64(image),
        "detector_checkpoint": detector.checkpoint_path.name,
        "raw_prediction": prediction,
        "sidecar": sidecar,
        "sidecar_error": sidecar_error,
    }
