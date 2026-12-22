"""Gated MRI analysis: authenticity first, tumor type only if the slice is real."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from app.core.config import settings
from app.core.security import get_current_user_id
from app.services.authenticity_gate import assess_authenticity
from app.services.tumor_classifier import DISCLAIMER, classify_tumor, load_classifier

router = APIRouter(prefix="/api/analyze", tags=["Analyze"])

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples"
ALLOWED_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}


def _read_image(upload: UploadFile, content: bytes) -> Image.Image:
    max_bytes = int(settings.ANALYZE_MAX_UPLOAD_MB * 1024 * 1024)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.ANALYZE_MAX_UPLOAD_MB:g} MB",
        )
    if upload.content_type and upload.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Upload a PNG or JPEG MRI image")
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image") from exc


@router.get("/health")
def analyze_health(_user_id: int = Depends(get_current_user_id)) -> dict:
    classifier_ready = False
    try:
        load_classifier()
        classifier_ready = True
    except Exception:
        classifier_ready = False
    return {"ok": True, "classifier_ready": classifier_ready}


@router.get("/samples")
def list_samples(_user_id: int = Depends(get_current_user_id)) -> dict:
    items = []
    if SAMPLES_DIR.exists():
        for path in sorted(SAMPLES_DIR.rglob("*")):
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append(
                    {
                        "id": path.stem,
                        "kind": path.parent.name,
                        "filename": path.name,
                        "url": f"/api/analyze/samples/{path.parent.name}/{path.name}",
                    }
                )
    return {"samples": items}


@router.get("/samples/{kind}/{filename}")
def get_sample(
    kind: str,
    filename: str,
    _user_id: int = Depends(get_current_user_id),
):
    path = (SAMPLES_DIR / kind / filename).resolve()
    if SAMPLES_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(path)


@router.post("")
@router.post("/")
async def analyze(
    file: UploadFile = File(...),
    _user_id: int = Depends(get_current_user_id),
) -> dict:
    content = await file.read()
    image = _read_image(file, content)
    gate = assess_authenticity(image, content, file.filename or "upload.png")

    base = {
        "filename": file.filename,
        "disclaimer": DISCLAIMER,
        "authenticity_score": gate["authenticity_score"],
        "prob_fake": gate["prob_fake"],
        "authenticity_threshold": gate["threshold"],
        "reason": gate["reason"],
        "original": gate["original"],
        "preview": gate["preview"],
        "heatmap": gate["heatmap"],
        "mask": gate["mask"],
        "overlay": gate["overlay"],
        "bboxes": gate["bboxes"],
        "detector_checkpoint": gate["detector_checkpoint"],
    }

    if gate["blocked"]:
        return {
            **base,
            "status": "fake_detected",
            "is_fake": True,
            "tumor_type": None,
            "tumor_type_label": None,
            "probabilities": None,
            "confidence": None,
            "gradcam": None,
            "diagnosis_withheld": True,
        }

    classification = classify_tumor(image)
    return {
        **base,
        "status": "classified",
        "is_fake": False,
        "diagnosis_withheld": False,
        **classification,
    }
