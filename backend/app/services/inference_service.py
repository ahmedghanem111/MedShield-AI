import json
import sys
from pathlib import Path

from app.services.result_storage import store_result_image
from app.services.scan_upload import unpack_upload

AI_ROOT = Path(__file__).resolve().parents[3] / "ai"
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from medforge.scan_io import ScanReadError, load_scan_files  # noqa: E402

from app.services.authenticity_gate import assess_authenticity
from app.services.tumor_classifier import classify_tumor


def _overall_decision(has_tumor: bool, is_fake: bool, withheld: bool) -> str:
    if is_fake or withheld:
        return "Fake or tampered scan — tumor-type diagnosis withheld"
    if has_tumor:
        return "Likely real tumor"
    return "Likely healthy real scan"


def analyze_upload(audit_id: int, filename: str, content: bytes) -> dict:
    files = unpack_upload(filename, content)
    try:
        slices = load_scan_files(files)
    except ScanReadError as exc:
        raise ValueError(str(exc)) from exc

    slice_results = []
    fake_probs = []
    tumor_probs = []
    detector_name = None

    for index, scan_slice in enumerate(slices):
        image = scan_slice.image.convert("RGB")
        buffer_bytes = None
        try:
            import io

            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            buffer_bytes = buffer.getvalue()
        except OSError:
            buffer_bytes = b""

        gate = assess_authenticity(image, buffer_bytes or b"", scan_slice.name)
        prediction = dict(gate["raw_prediction"])
        detector_name = gate["detector_checkpoint"]
        store_result_image(audit_id, f"{index}_preview.png", prediction.pop("preview_png"))
        store_result_image(audit_id, f"{index}_overlay.png", prediction.pop("overlay_png"))
        store_result_image(audit_id, f"{index}_heatmap.png", prediction.pop("heatmap_png"))

        blocked = bool(gate["blocked"])
        tumor_fields = {
            "tumor_type": None,
            "tumor_type_label": None,
            "tumor_type_confidence": None,
            "tumor_type_probabilities": None,
            "diagnosis_withheld": blocked,
            "authenticity_score": gate["authenticity_score"],
        }
        if blocked:
            prediction["is_fake"] = True
            prediction["has_tumor"] = False
            prediction["decision"] = "Diagnosis withheld"
            prediction["reason"] = gate["reason"]
        else:
            classification = classify_tumor(image)
            tumor_fields.update(
                {
                    "tumor_type": classification["tumor_type"],
                    "tumor_type_label": classification["tumor_type_label"],
                    "tumor_type_confidence": classification["confidence"],
                    "tumor_type_probabilities": classification["probabilities"],
                    "diagnosis_withheld": False,
                }
            )
            gradcam_b64 = classification.get("gradcam") or ""
            if gradcam_b64.startswith("data:image/png;base64,"):
                import base64

                store_result_image(
                    audit_id,
                    f"{index}_gradcam.png",
                    base64.b64decode(gradcam_b64.split(",", 1)[1]),
                )
            if classification["tumor_type"] != "notumor":
                prediction["has_tumor"] = True
            prediction["decision"] = classification["tumor_type_label"]
            prediction["reason"] = (
                f"Authenticity passed. Predicted tumor type: {classification['tumor_type_label']}."
            )

        fake_probs.append(prediction["prob_fake"])
        tumor_probs.append(prediction["prob_tumor"])
        slice_results.append(
            {
                "index": index,
                "name": scan_slice.name,
                "source_filename": scan_slice.source_filename,
                "slice_index": scan_slice.slice_index,
                **prediction,
                **tumor_fields,
            }
        )

    fake_count = sum(1 for item in slice_results if item["is_fake"])
    tumor_count = sum(1 for item in slice_results if item["has_tumor"] and not item["diagnosis_withheld"])
    overall_is_fake = fake_count > 0
    overall_has_tumor = tumor_count > 0
    withheld = any(item["diagnosis_withheld"] for item in slice_results)
    summary = {
        "slices_count": len(slice_results),
        "fake_count": fake_count,
        "tumor_count": tumor_count,
        "overall_is_fake": overall_is_fake,
        "overall_has_tumor": overall_has_tumor,
        "overall_decision": _overall_decision(overall_has_tumor, overall_is_fake, withheld),
        "model_name": detector_name or "texture_detector_best.pth",
        "mean_fake_probability": round(sum(fake_probs) / max(len(fake_probs), 1), 4),
        "mean_tumor_probability": round(sum(tumor_probs) / max(len(tumor_probs), 1), 4),
        "diagnosis_withheld": withheld,
    }
    return {"summary": summary, "slices": slice_results}


def dump_result(result: dict) -> str:
    return json.dumps(result)
