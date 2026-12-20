import json
import sys
from pathlib import Path

from app.services.result_storage import store_result_image
from app.services.scan_upload import unpack_upload

AI_ROOT = Path(__file__).resolve().parents[3] / "ai"
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from medforge.scan_io import ScanReadError, load_scan_files  # noqa: E402
from medforge.texture_inference import get_texture_predictor  # noqa: E402


def _overall_decision(has_tumor: bool, is_fake: bool) -> str:
    if has_tumor and not is_fake:
        return "Likely real tumor"
    if has_tumor and is_fake:
        return "Likely synthetic or edited tumor"
    if not has_tumor and is_fake:
        return "Suspicious authenticity"
    return "Likely healthy real scan"


def analyze_upload(audit_id: int, filename: str, content: bytes) -> dict:
    files = unpack_upload(filename, content)
    try:
        slices = load_scan_files(files)
    except ScanReadError as exc:
        raise ValueError(str(exc)) from exc

    predictor = get_texture_predictor()
    slice_results = []
    fake_probs = []
    tumor_probs = []

    for index, scan_slice in enumerate(slices):
        prediction = predictor.predict_slice(scan_slice.image)
        store_result_image(audit_id, f"{index}_preview.png", prediction.pop("preview_png"))
        store_result_image(audit_id, f"{index}_overlay.png", prediction.pop("overlay_png"))
        store_result_image(audit_id, f"{index}_heatmap.png", prediction.pop("heatmap_png"))
        fake_probs.append(prediction["prob_fake"])
        tumor_probs.append(prediction["prob_tumor"])
        slice_results.append(
            {
                "index": index,
                "name": scan_slice.name,
                "source_filename": scan_slice.source_filename,
                "slice_index": scan_slice.slice_index,
                **prediction,
            }
        )

    fake_count = sum(1 for item in slice_results if item["is_fake"])
    tumor_count = sum(1 for item in slice_results if item["has_tumor"])
    overall_is_fake = fake_count > 0
    overall_has_tumor = tumor_count > 0
    summary = {
        "slices_count": len(slice_results),
        "fake_count": fake_count,
        "tumor_count": tumor_count,
        "overall_is_fake": overall_is_fake,
        "overall_has_tumor": overall_has_tumor,
        "overall_decision": _overall_decision(overall_has_tumor, overall_is_fake),
        "model_name": predictor.checkpoint_path.name,
        "mean_fake_probability": round(sum(fake_probs) / max(len(fake_probs), 1), 4),
        "mean_tumor_probability": round(sum(tumor_probs) / max(len(tumor_probs), 1), 4),
    }
    return {"summary": summary, "slices": slice_results}


def dump_result(result: dict) -> str:
    return json.dumps(result)
