"""Export inference artifacts: PyTorch checkpoint, ONNX, labels, preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import (
    ARTIFACTS_DIR,
    AUGMENTATION_POLICY,
    CLASS_NAMES,
    DATASET_ID,
    DISPLAY_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
)
from .model import build_model


def export_artifacts(checkpoint: Path | None = None) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(checkpoint or (ARTIFACTS_DIR / "model.pt"))
    device = torch.device("cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    onnx_path = ARTIFACTS_DIR / "model.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    labels = {
        "class_names": list(CLASS_NAMES),
        "display_names": DISPLAY_NAMES,
        "index_to_class": {str(i): name for i, name in enumerate(CLASS_NAMES)},
    }
    preprocess = {
        "img_size": IMG_SIZE,
        "color_mode": "RGB",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "resize": [IMG_SIZE, IMG_SIZE],
        "dataset": DATASET_ID,
        "augmentation_policy": AUGMENTATION_POLICY,
    }
    (ARTIFACTS_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "preprocess.json").write_text(json.dumps(preprocess, indent=2), encoding="utf-8")
    return {
        "model_pt": str(ckpt_path),
        "model_onnx": str(onnx_path),
        "labels": str(ARTIFACTS_DIR / "labels.json"),
        "preprocess": str(ARTIFACTS_DIR / "preprocess.json"),
    }


if __name__ == "__main__":
    print(export_artifacts())
