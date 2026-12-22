"""Full test-set evaluation and Grad-CAM examples."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from .config import ARTIFACTS_DIR, CLASS_NAMES, PLOTS_DIR
from .data import MRIDataset, eval_transforms, make_loaders
from .gradcam import GradCAM, overlay_cam, preprocess_rgb
from .model import build_model


def load_checkpoint(path: Path | None = None, device: torch.device | None = None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(path or (ARTIFACTS_DIR / "model.pt"))
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload, device


@torch.no_grad()
def collect_predictions(model, loader, device):
    ys, preds, probs = [], [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        preds.extend(prob.argmax(axis=1).tolist())
        ys.extend(labels.numpy().tolist())
        probs.append(prob)
    return np.array(ys), np.array(preds), np.concatenate(probs, axis=0)


def evaluate_test_set(checkpoint: Path | None = None) -> dict:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(ARTIFACTS_DIR / "split_test.csv")
    val_df = pd.read_csv(ARTIFACTS_DIR / "split_val.csv")
    train_df = pd.read_csv(ARTIFACTS_DIR / "split_train.csv")
    _, _, test_loader = make_loaders(train_df, val_df, test_df)
    model, payload, device = load_checkpoint(checkpoint)
    y_true, y_pred, y_prob = collect_predictions(model, test_loader, device)

    report = classification_report(
        y_true, y_pred, target_names=list(CLASS_NAMES), output_dict=True, digits=4
    )
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=list(CLASS_NAMES)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    y_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    roc_auc = {}
    pr_auc = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[name] = float(roc_auc_score(y_bin[:, i], y_prob[:, i]))
        pr_auc[name] = float(average_precision_score(y_bin[:, i], y_prob[:, i]))
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc[name]:.3f})")
        axes[1].plot(rec, prec, label=f"{name} ({pr_auc[name]:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axes[0].set_title("One-vs-rest ROC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=8)
    axes[1].set_title("One-vs-rest PR")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_pr.png", dpi=140)
    plt.close(fig)

    cam = GradCAM(model)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for col, class_name in enumerate(CLASS_NAMES):
        sample = test_df[test_df["label"] == class_name].iloc[0]
        image = Image.open(sample["path"]).convert("RGB")
        tensor, rgb = preprocess_rgb(image)
        tensor = tensor.to(device).requires_grad_(True)
        with torch.enable_grad():
            heat = cam.heatmap(tensor, class_idx=int(sample["label_idx"]))
        overlay = overlay_cam(rgb, heat)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(class_name, fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].imshow(overlay)
        axes[1, col].set_title("Grad-CAM", fontsize=9)
        axes[1, col].axis("off")
        Image.fromarray(overlay).save(PLOTS_DIR / f"gradcam_{class_name}.png")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gradcam_grid.png", dpi=140)
    plt.close(fig)

    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": {
            name: {
                "precision": report[name]["precision"],
                "recall": report[name]["recall"],
                "f1": report[name]["f1-score"],
                "support": report[name]["support"],
            }
            for name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr": roc_auc,
        "pr_auc_ovr": pr_auc,
        "n_test": int(len(y_true)),
        "checkpoint_epoch": payload.get("epoch"),
        "dataset": payload.get("dataset"),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
