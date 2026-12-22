"""Exploratory checks for the Kaggle brain tumor MRI dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .config import ARTIFACTS_DIR, CLASS_NAMES, PLOTS_DIR
from .data import build_inventory, duplicate_report, make_splits, resolve_dataset_root


def _save_bar(counts: dict, title: str, path: Path) -> None:
    labels = list(CLASS_NAMES)
    values = [counts.get(name, 0) for name in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color=["#38bdf8", "#818cf8", "#34d399", "#fbbf24"])
    ax.set_title(title)
    ax.set_ylabel("Images")
    for i, value in enumerate(values):
        ax.text(i, value + 8, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_eda(dataset_root: Path | None = None) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    root = resolve_dataset_root(dataset_root)
    inventory = build_inventory(root)
    train_df, val_df, test_df, split_info = make_splits(inventory)
    duplicates = duplicate_report(inventory)

    corrupted = inventory.loc[~inventory["ok"], ["path", "error"]].to_dict(orient="records")
    size_stats = {
        "width_min": int(inventory["width"].min()),
        "width_max": int(inventory["width"].max()),
        "height_min": int(inventory["height"].min()),
        "height_max": int(inventory["height"].max()),
        "unique_sizes": int(inventory.dropna(subset=["width"]).groupby(["width", "height"]).ngroups),
        "modes": dict(Counter(inventory["mode"].dropna())),
    }

    source_counts = {
        split: dict(Counter(inventory.loc[inventory["source_split"] == split, "label"]))
        for split in ("Training", "Testing")
    }
    _save_bar(source_counts["Training"], "Official Training class counts", PLOTS_DIR / "train_class_counts.png")
    _save_bar(source_counts["Testing"], "Official Testing class counts", PLOTS_DIR / "test_class_counts.png")

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    for col, class_name in enumerate(CLASS_NAMES):
        for row, split_name in enumerate(("Training", "Testing")):
            sample = inventory[
                (inventory["source_split"] == split_name)
                & (inventory["label"] == class_name)
                & (inventory["ok"])
            ].iloc[0]
            axes[row, col].imshow(Image.open(sample["path"]).convert("RGB"))
            axes[row, col].set_title(f"{split_name[:5]} · {class_name}", fontsize=9)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sample_grid.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(inventory["width"], inventory["height"], s=8, alpha=0.25, c="#22d3ee")
    ax.set_xlabel("Width")
    ax.set_ylabel("Height")
    ax.set_title("Raw image sizes")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "image_sizes.png", dpi=140)
    plt.close(fig)

    report = {
        "dataset_root": str(root),
        "n_images": int(len(inventory)),
        "n_ok": int(inventory["ok"].sum()),
        "n_corrupted": int((~inventory["ok"]).sum()),
        "corrupted": corrupted,
        "source_class_counts": source_counts,
        "split_class_counts": split_info["class_counts"],
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "deduped_before_split": True,
        "leakage": split_info["leakage"],
        "size_stats": size_stats,
        "duplicates": duplicates,
        "note": (
            "masoudnickparvar/brain-tumor-mri-dataset contains only real MRI "
            "class labels (glioma, meningioma, notumor, pituitary). It has no fake labels."
        ),
    }
    (ARTIFACTS_DIR / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    inventory.to_csv(ARTIFACTS_DIR / "inventory.csv", index=False)
    train_df.to_csv(ARTIFACTS_DIR / "split_train.csv", index=False)
    val_df.to_csv(ARTIFACTS_DIR / "split_val.csv", index=False)
    test_df.to_csv(ARTIFACTS_DIR / "split_test.csv", index=False)
    return report
