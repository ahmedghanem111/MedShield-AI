"""Train the 4-class MRI classifier with mixed precision and checkpointing."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from .config import (
    ARTIFACTS_DIR,
    AUGMENTATION_POLICY,
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_ID,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    IMG_SIZE,
    LR,
    SEED,
    WEIGHT_DECAY,
)
from .data import build_inventory, make_loaders, make_splits, resolve_dataset_root
from .model import build_model


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(model, loader, device) -> dict:
    model.eval()
    ys, preds = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += float(criterion(logits, labels).item()) * labels.size(0)
        pred = logits.argmax(dim=1)
        ys.extend(labels.cpu().tolist())
        preds.extend(pred.cpu().tolist())
    macro_f1 = float(f1_score(ys, preds, average="macro"))
    acc = float(np.mean(np.array(ys) == np.array(preds)))
    return {"loss": total_loss / max(len(ys), 1), "acc": acc, "macro_f1": macro_f1}


def train_classifier(
    dataset_root: Path | None = None,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    set_seed()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    root = resolve_dataset_root(dataset_root)
    inventory_path = ARTIFACTS_DIR / "inventory.csv"
    if inventory_path.exists():
        inventory = pd.read_csv(inventory_path)
    else:
        inventory = build_inventory(root)
        inventory.to_csv(inventory_path, index=False)

    train_df, val_df, test_df, split_info = make_splits(inventory)
    train_df.to_csv(ARTIFACTS_DIR / "split_train.csv", index=False)
    val_df.to_csv(ARTIFACTS_DIR / "split_val.csv", index=False)
    test_df.to_csv(ARTIFACTS_DIR / "split_test.csv", index=False)

    if any(split_info["leakage"].values()):
        raise RuntimeError(f"Split leakage detected: {split_info['leakage']}")

    train_loader, val_loader, _ = make_loaders(train_df, val_df, test_df, batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=True).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=train_df["label_idx"].to_numpy(),
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    history = []
    best_f1 = -1.0
    stale = 0
    best_path = ARTIFACTS_DIR / "model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * labels.size(0)
            seen += labels.size(0)
            progress.set_postfix(loss=running / max(seen, 1))
        scheduler.step()

        val_metrics = evaluate_loader(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)
        print(
            f"epoch {epoch}: train_loss={row['train_loss']:.4f} "
            f"val_acc={row['val_acc']:.4f} val_macro_f1={row['val_macro_f1']:.4f}"
        )

        payload = {
            "model_state": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "img_size": IMG_SIZE,
            "dataset": DATASET_ID,
            "epoch": epoch,
            "val_macro_f1": val_metrics["macro_f1"],
            "class_weights": class_weights.tolist(),
            "augmentation_policy": AUGMENTATION_POLICY,
        }
        torch.save(payload, ARTIFACTS_DIR / "model_last.pt")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            stale = 0
            torch.save(payload, best_path)
        else:
            stale += 1
            if stale >= EARLY_STOP_PATIENCE:
                print(f"early stopping at epoch {epoch}")
                break

    summary = {
        "best_val_macro_f1": best_f1,
        "history": history,
        "class_weights": class_weights.tolist(),
        "device": str(device),
        "split_sizes": split_info["class_counts"],
        "checkpoint": str(best_path),
    }
    (ARTIFACTS_DIR / "train_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    train_classifier()
