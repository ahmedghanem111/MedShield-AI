"""Dataset discovery, integrity checks, and PyTorch loaders."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import albumentations as A
import cv2
import imagehash
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATA_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    NUM_WORKERS,
    SEED,
    VAL_FRACTION,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_dataset_root(root: Path | None = None) -> Path:
    root = Path(root or DATA_ROOT)
    candidates = [root, root / "brain-tumor-mri-dataset"]
    for candidate in candidates:
        if (candidate / "Training").is_dir() and (candidate / "Testing").is_dir():
            return candidate
        nested = list(candidate.glob("*/Training"))
        if nested:
            parent = nested[0].parent
            if (parent / "Testing").is_dir():
                return parent
    raise FileNotFoundError(
        f"Could not find Training/ and Testing/ under {root}. "
        "Download masoudnickparvar/brain-tumor-mri-dataset first."
    )


def _iter_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def scan_split(dataset_root: Path, split_name: str) -> pd.DataFrame:
    rows = []
    split_dir = dataset_root / split_name
    for class_name in CLASS_NAMES:
        class_dir = split_dir / class_name
        for path in _iter_images(class_dir):
            rows.append(
                {
                    "path": str(path),
                    "filename": path.name,
                    "source_split": split_name,
                    "label": class_name,
                    "label_idx": CLASS_TO_IDX[class_name],
                }
            )
    extra_dirs = [
        p.name
        for p in split_dir.iterdir()
        if p.is_dir() and p.name not in CLASS_NAMES
    ] if split_dir.is_dir() else []
    frame = pd.DataFrame(rows)
    frame.attrs["extra_dirs"] = extra_dirs
    return frame


def inspect_image(path: Path) -> dict:
    info = {
        "path": str(path),
        "ok": False,
        "width": None,
        "height": None,
        "mode": None,
        "error": None,
        "md5": None,
        "ahash": None,
        "phash": None,
    }
    try:
        raw = path.read_bytes()
        info["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(path) as img:
            img.load()
            info["width"], info["height"] = img.size
            info["mode"] = img.mode
            gray = img.convert("L")
            info["ahash"] = str(imagehash.average_hash(gray))
            info["phash"] = str(imagehash.phash(gray))
        info["ok"] = True
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        info["error"] = str(exc)
    return info


def build_inventory(dataset_root: Path | None = None) -> pd.DataFrame:
    root = resolve_dataset_root(dataset_root)
    frames = [scan_split(root, "Training"), scan_split(root, "Testing")]
    inventory = pd.concat(frames, ignore_index=True)
    inspections = [inspect_image(Path(p)) for p in inventory["path"]]
    meta = pd.DataFrame(inspections)
    merged = inventory.merge(meta, on="path", how="left")
    merged.attrs["dataset_root"] = str(root)
    return merged


def duplicate_report(inventory: pd.DataFrame, near_hamming: int = 4) -> dict:
    valid = inventory[inventory["ok"]].copy()
    exact_groups = (
        valid.groupby("md5")["path"].apply(list).loc[lambda s: s.map(len) > 1]
    )
    hash_to_rows = defaultdict(list)
    for row in valid.itertuples(index=False):
        hash_to_rows[row.phash].append(
            {"path": row.path, "label": row.label, "source_split": row.source_split}
        )
    exact_phash = {k: v for k, v in hash_to_rows.items() if len(v) > 1}

    near_pairs = []
    buckets = defaultdict(list)
    for hash_hex in hash_to_rows:
        buckets[hash_hex[:4]].append(hash_hex)
    for bucket_hashes in buckets.values():
        parsed = [(h, imagehash.hex_to_hash(h)) for h in bucket_hashes]
        for i, (h1, p1) in enumerate(parsed):
            for h2, p2 in parsed[i + 1 :]:
                dist = p1 - p2
                if 0 < dist <= near_hamming:
                    near_pairs.append(
                        {
                            "phash_a": h1,
                            "phash_b": h2,
                            "hamming": int(dist),
                            "paths_a": [r["path"] for r in hash_to_rows[h1]],
                            "paths_b": [r["path"] for r in hash_to_rows[h2]],
                        }
                    )
                if len(near_pairs) >= 50:
                    break
            if len(near_pairs) >= 50:
                break
        if len(near_pairs) >= 50:
            break

    leakage = []
    for md5, paths in exact_groups.items():
        splits = set(valid.loc[valid["md5"] == md5, "source_split"])
        labels = set(valid.loc[valid["md5"] == md5, "label"])
        if len(splits) > 1 or len(labels) > 1:
            leakage.append({"md5": md5, "paths": paths, "splits": sorted(splits), "labels": sorted(labels)})

    return {
        "exact_duplicate_groups": int(len(exact_groups)),
        "exact_duplicate_examples": [
            {"md5": md5, "paths": paths[:6], "count": len(paths)}
            for md5, paths in list(exact_groups.items())[:12]
        ],
        "identical_phash_groups": int(len(exact_phash)),
        "near_duplicate_pairs_sampled": near_pairs,
        "cross_split_or_cross_label_leakage": leakage,
    }


def dedupe_by_md5(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of each exact file hash so identical images cannot leak across splits."""
    return frame.sort_values("path").drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)


def make_splits(inventory: pd.DataFrame, val_fraction: float = VAL_FRACTION, seed: int = SEED):
    clean = inventory[inventory["ok"]].copy()
    official_train = dedupe_by_md5(clean[clean["source_split"] == "Training"])
    official_test = dedupe_by_md5(clean[clean["source_split"] == "Testing"])
    train_df, val_df = train_test_split(
        official_train,
        test_size=val_fraction,
        random_state=seed,
        stratify=official_train["label"],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = official_test.reset_index(drop=True)

    def _hashes(df):
        return set(df["md5"])

    leakage = {
        "train_val_md5_overlap": sorted(_hashes(train_df) & _hashes(val_df)),
        "train_test_md5_overlap": sorted(_hashes(train_df) & _hashes(test_df)),
        "val_test_md5_overlap": sorted(_hashes(val_df) & _hashes(test_df)),
    }
    counts = {
        "train": dict(Counter(train_df["label"])),
        "val": dict(Counter(val_df["label"])),
        "test": dict(Counter(test_df["label"])),
    }
    return train_df, val_df, test_df, {"leakage": leakage, "class_counts": counts}


def train_transforms() -> A.Compose:
    return A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Rotate(limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.6),
            A.Affine(
                translate_percent={"x": (-0.04, 0.04), "y": (-0.04, 0.04)},
                scale=(0.94, 1.06),
                rotate=0,
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.6),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.25),
            A.GaussNoise(std_range=(0.01, 0.04), p=0.25),
            A.GaussianBlur(blur_limit=(3, 3), p=0.15),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def eval_transforms() -> A.Compose:
    return A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class MRIDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: A.Compose):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = np.array(Image.open(row["path"]).convert("RGB"))
        tensor = self.transform(image=image)["image"]
        return tensor, int(row["label_idx"])


def make_loaders(train_df, val_df, test_df, batch_size: int = BATCH_SIZE):
    train_loader = DataLoader(
        MRIDataset(train_df, train_transforms()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        MRIDataset(val_df, eval_transforms()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        MRIDataset(test_df, eval_transforms()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
