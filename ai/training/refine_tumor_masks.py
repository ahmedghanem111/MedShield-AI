"""Second pass after the clinical fine-tune.

Fake detection on the extra scans was already good.
Healthy BraTS slices started getting false tumor marks, so I put the masks
back in the loss and kept the clinical labels as they are.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from train_texture_aware_detector import (
    IMG_SIZE,
    OUT_CKPT,
    TextureAwareDetector,
    dice_loss,
    load_records,
    read_mask,
    to_tensors,
)

CLINICAL_DIR = AI_ROOT / "extra_scans" / "clinical"
BACKUP_CKPT = AI_ROOT / "checkpoints" / "texture_detector_before_clinical.pth"
SEED = 42
EPOCHS = 4
BRATS_PER_EPOCH = 1600
CLINICAL_REPEATS = 36
LR = 1e-5


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def label_clinical(path: Path) -> dict:
    name = path.name.lower()
    is_fake = name.startswith("fake")
    has_tumor = is_fake or name.startswith("real4") or name.startswith("real5")
    return {
        "path": path,
        "mask_path": None,
        "is_fake": int(is_fake),
        "has_tumor": int(has_tumor),
        "source": "clinical",
    }


def load_clinical() -> list[dict]:
    rows = []
    for path in sorted(CLINICAL_DIR.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        rows.append(label_clinical(path))
    if len(rows) < 8:
        raise SystemExit("extra_scans/clinical does not contain the labeled MRI set")
    return rows


def augment_clinical(img: Image.Image) -> Image.Image:
    out = img.convert("RGB")
    if random.random() < 0.5:
        out = ImageOps.mirror(out)
    if random.random() < 0.5:
        out = ImageOps.flip(out)
    if random.random() < 0.7:
        out = out.rotate(random.uniform(-10, 10), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    if random.random() < 0.8:
        out = ImageEnhance.Brightness(out).enhance(random.uniform(0.88, 1.15))
        out = ImageEnhance.Contrast(out).enhance(random.uniform(0.88, 1.18))
    if random.random() < 0.3:
        out = out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.7)))
    return out.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def augment_brats(img: Image.Image, mask: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    out = img.convert("RGB")
    if random.random() < 0.5:
        out = ImageOps.mirror(out)
        mask = np.fliplr(mask).copy()
    return out.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), mask


class MaskDataset(Dataset):
    def __init__(self, brats_rows: list[dict], clinical_rows: list[dict]):
        healthy = [r for r in brats_rows if not r["has_tumor"] and not r["is_fake"]]
        tumor = [r for r in brats_rows if r["has_tumor"] and not r["is_fake"]]
        fake = [r for r in brats_rows if r["is_fake"]]
        n_each = max(BRATS_PER_EPOCH // 3, 1)
        chosen = []
        for group in (healthy, tumor, fake):
            if not group:
                continue
            chosen.extend(random.choices(group, k=min(n_each, max(len(group), n_each))))
        self.samples = []
        for row in chosen:
            self.samples.append(
                {
                    "path": row["path"],
                    "mask_path": row.get("mask_path"),
                    "is_fake": row["is_fake"],
                    "has_tumor": row["has_tumor"],
                    "source": "brats",
                }
            )
        for _ in range(CLINICAL_REPEATS):
            self.samples.extend(clinical_rows)
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        img = Image.open(row["path"]).convert("RGB")
        if row["source"] == "clinical":
            img = augment_clinical(img)
            mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
            has_mask = 0.0
        else:
            mask = read_mask(row.get("mask_path"))
            img, mask = augment_brats(img, mask)
            has_mask = 1.0
        x, tex = to_tensors(img)
        return {
            "x": x,
            "tex": tex,
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "has_mask": torch.tensor([has_mask], dtype=torch.float32),
            "fake": torch.tensor([row["is_fake"]], dtype=torch.float32),
            "tumor": torch.tensor([row["has_tumor"]], dtype=torch.float32),
            "source": row["source"],
        }


def load_model(device):
    model = TextureAwareDetector().to(device)
    payload = torch.load(OUT_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    return model, payload


@torch.no_grad()
def predict_path(model, path: Path, device):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x, tex = to_tensors(img)
    tumor, fake, seg, _ = model(x[None].to(device), tex[None].to(device), use_texture=True)
    prob_tumor = float(torch.sigmoid(tumor).item())
    prob_fake = float(torch.sigmoid(fake).item())
    mask_pixels = int((torch.sigmoid(seg)[0, 0] >= 0.5).sum().item())
    has_tumor = prob_tumor >= 0.5 or mask_pixels >= 32
    return {
        "prob_fake": prob_fake,
        "prob_tumor": prob_tumor,
        "mask_pixels": mask_pixels,
        "is_fake": prob_fake >= 0.5,
        "has_tumor": has_tumor,
    }


@torch.no_grad()
def evaluate(model, clinical, brats_val, device):
    model.eval()
    clinical_ok = 0
    clinical_details = []
    for row in clinical:
        pred = predict_path(model, Path(row["path"]), device)
        fake_ok = int(pred["is_fake"]) == row["is_fake"]
        tumor_ok = int(pred["has_tumor"]) == row["has_tumor"]
        clinical_ok += int(fake_ok and tumor_ok)
        clinical_details.append(
            (
                Path(row["path"]).name,
                row["is_fake"],
                round(pred["prob_fake"], 4),
                row["has_tumor"],
                round(pred["prob_tumor"], 4),
                pred["mask_pixels"],
                fake_ok and tumor_ok,
            )
        )

    healthy = [r for r in brats_val if not r["has_tumor"] and not r["is_fake"]]
    fake_rows = [r for r in brats_val if r["is_fake"]]
    tumor_rows = [r for r in brats_val if r["has_tumor"] and not r["is_fake"]]
    rng = random.Random(0)
    sample = rng.sample(healthy, min(40, len(healthy)))
    sample += rng.sample(fake_rows, min(40, len(fake_rows)))
    sample += rng.sample(tumor_rows, min(40, len(tumor_rows)))

    fake_ok = tumor_ok = 0
    healthy_fp = healthy_n = 0
    fake_hit = fake_n = 0
    for row in sample:
        pred = predict_path(model, Path(row["path"]), device)
        fake_ok += int(int(pred["is_fake"]) == row["is_fake"])
        tumor_ok += int(int(pred["has_tumor"]) == row["has_tumor"])
        if not row["has_tumor"]:
            healthy_n += 1
            healthy_fp += int(pred["has_tumor"])
        if row["is_fake"]:
            fake_n += 1
            fake_hit += int(pred["is_fake"])

    probe = predict_path(model, AI_ROOT / "dataset" / "train" / "real" / "volume_102_slice_100.png", device)
    n = max(len(sample), 1)
    metrics = {
        "clinical_acc": round(clinical_ok / max(len(clinical), 1), 4),
        "brats_fake_acc": round(fake_ok / n, 4),
        "brats_tumor_acc": round(tumor_ok / n, 4),
        "healthy_fp": healthy_fp,
        "healthy_n": healthy_n,
        "fake_recall": round(fake_hit / max(fake_n, 1), 4),
        "volume_102_tumor": probe["has_tumor"],
        "volume_102_mask": probe["mask_pixels"],
        "n": len(sample),
    }
    return metrics, clinical_details


def passes(metrics, details) -> bool:
    names = {item[0]: item for item in details}
    fake_ok = all(item[6] for item in details if item[1] == 1)
    real_fake_ok = all(item[2] < 0.5 for item in details if item[1] == 0)
    healthy_clinical = all(
        names[name][4] < 0.5 and names[name][5] < 32
        for name in ("real1.png", "real2.png", "real3.png")
        if name in names
    )
    return (
        fake_ok
        and real_fake_ok
        and healthy_clinical
        and metrics["clinical_acc"] >= 0.99
        and metrics["brats_fake_acc"] >= 0.90
        and metrics["fake_recall"] >= 0.90
        and metrics["healthy_fp"] <= 8
        and not metrics["volume_102_tumor"]
    )


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    if not BACKUP_CKPT.exists():
        raise SystemExit("missing checkpoints/texture_detector_before_clinical.pth")

    clinical = load_clinical()
    records = load_records()
    brats = [r for r in records if r["split"] == "train"]
    brats_val = [r for r in records if r["split"] == "val"]
    print("clinical", len(clinical), "brats_train", len(brats), "brats_val", len(brats_val))

    model, payload = load_model(device)
    before, before_details = evaluate(model, clinical, brats_val, device)
    print("before", before)
    for item in before_details:
        print(" ", item)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = -1.0
    best_state = None
    best_metrics = None

    for epoch in range(1, EPOCHS + 1):
        ds = MaskDataset(brats, clinical)
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
        model.train()
        total = 0.0
        n = 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            x = batch["x"].to(device)
            tex = batch["tex"].to(device)
            mask = batch["mask"].to(device)
            y_f = batch["fake"].to(device)
            y_t = batch["tumor"].to(device)
            has_mask = batch["has_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                tumor, fake, seg, _ = model(x, tex, use_texture=True)
                weights = torch.tensor(
                    [3.0 if src == "clinical" else 1.0 for src in batch["source"]],
                    device=device,
                ).unsqueeze(1)
                fake_loss = F.binary_cross_entropy_with_logits(fake, y_f, reduction="none")
                tumor_loss = F.binary_cross_entropy_with_logits(tumor, y_t, reduction="none")
                loss = ((fake_loss + tumor_loss) * weights).mean()
                if float(has_mask.sum()) > 0:
                    loss = loss + 0.8 * (
                        dice_loss(seg, mask) + F.binary_cross_entropy_with_logits(seg, mask)
                    )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
            n += 1

        metrics, details = evaluate(model, clinical, brats_val, device)
        score = (
            metrics["clinical_acc"]
            + 0.4 * metrics["brats_fake_acc"]
            + 0.3 * metrics["brats_tumor_acc"]
            + 0.2 * metrics["fake_recall"]
            - 0.02 * metrics["healthy_fp"]
            - (0.15 if metrics["volume_102_tumor"] else 0.0)
        )
        print(
            f"epoch {epoch}/{EPOCHS} loss={total / max(n, 1):.4f} score={score:.4f} {metrics}",
            flush=True,
        )
        for item in details:
            print(" ", item)
        if score > best_score and passes(metrics, details):
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics

    if best_state is None:
        raise SystemExit("mask pass did not keep clinical fakes and healthy BraTS slices stable")

    payload["model_state"] = best_state
    payload["metrics"] = {
        "refine": "clinical_scans_and_brats_masks",
        "brats": best_metrics,
    }
    torch.save(payload, OUT_CKPT)
    print("saved", OUT_CKPT.name, best_metrics)


if __name__ == "__main__":
    main()
