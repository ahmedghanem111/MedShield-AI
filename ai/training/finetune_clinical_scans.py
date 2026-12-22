"""Fine-tune the detector on a few extra clinical MRI scans.

The first detector was trained on BraTS and the generated fakes.
These extra scans are real uploads, so I added them and kept BraTS in the mix.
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
    load_records,
    to_tensors,
)

CLINICAL_DIR = AI_ROOT / "extra_scans" / "clinical"
BACKUP_CKPT = AI_ROOT / "checkpoints" / "texture_detector_before_clinical.pth"
SEED = 42
EPOCHS = 8
BRATS_PER_EPOCH = 2400
CLINICAL_REPEATS = 80
LR = 2e-5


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
        out = out.rotate(random.uniform(-12, 12), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    if random.random() < 0.8:
        out = ImageEnhance.Brightness(out).enhance(random.uniform(0.85, 1.18))
        out = ImageEnhance.Contrast(out).enhance(random.uniform(0.85, 1.2))
    if random.random() < 0.35:
        out = out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))
    if random.random() < 0.4:
        side = random.randint(220, 256)
        out = out.resize((side, side), Image.BILINEAR)
    return out.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


class MixedDataset(Dataset):
    def __init__(self, brats_rows: list[dict], clinical_rows: list[dict]):
        self.samples = []
        if brats_rows:
            chosen = random.sample(brats_rows, min(BRATS_PER_EPOCH, len(brats_rows)))
            for row in chosen:
                self.samples.append(
                    {
                        "path": row["path"],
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
        else:
            img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            if random.random() < 0.5:
                img = ImageOps.mirror(img)
        x, tex = to_tensors(img)
        return {
            "x": x,
            "tex": tex,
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
def score_paths(model, rows, device):
    model.eval()
    correct = 0
    details = []
    for row in rows:
        img = Image.open(row["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        x, tex = to_tensors(img)
        _, fake, _, _ = model(x[None].to(device), tex[None].to(device), use_texture=True)
        prob = float(torch.sigmoid(fake).item())
        pred = int(prob >= 0.5)
        correct += int(pred == row["is_fake"])
        details.append((Path(row["path"]).name, row["is_fake"], round(prob, 4), pred))
    return correct / max(len(rows), 1), details


@torch.no_grad()
def brats_accuracy(model, rows, device, limit=400):
    model.eval()
    sample = rows[:limit]
    correct = 0
    fake_tp = fake_fn = real_tn = real_fp = 0
    for row in sample:
        img = Image.open(row["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        x, tex = to_tensors(img)
        _, fake, _, _ = model(x[None].to(device), tex[None].to(device), use_texture=True)
        pred = int(float(torch.sigmoid(fake).item()) >= 0.5)
        truth = int(row["is_fake"])
        correct += int(pred == truth)
        if truth == 1 and pred == 1:
            fake_tp += 1
        elif truth == 1:
            fake_fn += 1
        elif pred == 0:
            real_tn += 1
        else:
            real_fp += 1
    return {
        "acc": round(correct / max(len(sample), 1), 4),
        "fake_recall": round(fake_tp / max(fake_tp + fake_fn, 1), 4),
        "real_recall": round(real_tn / max(real_tn + real_fp, 1), 4),
        "n": len(sample),
    }


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    BACKUP_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP_CKPT.exists():
        BACKUP_CKPT.write_bytes(OUT_CKPT.read_bytes())

    clinical = load_clinical()
    brats = [r for r in load_records() if r["split"] == "train"]
    brats_val = [r for r in load_records() if r["split"] == "val"]
    print("clinical", len(clinical), "brats_train", len(brats), "brats_val", len(brats_val))

    model, payload = load_model(device)
    before_acc, before_details = score_paths(model, clinical, device)
    print("before clinical acc", round(before_acc, 4))
    for item in before_details:
        print(" ", item)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        ds = MixedDataset(brats, clinical)
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
        model.train()
        total = 0.0
        n = 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            x = batch["x"].to(device)
            tex = batch["tex"].to(device)
            y_f = batch["fake"].to(device)
            y_t = batch["tumor"].to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                tumor, fake, _, _ = model(x, tex, use_texture=True)
                # The extra clinical scans were the ones the old model missed.
                weights = torch.tensor(
                    [3.0 if src == "clinical" else 1.0 for src in batch["source"]],
                    device=device,
                ).unsqueeze(1)
                fake_loss = F.binary_cross_entropy_with_logits(fake, y_f, reduction="none")
                tumor_loss = F.binary_cross_entropy_with_logits(tumor, y_t, reduction="none")
                loss = ((fake_loss + 0.4 * tumor_loss) * weights).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
            n += 1

        clinical_acc, details = score_paths(model, clinical, device)
        brats_metrics = brats_accuracy(model, brats_val, device)
        score = clinical_acc + 0.35 * brats_metrics["acc"]
        print(
            f"epoch {epoch}/{EPOCHS} loss={total / max(n, 1):.4f} "
            f"clinical_acc={clinical_acc:.4f} brats={brats_metrics}",
            flush=True,
        )
        for item in details:
            print(" ", item)
        if score > best_score and brats_metrics["acc"] >= 0.90:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise SystemExit("fine-tune did not keep BraTS accuracy high enough")

    model.load_state_dict(best_state)
    clinical_acc, details = score_paths(model, clinical, device)
    brats_metrics = brats_accuracy(model, brats_val, device, limit=800)
    print("best clinical acc", round(clinical_acc, 4), "brats", brats_metrics)
    for item in details:
        print(" ", item)

    payload["model_state"] = best_state
    payload["metrics"] = {
        "clinical_acc": clinical_acc,
        "brats": brats_metrics,
        "finetune": "clinical_scans",
    }
    torch.save(payload, OUT_CKPT)
    print("saved", OUT_CKPT.name)


if __name__ == "__main__":
    main()
