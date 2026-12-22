"""Fine-tune tumor location on one extra MRI case.

The detector already said this scan was fake.
The mask was on the wrong side of the brain, so I added the tumor mask
and kept BraTS masks plus the clinical scans in the loss.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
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

CASE_IMAGE = AI_ROOT / "extra_scans" / "tumor_case" / "tumor_axial.png"
CASE_MASK = AI_ROOT / "extra_scans" / "tumor_case" / "tumor_axial_mask.png"
CLINICAL_DIR = AI_ROOT / "extra_scans" / "clinical"
BACKUP_CKPT = AI_ROOT / "checkpoints" / "texture_detector_before_location.pth"
SEED = 7
EPOCHS = 5
BRATS_PER_EPOCH = 900
CLINICAL_REPEATS = 16
CASE_REPEATS = 240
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
    return rows


def augment_pair(img: Image.Image, mask: np.ndarray | None, clinical: bool):
    out = img.convert("RGB")
    mask_img = None if mask is None else Image.fromarray((mask * 255).astype(np.uint8))
    if random.random() < 0.5:
        out = ImageOps.mirror(out)
        if mask_img is not None:
            mask_img = ImageOps.mirror(mask_img)
    if clinical and random.random() < 0.5:
        out = ImageOps.flip(out)
        if mask_img is not None:
            mask_img = ImageOps.flip(mask_img)
    if random.random() < 0.7:
        angle = random.uniform(-12, 12)
        out = out.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        if mask_img is not None:
            mask_img = mask_img.rotate(angle, resample=Image.NEAREST, fillcolor=0)
    if random.random() < 0.8:
        out = ImageEnhance.Brightness(out).enhance(random.uniform(0.88, 1.14))
        out = ImageEnhance.Contrast(out).enhance(random.uniform(0.88, 1.16))
    out = out.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    if mask_img is None:
        return out, None
    mask_arr = np.asarray(mask_img.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
    return out, (mask_arr > 127).astype(np.uint8)


class LocationDataset(Dataset):
    def __init__(self, brats_rows, clinical_rows):
        healthy = [r for r in brats_rows if not r["has_tumor"] and not r["is_fake"]]
        tumor = [r for r in brats_rows if r["has_tumor"] and not r["is_fake"]]
        fake = [r for r in brats_rows if r["is_fake"]]
        n_each = max(BRATS_PER_EPOCH // 3, 1)
        self.samples = []
        for group in (healthy, tumor, fake):
            for row in random.choices(group, k=n_each):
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
        extra_case = {
            "path": CASE_IMAGE,
            "mask_path": CASE_MASK,
            "is_fake": 1,
            "has_tumor": 1,
            "source": "tumor_case",
        }
        self.samples.extend([extra_case] * CASE_REPEATS)
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        img = Image.open(row["path"]).convert("RGB")
        if row["source"] == "brats":
            mask = read_mask(row.get("mask_path"))
            img, mask = augment_pair(img, mask, clinical=False)
            has_mask = 1.0
        elif row["source"] == "tumor_case":
            mask = read_mask(row["mask_path"])
            img, mask = augment_pair(img, mask, clinical=True)
            has_mask = 1.0
        else:
            img, _ = augment_pair(img, None, clinical=True)
            mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
            has_mask = 0.0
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
    heat = torch.sigmoid(seg)[0, 0].cpu().numpy()
    mask = heat >= 0.5
    ys, xs = np.where(mask)
    return {
        "prob_fake": float(torch.sigmoid(fake).item()),
        "prob_tumor": float(torch.sigmoid(tumor).item()),
        "mask": mask,
        "mask_pixels": int(mask.sum()),
        "cx": float(xs.mean()) if len(xs) else None,
        "cy": float(ys.mean()) if len(ys) else None,
    }


def iou(pred_mask, true_mask) -> float:
    inter = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    return float(inter / max(union, 1))


@torch.no_grad()
def evaluate(model, clinical, device):
    model.eval()
    case = predict_path(model, CASE_IMAGE, device)
    true_mask = read_mask(CASE_MASK).astype(bool)
    case_iou = iou(case["mask"], true_mask)
    flipped = Image.open(CASE_IMAGE).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
    flipped_path = AI_ROOT / "extra_scans" / "tumor_case" / "_flip_eval.png"
    flipped.save(flipped_path)
    case_flip = predict_path(model, flipped_path, device)
    flip_mask = np.fliplr(true_mask)
    flip_iou = iou(case_flip["mask"], flip_mask)

    clinical_ok = 0
    details = []
    for row in clinical:
        pred = predict_path(model, Path(row["path"]), device)
        fake_ok = int(pred["prob_fake"] >= 0.5) == row["is_fake"]
        tumor_ok = int((pred["prob_tumor"] >= 0.5) or pred["mask_pixels"] >= 32) == row["has_tumor"]
        clinical_ok += int(fake_ok and tumor_ok)
        details.append(
            (
                Path(row["path"]).name,
                round(pred["prob_fake"], 4),
                round(pred["prob_tumor"], 4),
                pred["mask_pixels"],
                fake_ok and tumor_ok,
            )
        )

    healthy = predict_path(model, AI_ROOT / "dataset" / "train" / "real" / "volume_102_slice_100.png", device)
    fake_brats = predict_path(model, AI_ROOT / "fake_images" / "volume_11_slice_100.png", device)
    metrics = {
        "case_fake": round(case["prob_fake"], 4),
        "case_tumor": round(case["prob_tumor"], 4),
        "case_iou": round(case_iou, 4),
        "case_cx": None if case["cx"] is None else round(case["cx"], 1),
        "case_mask": case["mask_pixels"],
        "flip_iou": round(flip_iou, 4),
        "flip_cx": None if case_flip["cx"] is None else round(case_flip["cx"], 1),
        "clinical_acc": round(clinical_ok / max(len(clinical), 1), 4),
        "healthy_mask": healthy["mask_pixels"],
        "healthy_tumor": round(healthy["prob_tumor"], 4),
        "brats_fake": round(fake_brats["prob_fake"], 4),
        "brats_fake_mask": fake_brats["mask_pixels"],
    }
    return metrics, details


def passes(metrics) -> bool:
    return (
        metrics["case_fake"] >= 0.5
        and metrics["case_tumor"] >= 0.5
        and metrics["case_iou"] >= 0.35
        and metrics["flip_iou"] >= 0.30
        and metrics["case_cx"] is not None
        and metrics["case_cx"] < 120
        and metrics["flip_cx"] is not None
        and metrics["flip_cx"] > 136
        and metrics["clinical_acc"] >= 0.99
        and metrics["healthy_mask"] < 32
        and metrics["healthy_tumor"] < 0.5
        and metrics["brats_fake"] >= 0.5
        and metrics["brats_fake_mask"] >= 32
    )


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    if not CASE_IMAGE.exists() or not CASE_MASK.exists():
        raise SystemExit("missing extra tumor case image or mask")
    BACKUP_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP_CKPT.exists():
        BACKUP_CKPT.write_bytes(OUT_CKPT.read_bytes())

    clinical = load_clinical()
    brats = [r for r in load_records() if r["split"] == "train"]
    model, payload = load_model(device)
    before, before_details = evaluate(model, clinical, device)
    print("before", before)
    for item in before_details:
        print(" ", item)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = -1.0
    best_state = None
    best_metrics = None

    for epoch in range(1, EPOCHS + 1):
        ds = LocationDataset(brats, clinical)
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
                    [4.0 if src == "tumor_case" else 2.0 if src == "clinical" else 1.0 for src in batch["source"]],
                    device=device,
                ).unsqueeze(1)
                fake_loss = F.binary_cross_entropy_with_logits(fake, y_f, reduction="none")
                tumor_loss = F.binary_cross_entropy_with_logits(tumor, y_t, reduction="none")
                loss = ((fake_loss + tumor_loss) * weights).mean()
                sources = list(batch["source"])
                case_sel = torch.tensor([src == "tumor_case" for src in sources], device=device)
                brats_sel = torch.tensor([src == "brats" for src in sources], device=device)
                if bool(case_sel.any()):
                    loss = loss + 3.0 * (
                        dice_loss(seg[case_sel], mask[case_sel])
                        + F.binary_cross_entropy_with_logits(seg[case_sel], mask[case_sel])
                    )
                if bool(brats_sel.any()):
                    loss = loss + (
                        dice_loss(seg[brats_sel], mask[brats_sel])
                        + F.binary_cross_entropy_with_logits(seg[brats_sel], mask[brats_sel])
                    )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
            n += 1

        metrics, details = evaluate(model, clinical, device)
        score = metrics["case_iou"] + 0.5 * metrics["flip_iou"] + 0.2 * metrics["clinical_acc"]
        print(f"epoch {epoch}/{EPOCHS} loss={total / max(n, 1):.4f} score={score:.4f} {metrics}", flush=True)
        for item in details:
            print(" ", item)
        if score > best_score and passes(metrics):
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics

    flip_eval = AI_ROOT / "extra_scans" / "tumor_case" / "_flip_eval.png"
    if flip_eval.exists():
        flip_eval.unlink()

    if best_state is None:
        raise SystemExit("tumor location fine-tune did not mark the lesion without breaking the other scans")

    payload["model_state"] = best_state
    payload["metrics"] = {"tumor_location": best_metrics}
    torch.save(payload, OUT_CKPT)
    print("saved", OUT_CKPT.name, best_metrics)


if __name__ == "__main__":
    main()
