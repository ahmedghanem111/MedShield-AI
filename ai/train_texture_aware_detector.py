"""Train and run a texture-aware real/fake MRI detector.

Uses the real slices and the fake slices from both generators.
The old generation notebook is not used here.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

AI_ROOT = Path(__file__).resolve().parent
META_CSV = AI_ROOT / "multitask_dataset" / "metadata_multigen.csv"
TUMOR_INDEX = AI_ROOT / "real_tumor_cache" / "index.json"
OLD_CKPT = AI_ROOT / "medforge_multitask_best.pth"
OUT_CKPT = AI_ROOT / "texture_detector_best.pth"
REPORT_JSON = AI_ROOT / "texture_detector_report.json"

IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 4
LOGO_EPOCHS = 2
LR = 5e-5
SAMPLES_PER_EPOCH = 6000
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def srm_maps(gray: np.ndarray) -> np.ndarray:
    """Three fixed high-pass filters. Output is HxWx3 in about [-1, 1]."""
    g = gray.astype(np.float32)
    k1 = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32) - cv2.GaussianBlur(
        np.eye(3, dtype=np.float32), (0, 0), 0.8
    )
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    blur = cv2.GaussianBlur(g, (0, 0), 1.2)
    residual = g - blur
    local = g - cv2.blur(g, (9, 9))
    maps = np.stack([residual / 32.0, lap / 32.0, local / 32.0], axis=-1)
    return np.clip(maps, -1.0, 1.0).astype(np.float32)


class TextureBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor):
        feat = self.net(x)
        vec = self.pool(feat).flatten(1)
        return feat, vec


class SavedBackbone(nn.Module):
    """Same 3-channel ResNet-50 heads as the trained detector."""

    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        def cls_head():
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(2048, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
            )

        self.tumor_head = cls_head()
        self.fake_head = cls_head()
        self.seg_head = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )


class TextureAwareDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SavedBackbone()
        self.texture = TextureBranch()
        self.fake_fuse = nn.Sequential(
            nn.Linear(2048 + 64, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        self.seg_fuse = nn.Conv2d(64, 1, kernel_size=1)

    def load_old_backbone(self, path: Path, device: torch.device) -> None:
        payload = torch.load(path, map_location=device, weights_only=False)
        state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
        self.backbone.load_state_dict(state, strict=True)

    def forward(self, x: torch.Tensor, tex: torch.Tensor, use_texture: bool = True):
        h, w = x.shape[2], x.shape[3]
        b = self.backbone
        z = b.relu(b.bn1(b.conv1(x)))
        z = b.maxpool(z)
        z = b.layer1(z)
        z = b.layer2(z)
        z = b.layer3(z)
        feat = b.layer4(z)
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        tumor_logit = b.tumor_head(feat)
        seg_logit = b.seg_head(feat)
        seg_logit = F.interpolate(seg_logit, size=(h, w), mode="bilinear", align_corners=False)

        tex_feat, tex_vec = self.texture(tex)
        if not use_texture:
            tex_feat = torch.zeros_like(tex_feat)
            tex_vec = torch.zeros_like(tex_vec)
        fake_logit = self.fake_fuse(torch.cat([pooled, tex_vec], dim=1))
        tex_seg = F.interpolate(self.seg_fuse(tex_feat), size=(h, w), mode="bilinear", align_corners=False)
        seg_logit = seg_logit + tex_seg
        return tumor_logit, fake_logit, seg_logit, tex_feat


def load_records(holdout: str | None = None) -> list[dict]:
    rows = []
    with META_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gen = r.get("generator") or ("real" if r.get("is_fake") == "0" else "fake")
            if holdout and gen == holdout and r.get("split") == "train":
                continue
            img = AI_ROOT / r["image_path"]
            if not img.exists():
                continue
            mask = AI_ROOT / r["mask_path"] if r.get("mask_path") else None
            src = AI_ROOT / r["source_real_path"] if r.get("source_real_path") else None
            rows.append(
                {
                    "path": img,
                    "mask_path": mask if mask and mask.exists() else None,
                    "pair_path": src if src and src.exists() else None,
                    "split": r.get("split") or "train",
                    "has_tumor": int(r.get("has_tumor") or 0),
                    "is_fake": int(r.get("is_fake") or 0),
                    "generator": gen,
                }
            )
    if TUMOR_INDEX.exists():
        meta = json.loads(TUMOR_INDEX.read_text(encoding="utf-8"))
        for r in meta.get("records") or []:
            img = AI_ROOT / r["path"]
            mask = AI_ROOT / r["mask_path"]
            if not img.exists():
                continue
            rows.append(
                {
                    "path": img,
                    "mask_path": mask if mask.exists() else None,
                    "pair_path": None,
                    "split": r.get("split") or "train",
                    "has_tumor": 1,
                    "is_fake": 0,
                    "generator": "real_tumor",
                }
            )
    return rows


def read_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def read_mask(path: Path | None) -> np.ndarray:
    if path is None or not Path(path).exists():
        return np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    m = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return (np.array(m) > 127).astype(np.uint8)


def apply_pair_augment(img: Image.Image, pair: Image.Image | None, mask: np.ndarray, train: bool):
    if not train:
        return img, pair, mask
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        mask = np.fliplr(mask).copy()
        if pair is not None:
            pair = pair.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.8:
        gamma = random.uniform(0.85, 1.15)
        scale = random.uniform(0.9, 1.1)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.clip((arr ** gamma) * scale, 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8))
        if pair is not None:
            par = np.asarray(pair).astype(np.float32) / 255.0
            par = np.clip((par ** gamma) * scale, 0, 1)
            pair = Image.fromarray((par * 255).astype(np.uint8))
    if random.random() < 0.4:
        side = random.randint(180, 250)
        img = img.resize((side, side), Image.BILINEAR).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask_img = Image.fromarray(mask * 255).resize((side, side), Image.NEAREST).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        mask = (np.array(mask_img) > 127).astype(np.uint8)
        if pair is not None:
            pair = pair.resize((side, side), Image.BILINEAR).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return img, pair, mask


def to_tensors(img: Image.Image):
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    tex = torch.from_numpy(srm_maps(gray).transpose(2, 0, 1))
    x = transforms.ToTensor()(img)
    x = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x)
    return x, tex


class SliceDataset(Dataset):
    def __init__(self, records, split: str, train: bool):
        self.samples = [r for r in records if r["split"] == split]
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        r = self.samples[idx]
        img = read_rgb(r["path"])
        mask = read_mask(r["mask_path"])
        pair = read_rgb(r["pair_path"]) if r["pair_path"] is not None else None
        img, pair, mask = apply_pair_augment(img, pair, mask, self.train)
        x, tex = to_tensors(img)
        if pair is None:
            px, ptex = x, tex
            has_pair = 0
        else:
            px, ptex = to_tensors(pair)
            has_pair = 1
        return {
            "x": x,
            "tex": tex,
            "pair_x": px,
            "pair_tex": ptex,
            "has_pair": has_pair,
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "tumor": torch.tensor([r["has_tumor"]], dtype=torch.float32),
            "fake": torch.tensor([r["is_fake"]], dtype=torch.float32),
            "generator": r["generator"],
        }


def make_loader(records, split: str, train: bool):
    ds = SliceDataset(records, split, train)
    sampler = None
    if train:
        keys = [(s["has_tumor"], s["is_fake"], s["generator"]) for s in ds.samples]
        counts = {}
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
        weights = [1.0 / counts[k] for k in keys]
        sampler = WeightedRandomSampler(weights, num_samples=min(SAMPLES_PER_EPOCH, len(weights)), replacement=True)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        sampler=sampler,
        num_workers=0,
        drop_last=train,
    )
    return ds, loader


def dice_loss(logits, masks, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * masks).sum(dim=(1, 2, 3))
    den = probs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + eps
    return (1.0 - num / den).mean()


def region_vec(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = F.interpolate(mask, size=feat.shape[-2:], mode="nearest")
    num = (feat * m).sum(dim=(2, 3))
    den = m.sum(dim=(2, 3)).clamp_min(1.0)
    return num / den


def pair_loss(feat, pair_feat, mask, has_pair):
    if float(has_pair.sum()) < 1:
        return feat.new_zeros(())
    inside = region_vec(feat, mask)
    inside_p = region_vec(pair_feat, mask)
    outside = region_vec(feat, 1.0 - mask)
    outside_p = region_vec(pair_feat, 1.0 - mask)
    dist_in = 1.0 - F.cosine_similarity(inside, inside_p, dim=1)
    dist_out = 1.0 - F.cosine_similarity(outside, outside_p, dim=1)
    # inside the edited region the texture should differ; outside it should stay close
    loss = F.relu(0.35 - dist_in) + dist_out
    return (loss * has_pair).sum() / has_pair.sum().clamp_min(1.0)


def batch_loss(model, batch, device):
    x = batch["x"].to(device)
    tex = batch["tex"].to(device)
    mask = batch["mask"].to(device)
    y_t = batch["tumor"].to(device)
    y_f = batch["fake"].to(device)
    tumor, fake, seg, feat = model(x, tex, use_texture=True)
    loss = F.binary_cross_entropy_with_logits(tumor, y_t)
    loss = loss + F.binary_cross_entropy_with_logits(fake, y_f)
    loss = loss + dice_loss(seg, mask) + F.binary_cross_entropy_with_logits(seg, mask)
    if float(batch["has_pair"].sum()) > 0:
        pair_x = batch["pair_x"].to(device)
        pair_tex = batch["pair_tex"].to(device)
        _, _, _, pair_feat = model(pair_x, pair_tex, use_texture=True)
        loss = loss + 0.5 * pair_loss(feat, pair_feat, mask, batch["has_pair"].to(device).float())
    return loss


@torch.no_grad()
def evaluate(model, loader, device, use_texture: bool = True):
    model.eval()
    yt, yp, yf, fp = [], [], [], []
    gens = []
    ious = []
    for batch in loader:
        x = batch["x"].to(device)
        tex = batch["tex"].to(device)
        tumor, fake, seg, _ = model(x, tex, use_texture=use_texture)
        yt.extend(batch["tumor"].view(-1).tolist())
        yp.extend(torch.sigmoid(tumor).view(-1).cpu().tolist())
        yf.extend(batch["fake"].view(-1).tolist())
        fp.extend(torch.sigmoid(fake).view(-1).cpu().tolist())
        gens.extend(batch["generator"])
        pred = (torch.sigmoid(seg) > 0.5).float()
        mask = batch["mask"].to(device)
        inter = (pred * mask).sum(dim=(1, 2, 3))
        union = ((pred + mask) > 0).float().sum(dim=(1, 2, 3)).clamp_min(1.0)
        for i, is_fake in enumerate(batch["fake"].view(-1).tolist()):
            if is_fake >= 0.5:
                ious.append(float((inter[i] / union[i]).cpu()))
    def scores(y, p, thr=0.5):
        y = np.array(y)
        p = np.array(p)
        pred = (p >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp_ = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(tp + fp_, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        # rank AUC
        order = np.argsort(p)
        y_sorted = y[order]
        n_pos = max(int(y.sum()), 1)
        n_neg = max(int((1 - y).sum()), 1)
        ranks = np.arange(1, len(y) + 1)
        auc = (ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        return {"f1": round(float(f1), 4), "auc": round(float(auc), 4), "acc": round(float((tp + tn) / max(len(y), 1)), 4)}

    out = {
        "tumor": scores(yt, yp),
        "fake": scores(yf, fp),
        "iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "by_generator": {},
    }
    gens = np.array(gens)
    yf = np.array(yf)
    fp = np.array(fp)
    for g in sorted(set(gens.tolist())):
        sel = gens == g
        if sel.sum() == 0:
            continue
        out["by_generator"][g] = scores(yf[sel], fp[sel])
    return out


def train_model(records, device, epochs: int, tag: str):
    model = TextureAwareDetector().to(device)
    if OLD_CKPT.exists():
        model.load_old_backbone(OLD_CKPT, device)
        print("loaded old detector", OLD_CKPT.name)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    _, train_loader = make_loader(records, "train", True)
    _, val_loader = make_loader(records, "val", False)
    best = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = batch_loss(model, batch, device)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
            n += 1
        val = evaluate(model, val_loader, device, use_texture=True)
        score = 0.5 * val["fake"]["f1"] + 0.5 * val["iou"]
        print(
            f"{tag} epoch {epoch}/{epochs} loss={total / max(n, 1):.4f} "
            f"fake F1={val['fake']['f1']} AUC={val['fake']['auc']} IoU={val['iou']}",
            flush=True,
        )
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def save_ckpt(model, metrics: dict) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "img_size": IMG_SIZE,
            "metrics": metrics,
            "tasks": ["has_tumor", "is_fake", "mask", "bbox"],
        },
        OUT_CKPT,
    )
    print("saved", OUT_CKPT.name)


def load_trained(device):
    model = TextureAwareDetector().to(device)
    payload = torch.load(OUT_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def boxes_from_mask(mask: np.ndarray):
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 20:
            continue
        boxes.append([int(x), int(y), int(x + w), int(y + h)])
    return boxes


@torch.no_grad()
def predict_image(model, path: Path, device):
    img = read_rgb(path)
    x, tex = to_tensors(img)
    tumor, fake, seg, _ = model(x[None].to(device), tex[None].to(device), use_texture=True)
    prob_fake = float(torch.sigmoid(fake).item())
    prob_tumor = float(torch.sigmoid(tumor).item())
    heat = torch.sigmoid(seg)[0, 0].cpu().numpy()
    mask = (heat >= 0.5).astype(np.uint8)
    boxes = boxes_from_mask(mask)
    is_fake = prob_fake >= 0.5
    if is_fake and boxes:
        reason = "texture inside the marked region does not match a normal slice"
    elif is_fake:
        reason = "the slice looks edited, but the changed region is weak"
    else:
        reason = "no strong fake texture was found"
    return {
        "image": str(path),
        "prob_fake": round(prob_fake, 4),
        "is_fake": bool(is_fake),
        "prob_tumor": round(prob_tumor, 4),
        "heatmap_mean": round(float(heat.mean()), 4),
        "mask_pixels": int(mask.sum()),
        "bboxes": boxes,
        "reason": reason,
        "heatmap": heat,
        "mask": mask,
    }


def cmd_train(args):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    records = load_records()
    print("records", len(records))
    model, _ = train_model(records, device, EPOCHS, "main")
    _, val_loader = make_loader(records, "val", False)
    full = evaluate(model, val_loader, device, use_texture=True)
    plain = evaluate(model, val_loader, device, use_texture=False)
    print("texture on ", full["fake"], "IoU", full["iou"])
    print("texture off", plain["fake"], "IoU", plain["iou"])

    logo = {}
    for held in ("medforge", "monai_ldm"):
        sub = load_records(holdout=held)
        logo_model, _ = train_model(sub, device, LOGO_EPOCHS, f"holdout-{held}")
        # score the held-out generator on val, plus real val slices
        val_rows = [r for r in records if r["split"] == "val" and r["generator"] in (held, "real", "real_tumor")]
        ds = SliceDataset(val_rows, "val", False)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        logo[held] = evaluate(logo_model, loader, device, use_texture=True)
        print("holdout", held, logo[held]["fake"], "IoU", logo[held]["iou"])

    report = {
        "val_with_texture": full,
        "val_backbone_only": plain,
        "leave_one_generator_out": logo,
        "note": "No Gemini or other editor images were in the dataset. Cross-check uses the two fake methods.",
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_ckpt(model, full)
    print("report", REPORT_JSON.name)


def cmd_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained(device)
    records = load_records()
    split = args.split
    _, loader = make_loader(records, split, False)
    metrics = evaluate(model, loader, device, use_texture=True)
    print(json.dumps(metrics, indent=2))


def cmd_predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained(device)
    paths = []
    if args.image:
        paths.append(Path(args.image))
    if args.folder:
        folder = Path(args.folder)
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            paths.extend(sorted(folder.glob(ext)))
    if not paths:
        raise SystemExit("give --image or --folder")
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        result = predict_image(model, path, device)
        heat = result.pop("heatmap")
        mask = result.pop("mask")
        print(json.dumps(result))
        if out_dir:
            cv2.imwrite(str(out_dir / f"{path.stem}_mask.png"), mask * 255)
            heat_u8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_dir / f"{path.stem}_heatmap.png"), heat_u8)


def main():
    parser = argparse.ArgumentParser(description="Texture-aware real/fake MRI detector")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    ev = sub.add_parser("eval")
    ev.add_argument("--split", default="test", choices=["train", "val", "test"])
    pr = sub.add_parser("predict")
    pr.add_argument("--image")
    pr.add_argument("--folder")
    pr.add_argument("--out")
    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        cmd_predict(args)


if __name__ == "__main__":
    main()
