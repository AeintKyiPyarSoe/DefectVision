"""Train the U-Net segmenter."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CLASSES, ROOT
from .unet import UNet, load_unet, save_unet, to_tensor

NC = len(CLASSES) + 1


class Crops(Dataset):
    """Random crops, usually centred on a defect; whole images when crop is None."""

    def __init__(self, root: Path, split: str, crop: int | None):
        self.images = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in {".jpg", ".png", ".bmp"})
        self.masks, self.crop = root / "masks" / split, crop
        if not self.images:
            raise SystemExit(f"No images in {root / 'images' / split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = cv2.imread(str(self.images[i]))
        mask = cv2.imread(str(self.masks / f"{self.images[i].stem}.png"), cv2.IMREAD_GRAYSCALE)
        if self.crop:
            rng = np.random.default_rng(torch.randint(0, 2 ** 31, (1,)).item())
            c, (h, w) = self.crop, mask.shape
            y, x = rng.integers(0, h - c + 1), rng.integers(0, w - c + 1)
            present = [v for v in np.unique(mask) if v]
            if present and rng.random() < 0.6:  # the rest teaches it what plain metal looks like
                ys, xs = np.nonzero(mask == rng.choice(present))
                k = rng.integers(len(ys))
                y = int(np.clip(ys[k] - rng.integers(c // 5, c - c // 5), 0, h - c))
                x = int(np.clip(xs[k] - rng.integers(c // 5, c - c // 5), 0, w - c))
            img, mask = img[y:y + c, x:x + c], mask[y:y + c, x:x + c]
            turns = int(rng.integers(4))
            img, mask = np.rot90(img, turns), np.rot90(mask, turns)
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        return to_tensor(np.ascontiguousarray(img))[0], torch.from_numpy(np.ascontiguousarray(mask)).long()


def loss_fn(logits, target, weight):
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=weight)
    p = logits.softmax(1)
    hot = F.one_hot(target, NC).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    dice = (2 * (p * hot).sum(dims) + 1) / (p.sum(dims) + hot.sum(dims) + 1)
    seen = hot.sum(dims)[1:] > 0  # average only over the types present in this batch
    return ce + (1 - dice[1:][seen]).mean() if seen.any() else ce


@torch.no_grad()
def evaluate(model, loader):
    """Dice per class and for defect-vs-background, summed over all pixels of the split."""
    model.eval()
    inter, total, fi, ft = np.zeros(NC), np.zeros(NC), 0, 0
    for x, y in loader:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred = model(x.to(memory_format=torch.channels_last)).float().argmax(1)
        for c in range(1, NC):
            a, b = pred == c, y == c
            inter[c] += (a & b).sum().item()
            total[c] += a.sum().item() + b.sum().item()
        fi += ((pred > 0) & (y > 0)).sum().item()
        ft += (pred > 0).sum().item() + (y > 0).sum().item()
    return 2 * inter[1:] / np.maximum(total[1:], 1), 2 * fi / max(ft, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets" / "synthetic")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "unet_defects.pt")
    p.add_argument("--weights", type=Path, help="start from an earlier U-Net, for fine-tuning")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--crop", type=int, default=192)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()

    torch.manual_seed(0)
    model = (load_unet(a.weights) if a.weights else UNet()).to(memory_format=torch.channels_last)
    train = DataLoader(Crops(a.data, "train", a.crop), a.batch, shuffle=True, num_workers=a.workers,
                       persistent_workers=a.workers > 0, drop_last=True)
    val = DataLoader(Crops(a.data, "val", None), 4, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * len(train)), pct_start=0.15)
    weight = torch.tensor([1.0] + [1.0] * len(CLASSES))
    best = 0.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in train:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(x.to(memory_format=torch.channels_last))
            loss = loss_fn(logits, y, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        line = f"epoch {epoch:3d}/{a.epochs}  loss {run / len(train):.4f}  {time.time() - t0:.0f}s"
        if epoch % 3 == 0 or epoch in (1, a.epochs):
            dice, fg = evaluate(model, val)
            line += f"  val dice {dice.mean():.3f}  any-defect {fg:.3f}  " + " ".join(
                f"{c}={d:.2f}" for c, d in zip(CLASSES, dice))
            if dice.mean() > best:
                best = float(dice.mean())
                save_unet(model, a.out, val_dice=best, epoch=epoch)
                line += "  saved"
        print(line, flush=True)
    print("Now run: python -m defectvision.export")


if __name__ == "__main__":
    main()
