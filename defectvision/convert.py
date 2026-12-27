"""Bring in your own labelled photos.

Expects image + mask pairs with the same file name, where the mask is a greyscale PNG:
0 = background, 1 = scratch, 2 = crack, 3 = dent, 4 = porosity, 5 = inclusion, 6 = corrosion.
Most labelling tools (CVAT, Label Studio, Roboflow) can export this as an "indexed" or "class index" mask.
Writes the folder layout both training scripts and evaluate.py read.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, ROOT


def instances(index):
    """Split a class-index mask into separate defects. Pieces of one type within 15 px count as one defect."""
    out = []
    for c, name in enumerate(CLASSES, 1):
        layer = (index == c).astype(np.uint8)
        n, lab = cv2.connectedComponents(cv2.dilate(layer, np.ones((15, 15), np.uint8)))
        for k in range(1, n):
            ys, xs = np.nonzero((lab == k) & (layer > 0))
            if len(xs) >= 10:
                out.append({"class": name, "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                            "area": len(xs)})
    return out


def convert(images: Path, masks: Path, out: Path, val=0.15, test=0.15, seed=0) -> dict:
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not files:
        raise SystemExit(f"No images in {images}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already has files in it. Choose a new folder.")
    random.Random(seed).shuffle(files)
    n_val, n_test = max(1, round(len(files) * val)), max(1, round(len(files) * test))
    meta = {"train": [], "val": [], "test": []}
    for i, f in enumerate(files):
        split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        mask_file = masks / f"{f.stem}.png"
        if img is None or not mask_file.exists():
            raise SystemExit(f"Cannot use {f.name}: " + ("not a readable image" if img is None else f"{mask_file} is missing"))
        index = cv2.imdecode(np.fromfile(mask_file, np.uint8), cv2.IMREAD_GRAYSCALE)
        if index.shape != img.shape[:2] or index.max() > len(CLASSES):
            raise SystemExit(f"{mask_file.name}: must match the image size and only hold values 0 to {len(CLASSES)}")
        # Train at the same working size the inspector uses: windows of 512 px.
        k = 512 / min(img.shape[:2]) if min(img.shape[:2]) < 512 else 1.0
        if k > 1:
            size = (round(img.shape[1] * k), round(img.shape[0] * k))
            img, index = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC), cv2.resize(index, size, interpolation=cv2.INTER_NEAREST)
        h, w = index.shape
        for y in _starts(h):
            for x in _starts(w):
                name = f"{i:05d}_{y}_{x}"
                a, b = img[y:y + 512, x:x + 512], index[y:y + 512, x:x + 512]
                items = instances(b)
                for d in ("images", "labels", "masks"):
                    (out / d / split).mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(out / "images" / split / f"{name}.jpg")
                cv2.imencode(".png", b)[1].tofile(out / "masks" / split / f"{name}.png")
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(
                    "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(CLASSES.index(d["class"]), (d["box"][0] + d["box"][2]) / 1024,
                                                           (d["box"][1] + d["box"][3]) / 1024, (d["box"][2] - d["box"][0]) / 512,
                                                           (d["box"][3] - d["box"][1]) / 512) for d in items))
                meta[split].append({"name": name, "surface": "real", "defects": items})
    (out / "meta.json").write_text(json.dumps(meta))
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    return meta


def _starts(length):
    from .pipeline import window_starts
    return window_starts(length, 512, 96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", type=Path)
    p.add_argument("masks", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / "real")
    a = p.parse_args()
    print({k: len(v) for k, v in convert(a.images, a.masks, a.out).items()}, "windows written to", a.out)
