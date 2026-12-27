"""Train the YOLO detector."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .config import ROOT  # also sets the Ultralytics environment, so it must come first


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets" / "synthetic" / "data.yaml")
    p.add_argument("--weights", default="yolo11n.pt", help="starting weights; downloaded on first use")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "yolo_defects.pt")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--device", default="cpu", help="cpu, or 0 for the first NVIDIA GPU")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--name", default="yolo")
    a = p.parse_args()

    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no usage statistics

    weights = Path(a.weights)
    if not weights.exists():
        weights = ROOT / "models" / "pretrained" / a.weights
        weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    # Defects have no "up", so flip both ways. Colour matters for corrosion, so hue barely moves.
    model.train(data=str(a.data), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device, workers=a.workers,
                project=str(ROOT / "runs"), name=a.name, exist_ok=True, seed=0, fraction=a.fraction,
                fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, scale=0.3, mosaic=0.7,
                close_mosaic=max(1, a.epochs // 4), cos_lr=True, plots=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "runs" / a.name / "weights" / "best.pt", a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
