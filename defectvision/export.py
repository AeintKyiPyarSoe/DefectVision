"""Turn the trained PyTorch models into the ONNX files the apps run: python -m defectvision.export

Both networks take one 512 x 512 window as plain bytes (height, width, BGR), so the Windows and the
Android app cannot prepare the picture in two different ways.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from . import training
from .config import CLASSES, ROOT
from .engine import WINDOW
from .unet import load_unet


class DetectorWindow(nn.Module):
    """Bytes in, one row per candidate out: centre x, centre y, width, height, then a score per type."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, window):
        x = window.permute(2, 0, 1).flip(0)[None].float() / 255
        out = self.model(x)
        return (out[0] if isinstance(out, (tuple, list)) else out)[0].T


class SegmenterWindow(nn.Module):
    """Bytes in, probabilities out: background first, then one layer per type."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, window):
        x = (window.permute(2, 0, 1)[None].float() / 255 - 0.5) / 0.25
        return self.model(x).softmax(1)[0]


def write(model: nn.Module, path: Path, output: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    window = torch.zeros(WINDOW, WINDOW, 3, dtype=torch.uint8)
    torch.onnx.export(model.eval(), (window,), str(path), input_names=["window"], output_names=[output],
                      opset_version=18, dynamo=False)
    import onnx
    saved = onnx.load(path)
    for node in saved.graph.node:  # layer names and source paths are of no use to anyone running the model
        node.doc_string = ""
    del saved.metadata_props[:]
    saved.metadata_props.add(key="classes", value=",".join(CLASSES))
    saved.metadata_props.add(key="license", value="AGPL-3.0-or-later")
    onnx.checker.check_model(saved)
    onnx.save(saved, path)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", type=Path, default=ROOT / "models" / "yolo_defects.pt")
    p.add_argument("--segmenter", type=Path, default=ROOT / "models" / "unet_defects.pt")
    p.add_argument("--out", type=Path, default=ROOT / "models")
    a = p.parse_args()

    yolo = training.ultralytics().YOLO(str(a.detector))
    if list(yolo.names.values()) != CLASSES:
        raise SystemExit(f"{a.detector} was trained for {list(yolo.names.values())}, expected {CLASSES}.")
    net = yolo.model.float().eval().fuse()
    net.model[-1].export, net.model[-1].format = True, "onnx"
    write(DetectorWindow(net), a.out / "yolo_defects.onnx", "candidates")
    write(SegmenterWindow(load_unet(a.segmenter)), a.out / "unet_defects.onnx", "probabilities")


if __name__ == "__main__":
    main()
