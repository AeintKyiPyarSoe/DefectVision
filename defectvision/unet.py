"""U-Net in plain PyTorch: background + one channel per defect type."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .config import CLASSES


def _double_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, classes=len(CLASSES) + 1, base=16):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 12]
        self.base = base
        self.stem = _double_conv(3, w[0])
        self.down = nn.ModuleList(_double_conv(a, b) for a, b in zip(w[:-1], w[1:]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(w[:-1], w[1:]))
        self.merge = nn.ModuleList(_double_conv(a * 2, a) for a in w[:-1])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(w[0], classes, 1)

    def forward(self, x):
        skips = [self.stem(x)]
        for block in self.down:
            skips.append(block(self.pool(skips[-1])))
        x = skips.pop()
        for up, merge in zip(reversed(self.up), reversed(self.merge)):
            x = merge(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def to_tensor(bgr):
    """HxWx3 or NxHxWx3 uint8 BGR -> normalised NCHW float tensor."""
    t = torch.from_numpy(bgr.copy())
    if t.ndim == 3:
        t = t[None]
    return t.permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.25)


def save_unet(model: UNet, path: Path, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"state": state, "base": model.base, "classes": CLASSES, **info}, path)


def load_unet(path: Path) -> UNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["classes"] != CLASSES:
        raise ValueError(f"{path} was trained for {ck['classes']}, but this version expects {CLASSES}.")
    model = UNet(base=ck["base"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    return model.eval()
